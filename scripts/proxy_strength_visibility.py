"""Proxy-strength visibility experiment.

Demonstrates that flip-based counterfactual sensitivity (flip-Delta) goes
blind to attribute dependence that flows through proxy features, while the
transport-based sensitivity (Delta_OT) does not.

The synthetic ``proxy_sweep`` generator holds A's *total* effect on the
label fixed while shifting its routing from a direct channel (A in the
logit) to a proxy channel (A carried by observable feature x0), controlled
by ``proxy_strength`` s in [0, 1]. As s rises:

  - the A-probe AUC (recoverability of A from non-sensitive features) rises,
  - mean flip-Delta collapses toward 0 (the model can drop its A input and
    lean on the proxy),
  - mean Delta_OT stays elevated (transport moves the proxy *with* A).

Output: a CSV of (proxy_strength, seed, probe_auc, flip_delta, delta_ot,
auroc) and a three-line figure (probe AUC, flip-Delta, Delta_OT vs s).

Usage:
    python scripts/proxy_strength_visibility.py \
        --out outputs/proxy_visibility.csv \
        --plot outputs/plots/proxy_visibility.png \
        --strengths 0 0.25 0.5 0.75 1.0 --seeds 0 1 2 --n 6000
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from cft.datasets.synthetic import load_synthetic
from cft.methods.inference_cf import cf_predict_all_a, cf_sensitivity_delta
from cft.methods.strategy_transport import (
    QuantileTransportMap,
    delta_from_scores,
    transported_counterfactual_scores,
)
from cft.metrics.probe import predict_A_from_X_probe


def _fit_model(X: pd.DataFrame, A: pd.Series, y: pd.Series, seed: int):
    """Train a base model that *includes* A as a feature (so flip-Delta is
    at least potentially nonzero), matching the toolkit's default encoding."""
    Xa = X.copy()
    Xa["A"] = A.astype(int).to_numpy()
    num = list(Xa.columns)
    pre = ColumnTransformer([("num", StandardScaler(), num)])
    clf = Pipeline([("pre", pre), ("hgb", HistGradientBoostingClassifier(random_state=seed))])
    clf.fit(Xa, y.to_numpy(dtype=int))

    def predict_with_A(X_base: pd.DataFrame, A_series: pd.Series) -> np.ndarray:
        Xq = X_base.copy()
        Xq["A"] = A_series.astype(int).to_numpy()
        return clf.predict_proba(Xq[num])[:, 1]

    return clf, predict_with_A, num


def run_point(strength: float, seed: int, n: int) -> dict:
    ds = load_synthetic(
        sensitive_name="A", label_name="y", seed=seed, n=n,
        scenario="proxy_sweep", proxy_strength=strength,
    )
    clf, predict_with_A, num = _fit_model(ds.X_train, ds.A_train, ds.y_train, seed)

    # Base predictions on test, and utility.
    p_test = predict_with_A(ds.X_test, ds.A_test)
    auroc = float(roc_auc_score(ds.y_test.to_numpy(dtype=int), p_test))

    # A-probe AUC on the non-sensitive features (leakage / recoverability).
    Xte_num = ds.X_test[num[:-1]].to_numpy(dtype=float) if num[-1] == "A" else ds.X_test.to_numpy(dtype=float)
    probe = predict_A_from_X_probe(Xte_num, ds.A_test, seed=seed)["a_probe"]
    probe_auc = float(probe.get("auroc", float("nan"))) if probe.get("supported") else float("nan")

    # Flip-Delta: vary A with all else fixed.
    p_by_a = cf_predict_all_a(predict_with_A, ds.X_test, ds.A_values, sensitive_name="A")
    flip_delta = float(np.mean(cf_sensitivity_delta(p_by_a)))

    # Delta_OT: transported counterfactuals (proxy features move with A).
    tmap = QuantileTransportMap().fit(ds.X_train, ds.A_train)
    p_by_ot = transported_counterfactual_scores(
        predict_with_A, ds.X_test, ds.A_test,
        [str(v) for v in ds.A_values], tmap, p_obs=p_test, sensitive_name="A",
    )
    delta_ot = float(np.mean(delta_from_scores(p_by_ot)))

    return {
        "proxy_strength": strength,
        "seed": seed,
        "probe_auc": probe_auc,
        "flip_delta": flip_delta,
        "delta_ot": delta_ot,
        "auroc": auroc,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs/proxy_visibility.csv")
    ap.add_argument("--plot", default="outputs/plots/proxy_visibility.png")
    ap.add_argument("--strengths", nargs="+", type=float, default=[0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--n", type=int, default=6000)
    args = ap.parse_args()

    rows: List[dict] = []
    for s in args.strengths:
        for seed in args.seeds:
            rows.append(run_point(float(s), int(seed), args.n))
            r = rows[-1]
            print(f"s={r['proxy_strength']:.2f} seed={seed}  "
                  f"probe_auc={r['probe_auc']:.3f}  flip_delta={r['flip_delta']:.4f}  "
                  f"delta_ot={r['delta_ot']:.4f}  auroc={r['auroc']:.3f}")

    df = pd.DataFrame(rows)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"\nwrote {len(df)} rows -> {args.out}")

    agg = df.groupby("proxy_strength").agg(["mean", "std"])
    if args.plot:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(7, 5))
        xs = agg.index.to_numpy()
        for col, label, style in [
            ("probe_auc", "A-probe AUC (leakage)", dict(marker="^", color="tab:gray")),
            ("flip_delta", "flip-Δ (direct sensitivity)", dict(marker="o", color="tab:red")),
            ("delta_ot", "Δ_OT (transport sensitivity)", dict(marker="s", color="tab:blue")),
        ]:
            m = agg[(col, "mean")].to_numpy()
            sd = agg[(col, "std")].fillna(0).to_numpy()
            ax.plot(xs, m, label=label, **style)
            ax.fill_between(xs, m - sd, m + sd, alpha=0.15, color=style.get("color"))
        ax.set_xlabel("proxy_strength  (0 = direct A effect → 1 = proxy-mediated)")
        ax.set_ylabel("value")
        ax.set_title("Proxy-mediated dependence is invisible to flip-Δ but not Δ_OT")
        ax.legend(loc="center left")
        ax.grid(alpha=0.3)
        Path(args.plot).parent.mkdir(parents=True, exist_ok=True)
        fig.tight_layout()
        fig.savefig(args.plot, dpi=150)
        print(f"wrote plot -> {args.plot}")


if __name__ == "__main__":
    main()
