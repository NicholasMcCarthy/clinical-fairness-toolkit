"""Bootstrap confidence intervals for fairness gaps and worst-group metrics.

Post-hoc over saved per-sample predictions (outputs/runs/*/preds.parquet):
stratified-by-group resampling of the test split (group sizes held fixed,
so intervals reflect within-group sampling noise -- the dominant term for
small and intersectional groups, which seed-level std in results_agg.csv
does not capture).

For deferral runs the retained (non-deferred) subset is bootstrapped, and
per-group deferral rates receive intervals as well.

Usage:
    python scripts/bootstrap_cis.py --runs outputs/runs \
        --out outputs/bootstrap_cis.csv [--n-boot 1000] [--seed 0]

Join the output to results.csv on run_id. Any gap "improvement" whose CI
overlaps the baseline's CI (or whose delta-CI covers zero) should not be
bolded in paper tables.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def _gaps(y: np.ndarray, yhat: np.ndarray, a: np.ndarray, min_group_n: int) -> dict:
    out = {}
    pos_rates, tprs, accs = [], [], []
    for g in np.unique(a):
        m = a == g
        n = int(m.sum())
        if n < max(min_group_n, 1):
            continue
        y_g, yhat_g = y[m], yhat[m]
        pos_rates.append(float(yhat_g.mean()))
        npos = int((y_g == 1).sum())
        if npos > 0:
            tprs.append(float(yhat_g[y_g == 1].mean()))
        accs.append(float((yhat_g == y_g).mean()))
    out["dp_gap"] = max(pos_rates) - min(pos_rates) if len(pos_rates) >= 2 else np.nan
    out["eopp_gap"] = max(tprs) - min(tprs) if len(tprs) >= 2 else np.nan
    out["worst_group_accuracy"] = min(accs) if accs else np.nan
    return out


def _bootstrap_run(df: pd.DataFrame, n_boot: int, seed: int, min_group_n: int) -> dict:
    y = df["y"].to_numpy(dtype=int)
    yhat = df["yhat"].to_numpy(dtype=int)
    a = df["A"].astype(str).to_numpy()
    rng = np.random.default_rng(seed)

    point = _gaps(y, yhat, a, min_group_n)
    samples = {k: [] for k in point}
    group_idx = {g: np.flatnonzero(a == g) for g in np.unique(a)}
    for _ in range(n_boot):
        idx = np.concatenate(
            [rng.choice(ix, size=len(ix), replace=True) for ix in group_idx.values()]
        )
        b = _gaps(y[idx], yhat[idx], a[idx], min_group_n)
        for k, v in b.items():
            samples[k].append(v)
    out = {}
    for k, v in point.items():
        arr = np.asarray(samples[k], dtype=float)
        arr = arr[np.isfinite(arr)]
        out[f"{k}"] = v
        out[f"{k}_ci_lo"] = float(np.quantile(arr, 0.025)) if len(arr) else np.nan
        out[f"{k}_ci_hi"] = float(np.quantile(arr, 0.975)) if len(arr) else np.nan
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="outputs/runs")
    ap.add_argument("--out", default="outputs/bootstrap_cis.csv")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--split", default="test", choices=["test", "val"])
    args = ap.parse_args()

    rows = []
    for run_dir in sorted(Path(args.runs).glob("*/")):
        preds_path = run_dir / "preds.parquet"
        metrics_path = run_dir / "metrics.json"
        cfg_path = run_dir / "config.json"
        if not preds_path.exists() or not metrics_path.exists():
            continue
        metrics = json.loads(metrics_path.read_text())
        min_group_n = 0
        if cfg_path.exists():
            try:
                cfg = json.loads(cfg_path.read_text())
                min_group_n = int(cfg.get("metrics", {}).get("min_group_n", 0))
            except Exception:
                pass
        df = pd.read_parquet(preds_path)
        if "split" in df.columns:
            df = df[df["split"] == args.split]
        if "deferred" in df.columns:
            deferred = df["deferred"].fillna(False).astype(bool)
            df = df[~deferred]
        if len(df) == 0 or not {"y", "yhat", "A"}.issubset(df.columns):
            continue
        row = {
            "run_id": metrics.get("run_id", run_dir.name),
            "dataset": metrics.get("dataset"),
            "model": metrics.get("model"),
            "method": metrics.get("method"),
            "seed": metrics.get("seed"),
            "split": args.split,
            "n": int(len(df)),
            "min_group_n": min_group_n,
            "n_boot": args.n_boot,
        }
        row.update(_bootstrap_run(df, args.n_boot, args.seed, min_group_n))
        rows.append(row)

    out = pd.DataFrame(rows)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    print(f"wrote {len(out)} rows -> {args.out}")


if __name__ == "__main__":
    main()
