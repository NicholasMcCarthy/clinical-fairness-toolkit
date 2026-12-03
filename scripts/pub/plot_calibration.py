"""Per-group reliability diagrams from saved per-sample predictions.

For each run (or a filtered subset), plots group-conditional reliability
curves (10 equal-mass bins) from preds.parquet, annotated with per-group
ECE and calibration slope. Clinicians consume risk scores, so group-wise
calibration (sufficiency) is the primary clinical fairness criterion; this
is the visual companion to the worst_group_ece / calib_slope columns now
emitted into results.csv.

Usage:
    python scripts/plot_calibration.py --runs outputs/runs \
        --outdir outputs/plots/calibration \
        [--methods baseline cf_avg postproc_ot_repair] [--datasets adult]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def _reliability(y: np.ndarray, p: np.ndarray, bins: int = 10):
    qs = np.quantile(p, np.linspace(0, 1, bins + 1))
    qs[0], qs[-1] = -np.inf, np.inf
    idx = np.digitize(p, qs[1:-1])
    xs, ys, ns = [], [], []
    for b in range(bins):
        m = idx == b
        if m.sum() < 5:
            continue
        xs.append(float(p[m].mean()))
        ys.append(float(y[m].mean()))
        ns.append(int(m.sum()))
    return np.asarray(xs), np.asarray(ys), np.asarray(ns)


def _slope(y: np.ndarray, p: np.ndarray) -> float:
    if len(np.unique(y)) < 2 or len(y) < 10:
        return float("nan")
    from sklearn.linear_model import LogisticRegression

    eps = 1e-6
    z = np.log(np.clip(p, eps, 1 - eps) / np.clip(1 - p, eps, 1 - eps))
    if float(np.std(z)) < 1e-9:
        return float("nan")
    lr = LogisticRegression(C=1e6, max_iter=1000).fit(z.reshape(-1, 1), y)
    return float(lr.coef_[0][0])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="outputs/runs")
    ap.add_argument("--outdir", default="outputs/plots/calibration")
    ap.add_argument("--methods", nargs="*", default=None)
    ap.add_argument("--datasets", nargs="*", default=None)
    ap.add_argument("--split", default="test", choices=["test", "val"])
    args = ap.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    n_plots = 0

    for run_dir in sorted(Path(args.runs).glob("*/")):
        mp, pp = run_dir / "metrics.json", run_dir / "preds.parquet"
        if not mp.exists() or not pp.exists():
            continue
        m = json.loads(mp.read_text())
        method, dataset = m.get("method"), m.get("dataset")
        if args.methods and method not in args.methods:
            continue
        if args.datasets and dataset not in args.datasets:
            continue
        df = pd.read_parquet(pp)
        if "split" in df.columns:
            df = df[df["split"] == args.split]
        if "deferred" in df.columns:
            df = df[~df["deferred"].fillna(False).astype(bool)]
        if len(df) == 0 or not {"y", "p", "A"}.issubset(df.columns):
            continue

        fig, ax = plt.subplots(figsize=(5.5, 5.5))
        ax.plot([0, 1], [0, 1], "k--", lw=1, label="perfect")
        for g in sorted(df["A"].astype(str).unique()):
            sub = df[df["A"].astype(str) == g]
            y = sub["y"].to_numpy(dtype=int)
            p = sub["p"].to_numpy(dtype=float)
            if len(y) < 30:
                continue
            xs, ys, _ = _reliability(y, p)
            ece = float(np.mean(np.abs(xs - ys))) if len(xs) else float("nan")
            slope = _slope(y, p)
            ax.plot(xs, ys, marker="o", ms=4, label=f"{g} (n={len(y)}, ECE={ece:.03f}, b={slope:.2f})")
        ax.set_xlabel("mean predicted risk (bin)")
        ax.set_ylabel("observed event rate (bin)")
        ax.set_title(f"{dataset} / {method} ({args.split})")
        ax.legend(fontsize=7)
        fig.tight_layout()
        seed = m.get("seed", 0)
        fig.savefig(outdir / f"{dataset}__{method}__seed{seed}__reliability.png", dpi=300, bbox_inches="tight")
        plt.close(fig)
        n_plots += 1

    print(f"{n_plots} reliability figures -> {outdir}")


if __name__ == "__main__":
    main()
