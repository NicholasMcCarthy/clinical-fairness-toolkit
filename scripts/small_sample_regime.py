"""Small-sample regime experiment: how fairness gap uncertainty
scales with group size.

Demonstrates that gap CIs widen rapidly as per-group positive counts
shrink, positioning Heart Failure (n_test=61) on the curve to quantify
exactly when fairness claims become unsupported by the data.

Approach:
  1. Take a large clinical dataset (support2 or diabetes_uci) as ground truth
  2. Subsample to progressively smaller test sizes (n ∈ [30..2000])
  3. At each n, run baseline model and compute per-group TPR intervals
     (Jeffreys Beta-Binomial) + gap CI widths
  4. Overlay the real HF/German Credit group sizes on the curve
  5. Report minimum detectable effect (MDE) at each n

Output:
    outputs/small_sample_regime.csv
    outputs/plots/small_sample_regime.png

Usage:
    python scripts/small_sample_regime.py \\
        [--source-dataset support2] \\
        [--out outputs/small_sample_regime.csv] \\
        [--plot outputs/plots/small_sample_regime.png] \\
        [--n-repeats 200] [--seed 42]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from scripts.compute_statistics import jeffreys_interval, minimum_detectable_effect


def _subsample_and_measure(
    y: np.ndarray, A: np.ndarray,
    yhat: np.ndarray,
    target_n: int,
    n_repeats: int,
    rng: np.random.Generator,
    min_group_n: int = 5,
) -> dict:
    """Subsample to target_n, compute gap CI width over repeats."""
    n_total = len(y)
    if target_n > n_total:
        target_n = n_total

    gap_widths: List[float] = []
    tpr_ci_widths: List[float] = []
    mdes: List[float] = []

    for _ in range(n_repeats):
        idx = rng.choice(n_total, size=target_n, replace=False)
        y_s, A_s, yhat_s = y[idx], A[idx], yhat[idx]

        # Per-group Jeffreys intervals
        tpr_intervals = []
        n_per_group = []
        n_pos_per_group = []
        for g in np.unique(A_s):
            mask = A_s == g
            n_g = int(mask.sum())
            if n_g < min_group_n:
                continue
            y_g = y_s[mask]
            yhat_g = yhat_s[mask]
            n_pos = int((y_g == 1).sum())
            n_per_group.append(n_g)
            n_pos_per_group.append(n_pos)
            if n_pos > 0:
                tp = int(((yhat_g == 1) & (y_g == 1)).sum())
                mean, lo, hi = jeffreys_interval(tp, n_pos)
                tpr_intervals.append((mean, lo, hi))
                tpr_ci_widths.append(hi - lo)

        # Gap CI width: conservative estimate as sum of the two widest group CIs
        if len(tpr_intervals) >= 2:
            group_widths = [hi - lo for _, lo, hi in tpr_intervals]
            # The gap CI width is approximately the RSS of the two most
            # uncertain groups' CI widths
            sorted_widths = sorted(group_widths, reverse=True)
            gap_ci_w = float(np.sqrt(sorted_widths[0] ** 2 + sorted_widths[1] ** 2))
            gap_widths.append(gap_ci_w)

        mde_result = minimum_detectable_effect(n_per_group, n_pos_per_group)
        mdes.append(mde_result["mde_tpr_gap"])

    return {
        "target_n": target_n,
        "gap_ci_width_mean": float(np.nanmean(gap_widths)) if gap_widths else np.nan,
        "gap_ci_width_median": float(np.nanmedian(gap_widths)) if gap_widths else np.nan,
        "tpr_ci_width_mean": float(np.nanmean(tpr_ci_widths)) if tpr_ci_widths else np.nan,
        "mde_mean": float(np.nanmean(mdes)) if mdes else np.nan,
        "n_valid_repeats": len(gap_widths),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Small-sample regime experiment")
    parser.add_argument("--source-dataset", default="support2",
                        help="Large dataset to subsample from")
    parser.add_argument("--out", default="outputs/small_sample_regime.csv")
    parser.add_argument("--plot", default="outputs/plots/small_sample_regime.png")
    parser.add_argument("--n-repeats", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-group-n", type=int, default=5,
                        help="Min group size for inclusion (lower than benchmark to study small-n)")
    args = parser.parse_args()

    from cft.datasets.registry import load_dataset
    from cft.models.tabular import predict_proba, select_threshold, train_model

    print(f"Loading {args.source_dataset}...")
    ds = load_dataset(args.source_dataset, raw_dir="data/raw", seed=args.seed,
                      dataset_cfg={"processed_dir": "data/processed"})

    # Train a simple model
    from cft.utils.features import build_preprocessor
    pp = build_preprocessor(ds, include_sensitive=True)
    X_train_t = pp.fit_transform(ds.X_train)
    X_test_t = pp.transform(ds.X_test)
    model = train_model("logreg", X_train_t, ds.y_train.to_numpy(), {}, seed=args.seed)
    p_test = predict_proba(model, X_test_t)
    threshold = select_threshold(ds.y_val.to_numpy(), predict_proba(model, pp.transform(ds.X_val)),
                                 strategy="youden")
    yhat_test = (p_test >= threshold).astype(int)

    y = ds.y_test.to_numpy(dtype=int)
    A = ds.A_test.astype(str).to_numpy()
    n_total = len(y)
    print(f"Test set: n={n_total}, groups={np.unique(A).tolist()}, prevalence={y.mean():.3f}")

    # Subsample sizes: dense at small n, sparser at large
    sample_sizes = sorted(set(
        [30, 50, 61, 75, 100, 150, 200, 300, 400, 500, 750, 1000, 1500, 2000]
        + [n_total]
    ))
    sample_sizes = [n for n in sample_sizes if n <= n_total]

    rng = np.random.default_rng(args.seed)
    rows = []
    for n in sample_sizes:
        print(f"  n={n}...", end="", flush=True)
        result = _subsample_and_measure(y, A, yhat_test, n, args.n_repeats, rng, args.min_group_n)
        result["source_dataset"] = args.source_dataset
        rows.append(result)
        print(f" gap_ci={result['gap_ci_width_mean']:.3f}, mde={result['mde_mean']:.3f}")

    df = pd.DataFrame(rows)

    # Add reference points for real small datasets
    ref_datasets = {
        "heart_failure_clinical": {"n_test": 61, "label": "Heart Failure"},
        "german_credit": {"n_test": 150, "label": "German Credit"},
    }
    for ds_name, ref in ref_datasets.items():
        match = df[df["target_n"] == ref["n_test"]]
        if not match.empty:
            ref["gap_ci_width"] = match.iloc[0]["gap_ci_width_mean"]
            ref["mde"] = match.iloc[0]["mde_mean"]

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"\nResults -> {args.out}")

    # Plot
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

        # Panel 1: Gap CI width vs n
        ax1.plot(df["target_n"], df["gap_ci_width_mean"], "o-", color="#1f77b4", label="Gap CI width (mean)")
        ax1.fill_between(df["target_n"],
                         df["gap_ci_width_mean"] - df["gap_ci_width_mean"] * 0.1,
                         df["gap_ci_width_mean"] + df["gap_ci_width_mean"] * 0.1,
                         alpha=0.15, color="#1f77b4")
        for ds_name, ref in ref_datasets.items():
            if "gap_ci_width" in ref:
                ax1.axvline(ref["n_test"], ls="--", color="red", alpha=0.7)
                ax1.annotate(ref["label"], (ref["n_test"], ref["gap_ci_width"]),
                             fontsize=8, ha="left", va="bottom", color="red")
        ax1.set_xlabel("Test set size (n)")
        ax1.set_ylabel("EO gap 95% CI width (Jeffreys)")
        ax1.set_title("Fairness gap uncertainty vs sample size")
        ax1.set_xscale("log")
        ax1.grid(True, alpha=0.3)

        # Panel 2: MDE vs n
        ax2.plot(df["target_n"], df["mde_mean"], "s-", color="#d62728", label="MDE (80% power)")
        for ds_name, ref in ref_datasets.items():
            if "mde" in ref:
                ax2.axvline(ref["n_test"], ls="--", color="red", alpha=0.7)
                ax2.annotate(ref["label"], (ref["n_test"], ref["mde"]),
                             fontsize=8, ha="left", va="bottom", color="red")
        ax2.axhline(0.10, ls=":", color="gray", alpha=0.5, label="10% gap")
        ax2.axhline(0.05, ls=":", color="gray", alpha=0.3, label="5% gap")
        ax2.set_xlabel("Test set size (n)")
        ax2.set_ylabel("Minimum detectable TPR gap (MDE)")
        ax2.set_title("Minimum detectable effect vs sample size")
        ax2.set_xscale("log")
        ax2.legend(fontsize=8)
        ax2.grid(True, alpha=0.3)

        fig.tight_layout()
        Path(args.plot).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.plot, dpi=300, bbox_inches="tight")
        plt.close(fig)
        print(f"Plot -> {args.plot}")
    except ImportError:
        print("matplotlib not available; skipping plot")


if __name__ == "__main__":
    main()
