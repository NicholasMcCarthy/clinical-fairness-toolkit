"""Decision Curve Analysis plots from DCA curve data.

Reads outputs/dca_curves.csv (produced by compute_statistics.py) and generates
per-dataset DCA figures showing net benefit vs threshold probability for each
method, with treat-all and treat-none reference lines.

Usage:
    python scripts/pub/plot_dca.py \\
        --dca outputs/dca_curves.csv \\
        --outdir outputs/plots/dca \\
        [--methods baseline postproc_eopp_slack cf_avg deferral_delta] \\
        [--datasets adult diabetes_uci support2]
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def _ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def plot_dca_for_dataset(
    df: pd.DataFrame,
    dataset: str,
    outdir: Path,
    methods: Optional[List[str]] = None,
) -> None:
    """Plot net benefit vs threshold for one dataset, averaged over seeds."""
    sub = df[df["dataset"] == dataset].copy()
    if sub.empty:
        return

    if methods:
        sub = sub[sub["method"].isin(methods)]
    if sub.empty:
        return

    # Average over seeds
    agg = sub.groupby(["method", "threshold"]).agg(
        nb=("net_benefit", "mean"),
        ta=("treat_all", "mean"),
    ).reset_index()

    fig, ax = plt.subplots(1, 1, figsize=(8, 5))

    # Treat-all and treat-none reference lines
    ta_vals = agg.groupby("threshold")["ta"].first()
    ax.plot(ta_vals.index, ta_vals.values, "k--", alpha=0.5, linewidth=1.5, label="Treat all")
    ax.axhline(0.0, color="gray", ls=":", alpha=0.4, linewidth=1, label="Treat none")

    # Method curves
    colors = plt.cm.tab10(np.linspace(0, 1, min(10, agg["method"].nunique())))
    for i, (method, msub) in enumerate(agg.groupby("method")):
        msub = msub.sort_values("threshold")
        color = colors[i % len(colors)]
        lw = 2.5 if method == "baseline" else 1.5
        ls = "-" if method == "baseline" else "-"
        ax.plot(msub["threshold"], msub["nb"], color=color, linewidth=lw,
                linestyle=ls, label=str(method), alpha=0.85)

    ax.set_xlabel("Threshold probability (pt)")
    ax.set_ylabel("Net benefit")
    ax.set_title(f"Decision Curve Analysis: {dataset}")
    ax.set_xlim(0.0, 0.52)
    ax.set_ylim(bottom=-0.05)
    ax.legend(fontsize=7, loc="upper right", ncol=2)
    ax.grid(True, alpha=0.2)

    fig.tight_layout()
    _ensure_dir(outdir)
    fig.savefig(outdir / f"dca_{dataset}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Decision Curve Analysis plots")
    parser.add_argument("--dca", default="outputs/dca_curves.csv")
    parser.add_argument("--outdir", default="outputs/plots/dca")
    parser.add_argument("--methods", nargs="*", default=None,
                        help="Subset of methods to plot (default: top 8 + baseline)")
    parser.add_argument("--datasets", nargs="*", default=None)
    args = parser.parse_args()

    dca_path = Path(args.dca)
    if not dca_path.exists():
        raise FileNotFoundError(
            f"DCA curves file not found: {dca_path}\n"
            "Run scripts/compute_statistics.py first."
        )

    df = pd.read_csv(dca_path)
    if df.empty:
        print("No DCA data to plot")
        return

    datasets = args.datasets or sorted(df["dataset"].unique().tolist())
    methods = args.methods
    if methods is None:
        # Default: baseline + representative methods from each family
        methods = [
            "baseline", "postproc_eopp_slack", "postproc_dp_randomized",
            "postproc_ot_repair", "cf_avg", "deferral_delta",
            "fairlearn_eopp", "postproc_min_sensitivity",
        ]
        # Only keep methods that exist in the data
        methods = [m for m in methods if m in df["method"].values]

    outdir = Path(args.outdir)
    n_plots = 0
    for dataset in datasets:
        plot_dca_for_dataset(df, dataset, outdir, methods)
        n_plots += 1

    print(f"{n_plots} DCA plots -> {outdir}")


if __name__ == "__main__":
    main()
