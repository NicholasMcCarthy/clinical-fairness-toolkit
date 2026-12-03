# pyright: reportGeneralTypeIssues=false

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from plot_style import method_palette, method_style


def _ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def _fit_curve(dp: np.ndarray, auroc: np.ndarray) -> Tuple[np.ndarray, float]:
    if len(dp) < 3:
        order = np.argsort(dp)
        return np.column_stack((dp[order], auroc[order])), 0.0
    coeffs = np.polynomial.polynomial.polyfit(dp, auroc, deg=min(3, len(dp) - 1))
    xs = np.linspace(dp.min(), dp.max(), 200)
    ys = np.polynomial.polynomial.polyval(xs, coeffs)
    preds = np.polynomial.polynomial.polyval(dp, coeffs)
    mad = float(np.mean(np.abs(auroc - preds)))
    return np.column_stack((xs, ys)), mad


def _line_width_from_mad(mad: float) -> float:
    if mad < 0.01:
        return 1.6
    if mad < 0.02:
        return 2.4
    return 3.2


def plot_tradeoff(df: pd.DataFrame, outdir: Path) -> None:
    df = df.copy()
    df["method"] = df["method"].astype(str)
    mask_cf = df["method"].str.contains("cf_dro_kl", case=False, na=False)
    dropped = df[mask_cf].copy()
    df = pd.DataFrame(df[~mask_cf])
    df["dp_gap"] = pd.to_numeric(df.get("test_dp_gap"), errors="coerce")
    df["auroc"] = pd.to_numeric(df.get("test_auroc"), errors="coerce")
    df = pd.DataFrame(df.dropna(subset=["dp_gap", "auroc"]))
    if df.empty:
        print("No points available for tradeoff plot")
        return
    palette = method_palette(df["method"].unique())
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    seen: set[str] = set()
    for _, row in df.iterrows():
        method = str(row["method"])
        style = method_style(method)
        label = method if method not in seen else ""
        ax.scatter(
            row["dp_gap"],
            row["auroc"],
            marker=style["marker"],
            color=palette.get(method, style["color"]),
            edgecolor=style.get("edgecolor", "black"),
            linewidth=0.5,
            s=65,
            alpha=0.85,
            label=label,
        )
        seen.add(method)

    curve, mad = _fit_curve(df["dp_gap"].to_numpy(), df["auroc"].to_numpy())
    ax.plot(
        curve[:, 0],
        curve[:, 1],
        color="#444444",
        linewidth=_line_width_from_mad(mad),
        linestyle="-",
        alpha=0.8,
        label="Fitted tradeoff",
    )
    annotation = "cf_dro_kl omitted as outlier"
    if not dropped.empty:
        annotation += f" ({len(dropped)} runs)"
    ax.text(0.98, 0.02, annotation, transform=ax.transAxes, ha="right", va="bottom", fontsize=8, color="#666666")

    ax.set_xlabel("DP gap (lower is better)")
    ax.set_ylabel("AUROC (higher is better)")
    ax.set_title("Fairness–Utility Tradeoff (all methods)")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False)
    fig.tight_layout()
    fig.savefig(outdir / "auroc_vs_dp_tradeoff.png", dpi=300)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Aggregate fairness–utility tradeoff plot")
    parser.add_argument("--results", default="outputs/results.csv")
    parser.add_argument("--outdir", default="outputs/plots/tradeoffs")
    args = parser.parse_args()

    if not Path(args.results).exists():
        raise FileNotFoundError(f"Results file not found: {args.results}")
    df = pd.read_csv(args.results)
    if df.empty:
        print("No rows to plot")
        return
    sns.set_theme(style="whitegrid")
    outdir = Path(args.outdir)
    _ensure_dir(outdir)
    plot_tradeoff(df, outdir)


if __name__ == "__main__":
    main()
