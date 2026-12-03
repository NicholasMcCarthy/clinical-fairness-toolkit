from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

import matplotlib
matplotlib.use("Agg")

from plot_style import (
    apply_method_family_yaxis,
    method_family,
    method_palette,
    method_style,
    ordered_methods,
)


def set_style() -> None:
    sns.set_theme(style="whitegrid", context="paper")
    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.labelsize": 10,
            "axes.titlesize": 11,
            "legend.fontsize": 8,
            "figure.dpi": 130,
            "savefig.dpi": 300,
        }
    )


def safe_name(name: str) -> str:
    return name.replace("/", "_").replace(" ", "_")


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def dataset_dir(outdir: Path, dataset: object, *parts: str) -> Path:
    path = outdir / "dataset" / safe_name(str(dataset))
    for part in parts:
        path /= part
    return ensure_dir(path)


def baseline_map(df: pd.DataFrame) -> Dict[Tuple[str, str], pd.Series]:
    mask = df["method"] == "baseline"
    if "include_sensitive" in df.columns:
        mask = mask & df["include_sensitive"].astype(bool)
    rows = df[mask]
    return {(row.dataset, row.model): row for _, row in rows.iterrows()}


def highlight_baseline(ax: plt.Axes, baseline: Dict[Tuple[str, str], pd.Series], xkey: str, ykey: str, label: str) -> None:
    for (dataset, model), row in baseline.items():
        x = row.get(xkey)
        y = row.get(ykey)
        if pd.isna(x) or pd.isna(y):
            continue
        ax.scatter(x, y, marker="X", s=140, color="#111111", edgecolor="white", linewidth=0.8)
        ax.annotate(f"Baseline {dataset} ({model})", (x, y), textcoords="offset points", xytext=(5, -10), fontsize=7)


def plot_calibration(df: pd.DataFrame, outdir: Path, baseline: Dict[Tuple[str, str], pd.Series]) -> None:
    if "test_ece_10_mean" not in df.columns:
        return
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    seen: set[str] = set()
    for _, row in df.iterrows():
        method = str(row["method"])
        style = method_style(method)
        label = method if method not in seen else ""
        ax.scatter(
            row.get("test_auroc_mean", row.get("test_auroc")),
            row.get("test_ece_10_mean", row.get("test_ece_10")),
            marker=style["marker"],
            s=60,
            color=style["color"],
            alpha=0.78,
            label=label,
        )
        seen.add(method)
    highlight_baseline(ax, baseline, "test_auroc_mean", "test_ece_10_mean", "Calibration")
    ax.set_xlabel("AUROC")
    ax.set_ylabel("ECE (10 bins)")
    ax.set_title("Calibration vs utility")
    ax.grid(True, alpha=0.35)
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False, ncol=1)
    fig.savefig(outdir / "global" / "calibration_vs_utility.png", bbox_inches="tight", dpi=300)
    plt.close(fig)


def plot_dataset_auroc_vs_dp(df: pd.DataFrame, outdir: Path, baseline: Dict[Tuple[str, str], pd.Series]) -> None:
    for dataset, sub in df.groupby("dataset"):
        ds_dir = dataset_dir(outdir, dataset)
        fig, ax = plt.subplots(figsize=(5.8, 4.1))
        seen: set[str] = set()
        for _, row in sub.iterrows():
            method = str(row["method"])
            style = method_style(method)
            label = method if method not in seen else ""
            ax.scatter(
                row.get("test_dp_gap_mean", row.get("test_dp_gap")),
                row.get("test_auroc_mean", row.get("test_auroc")),
                marker=style["marker"],
                s=65,
                color=style["color"],
                alpha=0.82,
                label=label,
            )
            seen.add(method)
        highlight_baseline(ax, baseline, "test_dp_gap_mean", "test_auroc_mean", dataset)
        ax.set_xlabel("DP gap (lower is better)")
        ax.set_ylabel("AUROC (higher is better)")
        ax.set_title(f"AUROC vs DP gap — {dataset}")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False)
        fig.savefig(ds_dir / "auroc_vs_dp.png", bbox_inches="tight", dpi=300)
        plt.close(fig)
def plot_dataset_delta(df: pd.DataFrame, outdir: Path) -> None:
    col = "test_cf_sensitivity_mean_mean" if "test_cf_sensitivity_mean_mean" in df.columns else "test_cf_sensitivity_mean"
    if col not in df.columns:
        return
    for dataset, sub in df.groupby("dataset"):
        ds_dir = dataset_dir(outdir, dataset)
        aggregated = sub.groupby("method", as_index=False)[col].mean()
        ordered = ordered_methods(aggregated["method"].tolist())
        data = aggregated.set_index("method").reindex(ordered)
        positions = np.arange(len(data))
        colors = [method_style(m)["color"] for m in data.index]
        fig, ax = plt.subplots(figsize=(5.6, 0.35 * len(data) + 2.2))
        ax.barh(
            positions,
            data[col].fillna(0.0),
            color=colors,
            alpha=0.85,
        )
        ax.set_yticks(positions)
        ax.set_yticklabels(data.index.tolist())
        apply_method_family_yaxis(ax, data.index.tolist())
        for tick, method in zip(ax.get_yticklabels(), data.index.tolist()):
            if method == "baseline":
                tick.set_fontweight("bold")
        ax.set_xlabel("Average Δ(x)")
        ax.set_ylabel("Method")
        ax.set_title(f"Average Δ(x) — {dataset}")
        ax.grid(True, axis="x", alpha=0.2)
        fig.savefig(ds_dir / "delta_bar.png", bbox_inches="tight", dpi=300)
        plt.close(fig)


def plot_heatmaps(df: pd.DataFrame, outdir: Path) -> None:
    metrics = ["test_dp_gap_mean", "test_eopp_gap_mean", "test_auroc_mean"]
    for model, sub in df.groupby("model"):
        heat_dir = ensure_dir(outdir / "global" / "heatmaps")
        data = sub.set_index("method")[metrics]
        ordered = ordered_methods(data.index)
        data = data.loc[ordered]
        fig, ax = plt.subplots(figsize=(4.0, 0.35 * len(data) + 1.6))
        sns.heatmap(data, annot=True, fmt=".3f", cmap="viridis_r", ax=ax, cbar_kws={"label": "Metric"})
        ax.set_title(f"Metrics heatmap — {model}")
        ax.set_xlabel("Metric")
        ax.set_ylabel("Method")
        fig.savefig(heat_dir / f"heatmap_{safe_name(model)}.png", bbox_inches="tight", dpi=300)
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Core publication figures")
    parser.add_argument("--agg", default="outputs/results_agg.csv")
    parser.add_argument("--outdir", default="outputs/plots/static")
    args = parser.parse_args()

    agg = pd.read_csv(args.agg)
    set_style()
    outdir = ensure_dir(Path(args.outdir))
    ensure_dir(outdir / "global")
    baseline = baseline_map(agg)

    plot_calibration(agg, outdir, baseline)
    plot_dataset_auroc_vs_dp(agg, outdir, baseline)
    plot_dataset_delta(agg, outdir)
    plot_heatmaps(agg, outdir)


if __name__ == "__main__":
    main()
