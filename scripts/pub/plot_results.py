# pyright: reportGeneralTypeIssues=false

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns
except Exception as exc:  # pragma: no cover
    raise RuntimeError(
        "Plotting requires the optional 'plots' extra. Install via pip install -e '.[plots]'"
    ) from exc

from plot_style import (
    apply_method_family_yaxis,
    method_palette,
    method_style,
    ordered_methods,
)


def _maybe_mkdir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def safe_name(name: str) -> str:
    return str(name).replace("/", "_").replace(" ", "_")


def plot_auroc_vs_dp(df: pd.DataFrame, outdir: Path) -> None:
    if df.empty:
        return
    df = df.copy()
    df["method"] = df["method"].astype(str)
    palette = method_palette(df["method"].unique())
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    seen: set[str] = set()
    for _, row in df.iterrows():
        method = str(row["method"])
        style = method_style(method)
        label = method if method not in seen else ""
        ax.scatter(
            row.get("test_dp_gap"),
            row.get("test_auroc"),
            marker=style["marker"],
            color=palette.get(method, style["color"]),
            edgecolor=style.get("edgecolor", "black"),
            linewidth=0.5,
            s=70,
            label=label,
            alpha=0.8,
        )
        seen.add(method)
    ax.set_title("AUROC vs Demographic Parity Gap")
    ax.set_xlabel("DP gap (lower is better)")
    ax.set_ylabel("AUROC (higher is better)")
    ax.grid(True, alpha=0.35)
    if seen:
        ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False)
    fig.tight_layout()
    fig.savefig(outdir / "auroc_vs_dp.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_eopp_bars(df: pd.DataFrame, outdir: Path) -> None:
    for dataset, sub in df.groupby("dataset"):
        if "test_eopp_gap" not in sub.columns:
            continue
        agg = (
            sub.assign(method=sub["method"].astype(str))
            .groupby("method", as_index=False)["test_eopp_gap"]
            .mean()
        )
        order = ordered_methods([str(m) for m in agg["method"].tolist()])
        data = agg.set_index("method").reindex(order)
        positions = range(len(order))
        colors = [method_style(m)["color"] for m in order]
        fig, ax = plt.subplots(figsize=(6.5, 0.45 * len(order) + 1.5))
        ax.barh(positions, data["test_eopp_gap"], color=colors, alpha=0.85)
        ax.set_yticks(list(positions))
        ax.set_yticklabels(order)
        apply_method_family_yaxis(ax, order)
        ax.set_title(f"Equal Opportunity Gap — {dataset}")
        ax.set_xlabel("EO gap")
        ax.set_ylabel("Method")
        ax.grid(True, axis="x", alpha=0.2)
        ax.axvline(0.0, color="#666666", linewidth=0.8, linestyle="--")
        fig.tight_layout()
        fig.savefig(outdir / f"eopp_gap_{safe_name(str(dataset))}.png", dpi=300, bbox_inches="tight")
        plt.close(fig)


def plot_delta_means(df: pd.DataFrame, outdir: Path) -> None:
    delta_col = None
    for candidate in ("test_cf_sensitivity_mean", "test_cf_sensitivity_mean_mean"):
        if candidate in df.columns:
            delta_col = candidate
            break
    if delta_col is None:
        return
    sub = df.dropna(subset=[delta_col]).copy()
    if sub.empty:
        return
    agg = (
        sub.assign(method=sub["method"].astype(str))
        .groupby("method", as_index=False)[delta_col]
        .mean()
    )
    order = ordered_methods([str(m) for m in agg["method"].tolist()])
    data = agg.set_index("method").reindex(order)
    positions = range(len(order))
    colors = [method_style(m)["color"] for m in order]
    fig, ax = plt.subplots(figsize=(6.5, 0.45 * len(order) + 1.5))
    ax.barh(positions, data[delta_col], color=colors, alpha=0.85)
    ax.set_yticks(list(positions))
    ax.set_yticklabels(order)
    apply_method_family_yaxis(ax, order)
    ax.set_title("Average Δ(x) by method")
    ax.set_xlabel("Mean Δ")
    ax.set_ylabel("Method")
    ax.grid(True, axis="x", alpha=0.2)
    fig.tight_layout()
    fig.savefig(outdir / "delta_mean.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate high-level plots from results.csv")
    parser.add_argument("--results", default="outputs/results.csv")
    parser.add_argument("--outdir", default="outputs/plots/static")
    parser.add_argument("--datasets", nargs="*", help="Subset datasets")
    parser.add_argument("--methods", nargs="*", help="Subset methods")
    args = parser.parse_args()

    path = Path(args.results)
    if not path.exists():
        raise FileNotFoundError(f"Results file not found: {path}")
    df = pd.read_csv(path)
    if args.datasets:
        df = pd.DataFrame(df[df["dataset"].isin(args.datasets)])
    if args.methods:
        df = pd.DataFrame(df[df["method"].isin(args.methods)])

    outdir = Path(args.outdir)
    _maybe_mkdir(outdir)

    if df.empty:
        print("No rows to plot after filtering")
        return

    sns.set_theme(style="whitegrid")
    plot_auroc_vs_dp(df, outdir)
    plot_eopp_bars(df, outdir)
    plot_delta_means(df, outdir)
    print(f"Plots saved to {outdir}")


if __name__ == "__main__":
    main()
