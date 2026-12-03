from __future__ import annotations

# pyright: reportGeneralTypeIssues=false

import argparse
from math import pi
from pathlib import Path
from typing import Any, Dict, List, Tuple, cast

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from plot_style import (
    apply_method_family_yaxis,
    method_family,
    method_palette,
    method_style,
    ordered_methods,
)


RADAR_PROFILES = [
    (
        "ml_engineer",
        "ML engineer radar",
        [
            ("test_auroc_mean", "AUROC"),
            ("test_auprc_mean", "AUPRC"),
            ("test_accuracy_mean", "Accuracy"),
            ("test_balanced_accuracy_mean", "Balanced Acc"),
            ("test_brier_mean", "Brier"),
            ("test_ece_10_mean", "ECE"),
        ],
    ),
    (
        "fairness",
        "Fairness evaluator radar",
        [
            ("test_auroc_mean", "AUROC"),
            ("test_worst_group_accuracy_mean", "Worst-group Acc"),
            ("test_dp_gap_mean", "DP gap"),
            ("test_eopp_gap_mean", "EOpp gap"),
            ("test_recall_gap_mean", "Sensitivity gap"),
            ("test_cf_sensitivity_mean_mean", "CF delta"),
        ],
    ),
    (
        "clinician",
        "Clinician radar",
        [
            ("test_auroc_mean", "AUROC"),
            ("test_precision_mean", "Precision"),
            ("test_recall_mean", "Recall"),
            ("test_specificity_mean", "Specificity"),
            ("test_npv_mean", "NPV"),
            ("test_f1_mean", "F1"),
        ],
    ),
    (
        "data_auditor",
        "Data auditor radar",
        [
            ("test_auroc_mean", "AUROC"),
            ("test_dp_gap_mean", "DP gap"),
            ("test_eodds_gap_mean", "EO gap"),
            ("test_precision_gap_mean", "Precision gap"),
            ("test_specificity_gap_mean", "Specificity gap"),
            ("test_ece_10_mean", "ECE"),
        ],
    ),
]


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
    mapping: Dict[Tuple[str, str], pd.Series] = {}
    for _, row in rows.iterrows():
        mapping[(str(row.dataset), str(row.model))] = row
    return mapping


def compute_delta_frame(df: pd.DataFrame, baseline: Dict[Tuple[str, str], pd.Series]) -> pd.DataFrame:
    frame = df.copy()

    def _coerce(value: Any) -> float:
        try:
            return float(value)
        except (TypeError, ValueError):
            return np.nan

    def delta(row: pd.Series, key: str) -> float:
        base = baseline.get((str(row["dataset"]), str(row["model"])))
        if base is None:
            return np.nan
        base_val = _coerce(base.get(key, np.nan))
        target_val = _coerce(row.get(key, np.nan))
        if np.isnan(base_val) or np.isnan(target_val):
            return np.nan
        return target_val - base_val

    frame["delta_auroc"] = [delta(row, "test_auroc_mean") for _, row in frame.iterrows()]
    frame["delta_dp"] = [delta(row, "test_dp_gap_mean") for _, row in frame.iterrows()]
    frame["delta_eo"] = [delta(row, "test_eopp_gap_mean") for _, row in frame.iterrows()]
    frame["delta_cf"] = [delta(row, "test_cf_sensitivity_mean_mean") for _, row in frame.iterrows()]
    frame["delta_precision"] = [delta(row, "test_precision_gap_mean") if "test_precision_gap_mean" in row else np.nan for _, row in frame.iterrows()]
    frame["delta_recall"] = [delta(row, "test_recall_gap_mean") if "test_recall_gap_mean" in row else np.nan for _, row in frame.iterrows()]
    return frame


def plot_dataset_boxplots(results: pd.DataFrame, outdir: Path, palette: Dict[str, Tuple[float, float, float]]) -> None:
    metrics = [
        ("test_dp_gap", "DP gap"),
        ("test_eopp_gap", "EO gap"),
        ("test_auroc", "AUROC"),
    ]
    for dataset, subset in results.groupby("dataset"):
        ds_dir = dataset_dir(outdir, dataset, "boxplots")
        subset = subset.copy()
        subset["method"] = subset["method"].astype(str)
        order = ordered_methods([str(m) for m in subset["method"].unique().tolist()])
        pal = {m: palette.get(m, method_style(m)["color"]) for m in order}
        subset["method"] = pd.Categorical(subset["method"], categories=order, ordered=True)
        for col, label in metrics:
            if col not in subset.columns:
                continue
            fig, ax = plt.subplots(figsize=(6.2, 0.45 * len(order) + 2.2))
            try:
                sns.boxplot(
                    data=subset, x=col, y="method", hue="method",
                    order=order, hue_order=order, palette=pal,
                    orient="h", legend=False, ax=ax,
                )
            except (UnboundLocalError, TypeError):
                # seaborn 0.13.x boxplot bug; fall back to plain boxplot
                box_data = [
                    subset.loc[subset["method"] == m, col].dropna().to_numpy()
                    for m in order
                ]
                bp = ax.boxplot(box_data, vert=False, patch_artist=True, tick_labels=order)
                for patch, m in zip(bp["boxes"], order):
                    patch.set_facecolor(pal.get(m, "#cccccc"))
            ax.set_title(f"{label} distribution — {dataset}")
            ax.set_xlabel(label)
            ax.set_ylabel("Method")
            ax.grid(True, axis="x", alpha=0.25)
            ax.set_yticks(range(len(order)))
            ax.set_yticklabels(order)
            apply_method_family_yaxis(ax, order)
            for tick in ax.get_yticklabels():
                if tick.get_text() == "baseline":
                    tick.set_fontweight("bold")
            ax.legend([], [], frameon=False)
            fig.savefig(ds_dir / f"{col}_boxplot.png", bbox_inches="tight", dpi=300)
            plt.close(fig)


def plot_dataset_violins(results: pd.DataFrame, outdir: Path, palette: Dict[str, Tuple[float, float, float]]) -> None:
    metrics = [
        ("test_dp_gap", "DP gap"),
        ("test_eopp_gap", "EO gap"),
        ("test_auroc", "AUROC"),
    ]
    for dataset, subset in results.groupby("dataset"):
        ds_dir = dataset_dir(outdir, dataset, "violins")
        subset = subset.copy()
        subset["method"] = subset["method"].astype(str)
        order = ordered_methods([str(m) for m in subset["method"].unique().tolist()])
        pal = {m: palette.get(m, method_style(m)["color"]) for m in order}
        subset["method"] = pd.Categorical(subset["method"], categories=order, ordered=True)
        for col, label in metrics:
            if col not in subset.columns:
                continue
            fig, ax = plt.subplots(figsize=(6.0, 0.45 * len(order) + 2.2))
            violin_kw: Dict[str, Any] = dict(
                data=subset, x=col, y="method", hue="method",
                order=order, hue_order=order,
                palette=pal, orient="h", cut=0, legend=False, ax=ax,
            )
            # seaborn 0.13+ renamed scale -> density_norm
            if hasattr(sns, "__version__") and tuple(int(x) for x in sns.__version__.split(".")[:2]) >= (0, 13):
                violin_kw["density_norm"] = "width"
            else:
                violin_kw["scale"] = "width"
            sns.violinplot(**violin_kw)
            ax.set_title(f"{label} violin — {dataset}")
            ax.set_xlabel(label)
            ax.set_ylabel("Method")
            ax.set_yticks(range(len(order)))
            ax.set_yticklabels(order)
            apply_method_family_yaxis(ax, order)
            fig.savefig(ds_dir / f"{col}_violin.png", bbox_inches="tight", dpi=300)
            plt.close(fig)


def plot_dataset_scatter(results: pd.DataFrame, outdir: Path, palette: Dict[str, Tuple[float, float, float]]) -> None:
    for dataset, subset in results.groupby("dataset"):
        ds_dir = dataset_dir(outdir, dataset, "scatter")
        fig, ax = plt.subplots(figsize=(5.8, 4.0))
        seen: set[str] = set()
        for _, row in subset.iterrows():
            method = str(row["method"])
            style = method_style(method)
            label = method if method not in seen else ""
            ax.scatter(
                row.get("test_dp_gap"),
                row.get("test_auroc"),
                marker=style["marker"],
                color=style["color"],
                alpha=0.75,
                s=60,
                label=label,
            )
            seen.add(method)
        ax.set_xlabel("DP gap")
        ax.set_ylabel("AUROC")
        ax.set_title(f"AUROC vs DP — {dataset}")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False)
        fig.savefig(ds_dir / "auroc_vs_dp_scatter.png", bbox_inches="tight", dpi=300)
        plt.close(fig)


def plot_heatmaps(delta: pd.DataFrame, outdir: Path, palette: Dict[str, Tuple[float, float, float]]) -> None:
    metrics = ["delta_auroc", "delta_dp", "delta_eo", "delta_cf", "delta_precision", "delta_recall"]
    for dataset, subset in delta.groupby("dataset"):
        heat_dir = dataset_dir(outdir, dataset, "heatmaps")
        data = subset.groupby("method")[metrics].mean(numeric_only=True)
        order = ordered_methods([str(m) for m in data.index.tolist()])
        data = data.loc[order]
        fig, ax = plt.subplots(figsize=(4.8, 0.35 * len(order) + 1.8))
        sns.heatmap(data, cmap="coolwarm", center=0.0, annot=True, fmt="+.3f", ax=ax)
        ax.set_title(f"Delta metrics vs baseline — {dataset}")
        ax.set_xlabel("Metric")
        ax.set_ylabel("Method")
        fig.savefig(heat_dir / "delta_heatmap.png", bbox_inches="tight", dpi=300)
        plt.close(fig)


def plot_radars(agg: pd.DataFrame, baseline: Dict[Tuple[str, str], pd.Series], outdir: Path, palette: Dict[str, Tuple[float, float, float]]) -> None:
    agg = agg.copy()
    agg["test_precision"] = agg.get("test_precision_mean", agg.get("test_precision"))
    agg["test_recall"] = agg.get("test_recall_mean", agg.get("test_recall"))
    agg["test_specificity"] = agg.get("test_specificity_mean", agg.get("test_specificity"))
    agg["test_npv"] = agg.get("test_npv_mean", agg.get("test_npv"))
    agg["test_f1"] = agg.get("test_f1_mean", agg.get("test_f1"))
    agg["test_worst_group_accuracy_mean"] = agg.get("test_worst_group_accuracy_mean", agg.get("test_worst_group_accuracy"))

    for dataset, subset in agg.groupby("dataset"):
        ds_dir = dataset_dir(outdir, dataset, "radar")
        method_stats = subset.groupby("method").mean(numeric_only=True).reset_index()
        methods = ordered_methods([str(m) for m in method_stats["method"].unique().tolist()])[:8]
        for profile_key, title, metric_list in RADAR_PROFILES:
            if not metric_list:
                continue
            angles = np.linspace(0, 2 * pi, len(metric_list), endpoint=False)
            angles = np.concatenate([angles, [angles[0]]])
            fig, ax = plt.subplots(figsize=(4.8, 4.8), subplot_kw=dict(polar=True))
            for method in methods:
                row = method_stats[method_stats["method"] == method]
                if row.empty:
                    continue
                row = row.iloc[0]
                values = []
                for metric_key, _label in metric_list:
                    values.append(float(row.get(metric_key, np.nan)))
                values = np.array(values)
                if np.isnan(values).all():
                    continue  # skip methods with no data
                # Impute missing metrics with the column median rather than 0
                for vi in range(len(values)):
                    if np.isnan(values[vi]):
                        col_name = metric_list[vi][0]
                        col_median = method_stats[col_name].median() if col_name in method_stats.columns else 0.0
                        values[vi] = col_median if np.isfinite(col_median) else 0.0
                values = np.concatenate([values, [values[0]]])
                style = method_style(method)
                ax.plot(
                    angles,
                    values,
                    label=method,
                    color=style["color"],
                    linestyle=style["linestyle"],
                    linewidth=style.get("linewidth", 1.2),
                    alpha=0.9,
                )
                ax.fill(angles, values, color=style["color"], alpha=0.06)
            ax.set_xticks(angles[:-1])
            labels = [lbl for _, lbl in metric_list]
            ax.set_xticklabels(labels)
            ax.set_title(f"{title} — {dataset}")
            ax.set_theta_direction(-1)
            ax.set_theta_offset(pi / 2)
            ax.legend(loc="upper right", bbox_to_anchor=(1.35, 1.05), frameon=False)
            fig.savefig(ds_dir / f"radar_{profile_key}.png", bbox_inches="tight", dpi=300)
            plt.close(fig)


def plot_pareto_curves(results: pd.DataFrame, outdir: Path, palette: Dict[str, Tuple[float, float, float]]) -> None:
    methods = results[results["method"].str.contains("cf_dro|deferral_delta", case=False, na=False)]
    if methods.empty:
        return
    for dataset, subset in methods.groupby("dataset"):
        pareto_dir = dataset_dir(outdir, dataset, "pareto")
        fig, ax = plt.subplots(figsize=(6.2, 4.2))
        for method, group_df in subset.groupby("method"):
            method = str(method)
            data = pd.DataFrame(group_df).copy()
            data["test_dp_gap"] = pd.to_numeric(data.get("test_dp_gap"), errors="coerce")
            data["test_auroc"] = pd.to_numeric(data.get("test_auroc"), errors="coerce")
            mask = data["test_dp_gap"].notna() & data["test_auroc"].notna()
            data = data[mask]
            order_idx = np.argsort(np.asarray(data["test_dp_gap"]))
            data = data.iloc[order_idx]
            style = method_style(method)
            x_vals = np.asarray(data["test_dp_gap"], dtype=float)
            y_vals = np.asarray(data["test_auroc"], dtype=float)
            if x_vals.size == 0 or y_vals.size == 0:
                continue
            ax.plot(
                x_vals,
                y_vals,
                marker=style["marker"],
                label=method,
                color=style["color"],
                linestyle=style["linestyle"],
                linewidth=style.get("linewidth", 1.4),
                alpha=0.85,
            )
        ax.set_xlabel("DP gap")
        ax.set_ylabel("AUROC")
        ax.set_title(f"Pareto curve — {dataset}")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False)
        fig.savefig(pareto_dir / "pareto.png", bbox_inches="tight", dpi=300)
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Extended publication figures")
    parser.add_argument("--results", default="outputs/results.csv")
    parser.add_argument("--agg", default="outputs/results_agg.csv")
    parser.add_argument("--outdir", default="outputs/plots/static")
    args = parser.parse_args()

    results = pd.read_csv(args.results)
    agg = pd.read_csv(args.agg)
    results["method"] = results["method"].astype(str)
    agg["method"] = agg["method"].astype(str)
    baseline = baseline_map(agg)
    palette = method_palette(results["method"].unique().tolist())

    set_style()
    outdir = ensure_dir(Path(args.outdir))
    ensure_dir(outdir / "global")

    plot_dataset_boxplots(results, outdir, palette)
    plot_dataset_violins(results, outdir, palette)
    plot_dataset_scatter(results, outdir, palette)
    delta = compute_delta_frame(agg, baseline)
    plot_heatmaps(delta, outdir, palette)
    plot_radars(agg, baseline, outdir, palette)
    plot_pareto_curves(results, outdir, palette)


if __name__ == "__main__":
    main()
