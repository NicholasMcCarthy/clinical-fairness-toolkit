from __future__ import annotations

"""Guardrail-focused tradeoff plots with method-level parameter sweeps."""

import argparse
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
import numpy as np
import pandas as pd
import seaborn as sns


def _parse_datasets(arg: Iterable[str] | None) -> List[str]:
    if arg is None:
        return []
    return [str(item) for item in arg if str(item)]


def _parse_method_param(value: str) -> Tuple[str | None, float | None]:
    """Extract the primary tunable parameter (first numeric key) from
    the method_params column, handling both JSON and legacy key=val;... formats."""
    if not value or value == "nan":
        return None, None
    # Try JSON first (current format)
    import json
    try:
        d = json.loads(value)
        if isinstance(d, dict):
            for k, v in d.items():
                try:
                    return str(k), float(v)
                except (TypeError, ValueError):
                    continue
            return None, None
    except (json.JSONDecodeError, TypeError):
        pass
    # Fallback: semicolon-delimited key=value
    parts = [piece.strip() for piece in value.split(";") if piece.strip()]
    if not parts:
        return None, None
    key, _, val = parts[0].partition("=")
    key = key.strip()
    if not key or not val:
        return None, None
    try:
        return key, float(val)
    except ValueError:
        return key, None


PARAM_SWEEP_LAYOUT = [
    [
        ("test_dp_gap", "DP gap"),
        ("test_eopp_gap", "EO gap"),
        ("test_eodds_gap", "EOdds gap"),
    ],
    [
        ("test_recall", "Sensitivity (TPR)"),
        ("test_specificity", "Specificity"),
        ("test_accuracy", "Accuracy"),
    ],
    [
        ("test_precision", "Precision (PPV)"),
        ("test_npv", "NPV"),
        ("test_f1", "F1 score"),
    ],
    [
        ("test_brier", "Brier score"),
        ("test_ece_10", "ECE@10"),
        ("test_worst_group_accuracy", "Worst-group accuracy"),
    ],
]
PARAM_SWEEP_METRICS = [metric for row in PARAM_SWEEP_LAYOUT for metric in row]
PARAM_SWEEP_COLORS = sns.color_palette("Dark2", len(PARAM_SWEEP_METRICS))
METRICS_HIGH = {
    "test_recall",
    "test_specificity",
    "test_accuracy",
    "test_precision",
    "test_npv",
    "test_f1",
    "test_worst_group_accuracy",
}
METRICS_LOW = {"test_dp_gap", "test_eopp_gap", "test_eodds_gap", "test_brier", "test_ece_10"}


NUMERIC_METRICS = {
    "test_dp_gap",
    "test_eopp_gap",
    "test_eodds_gap",
    "test_auroc",
    "test_recall",
    "test_specificity",
    "test_precision",
    "test_npv",
    "test_accuracy",
    "test_f1",
    "test_brier",
    "test_ece_10",
    "test_worst_group_accuracy",
}

def _prepare_frame(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["dataset"] = out["dataset"].astype(str)
    out["method"] = out["method"].astype(str)
    for col in NUMERIC_METRICS:
        out[col] = pd.to_numeric(out.get(col), errors="coerce")
    if "method_params" in out:
        params_series = out["method_params"].fillna("")
    else:
        params_series = pd.Series([""] * len(out), index=out.index)
    parsed = list(params_series.map(_parse_method_param))
    if not parsed:
        out["param_key"] = None
        out["param_value"] = None
        return out
    keys, values = zip(*parsed)
    out["param_key"] = list(keys)
    out["param_value"] = list(values)
    return out


def _build_palette(methods: List[str]) -> Dict[str, tuple]:
    palette = sns.color_palette("tab20", max(len(methods), 1))
    return {method: palette[idx % len(palette)] for idx, method in enumerate(methods)}


def _parse_method_params(params: str) -> Dict[str, str]:
    """Parse method_params from JSON or legacy key=val;... format."""
    parsed: Dict[str, str] = {}
    if not params or params == "nan":
        return parsed
    # Try JSON first
    import json
    try:
        d = json.loads(params)
        if isinstance(d, dict):
            return {str(k): str(v) for k, v in d.items()}
    except (json.JSONDecodeError, TypeError):
        pass
    # Fallback: semicolon-delimited
    for part in params.split(";"):
        if not part:
            continue
        key, _, value = part.partition("=")
        key = key.strip()
        value = value.strip()
        if key:
            parsed[key] = value
    return parsed


def _special_annotation(row: pd.Series) -> str:
    method = str(row.get("method", ""))
    params = _parse_method_params(str(row.get("method_params", "")))
    labels: List[str] = []
    if "_opt" in method:
        opt_metric = params.get("opt_metric")
        labels.append(f"opt({opt_metric})" if opt_metric else "opt")
    if "reject_error" in method:
        cov = params.get("coverage")
        if cov is not None:
            try:
                cov_val = float(cov)
                labels.append(f"cov={cov_val:.2f}")
            except ValueError:
                labels.append(f"cov={cov}")
        thr = params.get("score_threshold")
        if thr is not None:
            try:
                thr_val = float(thr)
                labels.append(f"thr={thr_val:.3f}")
            except ValueError:
                labels.append(f"thr={thr}")
    return " ".join(labels)


def _annotate_special_points(ax: plt.Axes, df: pd.DataFrame, x_col: str, y_col: str) -> None:
    seen: set[tuple[str, float, float, str]] = set()
    for _, row in df.iterrows():
        label = _special_annotation(row)
        if not label:
            continue
        x = row.get(x_col)
        y = row.get(y_col)
        if x is None or y is None or not np.isfinite(x) or not np.isfinite(y):
            continue
        key = (row.get("method", ""), round(float(x), 6), round(float(y), 6), label)
        if key in seen:
            continue
        ax.annotate(label, (x, y), textcoords="offset points", xytext=(4, 4), fontsize=7, color="black")
        seen.add(key)


def _scatter_plot(
    df: pd.DataFrame,
    palette: Dict[str, tuple],
    out_path: Path,
    *,
    x_col: str,
    y_col: str,
    x_label: str,
    y_label: str,
    title: str,
    baseline: Optional[Dict[str, float]] = None,
) -> None:
    if df.empty:
        return
    plt.figure(figsize=(8, 5.5))
    for method, sub in df.groupby("method"):
        plt.scatter(
            sub[x_col],
            sub[y_col],
            color=palette.get(method, "#4c78a8"),
            edgecolors="black",
            linewidth=0.4,
            s=65,
            label=method,
            alpha=0.9,
        )
    if baseline and x_col in baseline and y_col in baseline:
        plt.scatter(
            baseline[x_col],
            baseline[y_col],
            marker="*",
            s=140,
            color="black",
            label="baseline",
            edgecolors="black",
        )
    plt.xlabel(x_label)
    plt.ylabel(y_label)
    plt.title(title)
    plt.grid(True, alpha=0.3)
    plt.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False)
    plt.tight_layout()
    _annotate_special_points(plt.gca(), df, x_col, y_col)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=300)
    plt.close()


def _annotate_param_extrema(ax: Axes, sub: pd.DataFrame, color: str, x_col: str, y_col: str) -> None:
    with_params = sub[sub["param_value"].notna()]
    if with_params.empty:
        return
    sorted_rows = with_params.sort_values(by="param_value")
    picks = []
    picks.append(sorted_rows.iloc[0])
    if len(sorted_rows) >= 3:
        picks.append(sorted_rows.iloc[len(sorted_rows) // 2])
    if len(sorted_rows) >= 2:
        picks.append(sorted_rows.iloc[-1])
    param_key = sorted_rows["param_key"].dropna().iloc[0]
    used = set()
    for row in picks:
        key = (row[x_col], row[y_col])
        if key in used:
            continue
        used.add(key)
        value = row["param_value"]
        if pd.isna(value):
            continue
        label = f"{param_key}={value:.3g}"
        ax.annotate(
            label,
            (row[x_col], row[y_col]),
            textcoords="offset points",
            xytext=(5, 5),
            fontsize=7,
            color=color,
        )


def _scatter_with_fit(
    df: pd.DataFrame,
    palette: Dict[str, tuple],
    out_path: Path,
    *,
    x_col: str,
    y_col: str,
    x_label: str,
    y_label: str,
    title: str,
    baseline: Optional[Dict[str, float]] = None,
) -> None:
    if df.empty:
        return
    plt.figure(figsize=(8, 5.5))
    for method, sub in df.groupby("method"):
        color = palette.get(method, "#4c78a8")
        plt.scatter(
            sub[x_col],
            sub[y_col],
            color=color,
            edgecolors="black",
            linewidth=0.4,
            s=65,
            alpha=0.9,
            label=method,
        )
        if len(sub) >= 2:
            x_vals = sub[x_col].to_numpy()
            y_vals = sub[y_col].to_numpy()
            if np.allclose(x_vals.max(), x_vals.min()):
                continue
            coeffs = np.polyfit(x_vals, y_vals, deg=1)
            xs = np.linspace(x_vals.min(), x_vals.max(), 100)
            ys = np.polyval(coeffs, xs)
            plt.plot(xs, ys, color=color, linewidth=1.5)
            _annotate_param_extrema(plt.gca(), sub, color, x_col, y_col)
    if baseline and x_col in baseline and y_col in baseline:
        plt.scatter(
            baseline[x_col],
            baseline[y_col],
            marker="*",
            s=140,
            color="black",
            label="baseline",
            edgecolors="black",
        )
    plt.xlabel(x_label)
    plt.ylabel(y_label)
    plt.title(title)
    plt.grid(True, alpha=0.3)
    plt.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False)
    plt.tight_layout()
    _annotate_special_points(plt.gca(), df, x_col, y_col)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=300)
    plt.close()


def _kde_plot(df: pd.DataFrame, palette: Dict[str, tuple], out_path: Path, dataset: str, baseline: Optional[Dict[str, float]]) -> None:
    agg = df.groupby("method")[["test_dp_gap", "test_auroc"]].mean().dropna()
    if agg.empty:
        print(f"[plot_guardrail] No aggregated rows for dataset={dataset}; skipping KDE plot")
        return
    plt.figure(figsize=(8, 5.5))
    sns.set_theme(style="whitegrid")
    if len(agg) >= 3:
        sns.kdeplot(
            x=agg["test_dp_gap"],
            y=agg["test_auroc"],
            fill=True,
            cmap="mako",
            thresh=0.05,
            levels=12,
            bw_method="scott",
            alpha=0.85,
            warn_singular=False,
        )
    for method, row in agg.iterrows():
        plt.scatter(
            row["test_dp_gap"],
            row["test_auroc"],
            color=palette.get(method, "#333333"),
            edgecolors="black",
            linewidth=0.5,
            s=85,
            label=method,
        )
    if baseline and "test_dp_gap" in baseline and "test_auroc" in baseline:
        plt.scatter(
            baseline["test_dp_gap"],
            baseline["test_auroc"],
            color="black",
            marker="*",
            s=140,
            edgecolors="black",
            label="baseline",
        )
    plt.xlabel("Mean DP gap across seeds")
    plt.ylabel("Mean AUROC across seeds")
    plt.title(f"Method Means + KDE — {dataset}")
    plt.grid(True, alpha=0.25)
    plt.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=300)
    plt.close()


def _parameter_tradeoffs(df: pd.DataFrame, dataset: str, palette: Dict[str, tuple], out_dir: Path, baseline: Optional[Dict[str, float]]) -> None:
    sweeps = df[(df["dataset"] == dataset) & df["param_value"].notna()]
    if sweeps.empty:
        return
    for method, chunk in sweeps.groupby("method"):
        key_candidates = chunk["param_key"].dropna().unique()
        if key_candidates.size == 0:
            continue
        param_key = key_candidates[0]
        metric_cols = [col for col, _ in PARAM_SWEEP_METRICS if col in chunk.columns]
        if not metric_cols:
            continue
        agg = (
            chunk.groupby("param_value")[metric_cols]
            .agg(["mean", "std"])
            .sort_index()
        )
        if agg.empty:
            continue
        x = agg.index.to_numpy()
        fig, axes = plt.subplots(len(PARAM_SWEEP_LAYOUT), 3, figsize=(12, 13), sharex=True)
        axes_flat = axes.flatten()
        default_color = palette.get(method, "#1f77b4")
        flat_metrics = PARAM_SWEEP_METRICS
        for ax, (metric, label) in zip(axes_flat, flat_metrics):
            mean_key = (metric, "mean")
            std_key = (metric, "std")
            if mean_key not in agg.columns:
                ax.axis("off")
                continue
            mean_series = agg[mean_key]
            if mean_series.dropna().empty:
                ax.axis("off")
                continue
            std_series = agg[std_key] if std_key in agg.columns else pd.Series([0.0] * len(mean_series), index=mean_series.index)
            y_mean = mean_series.to_numpy()
            y_err = std_series.fillna(0).to_numpy()
            ax.plot(x, y_mean, color=default_color, marker="o", linewidth=1.6)
            ax.fill_between(x, y_mean - y_err, y_mean + y_err, color=default_color, alpha=0.15)
            if baseline and metric in baseline:
                ax.axhline(baseline[metric], color=default_color, linestyle=":", linewidth=1.0)
            ax.set_title(label)
            ax.grid(True, alpha=0.3)
            ax.set_xlabel(param_key)

        # Hide unused axes if PARAM_SWEEP_METRICS has fewer than 9 entries
        for ax in axes_flat[len(PARAM_SWEEP_METRICS):]:
            ax.axis("off")

        fig.suptitle(f"{dataset} — {method} parameter sweep", fontsize=13)
        fig.tight_layout(rect=[0, 0, 1, 0.97])
        out_dir.mkdir(parents=True, exist_ok=True)
        fname = f"param_sweep_{method.replace('/', '_')}.png"
        fig.savefig(out_dir / fname, dpi=300)
        plt.close(fig)

        combo_fig, combo_axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
        high_handles = []
        low_handles = []
        high_labels = []
        low_labels = []
        for (metric, label), color in zip(flat_metrics, PARAM_SWEEP_COLORS):
            mean_key = (metric, "mean")
            if mean_key not in agg.columns:
                continue
            series = agg[mean_key]
            if series.dropna().empty:
                continue
            ax = combo_axes[0] if metric in METRICS_HIGH else combo_axes[1]
            line = ax.plot(x, series.to_numpy(), marker="o", linewidth=1.8, color=color, label=label)
            std_key = (metric, "std")
            if std_key in agg.columns:
                ax.fill_between(
                    x,
                    series.to_numpy() - agg[std_key].fillna(0).to_numpy(),
                    series.to_numpy() + agg[std_key].fillna(0).to_numpy(),
                    color=color,
                    alpha=0.12,
                )
            if baseline and metric in baseline:
                ax.axhline(baseline[metric], color=color, linestyle=":", linewidth=1.0)
            if metric in METRICS_HIGH:
                high_handles.append(line[0])
                high_labels.append(label)
            else:
                low_handles.append(line[0])
                low_labels.append(label)
        combo_axes[0].set_ylabel("Higher-is-better metrics")
        combo_axes[1].set_ylabel("Lower-is-better metrics")
        combo_axes[1].set_xlabel(param_key)
        for ax in combo_axes:
            ax.grid(True, alpha=0.3)
        combo_axes[0].set_title(f"{dataset} — {method} (combined metrics)")
        if high_handles:
            combo_axes[0].legend(high_handles, high_labels, loc="center left", bbox_to_anchor=(1.01, 0.5))
        if low_handles:
            combo_axes[1].legend(low_handles, low_labels, loc="center left", bbox_to_anchor=(1.01, 0.5))
        combo_fig.tight_layout()
        combo_fig.savefig(out_dir / f"param_sweep_{method.replace('/', '_')}_combined.png", dpi=300)
        plt.close(combo_fig)


def _plot_for_dataset(df: pd.DataFrame, dataset: str, outdir: Path, baseline: Optional[Dict[str, float]]) -> None:
    subset = df[df["dataset"] == dataset]
    if subset.empty:
        print(f"[plot_guardrail] No rows found for dataset={dataset}; skipping")
        return
    subset = subset.sort_values("method")
    palette = _build_palette(subset["method"].unique().tolist())
    ds_out = outdir / dataset
    ds_out.mkdir(parents=True, exist_ok=True)

    _scatter_plot(
        subset.dropna(subset=["test_dp_gap", "test_auroc"]),
        palette,
        ds_out / "dp_vs_auroc_scatter.png",
        x_col="test_dp_gap",
        y_col="test_auroc",
        x_label="DP gap (lower is better)",
        y_label="AUROC (higher is better)",
        title=f"AUROC vs DP gap — {dataset}",
        baseline=baseline,
    )
    _scatter_with_fit(
        subset.dropna(subset=["test_dp_gap", "test_auroc"]),
        palette,
        ds_out / "dp_vs_auroc_with_fit.png",
        x_col="test_dp_gap",
        y_col="test_auroc",
        x_label="DP gap (lower is better)",
        y_label="AUROC (higher is better)",
        title=f"AUROC vs DP gap (fitted) — {dataset}",
        baseline=baseline,
    )
    _scatter_plot(
        subset.dropna(subset=["test_eodds_gap", "test_auroc"]),
        palette,
        ds_out / "auroc_vs_eodds_scatter.png",
        x_col="test_eodds_gap",
        y_col="test_auroc",
        x_label="Equalized-Odds gap",
        y_label="AUROC",
        title=f"AUROC vs Equalized-Odds gap — {dataset}",
        baseline=baseline,
    )
    _scatter_with_fit(
        subset.dropna(subset=["test_eodds_gap", "test_auroc"]),
        palette,
        ds_out / "auroc_vs_eodds_with_fit.png",
        x_col="test_eodds_gap",
        y_col="test_auroc",
        x_label="Equalized-Odds gap",
        y_label="AUROC",
        title=f"AUROC vs Equalized-Odds gap (fitted) — {dataset}",
        baseline=baseline,
    )
    _scatter_plot(
        subset.dropna(subset=["test_dp_gap", "test_recall"]),
        palette,
        ds_out / "tpr_vs_dp_scatter.png",
        x_col="test_dp_gap",
        y_col="test_recall",
        x_label="DP gap",
        y_label="TPR (Recall)",
        title=f"TPR vs DP gap — {dataset}",
        baseline=baseline,
    )
    _scatter_with_fit(
        subset.dropna(subset=["test_dp_gap", "test_recall"]),
        palette,
        ds_out / "tpr_vs_dp_with_fit.png",
        x_col="test_dp_gap",
        y_col="test_recall",
        x_label="DP gap",
        y_label="TPR (Recall)",
        title=f"TPR vs DP gap (fitted) — {dataset}",
        baseline=baseline,
    )
    _scatter_plot(
        subset.dropna(subset=["test_eodds_gap", "test_recall"]),
        palette,
        ds_out / "tpr_vs_eodds_scatter.png",
        x_col="test_eodds_gap",
        y_col="test_recall",
        x_label="Equalized-Odds gap",
        y_label="TPR (Recall)",
        title=f"TPR vs Equalized-Odds gap — {dataset}",
        baseline=baseline,
    )
    _scatter_with_fit(
        subset.dropna(subset=["test_eodds_gap", "test_recall"]),
        palette,
        ds_out / "tpr_vs_eodds_with_fit.png",
        x_col="test_eodds_gap",
        y_col="test_recall",
        x_label="Equalized-Odds gap",
        y_label="TPR (Recall)",
        title=f"TPR vs Equalized-Odds gap (fitted) — {dataset}",
        baseline=baseline,
    )
    _kde_plot(subset, palette, ds_out / "dp_vs_auroc_kde.png", dataset, baseline)
    _parameter_tradeoffs(subset, dataset, palette, ds_out / "param_sweeps", baseline)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Guardrail tradeoff plots by dataset")
    parser.add_argument("--results", default="outputs/guardrail_sweeps.csv", help="Input CSV with guardrail runs")
    parser.add_argument("--baseline-results", default="outputs/results.csv", help="CSV containing baseline rows")
    parser.add_argument("--outdir", default="outputs/plots/guardrail_sweeps", help="Output directory root")
    parser.add_argument("--datasets", nargs="*", default=None, help="Datasets to plot (defaults to all present)")
    return parser.parse_args()


def _baseline_stats(df: pd.DataFrame) -> Dict[str, Dict[str, float]]:
    stats: Dict[str, Dict[str, float]] = {}
    if df.empty:
        return stats
    base_only = df[df["method"] == "baseline"]
    for dataset, group in base_only.groupby("dataset"):
        agg = {
            col: float(group[col].mean())
            for col in NUMERIC_METRICS
            if col in group and group[col].notna().any()
        }
        if agg:
            stats[dataset] = agg
    return stats


def main() -> None:
    args = parse_args()
    df = pd.read_csv(args.results, on_bad_lines="skip")
    df = _prepare_frame(df)
    if df.empty:
        print("[plot_guardrail] No rows in results; nothing to plot")
        return
    baseline_df = pd.DataFrame()
    baseline_path = Path(args.baseline_results)
    if baseline_path.exists():
        baseline_raw = pd.read_csv(baseline_path, on_bad_lines="skip", low_memory=False)
        baseline_df = _prepare_frame(baseline_raw)
    baseline_by_dataset = _baseline_stats(baseline_df)
    requested = _parse_datasets(args.datasets)
    datasets = requested if requested else sorted(df["dataset"].unique().tolist())
    outdir = Path(args.outdir)
    sns.set_theme(style="whitegrid")
    for dataset in datasets:
        baseline = baseline_by_dataset.get(dataset)
        _plot_for_dataset(df, dataset, outdir, baseline)


if __name__ == "__main__":
    main()
