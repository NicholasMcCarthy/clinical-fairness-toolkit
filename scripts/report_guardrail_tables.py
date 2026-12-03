# pyright: reportGeneralTypeIssues=false, reportAttributeAccessIssue=false, reportCallIssue=false, reportArgumentType=false
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, cast

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pandas.plotting import table as mpl_table


STATUS_ORDER: Dict[str, int] = {
    "ok": 0,
    "skipped_aif360": 1,
    "skipped_fairlearn": 2,
    "skipped_degenerate": 3,
    "failed": 4,
}


def _classify_status(row: pd.Series) -> str:
    if row.get("test_method_skipped_missing_aif360") is True:
        return "skipped_aif360"
    if row.get("test_method_skipped_missing_fairlearn") is True:
        return "skipped_fairlearn"
    if row.get("test_method_skipped_degenerate") is True:
        return "skipped_degenerate"
    if pd.isna(row.get("duration_seconds")):
        return "failed"
    return "ok"


def dedupe_results(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if "method_params" not in df.columns:
        df["method_params"] = ""
    df["method_params"] = df["method_params"].fillna("")
    if "include_sensitive" not in df.columns:
        df["include_sensitive"] = True
    df["include_sensitive"] = df["include_sensitive"].fillna(True)
    if "seed" not in df.columns:
        df["seed"] = -1
    df["seed"] = df["seed"].fillna(-1)
    df["status"] = df.apply(_classify_status, axis=1)
    df["status_rank"] = df["status"].map(
        lambda status: STATUS_ORDER.get(status, len(STATUS_ORDER))
    )
    key_cols = [
        "dataset",
        "model",
        "method",
        "method_params",
        "include_sensitive",
        "seed",
    ]
    sort_cols = key_cols + ["status_rank"]
    if "run_id" in df.columns:
        sort_cols.append("run_id")
    df = (
        df.sort_values(sort_cols)
        .drop_duplicates(subset=key_cols, keep="first")
        .drop(columns=["status_rank"])
    )
    return df


METRIC_DIRECTION = {
    "auroc": True,
    "auprc": True,
    "dp_gap": False,
    "eopp_gap": False,
    "eodds_gap": False,
    "precision_gap": False,
    "recall_gap": False,
    "f1": True,
    "precision": True,
    "recall": True,
    "specificity": True,
    "brier": False,
    "ece_10": False,
    "coverage": True,
    "FairnessScore": False,
    "ClinicalScore": True,
    "CalibrationScore": True,
    "FairnessClinicalScore": True,
}

METHOD_FAMILY = {
    "baseline": "baseline",
    "reweight_group": "reweight",
    "reweight_group_label": "reweight",
    "reweight_aif360": "reweight",
    "fairlearn_dp": "fairlearn",
    "fairlearn_eopp": "fairlearn",
    "fairlearn_eodds": "fairlearn",
    "fairlearn_equalized_odds": "fairlearn",
    "fairlearn_demographic_parity": "fairlearn",
    "thresh_eopp": "fairlearn",
    "aif360_dp": "aif360",
    "aif360_eopp": "aif360",
    "aif360_eodds": "aif360",
    "aif360_eodds_lp": "aif360",
    "aif360_calibrated_eodds": "aif360",
    "aif360_equalized_odds": "aif360",
    "aif360_calibrated_eq_odds": "aif360",
    "aif360_reject_option": "aif360",
    "postproc_dp": "postproc",
    "postproc_eopp": "postproc",
    "postproc_eodds": "postproc",
    "postproc_cost_sensitive": "postproc",
    "postproc_dp_randomized": "postproc",
    "postproc_dp_slack": "postproc",
    "postproc_dp_slack_opt": "postproc",
    "postproc_eo_randomized": "postproc",
    "postproc_eo_slack": "postproc",
    "postproc_eo_slack_opt": "postproc",
    "postproc_eodds_randomized": "postproc",
    "postproc_eodds_slack": "postproc",
    "postproc_eodds_slack_opt": "postproc",
    "postproc_min_npv": "postproc",
    "postproc_min_ppv": "postproc",
    "postproc_min_sensitivity": "postproc",
    "postproc_min_specificity": "postproc",
    "deferral_delta": "deferral",
    "deferral_error_risk": "deferral",
    "deferral_uncertainty": "deferral",
    "reject_high_delta": "deferral",
    "reject_high_delta_cascade": "deferral",
    "reject_high_error_risk": "deferral",
    "reject_high_fp_risk": "deferral",
    "postproc_eo_reject_error": "deferral",
    "postproc_eo_reject_error_opt": "deferral",
    "postproc_eodds_reject_error": "deferral",
    "postproc_eodds_reject_error_opt": "deferral",
    "postproc_dp_reject_error": "deferral",
    "postproc_dp_reject_error_opt": "deferral",
    "postproc_eo_slack_reject_error": "deferral",
    "postproc_eo_slack_reject_error_opt": "deferral",
    "postproc_eodds_slack_reject_error": "deferral",
    "postproc_eodds_slack_reject_error_opt": "deferral",
    "postproc_dp_slack_reject_error": "deferral",
    "postproc_dp_slack_reject_error_opt": "deferral",
    "postproc_min_sensitivity_reject_error": "deferral",
    "cf_swap_majority": "counterfactual",
    "cf_avg_uniform": "counterfactual",
    "cf_avg_empirical": "counterfactual",
    "cf_avg_conditional": "counterfactual",
    "cf_avg_conditional_logit": "counterfactual",
    "cf_avg": "counterfactual",
    "cf_swap": "counterfactual",
    "cf_dro_kl": "counterfactual",
    "cf_dro_kl_constrained": "counterfactual",
    "cf_worstcase_min": "counterfactual",
    "cf_sensitivity": "counterfactual",
    "cf_avg_learned": "counterfactual",
    "cf_avg_uniform_logit": "counterfactual",
    "cf_avg_empirical_logit": "counterfactual",
    "reject_high_delta": "deferral",
    "reject_high_delta_cascade": "deferral",
    "reject_high_error_risk": "deferral",
    "reject_high_fp_risk": "deferral",
}

FAMILY_PALETTE = {
    "baseline": "#274060",
    "reweight": "#4E89AE",
    "fairlearn": "#4E89AE",
    "aif360": "#A267AC",
    "postproc": "#E9C46A",
    "counterfactual": "#84A98C",
    "deferral": "#F4A896",
    "other": "#8A8A8A",
}

METRICS_RAW = [
    "test_auroc",
    "test_auprc",
    "test_dp_gap",
    "test_eopp_gap",
    "test_eodds_gap",
    "test_precision_gap",
    "test_recall_gap",
    "test_f1",
    "test_precision",
    "test_recall",
    "test_specificity",
    "test_brier",
    "test_ece_10",
    "test_coverage",
]

FAIRNESS_COLS = [
    "test_dp_gap",
    "test_eopp_gap",
    "test_eodds_gap",
    "test_precision_gap",
    "test_recall_gap",
]

CLINICAL_COLS = ["test_recall", "test_precision", "test_f1", "test_auprc"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate guardrail score tables")
    parser.add_argument("--results", default="outputs/results.csv", help="Path to results.csv")
    parser.add_argument("--dataset", required=True, help="Dataset name to summarize")
    parser.add_argument("--outdir", default="outputs/tables", help="Directory for outputs")
    parser.add_argument(
        "--sort-metrics",
        nargs="*",
        default=["FairnessClinicalScore", "FairnessScore", "ClinicalScore"],
        help="Which metrics to sort tables by",
    )
    parser.add_argument(
        "--drop-methods",
        nargs="*",
        default=["cf_dro_kl"],
        help="Method names to exclude before summarizing",
    )
    return parser.parse_args()


def normalize(series: pd.Series) -> pd.Series:
    ser = series.astype(float)
    if ser.isna().all():
        return pd.Series(0.5, index=ser.index)
    ser = ser.fillna(ser.mean())
    rng = ser.max() - ser.min()
    if not np.isfinite(rng) or rng == 0:
        return pd.Series(0.5, index=ser.index)
    return (ser - ser.min()) / rng


def compute_scores(df: pd.DataFrame) -> None:
    fairness_vals = df[FAIRNESS_COLS].abs()
    df["FairnessScore"] = fairness_vals.mean(axis=1)
    df["ClinicalScore"] = df[CLINICAL_COLS].mean(axis=1)
    brier_norm = normalize(cast(pd.Series, df["test_brier"]))
    ece_norm = normalize(cast(pd.Series, df["test_ece_10"]))
    df["CalibrationScore"] = 1.0 - (brier_norm + ece_norm) / 2.0
    fairness_norm = 1.0 - normalize(df["FairnessScore"])
    clinical_norm = normalize(df["ClinicalScore"])
    calib_norm = normalize(df["CalibrationScore"])
    df["FairnessClinicalScore"] = 0.4 * clinical_norm + 0.4 * fairness_norm + 0.2 * calib_norm


def build_styling_tables(
    table: pd.DataFrame,
    metrics: List[str],
    metric_dirs: List[bool],
    method_family_map: Dict[str, str],
) -> tuple[pd.DataFrame, List[str]]:
    css = pd.DataFrame("", index=table.index, columns=table.columns)

    def baseline_styles(df: pd.DataFrame) -> pd.DataFrame:
        out = pd.DataFrame("", index=df.index, columns=df.columns)
        if "baseline" in df.index:
            out.loc["baseline", :] = (
                "font-weight:bold; text-decoration:underline; background-color:black; color:white;"
            )
        return out

    def highlight_extremes(df: pd.DataFrame, cols: List[str], directions: List[bool]) -> pd.DataFrame:
        out = pd.DataFrame("", index=df.index, columns=df.columns)
        pale_green = "#d7fdd7"
        pale_red = "#fdd7d7"
        soft_green = "#7DA96B"
        soft_red = "#C97B7B"
        for col, top_is_good in zip(cols, directions):
            if col not in df.columns:
                continue
            series = cast(pd.Series, df[col])
            numeric = cast(pd.Series, pd.to_numeric(series, errors="coerce"))
            if numeric.isna().all():
                continue
            total = len(numeric)
            if total == 0:
                continue
            ranks = numeric.rank(method="min", ascending=not top_is_good)
            top_k = min(3, total)
            bottom_k = min(3, total)
            if top_k > 0:
                out.loc[ranks <= top_k, col] = f"background-color:{pale_green};"
            if bottom_k > 0:
                threshold = total - bottom_k + 1
                out.loc[ranks >= threshold, col] = f"background-color:{pale_red};"
            out.loc[ranks == 1, col] = f"background-color:{soft_green};"
            out.loc[ranks == len(numeric), col] = f"background-color:{soft_red};"
        return out

    base_css = baseline_styles(table)
    extreme_css = highlight_extremes(table, metrics, metric_dirs)
    for idx in table.index:
        for col in table.columns:
            css.loc[idx, col] = " ".join(filter(None, [base_css.loc[idx, col], extreme_css.loc[idx, col]])).strip()

    row_styles: List[str] = []
    for method in table.index:
        family = method_family_map.get(method, "other")
        color = FAMILY_PALETTE.get(family, "#666666")
        text_color = "white" if method == "baseline" else "black"
        weight = "bold" if method == "baseline" else "normal"
        row_styles.append(f"background-color:{color};color:{text_color};font-weight:{weight};")

    return css, row_styles


def extract_css_value(css: str, prop: str, default: str = "") -> str:
    if not css:
        return default
    target = prop.lower()
    for part in css.split(";"):
        part = part.strip()
        if not part:
            continue
        key, _, value = part.partition(":")
        if key.strip().lower() == target:
            return value.strip()
    return default


def save_table_image(
    table: pd.DataFrame,
    css: pd.DataFrame,
    row_styles: List[str],
    out_path: Path,
    dpi: int = 300,
) -> None:
    if table.empty:
        return
    display_df = table.apply(
        lambda col: col.map(lambda x: f"{x:.3f}" if isinstance(x, (int, float, np.floating)) else x)
    )
    nrows, ncols = display_df.shape
    fig_w = max(12, 1.0 * ncols)
    fig_h = max(4.5, 0.55 * nrows)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=dpi)
    ax.axis("off")
    tbl = mpl_table(ax, display_df, loc="center", cellLoc="center")
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(10)
    tbl.scale(1.1, 1.45)
    header_color = "#ffffff"
    header_text = "#000000"
    header_fontsize = 12
    body_fontsize = 10
    plt.subplots_adjust(top=0.92, bottom=0.05)
    for (i, j), cell in tbl._cells.items():
        cell.set_edgecolor("#BBBBBB")
        if i == 0 and j >= 0:
            cell.set_facecolor(header_color)
            cell.get_text().set_color(header_text)
            cell.get_text().set_weight("bold")
            cell.get_text().set_rotation(45)
            cell.get_text().set_rotation_mode("anchor")
            cell.get_text().set_fontsize(header_fontsize)
            cell.get_text().set_ha("center")
            cell.get_text().set_va("center")
            cell.PAD = 0.08
            cell.set_height(cell.get_height() * 1.6)
        elif j == -1 and i > 0:
            style = row_styles[i - 1]
            bg = extract_css_value(style, "background-color", "#f0f0f0")
            fg = extract_css_value(style, "color", "black")
            weight = "bold" if "font-weight:bold" in style else "normal"
            cell.set_facecolor(bg)
            cell.get_text().set_color(fg)
            cell.get_text().set_weight(weight)
            cell.get_text().set_fontsize(body_fontsize)
            cell.set_height(cell.get_height() * 1.2)
        elif i > 0 and j >= 0:
            cell_css = css.iloc[i - 1, j]
            bg = extract_css_value(cell_css, "background-color", "#ffffff")
            fg = extract_css_value(cell_css, "color", "black")
            if bg:
                cell.set_facecolor(bg)
            if fg:
                cell.get_text().set_color(fg)
            cell.get_text().set_fontsize(body_fontsize)
            cell.set_height(cell.get_height() * 1.2)
    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def export_tables(
    table: pd.DataFrame,
    method_family_map: Dict[str, str],
    metrics: List[str],
    metric_dirs: List[bool],
    outdir: Path,
    filename: str,
) -> None:
    table.to_csv(outdir / f"{filename}.csv")
    css, row_styles = build_styling_tables(table, metrics, metric_dirs, method_family_map)
    save_table_image(table, css, row_styles, outdir / f"{filename}.png")


def write_overall_table(
    df_all: pd.DataFrame,
    metrics: List[str],
    outdir: Path,
    method_family_map: Dict[str, str],
) -> None:
    df_all = df_all.copy()
    if "seed" not in df_all.columns:
        df_all["seed"] = -1
    include_mask = df_all["include_sensitive"].astype(bool) if "include_sensitive" in df_all.columns else True
    baseline = df_all[
        (df_all["base_method"] == "baseline")
        & include_mask
    ].set_index(["dataset", "model", "seed"])
    methods = sorted(df_all["base_method"].unique())
    mean_rows = []
    std_rows = []
    for method in methods:
        method_df = df_all[df_all["base_method"] == method].set_index(["dataset", "model", "seed"])
        aligned = method_df.join(
            baseline,
            how="inner",
            lsuffix="_method",
            rsuffix="_baseline",
        )
        if aligned.empty:
            continue
        diffs = {}
        stds = {}
        for metric in metrics:
            method_col = f"{metric}_method"
            base_col = f"{metric}_baseline"
            if method_col not in aligned.columns or base_col not in aligned.columns:
                continue
            method_vals = aligned[method_col]
            base_vals = aligned[base_col]
            diff = method_vals - base_vals
            short_name = metric.replace("test_", "") if metric.startswith("test_") else metric
            higher_is_better = METRIC_DIRECTION.get(short_name, True)
            if not higher_is_better:
                diff = -diff
            diff = diff.dropna()
            if diff.empty:
                continue
            diffs[short_name] = diff.mean()
            stds[short_name] = diff.std(ddof=0)
        if diffs:
            mean_rows.append(pd.Series(diffs, name=method))
            std_rows.append(pd.Series(stds, name=method))
    if not mean_rows:
        return
    mean_df = pd.DataFrame(mean_rows)
    std_df = pd.DataFrame(std_rows).reindex(mean_df.index)
    csv_df = pd.concat({"mean": mean_df, "std": std_df}, axis=1)
    csv_df.to_csv(outdir / "overall_improvements.csv")
    sort_metric = "FairnessClinicalScore" if "FairnessClinicalScore" in mean_df.columns else mean_df.columns[0]
    ascending = not METRIC_DIRECTION.get(sort_metric, True)
    mean_df = mean_df.sort_values(sort_metric, ascending=ascending)
    std_df = std_df.reindex(mean_df.index)
    display_df = mean_df.copy()
    for col in mean_df.columns:
        def _format_cell(val, std):
            if pd.isna(val):
                return ""
            base = f"{val:+.3f}"
            if pd.isna(std) or np.isclose(std, 0.0):
                return base
            return f"{base}\nσ={std:.3f}"

        display_df[col] = [
            _format_cell(mean_df.loc[idx, col], std_df.loc[idx, col])
            for idx in mean_df.index
        ]
    css, row_styles = build_styling_tables(
        display_df,
        list(mean_df.columns),
        [True] * len(mean_df.columns),
        {method: method_family_map.get(method, "other") for method in display_df.index},
    )
    save_table_image(display_df, css, row_styles, outdir / "overall_improvements.png")


def main() -> None:
    args = parse_args()
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    try:
        results_raw = pd.read_csv(args.results, low_memory=False)
    except Exception:
        results_raw = pd.read_csv(args.results, engine="python", on_bad_lines="warn")
    results = dedupe_results(results_raw)
    results["base_method"] = results["method"]
    compute_scores(results)
    if args.drop_methods:
        results = results[~results["base_method"].isin(args.drop_methods)].copy()
    results["method_family"] = results["base_method"].map(METHOD_FAMILY).fillna("other")

    df = results[results["dataset"] == args.dataset].copy()
    if df.empty:
        raise ValueError(f"No rows for dataset {args.dataset}")
    df["method_family"] = df["base_method"].map(METHOD_FAMILY).fillna("other")
    nice_names = {col: col.replace("test_", "") for col in METRICS_RAW}
    df["method"] = df["base_method"]
    df = df.rename(columns=nice_names)
    df.rename(
        columns={
            "brier": "brier",
            "ece_10": "ece_10",
            "coverage": "coverage",
        },
        inplace=True,
    )
    renamed_metrics = [nice_names[m] for m in METRICS_RAW]
    metrics = renamed_metrics + ["FairnessScore", "ClinicalScore", "CalibrationScore", "FairnessClinicalScore"]
    metrics = [m for m in metrics if m in df.columns]
    metric_dirs = [METRIC_DIRECTION.get(m, True) for m in metrics]
    method_family_map = df[["method", "method_family"]].drop_duplicates().set_index("method")["method_family"].to_dict()
    display_to_base = df[["method", "base_method"]].drop_duplicates().set_index("method")["base_method"].to_dict()
    grouped = df.groupby("method")[metrics].mean()
    grouped = grouped.apply(pd.to_numeric, errors="coerce")

    for sort_metric in args.sort_metrics:
        if sort_metric not in grouped.columns:
            continue
        ascending = not METRIC_DIRECTION.get(sort_metric, True)
        table = grouped.sort_values(sort_metric, ascending=ascending).round(4)
        if "coverage" in table.columns:
            table.loc[:, "coverage"] = table["coverage"].fillna(100)
        export_tables(
            table,
            method_family_map,
            metrics,
            metric_dirs,
            outdir,
            f"{args.dataset}_{sort_metric}_full",
        )
        temp = table.copy()
        temp["base_method"] = temp.index.map(display_to_base)
        best = temp.dropna(subset=["base_method"]).sort_values(sort_metric, ascending=ascending)
        best = best.drop_duplicates("base_method")
        best = best.drop(columns=["base_method"])
        export_tables(
            best,
            method_family_map,
            metrics,
            metric_dirs,
            outdir,
            f"{args.dataset}_{sort_metric}_best",
        )

    all_metrics = METRICS_RAW + ["FairnessScore", "ClinicalScore", "CalibrationScore", "FairnessClinicalScore"]
    write_overall_table(
        results,
        all_metrics,
        outdir,
        results[["base_method", "method_family"]].drop_duplicates().set_index("base_method")["method_family"].to_dict(),
    )


if __name__ == "__main__":
    main()
