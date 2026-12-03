from __future__ import annotations

# pyright: reportGeneralTypeIssues=false

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


FAMILY_ORDER = [
    "baseline",
    "reweight",
    "threshold",
    "fairlearn",
    "aif360",
    "randomized",
    "score_repair",
    "multi_group",
    "cf_swap",
    "cf_avg",
    "cf_avg_conditional",
    "cf_dro",
    "cf_worstcase",
    "cf_sensitivity",
    "cf_transport",
    "deferral",
]

STRATEGY_ORDER = [
    "baseline",
    "reweighting",
    "threshold_postproc",
    "fairlearn",
    "aif360",
    "guardrail_postproc",
    "counterfactual",
    "counterfactual_dro",
    "deferral",
    "other",
]

METRIC_SPECS = [
    # Primary utility: AUPRC (imbalance-robust discrimination)
    {"mean": "test_auprc_mean", "ci": "test_auprc_seed_ci95", "std": "test_auprc_std", "label": "AUPRC", "slug": "auprc"},
    # Net benefit at representative threshold (clinical utility)
    {"mean": "test_net_benefit_mean", "ci": "test_net_benefit_seed_ci95", "std": "test_net_benefit_std", "label": "Net benefit", "slug": "net_benefit"},
    # Clinical operating-point rates
    {"mean": "test_precision_mean", "ci": "test_precision_seed_ci95", "std": "test_precision_std", "label": "Precision", "slug": "precision"},
    {"mean": "test_recall_mean", "ci": "test_recall_seed_ci95", "std": "test_recall_std", "label": "Recall / sensitivity", "slug": "recall"},
    {"mean": "test_specificity_mean", "ci": "test_specificity_seed_ci95", "std": "test_specificity_std", "label": "Specificity", "slug": "specificity"},
    {"mean": "test_npv_mean", "ci": "test_npv_seed_ci95", "std": "test_npv_std", "label": "NPV", "slug": "npv"},
    {"mean": "test_f1_mean", "ci": "test_f1_seed_ci95", "std": "test_f1_std", "label": "F1", "slug": "f1"},
    # Calibration
    {"mean": "test_brier_mean", "ci": "test_brier_seed_ci95", "std": "test_brier_std", "label": "Brier", "slug": "brier"},
    {"mean": "test_worst_group_accuracy_mean", "ci": "test_worst_group_accuracy_seed_ci95", "std": "test_worst_group_accuracy_std", "label": "Worst-group accuracy", "slug": "worst_group_accuracy"},
    # Fairness gaps
    {"mean": "test_dp_gap_mean", "ci": "test_dp_gap_seed_ci95", "std": "test_dp_gap_std", "label": "DP gap", "slug": "dp_gap"},
    {"mean": "test_eodds_gap_mean", "ci": "test_eodds_gap_seed_ci95", "std": "test_eodds_gap_std", "label": "EOdds gap", "slug": "eodds_gap"},
    {"mean": "test_eopp_gap_mean", "ci": "test_eopp_gap_seed_ci95", "std": "test_eopp_gap_std", "label": "EOpp gap", "slug": "eopp_gap"},
    # Supplementary discrimination (demoted from primary)
    {"mean": "test_auroc_mean", "ci": "test_auroc_seed_ci95", "std": "test_auroc_std", "label": "AUROC (suppl.)", "slug": "auroc"},
    {"mean": "test_accuracy_mean", "ci": "test_accuracy_seed_ci95", "std": "test_accuracy_std", "label": "Accuracy", "slug": "accuracy"},
    {"mean": "test_balanced_accuracy_mean", "ci": "test_balanced_accuracy_seed_ci95", "std": "test_balanced_accuracy_std", "label": "Balanced accuracy", "slug": "balanced_accuracy"},
    {"mean": "test_recall_gap_mean", "ci": "test_recall_gap_seed_ci95", "std": "test_recall_gap_std", "label": "Sensitivity gap", "slug": "sensitivity_gap"},
    {"mean": "test_specificity_gap_mean", "ci": "test_specificity_gap_seed_ci95", "std": "test_specificity_gap_std", "label": "Specificity gap", "slug": "specificity_gap"},
    {"mean": "test_precision_gap_mean", "ci": "test_precision_gap_seed_ci95", "std": "test_precision_gap_std", "label": "Precision gap", "slug": "precision_gap"},
    {"mean": "test_cf_sensitivity_mean_mean", "ci": "test_cf_sensitivity_mean_seed_ci95", "std": "test_cf_sensitivity_mean_std", "label": "CF delta", "slug": "cf_delta"},
]

COLUMN_KEY_ITEMS = [
    ("dataset", "Dataset name"),
    ("model", "Base model identifier"),
    ("method_family", "High-level method family (baseline, cf_avg, postproc, etc.)"),
    ("strategy_group", "Guardrail/counterfactual grouping used in supplementary summaries"),
    ("method", "Exact method configuration name"),
    ("uses_sensitive", "True if the run included sensitive attributes"),
    ("n_runs", "Number of random seeds aggregated"),
    ("params", "Key test-time parameters (mean values)"),
    ("auroc", "Mean AUROC on the test split"),
    ("auroc_ci", "95% confidence interval half-width for AUROC"),
    ("auprc", "Mean area under precision-recall curve"),
    ("auprc_ci", "95% CI half-width for AUPRC"),
    ("accuracy", "Overall accuracy on the test split"),
    ("accuracy_ci", "95% CI half-width for accuracy"),
    ("balanced_accuracy", "Balanced accuracy (avg sensitivity & specificity)"),
    ("balanced_accuracy_ci", "95% CI half-width for balanced accuracy"),
    ("precision", "Overall positive predictive value (PPV)"),
    ("precision_ci", "95% CI half-width for precision"),
    ("recall", "Overall recall / sensitivity (TPR)"),
    ("recall_ci", "95% CI half-width for recall"),
    ("specificity", "Overall specificity (TNR)"),
    ("specificity_ci", "95% CI half-width for specificity"),
    ("tpr", "True positive rate (TPR), equal to recall"),
    ("tpr_ci", "95% CI half-width for TPR"),
    ("fpr", "False positive rate (FPR), equal to 1 - specificity"),
    ("fpr_ci", "95% CI half-width for FPR"),
    ("npv", "Negative predictive value"),
    ("npv_ci", "95% CI half-width for NPV"),
    ("f1", "F1 score"),
    ("f1_ci", "95% CI half-width for F1"),
    ("brier", "Brier score (lower is better)"),
    ("brier_ci", "95% CI half-width for Brier score"),
    ("worst_group_accuracy", "Worst-group accuracy across sensitive groups"),
    ("worst_group_accuracy_ci", "95% CI half-width for worst-group accuracy"),
    ("dp_gap", "Mean demographic parity gap"),
    ("dp_gap_ci", "95% CI half-width for demographic parity"),
    ("eo_gap", "Mean equalized odds gap"),
    ("eo_gap_ci", "95% CI half-width for equalized odds"),
    ("eopp_gap", "Mean equal opportunity (TPR) gap"),
    ("eopp_gap_ci", "95% CI half-width for equal opportunity"),
    ("sensitivity_gap", "Mean sensitivity/TPR gap (group recall)"),
    ("sensitivity_gap_ci", "95% CI half-width for sensitivity gap"),
    ("specificity_gap", "Mean specificity gap"),
    ("specificity_gap_ci", "95% CI half-width for specificity gap"),
    ("precision_gap", "Mean precision gap (PPV disparity)"),
    ("precision_gap_ci", "95% CI half-width for precision gap"),
    ("cf_delta", "Mean counterfactual sensitivity delta(x)"),
    ("cf_delta_ci", "95% CI half-width for counterfactual sensitivity"),
]


def _ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)



def method_family(method):
    """Reuse the visual-family classification from plot_style.py for
    consistency across all publication outputs."""
    from plot_style import method_family as _pf
    return _pf(method)


def strategy_group(method):
    m = str(method).lower()
    if m == "baseline":
        return "baseline"
    if m.startswith("reweight"):
        return "reweighting"
    if m.startswith("thresh"):
        return "threshold_postproc"
    if m.startswith("fairlearn"):
        return "fairlearn"
    if m.startswith("aif360"):
        return "aif360"
    if m.startswith("postproc"):
        return "guardrail_postproc"
    if m.startswith("cf_dro"):
        return "counterfactual_dro"
    if m.startswith("cf_"):
        return "counterfactual"
    if m.startswith("deferral") or m.startswith("reject"):
        return "deferral"
    return "other"


def _method_params(row):
    params = []
    for col, value in row.items():
        col_str: str = str(col)
        if not col_str.startswith("test_method_"):
            continue
        if not col_str.endswith("_mean"):
            continue
        if pd.isna(value):
            continue
        name = col_str.replace("test_method_", "").replace("_mean", "")
        params.append(f"{name}={value:.3g}")
    return ", ".join(params)


def _coerce_float(value):
    if value is None:
        return None
    if isinstance(value, (int, float, np.floating, np.integer)):
        result = float(value)
    else:
        try:
            result = float(value)
        except (TypeError, ValueError):
            return None
    if np.isnan(result):
        return None
    return result


def _format_value(value):
    numeric = _coerce_float(value)
    if numeric is None:
        return ""
    return f"{numeric:.3f}"


def _format_ci(value):
    numeric = _coerce_float(value)
    if numeric is None:
        return ""
    return f"+/-{numeric:.3f}"


def _format_mean_std(mean, std):
    if mean is None:
        return ""
    if std is None or std == 0:
        return f"{mean:.3f}"
    return f"{mean:.3f} +/- {std:.3f}"


def _aggregate(series):
    values = np.asarray(series, dtype=float)
    flattened = np.atleast_1d(values)
    finite = flattened[np.isfinite(flattened)]
    if finite.size == 0:
        return None
    return float(finite.mean())


def _family_rank(family):
    if family in FAMILY_ORDER:
        return FAMILY_ORDER.index(family)
    return len(FAMILY_ORDER)


def _strategy_rank(group):
    if group in STRATEGY_ORDER:
        return STRATEGY_ORDER.index(group)
    return len(STRATEGY_ORDER)


def prepare_enriched_frame(df):
    enriched = df.copy()
    enriched["method_family"] = enriched["method"].apply(method_family)
    enriched["strategy_group"] = enriched["method"].apply(strategy_group)
    enriched["params"] = enriched.apply(_method_params, axis=1)
    if "include_sensitive" in enriched.columns:
        enriched["uses_sensitive"] = enriched["include_sensitive"].astype(bool)
    else:
        enriched["uses_sensitive"] = True
    return enriched


def build_main_table(df):
    rows = []
    for _, row in df.iterrows():
        record = {
            "dataset": row["dataset"],
            "model": row["model"],
            "method_family": row["method_family"],
            "strategy_group": row["strategy_group"],
            "method": row["method"],
            "uses_sensitive": bool(row["uses_sensitive"]),
            "n_runs": int(row.get("n_runs", 0) or 0),
            "params": row.get("params", ""),
        }
        for spec in METRIC_SPECS:
            mean_val = row.get(spec["mean"], np.nan)
            ci_val = row.get(spec["ci"], np.nan) if spec.get("ci") else np.nan
            record[spec["slug"]] = _format_value(mean_val)
            record[f"{spec['slug']}_ci"] = _format_ci(ci_val)
        rows.append(record)

    table = pd.DataFrame(rows)
    table["family_rank"] = table["method_family"].apply(_family_rank)
    table["strategy_rank"] = table["strategy_group"].apply(_strategy_rank)
    table = table.sort_values([
        "dataset",
        "model",
        "family_rank",
        "strategy_rank",
        "method",
    ]).reset_index(drop=True)
    return table.drop(columns=["family_rank", "strategy_rank"])


def _summarize_by_group(df, group_col):
    rows = []
    grouped = df.groupby(["dataset", "model", group_col], dropna=False)
    for (dataset, model, group_value), sub in grouped:
        record = {
            "dataset": dataset,
            "model": model,
            group_col: group_value,
            "n_methods": len(sub),
        }
        for spec in METRIC_SPECS:
            mean_val = _aggregate(sub[spec["mean"]]) if spec["mean"] in sub else None
            std_val = _aggregate(sub[spec["std"]]) if spec.get("std") and spec["std"] in sub else None
            record[spec["slug"]] = _format_mean_std(mean_val, std_val)
        rows.append(record)

    result = pd.DataFrame(rows)
    if group_col == "method_family":
        result["family_rank"] = result["method_family"].apply(_family_rank)
        sort_cols = ["dataset", "model", "family_rank"]
        result = result.sort_values(sort_cols).drop(columns=["family_rank"]) if not result.empty else result
    elif group_col == "strategy_group":
        result["strategy_rank"] = result["strategy_group"].apply(_strategy_rank)
        sort_cols = ["dataset", "model", "strategy_rank"]
        result = result.sort_values(sort_cols).drop(columns=["strategy_rank"]) if not result.empty else result
    else:
        result = result.sort_values(["dataset", "model", group_col])
    result = result.reset_index(drop=True)
    return result


def build_family_summary_table(df):
    return _summarize_by_group(df, "method_family")


def build_strategy_summary_table(df):
    return _summarize_by_group(df, "strategy_group")


def build_pareto_table(df):
    """Find the Pareto frontier: points where no other point has both lower
    DP gap AND higher AUROC (non-dominated set).  Sort by DP gap ascending
    and walk backwards from the best AUROC, keeping points whose AUROC
    is at least as high as any point with a lower DP gap."""
    records = []
    for (dataset, model), sub in df.groupby(["dataset", "model"]):
        sub = sub.dropna(subset=["test_dp_gap_mean", "test_auroc_mean"])
        if sub.empty:
            continue
        # Sort by DP gap ascending (better fairness first)
        sub = sub.sort_values("test_dp_gap_mean").reset_index(drop=True)
        # Walk from worst DP to best DP, tracking the highest AUROC seen
        # at each DP level or worse (i.e. from the right end).  A point is
        # Pareto-optimal if its AUROC equals the best AUROC among all points
        # with DP gap >= its own.
        n = len(sub)
        aurocs = sub["test_auroc_mean"].to_numpy()
        # best_auroc_from_right[i] = max(aurocs[i:])
        best_from_right = np.maximum.accumulate(aurocs[::-1])[::-1]
        frontier_mask = aurocs >= best_from_right - 1e-9
        frontier = sub[frontier_mask]
        for _, row in frontier.iterrows():
            records.append({
                "dataset": dataset,
                "model": model,
                "method": row["method"],
                "params": row.get("params", ""),
                "dp_gap": row.get("test_dp_gap_mean", np.nan),
                "auroc": row.get("test_auroc_mean", np.nan),
            })
    return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# Compact per-dataset + best-methods tables (publication appendix)
# ---------------------------------------------------------------------------

# Curated representative subset (one to two per family). Kept small on purpose
# so the per-dataset tables stay readable in the paper appendix.
CURATED_METHODS = [
    "baseline",
    "thresh_eopp",
    "postproc_dp_slack",
    "postproc_min_sensitivity",
    "postproc_min_npv",
    "cf_avg",
    "cf_worstcase_min",
    "postproc_ot_repair",
    "postproc_score_projection",
    "postproc_multicalib",
    "deferral_delta",
    "fairlearn_eopp",
    "aif360_eodds",
]

# Deprecated methods excluded from all publication tables.
_DEPRECATED = {"cf_dro_kl", "cf_dro_kl_constrained"}

# Pretty ordering for the dataset blocks.
DATASET_ORDER = [
    "adult", "compas", "folktables_acs_income", "folktables_acs_employment",
    "folktables_acs_health_insurance", "german_credit", "diabetes_uci",
    "heart_failure_clinical", "support2", "fairlearn_bank_marketing",
    "fairlearn_credit_card", "synthetic",
]

DIRECTION_SHORT = {
    "leveling_up": "up",
    "leveling_down": "down",
    "mixed": "mixed",
    "widened": "widened",
    "unchanged": "flat",
    "reordered": "reord.",
    "undetermined": "--",
}


def load_direction_map(gap_closure_path):
    """Return {(dataset, method): short_direction} for the hgb model.

    The direction is the most common *determinate* classification across
    seeds (falls back to the overall mode, then '--')."""
    import collections
    path = Path(gap_closure_path)
    if not path.exists():
        return {}
    gc = pd.read_csv(path)
    if "model" in gc.columns:
        gc = gc[gc["model"] == "hgb"]
    if "metric" in gc.columns and (gc["metric"] == "tpr").any():
        gc = gc[gc["metric"] == "tpr"]
    out = {}
    for (dataset, method), sub in gc.groupby(["dataset", "method"]):
        dirs = [d for d in sub["direction"].dropna().tolist()]
        determinate = [d for d in dirs if d != "undetermined"]
        pick = None
        if determinate:
            pick = collections.Counter(determinate).most_common(1)[0][0]
        elif dirs:
            pick = collections.Counter(dirs).most_common(1)[0][0]
        out[(dataset, method)] = DIRECTION_SHORT.get(pick, "--")
    return out


def _pretty_dataset(name):
    labels = {
        "adult": "Adult", "compas": "COMPAS",
        "folktables_acs_income": "Folktables Income",
        "folktables_acs_employment": "Folktables Employment",
        "folktables_acs_health_insurance": "Folktables Health Ins.",
        "german_credit": "German Credit", "diabetes_uci": "Diabetes (UCI)",
        "heart_failure_clinical": "Heart Failure", "support2": "SUPPORT2",
        "fairlearn_bank_marketing": "Bank Marketing",
        "fairlearn_credit_card": "Credit Card", "synthetic": "Synthetic",
    }
    return labels.get(str(name), str(name))


def _num(row, key):
    return _coerce_float(row.get(key, np.nan))


def _fmt(x, nd=3):
    return "" if x is None else f"{x:.{nd}f}"


def _fmt_delta(x, nd=3):
    if x is None:
        return ""
    sign = "+" if x >= 0 else "$-$"
    return f"{sign}{abs(x):.{nd}f}"


def _ul(cells):
    """Underline every cell in a row (baseline highlight)."""
    return [f"\\underline{{{c}}}" if c != "" else c for c in cells]


COMPACT_HEADER = [
    "Method", "AUROC", "DP", "EOdds", "EOpp", "WG acc", "Net ben.", "Dir.",
]


def build_per_dataset_compact_tex(df, direction_map, model="hgb"):
    """One grouped longtable: curated methods per dataset (means only),
    baseline row underlined."""
    sub = df[df["model"] == model]
    lines = []
    ncol = len(COMPACT_HEADER)
    colspec = "l" + "r" * (ncol - 2) + "c"
    lines.append(f"\\begin{{longtable}}{{{colspec}}}")
    lines.append("\\caption{Compact per-dataset test results (model: "
                 f"\\texttt{{{model}}}; curated method subset; seed means). "
                 "The \\underline{baseline} row is underlined in each block. "
                 "Gaps use the size floor; ``Dir.'' is the majority "
                 "gap-closure direction (up = raises the disadvantaged group). "
                 "Confidence intervals are in the supplementary CSV.}"
                 "\\label{tab:per-dataset-compact}\\\\")
    lines.append("\\toprule")
    lines.append(" & ".join(COMPACT_HEADER) + " \\\\")
    lines.append("\\midrule\\endfirsthead")
    lines.append("\\toprule " + " & ".join(COMPACT_HEADER) +
                 " \\\\ \\midrule\\endhead")
    lines.append("\\bottomrule\\endfoot")

    datasets = [d for d in DATASET_ORDER if d in set(sub["dataset"])]
    datasets += [d for d in sub["dataset"].unique() if d not in datasets]
    for dataset in datasets:
        dd = sub[sub["dataset"] == dataset]
        by_method = {r["method"]: r for _, r in dd.iterrows()}
        lines.append(f"\\midrule \\multicolumn{{{ncol}}}{{l}}"
                     f"{{\\textbf{{{_pretty_dataset(dataset)}}}}} \\\\ \\midrule")
        for method in CURATED_METHODS:
            if method not in by_method:
                continue
            row = by_method[method]
            cells = [
                method,
                _fmt(_num(row, "test_auroc_mean")),
                _fmt(_num(row, "test_dp_gap_mean")),
                _fmt(_num(row, "test_eodds_gap_mean")),
                _fmt(_num(row, "test_eopp_gap_mean")),
                _fmt(_num(row, "test_worst_group_accuracy_mean")),
                _fmt(_num(row, "test_net_benefit_mean")),
                direction_map.get((dataset, method), "--"),
            ]
            if method == "baseline":
                cells = _ul(cells)
            lines.append(" & ".join(cells) + " \\\\")
    lines.append("\\end{longtable}")
    return "\n".join(lines)


def build_best_methods_tex(df, direction_map, model="hgb", eps=0.02, topn=5):
    """Per dataset: baseline reference (underlined) + top-N methods by lowest
    equal-opportunity gap subject to AUROC >= baseline AUROC - eps."""
    sub = df[df["model"] == model]
    header = ["Method", "Params", "AUROC ($\\Delta$)", "EOpp ($\\Delta$)",
              "DP ($\\Delta$)", "Dir."]
    ncol = len(header)
    lines = []
    lines.append("\\begin{longtable}{l >{\\raggedright\\arraybackslash}p{4.2cm} l l l c}")
    lines.append("\\caption{Best methods per dataset (model: "
                 f"\\texttt{{{model}}}): top-{topn} by lowest equal-opportunity "
                 f"gap subject to AUROC within {eps:.2f} of baseline. $\\Delta$ "
                 "is relative to the \\underline{baseline} reference row "
                 "(underlined). ``Dir.'' is the gap-closure direction.}"
                 "\\label{tab:best-methods}\\\\")
    lines.append("\\toprule " + " & ".join(header) + " \\\\ \\midrule\\endfirsthead")
    lines.append("\\toprule " + " & ".join(header) + " \\\\ \\midrule\\endhead")
    lines.append("\\bottomrule\\endfoot")

    datasets = [d for d in DATASET_ORDER if d in set(sub["dataset"])]
    datasets += [d for d in sub["dataset"].unique() if d not in datasets]
    for dataset in datasets:
        dd = sub[sub["dataset"] == dataset]
        base = dd[dd["method"] == "baseline"]
        if base.empty:
            continue
        b = base.iloc[0]
        b_auroc = _num(b, "test_auroc_mean")
        b_eopp = _num(b, "test_eopp_gap_mean")
        b_dp = _num(b, "test_dp_gap_mean")
        lines.append(f"\\midrule \\multicolumn{{{ncol}}}{{l}}"
                     f"{{\\textbf{{{_pretty_dataset(dataset)}}}}} \\\\ \\midrule")
        # baseline reference row (underlined)
        base_cells = [
            "baseline", "---", _fmt(b_auroc), _fmt(b_eopp), _fmt(b_dp),
            direction_map.get((dataset, "baseline"), "--"),
        ]
        lines.append(" & ".join(_ul(base_cells)) + " \\\\")
        # candidates
        cand = dd[dd["method"] != "baseline"].copy()
        cand = cand[cand["test_auroc_mean"].apply(_coerce_float).notna()]
        if b_auroc is not None:
            cand = cand[cand["test_auroc_mean"] >= b_auroc - eps]
        cand = cand[cand["test_eopp_gap_mean"].apply(_coerce_float).notna()]
        cand = cand.sort_values("test_eopp_gap_mean").head(topn)
        for _, row in cand.iterrows():
            m = row["method"]
            au = _num(row, "test_auroc_mean")
            ep = _num(row, "test_eopp_gap_mean")
            dp = _num(row, "test_dp_gap_mean")
            params = str(row.get("params", "") or "")
            if len(params) > 60:
                params = params[:57] + "..."
            cells = [
                m,
                params if params else "---",
                f"{_fmt(au)} ({_fmt_delta(au - b_auroc if (au is not None and b_auroc is not None) else None)})",
                f"{_fmt(ep)} ({_fmt_delta(ep - b_eopp if (ep is not None and b_eopp is not None) else None)})",
                f"{_fmt(dp)} ({_fmt_delta(dp - b_dp if (dp is not None and b_dp is not None) else None)})",
                direction_map.get((dataset, m), "--"),
            ]
            lines.append(" & ".join(cells) + " \\\\")
    lines.append("\\end{longtable}")
    return "\n".join(lines)


def build_summary_stats(df):
    stats = {}
    for dataset, sub in df.groupby("dataset"):
        stats[dataset] = {
            "min_dp_gap": float(sub["test_dp_gap_mean"].min(skipna=True)),
            "median_dp_gap": float(sub["test_dp_gap_mean"].median(skipna=True)),
            "min_eo_gap": float(sub["test_eodds_gap_mean"].min(skipna=True)),
            "median_eo_gap": float(sub["test_eodds_gap_mean"].median(skipna=True)),
            "best_auroc": float(sub["test_auroc_mean"].max(skipna=True)),
        }
    return stats


def _write_markdown(df, path: Path, column_key=None) -> None:
    try:
        markdown = df.to_markdown(index=False)
    except ImportError:
        print(f"[pub_tables] tabulate not installed; using simple markdown fallback for {path.name}")
        markdown = _simple_markdown(df)
    if column_key:
        markdown = f"{markdown}\n\n{column_key}"
    path.write_text(markdown)


def _simple_markdown(df) -> str:
    headers = list(df.columns)
    header_line = "| " + " | ".join(headers) + " |"
    divider = "| " + " | ".join(["---"] * len(headers)) + " |"
    body = []
    for _, row in df.iterrows():
        values = [str(row.get(col, "")) for col in headers]
        body.append("| " + " | ".join(values) + " |")
    return "\n".join([header_line, divider] + body)


def _column_key_text():
    lines = ["Column key:"]
    for column, desc in COLUMN_KEY_ITEMS:
        lines.append(f"- `{column}`: {desc}")
    lines.append("- Columns ending with `_gap` represent disparities between groups (lower is better).")
    return "\n".join(lines)


def export_table(df, outdir: Path, stem: str, column_key: str | None = None) -> None:
    df.to_csv(outdir / f"{stem}.csv", index=False)
    _write_markdown(df, outdir / f"{stem}.md", column_key=column_key)
    df.to_latex(outdir / f"{stem}.tex", index=False, longtable=True)


def save_tables(main_table, family_table, strategy_table, pareto_table, outdir: Path) -> None:
    _ensure_dir(outdir)
    export_table(main_table, outdir, "main_table", column_key=_column_key_text())
    export_table(family_table, outdir, "supplement_family")
    export_table(strategy_table, outdir, "supplement_strategy")
    export_table(pareto_table, outdir, "pareto_table")


def save_appendix_tables(enriched, outdir: Path, gap_closure_path: str) -> None:
    """Write the compact per-dataset and best-methods LaTeX longtables used in
    the publication appendix (baseline rows underlined)."""
    _ensure_dir(outdir)
    # Exclude deprecated methods from publication tables.
    enriched_clean = enriched[~enriched["method"].isin(_DEPRECATED)]
    direction_map = load_direction_map(gap_closure_path)
    (outdir / "per_dataset_compact.tex").write_text(
        build_per_dataset_compact_tex(enriched_clean, direction_map), encoding="utf-8")
    (outdir / "best_methods.tex").write_text(
        build_best_methods_tex(enriched_clean, direction_map), encoding="utf-8")


def save_summary(stats, outpath: Path) -> None:
    outpath.parent.mkdir(parents=True, exist_ok=True)
    outpath.write_text(json.dumps(stats, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="Publication-ready table builder")
    parser.add_argument("--agg", default="outputs/results_agg.csv")
    parser.add_argument("--outdir", default="outputs/pub/tables")
    parser.add_argument("--gap-closure", default="outputs/gap_closure.csv")
    args = parser.parse_args()

    agg_path = Path(args.agg)
    if not agg_path.exists():
        raise FileNotFoundError(f"Aggregated results file not found: {agg_path}")

    agg = pd.read_csv(agg_path)
    enriched = prepare_enriched_frame(agg)

    main_table = build_main_table(enriched)
    family_table = build_family_summary_table(enriched)
    strategy_table = build_strategy_summary_table(enriched)
    pareto_table = build_pareto_table(enriched)
    save_tables(main_table, family_table, strategy_table, pareto_table, Path(args.outdir))
    save_appendix_tables(enriched, Path(args.outdir), args.gap_closure)
    save_summary(build_summary_stats(enriched), Path(args.outdir) / "summary_stats.json")


if __name__ == "__main__":
    main()
