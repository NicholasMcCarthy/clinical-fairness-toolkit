from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import pandas as pd


def choose_recommended_method(
    comparison_df: pd.DataFrame,
    *,
    fairness_metric: str = "eopp_gap",
    max_auroc_drop: float = 0.03,
    max_auprc_drop: float = 0.03,
    min_coverage: float = 0.80,
) -> Tuple[Optional[str], str]:
    if comparison_df.empty or "method" not in comparison_df.columns:
        return None, "No evaluated methods available"

    baseline_row = comparison_df[comparison_df["method"] == "baseline"]
    if baseline_row.empty:
        baseline_row = comparison_df.iloc[[0]]
    base = baseline_row.iloc[0]
    base_auroc = float(base.get("auroc", 0.0))
    base_auprc = float(base.get("auprc", 0.0))

    candidates = []
    for _, row in comparison_df.iterrows():
        method = str(row["method"])
        if method == "baseline":
            continue
        auroc = float(row.get("auroc", 0.0))
        auprc = float(row.get("auprc", 0.0))
        coverage = float(row.get("coverage", 1.0)) if pd.notna(row.get("coverage", 1.0)) else 1.0
        if base_auroc - auroc > max_auroc_drop:
            continue
        if base_auprc - auprc > max_auprc_drop:
            continue
        if coverage < min_coverage:
            continue
        fairness_value = float(row.get(fairness_metric, 1e9))
        candidates.append((fairness_value, -auroc, method))

    if not candidates:
        return "baseline", "No method met utility/coverage constraints; baseline selected"
    candidates.sort()
    method = candidates[0][2]
    return method, f"Selected for lowest {fairness_metric} under utility constraints"


def clinical_text(result_row: Dict[str, Any], outcome_description: str) -> str:
    recall = float(result_row.get("recall", 0.0))
    specificity = float(result_row.get("specificity", 0.0))
    precision = float(result_row.get("precision", 0.0))
    return (
        f"Clinical interpretation: with outcome context '{outcome_description}', "
        f"sensitivity is {recall:.3f}, specificity is {specificity:.3f}, and PPV is {precision:.3f}."
    )


def policy_text(result_row: Dict[str, Any]) -> str:
    dp_gap = float(result_row.get("dp_gap", 0.0))
    eopp_gap = float(result_row.get("eopp_gap", 0.0))
    return (
        "Policy interpretation: demographic parity gap "
        f"{dp_gap:.3f} and equal-opportunity gap {eopp_gap:.3f} summarize group-level parity impacts."
    )


def ml_text(result_row: Dict[str, Any]) -> str:
    auroc = float(result_row.get("auroc", 0.0))
    bacc = float(result_row.get("balanced_accuracy", 0.0))
    brier = float(result_row.get("brier", 0.0))
    return (
        f"ML interpretation: AUROC {auroc:.3f}, balanced accuracy {bacc:.3f}, and Brier {brier:.3f} "
        "indicate ranking quality, thresholded discrimination, and calibration error."
    )
