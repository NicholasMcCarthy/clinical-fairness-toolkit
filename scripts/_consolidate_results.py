"""Consolidate all historical results CSVs into a single canonical outputs/results.csv."""
from __future__ import annotations

import json
import numpy as np
import pandas as pd
from pathlib import Path

# ---------------------------------------------------------------------------
# Canonical method name map  (old name -> canonical)
# ---------------------------------------------------------------------------
CANONICAL = {
    "cf_avg_uniform":            "cf_avg",
    "cf_avg_empirical":          "cf_avg",
    "cf_avg_conditional":        "cf_avg",
    "cf_avg_learned":            "cf_avg",
    "cf_avg_uniform_logit":      "cf_avg",
    "cf_avg_empirical_logit":    "cf_avg",
    "cf_avg_conditional_logit":  "cf_avg",
    "cf_swap_majority":          "cf_swap",
    "reject_high_delta":         "deferral_delta",
    "reject_high_delta_cascade": "deferral_delta",
    "reject_high_error_risk":    "deferral_error_risk",
    "reject_high_fp_risk":       "deferral_error_risk",
    "fairlearn_equalized_odds":  "fairlearn_eodds",
    "fairlearn_demographic_parity": "fairlearn_dp",
    "aif360_equalized_odds":     "aif360_eodds_lp",
    "aif360_calibrated_eq_odds": "aif360_calibrated_eodds",
    "aif360_reject_option":      "aif360_eodds",
    "thresh_eopp":               "postproc_eopp",
    "thresh_eo":                 "postproc_eopp",
    "thresh_dp":                 "postproc_dp",
    "postproc_eo_randomized":             "postproc_eopp_randomized",
    "postproc_eo_slack":                  "postproc_eopp_slack",
    "postproc_eo_slack_opt":              "postproc_eopp_slack_opt",
    "postproc_eo_reject_error":           "postproc_eopp_reject_error",
    "postproc_eo_reject_error_opt":       "postproc_eopp_reject_error_opt",
    "postproc_eo_slack_reject_error":     "postproc_eopp_slack_reject_error",
    "postproc_eo_slack_reject_error_opt": "postproc_eopp_slack_reject_error_opt",
}

# Implied method params for methods that were previously split-named
IMPLIED_PARAMS = {
    "cf_avg_uniform":            {"weights": "uniform"},
    "cf_avg_empirical":          {"weights": "empirical"},
    "cf_avg_conditional":        {"weights": "conditional"},
    "cf_avg_learned":            {"weights": "learned"},
    "cf_avg_uniform_logit":      {"weights": "uniform",    "use_logits": True},
    "cf_avg_empirical_logit":    {"weights": "empirical",  "use_logits": True},
    "cf_avg_conditional_logit":  {"weights": "conditional","use_logits": True},
    "cf_swap_majority":          {"reference": "majority"},
    "reject_high_delta":         {"mode": "default"},
    "reject_high_delta_cascade": {"mode": "cascade"},
    "reject_high_error_risk":    {"risk_mode": "balanced"},
    "reject_high_fp_risk":       {"risk_mode": "fp"},
}

# Core output columns  (subset that's meaningful across all sources)
CORE_COLS = [
    "_source", "run_id", "dataset", "model", "method", "method_family",
    "seed", "include_sensitive", "threshold", "duration_seconds", "method_params",
    # utility
    "test_auroc", "test_auprc", "test_accuracy", "test_balanced_accuracy",
    "test_brier", "test_ece_10",
    # clinical
    "test_precision", "test_recall", "test_specificity", "test_npv", "test_f1",
    "test_coverage",
    # fairness
    "test_dp_gap", "test_eopp_gap", "test_eodds_gap",
    "test_worst_group_accuracy", "test_precision_gap", "test_recall_gap",
    "test_specificity_gap",
    # CF robustness
    "test_cf_sensitivity_mean", "test_cf_sensitivity_median",
    # skip flags
    "test_method_skipped_degenerate",
    "test_method_skipped_missing_fairlearn",
    "test_method_skipped_missing_aif360",
    # key method params
    "test_method_tau", "test_method_tau_selected", "test_method_epsilon",
    "test_method_coverage", "test_method_coverage_effective",
    "test_method_slack", "test_method_fpr_slack",
    "test_method_opt_metric", "test_method_objective",
    "test_method_tol", "test_method_constraint",
    "test_method_weights", "test_method_use_logits", "test_method_temperature",
    "test_method_weight_source",
    "test_method_mode", "test_method_risk_mode", "test_method_signal",
    "test_method_delta_threshold", "test_method_score_threshold",
    "test_method_min_tpr", "test_method_min_tnr", "test_method_min_ppv",
    "test_method_min_npv", "test_method_fn_cost", "test_method_fp_cost",
    "test_method_target_rate", "test_method_target_mode", "test_method_target_value",
    "test_method_feasible_all", "test_method_total_groups",
]

DEDUP_KEY = ["dataset", "model", "method", "seed", "include_sensitive", "method_params"]

SOURCE_PRIORITY = {
    "2026-03-03": 0,
    "eliteai":    1,
    "FM_latest":  2,
    "FM_v2":      3,
}


def method_family(m: str) -> str:
    if m.startswith("fairlearn_"): return "fairlearn"
    if m.startswith("aif360_"):    return "aif360"
    if m.startswith("postproc_") or m.startswith("thresh_"): return "postproc"
    if m.startswith("cf_"):        return "cf"
    if m.startswith("deferral_"):  return "deferral"
    if m.startswith("reweight_"):  return "train_time"
    if m == "baseline":            return "baseline"
    return "other"


def merge_params(orig_name: str, existing_params_str) -> str:
    """Merge implied params (from old method name) with any explicit params."""
    existing = {}
    try:
        if existing_params_str is not None and not (
            isinstance(existing_params_str, float) and np.isnan(existing_params_str)
        ):
            parsed = json.loads(str(existing_params_str))
            if isinstance(parsed, dict):
                existing = parsed
    except Exception:
        pass
    implied = IMPLIED_PARAMS.get(str(orig_name), {})
    merged = {**implied, **existing}   # explicit params win
    return json.dumps(merged, sort_keys=True) if merged else ""


def normalise(df: pd.DataFrame, label: str) -> pd.DataFrame:
    df = df.copy()
    df["_method_orig"] = df["method"].astype(str)
    df["method"] = df["method"].map(lambda m: CANONICAL.get(str(m), str(m)))
    df["method_family"] = df["method"].map(method_family)
    df["method_params"] = df.apply(
        lambda r: merge_params(r["_method_orig"], r.get("method_params")), axis=1
    )
    for col in CORE_COLS:
        if col not in df.columns:
            df[col] = pd.NA
    df["_source"] = label
    return df[CORE_COLS]


def load_source(path: str, label: str) -> pd.DataFrame:
    df = pd.read_csv(path, on_bad_lines="skip", low_memory=False)
    print(f"  {label:20s}: {len(df):6,} rows  methods={df['method'].nunique()}")
    return normalise(df, label)


def main() -> None:
    base = Path(".")

    print("Loading sources...")
    frames = [
        load_source("archive/results_csvs/2026-03-03_results.csv",          "2026-03-03"),
        load_source("archive/results_csvs/eliteai_results.csv",             "eliteai"),
        load_source("archive/results_csvs/FairnessMetric_results.csv",      "FM_latest"),
        load_source("archive/results_csvs/FairnessMetric_results_benchmark_v2.csv", "FM_v2"),
    ]

    print("\nCombining...")
    combined = pd.concat(frames, ignore_index=True)
    print(f"  Before dedup: {len(combined):,} rows")

    combined["_priority"] = combined["_source"].map(SOURCE_PRIORITY).fillna(99)
    combined = combined.sort_values("_priority")
    deduped = combined.drop_duplicates(subset=DEDUP_KEY, keep="first")
    deduped = deduped.drop(columns=["_priority"])
    print(f"  After dedup:  {len(deduped):,} rows  ({len(combined)-len(deduped):,} duplicates removed)")

    out = Path("outputs/results.csv")
    deduped.to_csv(out, index=False)
    print(f"\nWrote {out}  ({len(deduped):,} rows, {len(deduped.columns)} cols)")

    print("\nSource breakdown:")
    print(deduped["_source"].value_counts().to_string())

    print("\nMethod summary (canonical names):")
    mc = deduped.groupby("method").size().sort_values(ascending=False)
    for method, count in mc.items():
        fam = method_family(method)
        print(f"  {method:55s} {count:5d} runs  [{fam}]")

    print("\nDataset coverage:")
    print(deduped.groupby("dataset").size().sort_values(ascending=False).to_string())


if __name__ == "__main__":
    main()
