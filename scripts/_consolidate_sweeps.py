"""Consolidate all guardrail sweep CSVs into outputs/guardrail_sweeps.csv."""
from __future__ import annotations

import pandas as pd
from pathlib import Path

CANONICAL = {
    "cf_avg_uniform": "cf_avg", "cf_avg_empirical": "cf_avg",
    "cf_avg_conditional": "cf_avg", "cf_avg_learned": "cf_avg",
    "cf_avg_uniform_logit": "cf_avg", "cf_avg_empirical_logit": "cf_avg",
    "cf_avg_conditional_logit": "cf_avg",
    "cf_swap_majority": "cf_swap",
    "reject_high_delta": "deferral_delta",
    "reject_high_delta_cascade": "deferral_delta",
    "reject_high_error_risk": "deferral_error_risk",
    "reject_high_fp_risk": "deferral_error_risk",
    "fairlearn_equalized_odds": "fairlearn_eodds",
    "fairlearn_demographic_parity": "fairlearn_dp",
    "aif360_equalized_odds": "aif360_eodds_lp",
    "aif360_calibrated_eq_odds": "aif360_calibrated_eodds",
    "aif360_reject_option": "aif360_eodds",
    "thresh_eopp": "postproc_eopp", "thresh_eo": "postproc_eopp",
    "thresh_dp": "postproc_dp",
    "postproc_eo_randomized": "postproc_eopp_randomized",
    "postproc_eo_slack": "postproc_eopp_slack",
    "postproc_eo_slack_opt": "postproc_eopp_slack_opt",
    "postproc_eo_reject_error": "postproc_eopp_reject_error",
    "postproc_eo_reject_error_opt": "postproc_eopp_reject_error_opt",
    "postproc_eo_slack_reject_error": "postproc_eopp_slack_reject_error",
    "postproc_eo_slack_reject_error_opt": "postproc_eopp_slack_reject_error_opt",
}

SOURCES = [
    ("archive/results_csvs/guardrail_sweep_adult.csv",         "sweep_adult"),
    ("archive/results_csvs/guardrail_sweep_all_except_adult.csv", "sweep_non_adult"),
    ("archive/results_csvs/2026-03-03_guardrail_sweeps.csv",   "sweep_2026_03_03"),
]


def main() -> None:
    frames = []
    for path, label in SOURCES:
        p = Path(path)
        if not p.exists():
            print(f"  SKIP (not found): {path}")
            continue
        df = pd.read_csv(p, on_bad_lines="skip", low_memory=False)
        df["_source"] = label
        df["method"] = df["method"].map(lambda m: CANONICAL.get(str(m), str(m)))
        frames.append(df)
        print(f"  {label:25s}: {len(df):,} rows  methods={df['method'].nunique()}")

    if not frames:
        print("No sweep files found.")
        return

    combined = pd.concat(frames, ignore_index=True, sort=False)
    print(f"\nCombined: {len(combined):,} rows")

    # Deduplicate on run_id if present
    if "run_id" in combined.columns:
        before = len(combined)
        combined = combined.drop_duplicates(subset=["run_id"], keep="first")
        print(f"After run_id dedup: {len(combined):,} rows ({before - len(combined):,} removed)")

    out = Path("outputs/guardrail_sweeps.csv")
    combined.to_csv(out, index=False)
    print(f"\nWrote {out}  ({len(combined):,} rows, {len(combined.columns)} cols)")

    print("\nMethods in sweep file:")
    mc = combined.groupby("method").size().sort_values(ascending=False)
    for m, n in mc.items():
        print(f"  {m:55s} {n:5d}")

    print("\nDatasets:")
    if "dataset" in combined.columns:
        print(combined["dataset"].value_counts().to_string())


if __name__ == "__main__":
    main()
