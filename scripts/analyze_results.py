from __future__ import annotations

"""Offline analysis helpers for benchmark results.

This script operates on the aggregated results written by
`python -m cft.cli summarize` and produces a set of CSV
artifacts under an output directory to support per-dataset and
per-method-family analysis.

Typical usage (from repo root):

  python scripts/analyze_results.py \
    --agg outputs_v1/results_agg.csv \
    --outdir outputs_v1/analysis

The script is intentionally read-only with respect to runs; it just
summarizes existing CSVs.
"""

import argparse
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd


def _method_family(method: str) -> str:
    m = method.lower()
    if m == "baseline":
        return "baseline"
    if m.startswith("reweight"):
        return "reweight"
    if m.startswith("thresh"):
        return "threshold"
    if m.startswith("fairlearn"):
        return "fairlearn"
    if m.startswith("aif360_"):
        return "aif360_postproc"
    if m.startswith("postproc"):
        return "guardrail_postproc"
    if m.startswith("cf_swap"):
        return "cf_swap"
    if m.startswith("cf_avg_conditional"):
        return "cf_avg_conditional"
    if m.startswith("cf_avg"):
        return "cf_avg"
    if m.startswith("cf_dro_kl_constrained"):
        return "cf_dro_constrained"
    if m.startswith("cf_dro"):
        return "cf_dro"
    if m.startswith("cf_worstcase"):
        return "cf_worstcase"
    if m.startswith("cf_sensitivity"):
        return "cf_sensitivity"
    if m.startswith("reject") or m.startswith("deferral_"):
        return "deferral"
    return "other"


def _is_cf_dro_plain(method: str) -> bool:
    m = method.lower()
    return m.startswith("cf_dro_kl") and not m.startswith("cf_dro_kl_constrained")


def _is_fairlearn(method: str) -> bool:
    return method in {"fairlearn_equalized_odds", "fairlearn_demographic_parity"}


def _load_results(agg_path: Path) -> pd.DataFrame:
    df = pd.read_csv(agg_path)
    # Basic hygiene: ensure consistent dtypes.
    df["dataset"] = df["dataset"].astype(str)
    df["model"] = df["model"].astype(str)
    df["method"] = df["method"].astype(str)
    return df


UTILITY_METRICS: List[str] = [
    "test_auroc_mean",
    "test_auprc_mean",
    "test_accuracy_mean",
    "test_balanced_accuracy_mean",
]

CALIBRATION_METRICS: List[str] = [
    "test_brier_mean",
    "test_ece_10_mean",
]

CLINICAL_METRICS: List[str] = [
    "test_precision_mean",
    "test_recall_mean",
    "test_specificity_mean",
    "test_npv_mean",
    "test_f1_mean",
]

FAIRNESS_METRICS: List[str] = [
    "test_dp_gap_mean",
    "test_eopp_gap_mean",
    "test_eodds_gap_mean",
    "test_precision_gap_mean",
    "test_recall_gap_mean",
    "test_specificity_gap_mean",
]


def _baseline_index(df: pd.DataFrame) -> pd.DataFrame:
    base = df[(df["method"] == "baseline") & (df["include_sensitive"].astype(bool))]
    return base.set_index(["dataset", "model"])


def compute_deltas(df: pd.DataFrame) -> pd.DataFrame:
    """Attach baseline-relative deltas for key metrics.

    For each (dataset, model), we subtract the baseline metric from
    the method's metric. Positive delta means improvement for utility
    metrics, negative delta means fairness improvement for gap metrics
    (since lower gaps are better).
    """

    df = df.copy()
    base_idx = _baseline_index(df)
    # Map baselines back onto all rows by dataset+model.
    baselines = base_idx[[
        "test_auroc_mean",
        "test_dp_gap_mean",
        "test_eopp_gap_mean",
        "test_eodds_gap_mean",
        "test_brier_mean",
        "test_ece_10_mean",
    ]].rename(
        columns={
            "test_auroc_mean": "baseline_auroc",
            "test_dp_gap_mean": "baseline_dp_gap",
            "test_eopp_gap_mean": "baseline_eopp_gap",
            "test_eodds_gap_mean": "baseline_eodds_gap",
            "test_brier_mean": "baseline_brier",
            "test_ece_10_mean": "baseline_ece",
        }
    )

    df = df.join(
        baselines,
        on=["dataset", "model"],
        how="left",
    )

    # Utility deltas
    df["delta_auroc"] = df["test_auroc_mean"] - df["baseline_auroc"]
    df["delta_dp_gap"] = df["test_dp_gap_mean"] - df["baseline_dp_gap"]
    df["delta_eopp_gap"] = df["test_eopp_gap_mean"] - df["baseline_eopp_gap"]
    df["delta_eodds_gap"] = df["test_eodds_gap_mean"] - df["baseline_eodds_gap"]
    df["delta_brier"] = df["test_brier_mean"] - df["baseline_brier"]
    df["delta_ece"] = df["test_ece_10_mean"] - df["baseline_ece"]
    return df


def summarize_by_family(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["method_family"] = df["method"].apply(_method_family)

    # Aggregate across models for each dataset + family.
    group_cols = ["dataset", "method_family"]
    metrics = [
        "test_auroc_mean",
        "test_dp_gap_mean",
        "test_eopp_gap_mean",
        "test_eodds_gap_mean",
        "test_brier_mean",
        "test_ece_10_mean",
        "delta_auroc",
        "delta_dp_gap",
        "delta_eopp_gap",
        "delta_eodds_gap",
        "delta_brier",
        "delta_ece",
    ]
    metrics += CLINICAL_METRICS

    agg = (
        df.groupby(group_cols)[metrics]
        .mean(numeric_only=True)
        .reset_index()
    )
    return agg


def best_methods_per_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Select top methods under utility- and fairness-constrained views.

    This does not filter out cf_dro_kl rows, but callers can exclude them
    if desired when interpreting results.
    """

    rows: List[Dict[str, object]] = []
    for (dataset, model), sub in df.groupby(["dataset", "model"]):
        base = sub[(sub["method"] == "baseline") & (sub["include_sensitive"].astype(bool))]
        if base.empty:
            continue
        b = base.iloc[0]
        b_auroc = float(b["test_auroc_mean"])
        b_dp = float(b["test_dp_gap_mean"])

        # Utility-constrained: AUROC within 0.02 of baseline, minimize DP gap.
        util_ok = sub[sub["test_auroc_mean"] >= b_auroc - 0.02]
        util_ok = util_ok.sort_values("test_dp_gap_mean")
        util_top = util_ok.head(5)
        for _, r in util_top.iterrows():
            rows.append(
                {
                    "dataset": dataset,
                    "model": model,
                    "view": "utility_constrained",
                    "method": r["method"],
                    "method_family": _method_family(str(r["method"])),
                    "test_auroc_mean": r["test_auroc_mean"],
                    "test_dp_gap_mean": r["test_dp_gap_mean"],
                    "delta_auroc": r["delta_auroc"],
                    "delta_dp_gap": r["delta_dp_gap"],
                }
            )

        # Fairness-constrained: DP gap <= 0.75 * baseline or <= 0.1, maximize AUROC.
        dp_target = min(b_dp * 0.75, 0.1)
        fair_ok = sub[sub["test_dp_gap_mean"] <= dp_target]
        fair_ok = fair_ok.sort_values("test_auroc_mean", ascending=False)
        fair_top = fair_ok.head(5)
        for _, r in fair_top.iterrows():
            rows.append(
                {
                    "dataset": dataset,
                    "model": model,
                    "view": "fairness_constrained",
                    "method": r["method"],
                    "method_family": _method_family(str(r["method"])),
                    "test_auroc_mean": r["test_auroc_mean"],
                    "test_dp_gap_mean": r["test_dp_gap_mean"],
                    "delta_auroc": r["delta_auroc"],
                    "delta_dp_gap": r["delta_dp_gap"],
                }
            )

    return pd.DataFrame(rows)


def failure_modes(df: pd.DataFrame) -> pd.DataFrame:
    """Flag methods that collapse utility or offer weak fairness gains.

    Heuristics only; intended to help manual inspection.
    """

    df = df.copy()
    df["method_family"] = df["method"].apply(_method_family)
    df["is_cf_dro_plain"] = df["method"].apply(_is_cf_dro_plain)
    df["is_fairlearn"] = df["method"].apply(_is_fairlearn)

    util_loss = df["baseline_auroc"] - df["test_auroc_mean"]
    dp_improve = df["baseline_dp_gap"] - df["test_dp_gap_mean"]

    df["flag_utility_collapse"] = (util_loss > 0.05) & (dp_improve < 0.02)
    df["flag_marginal_fairness_gain"] = (dp_improve < 0.01) & (util_loss.abs() > 0.0)
    df["flag_dro_extreme"] = df["is_cf_dro_plain"] & (df["test_auroc_mean"] < 0.6)
    return df


def model_comparison(df: pd.DataFrame) -> pd.DataFrame:
    """Compare logreg vs hgb for each dataset+method.

    Output is a wide table with per-method differences.
    """

    # Only keep the two main model families.
    subset = df[df["model"].isin(["logreg", "hgb"])].copy()
    key_cols = ["dataset", "method"]
    metric_cols = [
        "test_auroc_mean",
        "test_dp_gap_mean",
        "test_eopp_gap_mean",
        "test_ece_10_mean",
        "test_brier_mean",
    ] + CLINICAL_METRICS

    # Pivot: rows = dataset+method, columns = model-specific metrics.
    pieces = []
    for model in ["logreg", "hgb"]:
        sub = subset[subset["model"] == model]
        cols = key_cols + metric_cols
        renamed = sub[cols].rename(
            columns={m: f"{m}_{model}" for m in metric_cols}
        )
        pieces.append(renamed)
    merged = pieces[0]
    for part in pieces[1:]:
        merged = pd.merge(merged, part, on=key_cols, how="outer")

    # Differences hgb - logreg.
    for m in metric_cols:
        merged[f"{m}_diff_hgb_minus_logreg"] = (
            merged.get(f"{m}_hgb") - merged.get(f"{m}_logreg")
        )
    return merged


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze benchmark results_agg.csv")
    parser.add_argument("--agg", default="outputs/results_agg.csv")
    parser.add_argument("--outdir", default="outputs/analysis")
    args = parser.parse_args()

    agg_path = Path(args.agg)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    df = _load_results(agg_path)
    df["method_family"] = df["method"].apply(_method_family)
    df["is_cf_dro_plain"] = df["method"].apply(_is_cf_dro_plain)
    df["is_fairlearn"] = df["method"].apply(_is_fairlearn)

    df = compute_deltas(df)

    # Family-level summary.
    family_summary = summarize_by_family(df)
    family_summary.to_csv(outdir / "family_summary.csv", index=False)

    # Best methods under two constraint views.
    best = best_methods_per_dataset(df)
    best.to_csv(outdir / "best_methods.csv", index=False)

    # Failure-mode tagging.
    failures = failure_modes(df)
    failures.to_csv(outdir / "failure_modes.csv", index=False)

    # Model comparison between logreg and hgb.
    model_cmp = model_comparison(df)
    model_cmp.to_csv(outdir / "model_comparison.csv", index=False)


if __name__ == "__main__":
    main()
