# pyright: reportGeneralTypeIssues=false, reportArgumentType=false, reportCallIssue=false, reportAssignmentType=false
from __future__ import annotations

"""Build-mode results analysis from outputs/results.csv.

Goal: produce per-dataset, per-model trends from the *raw* results.csv using the
same dataset_best -> CSV style logic, but ensuring that comparisons are made on
the mean over seeds ("folds") rather than choosing a best single run.

Key choices (defaults):
- Use include_sensitive=True rows.
- Dedupe repeated runs, preferring status=ok.
- Aggregate metrics over seeds for each (dataset, model, method, method_params).
- Report recommendations separately for "no deferral" and "deferral-allowed".
- Flag degenerate/collapsed operating points (e.g., recall ~0).
"""

import argparse
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd


EXPECTED_SEEDS = [42, 1337, 9001, 1988, 2001]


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


STATUS_ORDER: Dict[str, int] = {
    "ok": 0,
    "skipped_aif360": 1,
    "skipped_fairlearn": 2,
    "skipped_degenerate": 3,
    "failed": 4,
}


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
    df["status_rank"] = df["status"].map(lambda s: STATUS_ORDER.get(str(s), 99))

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


def is_deferral_method(method: str) -> bool:
    m = str(method).lower()
    return m.startswith("reject_") or m.startswith("deferral_") or ("reject_error" in m)


def add_scores(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    fairness_cols = [
        "test_dp_gap",
        "test_eopp_gap",
        "test_eodds_gap",
        "test_precision_gap",
        "test_recall_gap",
    ]
    for c in fairness_cols:
        if c not in df.columns:
            df[c] = np.nan
    df["fairness_gap_mean"] = df[fairness_cols].abs().mean(axis=1)

    clinical_cols = ["test_f1", "test_precision", "test_recall", "test_specificity"]
    for c in clinical_cols:
        if c not in df.columns:
            df[c] = np.nan
    df["clinical_mean"] = df[clinical_cols].mean(axis=1)

    if "test_collapsed" in df.columns:
        df["collapsed"] = df["test_collapsed"].fillna(False).astype(bool)
    else:
        df["collapsed"] = (
            (df["test_f1"] < 0.10)
            | (df["test_recall"] < 0.10)
            | (df["test_specificity"] < 0.10)
        )
    return df


def fmt_method(method: str, params: str) -> str:
    params = "" if not isinstance(params, str) else params.strip()
    return method if not params else f"{method};{params}"


def fmt_row(r: pd.Series) -> str:
    name = fmt_method(r["method"], r.get("method_params", ""))
    cov = r.get("test_coverage", np.nan)
    cov_str = ""
    if pd.notna(cov):
        cov_str = f" cov={float(cov):.3g}"
    return (
        f"{name}"
        f" fair={float(r['fairness_gap_mean']):.3f}"
        f" clin={float(r['clinical_mean']):.3f}"
        f" f1={float(r['test_f1']):.3f}"
        f" p={float(r['test_precision']):.3f}"
        f" r={float(r['test_recall']):.3f}"
        f" spec={float(r['test_specificity']):.3f}"
        f" dp={float(r['test_dp_gap']):.3f}"
        f" eopp={float(r['test_eopp_gap']):.3f}"
        f" eodds={float(r['test_eodds_gap']):.3f}"
        f" seeds={int(r.get('n_seeds', 0))}{cov_str}"
    )


def select_recommended(
    df: pd.DataFrame,
    baseline: pd.Series,
    allow_deferral: bool,
    f1_floor: float,
) -> pd.DataFrame:
    out = df.copy()
    if not allow_deferral:
        out = out[~out["deferral"]].copy()

    out["d_fair"] = float(baseline["fairness_gap_mean"]) - out["fairness_gap_mean"]
    out["f1_ratio"] = out["test_f1"] / (float(baseline["test_f1"]) + 1e-12)
    out = out[(out["d_fair"] > 0) & (out["collapsed"] < 0.5) & (out["f1_ratio"] >= f1_floor)].copy()
    out = out.sort_values(["d_fair", "test_f1"], ascending=[False, False])
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="outputs/results.csv")
    ap.add_argument("--out", default="outputs/build_mode_report.txt")
    ap.add_argument("--f1-floor", type=float, default=0.95)
    ap.add_argument("--topk", type=int, default=5)
    args = ap.parse_args()

    df = pd.read_csv(args.results, low_memory=False)
    df = dedupe_results(df)
    df = df[df["include_sensitive"].astype(bool)].copy()
    df = add_scores(df)
    df["deferral"] = df["method"].map(is_deferral_method)

    # Aggregate over seeds ("folds")
    metric_cols = [
        "fairness_gap_mean",
        "clinical_mean",
        "collapsed",
        "test_f1",
        "test_precision",
        "test_recall",
        "test_specificity",
        "test_dp_gap",
        "test_eopp_gap",
        "test_eodds_gap",
        "test_coverage",
    ]
    group_cols = ["dataset", "model", "method", "method_params", "deferral"]
    agg = (
        df.groupby(group_cols, dropna=False)
        .agg(
            **{c: (c, "mean") for c in metric_cols},
            n_seeds=("seed", lambda s: int(pd.Series(s).nunique())),
        )
        .reset_index()
    )

    datasets = sorted(agg["dataset"].unique().tolist())
    report_lines: List[str] = []

    pure_methods = [
        "fairlearn_dp",
        "fairlearn_eopp",
        "fairlearn_eodds",
        "fairlearn_equalized_odds",
        "fairlearn_demographic_parity",
        "thresh_eopp",
        "aif360_dp",
        "aif360_eopp",
        "aif360_eodds",
        "aif360_eodds_lp",
        "aif360_calibrated_eodds",
        "aif360_equalized_odds",
        "aif360_calibrated_eq_odds",
        "aif360_reject_option",
    ]

    for dataset in datasets:
        sub = agg[agg["dataset"] == dataset].copy()
        for model in sorted(sub["model"].unique().tolist()):
            s = sub[sub["model"] == model].copy()
            base = s[(s["method"] == "baseline") & (s["method_params"].fillna("") == "")]
            if base.empty:
                continue
            baseline = base.sort_values("clinical_mean", ascending=False).iloc[0]

            report_lines.append("=" * 96)
            report_lines.append(f"DATASET {dataset} | model={model}")
            report_lines.append("Baseline (mean over seeds):")
            report_lines.append("- " + fmt_row(baseline))

            # Recommendations: strict floor, then relaxed if empty.
            rec_nd = select_recommended(s, baseline, allow_deferral=False, f1_floor=float(args.f1_floor))
            if rec_nd.empty:
                rec_nd = select_recommended(s, baseline, allow_deferral=False, f1_floor=0.90)
            rec_def = select_recommended(s, baseline, allow_deferral=True, f1_floor=float(args.f1_floor))
            if rec_def.empty:
                rec_def = select_recommended(s, baseline, allow_deferral=True, f1_floor=0.90)

            report_lines.append("")
            report_lines.append("Recommended (no deferral; fairness improves; non-collapsed; F1 preserved):")
            if rec_nd.empty:
                report_lines.append("- (none under constraints)")
            else:
                for _, r in rec_nd.head(int(args.topk)).iterrows():
                    report_lines.append("- " + fmt_row(r))

            report_lines.append("")
            report_lines.append("Recommended (deferral allowed; fairness improves; non-collapsed; F1 preserved):")
            if rec_def.empty:
                report_lines.append("- (none under constraints)")
            else:
                for _, r in rec_def.head(int(args.topk)).iterrows():
                    report_lines.append("- " + fmt_row(r))

            # Extremes for context
            report_lines.append("")
            report_lines.append("Fairness-best (may be collapsed):")
            for _, r in s.sort_values("fairness_gap_mean", ascending=True).head(3).iterrows():
                tag = " [COLLAPSE]" if bool(r.get("collapsed", False)) else ""
                report_lines.append("- " + fmt_row(r) + tag)

            report_lines.append("")
            report_lines.append("Clinical-best (by clinical_mean):")
            for _, r in s.sort_values("clinical_mean", ascending=False).head(3).iterrows():
                report_lines.append("- " + fmt_row(r))

            # Pure baselines snapshot
            report_lines.append("")
            report_lines.append("Pure baselines snapshot (Fairlearn/AIF360):")
            for pm in pure_methods:
                t = s[s["method"] == pm]
                if t.empty:
                    continue
                r = t.sort_values("clinical_mean", ascending=False).iloc[0]
                report_lines.append("- " + fmt_row(r))

            report_lines.append("")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(report_lines).rstrip() + "\n", encoding="utf-8")

    print(f"Wrote report: {out_path}")


if __name__ == "__main__":
    main()
