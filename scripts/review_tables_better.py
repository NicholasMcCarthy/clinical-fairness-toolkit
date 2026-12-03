from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from bs4 import BeautifulSoup


TABLE_DIR = Path("outputs/tables_better")
DEFAULT_RESULTS_CSV = Path("outputs/results.csv")
DEFAULT_OUT_PATH = Path("outputs/results_reviewed.md")

# Heuristic collapse thresholds for identifying fairness-by-trivialization.
F1_MIN = 0.10
RECALL_MIN = 0.10
SPEC_MIN = 0.10


def parse_params(s: str) -> Dict[str, str]:
    if not isinstance(s, str) or ";" not in s:
        return {}
    parts = s.split(";")[1:]
    out: Dict[str, str] = {}
    for p in parts:
        p = p.strip()
        if not p:
            continue
        if "=" in p:
            k, v = p.split("=", 1)
            out[k.strip()] = v.strip()
        else:
            out[p] = "true"
    return out


def method_params_from_method_string(method: str) -> str:
    parts = str(method).split(";")
    if len(parts) <= 1:
        return ""
    return ";".join(parts[1:]).strip()


def base_method(s: str) -> str:
    return str(s).split(";", 1)[0]


def is_deferral(method: str) -> bool:
    bm = base_method(method).lower()
    return bm.startswith("reject_") or bm.startswith("deferral_") or ("reject_error" in bm) or ("coverage=" in str(method))


def family_l1(method: str) -> str:
    bm = base_method(method)
    if bm == "baseline":
        return "baseline"
    if bm.startswith("reweight"):
        return "reweight"
    if bm.startswith("fairlearn") or bm.startswith("thresh_"):
        return "fairlearn"
    if bm.startswith("aif360"):
        return "aif360"
    if bm.startswith("cf_"):
        return "counterfactual"
    if bm.startswith("reject_") or bm.startswith("deferral_"):
        return "deferral"
    if bm.startswith("postproc_"):
        return "hybrid" if "reject_error" in bm else "postproc"
    return "other"


def constraint_l2(method: str) -> str:
    bm = base_method(method).lower()
    p = parse_params(method)

    if bm in {"postproc_min_sensitivity", "postproc_min_sensitivity_reject_error"} or "min_tpr" in p:
        return "min_tpr"
    if bm == "postproc_min_specificity" or "min_tnr" in p:
        return "min_tnr"
    if bm == "postproc_min_ppv" or "min_ppv" in p:
        return "min_ppv"
    if bm == "postproc_min_npv" or "min_npv" in p:
        return "min_npv"
    if bm == "postproc_cost_sensitive" or "fn_cost" in p or "fp_cost" in p:
        return "cost"

    if bm.startswith("reject_") or bm.startswith("deferral_"):
        return "coverage"

    if "dp" in bm or bm in {"fairlearn_demographic_parity", "fairlearn_dp", "aif360_dp"}:
        return "dp"
    if bm.startswith("postproc_eo") or bm in {"thresh_eopp", "fairlearn_eopp", "aif360_eopp", "postproc_eopp"}:
        return "eopp"
    if "eodds" in bm or bm in {
        "fairlearn_equalized_odds",
        "fairlearn_eodds",
        "aif360_equalized_odds",
        "aif360_eodds",
        "aif360_eodds_lp",
        "aif360_calibrated_eq_odds",
        "aif360_calibrated_eodds",
        "postproc_eodds",
    }:
        return "eodds"
    if bm == "aif360_reject_option":
        return "reject_option"

    if bm.startswith("cf_"):
        return "cf"

    return "none"


def group_l3(method: str) -> str:
    """Second-level grouping within a family (mechanism-level, not constraint-level)."""
    bm = base_method(method).lower()
    p = parse_params(method)

    if bm == "baseline":
        return "baseline"

    if bm.startswith("reweight"):
        if bm == "reweight_group":
            return "reweight_group"
        if bm == "reweight_group_label":
            return "reweight_group_label"
        if bm == "reweight_aif360":
            return "reweight_aif360"
        return "reweight_other"

    if bm.startswith("fairlearn"):
        return bm
    if bm.startswith("thresh_"):
        return bm

    if bm.startswith("aif360"):
        return bm

    if bm.startswith("cf_"):
        if bm.startswith("cf_avg_uniform"):
            return "cf_avg_uniform"
        if bm.startswith("cf_avg_empirical"):
            return "cf_avg_empirical"
        if bm.startswith("cf_avg_conditional"):
            return "cf_avg_conditional"
        if bm.startswith("cf_avg_learned"):
            return "cf_avg_learned"
        if bm.startswith("cf_swap"):
            return "cf_swap"
        if bm.startswith("cf_worstcase"):
            return "cf_worstcase"
        if bm.startswith("cf_dro_kl_constrained"):
            return "cf_dro_kl_constrained"
        if bm.startswith("cf_dro_kl"):
            return "cf_dro_kl"
        if bm.startswith("cf_sensitivity"):
            return "cf_sensitivity"
        return "cf_other"

    if bm.startswith("reject_") or bm.startswith("deferral_"):
        if bm.startswith("deferral_delta"):
            return "deferral_delta"
        if bm.startswith("deferral_error_risk"):
            return "deferral_error_risk"
        if bm.startswith("deferral_uncertainty"):
            return "deferral_uncertainty"
        if bm.startswith("reject_high_delta"):
            return "reject_high_delta"
        if bm.startswith("reject_high_error_risk"):
            return "reject_high_error_risk"
        if bm.startswith("reject_high_fp_risk"):
            return "reject_high_fp_risk"
        return "reject_other"

    if bm.startswith("postproc_"):
        if "reject_error" in bm:
            return "hybrid_reject_error"
        if bm.endswith("_randomized"):
            return "postproc_randomized"
        if "slack_opt" in bm:
            return "postproc_slack_opt"
        if "slack" in bm:
            return "postproc_slack"
        if bm.startswith("postproc_min_"):
            return "postproc_min_floor"
        if bm == "postproc_cost_sensitive":
            return "postproc_cost_sensitive"
        return "postproc_other"

    return "other"


def parse_table(html_path: Path) -> pd.DataFrame:
    soup = BeautifulSoup(html_path.read_text(encoding="utf-8"), "html.parser")
    table = soup.find("table")
    if table is None:
        raise RuntimeError(f"No table found in {html_path}")

    head_rows = table.find("thead").find_all("tr")
    header_cells = [th.get_text(strip=True) for th in head_rows[0].find_all("th")]
    columns = header_cells[1:]  # drop blank corner

    rows = []
    for tr in table.find("tbody").find_all("tr"):
        method = tr.find("th").get_text(strip=True)
        tds = [td.get_text(strip=True) for td in tr.find_all("td")]
        tds = (tds + [""] * len(columns))[: len(columns)]
        row = {"method": method}
        for c, v in zip(columns, tds):
            row[c] = v
        rows.append(row)

    df = pd.DataFrame(rows)
    for c in df.columns:
        if c == "method":
            continue
        df[c] = pd.to_numeric(df[c], errors="coerce")

    df["base_method"] = df["method"].map(base_method)
    df["method_params"] = df["method"].map(method_params_from_method_string)
    df["family_l1"] = df["method"].map(family_l1)
    df["constraint_l2"] = df["method"].map(constraint_l2)
    df["group_l3"] = df["method"].map(group_l3)
    df["deferral"] = df["method"].map(is_deferral)

    def extract_cov(m: str) -> float:
        p = parse_params(m)
        if "coverage" in p:
            try:
                return float(p["coverage"])
            except Exception:
                return float("nan")
        return float("nan")

    df["coverage_param"] = df["method"].map(extract_cov)

    for col in ["f1", "recall", "specificity", "precision"]:
        if col not in df.columns:
            df[col] = np.nan
    df["collapsed"] = (df["f1"] < F1_MIN) | (df["recall"] < RECALL_MIN) | (df["specificity"] < SPEC_MIN)
    return df


def dedupe_results(df: pd.DataFrame) -> pd.DataFrame:
    """De-dupe repeated runs per (dataset, model, method, method_params, include_sensitive, seed)."""
    df = df.copy()
    if "method_params" not in df.columns:
        df["method_params"] = ""
    df["method_params"] = df["method_params"].fillna("")
    if "include_sensitive" not in df.columns:
        df["include_sensitive"] = True
    df["include_sensitive"] = df["include_sensitive"].fillna(True).astype(bool)
    if "seed" not in df.columns:
        df["seed"] = -1
    df["seed"] = df["seed"].fillna(-1)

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

    status_order = {
        "ok": 0,
        "skipped_aif360": 1,
        "skipped_fairlearn": 2,
        "skipped_degenerate": 3,
        "failed": 4,
    }

    df["_status_rank"] = df.apply(_classify_status, axis=1).map(lambda s: status_order.get(str(s), 99))
    key = ["dataset", "model", "method", "method_params", "include_sensitive", "seed"]
    sort_cols = key + ["_status_rank"]
    if "run_id" in df.columns:
        sort_cols.append("run_id")
    df = df.sort_values(sort_cols).drop_duplicates(subset=key, keep="first").drop(columns=["_status_rank"])
    return df


def build_extra_metrics_lookup(results_csv: Path) -> pd.DataFrame:
    """Aggregate extra fairness/clinical gap metrics over seeds and models."""
    res = pd.read_csv(results_csv, low_memory=False)
    res = dedupe_results(res)
    # Prefer include_sensitive=True if present
    if "include_sensitive" in res.columns and res["include_sensitive"].notna().any():
        res = res[res["include_sensitive"].astype(bool)].copy()

    for c in ["method_params", "method"]:
        if c not in res.columns:
            res[c] = ""
    res["method_params"] = res["method_params"].fillna("")

    extra_cols = [
        "test_recall_gap",
        "test_precision_gap",
        "test_specificity_gap",
    ]
    for c in extra_cols:
        if c not in res.columns:
            res[c] = np.nan

    agg = (
        res.groupby(["dataset", "method", "method_params"], dropna=False)[extra_cols]
        .mean(numeric_only=True)
        .reset_index()
        .rename(
            columns={
                "test_recall_gap": "recall_gap",
                "test_precision_gap": "precision_gap",
                "test_specificity_gap": "specificity_gap",
            }
        )
    )

    # Alias for external naming
    agg["sensitivity_gap"] = agg["recall_gap"]
    return agg


def enrich_selected_table(df_selected: pd.DataFrame, extra_lookup: pd.DataFrame, dataset: str) -> pd.DataFrame:
    left = df_selected.copy()
    left["dataset"] = dataset
    # Join on base_method and params string extracted from the Selected table.
    merged = left.merge(
        extra_lookup,
        how="left",
        left_on=["dataset", "base_method", "method_params"],
        right_on=["dataset", "method", "method_params"],
        suffixes=("", "_y"),
    )
    # cleanup
    if "method_y" in merged.columns:
        merged = merged.drop(columns=["method_y"])
    return merged


def fmt(x) -> str:
    if x is None:
        return "NA"
    try:
        v = float(x)
    except Exception:
        return "NA"
    if np.isnan(v) or np.isinf(v):
        return "NA"
    return f"{v:.3f}"


def dataset_section(name: str, df: pd.DataFrame) -> List[str]:
    out: List[str] = []
    out.append(f"## Dataset: {name}")
    out.append("")

    base = df[df["base_method"] == "baseline"]
    base_row = None
    if base.empty:
        out.append("- Baseline row not present in this Selected table.")
        out.append("")
    else:
        if "FairnessClinicalScore" in base.columns:
            base_row = base.sort_values("FairnessClinicalScore", ascending=False).iloc[0]
        else:
            base_row = base.iloc[0]

        cols = [
            "FairnessClinicalScore",
            "ClinicalScore",
            "FairnessScore",
            "dp_gap",
            "eopp_gap",
            "eodds_gap",
            "recall_gap",
            "sensitivity_gap",
            "precision_gap",
            "specificity_gap",
            "f1",
            "recall",
            "precision",
            "specificity",
            "brier",
            "auprc",
        ]
        parts = []
        for c in cols:
            if c in df.columns and pd.notna(base_row.get(c, np.nan)):
                parts.append(f"{c}={fmt(base_row[c])}")
        out.append("Baseline snapshot:")
        out.append("- " + ", ".join(parts))
        out.append("")

    out.append("Selected-table diagnostics:")
    out.append(f"- Rows (methods shown): {len(df)}")
    out.append(f"- Collapsed rows (heuristic): {int(df['collapsed'].sum())} ({fmt(df['collapsed'].mean())})")
    out.append("")

    # Explain table semantics
    out.append("Table semantics (Selected):")
    out.append("- Metrics shown here appear to be scaled/normalized within the reporting pipeline (especially fairness columns); treat them as relative comparisons within a dataset.")
    out.append("- `ClinicalScore` matches the mean of (F1, recall, precision, specificity) when those columns are present.")
    out.append("")

    if "FairnessClinicalScore" in df.columns:
        out.append("Top methods by FairnessClinicalScore (higher is better):")
        top = df.sort_values("FairnessClinicalScore", ascending=False).head(6)
        for _, r in top.iterrows():
            tags: List[str] = []
            if bool(r.get("collapsed", False)):
                tags.append("COLLAPSE")
            cov = r.get("coverage_param", np.nan)
            if pd.notna(cov):
                tags.append(f"coverage={float(cov):g}")
            elif bool(r.get("deferral", False)):
                tags.append("deferral")
            tag_s = f" [{' | '.join(tags)}]" if tags else ""
            out.append(
                "- `{}`: FCS={}, Clin={}, Fair={}, F1={}, EO={}, EOdds={}{}".format(
                    r["method"],
                    fmt(r.get("FairnessClinicalScore")),
                    fmt(r.get("ClinicalScore")),
                    fmt(r.get("FairnessScore")),
                    fmt(r.get("f1")),
                    fmt(r.get("eopp_gap")),
                    fmt(r.get("eodds_gap")),
                    tag_s,
                )
            )
        out.append("")

    if base_row is not None and "FairnessClinicalScore" in df.columns:
        out.append("Best no-deferral candidates (non-collapsed; preserve F1 where possible):")
        b_f1 = float(base_row.get("f1", np.nan))
        cand = df[~df["deferral"]].copy()
        cand = cand[~cand["collapsed"]]
        if np.isfinite(b_f1):
            cand = cand[cand["f1"] >= 0.95 * b_f1]
        cand = cand.sort_values("FairnessClinicalScore", ascending=False).head(3)
        if cand.empty:
            out.append("- (none met the filter; see trade-offs below)")
        else:
            for _, r in cand.iterrows():
                out.append(
                    "- `{}`: FCS={}, Fair={}, F1={}, dp={}, EO={}, EOdds={}".format(
                        r["method"],
                        fmt(r.get("FairnessClinicalScore")),
                        fmt(r.get("FairnessScore")),
                        fmt(r.get("f1")),
                        fmt(r.get("dp_gap")),
                        fmt(r.get("eopp_gap")),
                        fmt(r.get("eodds_gap")),
                    )
                )
        out.append("")

        # Best by fairness-only and clinical-only among non-collapsed
        noncol = df[~df["collapsed"]].copy()
        if not noncol.empty:
            if "FairnessScore" in noncol.columns:
                out.append("Best by FairnessScore (lower is better; non-collapsed):")
                for _, r in noncol.sort_values("FairnessScore", ascending=True).head(3).iterrows():
                    out.append(
                        "- `{}`: Fair={}, F1={}, recall={}, precision={}, specificity={}".format(
                            r["method"],
                            fmt(r.get("FairnessScore")),
                            fmt(r.get("f1")),
                            fmt(r.get("recall")),
                            fmt(r.get("precision")),
                            fmt(r.get("specificity")),
                        )
                    )
                out.append("")

            if "ClinicalScore" in noncol.columns:
                out.append("Best by ClinicalScore (higher is better; non-collapsed):")
                for _, r in noncol.sort_values("ClinicalScore", ascending=False).head(3).iterrows():
                    cov = r.get("coverage_param", np.nan)
                    cov_s = f" (coverage={float(cov):g})" if pd.notna(cov) else ""
                    out.append(
                        "- `{}`: Clin={}, F1={}, recall={}, precision={}, specificity={}{}".format(
                            r["method"],
                            fmt(r.get("ClinicalScore")),
                            fmt(r.get("f1")),
                            fmt(r.get("recall")),
                            fmt(r.get("precision")),
                            fmt(r.get("specificity")),
                            cov_s,
                        )
                    )
                out.append("")

        # Best deferral/hybrid (if present)
        out.append("Best deferral/hybrid candidates (if present; metrics apply to automated stream):")
        def_cand = df[df["deferral"]].copy()
        def_cand = def_cand[~def_cand["collapsed"]]
        if np.isfinite(b_f1):
            def_cand = def_cand[def_cand["f1"] >= 0.90 * b_f1]
        def_cand = def_cand.sort_values("FairnessClinicalScore", ascending=False).head(3)
        if def_cand.empty:
            out.append("- (no deferral/hybrid candidates in this Selected table)")
        else:
            for _, r in def_cand.iterrows():
                cov = r.get("coverage_param", np.nan)
                cov_s = f", coverage={float(cov):g}" if pd.notna(cov) else ""
                out.append(
                    "- `{}`: FCS={}, Fair={}, Clin={}, F1={}{}".format(
                        r["method"],
                        fmt(r.get("FairnessClinicalScore")),
                        fmt(r.get("FairnessScore")),
                        fmt(r.get("ClinicalScore")),
                        fmt(r.get("f1")),
                        cov_s,
                    )
                )
        out.append("")

    collapsed = df[df["collapsed"]].copy()
    if not collapsed.empty:
        out.append("Observed failure modes (collapse):")
        worst = collapsed.sort_values("f1", ascending=True).head(5)
        for _, r in worst.iterrows():
            out.append(
                "- Collapse `{}`: F1={}, recall={}, specificity={}, Fair={}".format(
                    r["method"],
                    fmt(r.get("f1")),
                    fmt(r.get("recall")),
                    fmt(r.get("specificity")),
                    fmt(r.get("FairnessScore")),
                )
            )
        out.append("")

    by_c = (
        df.groupby(["constraint_l2"], dropna=False)
        .agg(n=("method", "count"), collapse_rate=("collapsed", "mean"))
        .reset_index()
        .sort_values(["collapse_rate", "n"], ascending=[False, False])
    )
    if not by_c.empty:
        out.append("Collapse rate by constraint (within Selected rows):")
        out.append("| constraint | n | collapse_rate |")
        out.append("| --- | ---: | ---: |")
        for _, r in by_c.iterrows():
            out.append(f"| {r['constraint_l2']} | {int(r['n'])} | {fmt(r['collapse_rate'])} |")
        out.append("")

    if "FairnessClinicalScore" in df.columns:
        grp = (
            df.groupby(["family_l1", "constraint_l2"], dropna=False)
            .agg(
                n=("method", "count"),
                FCS=("FairnessClinicalScore", "mean"),
                Fair=("FairnessScore", "mean"),
                Clin=("ClinicalScore", "mean"),
                F1=("f1", "mean"),
                collapse_rate=("collapsed", "mean"),
            )
            .reset_index()
            .sort_values("FCS", ascending=False)
        )
        out.append("Method-family snapshot (mean over Selected rows):")
        out.append("| family | constraint | n | FCS | Fair | Clin | F1 | collapse_rate |")
        out.append("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |")
        for _, r in grp.iterrows():
            out.append(
                "| {} | {} | {} | {} | {} | {} | {} | {} |".format(
                    r["family_l1"],
                    r["constraint_l2"],
                    int(r["n"]),
                    fmt(r["FCS"]),
                    fmt(r["Fair"]),
                    fmt(r["Clin"]),
                    fmt(r["F1"]),
                    fmt(r["collapse_rate"]),
                )
            )
        out.append("")

    # Within-dataset constraint comparison (DP vs EO vs EOdds)
    if base_row is not None:
        out.append("Constraint trade-offs within this dataset (means over Selected rows):")
        key_cols = [
            "dp_gap",
            "eopp_gap",
            "eodds_gap",
            "recall_gap",
            "sensitivity_gap",
            "precision_gap",
            "specificity_gap",
            "f1",
            "recall",
            "precision",
            "specificity",
            "brier",
            "auprc",
        ]
        cols = [c for c in key_cols if c in df.columns]
        if cols:
            t = (
                df.groupby(["constraint_l2"], dropna=False)[cols]
                  .mean(numeric_only=True)
                  .reset_index()
            )
            # keep a consistent ordering of constraints
            order = ["dp", "eopp", "eodds", "min_tpr", "min_tnr", "min_ppv", "min_npv", "cost", "coverage", "cf", "none"]
            t["order"] = t["constraint_l2"].map(lambda x: order.index(x) if x in order else len(order))
            t = t.sort_values(["order", "constraint_l2"]).drop(columns=["order"])
            out.append("| constraint | " + " | ".join(cols) + " |")
            out.append("| --- | " + " | ".join(["---:"] * len(cols)) + " |")
            for _, r in t.iterrows():
                out.append(
                    "| {} | {} |".format(
                        r["constraint_l2"],
                        " | ".join(fmt(r[c]) for c in cols),
                    )
                )
        out.append("")

    out.append("Trade-off and interpretation notes:")
    out.append(
        "- Fairness gains often redistribute error types; check recall vs precision vs specificity shifts, not only gap metrics."
    )
    out.append(
        "- Treat very low fairness scores with collapsed clinical metrics as degenerate operating points unless clinically justified."
    )
    out.append(
        "- When deferral is used (coverage<1), metrics apply to the automated stream; review deferred-case burden and equity separately."
    )
    out.append("")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tables", default=str(TABLE_DIR), help="Directory containing *-Selected.html tables")
    ap.add_argument("--results", default=str(DEFAULT_RESULTS_CSV), help="Path to outputs/results.csv")
    ap.add_argument("--out", default=str(DEFAULT_OUT_PATH), help="Path to write the reviewed markdown")
    args = ap.parse_args()

    table_dir = Path(args.tables)
    results_csv = Path(args.results)
    out_path = Path(args.out)

    htmls = sorted(table_dir.glob("*-Selected.html"))
    if not htmls:
        raise SystemExit(f"No Selected HTML tables found under {table_dir}")

    extra_lookup = build_extra_metrics_lookup(results_csv)

    per_ds: Dict[str, pd.DataFrame] = {}
    for hp in htmls:
        ds = hp.name.replace("-Selected.html", "")
        per_ds[ds] = enrich_selected_table(parse_table(hp), extra_lookup, ds)

    lines: List[str] = []
    lines.append("# Results Review (outputs/tables_better)")
    lines.append("")
    lines.append(f"Generated on {datetime.now().strftime('%Y-%m-%d')}.")
    lines.append("")
    lines.append(
        "This report evaluates the Selected result tables in `outputs/tables_better/` dataset by dataset, then aggregates patterns by method family and fairness constraint type (DP vs EO vs EOdds vs clinical floors vs coverage)."
    )
    lines.append("")

    lines.append("Scope notes:")
    lines.append("- The tables in `outputs/tables_better/` are curated/Selected subsets (not the full sweep grid).")
    lines.append(
        "- Several fairness columns appear scaled/normalized in these tables; use them for within-dataset comparisons, not as absolute cross-dataset magnitudes."
    )
    lines.append(
        "- Collapse flags here are heuristic (F1/recall/specificity floors) to surface fairness-by-trivialization operating points."
    )
    lines.append("")

    for ds in sorted(per_ds.keys()):
        lines.extend(dataset_section(ds, per_ds[ds]))

    all_df = pd.concat([df.assign(dataset=ds) for ds, df in per_ds.items()], ignore_index=True)
    for c in [
        "FairnessClinicalScore",
        "ClinicalScore",
        "FairnessScore",
        "f1",
        "recall",
        "precision",
        "specificity",
        "dp_gap",
        "eopp_gap",
        "eodds_gap",
        "brier",
        "auprc",
    ]:
        if c not in all_df.columns:
            all_df[c] = np.nan

    lines.append("# Cross-dataset analysis")
    lines.append("")

    family_agg = (
        all_df.groupby(["family_l1", "constraint_l2", "group_l3"], dropna=False)
        .agg(
            n=("method", "count"),
            datasets=("dataset", "nunique"),
            FCS=("FairnessClinicalScore", "mean"),
            Fair=("FairnessScore", "mean"),
            Clin=("ClinicalScore", "mean"),
            F1=("f1", "mean"),
            recall=("recall", "mean"),
            precision=("precision", "mean"),
            specificity=("specificity", "mean"),
            dp_gap=("dp_gap", "mean"),
            eopp_gap=("eopp_gap", "mean"),
            eodds_gap=("eodds_gap", "mean"),
            collapse_rate=("collapsed", "mean"),
        )
        .reset_index()
        .sort_values(["FCS"], ascending=False)
    )

    lines.append("## Families, constraints, and mechanisms (aggregated over Selected tables)")
    lines.append(
        "| family | constraint | group | datasets | n | FCS | Fair | Clin | F1 | recall | precision | specificity | dp_gap | eopp_gap | eodds_gap | collapse_rate |"
    )
    lines.append(
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
    )
    for _, r in family_agg.iterrows():
        lines.append(
            "| {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} |".format(
                r["family_l1"],
                r["constraint_l2"],
                r["group_l3"],
                int(r["datasets"]),
                int(r["n"]),
                fmt(r["FCS"]),
                fmt(r["Fair"]),
                fmt(r["Clin"]),
                fmt(r["F1"]),
                fmt(r["recall"]),
                fmt(r["precision"]),
                fmt(r["specificity"]),
                fmt(r["dp_gap"]),
                fmt(r["eopp_gap"]),
                fmt(r["eodds_gap"]),
                fmt(r["collapse_rate"]),
            )
        )
    lines.append("")

    rep = (
        all_df.groupby(["family_l1", "constraint_l2", "group_l3", "method"])["FairnessClinicalScore"]
        .mean()
        .reset_index(name="FCS")
        .sort_values("FCS", ascending=False)
    )

    lines.append("## Representative methods (best mean FCS per family/constraint/group)")
    seen = set()
    for _, r in rep.iterrows():
        key = (r["family_l1"], r["constraint_l2"], r["group_l3"])
        if key in seen:
            continue
        seen.add(key)
        lines.append(
            f"- {r['family_l1']} / {r['constraint_l2']} / {r['group_l3']}: `{r['method']}` (mean FCS={fmt(r['FCS'])})"
        )
    lines.append("")

    lines.append("## Global issues and failure modes")
    lines.append(
        "- **Fairness by collapse**: Some Selected methods can achieve extremely small gaps by collapsing recall or specificity; report these explicitly and apply minimum clinical floors when selecting policies."
    )
    lines.append(
        "- **Small subgroup brittleness**: Datasets with tiny sensitive subgroups can make EO/EOdds fitting unstable; slack constraints and/or deferral hybrids are typically more robust than exact parity."
    )
    lines.append(
        "- **Constraint orthogonality**: DP improvements do not imply EO/EOdds improvements, and vice versa. Choose the constraint to match the clinical story (access vs missed positives vs false alarms)."
    )
    lines.append(
        "- **Deferral interpretation**: Coverage-based methods change the evaluated population; governance should review the deferred subset separately for equity and workload."
    )
    lines.append("")

    lines.append("# Method-family interpretation (narrative)")
    lines.append("")
    lines.append("## Baselines (Fairlearn / AIF360)")
    lines.append(
        "- Treat these as strong reference baselines for post-processing parity constraints. They often work well on large datasets but can become brittle when group sizes are small or labels are degenerate."
    )
    lines.append(
        "- In several clinical-style settings, some post-processing baselines appear to reduce fairness disparities by collapsing to trivial decision rules (e.g., nearly all negatives). This is a known failure mode; it should be reported explicitly, not celebrated as a win."
    )
    lines.append("")

    lines.append("## Constraint choices (DP vs EO vs EOdds)")
    lines.append(
        "- **DP** focuses on selection-rate parity (access). It can reduce dp_gap while leaving EO/EOdds largely unchanged, and can conflict with prevalence differences across groups."
    )
    lines.append(
        "- **EO/EOpp** focuses on sensitivity parity (not missing positives). It can meaningfully change recall/precision trade-offs and may increase false positives in some groups."
    )
    lines.append(
        "- **EOdds** adds false-positive parity. It is typically the most restrictive and, in small subgroups, the most prone to infeasibility or degenerate solutions."
    )
    lines.append("")

    lines.append("## Clinical floors (min TPR / min TNR / min PPV / min NPV)")
    lines.append(
        "- These are clinically legible commitments but they can induce extreme operating points: min TNR/min PPV can collapse recall, while min NPV can collapse specificity."
    )
    lines.append(
        "- Use floors as governance tools, but pair them with additional safeguards (minimum F1, minimum recall, minimum specificity, or workload bounds)."
    )
    lines.append("")

    lines.append("## Counterfactual methods (CF averaging / DRO)")
    lines.append(
        "- CF methods operate on the score layer $f(x,a)$ and can change ranking-based metrics in full analyses; in Selected tables they often appear as modest perturbations relative to threshold-based guardrails."
    )
    lines.append(
        "- Constrained DRO variants are most interpretable when paired with an explicit utility tolerance (e.g., allow at most an $\\epsilon$ drop), yielding an actionable frontier for governance."
    )
    lines.append("")

    lines.append("## Deferral and hybrids")
    lines.append(
        "- Deferral makes automation explicit via coverage. It can improve both decision quality and fairness on the automated stream by routing hard or ethically sensitive cases to review."
    )
    lines.append(
        "- Hybrids (deferral + fairness post-processing) support two-layer governance commitments: 'automate X%' and 'within automated cases, keep parity within a band'."
    )
    lines.append("")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
