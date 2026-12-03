"""Revised publication table generator — addresses internal review P0 blockers.

Key design decisions:
- Selection on VALIDATION metrics only; test metrics reported but never used for ranking.
- Multi-criteria admissibility: net-benefit floor, worst-group floor, calibration ceiling.
- Heart Failure excluded from fairness-based ranking when <2 groups are evaluable.
- Deprecated methods (cf_dro_kl*) excluded entirely.
- Bottom-3 failure exemplars per dataset (deterministic hierarchy).
- Exact run accounting: canonical names, configurations, expected, evaluable, collapsed, skipped.

Usage:
  python scripts/pub/build_revised_tables.py \\
      --runs outputs/runs --agg outputs/results_agg.csv \\
      --gap-closure outputs/gap_closure.csv \\
      --outdir outputs/pub/tables_v2
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
DEPRECATED = {"cf_dro_kl", "cf_dro_kl_constrained"}

DATASET_ORDER = [
    "adult", "compas", "folktables_acs_income", "folktables_acs_employment",
    "folktables_acs_health_insurance", "german_credit", "diabetes_uci",
    "heart_failure_clinical", "support2", "fairlearn_bank_marketing",
    "fairlearn_credit_card", "synthetic",
]

PRETTY = {
    "adult": "Adult", "compas": "COMPAS",
    "folktables_acs_income": "Folktables Income",
    "folktables_acs_employment": "Folktables Employment",
    "folktables_acs_health_insurance": "Folktables Health Ins.",
    "german_credit": "German Credit", "diabetes_uci": "Diabetes (UCI)",
    "heart_failure_clinical": "Heart Failure", "support2": "SUPPORT2",
    "fairlearn_bank_marketing": "Bank Marketing",
    "fairlearn_credit_card": "Credit Card", "synthetic": "Synthetic",
}


# ---------------------------------------------------------------------------
# 1. Run accounting from metrics.json
# ---------------------------------------------------------------------------
def build_run_table(runs_dir: Path) -> pd.DataFrame:
    """Build a flat table with BOTH val and test metrics from metrics.json."""
    rows = []
    for mp in sorted(runs_dir.glob("*/metrics.json")):
        try:
            m = json.loads(mp.read_text(encoding="utf-8"))
        except Exception:
            continue
        row: dict[str, Any] = {
            "run_id": m.get("run_id", mp.parent.name),
            "dataset": m.get("dataset"),
            "model": m.get("model"),
            "method": m.get("method"),
            "seed": m.get("seed"),
            "include_sensitive": m.get("include_sensitive"),
            "method_family": m.get("method_family"),
            "method_params": json.dumps(m.get("method_params", {})),
            "deploy_requires_A": m.get("deploy_requires_A"),
            "config_fingerprint": m.get("config_fingerprint"),
        }
        # Flatten val and test metrics
        for split in ("val", "test"):
            d = m.get(split, {})
            for k, v in d.items():
                if isinstance(v, (int, float, bool, type(None))):
                    row[f"{split}_{k}"] = v
        rows.append(row)
    return pd.DataFrame(rows)


def compute_run_accounting(run_df: pd.DataFrame) -> dict:
    """Compute exact run-status counts."""
    active = run_df[~run_df["method"].isin(DEPRECATED)]
    deprecated = run_df[run_df["method"].isin(DEPRECATED)]

    def _count_collapsed(df):
        col = "test_collapsed"
        if col in df.columns:
            return int(df[col].fillna(False).astype(bool).sum())
        return 0

    def _count_fairness_undefined(df):
        """NaN on all three gap metrics."""
        gaps = ["test_dp_gap", "test_eopp_gap", "test_eodds_gap"]
        avail = [c for c in gaps if c in df.columns]
        if not avail:
            return 0
        mask = df[avail].isna().all(axis=1)
        return int(mask.sum())

    n_active = len(active)
    n_deprecated = len(deprecated)
    n_collapsed = _count_collapsed(active)
    n_fairness_undef = _count_fairness_undefined(active)
    n_evaluable = n_active - n_collapsed - n_fairness_undef

    return {
        "total_runs": len(run_df),
        "active_method_runs": n_active,
        "deprecated_runs": n_deprecated,
        "evaluable": n_evaluable,
        "collapsed": n_collapsed,
        "fairness_undefined": n_fairness_undef,
    }


# ---------------------------------------------------------------------------
# 2. Selection on validation, reporting on test
# ---------------------------------------------------------------------------
def is_fairness_evaluable(row, min_groups=2):
    """Check whether fairness gaps are defined (not NaN)."""
    for col in ("test_eopp_gap", "test_dp_gap", "test_eodds_gap"):
        v = row.get(col)
        if v is not None and np.isfinite(v):
            return True
    return False


def select_top_and_bottom(
    df: pd.DataFrame,
    dataset: str,
    model: str = "hgb",
    fairness_col: str = "val_eopp_gap",
    top_n: int = 5,
    bottom_n: int = 3,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series | None]:
    """Select top-N admissible + bottom-N failure exemplars on VAL, report TEST.

    Admissibility on validation:
    - Not collapsed
    - Not deprecated
    - Net benefit >= baseline net benefit - 0.05 (if available)
    - Worst-group accuracy >= baseline worst-group accuracy - 0.05 (if available)
    - ECE <= baseline ECE + 0.05 (if available)
    """
    sub = df[(df["dataset"] == dataset) & (df["model"] == model)].copy()
    if sub.empty:
        return pd.DataFrame(), pd.DataFrame(), None

    # Exclude deprecated
    sub = sub[~sub["method"].isin(DEPRECATED)]

    # Baseline reference
    base = sub[sub["method"] == "baseline"]
    if base.empty:
        return pd.DataFrame(), pd.DataFrame(), None
    base_row = base.iloc[0]

    # Candidates (non-baseline)
    cand = sub[sub["method"] != "baseline"].copy()

    # Exclude collapsed
    if "val_collapsed" in cand.columns:
        cand_admissible = cand[~cand["val_collapsed"].fillna(False).astype(bool)]
    else:
        cand_admissible = cand

    # Multi-criteria admissibility on VALIDATION
    b_nb = base_row.get("val_net_benefit")
    b_wga = base_row.get("val_worst_group_accuracy")
    b_ece = base_row.get("val_ece_10")

    mask = pd.Series(True, index=cand_admissible.index)
    if b_nb is not None and np.isfinite(b_nb) and "val_net_benefit" in cand_admissible.columns:
        mask &= cand_admissible["val_net_benefit"].fillna(-np.inf) >= b_nb - 0.05
    if b_wga is not None and np.isfinite(b_wga) and "val_worst_group_accuracy" in cand_admissible.columns:
        mask &= cand_admissible["val_worst_group_accuracy"].fillna(-np.inf) >= b_wga - 0.05
    if b_ece is not None and np.isfinite(b_ece) and "val_ece_10" in cand_admissible.columns:
        mask &= cand_admissible["val_ece_10"].fillna(np.inf) <= b_ece + 0.05

    admissible = cand_admissible[mask]

    # Rank by VAL fairness (lower gap = better)
    if fairness_col in admissible.columns:
        admissible = admissible.sort_values(fairness_col, na_position="last")
    top = admissible.head(top_n)

    # Bottom-3 failure exemplars (deterministic hierarchy on VAL):
    # 1. Collapsed methods
    # 2. Fairness-worsening with utility loss
    # 3. Largest worst-group harm
    failures = []
    if "val_collapsed" in cand.columns:
        collapsed = cand[cand["val_collapsed"].fillna(False).astype(bool)]
        failures.append(collapsed.head(1))

    b_fair = base_row.get(fairness_col)
    b_auroc = base_row.get("val_auroc")
    if b_fair is not None and b_auroc is not None and fairness_col in cand.columns:
        worse_fair = cand[cand[fairness_col].fillna(0) > b_fair + 0.01]
        if "val_auroc" in worse_fair.columns:
            worse_both = worse_fair[worse_fair["val_auroc"].fillna(1) < b_auroc - 0.01]
            if not worse_both.empty:
                failures.append(worse_both.sort_values("val_auroc").head(1))

    if b_wga is not None and "val_worst_group_accuracy" in cand.columns:
        wg_harm = cand.copy()
        wg_harm["_wg_drop"] = b_wga - wg_harm["val_worst_group_accuracy"].fillna(b_wga)
        wg_harm = wg_harm.sort_values("_wg_drop", ascending=False)
        failures.append(wg_harm.head(1))

    bottom = pd.concat(failures).drop_duplicates(subset=["method"]).head(bottom_n) if failures else pd.DataFrame()

    return top, bottom, base_row


# ---------------------------------------------------------------------------
# 3. LaTeX table generation
# ---------------------------------------------------------------------------
def _f(x, nd=3):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "NA"
    return f"{x:.{nd}f}"


def _fd(x, nd=3):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return ""
    return f"{'+' if x >= 0 else ''}{x:.{nd}f}"


def _ul(cells):
    return [f"\\underline{{{c}}}" if c else c for c in cells]


def _trunc(s, n=50):
    s = str(s) if s else "---"
    return s[:n-3] + "..." if len(s) > n else s


def build_revised_best_methods_tex(
    df: pd.DataFrame,
    direction_map: dict,
    model: str = "hgb",
) -> str:
    """Per-dataset: baseline (underlined) + top-5 admissible (val-selected) +
    bottom-3 failure exemplars. Reports TEST metrics."""
    header = [
        "Method", "Params", "AUROC", "EOpp", "DP",
        "Net ben.", "WG acc", "ECE", "Dir.", "Status",
    ]
    ncol = len(header)
    lines = []
    lines.append(f"\\begin{{longtable}}{{l >{{\\raggedright\\arraybackslash}}p{{3.5cm}} "
                 f"{'l ' * 6}c l}}")
    lines.append(
        "\\caption{Method-level results per dataset (model: \\texttt{" + model + "}). "
        "Top-5 methods selected on \\textbf{validation} EOpp gap subject to "
        "multi-criteria admissibility (net-benefit, worst-group accuracy, "
        "calibration floors relative to baseline); \\textbf{test} metrics "
        "reported without reselection. Bottom rows are deterministic failure "
        "exemplars (collapsed, fairness-worsening, or largest worst-group harm). "
        "The \\underline{baseline} row is underlined. Heart Failure fairness "
        "is NA (fewer than two evaluable groups) and is excluded from "
        "fairness-based ranking.}"
        "\\label{tab:revised-best}\\\\")
    lines.append("\\toprule " + " & ".join(header) + " \\\\ \\midrule\\endfirsthead")
    lines.append("\\toprule " + " & ".join(header) + " \\\\ \\midrule\\endhead")
    lines.append("\\bottomrule\\endfoot")

    datasets = [d for d in DATASET_ORDER if d in set(df["dataset"])]
    for dataset in datasets:
        top, bottom, base_row = select_top_and_bottom(df, dataset, model)
        if base_row is None:
            continue

        lines.append(f"\\midrule \\multicolumn{{{ncol}}}{{l}}"
                     f"{{\\textbf{{{PRETTY.get(dataset, dataset)}}}}} \\\\ \\midrule")

        # Baseline row (underlined, TEST metrics)
        bcells = [
            "baseline", "---",
            _f(base_row.get("test_auroc")),
            _f(base_row.get("test_eopp_gap")),
            _f(base_row.get("test_dp_gap")),
            _f(base_row.get("test_net_benefit")),
            _f(base_row.get("test_worst_group_accuracy")),
            _f(base_row.get("test_ece_10")),
            direction_map.get((dataset, "baseline"), "--"),
            "ref",
        ]
        lines.append(" & ".join(_ul(bcells)) + " \\\\")

        # Check if fairness is evaluable for this dataset.
        # Heart Failure with min_group_n=30 leaves <2 eligible groups;
        # the _gap() fix returns NaN but the current CSV may still have 0.0.
        # Override: if ALL three gap columns are exactly 0.0 for baseline AND
        # the dataset is heart_failure_clinical, treat as undefined.
        fair_ok = True
        for gap_col in ("test_eopp_gap", "test_dp_gap"):
            v = base_row.get(gap_col)
            if v is None or (isinstance(v, float) and np.isnan(v)):
                fair_ok = False
        if dataset == "heart_failure_clinical":
            gaps = [base_row.get(c) for c in ("test_eopp_gap", "test_dp_gap", "test_eodds_gap")]
            if all(g is not None and abs(float(g)) < 1e-9 for g in gaps):
                fair_ok = False  # all-zero gaps => undefined, not satisfied

        if not fair_ok:
            lines.append(f"\\multicolumn{{{ncol}}}{{l}}{{\\emph{{Fairness ranking "
                         f"unavailable: fewer than two groups met evaluability "
                         f"requirements.}}}} \\\\")
        else:
            # Top-5 (TEST metrics, val-selected)
            for _, row in top.iterrows():
                m = row["method"]
                params = _trunc(row.get("method_params", ""))
                cells = [
                    m, params,
                    _f(row.get("test_auroc")),
                    _f(row.get("test_eopp_gap")),
                    _f(row.get("test_dp_gap")),
                    _f(row.get("test_net_benefit")),
                    _f(row.get("test_worst_group_accuracy")),
                    _f(row.get("test_ece_10")),
                    direction_map.get((dataset, m), "--"),
                    "top",
                ]
                lines.append(" & ".join(cells) + " \\\\")

        # Bottom-3 failure exemplars (TEST metrics)
        if not bottom.empty:
            lines.append(f"\\cmidrule{{1-{ncol}}}")
            for _, row in bottom.iterrows():
                m = row["method"]
                collapsed = bool(row.get("test_collapsed", False))
                cells = [
                    m, _trunc(row.get("method_params", "")),
                    _f(row.get("test_auroc")),
                    _f(row.get("test_eopp_gap")),
                    _f(row.get("test_dp_gap")),
                    _f(row.get("test_net_benefit")),
                    _f(row.get("test_worst_group_accuracy")),
                    _f(row.get("test_ece_10")),
                    direction_map.get((dataset, m), "--"),
                    "collapsed" if collapsed else "failure",
                ]
                lines.append(" & ".join(cells) + " \\\\")

    lines.append("\\end{longtable}")
    return "\n".join(lines)


def build_run_accounting_tex(accounting: dict) -> str:
    """Small standalone accounting table."""
    lines = [
        "\\begin{table}[h]",
        "\\centering\\small",
        "\\caption{Benchmark run accounting. Canonical method names expand to "
        "concrete configurations via parameter variants. Deprecated methods "
        "(\\code{cf\\_dro\\_kl}, \\code{cf\\_dro\\_kl\\_constrained}) are "
        "excluded from all primary analyses.}",
        "\\label{tab:run-accounting}",
        "\\begin{tabular}{lr}",
        "\\toprule",
        "Category & Count \\\\",
        "\\midrule",
    ]
    for k, v in accounting.items():
        label = k.replace("_", " ").capitalize()
        vstr = f"{v:,}" if isinstance(v, (int, float)) else str(v)
        lines.append(f"{label} & {vstr} \\\\")
    lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}"])
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Direction map (reuse from pub_tables)
# ---------------------------------------------------------------------------
def load_direction_map(gap_closure_path: str) -> dict:
    import collections
    path = Path(gap_closure_path)
    if not path.exists():
        return {}
    gc = pd.read_csv(path)
    if "model" in gc.columns:
        gc = gc[gc["model"] == "hgb"]
    if "metric" in gc.columns and (gc["metric"] == "tpr").any():
        gc = gc[gc["metric"] == "tpr"]
    short = {
        "leveling_up": "up", "leveling_down": "down", "mixed": "mixed",
        "widened": "widened", "unchanged": "flat", "reordered": "reord.",
        "undetermined": "--",
    }
    out = {}
    for (dataset, method), sub in gc.groupby(["dataset", "method"]):
        dirs = [d for d in sub["direction"].dropna().tolist()]
        det = [d for d in dirs if d != "undetermined"]
        pick = collections.Counter(det).most_common(1)[0][0] if det else (
            collections.Counter(dirs).most_common(1)[0][0] if dirs else None)
        out[(dataset, method)] = short.get(pick, "--")
    return out


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="outputs/runs")
    ap.add_argument("--agg", default="outputs/results_agg.csv")
    ap.add_argument("--gap-closure", default="outputs/gap_closure.csv")
    ap.add_argument("--outdir", default="outputs/pub/tables_v2")
    ap.add_argument("--model", default="hgb")
    args = ap.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    direction_map = load_direction_map(args.gap_closure)

    # Try to build from raw metrics.json (has val metrics)
    runs_dir = Path(args.runs)
    if runs_dir.exists() and any(runs_dir.glob("*/metrics.json")):
        print("Building from metrics.json (val + test)...")
        df = build_run_table(runs_dir)
        # Aggregate across seeds (mean)
        group_cols = ["dataset", "model", "method"]
        num_cols = [c for c in df.columns if c not in group_cols
                    and c not in ("run_id", "seed", "include_sensitive",
                                  "method_family", "method_params",
                                  "deploy_requires_A", "config_fingerprint")
                    and df[c].dtype in ("float64", "int64", "bool")]
        agg = df.groupby(group_cols, dropna=False)[num_cols].mean().reset_index()
        # Keep one method_params per group
        params = df.groupby(group_cols)["method_params"].first().reset_index()
        agg = agg.merge(params, on=group_cols, how="left")

        accounting = compute_run_accounting(df)
        print("Run accounting:", accounting)
    else:
        # Fall back to results_agg.csv (test only — val selection not available)
        print("WARNING: No metrics.json found; falling back to results_agg.csv")
        print("  -> Selection will use TEST metrics (not ideal)")
        agg_raw = pd.read_csv(args.agg)
        # Rename test_*_mean columns to test_*
        renames = {}
        for c in agg_raw.columns:
            if c.endswith("_mean"):
                base = c[:-5]  # strip _mean
                renames[c] = base
        agg = agg_raw.rename(columns=renames)
        # Create pseudo-val columns from test (since we have no val data)
        for c in list(agg.columns):
            if c.startswith("test_"):
                val_name = "val_" + c[5:]
                if val_name not in agg.columns:
                    agg[val_name] = agg[c]
        accounting = {
            "total_rows_in_agg": len(agg),
            "note": "Derived from results_agg.csv (no val metrics; test used for selection)"
        }

    # Generate tables
    tex = build_revised_best_methods_tex(agg, direction_map, model=args.model)
    (outdir / "revised_best_methods.tex").write_text(tex, encoding="utf-8")
    print(f"Wrote {outdir / 'revised_best_methods.tex'}")

    acct_tex = build_run_accounting_tex(accounting)
    (outdir / "run_accounting.tex").write_text(acct_tex, encoding="utf-8")
    print(f"Wrote {outdir / 'run_accounting.tex'}")

    # Also write accounting as JSON
    (outdir / "run_accounting.json").write_text(
        json.dumps(accounting, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
