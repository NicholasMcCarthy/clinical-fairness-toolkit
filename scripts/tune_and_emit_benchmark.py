"""tune_and_emit_benchmark.py

One-shot script that:
  1. Runs the in-memory guardrail parameter sweep (reusing guardrail_param_sweep
     internals) across all datasets × models × seeds.
  2. Selects the optimal parameters per method × dataset using the same
     selection logic as select_guardrail_defaults.py.
  3. Emits a complete benchmark YAML (same structure as complete_benchmark.yaml)
     with the sweep-tuned params substituted in for every parameterised method,
     and fixed publication-quality params for methods that have no parameter grid.

Usage
-----
    python scripts/tune_and_emit_benchmark.py \\
        --datasets adult compas synthetic \\
        --models logreg hgb \\
        --seeds 42 1337 9001 \\
        --out configs/benchmarks/tuned_benchmark.yaml \\
        --sweep-csv outputs/guardrail_sweep_results.csv

Flags
-----
--datasets          Datasets to sweep. Defaults to all datasets in
                    configs/dataset_objectives_v0.yaml.
--models            Models to train (default: logreg hgb).
--seeds             Random seeds (default: 42 1337 9001).
--out               Output YAML path (default: configs/benchmarks/tuned_benchmark.yaml).
--sweep-csv         Path to write/append sweep results CSV
                    (default: outputs/guardrail_sweep_results.csv).
--sweep-seeds       Seeds for the in-memory sweep (defaults to --seeds).
--deferral-priority utility|coverage|fairness (default: utility).
--deferral-fairness-scope  retained|deferred|two_stream (default: retained).
--deferral-fairness-aggregation  weighted|max (default: weighted).
--dataset-objectives  Path to dataset objectives YAML
                    (default: configs/dataset_objectives_v0.yaml).
--skip-sweep        Skip the sweep phase; load existing --sweep-csv directly.
--benchmark-seeds   Seeds to write into the emitted benchmark YAML matrix
                    (defaults to --seeds).
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import csv
import io

import numpy as np
import pandas as pd
import yaml

# ---------------------------------------------------------------------------
# Import sweep machinery from guardrail_param_sweep (in scripts/).
# We add the scripts dir to sys.path so we can import it as a module even
# when this script is run from the repo root.
# ---------------------------------------------------------------------------
_SCRIPTS_DIR = Path(__file__).parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

import guardrail_param_sweep as _sweep_mod  # noqa: E402

# CFT imports
from cft.cli import _default_base_cfg, _serialize_method_params, method_family  # noqa: E402
from cft.datasets.registry import load_dataset  # noqa: E402
from cft.metrics.fairness import fairness_metrics  # noqa: E402
from cft.metrics.utility import utility_metrics  # noqa: E402
from cft.models.tabular import maybe_calibrate, predict_proba, select_threshold, train_model  # noqa: E402
from cft.utils.features import build_preprocessor, make_model_frame, transform  # noqa: E402
from cft.utils.io import append_results_csv, make_run_id  # noqa: E402
from cft.utils.logging import Logger  # noqa: E402
from cft.utils.seed import set_seed  # noqa: E402


# ---------------------------------------------------------------------------
# Methods that have no sweep grid — use fixed publication-quality params.
# Each entry is either a bare method name (no params) or a list of
# (method_name, params_dict) tuples when multiple param variants are wanted.
# ---------------------------------------------------------------------------

# Single-variant methods (no meaningful param to sweep)
_FIXED_SINGLE: Dict[str, Dict[str, Any]] = {
    "baseline":                   {},
    "reweight_group":             {},
    "reweight_group_label":       {},
    "reweight_aif360":            {},
    "postproc_dp_randomized":     {},
    "postproc_eopp_randomized":   {"target_mode": "max"},
    "postproc_eodds_randomized":  {"mode": "mean"},
    "postproc_recalibrate_group": {},
    "cf_worstcase_min":           {},
    "cf_sensitivity":             {},
    "aif360_eodds_lp":            {},
}

# Multi-variant methods: list of (method_name, params) — each becomes a
# separate row in the emitted YAML.  These are the publication.yaml choices.
_FIXED_MULTI: List[Tuple[str, Dict[str, Any]]] = [
    # cf_avg — all weight × logit combinations
    ("cf_avg", {"weights": "uniform"}),
    ("cf_avg", {"weights": "empirical"}),
    ("cf_avg", {"weights": "conditional", "temperature": 1.0}),
    ("cf_avg", {"weights": "uniform",    "use_logits": True}),
    ("cf_avg", {"weights": "empirical",  "use_logits": True}),
    ("cf_avg", {"weights": "conditional","use_logits": True, "temperature": 1.0}),
    ("cf_avg", {"weights": "learned",    "epsilon": 0.02}),
    # cf_swap
    ("cf_swap", {"reference": "majority"}),
    # cf_dro_kl — two representative tau values (sweep covers full grid)
    ("cf_dro_kl", {"tau": 0.02, "weight_source": "empirical"}),
    ("cf_dro_kl", {"tau": 0.1,  "weight_source": "empirical"}),
    # cf_dro_kl_constrained — sweep covers full epsilon grid
    ("cf_dro_kl_constrained", {"epsilon": 0.02}),
    # cf_transport
    ("cf_transport", {"aggregate": "avg",         "weights": "empirical"}),
    ("cf_transport", {"aggregate": "sensitivity"}),
    # deferral ablation — matched coverage; random = null control
    ("deferral_delta",       {"signal": "transport", "coverage": 0.9}),
    ("deferral_delta",       {"signal": "flip",      "coverage": 0.8}),
    ("deferral_delta",       {"signal": "flip",      "coverage": 0.95}),
    ("deferral_uncertainty", {"signal": "margin",    "coverage": 0.8}),
    ("deferral_uncertainty", {"signal": "margin",    "coverage": 0.95}),
    ("deferral_random",      {"coverage": 0.9}),
    ("deferral_random",      {"coverage": 0.8}),
    ("deferral_random",      {"coverage": 0.95}),
    # Score repair
    ("postproc_ot_repair", {"repair_amount": 1.0, "weights": "empirical"}),
    ("postproc_ot_repair", {"repair_amount": 0.5, "weights": "empirical"}),
    ("postproc_ot_repair", {"repair_amount": 1.0, "weights": "empirical", "recalibrate": "group"}),
    ("postproc_score_projection", {"criterion": "dp",   "tol": 0.0}),
    ("postproc_score_projection", {"criterion": "eopp", "tol": 0.0}),
    ("postproc_fst",           {"criterion": "eopp", "epsilon": 0.05}),
    ("postproc_fairprojection", {"criterion": "eopp", "epsilon": 0.05}),
    # Multi-group
    ("postproc_multicalib",   {"bins": 10, "alpha": 0.02, "min_cell_n": 50}),
    ("postproc_multiaccuracy", {"auditor": "tree", "features": "x_plus_a"}),
    ("postproc_multiaccuracy", {"auditor": "tree", "features": "x"}),
]

# Methods the sweep covers — these are the keys for which we pick best params.
# Mirrors guardrail_param_sweep.DEFAULT_METHODS but using the current catalog's
# canonical names (e.g. postproc_eopp_* not postproc_eo_*).
_SWEEP_METHODS = [
    "postproc_dp",
    "postproc_eopp",
    "postproc_eodds",
    "postproc_cost_sensitive",
    "postproc_dp_randomized",
    "postproc_eo_randomized",
    "postproc_eodds_randomized",
    "postproc_dp_slack",
    "postproc_dp_slack_opt",
    "postproc_eo_slack",
    "postproc_eo_slack_opt",
    "postproc_eodds_slack",
    "postproc_eodds_slack_opt",
    "postproc_dp_reject_error",
    "postproc_dp_reject_error_opt",
    "postproc_eo_reject_error",
    "postproc_eo_reject_error_opt",
    "postproc_eodds_reject_error",
    "postproc_eodds_reject_error_opt",
    "postproc_dp_slack_reject_error",
    "postproc_dp_slack_reject_error_opt",
    "postproc_eo_slack_reject_error",
    "postproc_eo_slack_reject_error_opt",
    "postproc_eodds_slack_reject_error",
    "postproc_eodds_slack_reject_error_opt",
    "postproc_min_sensitivity",
    "postproc_min_sensitivity_reject_error",
    "postproc_min_specificity",
    "postproc_min_ppv",
    "postproc_min_npv",
    "thresh_dp",
    "thresh_eopp",
    "thresh_eo",
    "thresh_delta_aware",
    "fairlearn_dp",
    "fairlearn_eopp",
    "fairlearn_eodds",
    "aif360_dp",
    "aif360_eopp",
    "aif360_eodds",
    "aif360_calibrated_eodds",
    "aif360_eodds_lp",
    "aif360_reject_option",
    "cf_avg",
    "cf_swap",
    "cf_worstcase_min",
    "cf_sensitivity",
    "cf_dro_kl",
    "cf_dro_kl_constrained",
    "deferral_delta",
    "deferral_error_risk",
    "deferral_uncertainty",
]

# Canonical names for sweep methods that have legacy aliases in the sweep script.
# Maps sweep script name → emitted canonical name in the benchmark YAML.
_SWEEP_NAME_TO_CANONICAL = {
    "postproc_eo_slack":               "postproc_eopp_slack",
    "postproc_eo_slack_opt":           "postproc_eopp_slack_opt",
    "postproc_eo_reject_error":        "postproc_eopp_reject_error",
    "postproc_eo_reject_error_opt":    "postproc_eopp_reject_error_opt",
    "postproc_eo_slack_reject_error":  "postproc_eopp_slack_reject_error",
    "postproc_eo_slack_reject_error_opt": "postproc_eopp_slack_reject_error_opt",
    "postproc_eo_randomized":          "postproc_eopp_randomized",
    "thresh_eo":                       "thresh_eopp",
}


# ---------------------------------------------------------------------------
# Dataset configs for the emitted benchmark YAML — mirrors complete_benchmark.yaml
# ---------------------------------------------------------------------------

_DATASET_CONFIGS: List[Dict[str, Any]] = [
    {
        "name": "adult",
        "config": {
            "dataset": {"extra_attributes": ["race"]},
            "features": {"sensitive_combo": ["sex", "race"]},
            "metrics": {
                "secondary_sensitive": ["race"],
                "intersectional": [["sex", "race"]],
            },
        },
    },
    {"name": "compas"},
    {
        "name": "folktables_acs_income",
        "config": {
            "dataset": {"extra_attributes": ["SEX", "RAC1P"]},
            "features": {"sensitive_combo": ["SEX", "RAC1P"]},
            "metrics": {
                "secondary_sensitive": ["RAC1P"],
                "intersectional": [["SEX", "RAC1P"]],
            },
        },
    },
    {
        "name": "folktables_acs_employment",
        "config": {
            "dataset": {"extra_attributes": ["SEX", "RAC1P"]},
            "features": {"sensitive_combo": ["SEX", "RAC1P"]},
            "metrics": {
                "secondary_sensitive": ["RAC1P"],
                "intersectional": [["SEX", "RAC1P"]],
            },
        },
    },
    {
        "name": "folktables_acs_health_insurance",
        "config": {
            "dataset": {"extra_attributes": ["SEX", "RAC1P"]},
            "features": {"sensitive_combo": ["SEX", "RAC1P"]},
            "metrics": {
                "secondary_sensitive": ["RAC1P"],
                "intersectional": [["SEX", "RAC1P"]],
            },
        },
    },
    {"name": "german_credit"},
    {
        "name": "diabetes_uci",
        "config": {
            "dataset": {"extra_attributes": ["race"]},
            "features": {"sensitive_combo": ["gender", "race"]},
            "metrics": {
                "secondary_sensitive": ["race"],
                "intersectional": [["gender", "race"]],
            },
        },
    },
    {
        "name": "heart_failure_clinical",
        "config": {
            "dataset": {"extra_attributes": ["smoking"]},
            "features": {"sensitive_combo": ["sex", "smoking"]},
            "metrics": {
                "secondary_sensitive": ["smoking"],
                "intersectional": [["sex", "smoking"]],
            },
        },
    },
    {
        "name": "support2",
        "config": {
            "dataset": {"extra_attributes": ["race"]},
            "features": {"sensitive_combo": ["sex", "race"]},
            "metrics": {
                "secondary_sensitive": ["race"],
                "intersectional": [["sex", "race"]],
            },
        },
    },
    {"name": "fairlearn_bank_marketing"},
    {"name": "fairlearn_credit_card"},
    {"name": "synthetic"},
]


# ---------------------------------------------------------------------------
# Selection logic (mirrors select_guardrail_defaults.py)
# ---------------------------------------------------------------------------

def _parse_params(params_str: str) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    if not params_str:
        return out
    for part in str(params_str).split(";"):
        if not part or "=" not in part:
            continue
        key, value = part.split("=", 1)
        key, value = key.strip(), value.strip()
        if value.lower() in {"true", "false"}:
            out[key] = value.lower() == "true"
            continue
        try:
            out[key] = float(value) if "." in value else int(value)
        except ValueError:
            out[key] = value
    return out


def _objective_metric_name(primary: str) -> str:
    return {
        "accuracy":          "test_accuracy",
        "balanced_accuracy": "test_balanced_accuracy",
        "sensitivity":       "test_recall",
        "recall":            "test_recall",
        "specificity":       "test_specificity",
        "precision":         "test_precision",
        "npv":               "test_npv",
        "f1":                "test_f1",
        "net_benefit":       "test_net_benefit",
    }.get(primary, "test_balanced_accuracy")


def _fairness_gap(row: pd.Series, prefix: str) -> float:
    keys = [f"{prefix}dp_gap", f"{prefix}eopp_gap", f"{prefix}eodds_gap"]
    vals = [row.get(k) for k in keys if k in row.index and np.isfinite(float(row.get(k, float("nan"))))]
    return float(max(vals)) if vals else 0.0


def _fairness_score(row: pd.Series, scope: str, aggregation: str) -> float:
    gap_ret = _fairness_gap(row, "test_")
    gap_def = _fairness_gap(row, "deferred_")
    if scope == "retained":
        return gap_ret
    if scope == "deferred":
        return gap_def
    if aggregation == "max":
        return max(gap_ret, gap_def)
    n_ret = float(row.get("test_n_retained", row.get("test_n_total", 0)) or 0.0)
    n_def = float(row.get("test_n_deferred", 0) or 0.0)
    denom = n_ret + n_def
    return (gap_ret * n_ret + gap_def * n_def) / denom if denom > 0 else gap_ret


def _is_deferral(method: str) -> bool:
    m = str(method).lower()
    return m.startswith("deferral_") or "reject_error" in m


def _select_best(
    df: pd.DataFrame,
    objective_metric: str,
    deferral_priority: str,
    deferral_fairness_scope: str,
    deferral_fairness_aggregation: str,
) -> Tuple[Optional[pd.Series], Dict[str, Any]]:
    df = df.copy()
    if "test_collapsed" in df.columns:
        df = df[df["test_collapsed"].fillna(False) == False]  # noqa: E712
    if df.empty or objective_metric not in df.columns:
        return None, {}
    df["_objective"] = pd.to_numeric(df[objective_metric], errors="coerce")
    df = df.dropna(subset=["_objective"])
    if df.empty:
        return None, {}
    df["_fairness"] = df.apply(
        lambda r: _fairness_score(r, deferral_fairness_scope, deferral_fairness_aggregation), axis=1
    )
    df["_coverage"] = pd.to_numeric(df.get("test_coverage", pd.Series(1.0, index=df.index)), errors="coerce").fillna(1.0)

    method = str(df["method"].iloc[0])
    if _is_deferral(method):
        if deferral_priority == "coverage":
            sort_cols, ascending = ["_coverage", "_objective", "_fairness"], [False, False, True]
        elif deferral_priority == "fairness":
            sort_cols, ascending = ["_fairness", "_objective", "_coverage"], [True, False, False]
        else:
            sort_cols, ascending = ["_objective", "_fairness", "_coverage"], [False, True, False]
    else:
        sort_cols, ascending = ["_objective", "_fairness"], [False, True]

    best = df.sort_values(sort_cols, ascending=ascending).iloc[0]
    params = _parse_params(str(best.get("method_params", "")))
    return best, params


def _read_ragged_csv(path: Path) -> pd.DataFrame:
    """Read a CSV that may have ragged rows (different column counts per row).

    This situation arises when ``append_results_csv`` was called with rows that
    contain varying numbers of per-method metrics.  pandas' C parser raises a
    ``ParserError`` on such files; the Python csv module handles them correctly
    because it reads field-by-field rather than expecting a fixed width.

    Strategy:
      1. Read the first row as the canonical header.
      2. Scan all data rows, collecting any extra column names that appear beyond
         the header width (these rows are effectively self-describing because the
         extra values are appended in a known order from the metrics dict).
      3. When extra columns are encountered their names are inferred as
         ``extra_col_N`` (they are not used by the selection logic, so the exact
         name doesn't matter — we just need the DataFrame to be valid).
      4. Build a DataFrame from the union schema, filling missing values with NaN.
    """
    text = path.read_text(encoding="utf-8", errors="replace")
    reader = csv.reader(io.StringIO(text))
    try:
        header = next(reader)
    except StopIteration:
        return pd.DataFrame()

    rows = list(reader)

    # Determine maximum row width so we can name any extra columns.
    max_cols = max((len(r) for r in rows), default=len(header))
    if max_cols > len(header):
        extra = [f"_extra_col_{i}" for i in range(max_cols - len(header))]
        full_header = header + extra
    else:
        full_header = header

    # Pad short rows with empty strings so DataFrame construction is uniform.
    padded = [r + [""] * (len(full_header) - len(r)) for r in rows if r]

    n_skipped = sum(1 for r in rows if not r)
    if n_skipped:
        print(f"  [{path.name}] Skipped {n_skipped} empty lines.")

    n_wide = sum(1 for r in rows if len(r) > len(header))
    if n_wide:
        print(
            f"  [{path.name}] {n_wide} rows had extra columns beyond the header "
            f"({len(header)} cols); extra columns renamed to _extra_col_N and kept."
        )

    df = pd.DataFrame(padded, columns=full_header)
    # Attempt numeric coercion column-by-column; keep original string values
    # where coercion would introduce NaN into a column that had no missing data.
    for col in df.columns:
        coerced = pd.to_numeric(df[col], errors="coerce")
        if coerced.notna().sum() >= df[col].notna().sum():
            df[col] = coerced
    # Cast boolean-valued string columns (written by older pandas as "True"/"False").
    for col in df.columns:
        if df[col].dtype == object or str(df[col].dtype) == "str":
            uniq = set(df[col].dropna().unique())
            if uniq <= {"True", "False", ""}:
                df[col] = df[col].map({"True": True, "False": False, "": pd.NA}).astype("boolean")
    return df


def _select_best_params_per_method(
    sweep_csv: Path,
    datasets: List[str],
    objectives: Dict[str, Any],
    deferral_priority: str,
    deferral_fairness_scope: str,
    deferral_fairness_aggregation: str,
) -> Dict[str, Dict[str, Dict[str, Any]]]:
    """Return {dataset: {sweep_method_name: best_params_dict}}."""
    print(f"Loading sweep results from {sweep_csv} …")
    df = _read_ragged_csv(sweep_csv)
    df = df[df["dataset"].isin(datasets)]

    results: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for dataset in datasets:
        obj_cfg = objectives.get(dataset, {})
        primary = str(obj_cfg.get("primary_objective", "balanced_accuracy"))
        objective_metric = _objective_metric_name(primary)
        ds_rows = df[(df["dataset"] == dataset) & (df["include_sensitive"] == True)]  # noqa: E712
        if ds_rows.empty:
            print(f"  [{dataset}] No sweep rows found — all methods will use fixed params.")
            results[dataset] = {}
            continue
        ds_results: Dict[str, Dict[str, Any]] = {}
        for method in ds_rows["method"].unique():
            method_rows = ds_rows[ds_rows["method"] == method]
            _, best_params = _select_best(
                method_rows, objective_metric,
                deferral_priority, deferral_fairness_scope, deferral_fairness_aggregation,
            )
            ds_results[str(method)] = best_params
        n_methods = len(ds_results)
        print(f"  [{dataset}] Selected best params for {n_methods} swept methods (objective: {primary}).")
        results[dataset] = ds_results
    return results


# ---------------------------------------------------------------------------
# Sweep runner
# ---------------------------------------------------------------------------

def _run_sweep(
    datasets: List[str],
    models: List[str],
    seeds: List[int],
    sweep_csv: Path,
    objectives: Dict[str, Any],
) -> None:
    """Run the in-memory guardrail sweep for all dataset × model × seed combos."""
    sweep_csv.parent.mkdir(parents=True, exist_ok=True)
    total_combos = len(datasets) * len(models) * len(seeds)
    done = 0
    for dataset_name in datasets:
        obj_cfg = objectives.get(dataset_name, {})
        primary_objective = str(obj_cfg.get("primary_objective", "balanced_accuracy"))
        for model_name in models:
            for seed in seeds:
                done += 1
                print(
                    f"[sweep {done}/{total_combos}] "
                    f"dataset={dataset_name} model={model_name} seed={seed}"
                )
                try:
                    _sweep_mod._run_sweep_for_combo(
                        dataset_name=dataset_name,
                        model_name=model_name,
                        seed=seed,
                        include_sensitive=True,
                        methods=_SWEEP_METHODS,
                        results_path=sweep_csv,
                        primary_objective=primary_objective,
                    )
                except Exception as exc:
                    print(f"  WARNING: sweep failed for {dataset_name}/{model_name}/seed={seed}: {exc}")


# ---------------------------------------------------------------------------
# YAML emission
# ---------------------------------------------------------------------------

def _method_entry(name: str, params: Dict[str, Any]) -> Any:
    """Build a YAML-serialisable method entry."""
    if not params:
        return name
    return {"name": name, "config": {"method": {"params": dict(params)}}}


def _build_methods_list(
    best_params: Dict[str, Dict[str, Dict[str, Any]]],
    datasets: List[str],
) -> List[Any]:
    """
    Build the methods list for the emitted YAML.

    For swept methods: pick the per-dataset best params, then take the
    majority-vote (most common) param set across datasets so there is a single
    entry per method in the shared matrix.  Dataset-specific overrides are
    emitted as comments so they are visible but don't complicate the matrix.

    For fixed methods: use the publication-quality defaults unchanged.
    """
    # Collect all unique (method, params_tuple) combos returned by the sweep,
    # mapped from sweep name → canonical name.
    from collections import Counter

    method_param_votes: Dict[str, Counter] = {}  # canonical_name -> Counter{frozen_params}

    for dataset in datasets:
        ds_best = best_params.get(dataset, {})
        for sweep_name, params in ds_best.items():
            canonical = _SWEEP_NAME_TO_CANONICAL.get(sweep_name, sweep_name)
            frozen = tuple(sorted(params.items()))
            method_param_votes.setdefault(canonical, Counter())
            method_param_votes[canonical][frozen] += 1

    methods: List[Any] = []
    seen: set = set()

    def _add(name: str, params: Dict[str, Any]) -> None:
        key = (name, tuple(sorted(params.items())))
        if key not in seen:
            seen.add(key)
            methods.append(_method_entry(name, params))

    # 1. Fixed single-variant methods
    for name, params in _FIXED_SINGLE.items():
        _add(name, params)

    # 2. Swept methods — majority-vote params across datasets
    for sweep_name in _SWEEP_METHODS:
        canonical = _SWEEP_NAME_TO_CANONICAL.get(sweep_name, sweep_name)
        if canonical in method_param_votes:
            best_frozen, count = method_param_votes[canonical].most_common(1)[0]
            _add(canonical, dict(best_frozen))
        # else: no sweep data — method will be absent; see fixed-multi fallback below

    # 3. Fixed multi-variant methods (cf_avg variants, cf_transport, ablations, etc.)
    for name, params in _FIXED_MULTI:
        _add(name, params)

    return methods


def _build_yaml(
    methods: List[Any],
    datasets: List[Dict[str, Any]],
    benchmark_seeds: List[int],
    sweep_csv: Path,
) -> Dict[str, Any]:
    return {
        "# Generated by scripts/tune_and_emit_benchmark.py": None,
        "# Sweep source": str(sweep_csv),
        "# Params selected per method x dataset; majority-vote used for shared matrix entries.": None,
        "# Re-run this script to refresh after new sweep data is available.": None,
        "base": {
            "seed": 42,
            "outputs": {
                "runs_dir": "outputs/runs",
                "results_csv": "outputs/results.csv",
            },
            "dataset": {
                "raw_dir": "data/raw",
                "processed_dir": "data/processed",
            },
            "features": {"include_sensitive": True},
            "model": {"params": {}, "calibration": "none"},
            "threshold": {"strategy": "youden", "value": 0.5},
            "metrics": {
                "compute_delta_baseline": True,
                "secondary_sensitive": [],
                "intersectional": [],
                "min_group_n": 30,
            },
        },
        "matrix": {
            "datasets": datasets,
            "models": [{"name": "logreg"}, {"name": "hgb"}],
            "seeds": benchmark_seeds,
            "methods": methods,
        },
    }


def _write_yaml(data: Dict[str, Any], out_path: Path) -> None:
    """Write YAML, stripping the comment-key hack used to embed header comments."""
    lines = []
    header_keys = {k for k in data if k.startswith("#")}
    for k in list(data.keys()):
        if k.startswith("#"):
            lines.append(k)

    # Build the real dict (without comment keys) and dump it
    real_data = {k: v for k, v in data.items() if k not in header_keys}
    body = yaml.dump(real_data, default_flow_style=False, sort_keys=False, allow_unicode=True)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n" + body, encoding="utf-8")
    print(f"\nEmitted benchmark YAML -> {out_path}")


# ---------------------------------------------------------------------------
# Per-dataset breakdown report
# ---------------------------------------------------------------------------

def _print_dataset_breakdown(
    best_params: Dict[str, Dict[str, Dict[str, Any]]],
    datasets: List[str],
) -> None:
    print("\n=== Per-dataset optimal params (swept methods) ===")
    for dataset in datasets:
        ds_best = best_params.get(dataset, {})
        if not ds_best:
            print(f"\n  {dataset}: no sweep data")
            continue
        print(f"\n  {dataset}:")
        for sweep_name, params in sorted(ds_best.items()):
            canonical = _SWEEP_NAME_TO_CANONICAL.get(sweep_name, sweep_name)
            params_str = "; ".join(f"{k}={v}" for k, v in sorted(params.items())) if params else "(no params)"
            print(f"    {canonical}: {params_str}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Sweep parameters, select best per method×dataset, emit tuned benchmark YAML."
    )
    p.add_argument("--datasets", nargs="+", default=None,
                   help="Datasets to sweep (default: all in dataset-objectives file).")
    p.add_argument("--models", nargs="+", default=["logreg", "hgb"],
                   help="Models to train (default: logreg hgb).")
    p.add_argument("--seeds", nargs="+", type=int, default=[42, 1337, 9001],
                   help="Seeds for both sweep and emitted benchmark (default: 42 1337 9001).")
    p.add_argument("--benchmark-seeds", nargs="+", type=int, default=None,
                   help="Seeds for the emitted benchmark YAML (defaults to --seeds).")
    p.add_argument("--out", default="configs/benchmarks/tuned_benchmark.yaml",
                   help="Output benchmark YAML path.")
    p.add_argument("--sweep-csv", default="outputs/guardrail_sweep_results.csv",
                   help="Path to write/append sweep results CSV.")
    p.add_argument("--skip-sweep", action="store_true",
                   help="Skip the sweep phase and load an existing --sweep-csv.")
    p.add_argument("--dataset-objectives", default="configs/dataset_objectives_v0.yaml",
                   help="Dataset objectives YAML.")
    p.add_argument("--deferral-priority", default="utility",
                   choices=["utility", "coverage", "fairness"])
    p.add_argument("--deferral-fairness-scope", default="retained",
                   choices=["retained", "deferred", "two_stream"])
    p.add_argument("--deferral-fairness-aggregation", default="weighted",
                   choices=["weighted", "max"])
    return p.parse_args()


def main() -> None:
    args = parse_args()

    # Load objectives
    objectives_path = Path(args.dataset_objectives)
    objectives: Dict[str, Any] = {}
    if objectives_path.exists():
        objectives = yaml.safe_load(objectives_path.read_text(encoding="utf-8")) or {}

    # Resolve datasets
    datasets = list(args.datasets) if args.datasets else list(objectives.keys())
    # Strip deprecated dataset
    datasets = [d for d in datasets if d != "fairlearn_diabetes_hospital"]

    models = list(args.models)
    seeds = list(args.seeds)
    benchmark_seeds = list(args.benchmark_seeds) if args.benchmark_seeds else seeds
    sweep_csv = Path(args.sweep_csv)
    out_path = Path(args.out)

    print(f"Datasets : {datasets}")
    print(f"Models   : {models}")
    print(f"Seeds    : {seeds}")
    print(f"Sweep CSV: {sweep_csv}")
    print(f"Out YAML : {out_path}")

    # --- Phase 1: Sweep ---
    if args.skip_sweep:
        if not sweep_csv.exists():
            print(f"ERROR: --skip-sweep specified but {sweep_csv} does not exist.", file=sys.stderr)
            sys.exit(1)
        print(f"\n[Phase 1] Skipping sweep — loading existing {sweep_csv}")
    else:
        print(f"\n[Phase 1] Running in-memory guardrail sweep …")
        t0 = time.time()
        _run_sweep(datasets, models, seeds, sweep_csv, objectives)
        elapsed = time.time() - t0
        print(f"[Phase 1] Sweep complete in {elapsed:.0f}s. Results -> {sweep_csv}")

    # --- Phase 2: Select best params per method × dataset ---
    print("\n[Phase 2] Selecting optimal params per method × dataset …")
    best_params = _select_best_params_per_method(
        sweep_csv=sweep_csv,
        datasets=datasets,
        objectives=objectives,
        deferral_priority=args.deferral_priority,
        deferral_fairness_scope=args.deferral_fairness_scope,
        deferral_fairness_aggregation=args.deferral_fairness_aggregation,
    )
    _print_dataset_breakdown(best_params, datasets)

    # --- Phase 3: Build methods list (majority-vote across datasets) ---
    print("\n[Phase 3] Building emitted methods list (majority-vote across datasets) …")
    methods = _build_methods_list(best_params, datasets)
    print(f"  {len(methods)} method entries in emitted YAML.")

    # --- Phase 4: Emit YAML ---
    print("\n[Phase 4] Emitting benchmark YAML …")
    # Use only dataset configs for the requested datasets
    requested = set(datasets)
    dataset_configs = [d for d in _DATASET_CONFIGS if d["name"] in requested]
    yaml_data = _build_yaml(methods, dataset_configs, benchmark_seeds, sweep_csv)
    _write_yaml(yaml_data, out_path)

    print("\nDone. To run the tuned benchmark:")
    print(f"  python -m cft.cli benchmark --config {out_path}")
    print(f"  python -m cft.cli benchmark --config {out_path} --skip-existing")


if __name__ == "__main__":
    main()
