from __future__ import annotations

"""Select default guardrail parameters from sweep results."""

import argparse
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd
import yaml


def _parse_params(params: str) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    if not params:
        return out
    for part in str(params).split(";"):
        if not part or "=" not in part:
            continue
        key, value = part.split("=", 1)
        key = key.strip()
        value = value.strip()
        if value.lower() in {"true", "false"}:
            out[key] = value.lower() == "true"
            continue
        try:
            if "." in value:
                out[key] = float(value)
            else:
                out[key] = int(value)
            continue
        except ValueError:
            out[key] = value
    return out


def _objective_metric_name(primary: str) -> str:
    mapping = {
        "accuracy": "test_accuracy",
        "balanced_accuracy": "test_balanced_accuracy",
        "sensitivity": "test_recall",
        "recall": "test_recall",
        "specificity": "test_specificity",
        "precision": "test_precision",
        "npv": "test_npv",
        "f1": "test_f1",
        "net_benefit": "test_net_benefit",
    }
    return mapping.get(primary, "test_balanced_accuracy")


def _fairness_gap(row: pd.Series, prefix: str) -> float:
    keys = [f"{prefix}dp_gap", f"{prefix}eopp_gap", f"{prefix}eodds_gap"]
    vals = [row.get(k) for k in keys]
    vals = [v for v in vals if v is not None and np.isfinite(v)]
    return float(max(vals)) if vals else 0.0


def _fairness_score(
    row: pd.Series,
    scope: str,
    aggregation: str,
) -> float:
    gap_ret = _fairness_gap(row, "test_")
    gap_def = _fairness_gap(row, "deferred_")
    if scope == "retained":
        return gap_ret
    if scope == "deferred":
        return gap_def
    # two_stream
    if aggregation == "max":
        return max(gap_ret, gap_def)
    n_ret = float(row.get("test_n_retained", row.get("test_n_total", 0)) or 0.0)
    n_def = float(row.get("test_n_deferred", 0) or 0.0)
    denom = n_ret + n_def
    if denom <= 0:
        return gap_ret
    return (gap_ret * n_ret + gap_def * n_def) / denom


def _is_deferral(method: str) -> bool:
    m = str(method).lower()
    return m.startswith("deferral_") or m.startswith("reject_") or "reject_error" in m


def _select_best(
    df: pd.DataFrame,
    objective_metric: str,
    *,
    deferral_priority: str,
    deferral_fairness_scope: str,
    deferral_fairness_aggregation: str,
) -> Tuple[pd.Series, Dict[str, Any]]:
    df = df.copy()
    if "test_collapsed" in df.columns:
        df = df[df["test_collapsed"].fillna(False) == False]
    if df.empty:
        return pd.Series(dtype=object), {}

    df["_objective"] = df[objective_metric].astype(float)
    df["_fairness"] = df.apply(
        lambda r: _fairness_score(r, deferral_fairness_scope, deferral_fairness_aggregation), axis=1
    )
    df["_coverage"] = df.get("test_coverage", 1.0)

    method = str(df["method"].iloc[0])
    if _is_deferral(method):
        if deferral_priority == "coverage":
            sort_cols = ["_coverage", "_objective", "_fairness"]
            ascending = [False, False, True]
        elif deferral_priority == "fairness":
            sort_cols = ["_fairness", "_objective", "_coverage"]
            ascending = [True, False, False]
        else:  # utility
            sort_cols = ["_objective", "_fairness", "_coverage"]
            ascending = [False, True, False]
    else:
        sort_cols = ["_objective", "_fairness"]
        ascending = [False, True]

    best = df.sort_values(sort_cols, ascending=ascending).iloc[0]
    params = _parse_params(str(best.get("method_params", "")))
    return best, params


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Select default guardrail parameters from sweep CSV")
    parser.add_argument("--results", required=True, help="Sweep results CSV")
    parser.add_argument("--datasets", nargs="+", default=None, help="Optional dataset filter")
    parser.add_argument(
        "--dataset-objectives",
        default="configs/dataset_objectives_v0.yaml",
        help="Dataset objective mapping",
    )
    parser.add_argument("--out", default="outputs/defaults", help="Output directory for defaults YAML")
    parser.add_argument("--include-sensitive", default="both", help="true/false/both")
    parser.add_argument("--deferral-priority", default="utility", help="utility|coverage|fairness")
    parser.add_argument("--deferral-fairness-scope", default="retained", help="retained|deferred|two_stream")
    parser.add_argument("--deferral-fairness-aggregation", default="weighted", help="weighted|max")
    return parser.parse_args()


def _load_results(path: str, datasets: list[str] | None) -> pd.DataFrame:
    header = pd.read_csv(path, nrows=0)
    cols = list(header.columns)
    required = {
        "dataset",
        "method",
        "method_params",
        "include_sensitive",
        "test_collapsed",
        "test_coverage",
        "test_n_total",
        "test_n_retained",
        "test_n_deferred",
        "test_dp_gap",
        "test_eopp_gap",
        "test_eodds_gap",
        "deferred_dp_gap",
        "deferred_eopp_gap",
        "deferred_eodds_gap",
        "test_accuracy",
        "test_balanced_accuracy",
        "test_recall",
        "test_specificity",
        "test_precision",
        "test_f1",
        "test_net_benefit",
    }
    usecols = [c for c in cols if c in required]
    if not usecols:
        usecols = None

    def _filter_df(df: pd.DataFrame) -> pd.DataFrame:
        if datasets:
            df = df[df["dataset"].isin(datasets)]
        return df

    try:
        df = pd.read_csv(path, usecols=usecols, low_memory=False)
        return _filter_df(df)
    except Exception:
        chunks: list[pd.DataFrame] = []
        for chunk in pd.read_csv(path, usecols=usecols, engine="python", on_bad_lines="warn", chunksize=200000):
            chunks.append(_filter_df(chunk))
        return pd.concat(chunks, ignore_index=True) if chunks else pd.DataFrame()


def main() -> None:
    args = parse_args()
    dataset_filter = [str(d) for d in args.datasets] if args.datasets else None
    results = _load_results(args.results, dataset_filter)
    objectives = yaml.safe_load(Path(args.dataset_objectives).read_text(encoding="utf-8")) or {}
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    include_arg = str(args.include_sensitive).lower()
    include_values = [True, False] if include_arg == "both" else [include_arg == "true"]

    for dataset, cfg in objectives.items():
        primary = str(cfg.get("primary_objective", "balanced_accuracy"))
        objective_metric = _objective_metric_name(primary)
        dataset_rows = results[results["dataset"] == dataset]
        if dataset_rows.empty:
            continue

        output: Dict[str, Any] = {}
        for include_sensitive in include_values:
            subset = dataset_rows[dataset_rows["include_sensitive"] == include_sensitive]
            if subset.empty:
                continue
            section: Dict[str, Any] = {}
            for method in sorted(subset["method"].unique().tolist()):
                rows = subset[subset["method"] == method]
                best, params = _select_best(
                    rows,
                    objective_metric,
                    deferral_priority=str(args.deferral_priority).lower(),
                    deferral_fairness_scope=str(args.deferral_fairness_scope).lower(),
                    deferral_fairness_aggregation=str(args.deferral_fairness_aggregation).lower(),
                )
                if best.empty:
                    continue
                section[method] = params
            key = "include_sensitive_true" if include_sensitive else "include_sensitive_false"
            output[key] = section

        if output:
            out_path = out_dir / f"defaults_{dataset}.yaml"
            out_path.write_text(yaml.safe_dump(output, sort_keys=True), encoding="utf-8")


if __name__ == "__main__":
    main()
