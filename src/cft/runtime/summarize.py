from __future__ import annotations

import json
import re as _re
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd


def _clinical_metrics_from_preds(preds_path: Path) -> Dict[str, float]:
    if not preds_path.exists():
        return {}
    df = pd.read_parquet(preds_path)
    test = df[df["split"] == "test"]
    if test.empty:
        return {}
    y = np.asarray(test["y"], dtype=int)
    yhat = np.asarray(test["yhat"], dtype=int)
    if y.size == 0:
        return {}
    tp = int(((yhat == 1) & (y == 1)).sum())
    tn = int(((yhat == 0) & (y == 0)).sum())
    fp = int(((yhat == 1) & (y == 0)).sum())
    fn = int(((yhat == 0) & (y == 1)).sum())

    def _rate(numer: int, denom: int) -> float:
        return float(numer / denom) if denom > 0 else float("nan")

    precision = _rate(tp, tp + fp)
    recall = _rate(tp, tp + fn)
    specificity = _rate(tn, tn + fp)
    npv = _rate(tn, tn + fn)
    f1 = 0.0
    if precision + recall > 0:
        f1 = float(2 * precision * recall / (precision + recall))
    return {
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "npv": npv,
        "f1": f1,
    }


def _serialize_method_params(params: Dict[str, Any]) -> str:
    if not params:
        return ""
    return ";".join(f"{k}={params[k]}" for k in sorted(params))


CONFIGURED_EO_SLACK_VALUES = {0.0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.08, 0.1, 0.15, 0.2, 0.25}
CONFIGURED_COVERAGE_VALUES = {0.99, 0.97, 0.95, 0.93, 0.9, 0.85}


def _method_params_from_metrics(method: str, test_metrics: Dict[str, Any]) -> str:
    params: Dict[str, Any] = {}

    def add(key: str, metric_key: str, allowed: Optional[set[float]] = None) -> None:
        if metric_key not in test_metrics:
            return
        val = test_metrics.get(metric_key)
        if val is None:
            return
        if allowed is not None and val not in allowed:
            return
        params[key] = val

    if method == "postproc_eo_randomized":
        add("target_mode", "method_target_mode")
        add("target_value", "method_target_value")
    elif method == "postproc_min_sensitivity":
        add("min_tpr", "method_min_tpr")
    elif method == "postproc_eo_slack":
        add("slack", "method_slack", allowed=CONFIGURED_EO_SLACK_VALUES)
    elif method == "postproc_cost_sensitive":
        add("fn_cost", "method_fn_cost")
        add("fp_cost", "method_fp_cost")
    elif method in {"cf_avg_conditional", "cf_avg_conditional_logit"}:
        add("weight_source", "method_weight_source")
        add("temperature", "method_temperature")
    elif method == "cf_dro_kl":
        add("weight_source", "method_weight_source")
        add("tau", "method_tau")
    elif method == "cf_dro_kl_constrained":
        add("epsilon", "method_epsilon")
        add("tau_max", "method_tau_max")
        add("tau_min", "method_tau_min")
        add("search_steps", "method_search_steps")
    elif method in {"reject_high_delta", "reject_high_delta_cascade", "reject_high_error_risk", "reject_high_fp_risk"}:
        add("coverage", "method_coverage", allowed=CONFIGURED_COVERAGE_VALUES)
    elif method == "capacity_aware_threshold":
        add("daily_budget", "method_daily_budget")
    elif method == "budgeted_high_cost":
        add("cost_per_tp", "method_cost_per_tp")
    elif method == "stability_over_time":
        add("k", "method_k")
        add("n", "method_n")

    return _serialize_method_params(params)


def cmd_summarize(outputs_dir: str, out_csv: str, aggregate_out: Optional[str]) -> None:
    out_rows: List[Dict[str, Any]] = []
    corrupted_metrics: List[Path] = []
    runs = Path(outputs_dir)
    tmp_cfg_root = Path("outputs") / "_tmp_cfgs"
    for mpath in runs.glob("*/metrics.json"):
        try:
            metrics = json.loads(mpath.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            corrupted_metrics.append(mpath)
            continue
        run_id = metrics.get("run_id")
        cfg_path = tmp_cfg_root / f"cfg_{run_id}.json" if run_id else None
        method_params_str = ""
        method_params_data = metrics.get("method_params")
        if isinstance(method_params_data, dict) and method_params_data:
            method_params_str = _serialize_method_params(method_params_data)
        elif isinstance(method_params_data, str) and method_params_data:
            method_params_str = method_params_data
        elif cfg_path and cfg_path.exists():
            try:
                cfg_data = json.loads(cfg_path.read_text(encoding="utf-8"))
                params = cfg_data.get("method", {}).get("params", {})
                if isinstance(params, dict) and params:
                    method_params_str = _serialize_method_params(params)
            except Exception:
                pass
        if not method_params_str:
            method_params_str = _method_params_from_metrics(str(metrics.get("method")), metrics.get("test", {}))
        row = {
            "run_id": metrics.get("run_id"),
            "dataset": metrics.get("dataset"),
            "dataset_base": metrics.get("dataset_base"),
            "dataset_variant": metrics.get("dataset_variant"),
            "model": metrics.get("model"),
            "method": metrics.get("method"),
            "method_family": metrics.get("method_family"),
            "seed": metrics.get("seed"),
            "include_sensitive": metrics.get("include_sensitive"),
            "mitigation_requires_A": metrics.get("mitigation_requires_A"),
            "deploy_requires_A": metrics.get("deploy_requires_A"),
            "threshold": metrics.get("threshold"),
            "duration_seconds": metrics.get("duration_seconds"),
            "method_params": method_params_str,
        }
        test = metrics.get("test", {})
        _MAX_FLAT_GROUPS = 12
        for k, v in test.items():
            if k == "per_group":
                # Flatten primary-attribute per-group scalars (incl. the
                # calibration block: ece, brier, calib_slope/intercept) so
                # group-level calibration reaches results.csv. Capped to
                # avoid column explosion for large joint attributes.
                if isinstance(v, dict):
                    if len(v) > _MAX_FLAT_GROUPS:
                        row["test_group_flatten_skipped_n_groups"] = len(v)
                        continue
                    for g_name, g_metrics in v.items():
                        if not isinstance(g_metrics, dict):
                            continue
                        safe_g = _re.sub(r"[^0-9A-Za-z]+", "_", str(g_name)).strip("_")
                        for mk, mv in g_metrics.items():
                            if isinstance(mv, (dict, list)):
                                continue
                            row[f"test_group__{safe_g}__{mk}"] = mv
                continue
            if k == "extra_sensitive":
                # Flatten secondary-attribute and intersectional fairness
                # metrics into scalar columns, e.g.
                #   test_intersect__sex_race__eopp_gap
                # Previously these were computed but silently dropped here,
                # so intersectional results never reached results.csv.
                if isinstance(v, dict):
                    for attr_name, attr_metrics in v.items():
                        if not isinstance(attr_metrics, dict):
                            continue
                        safe_attr = _re.sub(r"[^0-9A-Za-z]+", "_", str(attr_name)).strip("_")
                        for mk, mv in attr_metrics.items():
                            if mk == "per_group" or isinstance(mv, dict):
                                continue
                            row[f"test_intersect__{safe_attr}__{mk}"] = mv
                continue
            row[f"test_{k}"] = v
        missing_clinical = [field for field in ("precision", "recall", "specificity", "npv", "f1") if f"test_{field}" not in row]
        if missing_clinical:
            preds_path = mpath.parent / "preds.parquet"
            derived = _clinical_metrics_from_preds(preds_path)
            for key, value in derived.items():
                row.setdefault(f"test_{key}", value)
        out_rows.append(row)
    df = pd.DataFrame(out_rows)
    Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    if corrupted_metrics:
        print(f"summarize: skipped {len(corrupted_metrics)} corrupted metrics file(s):")
        for path in corrupted_metrics:
            print(f"  - {path}")

    if aggregate_out and not df.empty:
        group_cols = ["dataset", "model", "method", "include_sensitive"]
        metric_cols = [c for c in df.columns if c.startswith("test_") or c == "duration_seconds"]
        numeric_df = df.copy()
        numeric_map: Dict[str, Optional[str]] = {}
        for metric in metric_cols:
            try:
                numeric_series = pd.Series(pd.to_numeric(df[metric], errors="coerce"))
            except Exception:
                numeric_map[metric] = None
                continue
            if numeric_series.notna().sum() == 0:
                numeric_map[metric] = None
                continue
            new_col = f"__num__{metric}"
            numeric_df[new_col] = numeric_series
            numeric_map[metric] = new_col

        agg_rows: List[Dict[str, Any]] = []
        for key, sub in numeric_df.groupby(group_cols):
            key_tuple = key if isinstance(key, tuple) else (key,)
            row = {col: val for col, val in zip(group_cols, tuple(key_tuple))}
            row["n_runs"] = int(len(sub))
            for metric in metric_cols:
                numeric_col = numeric_map.get(metric)
                if not numeric_col:
                    continue
                vals = sub[numeric_col].dropna()
                if vals.empty:
                    continue
                arr = np.asarray(vals.to_numpy(), dtype=float)
                mean = float(np.mean(arr))
                std = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
                # Use t-distribution quantile (not z=1.96) for the seed-level
                # replication interval; with n=3 seeds the correct multiplier
                # is t_{0.975, df=2} ≈ 4.30, not 1.96.
                if len(arr) > 1:
                    from scipy.stats import t as t_dist
                    t_mult = float(t_dist.ppf(0.975, df=len(arr) - 1))
                    ci = float(t_mult * std / np.sqrt(len(arr)))
                else:
                    ci = 0.0
                row[f"{metric}_mean"] = mean
                row[f"{metric}_std"] = std
                row[f"{metric}_seed_ci95"] = ci
            agg_rows.append(row)
        agg_df = pd.DataFrame(agg_rows)

        if not agg_df.empty:
            if {"test_recall_mean", "test_recall_std", "test_recall_ci95"}.issubset(agg_df.columns):
                agg_df["test_tpr_mean"] = agg_df["test_recall_mean"]
                agg_df["test_tpr_std"] = agg_df["test_recall_std"]
                agg_df["test_tpr_ci95"] = agg_df["test_recall_ci95"]
            if {"test_specificity_mean", "test_specificity_std", "test_specificity_ci95"}.issubset(agg_df.columns):
                agg_df["test_fpr_mean"] = 1.0 - agg_df["test_specificity_mean"]
                agg_df["test_fpr_std"] = agg_df["test_specificity_std"]
                agg_df["test_fpr_ci95"] = agg_df["test_specificity_ci95"]

        Path(aggregate_out).parent.mkdir(parents=True, exist_ok=True)
        agg_df.to_csv(aggregate_out, index=False)
