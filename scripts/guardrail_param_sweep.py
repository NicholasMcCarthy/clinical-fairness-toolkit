from __future__ import annotations

"""Parameter sweep runner for guardrail post-processing methods.

This script trains each (dataset, model, seed) combination once and then
reuses the resulting probabilities for an in-memory sweep over the
parameterized guardrail methods (EO/DP slack, metric floors, etc.).

Rows are written directly to a CSV that matches the `outputs/results.csv`
schema so downstream plotting/analysis scripts can ingest them without
needing on-disk run artifacts.
"""

import argparse
import importlib
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder

from cft.cli import _default_base_cfg, _serialize_method_params, method_family
from cft.datasets.base import DatasetSplit
from cft.datasets.registry import load_dataset
from cft.methods.inference_cf import cf_predict_all_a
from cft.methods.strategy import MethodContext, MethodResult, apply_method_strategy
from cft.metrics.fairness import fairness_metrics
from cft.metrics.utility import utility_metrics
from cft.models.tabular import maybe_calibrate, predict_proba, select_threshold, train_model
from cft.utils.features import build_preprocessor, make_model_frame, transform
from cft.utils.io import append_results_csv, make_run_id
from cft.utils.logging import Logger
from cft.utils.seed import set_seed

FairlearnThresholdOptimizer: Any
try:  # pragma: no cover
    _fairlearn_module = importlib.import_module("fairlearn.postprocessing")
    FairlearnThresholdOptimizer = getattr(_fairlearn_module, "ThresholdOptimizer")
except Exception:  # pragma: no cover
    FairlearnThresholdOptimizer = None


DEFAULT_METHODS = [
    "postproc_dp",
    "postproc_eopp",
    "postproc_eodds",
    "postproc_cost_sensitive",
    "postproc_dp_randomized",
    "postproc_eopp_randomized",
    "postproc_eodds_randomized",
    "postproc_dp_slack",
    "postproc_dp_slack_opt",
    "postproc_eopp_slack",
    "postproc_eopp_slack_opt",
    "postproc_eodds_slack",
    "postproc_eodds_slack_opt",
    "postproc_dp_reject_error",
    "postproc_dp_reject_error_opt",
    "postproc_eopp_reject_error",
    "postproc_eopp_reject_error_opt",
    "postproc_eodds_reject_error",
    "postproc_eodds_reject_error_opt",
    "postproc_dp_slack_reject_error",
    "postproc_dp_slack_reject_error_opt",
    "postproc_eopp_slack_reject_error",
    "postproc_eopp_slack_reject_error_opt",
    "postproc_eodds_slack_reject_error",
    "postproc_eodds_slack_reject_error_opt",
    "postproc_min_sensitivity",
    "postproc_min_sensitivity_reject_error",
    "postproc_min_specificity",
    "postproc_min_ppv",
    "postproc_min_npv",
    "thresh_dp",
    "thresh_eopp",
    "thresh_delta_aware",
    "fairlearn_dp",
    "fairlearn_eopp",
    "fairlearn_eodds",
    "aif360_dp",
    "aif360_eopp",
    "aif360_eodds",
    "aif360_calibrated_eodds",
    "aif360_eodds_lp",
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


EO_SLACK_GRID = [0.0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.08, 0.1, 0.15, 0.2, 0.25]
DP_SLACK_GRID = [0.0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.08, 0.1, 0.15, 0.2, 0.25]
METRIC_FLOOR_GRID = [0.7, 0.8, 0.85, 0.9, 0.93, 0.95, 0.98]
PPV_GRID = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
NPV_GRID = [0.8, 0.9, 0.93, 0.95, 0.97, 0.99]
TPR_GRID = [0.6, 0.7, 0.8, 0.85, 0.9, 0.93, 0.95, 0.98]
COVERAGE_GRID = [0.99, 0.95, 0.9]
SLACK_GUARDRAIL_GRID = [0.05, 0.1]
MIN_TPR_REJECT_GRID = [0.9, 0.95]
TARGET_RATE_GRID = [0.1, 0.2, 0.3, 0.4, 0.5]
FAIRLEARN_TOL_GRID = [0.0, 0.01, 0.02, 0.05, 0.1]
AIF360_TOL_GRID = [0.0, 0.01, 0.02, 0.05, 0.1]
DEFERRAL_COVERAGE_GRID = [0.99, 0.95, 0.9, 0.85]
SENSITIVE_FEATURE_METHODS = {
    "thresh_delta_aware",
    "cf_avg",
    "cf_swap",
    "cf_worstcase_min",
    "cf_sensitivity",
    "cf_dro_kl",
    "cf_dro_kl_constrained",
    "deferral_delta",
}

# CF-DRO grids
TAU_GRID = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.2]
DRO_AUROC_DROP_GRID = [0.0, 0.01, 0.02]


def _parse_list(arg: Optional[Iterable[str]]) -> List[str]:
    if arg is None:
        return []
    return [str(item) for item in arg if str(item)]


def _bool_flag(value: Optional[str], default: bool = True) -> bool:
    if value is None:
        return default
    lower = value.strip().lower()
    if lower in {"true", "1", "yes", "y"}:
        return True
    if lower in {"false", "0", "no", "n"}:
        return False
    raise ValueError(f"Invalid boolean flag: {value}")


def _grid_for_method(method: str, *, primary_objective: str, include_sensitive: bool) -> List[Dict[str, Any]]:
    if method in {"postproc_dp", "postproc_eopp", "postproc_eodds"}:
        return (
            [{"solver": "slack", "tol": v} for v in EO_SLACK_GRID]
            + [{"solver": "slack_opt", "tol": v, "objective": primary_objective} for v in EO_SLACK_GRID]
        )
    if method == "postproc_eopp_slack":
        return [{"slack": v} for v in EO_SLACK_GRID]
    if method == "postproc_eopp_slack_opt":
        return [{"slack": v, "objective": primary_objective} for v in EO_SLACK_GRID]
    if method == "postproc_eodds_slack":
        return [{"slack": v, "fpr_slack": v} for v in EO_SLACK_GRID]
    if method == "postproc_eodds_slack_opt":
        return [{"slack": v, "fpr_slack": v, "objective": primary_objective} for v in EO_SLACK_GRID]
    if method == "postproc_dp_slack":
        return [{"slack": v} for v in DP_SLACK_GRID]
    if method == "postproc_dp_slack_opt":
        return [{"slack": v, "objective": primary_objective} for v in DP_SLACK_GRID]
    if method == "postproc_eopp_reject_error":
        return [{"coverage": c} for c in COVERAGE_GRID]
    if method == "postproc_eopp_reject_error_opt":
        return [{"coverage": c, "slack": 0.0, "objective": primary_objective} for c in COVERAGE_GRID]
    if method == "postproc_eodds_reject_error":
        return [{"coverage": c} for c in COVERAGE_GRID]
    if method == "postproc_eodds_reject_error_opt":
        return [{"coverage": c, "slack": 0.0, "fpr_slack": 0.0, "objective": primary_objective} for c in COVERAGE_GRID]
    if method == "postproc_dp_reject_error":
        return [{"coverage": c, "slack": 0.0} for c in COVERAGE_GRID]
    if method == "postproc_dp_reject_error_opt":
        return [{"coverage": c, "slack": 0.0, "objective": primary_objective} for c in COVERAGE_GRID]
    if method == "postproc_eopp_slack_reject_error":
        return [{"coverage": c, "slack": s} for c in COVERAGE_GRID for s in SLACK_GUARDRAIL_GRID]
    if method == "postproc_eopp_slack_reject_error_opt":
        return [{"coverage": c, "slack": s, "objective": primary_objective} for c in COVERAGE_GRID for s in SLACK_GUARDRAIL_GRID]
    if method == "postproc_eodds_slack_reject_error":
        return [{"coverage": c, "slack": s, "fpr_slack": s} for c in COVERAGE_GRID for s in SLACK_GUARDRAIL_GRID]
    if method == "postproc_eodds_slack_reject_error_opt":
        return [{"coverage": c, "slack": s, "fpr_slack": s, "objective": primary_objective} for c in COVERAGE_GRID for s in SLACK_GUARDRAIL_GRID]
    if method == "postproc_dp_slack_reject_error":
        return [{"coverage": c, "slack": s} for c in COVERAGE_GRID for s in SLACK_GUARDRAIL_GRID]
    if method == "postproc_dp_slack_reject_error_opt":
        return [{"coverage": c, "slack": s, "objective": primary_objective} for c in COVERAGE_GRID for s in SLACK_GUARDRAIL_GRID]
    if method == "postproc_min_sensitivity":
        return [{"min_tpr": v} for v in TPR_GRID]
    if method == "postproc_min_sensitivity_reject_error":
        return [{"coverage": c, "min_tpr": t} for c in COVERAGE_GRID for t in MIN_TPR_REJECT_GRID]
    if method == "postproc_min_specificity":
        return [{"min_tnr": v} for v in METRIC_FLOOR_GRID]
    if method == "postproc_min_ppv":
        return [{"min_ppv": v} for v in PPV_GRID]
    if method == "postproc_min_npv":
        return [{"min_npv": v} for v in NPV_GRID]
    if method == "thresh_dp":
        return [{"target_rate": v} for v in TARGET_RATE_GRID]
    if method in {"thresh_eopp"}:
        return [{}]
    if method == "thresh_delta_aware":
        return [{}] if include_sensitive else []
    if method in {"fairlearn_dp", "fairlearn_eopp"}:
        return [{"objective": primary_objective, "tol": v} for v in FAIRLEARN_TOL_GRID]
    if method == "fairlearn_eodds":
        return [{"objective": primary_objective}]
    if method in {"aif360_dp", "aif360_eopp", "aif360_eodds"}:
        return [{"tol": v} for v in AIF360_TOL_GRID]
    if method == "aif360_calibrated_eodds":
        return [{"cost_constraint": v} for v in ["weighted", "fnr", "fpr"]]
    if method == "aif360_eodds_lp":
        return [{}]
    if method == "deferral_delta":
        if not include_sensitive:
            return []
        return [{"coverage": v} for v in DEFERRAL_COVERAGE_GRID]
    if method == "deferral_error_risk":
        return [{"coverage": v, "risk_mode": "balanced"} for v in DEFERRAL_COVERAGE_GRID]
    if method == "deferral_uncertainty":
        return [{"coverage": v, "signal": s} for v in DEFERRAL_COVERAGE_GRID for s in ["margin", "entropy"]]
    if method == "cf_avg":
        if not include_sensitive:
            return []
        grids: List[Dict[str, Any]] = []
        for weights in ["uniform", "empirical", "conditional"]:
            grids.append({"weights": weights, "use_logits": False})
            grids.append({"weights": weights, "use_logits": True})
        grids.append({"weights": "learned", "use_logits": False})
        return grids
    if method == "cf_swap":
        if not include_sensitive:
            return []
        return [{}]
    if method in {"cf_worstcase_min", "cf_sensitivity"}:
        if not include_sensitive:
            return []
        return [{}]
    if method == "cf_dro_kl":
        if not include_sensitive:
            return []
        return [{"tau": t, "weight_source": "empirical"} for t in TAU_GRID]
    if method == "cf_dro_kl_constrained":
        if not include_sensitive:
            return []
        return [{"auroc_drop": d, "weight_source": "empirical"} for d in DRO_AUROC_DROP_GRID]
    return [{}]


def _flatten_metrics(metrics: Dict[str, Any]) -> Dict[str, Any]:
    flat: Dict[str, Any] = {}
    for key, value in metrics.items():
        if key in {"per_group", "extra_sensitive"}:
            continue
        flat[key] = value
    return flat


@dataclass
class BaseArtifacts:
    dataset_name: str
    ds: DatasetSplit
    include_sensitive: bool
    seed: int
    thr: float
    cfg_model: Dict[str, Any]
    cfg_threshold: Dict[str, Any]
    p_val: np.ndarray
    p_test: np.ndarray
    yhat_val: np.ndarray
    yhat_test: np.ndarray
    model: Any
    X_val_transformed: np.ndarray
    X_test_transformed: np.ndarray
    predict_proba_with_A: Any
    ensure_p_by_a: Any
    build_weight_matrix: Any
    weight_order: List[str]
    logger: Logger


def _build_base_artifacts(
    dataset_name: str,
    model_name: str,
    seed: int,
    include_sensitive: bool,
) -> BaseArtifacts:
    set_seed(seed)
    cfg = _default_base_cfg()
    cfg["seed"] = seed
    cfg.setdefault("dataset", {})["name"] = dataset_name
    cfg.setdefault("model", {})["name"] = model_name
    cfg.setdefault("features", {})["include_sensitive"] = include_sensitive

    ds = load_dataset(dataset_name, raw_dir=cfg["dataset"].get("raw_dir", "data/raw"), seed=seed, dataset_cfg=cfg["dataset"])

    Xtr_df = make_model_frame(ds.X_train, ds.A_train, sensitive_name=ds.sensitive_name, include_sensitive=include_sensitive)
    Xva_df = make_model_frame(ds.X_val, ds.A_val, sensitive_name=ds.sensitive_name, include_sensitive=include_sensitive)
    Xte_df = make_model_frame(ds.X_test, ds.A_test, sensitive_name=ds.sensitive_name, include_sensitive=include_sensitive)

    bundle = build_preprocessor(Xtr_df, categorical_extra=([ds.sensitive_name] if include_sensitive else []))
    bundle.transformer.fit(Xtr_df)
    Xtr = transform(bundle, Xtr_df)
    Xva = transform(bundle, Xva_df)
    Xte = transform(bundle, Xte_df)

    model_cfg = cfg["model"]
    model = train_model(model_cfg, Xtr, ds.y_train.to_numpy(dtype=int), sample_weight=None, seed=seed)
    model = maybe_calibrate(model, model_cfg.get("calibration", "none"), Xva, ds.y_val.to_numpy(dtype=int), seed=seed)

    p_val = predict_proba(model, Xva)
    p_test = predict_proba(model, Xte)

    thr = select_threshold(
        cfg["threshold"].get("strategy", "youden"),
        p_val,
        ds.y_val.to_numpy(dtype=int),
        fixed=float(cfg["threshold"].get("value", 0.5)),
    )

    def predict_proba_with_A(X_base: pd.DataFrame, A_series: pd.Series) -> np.ndarray:
        X_df = make_model_frame(X_base, A_series, sensitive_name=ds.sensitive_name, include_sensitive=True)
        X_t = transform(bundle, X_df)
        return predict_proba(model, X_t)

    a_order = [str(v) for v in ds.A_values]
    num_groups = len(a_order)
    empirical_probs = (
        ds.A_train.astype(str).value_counts(normalize=True)
        .reindex(a_order)
        .fillna(0.0)
        .to_numpy(dtype=float)
    )
    if empirical_probs.sum() == 0:
        empirical_probs = np.full(num_groups or 1, 1.0 / max(num_groups, 1))
    else:
        empirical_probs = empirical_probs / empirical_probs.sum()

    p_by_a_cache: Dict[str, Optional[Dict[str, np.ndarray]]] = {"val": None, "test": None}

    def ensure_p_by_a(split: str) -> Dict[str, np.ndarray]:
        if p_by_a_cache[split] is None:
            X_base = ds.X_val if split == "val" else ds.X_test
            p_by_a_cache[split] = cf_predict_all_a(predict_proba_with_A, X_base, ds.A_values, sensitive_name=ds.sensitive_name)
        return p_by_a_cache[split]  # type: ignore[return-value]

    conditional_predictor_fn: Optional[callable] = None

    def get_conditional_predictor() -> callable:
        nonlocal conditional_predictor_fn
        if conditional_predictor_fn is not None:
            return conditional_predictor_fn
        bundle_c = build_preprocessor(ds.X_train)
        bundle_c.transformer.fit(ds.X_train)
        X_cond = transform(bundle_c, ds.X_train)
        le = LabelEncoder()
        labels = ds.A_train.astype(str)
        le.fit(labels)
        y_cond = le.transform(labels)
        clf = LogisticRegression(max_iter=500, multi_class="auto", solver="lbfgs", random_state=seed)
        clf.fit(X_cond, y_cond)
        class_names = list(np.asarray(le.classes_).tolist())
        class_to_idx = {cls: idx for idx, cls in enumerate(class_names)}

        def predict_weights(X_base: pd.DataFrame) -> np.ndarray:
            Xt = transform(bundle_c, X_base)
            probs = clf.predict_proba(Xt)
            aligned = np.stack([probs[:, class_to_idx[val]] for val in a_order], axis=1)
            aligned = np.clip(aligned, 1e-12, None)
            aligned /= aligned.sum(axis=1, keepdims=True)
            return aligned

        conditional_predictor_fn = predict_weights
        return conditional_predictor_fn

    def build_weight_matrix(
        split: str,
        weight_type: str,
        temperature: Optional[float] = None,
        _unused: Optional[float] = None,
    ) -> np.ndarray:
        if weight_type == "uniform":
            weights = np.full((len(getattr(ds, f"y_{split}")), num_groups), 1.0 / max(num_groups, 1))
        elif weight_type == "empirical":
            weights = np.tile(empirical_probs, (len(getattr(ds, f"y_{split}")), 1))
        elif weight_type == "conditional":
            predictor = get_conditional_predictor()
            X_base = ds.X_val if split == "val" else ds.X_test
            weights = predictor(X_base)
        else:
            raise ValueError(f"Unknown weight_source '{weight_type}'")
        if temperature is not None and temperature != 1.0:
            temp = max(float(temperature), 1e-6)
            weights = np.power(weights, 1.0 / temp)
            weights = weights / weights.sum(axis=1, keepdims=True)
        return weights

    logger = Logger(run_id="guardrail_sweep")

    yhat_val = (p_val >= thr).astype(int)
    yhat_test = (p_test >= thr).astype(int)

    artifacts = BaseArtifacts(
        dataset_name=dataset_name,
        ds=ds,
        include_sensitive=include_sensitive,
        seed=seed,
        thr=thr,
        cfg_model=model_cfg,
        cfg_threshold=cfg["threshold"],
        p_val=p_val,
        p_test=p_test,
        yhat_val=yhat_val,
        yhat_test=yhat_test,
        model=model,
        X_val_transformed=Xva,
        X_test_transformed=Xte,
        predict_proba_with_A=predict_proba_with_A,
        ensure_p_by_a=ensure_p_by_a,
        build_weight_matrix=build_weight_matrix,
        weight_order=a_order,
        logger=logger,
    )

    return artifacts


def _method_params_string(params: Dict[str, Any]) -> str:
    filtered = {k: params[k] for k in params if params[k] is not None}
    return _serialize_method_params(filtered)


def _build_method_context(base: BaseArtifacts, method: str, params: Dict[str, Any]) -> MethodContext:
    return MethodContext(
        method=method,
        method_params=dict(params),
        include_sensitive=base.include_sensitive,
        ds=base.ds,
        dataset_name=base.dataset_name,
        thr=base.thr,
        seed=base.seed,
        p_val=base.p_val.copy(),
        p_test=base.p_test.copy(),
        yhat_val=base.yhat_val.copy(),
        yhat_test=base.yhat_test.copy(),
        model=base.model,
        X_val_transformed=base.X_val_transformed,
        X_test_transformed=base.X_test_transformed,
        predict_proba_with_A=base.predict_proba_with_A,
        ensure_p_by_a=base.ensure_p_by_a,
        build_weight_matrix=base.build_weight_matrix,
        weight_order=base.weight_order,
        cfg_model=base.cfg_model,
        cfg_threshold=base.cfg_threshold,
        fairlearn_optimizer_cls=FairlearnThresholdOptimizer,
        logger=base.logger,
    )


def _eval_method_result(
    ds: DatasetSplit,
    result: MethodResult,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, pd.Series, Optional[np.ndarray]]:
    y_test = ds.y_test.to_numpy(dtype=int)
    keep_mask: Optional[np.ndarray] = None
    if result.deferred_masks.get("test") is not None:
        keep_mask = (~result.deferred_masks["test"]).astype(bool)
    return y_test, result.p_test, result.yhat_test, ds.A_test, keep_mask


def _test_metrics(
    y: np.ndarray,
    p: np.ndarray,
    yhat: np.ndarray,
    A: pd.Series,
) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    if y.size == 0:
        return out
    out.update(utility_metrics(y, p, yhat))
    out.update(_flatten_metrics(fairness_metrics(y, p, yhat, A)))
    return out


def _append_method_row(
    results_path: Path,
    dataset_name: str,
    model_name: str,
    seed: int,
    include_sensitive: bool,
    thr: float,
    duration: float,
    method: str,
    params: Dict[str, Any],
    metrics: Dict[str, Any],
) -> None:
    serialized_params = _method_params_string(params)
    row = {
        "run_id": make_run_id(
            {
                "dataset": dataset_name,
                "model": model_name,
                "method": method,
                "seed": seed,
                "params": params,
                "include_sensitive": include_sensitive,
                "phase": "guardrail_sweep",
            }
        ),
        "dataset": dataset_name,
        "model": model_name,
        "method": method,
        "method_family": method_family(method),
        "seed": seed,
        "include_sensitive": include_sensitive,
        "threshold": float(thr),
        "duration_seconds": float(duration),
        "method_params": serialized_params,
    }
    for key, value in metrics.items():
        if isinstance(value, (dict, list)):
            continue
        row[f"test_{key}"] = value
    append_results_csv(results_path, row)


def _run_sweep_for_combo(
    dataset_name: str,
    model_name: str,
    seed: int,
    include_sensitive: bool,
    methods: List[str],
    results_path: Path,
    primary_objective: str,
) -> None:
    base = _build_base_artifacts(dataset_name, model_name, seed, include_sensitive)
    if any(m.startswith("aif360_") for m in methods) and len(base.ds.A_values) != 2:
        methods = [m for m in methods if not m.startswith("aif360_")]
    # Baseline AUROC on validation, used for constrained CF-DRO selection.
    y_val_np = base.ds.y_val.to_numpy(dtype=int)
    base_um = utility_metrics(y_val_np, base.p_val, base.yhat_val)
    auroc_base = float(base_um.get("auroc", np.nan))
    for method in methods:
        if not include_sensitive and method in SENSITIVE_FEATURE_METHODS:
            continue
        grid = _grid_for_method(method, primary_objective=primary_objective, include_sensitive=include_sensitive)
        if not grid:
            print(f"[guardrail_sweep] Skipping {method}: no parameter grid configured")
            continue
        for params in grid:
            if method == "cf_dro_kl_constrained":
                # Convert relative drop to an absolute threshold for the constraint.
                drop = float(params.get("auroc_drop", 0.02))
                params = dict(params)
                params.pop("auroc_drop", None)
                params.setdefault("target_metric", "auroc")
                if np.isfinite(auroc_base):
                    params.setdefault("target_value", auroc_base - drop)
                else:
                    # Fallback: use epsilon if AUROC is unavailable.
                    params.setdefault("epsilon", drop)
            ctx = _build_method_context(base, method, params)
            start = time.time()
            result = apply_method_strategy(ctx)
            duration = time.time() - start
            y_full, p_full, yhat_full, A_full, keep_mask = _eval_method_result(base.ds, result)
            n_total = int(len(y_full))
            if keep_mask is None:
                keep_mask = np.ones(n_total, dtype=bool)
            defer_mask = ~keep_mask
            metrics = _test_metrics(
                y_full[keep_mask],
                p_full[keep_mask],
                yhat_full[keep_mask],
                pd.Series(A_full.to_numpy()[keep_mask]),
            )
            if defer_mask.any():
                deferred_metrics = _test_metrics(
                    y_full[defer_mask],
                    p_full[defer_mask],
                    yhat_full[defer_mask],
                    pd.Series(A_full.to_numpy()[defer_mask]),
                )
                for k, v in deferred_metrics.items():
                    metrics[f"deferred_{k}"] = v
            metrics["n_total"] = n_total
            metrics["n_retained"] = int(keep_mask.sum())
            metrics["n_deferred"] = int(defer_mask.sum())
            metrics["coverage"] = float(keep_mask.mean()) if n_total else 0.0
            if result.delta_test is not None:
                metrics["cf_sensitivity_mean"] = float(np.mean(result.delta_test))
                metrics["cf_sensitivity_median"] = float(np.median(result.delta_test))
            _append_method_row(
                results_path,
                dataset_name,
                model_name,
                seed,
                include_sensitive,
                base.thr,
                duration,
                method,
                result.method_params,
                metrics,
            )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Guardrail parameter sweep runner")
    parser.add_argument("--datasets", nargs="+", default=None, help="Datasets to evaluate (defaults to dataset objectives list)")
    parser.add_argument("--models", nargs="+", required=True, help="Models to train (e.g., logreg, hgb)")
    parser.add_argument("--methods", nargs="+", default=DEFAULT_METHODS, help="Guardrail methods to sweep")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42], help="Random seeds")
    parser.add_argument("--results", default="outputs/guardrail_sweeps.csv", help="Output CSV path")
    parser.add_argument(
        "--include-sensitive",
        dest="include_sensitive",
        default="true",
        help="Whether to include A in features (true/false/both)",
    )
    parser.add_argument(
        "--dataset-objectives",
        default="configs/dataset_objectives_v0.yaml",
        help="YAML mapping of dataset primary objectives",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    objectives_path = Path(args.dataset_objectives)
    objectives = {}
    if objectives_path.exists():
        objectives = yaml.safe_load(objectives_path.read_text(encoding="utf-8")) or {}
    datasets = _parse_list(args.datasets) if args.datasets else list(objectives.keys())
    models = _parse_list(args.models)
    methods = _parse_list(args.methods) or DEFAULT_METHODS
    seeds = [int(s) for s in args.seeds]
    include_sensitive_arg = str(args.include_sensitive).lower()
    if include_sensitive_arg == "both":
        include_sensitive_values = [True, False]
    else:
        include_sensitive_values = [_bool_flag(args.include_sensitive, default=True)]
    results_path = Path(args.results)
    results_path.parent.mkdir(parents=True, exist_ok=True)

    combos = [(ds, model, seed) for ds in datasets for model in models for seed in seeds]
    for dataset_name, model_name, seed in combos:
        primary_objective = str(objectives.get(dataset_name, {}).get("primary_objective", "balanced_accuracy"))
        for include_sensitive in include_sensitive_values:
            print(
                f"[guardrail_sweep] Training base model for dataset={dataset_name} model={model_name} seed={seed} "
                f"(include_sensitive={include_sensitive})"
            )
            _run_sweep_for_combo(
                dataset_name,
                model_name,
                seed,
                include_sensitive,
                methods,
                results_path,
                primary_objective,
            )


if __name__ == "__main__":
    main()
