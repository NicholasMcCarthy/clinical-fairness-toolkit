from __future__ import annotations

import importlib
import json
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder

from cft.datasets.base import DatasetSplit
from cft.methods.inference_cf import cf_predict_all_a, cf_sensitivity_delta
from cft.methods.reweighting import compute_weights_group, compute_weights_group_label
from cft.methods.strategy import MethodContext, apply_method_strategy
from cft.methods.threshold_postproc import (
    apply_cost_sensitive_threshold,
    apply_group_thresholds,
    apply_randomized_demographic_parity,
    fit_eo_slack_thresholds,
    fit_eopp_thresholds,
    fit_equal_opportunity_thresholds,
    fit_min_sensitivity_thresholds,
)
from cft.metrics.fairness import fairness_metrics
from cft.metrics.probe import predict_A_from_X_probe
from cft.metrics.utility import utility_metrics
from cft.models.tabular import maybe_calibrate, predict_proba, select_threshold, train_model
from cft.utils.features import FeatureBundle, build_preprocessor, make_model_frame, transform
from cft.utils.io import make_run_id
from cft.utils.logging import Logger
from cft.utils.seed import set_seed


FairlearnThresholdOptimizer: Any
try:  # pragma: no cover
    _fairlearn_module = importlib.import_module("fairlearn.postprocessing")
    FairlearnThresholdOptimizer = getattr(_fairlearn_module, "ThresholdOptimizer")
except Exception:  # pragma: no cover
    FairlearnThresholdOptimizer = None





DEFAULT_METHODS: List[str] = [
    "baseline",
    "postproc_eopp",
    "postproc_cost_sensitive",
    "cf_swap",
    "cf_avg",
    "cf_worstcase_min",
    "cf_sensitivity",
    "deferral_delta",
]


# ALL_METHODS is derived from the engine catalog automatically.
# Any new method added to cft.methods.catalog.METHODS is immediately available.
try:
    from cft.methods.catalog import METHODS as _ENGINE_METHODS
except Exception:  # pragma: no cover
    _ENGINE_METHODS = set()

ALL_METHODS: List[str] = sorted(str(m) for m in _ENGINE_METHODS)


# Methods that can run on externally-provided scores (no model/features needed).
# These don't require counterfactual predictions (no cf_*, no reweight_*).
SCORE_ONLY_SUPPORTED_METHODS: List[str] = sorted(
    m for m in _ENGINE_METHODS
    if m.startswith("postproc_") or m.startswith("thresh_")
    or m.startswith("fairlearn_") or m.startswith("deferral_")
    or m == "baseline"
)


@dataclass
class DemoModelBundle:
    model: Any
    include_sensitive: bool
    threshold: float
    seed: int
    model_cfg: Dict[str, Any]
    threshold_cfg: Dict[str, Any]
    predict_frame: Callable[[pd.DataFrame], np.ndarray]
    predict_proba_with_A: Callable[[pd.DataFrame, pd.Series], np.ndarray]
    X_val_model_input: Any
    X_test_model_input: Any
    preprocessor: Optional[FeatureBundle] = None
    model_mode: str = "trained"
    metadata: Optional[Dict[str, Any]] = None


@dataclass
class DemoMethodResult:
    metrics: Dict[str, Any]
    preds: pd.DataFrame


def train_demo_model_bundle(
    ds: DatasetSplit,
    *,
    model_cfg: Dict[str, Any],
    threshold_cfg: Dict[str, Any],
    include_sensitive: bool,
    seed: int = 42,
    training_mode: str = "baseline",
) -> DemoModelBundle:
    set_seed(seed)
    Xtr_df = make_model_frame(ds.X_train, ds.A_train, sensitive_name=ds.sensitive_name, include_sensitive=include_sensitive)
    Xva_df = make_model_frame(ds.X_val, ds.A_val, sensitive_name=ds.sensitive_name, include_sensitive=include_sensitive)
    Xte_df = make_model_frame(ds.X_test, ds.A_test, sensitive_name=ds.sensitive_name, include_sensitive=include_sensitive)

    bundle = build_preprocessor(Xtr_df, categorical_extra=([ds.sensitive_name] if include_sensitive else []))
    bundle.transformer.fit(Xtr_df)

    Xtr = transform(bundle, Xtr_df)
    Xva = transform(bundle, Xva_df)
    Xte = transform(bundle, Xte_df)

    sample_weight = None
    if training_mode == "reweight_group":
        sample_weight = compute_weights_group(ds.A_train)
    elif training_mode == "reweight_group_label":
        sample_weight = compute_weights_group_label(ds.A_train, ds.y_train)

    model = train_model(
        model_cfg,
        Xtr,
        ds.y_train.to_numpy(dtype=int),
        sample_weight=sample_weight,
        seed=seed,
    )
    model = maybe_calibrate(model, model_cfg.get("calibration", "none"), Xva, ds.y_val.to_numpy(dtype=int), seed=seed)
    p_val = predict_proba(model, Xva)
    threshold = select_threshold(
        str(threshold_cfg.get("strategy", "youden")),
        p_val,
        ds.y_val.to_numpy(dtype=int),
        fixed=float(threshold_cfg.get("value", 0.5)),
        objective=threshold_cfg.get("objective"),
        floor_metric=threshold_cfg.get("floor_metric"),
        floor_value=float(threshold_cfg.get("floor_value", 0.0)),
    )

    def predict_frame(X_df: pd.DataFrame) -> np.ndarray:
        Xt = transform(bundle, X_df)
        return predict_proba(model, Xt)

    def predict_proba_with_A(X_base: pd.DataFrame, A_series: pd.Series) -> np.ndarray:
        X_df = make_model_frame(X_base, A_series, sensitive_name=ds.sensitive_name, include_sensitive=True)
        Xt = transform(bundle, X_df)
        return predict_proba(model, Xt)

    return DemoModelBundle(
        model=model,
        include_sensitive=include_sensitive,
        threshold=float(threshold),
        seed=seed,
        model_cfg=dict(model_cfg),
        threshold_cfg=dict(threshold_cfg),
        predict_frame=predict_frame,
        predict_proba_with_A=predict_proba_with_A,
        X_val_model_input=Xva,
        X_test_model_input=Xte,
        preprocessor=bundle,
        model_mode="trained",
    )


def build_uploaded_model_bundle(
    ds: DatasetSplit,
    *,
    uploaded_model: Any,
    threshold_cfg: Dict[str, Any],
    include_sensitive: bool,
    seed: int = 42,
) -> DemoModelBundle:
    set_seed(seed)
    Xtr_df = make_model_frame(ds.X_train, ds.A_train, sensitive_name=ds.sensitive_name, include_sensitive=include_sensitive)
    Xva_df = make_model_frame(ds.X_val, ds.A_val, sensitive_name=ds.sensitive_name, include_sensitive=include_sensitive)
    Xte_df = make_model_frame(ds.X_test, ds.A_test, sensitive_name=ds.sensitive_name, include_sensitive=include_sensitive)

    def _predict_binary_proba(model: Any, X: Any) -> np.ndarray:
        raw = model.predict_proba(X)
        arr = np.asarray(raw)
        if arr.ndim == 1:
            return arr.astype(float)
        if arr.ndim == 2 and arr.shape[1] >= 2:
            return arr[:, 1].astype(float)
        raise ValueError("predict_proba output must be shape (n,) or (n, >=2)")

    preprocessor: Optional[FeatureBundle] = None
    mode = "uploaded_direct"
    try:
        _ = _predict_binary_proba(uploaded_model, Xva_df.head(min(8, len(Xva_df))))
    except Exception:
        preprocessor = build_preprocessor(Xtr_df, categorical_extra=([ds.sensitive_name] if include_sensitive else []))
        preprocessor.transformer.fit(Xtr_df)
        try:
            _ = _predict_binary_proba(uploaded_model, transform(preprocessor, Xva_df.head(min(8, len(Xva_df)))))
        except Exception as exc:
            raise RuntimeError(
                "Uploaded model is not directly compatible with DataFrame inputs and also failed with the demo preprocessor"
            ) from exc
        mode = "uploaded_with_demo_preprocessor"

    def predict_frame(X_df: pd.DataFrame) -> np.ndarray:
        if preprocessor is None:
            return _predict_binary_proba(uploaded_model, X_df)
        return _predict_binary_proba(uploaded_model, transform(preprocessor, X_df))

    def predict_proba_with_A(X_base: pd.DataFrame, A_series: pd.Series) -> np.ndarray:
        X_df = make_model_frame(X_base, A_series, sensitive_name=ds.sensitive_name, include_sensitive=True)
        return predict_frame(X_df)

    p_val = predict_frame(Xva_df)
    threshold = select_threshold(
        str(threshold_cfg.get("strategy", "youden")),
        p_val,
        ds.y_val.to_numpy(dtype=int),
        fixed=float(threshold_cfg.get("value", 0.5)),
        objective=threshold_cfg.get("objective"),
        floor_metric=threshold_cfg.get("floor_metric"),
        floor_value=float(threshold_cfg.get("floor_value", 0.0)),
    )

    X_val_model_input = Xva_df if preprocessor is None else transform(preprocessor, Xva_df)
    X_test_model_input = Xte_df if preprocessor is None else transform(preprocessor, Xte_df)
    metadata = {
        "model_type": f"{type(uploaded_model).__module__}.{type(uploaded_model).__name__}",
        "mode": mode,
        "n_features_in": int(getattr(uploaded_model, "n_features_in_")) if hasattr(uploaded_model, "n_features_in_") else None,
    }
    return DemoModelBundle(
        model=uploaded_model,
        include_sensitive=include_sensitive,
        threshold=float(threshold),
        seed=seed,
        model_cfg={"name": "uploaded_model", "params": {}},
        threshold_cfg=dict(threshold_cfg),
        predict_frame=predict_frame,
        predict_proba_with_A=predict_proba_with_A,
        X_val_model_input=X_val_model_input,
        X_test_model_input=X_test_model_input,
        preprocessor=preprocessor,
        model_mode=mode,
        metadata=metadata,
    )


def evaluate_method_on_split(
    ds: DatasetSplit,
    model_bundle: DemoModelBundle,
    *,
    method: str,
    method_params: Optional[Dict[str, Any]] = None,
    dataset_name: str = "uploaded",
    seed: int = 42,
    metrics_cfg: Optional[Dict[str, Any]] = None,
) -> DemoMethodResult:
    method_params = dict(method_params or {})
    metrics_cfg = dict(metrics_cfg or {})
    compute_delta_baseline = bool(metrics_cfg.get("compute_delta_baseline", True))
    secondary_attrs = _normalize_attr_list(metrics_cfg.get("secondary_sensitive"))
    intersection_specs = _parse_intersection_specs(metrics_cfg.get("intersectional", []))

    if method.startswith("cf_") and not model_bundle.include_sensitive:
        raise RuntimeError(f"Method {method} requires include_sensitive=true")

    set_seed(seed)
    p_val = model_bundle.predict_frame(
        make_model_frame(ds.X_val, ds.A_val, sensitive_name=ds.sensitive_name, include_sensitive=model_bundle.include_sensitive)
    )
    p_test = model_bundle.predict_frame(
        make_model_frame(ds.X_test, ds.A_test, sensitive_name=ds.sensitive_name, include_sensitive=model_bundle.include_sensitive)
    )
    thr = float(model_bundle.threshold)
    yhat_val = (p_val >= thr).astype(int)
    yhat_test = (p_test >= thr).astype(int)

    strategy_method = method

    a_order = [str(v) for v in ds.A_values]
    num_groups = len(a_order)
    empirical_probs = ds.A_train.astype(str).value_counts(normalize=True).reindex(a_order).fillna(0.0).to_numpy(dtype=float)
    if empirical_probs.sum() <= 0:
        empirical_probs = np.full(num_groups, 1.0 / max(num_groups, 1))
    else:
        empirical_probs = empirical_probs / empirical_probs.sum()

    p_by_a_cache: Dict[str, Optional[Dict[str, np.ndarray]]] = {"val": None, "test": None}

    def ensure_p_by_a(split: str) -> Dict[str, np.ndarray]:
        if p_by_a_cache[split] is None:
            X_base = ds.X_val if split == "val" else ds.X_test
            p_by_a_cache[split] = cf_predict_all_a(
                model_bundle.predict_proba_with_A,
                X_base,
                ds.A_values,
                sensitive_name=ds.sensitive_name,
            )
        return p_by_a_cache[split] or {}

    conditional_predictor_fn: Optional[Callable[[pd.DataFrame], np.ndarray]] = None

    def get_conditional_predictor() -> Callable[[pd.DataFrame], np.ndarray]:
        nonlocal conditional_predictor_fn
        if conditional_predictor_fn is not None:
            return conditional_predictor_fn

        bundle_c = build_preprocessor(ds.X_train)
        bundle_c.transformer.fit(ds.X_train)
        X_cond = transform(bundle_c, ds.X_train)
        label_encoder = LabelEncoder()
        labels = ds.A_train.astype(str)
        label_encoder.fit(labels)
        y_cond = label_encoder.transform(labels)
        clf = LogisticRegression(max_iter=500, multi_class="auto", solver="lbfgs", random_state=seed)
        clf.fit(X_cond, y_cond)
        class_names = list(np.asarray(label_encoder.classes_).tolist())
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

    def build_weight_matrix(split: str, weight_type: str, temperature: Optional[float] = None, _unused: Optional[float] = None) -> np.ndarray:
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

    run_id = make_run_id({"dataset": dataset_name, "method": method, "seed": seed, "params": method_params})
    ctx_obj = MethodContext(
        method=strategy_method,
        method_params=method_params,
        include_sensitive=model_bundle.include_sensitive,
        ds=ds,
        dataset_name=dataset_name,
        thr=thr,
        seed=seed,
        p_val=p_val,
        p_test=p_test,
        yhat_val=yhat_val,
        yhat_test=yhat_test,
        model=model_bundle.model,
        X_val_transformed=model_bundle.X_val_model_input,
        X_test_transformed=model_bundle.X_test_model_input,
        predict_proba_with_A=model_bundle.predict_proba_with_A,
        ensure_p_by_a=ensure_p_by_a,
        build_weight_matrix=build_weight_matrix,
        weight_order=a_order,
        cfg_model=model_bundle.model_cfg,
        cfg_threshold=model_bundle.threshold_cfg,
        fairlearn_optimizer_cls=FairlearnThresholdOptimizer,
        logger=Logger(run_id=run_id),
    )
    method_out = apply_method_strategy(ctx_obj)
    p_val = method_out.p_val
    p_test = method_out.p_test
    yhat_val = method_out.yhat_val
    yhat_test = method_out.yhat_test
    delta_val = method_out.delta_val
    delta_test = method_out.delta_test
    p_by_a_val = method_out.p_by_a_val or {}
    p_by_a_test = method_out.p_by_a_test or {}
    deferred_masks = method_out.deferred_masks
    method_params = method_out.method_params

    if delta_val is None and model_bundle.include_sensitive and compute_delta_baseline:
        p_by_a_val = ensure_p_by_a("val")
        p_by_a_test = ensure_p_by_a("test")
        delta_val = cf_sensitivity_delta(p_by_a_val)
        delta_test = cf_sensitivity_delta(p_by_a_test)

    preds = pd.concat(
        [
            _preds_df("val", ds.y_val, p_val, yhat_val, ds.A_val, p_by_a_val, delta_val, deferred_masks["val"]),
            _preds_df("test", ds.y_test, p_test, yhat_test, ds.A_test, p_by_a_test, delta_test, deferred_masks["test"]),
        ],
        ignore_index=True,
    )

    yv = ds.y_val.to_numpy(dtype=int)
    yt = ds.y_test.to_numpy(dtype=int)
    val_keep = None if deferred_masks["val"] is None else ~deferred_masks["val"]
    test_keep = None if deferred_masks["test"] is None else ~deferred_masks["test"]

    yv_eval = _mask_array(yv, val_keep)
    yt_eval = _mask_array(yt, test_keep)
    p_val_eval = _mask_array(p_val, val_keep)
    p_test_eval = _mask_array(p_test, test_keep)
    yhat_val_eval = _mask_array(yhat_val, val_keep)
    yhat_test_eval = _mask_array(yhat_test, test_keep)
    A_val_eval = _mask_series(ds.A_val, val_keep)
    A_test_eval = _mask_series(ds.A_test, test_keep)

    extra_val = _build_extra_attrs(ds, "val", secondary_attrs, val_keep)
    extra_test = _build_extra_attrs(ds, "test", secondary_attrs, test_keep)
    inter_val = _build_intersections(ds, "val", intersection_specs, val_keep)
    inter_test = _build_intersections(ds, "test", intersection_specs, test_keep)

    metrics = {
        "run_id": run_id,
        "dataset": dataset_name,
        "model": model_bundle.model_cfg.get("name", "uploaded_model"),
        "method": method,
        "seed": int(seed),
        "include_sensitive": bool(model_bundle.include_sensitive),
        "threshold": float(thr),
        "val": _compute_split_metrics(yv_eval, p_val_eval, yhat_val_eval, A_val_eval, extra_val, inter_val, val_keep),
        "test": _compute_split_metrics(yt_eval, p_test_eval, yhat_test_eval, A_test_eval, extra_test, inter_test, test_keep),
    }

    for key, value in method_params.items():
        metrics.setdefault("test", {})[f"method_{key}"] = value

    if delta_test is not None:
        metrics["test"]["cf_sensitivity_mean"] = float(np.mean(delta_test))
        metrics["test"]["cf_sensitivity_median"] = float(np.median(delta_test))
    if delta_val is not None:
        metrics["val"]["cf_sensitivity_mean"] = float(np.mean(delta_val))
        metrics["val"]["cf_sensitivity_median"] = float(np.median(delta_val))

    probe_bundle = build_preprocessor(ds.X_train)
    probe_bundle.transformer.fit(ds.X_train)
    X_probe = transform(probe_bundle, ds.X_train)
    metrics.update(predict_A_from_X_probe(X_probe, ds.A_train, seed=seed))

    return DemoMethodResult(metrics=metrics, preds=preds)


def evaluate_methods(
    ds: DatasetSplit,
    model_bundle: DemoModelBundle,
    *,
    methods: List[str],
    seed: int = 42,
    dataset_name: str = "uploaded",
    metrics_cfg: Optional[Dict[str, Any]] = None,
    method_params: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Dict[str, DemoMethodResult]:
    outputs: Dict[str, DemoMethodResult] = {}
    params_map = method_params or {}
    for method in methods:
        outputs[method] = evaluate_method_on_split(
            ds,
            model_bundle,
            method=method,
            method_params=params_map.get(method, {}),
            dataset_name=dataset_name,
            seed=seed,
            metrics_cfg=metrics_cfg,
        )
    return outputs





def evaluate_methods_from_scores(
    ds: DatasetSplit,
    *,
    p_val: np.ndarray,
    p_test: np.ndarray,
    threshold: float,
    methods: List[str],
    seed: int = 42,
    dataset_name: str = "uploaded",
    metrics_cfg: Optional[Dict[str, Any]] = None,
    method_params: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Dict[str, DemoMethodResult]:
    outputs: Dict[str, DemoMethodResult] = {}
    params_map = method_params or {}
    base_p_val = np.asarray(p_val, dtype=float)
    base_p_test = np.asarray(p_test, dtype=float)
    base_yhat_val = (base_p_val >= float(threshold)).astype(int)
    base_yhat_test = (base_p_test >= float(threshold)).astype(int)

    metrics_cfg = dict(metrics_cfg or {})
    secondary_attrs = _normalize_attr_list(metrics_cfg.get("secondary_sensitive"))
    intersection_specs = _parse_intersection_specs(metrics_cfg.get("intersectional", []))

    for method in methods:
        params = dict(params_map.get(method, {}))
        if method not in SCORE_ONLY_SUPPORTED_METHODS:
            outputs[method] = _skipped_result(
                ds,
                method=method,
                reason="Method requires model-level counterfactual predictions; unavailable with score-only upload",
                threshold=float(threshold),
                dataset_name=dataset_name,
                seed=seed,
                p_val=base_p_val,
                p_test=base_p_test,
                yhat_val=base_yhat_val,
                yhat_test=base_yhat_test,
            )
            continue

        p_val_m = base_p_val.copy()
        p_test_m = base_p_test.copy()
        yhat_val_m = base_yhat_val.copy()
        yhat_test_m = base_yhat_test.copy()
        deferred_masks: Dict[str, Optional[np.ndarray]] = {"val": None, "test": None}

        if method == "thresh_eopp":
            gt = fit_eopp_thresholds(p_val_m, ds.y_val.to_numpy(dtype=int), ds.A_val)
            yhat_val_m = apply_group_thresholds(p_val_m, ds.A_val, gt)
            yhat_test_m = apply_group_thresholds(p_test_m, ds.A_test, gt)
        elif method == "postproc_dp_randomized":
            target_rate = float(params.get("target_rate", float(np.mean(base_yhat_val))))
            yhat_val_m = apply_randomized_demographic_parity(p_val_m, ds.A_val, target_rate=target_rate, seed=seed)
            yhat_test_m = apply_randomized_demographic_parity(p_test_m, ds.A_test, target_rate=target_rate, seed=seed + 1)
            params.setdefault("target_rate", target_rate)
        elif method == "postproc_eo_randomized":
            mode = str(params.get("target_mode", "max"))
            target_value = params.get("target_value")
            gt = fit_equal_opportunity_thresholds(
                p_val_m,
                ds.y_val.to_numpy(dtype=int),
                ds.A_val,
                mode=mode,
                target_value=None if target_value is None else float(target_value),
            )
            yhat_val_m = apply_group_thresholds(p_val_m, ds.A_val, gt)
            yhat_test_m = apply_group_thresholds(p_test_m, ds.A_test, gt)
            params.setdefault("target_mode", mode)
            if target_value is not None:
                params.setdefault("target_value", float(target_value))
        elif method == "postproc_min_sensitivity":
            min_tpr = float(params.get("min_tpr", 0.9))
            gt = fit_min_sensitivity_thresholds(p_val_m, ds.y_val.to_numpy(dtype=int), ds.A_val, min_tpr=min_tpr)
            yhat_val_m = apply_group_thresholds(p_val_m, ds.A_val, gt)
            yhat_test_m = apply_group_thresholds(p_test_m, ds.A_test, gt)
            params.setdefault("min_tpr", min_tpr)
        elif method == "postproc_eo_slack":
            slack = float(params.get("slack", 0.05))
            gt = fit_eo_slack_thresholds(p_val_m, ds.y_val.to_numpy(dtype=int), ds.A_val, slack=slack)
            yhat_val_m = apply_group_thresholds(p_val_m, ds.A_val, gt)
            yhat_test_m = apply_group_thresholds(p_test_m, ds.A_test, gt)
            params.setdefault("slack", slack)
        elif method == "postproc_cost_sensitive":
            fn_cost = float(params.get("fn_cost", 5.0))
            fp_cost = float(params.get("fp_cost", 1.0))
            thr_cs = apply_cost_sensitive_threshold(base_p_val, ds.y_val.to_numpy(dtype=int), fn_cost=fn_cost, fp_cost=fp_cost)
            yhat_val_m = (base_p_val >= thr_cs).astype(int)
            yhat_test_m = (base_p_test >= thr_cs).astype(int)
            params.setdefault("fn_cost", fn_cost)
            params.setdefault("fp_cost", fp_cost)
            params.setdefault("cost_threshold", float(thr_cs))
        elif method in {"reject_high_error_risk", "reject_high_fp_risk"}:
            default_mode = "balanced" if method == "reject_high_error_risk" else "precision"
            mode = str(params.get("mode", default_mode)).lower()
            if mode not in {"balanced", "precision"}:
                mode = default_mode
            scores_val = _compute_error_risk_scores(base_p_val, base_yhat_val, mode)
            scores_test = _compute_error_risk_scores(base_p_test, base_yhat_test, mode)
            coverage_cfg = params.get("coverage")
            score_threshold_cfg = params.get("score_threshold")
            if score_threshold_cfg is None:
                coverage_target = float(coverage_cfg if coverage_cfg is not None else 0.9)
                coverage_target = min(max(coverage_target, 0.0), 1.0)
                score_threshold = float(np.quantile(scores_val, coverage_target))
                params.setdefault("coverage", coverage_target)
            else:
                score_threshold = float(score_threshold_cfg)
                if coverage_cfg is not None:
                    params.setdefault("coverage", float(coverage_cfg))
            mask_val = scores_val <= score_threshold
            mask_test = scores_test <= score_threshold
            deferred_masks = {"val": ~mask_val, "test": ~mask_test}
            params.setdefault("score_threshold", float(score_threshold))
            params.setdefault("mode", mode)
        elif method in {"fairlearn_equalized_odds", "fairlearn_demographic_parity"}:
            params.setdefault("skipped_missing_model_object", True)

        yv = ds.y_val.to_numpy(dtype=int)
        yt = ds.y_test.to_numpy(dtype=int)
        val_keep = None if deferred_masks["val"] is None else ~deferred_masks["val"]
        test_keep = None if deferred_masks["test"] is None else ~deferred_masks["test"]
        yv_eval = _mask_array(yv, val_keep)
        yt_eval = _mask_array(yt, test_keep)
        p_val_eval = _mask_array(p_val_m, val_keep)
        p_test_eval = _mask_array(p_test_m, test_keep)
        yhat_val_eval = _mask_array(yhat_val_m, val_keep)
        yhat_test_eval = _mask_array(yhat_test_m, test_keep)
        A_val_eval = _mask_series(ds.A_val, val_keep)
        A_test_eval = _mask_series(ds.A_test, test_keep)

        extra_val = _build_extra_attrs(ds, "val", secondary_attrs, val_keep)
        extra_test = _build_extra_attrs(ds, "test", secondary_attrs, test_keep)
        inter_val = _build_intersections(ds, "val", intersection_specs, val_keep)
        inter_test = _build_intersections(ds, "test", intersection_specs, test_keep)

        preds = pd.concat(
            [
                _preds_df("val", ds.y_val, p_val_m, yhat_val_m, ds.A_val, {}, None, deferred_masks["val"]),
                _preds_df("test", ds.y_test, p_test_m, yhat_test_m, ds.A_test, {}, None, deferred_masks["test"]),
            ],
            ignore_index=True,
        )

        run_id = make_run_id({"dataset": dataset_name, "method": method, "seed": seed, "params": params, "source": "scores"})
        metrics = {
            "run_id": run_id,
            "dataset": dataset_name,
            "model": "uploaded_scores",
            "method": method,
            "seed": int(seed),
            "include_sensitive": False,
            "threshold": float(threshold),
            "val": _compute_split_metrics(yv_eval, p_val_eval, yhat_val_eval, A_val_eval, extra_val, inter_val, val_keep),
            "test": _compute_split_metrics(yt_eval, p_test_eval, yhat_test_eval, A_test_eval, extra_test, inter_test, test_keep),
        }
        for key, value in params.items():
            metrics.setdefault("test", {})[f"method_{key}"] = value

        probe_bundle = build_preprocessor(ds.X_train)
        probe_bundle.transformer.fit(ds.X_train)
        X_probe = transform(probe_bundle, ds.X_train)
        metrics.update(predict_A_from_X_probe(X_probe, ds.A_train, seed=seed))
        outputs[method] = DemoMethodResult(metrics=metrics, preds=preds)

    return outputs


def _compute_error_risk_scores(probs: np.ndarray, yhat: np.ndarray, mode: str) -> np.ndarray:
    mode_lc = mode.lower()
    if mode_lc == "precision":
        return np.where(yhat == 1, 1.0 - probs, 0.0)
    if mode_lc == "balanced":
        return np.where(yhat == 1, 1.0 - probs, probs)
    raise ValueError(f"Unknown error-risk mode '{mode}'")


def _skipped_result(
    ds: DatasetSplit,
    *,
    method: str,
    reason: str,
    threshold: float,
    dataset_name: str,
    seed: int,
    p_val: np.ndarray,
    p_test: np.ndarray,
    yhat_val: np.ndarray,
    yhat_test: np.ndarray,
) -> DemoMethodResult:
    preds = pd.concat(
        [
            _preds_df("val", ds.y_val, p_val, yhat_val, ds.A_val, {}, None, None),
            _preds_df("test", ds.y_test, p_test, yhat_test, ds.A_test, {}, None, None),
        ],
        ignore_index=True,
    )
    metrics = {
        "run_id": make_run_id({"dataset": dataset_name, "method": method, "seed": seed, "skipped": True}),
        "dataset": dataset_name,
        "model": "uploaded_scores",
        "method": method,
        "seed": int(seed),
        "include_sensitive": False,
        "threshold": float(threshold),
        "val": _compute_split_metrics(ds.y_val.to_numpy(dtype=int), p_val, yhat_val, ds.A_val, {}, {}, None),
        "test": _compute_split_metrics(ds.y_test.to_numpy(dtype=int), p_test, yhat_test, ds.A_test, {}, {}, None),
    }
    metrics["test"]["method_skipped_reason"] = reason
    return DemoMethodResult(metrics=metrics, preds=preds)


def metrics_table(results: Dict[str, DemoMethodResult]) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for method, out in results.items():
        row: Dict[str, Any] = {"method": method}
        test = out.metrics.get("test", {})
        for key, value in test.items():
            if key in {"per_group", "extra_sensitive"}:
                continue
            row[key] = value
        rows.append(row)
    df = pd.DataFrame(rows)
    if not df.empty:
        sort_col = "eopp_gap" if "eopp_gap" in df.columns else None
        if sort_col is not None:
            df = df.sort_values(by=sort_col, ascending=True).reset_index(drop=True)
    return df


def export_results_json(results: Dict[str, DemoMethodResult]) -> str:
    payload = {name: out.metrics for name, out in results.items()}
    return json.dumps(payload, indent=2, sort_keys=True)


def _normalize_attr_list(value: Any) -> List[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [part.strip() for part in value.split(",") if part.strip()]
    return [str(part).strip() for part in value if str(part).strip()]


def _parse_intersection_specs(raw: Any) -> List[Tuple[str, List[str]]]:
    if raw is None:
        return []
    specs = raw if isinstance(raw, list) else [raw]
    out: List[Tuple[str, List[str]]] = []
    for spec in specs:
        if isinstance(spec, str):
            parts = [s.strip() for s in spec.split("|") if s.strip()]
        else:
            parts = [str(s).strip() for s in spec if str(s).strip()]
        if not parts:
            continue
        out.append(("|".join(parts), parts))
    return out


def _fetch_sensitive_series(ds: DatasetSplit, attr: str, split: str) -> pd.Series:
    if attr == ds.sensitive_name:
        return getattr(ds, f"A_{split}")
    X_split = getattr(ds, f"X_{split}")
    if attr not in X_split.columns:
        raise ValueError(f"Attribute '{attr}' not found in split '{split}'")
    return X_split[attr]


def _mask_series(series: pd.Series, mask: Optional[np.ndarray]) -> pd.Series:
    if mask is None:
        return series
    return pd.Series(series.to_numpy()[mask])


def _mask_array(arr: np.ndarray, keep_mask: Optional[np.ndarray]) -> np.ndarray:
    if keep_mask is None:
        return arr
    return arr[keep_mask]


def _build_extra_attrs(ds: DatasetSplit, split: str, attrs: List[str], mask: Optional[np.ndarray]) -> Dict[str, pd.Series]:
    extras: Dict[str, pd.Series] = {}
    for attr in attrs:
        extras[attr] = _mask_series(_fetch_sensitive_series(ds, attr, split), mask)
    return extras


def _build_intersections(
    ds: DatasetSplit,
    split: str,
    specs: List[Tuple[str, List[str]]],
    mask: Optional[np.ndarray],
) -> Dict[str, pd.Series]:
    combos: Dict[str, pd.Series] = {}
    for name, attrs in specs:
        parts = [_mask_series(_fetch_sensitive_series(ds, attr, split), mask).astype(str) for attr in attrs]
        if not parts:
            continue
        combined = parts[0]
        for part in parts[1:]:
            combined = combined.astype(str).str.cat(part.astype(str), sep="|")
        combos[name] = combined
    return combos


def _preds_df(
    split: str,
    y: pd.Series,
    p: np.ndarray,
    yhat: np.ndarray,
    A: pd.Series,
    p_by_a: Dict[str, np.ndarray],
    delta: Optional[np.ndarray],
    deferred_mask: Optional[np.ndarray],
) -> pd.DataFrame:
    frame = pd.DataFrame(
        {
            "split": split,
            "y": y.to_numpy(dtype=int),
            "p": p,
            "yhat": yhat,
            "A": A.astype(str).to_numpy(),
        }
    )
    for key, values in p_by_a.items():
        frame[f"p_a={key}"] = values
    if delta is not None:
        frame["delta"] = delta
    if deferred_mask is not None:
        frame["deferred"] = deferred_mask.astype(bool)
    return frame


def _compute_split_metrics(
    y_true: np.ndarray,
    preds: np.ndarray,
    y_pred: np.ndarray,
    groups: pd.Series,
    extras: Dict[str, pd.Series],
    intersections: Dict[str, pd.Series],
    keep_mask: Optional[np.ndarray],
) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    if keep_mask is not None:
        out["coverage"] = float(keep_mask.mean())
    if len(y_true) == 0:
        out.setdefault("coverage", 0.0)
        return out
    out.update(utility_metrics(y_true, preds, y_pred))
    out.update(fairness_metrics(y_true, preds, y_pred, groups, extra_attrs=extras, intersectional_attrs=intersections))
    return out
