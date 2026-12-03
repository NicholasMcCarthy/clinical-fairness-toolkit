from __future__ import annotations

# pyright: reportGeneralTypeIssues=false, reportAttributeAccessIssue=false, reportCallIssue=false, reportArgumentType=false, reportAssignmentType=false, reportMissingTypeArgument=false, reportReturnType=false, reportOperatorIssue=false, reportIndexIssue=false

import importlib
import json
import re
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder

from ..datasets.base import DatasetSplit
from ..datasets.registry import load_dataset
from ..datasets.synthetic import CLINICAL_SCENARIO_OBJECTIVES
from ..methods.aif360_postproc import aif360_reweighing_weights
from ..methods.inference_cf import cf_predict_all_a, cf_sensitivity_delta
from ..methods.reweighting import compute_weights_group, compute_weights_group_label
from ..methods.strategy import MethodContext, apply_method_strategy
from ..metrics.fairness import fairness_metrics
from ..metrics.probe import predict_A_from_X_probe
from ..metrics.utility import utility_metrics
from ..methods.catalog import deploy_requires_a as _deploy_requires_a
from ..methods.catalog import mitigation_requires_a as _mitigation_requires_a
from .base_cache import BaseArtifacts, get_or_build
from ..models.tabular import maybe_calibrate, predict_proba, select_threshold, train_model
from ..utils.config import load_config
from ..utils.features import build_preprocessor, make_model_frame, transform
from ..utils.io import append_results_csv, ensure_dir, make_run_id, write_json, write_parquet
from ..utils.logging import Logger
from ..utils.seed import set_seed


FairlearnThresholdOptimizer: Any
try:
    _fairlearn_module = importlib.import_module("fairlearn.postprocessing")
    FairlearnThresholdOptimizer = getattr(_fairlearn_module, "ThresholdOptimizer")
except Exception:
    FairlearnThresholdOptimizer = None


def _normalize_combo_list(combo: Any) -> List[str]:
    if combo is None:
        return []
    if isinstance(combo, str):
        items = [part.strip() for part in combo.split("|") if part.strip()]
    else:
        items = [str(part).strip() for part in combo if str(part).strip()]
    return items


def _normalize_attr_list(value: Any) -> List[str]:
    if value is None:
        return []
    if isinstance(value, str):
        items = [part.strip() for part in value.split(",") if part.strip()]
    else:
        items = [str(part).strip() for part in value if str(part).strip()]
    return items


def _fetch_attribute_series(ds: DatasetSplit, attr: str, split: str) -> pd.Series:
    if attr == ds.sensitive_name:
        return getattr(ds, f"A_{split}")
    frame = getattr(ds, f"X_{split}")
    if attr not in frame.columns:
        raise ValueError(f"Attribute '{attr}' not found in split '{split}'")
    return frame[attr]


def _apply_sensitive_combo(ds: DatasetSplit, combo_attrs: List[str]) -> DatasetSplit:
    if not combo_attrs:
        return ds

    def make_combo(split: str) -> pd.Series:
        parts = [_fetch_attribute_series(ds, attr, split).astype(str).reset_index(drop=True) for attr in combo_attrs]
        combined = parts[0].copy()
        for part in parts[1:]:
            combined = combined.str.cat(part, sep="|")
        return combined.astype("category")

    X_train = ds.X_train.copy()
    X_val = ds.X_val.copy()
    X_test = ds.X_test.copy()

    if ds.sensitive_name not in X_train.columns:
        X_train[ds.sensitive_name] = ds.A_train.reset_index(drop=True)
        X_val[ds.sensitive_name] = ds.A_val.reset_index(drop=True)
        X_test[ds.sensitive_name] = ds.A_test.reset_index(drop=True)

    A_train_new = make_combo("train")
    A_val_new = make_combo("val")
    A_test_new = make_combo("test")

    combined_name = "|".join(combo_attrs)
    feature_names = list(X_train.columns)
    unique_vals = pd.unique(A_train_new)
    A_values = sorted(str(val) for val in unique_vals)

    return DatasetSplit(
        X_train=X_train,
        y_train=ds.y_train,
        A_train=A_train_new,
        X_val=X_val,
        y_val=ds.y_val,
        A_val=A_val_new,
        X_test=X_test,
        y_test=ds.y_test,
        A_test=A_test_new,
        feature_names=feature_names,
        sensitive_name=combined_name,
        label_name=ds.label_name,
        A_values=A_values,
    )


def _run_one(
    cfg: Dict[str, Any],
    method: str,
    *,
    normalize_method_config_fn: Callable[[str, Dict[str, Any]], Tuple[str, Dict[str, Any]]],
    method_family_fn: Callable[[str], str],
) -> Tuple[Dict[str, Any], pd.DataFrame]:
    start_time = time.time()
    seed = int(cfg["seed"])
    set_seed(seed)
    method_cfg = cfg.setdefault("method", {})
    original_method_params = dict(method_cfg.get("params", {}))
    method_params = dict(original_method_params)
    method, method_params = normalize_method_config_fn(method, method_params)
    method_cfg["name"] = method
    run_id = make_run_id({**cfg, "method": method})
    log = Logger(run_id=run_id)

    dataset_name = str(cfg["dataset"].get("name", "synthetic"))
    dataset_variant = cfg.get("dataset", {}).get("variant")
    if dataset_variant is None and dataset_name == "synthetic":
        dataset_variant = cfg.get("dataset", {}).get("scenario")
    dataset_variant = "" if dataset_variant is None else str(dataset_variant)
    dataset_label = dataset_name if not dataset_variant else f"{dataset_name}__{dataset_variant}"

    include_sensitive = bool(cfg["features"].get("include_sensitive", True))
    if method.startswith("cf_") and not include_sensitive:
        raise RuntimeError(
            f"Method {method} requires include_sensitive=true to define f(x,a). "
            "Run the drop-A ablation as baseline control only."
        )

    metrics_cfg = cfg.get("metrics", {})
    compute_delta_baseline = bool(metrics_cfg.get("compute_delta_baseline", True))
    secondary_attrs = _normalize_attr_list(metrics_cfg.get("secondary_sensitive"))
    intersection_specs_raw = metrics_cfg.get("intersectional", [])

    def _parse_intersection(spec: Any) -> Tuple[str, List[str]]:
        if isinstance(spec, str):
            parts = [s.strip() for s in spec.split("|") if s.strip()]
        else:
            parts = [str(s).strip() for s in spec if str(s).strip()]
        if not parts:
            raise ValueError("Intersectional spec must include at least one attribute")
        name = "|".join(parts)
        return name, parts

    intersection_specs = [_parse_intersection(spec) for spec in intersection_specs_raw]

    def _build_base_artifacts() -> BaseArtifacts:
        """Method-independent work: dataset -> preprocessing -> model ->
        base predictions -> CF-grid lazy holder. Memoized by base_cache so
        every method sharing this base config reuses the trained model."""
        raw_dir = str(cfg["dataset"].get("raw_dir", "data/raw"))
        ds_local = load_dataset(dataset_name, raw_dir=raw_dir, seed=seed, dataset_cfg=cfg["dataset"])
        combo_attrs = _normalize_combo_list(cfg["features"].get("sensitive_combo"))
        if combo_attrs:
            ds_local = _apply_sensitive_combo(ds_local, combo_attrs)

        Xtr_df = make_model_frame(ds_local.X_train, ds_local.A_train, sensitive_name=ds_local.sensitive_name, include_sensitive=include_sensitive)
        Xva_df = make_model_frame(ds_local.X_val, ds_local.A_val, sensitive_name=ds_local.sensitive_name, include_sensitive=include_sensitive)
        Xte_df = make_model_frame(ds_local.X_test, ds_local.A_test, sensitive_name=ds_local.sensitive_name, include_sensitive=include_sensitive)
        audit_only = cfg.get("features", {}).get("audit_only", [])
        Xtr_df = Xtr_df.drop(columns=audit_only, errors="ignore")
        Xva_df = Xva_df.drop(columns=audit_only, errors="ignore")
        Xte_df = Xte_df.drop(columns=audit_only, errors="ignore")

        selection={};model_config=dict(cfg['model'])
        if cfg.get('tuning',{}).get('enabled'):
            from .model_selection import search_model
            group_ids=ds_local.X_train.attrs.get('cft_group_ids')
            if (dataset_name in ('diabetes_uci','meps') or cfg['dataset'].get('group_id')) and group_ids is None:
                raise ValueError('Grouped tuning metadata unavailable; rebuild the dataset rather than falling back to row-wise tuning')
            chosen,selection=search_model(cfg,'binary',Xtr_df,ds_local.y_train.to_numpy(),groups=group_ids)
            model_config['params']=chosen

        bundle_local = build_preprocessor(Xtr_df, categorical_extra=([ds_local.sensitive_name] if include_sensitive else []))
        bundle_local.transformer.fit(Xtr_df)
        Xtr_local = transform(bundle_local, Xtr_df)
        Xva_local = transform(bundle_local, Xva_df)
        Xte_local = transform(bundle_local, Xte_df)

        sample_weight = None
        if method == "reweight_group":
            sample_weight = compute_weights_group(ds_local.A_train)
        elif method == "reweight_group_label":
            sample_weight = compute_weights_group_label(ds_local.A_train, ds_local.y_train)
        elif method == "reweight_aif360":
            try:
                sample_weight = aif360_reweighing_weights(ds_local.X_train, ds_local.y_train, ds_local.A_train, ds_local.sensitive_name)
            except ImportError:
                sample_weight = None

        model_local = train_model(model_config, Xtr_local, ds_local.y_train.to_numpy(dtype=int), sample_weight=sample_weight, seed=seed)
        model_local = maybe_calibrate(model_local, cfg["model"].get("calibration", "none"), Xva_local, ds_local.y_val.to_numpy(dtype=int), seed=seed)

        p_val_local = predict_proba(model_local, Xva_local)
        p_test_local = predict_proba(model_local, Xte_local)
        threshold_strategy = cfg["threshold"].get("strategy", "auto")
        clinical_objective = CLINICAL_SCENARIO_OBJECTIVES.get(str(cfg["dataset"].get("scenario", ""))) if dataset_name == "synthetic" else None
        if threshold_strategy == "auto":
            threshold_strategy = "clinical" if clinical_objective else "youden"
        thr_local = select_threshold(
            threshold_strategy,
            p_val_local,
            ds_local.y_val.to_numpy(dtype=int),
            fixed=float(cfg["threshold"].get("value", 0.5)),
            objective=clinical_objective[0] if clinical_objective else None,
            floor_metric=clinical_objective[1] if clinical_objective else None,
            floor_value=clinical_objective[2] if clinical_objective else 0.0,
        )

        def _predict_with_A(X_base: pd.DataFrame, A_series: pd.Series) -> np.ndarray:
            X_df = make_model_frame(X_base, A_series, sensitive_name=ds_local.sensitive_name, include_sensitive=True)
            X_t = transform(bundle_local, X_df)
            return predict_proba(model_local, X_t)

        a_order_local = [str(v) for v in ds_local.A_values]
        ng = len(a_order_local)
        emp = (ds_local.A_train.astype(str).value_counts(normalize=True)).reindex(a_order_local).fillna(0.0).to_numpy(dtype=float)
        emp = np.full(ng, 1.0 / max(ng, 1)) if emp.sum() == 0 else emp / emp.sum()

        return BaseArtifacts(
            ds=ds_local,
            include_sensitive=include_sensitive,
            bundle=bundle_local,
            model=model_local,
            Xtr=Xtr_local,
            Xva=Xva_local,
            Xte=Xte_local,
            p_val=p_val_local,
            p_test=p_test_local,
            thr=thr_local,
            predict_proba_with_A=_predict_with_A,
            a_order=a_order_local,
            empirical_probs=emp,
            p_by_a_cache={"val": None, "test": None},
            model_selection=selection,
        )

    _base = get_or_build(cfg, method, _build_base_artifacts)
    ds = _base.ds
    bundle = _base.bundle
    model = _base.model
    Xva = _base.Xva
    Xte = _base.Xte
    p_val = _base.p_val
    p_test = _base.p_test
    thr = _base.thr
    predict_proba_with_A = _base.predict_proba_with_A
    a_order = _base.a_order
    num_groups = len(a_order)
    empirical_probs = _base.empirical_probs
    p_by_a_cache = _base.p_by_a_cache

    def ensure_p_by_a(split: str) -> Dict[str, np.ndarray]:
        if p_by_a_cache[split] is None:
            X_base = ds.X_val if split == "val" else ds.X_test
            p_by_a_cache[split] = cf_predict_all_a(predict_proba_with_A, X_base, ds.A_values, sensitive_name=ds.sensitive_name)
        return p_by_a_cache[split]  # type: ignore[return-value]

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

    def _fetch_sensitive_series(attr: str, split: str) -> pd.Series:
        if attr == ds.sensitive_name:
            return getattr(ds, f"A_{split}")
        X_split = getattr(ds, f"X_{split}")
        if attr not in X_split.columns:
            raise ValueError(f"Attribute '{attr}' not found in dataset split {split}")
        return X_split[attr]

    def _mask_series(series: pd.Series, mask: Optional[np.ndarray]) -> pd.Series:
        if mask is None:
            return series
        return pd.Series(series.to_numpy()[mask])

    def build_extra_attrs(split: str, mask: Optional[np.ndarray]) -> Dict[str, pd.Series]:
        extras: Dict[str, pd.Series] = {}
        for attr in secondary_attrs:
            extras[attr] = _mask_series(_fetch_sensitive_series(attr, split), mask)
        return extras

    def build_intersectional(split: str, mask: Optional[np.ndarray]) -> Dict[str, pd.Series]:
        combos: Dict[str, pd.Series] = {}
        for name, attrs in intersection_specs:
            parts = [_mask_series(_fetch_sensitive_series(attr, split), mask).astype(str) for attr in attrs]
            combined = parts[0]
            for part in parts[1:]:
                combined = combined.astype(str).str.cat(part.astype(str), sep="|")
            combos[name] = combined
        return combos

    yhat_val = (p_val >= thr).astype(int)
    yhat_test = (p_test >= thr).astype(int)
    p_by_a_val: Dict[str, np.ndarray] = {}
    p_by_a_test: Dict[str, np.ndarray] = {}
    delta_val = None
    delta_test = None
    deferred_masks: Dict[str, Optional[np.ndarray]] = {"val": None, "test": None}

    ctx_obj = MethodContext(
        method=method,
        method_params=method_params,
        include_sensitive=include_sensitive,
        ds=ds,
        dataset_name=dataset_name,
        thr=thr,
        seed=seed,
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
        cfg_model=cfg["model"],
        cfg_threshold=cfg["threshold"],
        fairlearn_optimizer_cls=FairlearnThresholdOptimizer,
        logger=log,
    )
    if "task" in cfg:
        from cft.posthoc.binary_external import EXTERNAL_BINARY, apply_clinical_external
        from cft.posthoc.binary_floors import FLOOR_METHODS, apply_clinical_floor
        from cft.posthoc.common import check_groups, IncompatiblePostprocessor
        if method in {"thresh_dp", "thresh_eopp", "postproc_min_sensitivity"}:
            check_groups(ds.A_test, set(ds.A_val.astype(str)))
            if method != "thresh_dp":
                missing = [g for g in ds.A_val.astype(str).unique()
                           if not ds.y_val[ds.A_val.astype(str).eq(g)].any()]
                if missing:
                    raise IncompatiblePostprocessor("No positive validation outcomes in groups: " + ", ".join(missing))
        method_out = apply_clinical_floor(ctx_obj) if method in FLOOR_METHODS else apply_clinical_external(ctx_obj) if method in EXTERNAL_BINARY else apply_method_strategy(ctx_obj)
    else:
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

    if delta_val is None and include_sensitive and compute_delta_baseline:
        p_by_a_val = ensure_p_by_a("val")
        p_by_a_test = ensure_p_by_a("test")
        delta_val = cf_sensitivity_delta(p_by_a_val)
        delta_test = cf_sensitivity_delta(p_by_a_test)

    def preds_df(
        split: str,
        y: pd.Series,
        p: np.ndarray,
        yhat: np.ndarray,
        A: pd.Series,
        p_by_a: Dict[str, np.ndarray],
        delta: Optional[np.ndarray],
        deferred_mask: Optional[np.ndarray],
    ) -> pd.DataFrame:
        d = pd.DataFrame({"split": split, "y": y.to_numpy(dtype=int), "p": p, "yhat": yhat, "A": A.astype(str).to_numpy()})
        for k, v in p_by_a.items():
            d[f"p_a={k}"] = v
        if delta is not None:
            d["delta"] = delta
        if deferred_mask is not None:
            d["deferred"] = deferred_mask.astype(bool)
        return d

    preds = pd.concat(
        [
            preds_df("val", ds.y_val, p_val, yhat_val, ds.A_val, p_by_a_val or {}, delta_val, deferred_masks["val"]),
            preds_df("test", ds.y_test, p_test, yhat_test, ds.A_test, p_by_a_test or {}, delta_test, deferred_masks["test"]),
        ],
        ignore_index=True,
    )

    yv = ds.y_val.to_numpy(dtype=int)
    yt = ds.y_test.to_numpy(dtype=int)

    val_keep = None if deferred_masks["val"] is None else ~deferred_masks["val"]
    test_keep = None if deferred_masks["test"] is None else ~deferred_masks["test"]

    extra_val_full = build_extra_attrs("val", None)
    extra_test_full = build_extra_attrs("test", None)
    inter_val_full = build_intersectional("val", None)
    inter_test_full = build_intersectional("test", None)

    metrics_cfg = cfg.get("metrics", {}) if isinstance(cfg, dict) else {}
    tail_fracs = metrics_cfg.get("tail_slices")
    if not isinstance(tail_fracs, list) or not tail_fracs:
        tail_fracs = [0.10]
    tail_fracs = [float(x) for x in tail_fracs]
    collapse_cfg = metrics_cfg.get("collapse") if isinstance(metrics_cfg, dict) else None
    collapse_cfg = collapse_cfg if isinstance(collapse_cfg, dict) else {}
    c_f1 = float(collapse_cfg.get("f1_min", 0.10))
    c_recall = float(collapse_cfg.get("recall_min", 0.10))
    c_spec = float(collapse_cfg.get("specificity_min", 0.10))
    # Minimum group size for inclusion in fairness gap computations. Groups
    # below this floor are still reported in per_group but excluded from
    # dp/eopp/eodds/worst-group aggregates (see cft.metrics.fairness).
    min_group_n = int(metrics_cfg.get("min_group_n", 0))

    duration = time.time() - start_time

    def compute_split_metrics(
        y_true_full: np.ndarray,
        preds_full: np.ndarray,
        y_pred_full: np.ndarray,
        groups_full: pd.Series,
        extras_full: Dict[str, pd.Series],
        intersections_full: Dict[str, pd.Series],
        keep_mask: Optional[np.ndarray],
        *,
        decision_threshold: float,
        tail_fracs: List[float],
    ) -> Dict[str, Any]:
        def mask_array(arr: np.ndarray, mask: Optional[np.ndarray]) -> np.ndarray:
            return arr if mask is None else arr[mask]

        def mask_series(series: pd.Series, mask: Optional[np.ndarray]) -> pd.Series:
            return series if mask is None else pd.Series(series.to_numpy()[mask])

        def strip_nested(d: Dict[str, Any]) -> Dict[str, Any]:
            return {k: v for k, v in d.items() if k not in {"per_group", "extra_sensitive"}}

        result: Dict[str, Any] = {}
        n_total = int(len(y_true_full))
        retained = keep_mask
        if retained is None:
            retained = np.ones(n_total, dtype=bool)
        deferred = None if keep_mask is None else ~retained

        result["n_total"] = n_total
        result["n_retained"] = int(retained.sum())
        result["n_deferred"] = int(deferred.sum()) if deferred is not None else 0
        if keep_mask is not None:
            assert deferred is not None
            result["coverage"] = float(np.mean(retained)) if n_total else 0.0
            result["defer_rate"] = 1.0 - float(result["coverage"])

            g: pd.Series = mask_series(groups_full, None).astype(str)
            df_d = pd.DataFrame({"y": y_true_full, "A": g, "deferred": deferred.astype(bool)})
            by_a = df_d.groupby("A")["deferred"].mean()
            if not by_a.empty:
                result["defer_rate_gap"] = float(by_a.max() - by_a.min())
                # Per-group deferral rates (Jones et al. 2021: selective
                # prediction can magnify disparities). Flat keys so they
                # survive summarize.py flattening into results.csv.
                for g_name, rate in by_a.items():
                    safe = re.sub(r"[^0-9A-Za-z]+", "_", str(g_name)).strip("_")
                    result[f"defer_rate_group__{safe}"] = float(rate)
            for yv, key in [(1, "pos"), (0, "neg")]:
                sub = df_d[df_d["y"] == yv]
                if sub.empty:
                    continue
                by_a_sub = sub.groupby("A")["deferred"].mean()
                if not by_a_sub.empty:
                    result[f"defer_rate_{key}_gap"] = float(by_a_sub.max() - by_a_sub.min())

        y_true = mask_array(y_true_full, retained)
        preds = mask_array(preds_full, retained)
        y_pred = mask_array(y_pred_full, retained)
        groups = mask_series(groups_full, retained)
        extras = {k: mask_series(v, retained) for k, v in extras_full.items()}
        intersections = {k: mask_series(v, retained) for k, v in intersections_full.items()}

        if len(y_true) == 0:
            result.setdefault("coverage", float(np.mean(retained)) if n_total else 0.0)
            return result

        result.update(
            utility_metrics(
                y_true,
                preds,
                y_pred,
                decision_threshold=decision_threshold,
                collapse_f1_min=c_f1,
                collapse_recall_min=c_recall,
                collapse_specificity_min=c_spec,
            )
        )
        result.update(
            fairness_metrics(
                y_true,
                preds,
                y_pred,
                groups,
                extra_attrs=extras,
                intersectional_attrs=intersections,
                min_group_n=min_group_n,
            )
        )

        for q in tail_fracs:
            q = float(q)
            if not (0.0 < q <= 1.0):
                continue
            n = int(len(preds))
            k = int(np.ceil(q * n))
            k = max(1, min(k, n))
            idx = np.argsort(-preds)[:k]
            prefix = f"tail_top_{int(round(q * 100.0))}pct_"
            result[prefix + "n"] = int(k)
            try:
                um = utility_metrics(
                    y_true[idx],
                    preds[idx],
                    y_pred[idx],
                    decision_threshold=decision_threshold,
                    collapse_f1_min=c_f1,
                    collapse_recall_min=c_recall,
                    collapse_specificity_min=c_spec,
                )
                fm = fairness_metrics(y_true[idx], preds[idx], y_pred[idx], mask_series(groups, None).iloc[idx], min_group_n=min_group_n)
                for k2, v2 in strip_nested({**um, **fm}).items():
                    result[prefix + k2] = v2
            except Exception:
                continue

        if deferred is not None and int(deferred.sum()) > 0:
            y_d = mask_array(y_true_full, deferred)
            p_d = mask_array(preds_full, deferred)
            yhat_d = mask_array(y_pred_full, deferred)
            A_d = mask_series(groups_full, deferred)
            try:
                um_d = utility_metrics(
                    y_d,
                    p_d,
                    yhat_d,
                    decision_threshold=decision_threshold,
                    collapse_f1_min=c_f1,
                    collapse_recall_min=c_recall,
                    collapse_specificity_min=c_spec,
                )
                fm_d = fairness_metrics(y_d, p_d, yhat_d, A_d, min_group_n=min_group_n)
                for k2, v2 in strip_nested({**um_d, **fm_d}).items():
                    result[f"deferred_{k2}"] = v2
            except Exception:
                pass

        return result

    metrics = {
        "model_selection":_base.model_selection or {},
        "selected_model_params":(_base.model_selection or {}).get('selected_params',cfg['model'].get('params',{})),
        "analysis_provenance": {"origin":"executed", "recorded_by":"cft.runtime.run",
            "model_fit":"training", "preprocessing_fit":"training",
            "threshold_selection":"configured" if cfg['threshold'].get('strategy')=='fixed' else "validation",
            "calibration_fit":"validation" if str(cfg['model'].get('calibration','none')).lower() in ('sigmoid','isotonic') else None,
            "evaluation":"test", "n_train":len(ds.y_train)},
        "run_id": run_id,
        "dataset": dataset_label,
        "dataset_base": dataset_name,
        "dataset_variant": dataset_variant,
        "model": str(cfg["model"].get("name")),
        "method": method,
        "method_family": method_family_fn(method),
        "seed": seed,
        "include_sensitive": include_sensitive,
        "mitigation_requires_A": _mitigation_requires_a(method, method_params),
        "deploy_requires_A": _deploy_requires_a(method, method_params, include_sensitive=include_sensitive),
        "threshold": float(thr),
        "duration_seconds": float(duration),
        "method_params": method_params,
        "val": compute_split_metrics(
            yv,
            p_val,
            yhat_val,
            ds.A_val,
            extra_val_full,
            inter_val_full,
            val_keep,
            decision_threshold=float(thr),
            tail_fracs=tail_fracs,
        ),
        "test": compute_split_metrics(
            yt,
            p_test,
            yhat_test,
            ds.A_test,
            extra_test_full,
            inter_test_full,
            test_keep,
            decision_threshold=float(thr),
            tail_fracs=tail_fracs,
        ),
    }

    for key, value in method_params.items():
        metrics.setdefault("test", {})[f"method_{key}"] = value

    if delta_test is not None:
        metrics["test"]["cf_sensitivity_mean"] = float(np.mean(delta_test))
        metrics["test"]["cf_sensitivity_median"] = float(np.median(delta_test))
    if delta_val is not None:
        metrics["val"]["cf_sensitivity_mean"] = float(np.mean(delta_val))
        metrics["val"]["cf_sensitivity_median"] = float(np.median(delta_val))

    if _base.probe_metrics is None:
        probe_bundle = build_preprocessor(ds.X_train)
        probe_bundle.transformer.fit(ds.X_train)
        X_probe = transform(probe_bundle, ds.X_train)
        _base.probe_metrics = predict_A_from_X_probe(X_probe, ds.A_train, seed=seed)
    metrics.update(_base.probe_metrics)

    log.info(
        "run_complete",
        dataset=dataset_name,
        model=metrics["model"],
        method=method,
        duration_s=round(duration, 3),
    )
    return metrics, preds


def cmd_run(
    config_path: str,
    method: str,
    *,
    methods_set: set[str],
    normalize_method_config_fn: Callable[[str, Dict[str, Any]], Tuple[str, Dict[str, Any]]],
    method_family_fn: Callable[[str], str],
) -> None:
    cfg = load_config(config_path).raw
    method, _ = normalize_method_config_fn(str(method), {})
    if method not in methods_set:
        raise ValueError(f"Unknown method: {method}. Expected one of: {sorted(methods_set)}")

    metrics, preds = _run_one(
        cfg,
        method,
        normalize_method_config_fn=normalize_method_config_fn,
        method_family_fn=method_family_fn,
    )
    run_id = metrics["run_id"]
    runs_dir = Path(cfg["outputs"]["runs_dir"]) / run_id
    ensure_dir(runs_dir)

    cfg_to_write = json.loads(json.dumps(cfg))
    cfg_to_write.pop("_benchmark", None)  # internal planner metadata
    cfg_to_write["method"] = {
        "name": method,
        "params": metrics.get("method_params", {}),
    }
    write_json(runs_dir / "config.json", cfg_to_write)
    # Stable, timestamp-free fingerprint of the input config so that
    # --skip-existing can match a completed run to a planned one. Prefer the
    # value stamped by the benchmark planner (guarantees an exact match);
    # fall back to computing it for standalone `cft run` invocations.
    try:
        from .benchmark import _config_fingerprint as _fp

        stamped = cfg.get("_benchmark", {}) if isinstance(cfg.get("_benchmark"), dict) else {}
        fp = stamped.get("config_fingerprint")
        if not fp:
            raw_method = cfg.get("method", {})
            explicit_params = raw_method.get("params", {}) if isinstance(raw_method, dict) else {}
            fp_cfg = json.loads(json.dumps(cfg))
            fp_cfg["method"] = {"name": method, "params": explicit_params}
            fp = _fp(fp_cfg, method)
        metrics["config_fingerprint"] = fp
    except Exception:
        pass
    write_json(runs_dir / "metrics.json", metrics)
    write_parquet(runs_dir / "preds.parquet", preds)

    row = {
        "run_id": run_id,
        "dataset": metrics["dataset"],
        "dataset_base": metrics.get("dataset_base"),
        "dataset_variant": metrics.get("dataset_variant"),
        "model": metrics["model"],
        "method": metrics["method"],
        "method_family": metrics.get("method_family"),
        "seed": metrics["seed"],
        "include_sensitive": metrics["include_sensitive"],
        "threshold": metrics["threshold"],
        "duration_seconds": metrics.get("duration_seconds"),
    }
    for k, v in metrics["test"].items():
        if k in {"per_group", "extra_sensitive"}:
            continue
        row[f"test_{k}"] = v
    append_results_csv(cfg["outputs"]["results_csv"], row)
