from __future__ import annotations

"""AIF360-based post-processing and reweighting wrappers.

All imports of `aif360` are local and optional. If the package is not
available, the caller should catch ImportError and skip the method.

These helpers are intentionally lean and only support the binary-label
classification setting used in this repository.
"""

import contextlib
import importlib
import importlib.util
import logging
import os
import sys
import types
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


@contextlib.contextmanager
def _suppress_tensorflow_import_warnings():
    """Temporarily raise the root logger threshold to silence TF warnings."""

    root_logger = logging.getLogger()
    previous_level = root_logger.level
    try:
        root_logger.setLevel(logging.ERROR)
        yield
    finally:  # pragma: no cover - best-effort restoration
        root_logger.setLevel(previous_level)


def _import_aif360() -> Tuple[Any, Any, Any, Any]:
    """Import aif360 components lazily.

    Returns (BinaryLabelDataset, EqualizedOddsPostprocessing,
    CalibratedEqOddsPostprocessing, RejectOptionClassification).
    """

    try:
        with _maybe_stub_infairness():
            with _suppress_tensorflow_import_warnings():
                datasets_mod = importlib.import_module("aif360.datasets")
                eq_mod = importlib.import_module("aif360.algorithms.postprocessing.eq_odds_postprocessing")
                calib_mod = importlib.import_module("aif360.algorithms.postprocessing.calibrated_eq_odds_postprocessing")
                roc_mod = importlib.import_module("aif360.algorithms.postprocessing.reject_option_classification")
    except Exception as exc:  # pragma: no cover - optional dependency
        raise ImportError("aif360 is required for aif360_* methods") from exc
    BinaryLabelDataset = getattr(datasets_mod, "BinaryLabelDataset")
    EqualizedOddsPostprocessing = getattr(eq_mod, "EqOddsPostprocessing")
    CalibratedEqOddsPostprocessing = getattr(calib_mod, "CalibratedEqOddsPostprocessing")
    RejectOptionClassification = getattr(roc_mod, "RejectOptionClassification")
    return (
        BinaryLabelDataset,
        EqualizedOddsPostprocessing,
        CalibratedEqOddsPostprocessing,
        RejectOptionClassification,
    )


def _build_sensitive_mapping(*series: pd.Series) -> Dict[str, int]:
    mapping: Dict[str, int] = {}
    for s in series:
        values = s.astype(str).fillna("__nan__").to_numpy()
        for value in values:
            if value not in mapping:
                mapping[value] = len(mapping)
    return mapping


def _encode_sensitive(series: pd.Series, mapping: Dict[str, int]) -> np.ndarray:
    values = series.astype(str).fillna("__nan__")
    encoded = values.map(mapping)  # type: ignore[arg-type]
    if encoded.isnull().any():
        missing_vals = sorted(values[encoded.isnull()].unique().tolist())
        raise ValueError(f"Sensitive values missing from mapping: {missing_vals}")
    return encoded.to_numpy(dtype=float)


def _build_bld_dataframe(y: pd.Series, encoded_A: np.ndarray, sensitive_name: str) -> pd.DataFrame:
    length = len(y)
    return pd.DataFrame(
        {
            "__dummy_feature": np.zeros(length, dtype=float),
            sensitive_name: encoded_A,
            "label": y.to_numpy(dtype=int),
        }
    )


def _to_bld(
    BinaryLabelDataset: Any,
    y: pd.Series,
    encoded_A: np.ndarray,
    sensitive_name: str,
) -> Any:
    """Convert split to an AIF360 BinaryLabelDataset.

    We include the sensitive column as both a feature and a protected
    attribute. This is fine since the post-processors use labels + protected
    attributes and optionally scores, not the raw features directly.
    """

    df = _build_bld_dataframe(y, encoded_A, sensitive_name)
    return BinaryLabelDataset(
        favorable_label=1,
        unfavorable_label=0,
        df=df,
        label_names=["label"],
        protected_attribute_names=[sensitive_name],
    )


def _unpriv_priv_groups(
    A: pd.Series,
    sensitive_name: str,
    mapping: Dict[str, int],
) -> Tuple[List[Dict[str, int]], List[Dict[str, int]]]:
    """Heuristic unprivileged/privileged group split.

    AIF360 requires a binary (priv, unpriv) partition. For datasets with more
    than two groups we assign the most frequent category as privileged and all
    others as unprivileged. This is only used for reweighing, which is a
    training-time comparator and not a core guardrail.
    """

    values, counts = np.unique(A.astype(str).to_numpy(), return_counts=True)
    if values.size == 0:
        raise ValueError("Empty sensitive series")
    # Privileged = most frequent value; unprivileged = all others.
    priv = str(values[np.argmax(counts)])
    unpriv = [v for v in values if str(v) != priv]
    if not unpriv:
        # Degenerate single-group case: treat everyone as privileged.
        unpriv = [priv]
    unprivileged_groups = [{sensitive_name: mapping[v]} for v in unpriv]
    privileged_groups = [{sensitive_name: mapping[priv]}]
    return unprivileged_groups, privileged_groups


def aif360_equalized_odds(
    X_val: pd.DataFrame,
    y_val: pd.Series,
    A_val: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    A_test: pd.Series,
    p_val: np.ndarray,
    p_test: np.ndarray,
    sensitive_name: str,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Apply AIF360 Equalized Odds Postprocessing.

    Returns adjusted hard predictions (val, test) as integer arrays. The
    underlying scores remain unchanged in this wrapper.
    """

    (
        BinaryLabelDataset,
        EqualizedOddsPostprocessing,
        CalibratedEqOddsPostprocessing,
        RejectOptionClassification,
    ) = _import_aif360()

    mapping = _build_sensitive_mapping(A_val, A_test)
    A_val_encoded = _encode_sensitive(A_val, mapping)
    A_test_encoded = _encode_sensitive(A_test, mapping)

    # Build datasets.
    ds_true_val = _to_bld(BinaryLabelDataset, y_val, A_val_encoded, sensitive_name)
    ds_pred_val = ds_true_val.copy(deepcopy=True)
    ds_pred_val.labels = (p_val >= 0.5).astype(int).reshape(-1, 1)
    ds_pred_val.scores = p_val.reshape(-1, 1)

    unpriv_groups, priv_groups = _unpriv_priv_groups(A_val, sensitive_name, mapping)
    eo = EqualizedOddsPostprocessing(
        unprivileged_groups=unpriv_groups,
        privileged_groups=priv_groups,
        seed=seed,
    )
    eo = eo.fit(ds_true_val, ds_pred_val)

    # Apply to val/test predictions.
    out_val = eo.predict(ds_pred_val)
    # For test, re-create prediction dataset with test scores.
    ds_true_test = _to_bld(BinaryLabelDataset, y_test, A_test_encoded, sensitive_name)
    # Use baseline scores but ignore y in post-processing step.
    ds_pred_test = ds_true_test.copy(deepcopy=True)
    ds_pred_test.labels = (p_test >= 0.5).astype(int).reshape(-1, 1)
    ds_pred_test.scores = p_test.reshape(-1, 1)
    out_test = eo.predict(ds_pred_test)

    yhat_val = out_val.labels.astype(int).ravel()
    yhat_test = out_test.labels.astype(int).ravel()
    return yhat_val, yhat_test


def aif360_calibrated_eq_odds(
    X_val: pd.DataFrame,
    y_val: pd.Series,
    A_val: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    A_test: pd.Series,
    p_val: np.ndarray,
    p_test: np.ndarray,
    sensitive_name: str,
    seed: int,
    *,
    cost_constraint: str = "fpr",
    threshold: float = 0.5,
) -> Tuple[np.ndarray, np.ndarray]:
    """Apply Calibrated Equalized Odds Postprocessing from AIF360."""

    (
        BinaryLabelDataset,
        EqualizedOddsPostprocessing,
        CalibratedEqOddsPostprocessing,
        RejectOptionClassification,
    ) = _import_aif360()

    mapping = _build_sensitive_mapping(A_val, A_test)
    A_val_encoded = _encode_sensitive(A_val, mapping)
    A_test_encoded = _encode_sensitive(A_test, mapping)

    ds_true_val = _to_bld(BinaryLabelDataset, y_val, A_val_encoded, sensitive_name)
    ds_pred_val = ds_true_val.copy(deepcopy=True)
    ds_pred_val.labels = (p_val >= 0.5).astype(int).reshape(-1, 1)
    ds_pred_val.scores = p_val.reshape(-1, 1)

    unpriv_groups, priv_groups = _unpriv_priv_groups(A_val, sensitive_name, mapping)
    ceo = CalibratedEqOddsPostprocessing(
        unprivileged_groups=unpriv_groups,
        privileged_groups=priv_groups,
        cost_constraint=cost_constraint,
        seed=seed,
    )
    ceo = ceo.fit(ds_true_val, ds_pred_val)

    out_val = ceo.predict(ds_pred_val, threshold=threshold)

    ds_true_test = _to_bld(BinaryLabelDataset, y_test, A_test_encoded, sensitive_name)
    ds_pred_test = ds_true_test.copy(deepcopy=True)
    ds_pred_test.labels = (p_test >= 0.5).astype(int).reshape(-1, 1)
    ds_pred_test.scores = p_test.reshape(-1, 1)
    out_test = ceo.predict(ds_pred_test, threshold=threshold)

    yhat_val = out_val.labels.astype(int).ravel()
    yhat_test = out_test.labels.astype(int).ravel()
    return yhat_val, yhat_test


def aif360_reject_option(
    X_val: pd.DataFrame,
    y_val: pd.Series,
    A_val: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    A_test: pd.Series,
    p_val: np.ndarray,
    p_test: np.ndarray,
    sensitive_name: str,
    *,
    metric_name: str = "Statistical parity difference",
    metric_lb: float = -0.05,
    metric_ub: float = 0.05,
    low_class_thresh: float = 0.01,
    high_class_thresh: float = 0.99,
    num_class_thresh: int = 100,
    num_roc_margin: int = 50,
) -> Tuple[np.ndarray, np.ndarray]:
    """Apply Reject Option Classification from AIF360.

    This returns adjusted hard predictions (val, test). Parameters mirror
    the AIF360 RejectOptionClassification API to support tuning.
    """

    (
        BinaryLabelDataset,
        EqualizedOddsPostprocessing,
        CalibratedEqOddsPostprocessing,
        RejectOptionClassification,
    ) = _import_aif360()

    mapping = _build_sensitive_mapping(A_val, A_test)
    A_val_encoded = _encode_sensitive(A_val, mapping)
    A_test_encoded = _encode_sensitive(A_test, mapping)

    ds_true_val = _to_bld(BinaryLabelDataset, y_val, A_val_encoded, sensitive_name)
    ds_pred_val = ds_true_val.copy(deepcopy=True)
    ds_pred_val.labels = (p_val >= 0.5).astype(int).reshape(-1, 1)
    ds_pred_val.scores = p_val.reshape(-1, 1)

    unpriv_groups, priv_groups = _unpriv_priv_groups(A_val, sensitive_name, mapping)
    roc = RejectOptionClassification(
        unprivileged_groups=unpriv_groups,
        privileged_groups=priv_groups,
        low_class_thresh=low_class_thresh,
        high_class_thresh=high_class_thresh,
        num_class_thresh=num_class_thresh,
        num_ROC_margin=num_roc_margin,
        metric_name=metric_name,
        metric_lb=metric_lb,
        metric_ub=metric_ub,
    )
    roc = roc.fit(ds_true_val, ds_pred_val)
    out_val = roc.predict(ds_pred_val)

    ds_true_test = _to_bld(BinaryLabelDataset, y_test, A_test_encoded, sensitive_name)
    ds_pred_test = ds_true_test.copy(deepcopy=True)
    ds_pred_test.labels = (p_test >= 0.5).astype(int).reshape(-1, 1)
    ds_pred_test.scores = p_test.reshape(-1, 1)
    out_test = roc.predict(ds_pred_test)

    yhat_val = out_val.labels.astype(int).ravel()
    yhat_test = out_test.labels.astype(int).ravel()
    return yhat_val, yhat_test


def aif360_reweighing_weights(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    A_train: pd.Series,
    sensitive_name: str,
) -> np.ndarray:
    """Compute training-time weights via AIF360 Reweighing.

    This is a training-time comparator, not an inference-time guardrail. It
    assumes a binary (privileged, unprivileged) setting and uses a heuristic
    split when more than two groups are present.
    """

    try:
        with _maybe_stub_infairness():
            with _suppress_tensorflow_import_warnings():
                datasets_mod = importlib.import_module("aif360.datasets")
                preproc_mod = importlib.import_module("aif360.algorithms.preprocessing.reweighing")
    except Exception as exc:  # pragma: no cover - optional dependency
        raise ImportError("aif360 is required for aif360_reweighing") from exc
    BinaryLabelDataset = getattr(datasets_mod, "BinaryLabelDataset")
    Reweighing = getattr(preproc_mod, "Reweighing")

    mapping = _build_sensitive_mapping(A_train)
    encoded_A = _encode_sensitive(A_train, mapping)
    unpriv_groups, priv_groups = _unpriv_priv_groups(A_train, sensitive_name, mapping)
    df = _build_bld_dataframe(y_train, encoded_A, sensitive_name)
    dataset = BinaryLabelDataset(
        favorable_label=1,
        unfavorable_label=0,
        df=df,
        label_names=["label"],
        protected_attribute_names=[sensitive_name],
    )

    rw = Reweighing(unprivileged_groups=unpriv_groups, privileged_groups=priv_groups)
    dataset_rw = rw.fit_transform(dataset)
    weights = np.asarray(dataset_rw.instance_weights, dtype=float).ravel()
    # Replace NaN/inf weights (can occur if a group-label combo is absent) with 1.0.
    weights = np.nan_to_num(weights, nan=1.0, posinf=1.0, neginf=1.0)
    return weights
def _maybe_stub_infairness() -> contextlib.AbstractContextManager[bool]:
    """Provide a stub inFairness module so optional deps don't crash imports."""

    class _Stub(contextlib.AbstractContextManager):
        def __init__(self) -> None:
            self.active = False

        def __enter__(self) -> bool:
            if os.environ.get("FAIR_INFERENCE_CF_USE_INFAIRNESS", "0") == "1":
                return False
            if "inFairness" in sys.modules:
                return False
            spec = importlib.util.find_spec("inFairness")
            if spec is None:
                return False
            stub_pkg = types.ModuleType("inFairness")
            stub_pkg.__path__ = []  # type: ignore[attr-defined]

            def _missing_attr(name: str) -> Any:  # pragma: no cover - defensive
                raise ImportError("inFairness stub: attribute unavailable")

            stub_pkg.__getattr__ = _missing_attr  # type: ignore[attr-defined]
            sys.modules["inFairness"] = stub_pkg
            self.active = True
            return True

        def __exit__(self, exc_type, exc, tb) -> None:
            if self.active:
                sys.modules.pop("inFairness", None)
            self.active = False

    return _Stub()
