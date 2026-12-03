from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.metrics import confusion_matrix


def expected_calibration_error(y: np.ndarray, p: np.ndarray, *, bins: int = 10) -> float:
    y = np.asarray(y, dtype=float)
    p = np.clip(np.asarray(p, dtype=float), 0.0, 1.0)
    edges = np.linspace(0.0, 1.0, bins + 1)
    total = len(y)
    if total == 0:
        return 0.0
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (p >= lo) & (p < hi)
        if not np.any(mask):
            continue
        bin_acc = float(y[mask].mean())
        bin_conf = float(p[mask].mean())
        ece += (mask.sum() / total) * abs(bin_acc - bin_conf)
    return float(ece)


DCA_DEFAULT_THRESHOLDS: list[float] = sorted(set(
    list(np.round(np.arange(0.01, 0.11, 0.01), 4))
    + list(np.round(np.arange(0.10, 0.55, 0.05), 4))
))
"""Standard DCA threshold range: dense at low pt (0.01–0.10 by 0.01),
then wider (0.10–0.50 by 0.05). Covers the clinical range where
number-willing-to-treat/miss ratios are < 1:1."""


def net_benefit_curve(
    y: np.ndarray,
    p: np.ndarray,
    *,
    thresholds: list[float] | None = None,
) -> dict[str, list[float]]:
    """Decision Curve Analysis across a range of threshold probabilities.

    Returns a dict with keys 'threshold', 'net_benefit', 'treat_all',
    'treat_none' (always 0). Each value is a list parallel to thresholds.

    Uses the standard formula: NB(pt) = TP/N - FP/N * pt/(1-pt), where
    TP and FP are computed by thresholding the model scores at pt.
    """
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)
    if thresholds is None:
        thresholds = DCA_DEFAULT_THRESHOLDS
    n = len(y)
    prev = float(y.mean()) if n > 0 else 0.0

    nb_list: list[float] = []
    ta_list: list[float] = []
    for pt in thresholds:
        if not (0.0 < pt < 1.0) or n == 0:
            nb_list.append(float("nan"))
            ta_list.append(float("nan"))
            continue
        yhat_at_pt = (p >= pt).astype(int)
        tp = int(((yhat_at_pt == 1) & (y == 1)).sum())
        fp = int(((yhat_at_pt == 1) & (y == 0)).sum())
        harm = pt / (1.0 - pt)
        nb_list.append(float(tp / n - (fp / n) * harm))
        ta_list.append(float(prev - (1.0 - prev) * harm))

    return {
        "threshold": list(thresholds),
        "net_benefit": nb_list,
        "treat_all": ta_list,
        "treat_none": [0.0] * len(thresholds),
    }


def net_benefit(y: np.ndarray, yhat: np.ndarray, *, threshold: float) -> float:
    """Decision Curve Analysis net benefit at a given threshold probability.

    Uses the standard definition:
      NB = TP/N - FP/N * (pt / (1-pt))
    where pt is the threshold probability.
    """

    y = np.asarray(y, dtype=int)
    yhat = np.asarray(yhat, dtype=int)
    n = int(len(y))
    if n == 0:
        return 0.0
    pt = float(threshold)
    if not (0.0 < pt < 1.0):
        return float("nan")
    tp = int(((yhat == 1) & (y == 1)).sum())
    fp = int(((yhat == 1) & (y == 0)).sum())
    harm = pt / (1.0 - pt)
    return float(tp / n - (fp / n) * harm)


def utility_metrics(
    y: np.ndarray,
    p: np.ndarray,
    yhat: np.ndarray,
    *,
    decision_threshold: Optional[float] = None,
    collapse_f1_min: float = 0.10,
    collapse_recall_min: float = 0.10,
    collapse_specificity_min: float = 0.10,
) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    # Some metrics can fail if only one class present; guard but never silently skip.
    try:
        out["auroc"] = float(roc_auc_score(y, p))
    except Exception as e:
        raise RuntimeError(f"AUROC failed: {e}")
    try:
        out["auprc"] = float(average_precision_score(y, p))
    except Exception as e:
        raise RuntimeError(f"AUPRC failed: {e}")

    out["accuracy"] = float(accuracy_score(y, yhat))
    out["balanced_accuracy"] = float(balanced_accuracy_score(y, yhat))
    out["brier"] = float(brier_score_loss(y, p))
    out["ece_10"] = expected_calibration_error(y, p, bins=10)
    out["precision"] = float(precision_score(y, yhat, zero_division=0))
    out["recall"] = float(recall_score(y, yhat, zero_division=0))
    out["f1"] = float(f1_score(y, yhat, zero_division=0))
    try:
        tn, fp, fn, tp = confusion_matrix(y, yhat, labels=[0, 1]).ravel()
    except ValueError:
        tn = fp = fn = tp = 0
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    npv = float(tn / (tn + fn)) if (tn + fn) > 0 else 0.0
    out["specificity"] = specificity
    out["npv"] = npv

    pos_rate = float((np.asarray(yhat, dtype=int) == 1).mean()) if len(yhat) else 0.0
    out["pos_rate"] = pos_rate

    # Fairness-by-collapse flags (heuristics).
    out["collapse_all_negative"] = bool(pos_rate == 0.0)
    out["collapse_all_positive"] = bool(pos_rate == 1.0)
    out["collapse_low_f1"] = bool(out["f1"] < float(collapse_f1_min))
    out["collapse_low_recall"] = bool(out["recall"] < float(collapse_recall_min))
    out["collapse_low_specificity"] = bool(out["specificity"] < float(collapse_specificity_min))
    out["collapsed"] = bool(
        out["collapse_all_negative"]
        or out["collapse_all_positive"]
        or out["collapse_low_f1"]
        or out["collapse_low_recall"]
        or out["collapse_low_specificity"]
    )

    if decision_threshold is not None:
        out["net_benefit"] = net_benefit(y, yhat, threshold=float(decision_threshold))
        # Treat-all comparator is useful for DCA narratives.
        prev = float(np.mean(np.asarray(y, dtype=int) == 1)) if len(y) else 0.0
        pt = float(decision_threshold)
        out["net_benefit_treat_all"] = (
            float("nan") if not (0.0 < pt < 1.0) else float(prev - (1.0 - prev) * (pt / (1.0 - pt)))
        )
    return out
