from __future__ import annotations

from typing import Any, Dict, List, Optional
from functools import lru_cache

import numpy as np
import pandas as pd

from cft.metrics.utility import expected_calibration_error


def _rate(numer: int, denom: int) -> float:
    """Return numer/denom, or NaN when the rate is undefined (denom == 0).

    Returning NaN (rather than 0.0) prevents degenerate groups -- e.g. a tiny
    intersectional cell with no positive labels -- from injecting an
    artificial 0.0 TPR/FPR into gap computations and inflating fairness gaps
    to ~1.0. Undefined rates are excluded from gaps via nan-aware reduction.
    """
    return float(numer / denom) if denom > 0 else float("nan")


def _gap(values: List[float], ns: List[int], min_group_n: int) -> float:
    """Max-min gap over groups with n >= min_group_n and a defined rate.

    Returns NaN when fewer than two groups meet the size floor, because a
    gap between fewer than two groups is undefined (not zero).
    """
    eligible = [v for v, n in zip(values, ns) if n >= min_group_n and np.isfinite(v)]
    if len(eligible) >= 2:
        return float(max(eligible) - min(eligible))
    # Fewer than 2 eligible groups: gap is undefined, not 0.
    return float("nan")


def _calibration_slope_intercept(y: np.ndarray, p: np.ndarray) -> tuple[float, float]:
    """Memoize identical outcome/score diagnostics across decision-only methods.

    Decisions do not enter this diagnostic. Keys contain the complete vectors,
    so changed outcomes, scores, ordering or retained sets cannot reuse a fit.
    The bounded, process-local cache changes no fitted model or intervention.
    """
    return _calibration_fit_cached(np.asarray(y,dtype=np.float64).tobytes(),
                                   np.asarray(p,dtype=np.float64).tobytes())


@lru_cache(maxsize=256)
def _calibration_fit_cached(y_bytes: bytes, p_bytes: bytes) -> tuple[float, float]:
    """Logistic recalibration (Cox 1958): fit y ~ a + b * logit(p).

    Slope b < 1 indicates overfitted/extreme scores, b > 1 underfitted;
    intercept a != 0 indicates systematic over/under-estimation. These are
    far more informative than binned ECE in small groups (Van Calster et
    al. 2019). Returns (nan, nan) when undefined (single-class or tiny).
    """
    y, p = np.frombuffer(y_bytes,dtype=np.float64), np.frombuffer(p_bytes,dtype=np.float64)
    if len(y) < 10 or len(np.unique(y)) < 2:
        return float("nan"), float("nan")
    eps = 1e-6
    z = np.log(np.clip(p, eps, 1 - eps) / np.clip(1 - p, eps, 1 - eps))
    if float(np.std(z)) < 1e-9:
        return float("nan"), float("nan")
    try:
        from sklearn.linear_model import LogisticRegression

        lr = LogisticRegression(C=1e6, max_iter=1000)
        lr.fit(z.reshape(-1, 1), y)
        return float(lr.coef_[0][0]), float(lr.intercept_[0])
    except Exception:
        return float("nan"), float("nan")


def group_confusion(y: np.ndarray, yhat: np.ndarray) -> Dict[str, int]:
    tp = int(((yhat == 1) & (y == 1)).sum())
    tn = int(((yhat == 0) & (y == 0)).sum())
    fp = int(((yhat == 1) & (y == 0)).sum())
    fn = int(((yhat == 0) & (y == 1)).sum())
    return {"tp": tp, "tn": tn, "fp": fp, "fn": fn}


def _group_metrics(
    y: np.ndarray,
    p: np.ndarray,
    yhat: np.ndarray,
    A: pd.Series,
    *,
    min_group_n: int = 0,
) -> Dict[str, Any]:
    df = pd.DataFrame({"y": y, "p": p, "yhat": yhat, "A": A.astype(str)})
    groups = sorted(df["A"].unique().tolist())

    per_group: Dict[str, Any] = {}
    ns: List[int] = []
    pos_rates: List[float] = []
    tprs: List[float] = []
    fprs: List[float] = []
    accs: List[float] = []
    precisions: List[float] = []
    tnrs: List[float] = []

    for g in groups:
        d = df[df["A"] == g]
        y_g = np.asarray(d["y"], dtype=int)
        yhat_g = np.asarray(d["yhat"], dtype=int)
        probs = np.asarray(d["p"], dtype=float)
        cm = group_confusion(y_g, yhat_g)
        n_g = int(len(d))
        pos_rate = float((yhat_g == 1).mean()) if n_g else float("nan")
        tpr = _rate(cm["tp"], cm["tp"] + cm["fn"])
        fpr = _rate(cm["fp"], cm["fp"] + cm["tn"])
        acc = float((yhat_g == y_g).mean()) if n_g else float("nan")
        precision = _rate(cm["tp"], cm["tp"] + cm["fp"])
        tnr = _rate(cm["tn"], cm["tn"] + cm["fp"])
        brier = float(np.mean((probs - y_g) ** 2)) if n_g else float("nan")
        ece = expected_calibration_error(y_g, probs, bins=10) if n_g else float("nan")
        calib_slope, calib_intercept = _calibration_slope_intercept(y_g, probs)

        per_group[g] = {
            "n": n_g,
            "pos_rate": pos_rate,
            "tpr": tpr,
            "fpr": fpr,
            "accuracy": acc,
            "precision": precision,
            "tnr": tnr,
            "brier": brier,
            "ece": ece,
            "calib_slope": calib_slope,
            "calib_intercept": calib_intercept,
            "included_in_gaps": bool(n_g >= min_group_n),
        }
        ns.append(n_g)
        pos_rates.append(pos_rate)
        tprs.append(tpr)
        fprs.append(fpr)
        accs.append(acc)
        precisions.append(precision)
        tnrs.append(tnr)

    dp_gap = _gap(pos_rates, ns, min_group_n)
    eopp_gap = _gap(tprs, ns, min_group_n)
    fpr_gap = _gap(fprs, ns, min_group_n)
    if np.isfinite(eopp_gap) or np.isfinite(fpr_gap):
        eodds_gap = float(np.nanmax([eopp_gap, fpr_gap]))
    else:
        eodds_gap = float("nan")
    eligible_accs = [a for a, n in zip(accs, ns) if n >= min_group_n and np.isfinite(a)]
    worst_group_acc = float(min(eligible_accs)) if eligible_accs else float("nan")
    precision_gap = _gap(precisions, ns, min_group_n)
    recall_gap = eopp_gap
    specificity_gap = _gap(tnrs, ns, min_group_n)
    n_excluded = int(sum(1 for n in ns if n < min_group_n))

    # Group-calibration summaries over included groups (sufficiency side of
    # the fairness ledger; every method should be judged on these alongside
    # the rate-parity gaps -- see impossibility results).
    def _included(key: str) -> List[float]:
        return [
            float(per_group[g][key])
            for g, n in zip(groups, ns)
            if n >= min_group_n and np.isfinite(per_group[g].get(key, float("nan")))
        ]

    eces = _included("ece")
    briers = _included("brier")
    slopes = _included("calib_slope")
    worst_group_ece = float(max(eces)) if eces else float("nan")
    worst_group_brier = float(max(briers)) if briers else float("nan")
    group_ece_gap = float(max(eces) - min(eces)) if len(eces) >= 2 else float("nan")
    worst_calib_slope_dev = float(max(abs(b - 1.0) for b in slopes)) if slopes else float("nan")

    return {
        "dp_gap": dp_gap,
        "eopp_gap": eopp_gap,
        "eodds_gap": eodds_gap,
        "worst_group_accuracy": worst_group_acc,
        "precision_gap": precision_gap,
        "recall_gap": recall_gap,
        "specificity_gap": specificity_gap,
        "worst_group_ece": worst_group_ece,
        "worst_group_brier": worst_group_brier,
        "group_ece_gap": group_ece_gap,
        "worst_calib_slope_dev": worst_calib_slope_dev,
        "n_groups": int(len(groups)),
        "n_groups_excluded": n_excluded,
        "min_group_n": int(min_group_n),
        "per_group": per_group,
    }


def fairness_metrics(
    y: np.ndarray,
    p: np.ndarray,
    yhat: np.ndarray,
    A: pd.Series,
    *,
    extra_attrs: Optional[Dict[str, pd.Series]] = None,
    intersectional_attrs: Optional[Dict[str, pd.Series]] = None,
    min_group_n: int = 0,
) -> Dict[str, Any]:
    metrics = _group_metrics(y, p, yhat, A, min_group_n=min_group_n)
    extras_out: Dict[str, Any] = {}
    if extra_attrs:
        for name, series in extra_attrs.items():
            extras_out[name] = _group_metrics(y, p, yhat, series, min_group_n=min_group_n)
    if intersectional_attrs:
        for name, series in intersectional_attrs.items():
            extras_out[name] = _group_metrics(y, p, yhat, series, min_group_n=min_group_n)
    if extras_out:
        metrics["extra_sensitive"] = extras_out
    return metrics
