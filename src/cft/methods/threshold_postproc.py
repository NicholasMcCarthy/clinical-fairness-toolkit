from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class GroupThresholds:
    thresholds: Dict[str, float]


GRID = np.linspace(0.01, 0.99, 99)


def _safe_rate(num: float, denom: float) -> float:
    if denom <= 0:
        return 0.0
    return float(num / denom)


def _group_confusion(scores: np.ndarray, labels: np.ndarray, threshold: float) -> Dict[str, float]:
    yhat = (scores >= threshold).astype(int)
    positives = labels == 1
    negatives = labels == 0
    tp = int(((yhat == 1) & positives).sum())
    fn = int(((yhat == 0) & positives).sum())
    fp = int(((yhat == 1) & negatives).sum())
    tn = int(((yhat == 0) & negatives).sum())
    return {"tp": tp, "fn": fn, "fp": fp, "tn": tn}


def _compute_group_rates(
    p: np.ndarray,
    y: np.ndarray,
    A: pd.Series,
    *,
    threshold: float = 0.5,
) -> Dict[str, Dict[str, float]]:
    df = pd.DataFrame({"p": p, "y": y.astype(int), "A": A.astype(str)})
    stats: Dict[str, Dict[str, float]] = {}
    for group, chunk in df.groupby("A"):
        group_key: str = str(group)
        scores = np.asarray(chunk["p"].to_numpy(), dtype=float)
        labels = np.asarray(chunk["y"].to_numpy(), dtype=int)
        conf = _group_confusion(scores, labels, threshold)
        tp = conf["tp"]
        fn = conf["fn"]
        fp = conf["fp"]
        tn = conf["tn"]
        tpr = _safe_rate(tp, tp + fn)
        fpr = _safe_rate(fp, fp + tn)
        tnr = _safe_rate(tn, tn + fp)
        ppv = _safe_rate(tp, tp + fp)
        npv = _safe_rate(tn, tn + fn)
        pos_rate = _safe_rate(tp + fp, len(scores))
        stats[group_key] = {
            "tpr": tpr,
            "fpr": fpr,
            "tnr": tnr,
            "ppv": ppv,
            "npv": npv,
            "pos_rate": pos_rate,
        }
    return stats


def fit_eopp_thresholds(p_val: np.ndarray, y_val: np.ndarray, A_val: pd.Series) -> GroupThresholds:
    df = pd.DataFrame({"p": p_val, "y": y_val, "A": A_val.astype(str)})
    groups = sorted(df["A"].unique().tolist())

    # Target TPR is the overall TPR at default threshold 0.5.
    base = (df["p"] >= 0.5).astype(int)
    tp = ((base == 1) & (df["y"] == 1)).sum()
    fn = ((base == 0) & (df["y"] == 1)).sum()
    target_tpr = float(tp / max(tp + fn, 1))

    grid = np.linspace(0.01, 0.99, 99)
    thr: Dict[str, float] = {}
    for g in groups:
        d = df[df["A"] == g]
        best_t = 0.5
        best_err = 1e9
        best_acc = -1.0
        for t in grid:
            yhat = (d["p"] >= t).astype(int)
            pos = d["y"] == 1
            tp_g = ((yhat == 1) & pos).sum()
            fn_g = ((yhat == 0) & pos).sum()
            tpr_g = float(tp_g / max(tp_g + fn_g, 1))
            err = abs(tpr_g - target_tpr)
            acc = float((yhat == d["y"]).mean())
            if (err < best_err) or (err == best_err and acc > best_acc):
                best_err = err
                best_acc = acc
                best_t = float(t)
        thr[g] = best_t

    return GroupThresholds(thresholds=thr)


def apply_group_thresholds(p: np.ndarray, A: pd.Series, gt: GroupThresholds) -> np.ndarray:
    A_s = A.astype(str).to_numpy()
    out = np.zeros_like(p, dtype=int)
    for i, (pi, ai) in enumerate(zip(p, A_s)):
        t = gt.thresholds.get(ai, 0.5)
        out[i] = int(pi >= t)
    return out


def apply_randomized_demographic_parity(
    p: np.ndarray,
    A: pd.Series,
    *,
    target_rate: float,
    seed: int,
) -> np.ndarray:
    """Randomize positive assignments per group to match a target global positive rate."""

    rng = np.random.default_rng(seed)
    yhat = np.zeros_like(p, dtype=int)
    groups = A.astype(str).to_numpy()
    for group in np.unique(groups):
        idx = np.where(groups == group)[0]
        if len(idx) == 0:
            continue
        scores = p[idx]
        order = idx[np.argsort(scores)[::-1]]
        desired = target_rate * len(idx)
        num_full = int(np.floor(desired))
        frac = float(desired - num_full)
        if num_full > 0:
            yhat[order[:num_full]] = 1
        if num_full < len(order) and frac > 0:
            if rng.random() < frac:
                yhat[order[num_full]] = 1
    return yhat


def fit_group_selection_rate_thresholds(
    p_val: np.ndarray,
    A_val: pd.Series,
    *,
    target_rate: float,
) -> GroupThresholds:
    """Fit per-group thresholds to approximate a target selection rate.

    For each group g, choose a threshold t_g such that:
        P(p >= t_g | A=g) ~= target_rate

    This is a deterministic analogue of demographic parity post-processing.
    Exact matching can be brittle with ties/discrete scores; use randomized
    DP post-processing when exact parity is required.
    """

    groups = A_val.astype(str).to_numpy()
    thresholds: Dict[str, float] = {}
    for group in np.unique(groups):
        idx = np.where(groups == group)[0]
        scores = p_val[idx]
        thresholds[str(group)] = _threshold_for_target(scores, float(target_rate))
    return GroupThresholds(thresholds=thresholds)


def _compute_group_tprs(p: np.ndarray, y: np.ndarray, A: pd.Series) -> Dict[str, float]:
    groups = A.astype(str).to_numpy()
    y = y.astype(int)
    yhat = (p >= 0.5).astype(int)
    stats: Dict[str, float] = {}
    for group in np.unique(groups):
        idx = np.where((groups == group) & (y == 1))[0]
        if len(idx) == 0:
            stats[group] = 0.0
        else:
            stats[group] = float(yhat[idx].sum() / len(idx))
    return stats


def _threshold_for_target(scores: np.ndarray, target: float) -> float:
    if scores.size == 0:
        return 0.5
    target = float(np.clip(target, 0.0, 1.0))
    if target <= 0.0:
        return 1.1  # practically impossible threshold
    sorted_desc = np.sort(scores)[::-1]
    if target >= 1.0:
        return float(sorted_desc[-1])
    k = int(np.ceil(target * len(sorted_desc)))
    k = max(1, k)
    return float(sorted_desc[k - 1])


def fit_group_tpr_thresholds(
    p_val: np.ndarray,
    y_val: np.ndarray,
    A_val: pd.Series,
    *,
    target_tprs: Dict[str, float],
) -> GroupThresholds:
    df = pd.DataFrame({"p": p_val, "y": y_val.astype(int), "A": A_val.astype(str)})
    thr: Dict[str, float] = {}
    for group, target in target_tprs.items():
        mask = (df["A"] == group) & (df["y"] == 1)
        scores = np.asarray(df.loc[mask, "p"].values, dtype=float)
        thr[str(group)] = _threshold_for_target(scores, target)
    return GroupThresholds(thresholds=thr)


def fit_equal_opportunity_thresholds(
    p_val: np.ndarray,
    y_val: np.ndarray,
    A_val: pd.Series,
    *,
    mode: str = "max",
    target_value: float | None = None,
) -> GroupThresholds:
    tprs = _compute_group_tprs(p_val, y_val, A_val)
    if target_value is not None:
        target = float(target_value)
    elif mode == "max":
        target = max(tprs.values()) if tprs else 0.0
    else:
        target = float(np.mean(list(tprs.values()))) if tprs else 0.0
    targets = {g: target for g in tprs}
    return fit_group_tpr_thresholds(p_val, y_val, A_val, target_tprs=targets)


def fit_min_sensitivity_thresholds(
    p_val: np.ndarray,
    y_val: np.ndarray,
    A_val: pd.Series,
    *,
    min_tpr: float,
) -> GroupThresholds:
    tprs = _compute_group_tprs(p_val, y_val, A_val)
    targets = {g: max(min_tpr, tpr) for g, tpr in tprs.items()}
    return fit_group_tpr_thresholds(p_val, y_val, A_val, target_tprs=targets)


def _normalize_opt_metric(metric: str) -> str:
    alias = metric.strip().lower()
    if alias in {"sensitivity", "recall", "tpr"}:
        return "sensitivity"
    if alias in {"balanced_accuracy", "balanced-accuracy", "balancedaccuracy"}:
        return "balanced_accuracy"
    if alias in {"accuracy", "acc"}:
        return "accuracy"
    if alias in {"f1", "f1_score"}:
        return "f1"
    if alias in {"precision", "ppv"}:
        return "precision"
    if alias == "npv":
        return "npv"
    if alias in {"specificity", "tnr"}:
        return "specificity"
    if alias in {"selection_rate", "positive_rate", "selection"}:
        return "selection_rate"
    raise ValueError(f"Unsupported opt_metric '{metric}'")


def _opt_metric_value(conf: Dict[str, float], metric: str) -> float:
    tp = conf["tp"]
    fn = conf["fn"]
    fp = conf["fp"]
    tn = conf["tn"]
    total = tp + tn + fp + fn
    if metric == "sensitivity":
        return _safe_rate(tp, tp + fn)
    if metric == "precision":
        return _safe_rate(tp, tp + fp)
    if metric == "npv":
        return _safe_rate(tn, tn + fn)
    if metric == "specificity":
        return _safe_rate(tn, tn + fp)
    if metric == "balanced_accuracy":
        tpr = _safe_rate(tp, tp + fn)
        tnr = _safe_rate(tn, tn + fp)
        return 0.5 * (tpr + tnr)
    if metric == "accuracy":
        return _safe_rate(tp + tn, total)
    if metric == "selection_rate":
        return _safe_rate(tp + fp, total)
    if metric == "f1":
        prec = _safe_rate(tp, tp + fp)
        rec = _safe_rate(tp, tp + fn)
        denom = prec + rec
        return float(0.0 if denom <= 0 else (2.0 * prec * rec) / denom)
    raise ValueError(f"Unsupported opt_metric '{metric}'")


def _select_threshold_with_constraint(
    scores: np.ndarray,
    labels: np.ndarray,
    *,
    opt_metric: str,
    penalty_fn,
    tol: float = 1e-9,
) -> Tuple[float, bool, float, float]:
    opt_metric = _normalize_opt_metric(opt_metric)
    best_t = 0.5
    best_metric = -1.0
    best_acc = -1.0
    feasible = False
    fallback_t = 0.5
    min_penalty = float("inf")
    fallback_acc = -1.0
    fallback_metric = -1.0
    for t in GRID:
        conf = _group_confusion(scores, labels, float(t))
        penalty = penalty_fn(conf)
        metric_value = _opt_metric_value(conf, opt_metric)
        acc = _safe_rate(conf["tp"] + conf["tn"], len(scores))
        if penalty <= tol:
            if (metric_value > best_metric) or (metric_value == best_metric and acc > best_acc):
                feasible = True
                best_metric = metric_value
                best_acc = acc
                best_t = float(t)
        if (penalty < min_penalty) or (penalty == min_penalty and acc > fallback_acc):
            min_penalty = penalty
            fallback_t = float(t)
            fallback_acc = acc
            fallback_metric = metric_value
    if feasible:
        return best_t, True, 0.0, best_metric
    return fallback_t, False, float(min_penalty), fallback_metric


def fit_eo_slack_thresholds(
    p_val: np.ndarray,
    y_val: np.ndarray,
    A_val: pd.Series,
    *,
    slack: float,
    min_tpr: float | None = None,
) -> GroupThresholds:
    tprs = _compute_group_tprs(p_val, y_val, A_val)
    if not tprs:
        return GroupThresholds(thresholds={})
    target = float(np.mean(list(tprs.values())))
    low = max(0.0, target - slack)
    high = min(1.0, target + slack)
    if min_tpr is not None:
        low = max(low, float(min_tpr))
    targets = {g: float(np.clip(tpr, low, high)) for g, tpr in tprs.items()}
    return fit_group_tpr_thresholds(p_val, y_val, A_val, target_tprs=targets)


def fit_eo_slack_opt_thresholds(
    p_val: np.ndarray,
    y_val: np.ndarray,
    A_val: pd.Series,
    *,
    slack: float,
    opt_metric: str,
    min_tpr: float | None = None,
) -> Tuple[GroupThresholds, Dict[str, Any]]:
    df = pd.DataFrame({"p": p_val, "y": y_val.astype(int), "A": A_val.astype(str)})
    if df.empty:
        return GroupThresholds(thresholds={}), {"feasible_all": True, "opt_metric": opt_metric}
    tprs = _compute_group_tprs(p_val, y_val, A_val)
    target = float(np.mean(list(tprs.values()))) if tprs else 0.0
    low = max(0.0, target - slack)
    high = min(1.0, target + slack)
    if min_tpr is not None:
        low = max(low, float(min_tpr))

    def penalty_fn(conf: Dict[str, float]) -> float:
        tpr = _safe_rate(conf["tp"], conf["tp"] + conf["fn"])
        if tpr < low:
            return low - tpr
        if tpr > high:
            return tpr - high
        return 0.0

    thresholds: Dict[str, float] = {}
    feasible_groups = 0
    max_violation = 0.0
    for group, chunk in df.groupby("A"):
        group_key: str = str(group)
        scores = np.asarray(chunk["p"].to_numpy(), dtype=float)
        labels = np.asarray(chunk["y"].to_numpy(), dtype=int)
        thr, feasible, violation, _ = _select_threshold_with_constraint(
            scores,
            labels,
            opt_metric=opt_metric,
            penalty_fn=penalty_fn,
        )
        thresholds[group_key] = thr
        if feasible:
            feasible_groups += 1
        else:
            max_violation = max(max_violation, violation)

    info = {
        "opt_metric": _normalize_opt_metric(opt_metric),
        "feasible_groups": feasible_groups,
        "total_groups": len(thresholds),
        "feasible_all": feasible_groups == len(thresholds),
    }
    if max_violation > 0:
        info["max_violation"] = max_violation
    return GroupThresholds(thresholds=thresholds), info


def fit_equalized_odds_thresholds(
    p_val: np.ndarray,
    y_val: np.ndarray,
    A_val: pd.Series,
    *,
    mode: str = "mean",
) -> GroupThresholds:
    rates = _compute_group_rates(p_val, y_val, A_val)
    if not rates:
        return GroupThresholds(thresholds={})

    tprs = [stat["tpr"] for stat in rates.values()]
    fprs = [stat["fpr"] for stat in rates.values()]
    if mode == "max":
        target_tpr = float(max(tprs))
        target_fpr = float(min(fprs))
    else:
        target_tpr = float(np.mean(tprs))
        target_fpr = float(np.mean(fprs))

    df = pd.DataFrame({"p": p_val, "y": y_val.astype(int), "A": A_val.astype(str)})
    grid = np.linspace(0.01, 0.99, 99)
    thresholds: Dict[str, float] = {}
    for group, chunk in df.groupby("A"):
        group_key: str = str(group)
        scores = np.asarray(chunk["p"].to_numpy(), dtype=float)
        labels = np.asarray(chunk["y"].to_numpy(), dtype=int)
        best_t = 0.5
        best_obj = float("inf")
        best_acc = -1.0
        for t in grid:
            conf = _group_confusion(scores, labels, float(t))
            tpr = _safe_rate(conf["tp"], conf["tp"] + conf["fn"])
            fpr = _safe_rate(conf["fp"], conf["fp"] + conf["tn"])
            obj = abs(tpr - target_tpr) + abs(fpr - target_fpr)
            acc = _safe_rate(conf["tp"] + conf["tn"], len(scores))
            if (obj < best_obj) or (obj == best_obj and acc > best_acc):
                best_obj = obj
                best_acc = acc
                best_t = float(t)
        thresholds[group_key] = best_t

    return GroupThresholds(thresholds=thresholds)


def fit_eodds_slack_thresholds(
    p_val: np.ndarray,
    y_val: np.ndarray,
    A_val: pd.Series,
    *,
    tpr_slack: float,
    fpr_slack: float | None = None,
    min_tpr: float | None = None,
) -> GroupThresholds:
    fpr_slack = tpr_slack if fpr_slack is None else float(fpr_slack)
    rates = _compute_group_rates(p_val, y_val, A_val)
    if not rates:
        return GroupThresholds(thresholds={})

    target_tpr = float(np.mean([stat["tpr"] for stat in rates.values()]))
    target_fpr = float(np.mean([stat["fpr"] for stat in rates.values()]))
    low_tpr = max(0.0, target_tpr - tpr_slack)
    high_tpr = min(1.0, target_tpr + tpr_slack)
    if min_tpr is not None:
        low_tpr = max(low_tpr, float(min_tpr))
    low_fpr = max(0.0, target_fpr - fpr_slack)
    high_fpr = min(1.0, target_fpr + fpr_slack)

    df = pd.DataFrame({"p": p_val, "y": y_val.astype(int), "A": A_val.astype(str)})
    grid = np.linspace(0.01, 0.99, 99)
    thresholds: Dict[str, float] = {}
    for group, chunk in df.groupby("A"):
        group_key: str = str(group)
        scores = np.asarray(chunk["p"].to_numpy(), dtype=float)
        labels = np.asarray(chunk["y"].to_numpy(), dtype=int)
        best_t = 0.5
        best_penalty = float("inf")
        best_acc = -1.0
        for t in grid:
            conf = _group_confusion(scores, labels, float(t))
            tpr = _safe_rate(conf["tp"], conf["tp"] + conf["fn"])
            fpr = _safe_rate(conf["fp"], conf["fp"] + conf["tn"])
            penalty = 0.0
            if tpr < low_tpr:
                penalty += low_tpr - tpr
            elif tpr > high_tpr:
                penalty += tpr - high_tpr
            if fpr < low_fpr:
                penalty += low_fpr - fpr
            elif fpr > high_fpr:
                penalty += fpr - high_fpr
            acc = _safe_rate(conf["tp"] + conf["tn"], len(scores))
            if (penalty < best_penalty) or (penalty == best_penalty and acc > best_acc):
                best_penalty = penalty
                best_acc = acc
                best_t = float(t)
        thresholds[group_key] = best_t

    return GroupThresholds(thresholds=thresholds)


def fit_eodds_slack_opt_thresholds(
    p_val: np.ndarray,
    y_val: np.ndarray,
    A_val: pd.Series,
    *,
    tpr_slack: float,
    fpr_slack: Optional[float],
    opt_metric: str,
    min_tpr: float | None = None,
) -> Tuple[GroupThresholds, Dict[str, Any]]:
    fpr_slack = tpr_slack if fpr_slack is None else float(fpr_slack)
    df = pd.DataFrame({"p": p_val, "y": y_val.astype(int), "A": A_val.astype(str)})
    rates = _compute_group_rates(p_val, y_val, A_val)
    if not rates:
        return GroupThresholds(thresholds={}), {"feasible_all": True, "opt_metric": opt_metric}
    target_tpr = float(np.mean([stat["tpr"] for stat in rates.values()]))
    target_fpr = float(np.mean([stat["fpr"] for stat in rates.values()]))
    low_tpr = max(0.0, target_tpr - tpr_slack)
    high_tpr = min(1.0, target_tpr + tpr_slack)
    if min_tpr is not None:
        low_tpr = max(low_tpr, float(min_tpr))
    low_fpr = max(0.0, target_fpr - fpr_slack)
    high_fpr = min(1.0, target_fpr + fpr_slack)

    def penalty_fn(conf: Dict[str, float]) -> float:
        tp = conf["tp"]
        fn = conf["fn"]
        fp = conf["fp"]
        tn = conf["tn"]
        tpr = _safe_rate(tp, tp + fn)
        fpr = _safe_rate(fp, fp + tn)
        penalty = 0.0
        if tpr < low_tpr:
            penalty += low_tpr - tpr
        elif tpr > high_tpr:
            penalty += tpr - high_tpr
        if fpr < low_fpr:
            penalty += low_fpr - fpr
        elif fpr > high_fpr:
            penalty += fpr - high_fpr
        return penalty

    thresholds: Dict[str, float] = {}
    feasible_groups = 0
    max_violation = 0.0
    for group, chunk in df.groupby("A"):
        group_key: str = str(group)
        scores = np.asarray(chunk["p"].to_numpy(), dtype=float)
        labels = np.asarray(chunk["y"].to_numpy(), dtype=int)
        thr, feasible, violation, _ = _select_threshold_with_constraint(
            scores,
            labels,
            opt_metric=opt_metric,
            penalty_fn=penalty_fn,
        )
        thresholds[group_key] = thr
        if feasible:
            feasible_groups += 1
        else:
            max_violation = max(max_violation, violation)

    info = {
        "opt_metric": _normalize_opt_metric(opt_metric),
        "feasible_groups": feasible_groups,
        "total_groups": len(thresholds),
        "feasible_all": feasible_groups == len(thresholds),
    }
    if max_violation > 0:
        info["max_violation"] = max_violation
    return GroupThresholds(thresholds=thresholds), info


def fit_dp_slack_thresholds(
    p_val: np.ndarray,
    y_val: np.ndarray,
    A_val: pd.Series,
    *,
    slack: float,
) -> GroupThresholds:
    df = pd.DataFrame({"p": p_val, "y": y_val.astype(int), "A": A_val.astype(str)})
    base_yhat = (p_val >= 0.5).astype(int)
    target_rate = float(np.mean(base_yhat))
    low = max(0.0, target_rate - slack)
    high = min(1.0, target_rate + slack)
    grid = np.linspace(0.01, 0.99, 99)
    thresholds: Dict[str, float] = {}
    for group, chunk in df.groupby("A"):
        group_key: str = str(group)
        scores = np.asarray(chunk["p"].to_numpy(), dtype=float)
        labels = np.asarray(chunk["y"].to_numpy(), dtype=int)
        best_t = 0.5
        best_penalty = float("inf")
        best_acc = -1.0
        for t in grid:
            yhat = (scores >= t).astype(int)
            pos_rate = _safe_rate(yhat.sum(), len(yhat))
            penalty = 0.0
            if pos_rate < low:
                penalty = low - pos_rate
            elif pos_rate > high:
                penalty = pos_rate - high
            acc = float((yhat == labels).mean()) if len(labels) else 0.0
            if (penalty < best_penalty) or (penalty == best_penalty and acc > best_acc):
                best_penalty = penalty
                best_acc = acc
                best_t = float(t)
        thresholds[group_key] = best_t

    return GroupThresholds(thresholds=thresholds)


def fit_dp_slack_opt_thresholds(
    p_val: np.ndarray,
    y_val: np.ndarray,
    A_val: pd.Series,
    *,
    slack: float,
    opt_metric: str,
    min_tpr: float | None = None,
) -> Tuple[GroupThresholds, Dict[str, Any]]:
    df = pd.DataFrame({"p": p_val, "y": y_val.astype(int), "A": A_val.astype(str)})
    if df.empty:
        return GroupThresholds(thresholds={}), {"feasible_all": True, "opt_metric": opt_metric}
    base_yhat = (p_val >= 0.5).astype(int)
    target_rate = float(np.mean(base_yhat))
    low = max(0.0, target_rate - slack)
    high = min(1.0, target_rate + slack)

    def penalty_fn(conf: Dict[str, float]) -> float:
        total = conf["tp"] + conf["tn"] + conf["fp"] + conf["fn"]
        pos_rate = _safe_rate(conf["tp"] + conf["fp"], total)
        penalty = 0.0
        if pos_rate < low:
            penalty += low - pos_rate
        if pos_rate > high:
            penalty += pos_rate - high
        if min_tpr is not None:
            tpr = _safe_rate(conf["tp"], conf["tp"] + conf["fn"])
            if tpr < float(min_tpr):
                penalty += float(min_tpr) - tpr
        return float(penalty)

    thresholds: Dict[str, float] = {}
    feasible_groups = 0
    max_violation = 0.0
    for group, chunk in df.groupby("A"):
        group_key = str(group)
        scores = np.asarray(chunk["p"].to_numpy(), dtype=float)
        labels = np.asarray(chunk["y"].to_numpy(), dtype=int)
        thr, feasible, violation, _ = _select_threshold_with_constraint(
            scores,
            labels,
            opt_metric=opt_metric,
            penalty_fn=penalty_fn,
        )
        thresholds[group_key] = thr
        if feasible:
            feasible_groups += 1
        else:
            max_violation = max(max_violation, violation)

    info = {
        "opt_metric": _normalize_opt_metric(opt_metric),
        "feasible_groups": feasible_groups,
        "total_groups": len(thresholds),
        "feasible_all": feasible_groups == len(thresholds),
    }
    if max_violation > 0:
        info["max_violation"] = max_violation
    return GroupThresholds(thresholds=thresholds), info


def _fit_metric_floor_thresholds(
    p_val: np.ndarray,
    y_val: np.ndarray,
    A_val: pd.Series,
    *,
    metric: str,
    floor: float,
) -> GroupThresholds:
    df = pd.DataFrame({"p": p_val, "y": y_val.astype(int), "A": A_val.astype(str)})
    grid = np.linspace(0.01, 0.99, 99)
    thresholds: Dict[str, float] = {}
    for group, chunk in df.groupby("A"):
        group_key = str(group)
        scores = np.asarray(chunk["p"].to_numpy(), dtype=float)
        labels = np.asarray(chunk["y"].to_numpy(), dtype=int)
        best_t = 0.5
        best_metric = -1.0
        best_acc = -1.0
        closest_t = 0.5
        closest_gap = float("inf")
        for t in grid:
            conf = _group_confusion(scores, labels, float(t))
            tp, fp, tn, fn = conf["tp"], conf["fp"], conf["tn"], conf["fn"]
            if metric == "specificity":
                value = _safe_rate(tn, tn + fp)
            elif metric == "ppv":
                value = _safe_rate(tp, tp + fp)
            elif metric == "npv":
                value = _safe_rate(tn, tn + fn)
            else:
                raise ValueError(f"Unsupported metric floor '{metric}'")
            gap = abs(value - floor)
            acc = _safe_rate(tp + tn, len(scores))
            if value >= floor:
                if (value > best_metric) or (value == best_metric and acc > best_acc):
                    best_metric = value
                    best_acc = acc
                    best_t = float(t)
            if gap < closest_gap:
                closest_gap = gap
                closest_t = float(t)
        thresholds[group_key] = best_t if best_metric >= floor else closest_t

    return GroupThresholds(thresholds=thresholds)


def fit_min_specificity_thresholds(
    p_val: np.ndarray,
    y_val: np.ndarray,
    A_val: pd.Series,
    *,
    min_tnr: float,
) -> GroupThresholds:
    return _fit_metric_floor_thresholds(p_val, y_val, A_val, metric="specificity", floor=min_tnr)


def fit_min_ppv_thresholds(
    p_val: np.ndarray,
    y_val: np.ndarray,
    A_val: pd.Series,
    *,
    min_ppv: float,
) -> GroupThresholds:
    return _fit_metric_floor_thresholds(p_val, y_val, A_val, metric="ppv", floor=min_ppv)


def fit_min_npv_thresholds(
    p_val: np.ndarray,
    y_val: np.ndarray,
    A_val: pd.Series,
    *,
    min_npv: float,
) -> GroupThresholds:
    return _fit_metric_floor_thresholds(p_val, y_val, A_val, metric="npv", floor=min_npv)


def apply_cost_sensitive_threshold(
    p: np.ndarray,
    y_val: np.ndarray,
    *,
    fn_cost: float,
    fp_cost: float,
) -> float:
    fn_cost = max(fn_cost, 1e-8)
    fp_cost = max(fp_cost, 1e-8)
    prevalence = float(np.mean(y_val))
    denom = fn_cost * prevalence + fp_cost * (1.0 - prevalence)
    if denom <= 0:
        return 0.5
    return float((fp_cost * (1.0 - prevalence)) / denom)
