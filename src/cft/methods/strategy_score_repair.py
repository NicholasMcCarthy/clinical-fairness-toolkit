"""Score-repair inference-time methods.

Implements two post-hoc, score-level mitigations that operate on a locked
model's validation/test scores:

- ``postproc_recalibrate_group``: per-group probability recalibration
  (Platt scaling or isotonic regression) fitted on the validation split.
  This is the "sufficiency-first" baseline: it repairs group-wise
  calibration and is the post-hoc adjustment with the widest clinical
  precedent. Requires the observed sensitive attribute at deployment.

- ``postproc_ot_repair``: optimal-transport (Wasserstein barycenter)
  score repair (Feldman et al., 2015; Gordaliza et al., 2019; Chzhen et
  al., 2020; Jiang et al., 2020). Group-conditional score distributions
  are transported toward their (weighted) W2 barycenter via quantile
  matching -- for one-dimensional scores the barycenter's quantile
  function is the weighted average of the group quantile functions, so no
  OT solver is required. ``repair_amount`` in [0, 1] interpolates along
  the geodesic between the original scores (0) and full repair (1),
  tracing a demographic-parity-vs-utility frontier. Rank order *within*
  each group is preserved (per-group AUROC is unchanged). Full repair
  achieves score-level demographic parity and, by construction, destroys
  group calibration -- compose with ``postproc_recalibrate_group`` (or
  set ``recalibrate: group``) to see the impossibility trade-off play
  out. Requires the observed sensitive attribute at deployment.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, Optional

import numpy as np
import pandas as pd

from ..models.tabular import select_threshold
from .strategy_types import MethodContext, MethodResult

_EPS = 1e-6


# ---------------------------------------------------------------------------
# Per-group recalibration
# ---------------------------------------------------------------------------

def _fit_platt(p: np.ndarray, y: np.ndarray) -> Callable[[np.ndarray], np.ndarray]:
    from sklearn.linear_model import LogisticRegression

    z = np.log(np.clip(p, _EPS, 1.0 - _EPS) / np.clip(1.0 - p, _EPS, 1.0 - _EPS))
    lr = LogisticRegression(max_iter=1000)
    lr.fit(z.reshape(-1, 1), y)

    def transform(q: np.ndarray) -> np.ndarray:
        zq = np.log(np.clip(q, _EPS, 1.0 - _EPS) / np.clip(1.0 - q, _EPS, 1.0 - _EPS))
        return lr.predict_proba(zq.reshape(-1, 1))[:, 1]

    return transform


def _fit_isotonic(p: np.ndarray, y: np.ndarray) -> Callable[[np.ndarray], np.ndarray]:
    from sklearn.isotonic import IsotonicRegression

    iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
    iso.fit(p, y)

    def transform(q: np.ndarray) -> np.ndarray:
        return np.asarray(iso.predict(q), dtype=float)

    return transform


def _fit_calibrators(
    p_val: np.ndarray,
    y_val: np.ndarray,
    A_val: pd.Series,
    *,
    calibrator: str,
    min_group_n: int,
) -> tuple[Dict[str, Callable[[np.ndarray], np.ndarray]], Callable[[np.ndarray], np.ndarray]]:
    fit = _fit_platt if calibrator == "platt" else _fit_isotonic
    # Global fallback: used for tiny groups, single-class groups, and
    # groups unseen at validation time.
    if len(np.unique(y_val)) < 2:
        global_cal: Callable[[np.ndarray], np.ndarray] = lambda q: q
    else:
        global_cal = fit(p_val, y_val)

    per_group: Dict[str, Callable[[np.ndarray], np.ndarray]] = {}
    a = A_val.astype(str).to_numpy()
    for g in np.unique(a):
        mask = a == g
        y_g = y_val[mask]
        if int(mask.sum()) < min_group_n or len(np.unique(y_g)) < 2:
            per_group[str(g)] = global_cal
            continue
        per_group[str(g)] = fit(p_val[mask], y_g)
    return per_group, global_cal


def _apply_by_group(
    p: np.ndarray,
    A: pd.Series,
    per_group: Dict[str, Callable[[np.ndarray], np.ndarray]],
    fallback: Callable[[np.ndarray], np.ndarray],
) -> np.ndarray:
    out = np.array(p, dtype=float, copy=True)
    a = A.astype(str).to_numpy()
    for g in np.unique(a):
        mask = a == g
        transform = per_group.get(str(g), fallback)
        out[mask] = transform(p[mask])
    return np.clip(out, 0.0, 1.0)


# ---------------------------------------------------------------------------
# OT (Wasserstein barycenter) score repair
# ---------------------------------------------------------------------------

def _fit_ot_repair(
    p_val: np.ndarray,
    A_val: pd.Series,
    *,
    weights: str,
    min_group_n: int,
) -> tuple[Dict[str, np.ndarray], np.ndarray, np.ndarray]:
    """Fit per-group empirical quantile functions and the barycenter.

    Returns (sorted scores per eligible group, common quantile grid u,
    barycenter quantile values Qbar(u)).
    """
    a = A_val.astype(str).to_numpy()
    groups = [str(g) for g in np.unique(a)]
    sorted_by_group: Dict[str, np.ndarray] = {}
    sizes: Dict[str, int] = {}
    for g in groups:
        s = np.sort(p_val[a == g].astype(float))
        if len(s) >= max(min_group_n, 2):
            sorted_by_group[g] = s
            sizes[g] = len(s)

    if not sorted_by_group:
        raise ValueError("postproc_ot_repair: no group meets min_group_n on validation")

    grid = np.linspace(0.0, 1.0, 512)
    quantile_mat = np.stack(
        [np.quantile(s, grid, method="linear") for s in sorted_by_group.values()], axis=0
    )
    if weights == "uniform":
        w = np.full(len(sorted_by_group), 1.0 / len(sorted_by_group))
    else:  # empirical
        n_tot = float(sum(sizes.values()))
        w = np.array([sizes[g] / n_tot for g in sorted_by_group], dtype=float)
    barycenter_q = np.einsum("g,gu->u", w, quantile_mat)
    return sorted_by_group, grid, barycenter_q


def _apply_ot_repair(
    p: np.ndarray,
    A: pd.Series,
    sorted_by_group: Dict[str, np.ndarray],
    grid: np.ndarray,
    barycenter_q: np.ndarray,
    *,
    repair_amount: float,
) -> np.ndarray:
    out = np.array(p, dtype=float, copy=True)
    a = A.astype(str).to_numpy()
    lam = float(np.clip(repair_amount, 0.0, 1.0))
    for g in np.unique(a):
        g = str(g)
        mask = a == g
        s_sorted = sorted_by_group.get(g)
        if s_sorted is None:
            continue  # unseen / tiny group at fit time -> identity
        n = len(s_sorted)
        # Empirical CDF rank u = F_a(s) via mid-rank interpolation.
        u = (np.searchsorted(s_sorted, out[mask], side="right")) / float(n)
        u = np.clip(u, 0.0, 1.0)
        repaired = np.interp(u, grid, barycenter_q)
        out[mask] = (1.0 - lam) * out[mask] + lam * repaired
    return np.clip(out, 0.0, 1.0)


# ---------------------------------------------------------------------------
# Strategy entry point
# ---------------------------------------------------------------------------

def apply_score_repair_strategy(
    ctx: MethodContext,
    method: str,
    params: Dict[str, Any],
    p_val: Any,
    p_test: Any,
    yhat_val: Any,
    yhat_test: Any,
    deferred_masks: dict[str, Optional[Any]],
) -> Optional[MethodResult]:
    ds = ctx.ds

    if method not in {"postproc_recalibrate_group", "postproc_ot_repair", "postproc_score_projection"}:
        return None

    p_val = np.asarray(p_val, dtype=float)
    p_test = np.asarray(p_test, dtype=float)
    y_val = ds.y_val.to_numpy(dtype=int)

    if method == "postproc_score_projection":
        criterion = str(params.get("criterion", "dp")).lower()
        tol = float(params.get("tol", 0.0))
        min_group_n = int(params.get("min_group_n", 20))
        tilts = fit_score_projection(
            p_val, y_val, ds.A_val, criterion=criterion, tol=tol, min_group_n=min_group_n
        )
        new_p_val = apply_score_projection(p_val, ds.A_val, tilts)
        new_p_test = apply_score_projection(p_test, ds.A_test, tilts)
        params.setdefault("criterion", criterion)
        params.setdefault("tol", tol)
        params.setdefault("min_group_n", min_group_n)
        params.setdefault("tilts", {g: round(float(d), 6) for g, d in tilts.items()})

    elif method == "postproc_recalibrate_group":
        calibrator = str(params.get("calibrator", "platt")).lower()
        if calibrator not in {"platt", "isotonic"}:
            raise ValueError(f"Unknown calibrator '{calibrator}' (use platt|isotonic)")
        min_group_n = int(params.get("min_group_n", 200))
        per_group, fallback = _fit_calibrators(
            p_val, y_val, ds.A_val, calibrator=calibrator, min_group_n=min_group_n
        )
        new_p_val = _apply_by_group(p_val, ds.A_val, per_group, fallback)
        new_p_test = _apply_by_group(p_test, ds.A_test, per_group, fallback)
        params.setdefault("calibrator", calibrator)
        params.setdefault("min_group_n", min_group_n)

    else:  # postproc_ot_repair
        repair_amount = float(params.get("repair_amount", 1.0))
        weights = str(params.get("weights", "empirical")).lower()
        if weights not in {"empirical", "uniform"}:
            raise ValueError(f"Unknown barycenter weights '{weights}' (use empirical|uniform)")
        min_group_n = int(params.get("min_group_n", 20))
        sorted_by_group, grid, barycenter_q = _fit_ot_repair(
            p_val, ds.A_val, weights=weights, min_group_n=min_group_n
        )
        new_p_val = _apply_ot_repair(
            p_val, ds.A_val, sorted_by_group, grid, barycenter_q, repair_amount=repair_amount
        )
        new_p_test = _apply_ot_repair(
            p_test, ds.A_test, sorted_by_group, grid, barycenter_q, repair_amount=repair_amount
        )
        params.setdefault("repair_amount", repair_amount)
        params.setdefault("weights", weights)
        params.setdefault("min_group_n", min_group_n)

        recal = str(params.get("recalibrate", "none")).lower()
        if recal == "group":
            per_group, fallback = _fit_calibrators(
                new_p_val, y_val, ds.A_val, calibrator="platt", min_group_n=200
            )
            new_p_val = _apply_by_group(new_p_val, ds.A_val, per_group, fallback)
            new_p_test = _apply_by_group(new_p_test, ds.A_test, per_group, fallback)
            params.setdefault("recalibrate", recal)

    # Both methods transform the score scale; re-select the operating
    # threshold on the transformed validation scores unless disabled.
    rethreshold = bool(params.get("rethreshold", True))
    thr = ctx.thr
    if rethreshold:
        thr_cfg = ctx.cfg_threshold or {}
        thr = select_threshold(
            str(thr_cfg.get("strategy", "youden")),
            new_p_val,
            y_val,
            fixed=float(thr_cfg.get("value", 0.5)),
        )
    params.setdefault("rethreshold", rethreshold)
    params.setdefault("decision_threshold", float(thr))
    # Taxonomy metadata: both methods condition on observed A per patient.
    params.setdefault("deploy_requires_A", True)

    new_yhat_val = (new_p_val >= thr).astype(int)
    new_yhat_test = (new_p_test >= thr).astype(int)
    return MethodResult(
        new_p_val,
        new_p_test,
        new_yhat_val,
        new_yhat_test,
        None,
        None,
        None,
        None,
        deferred_masks,
        params,
    )


# ---------------------------------------------------------------------------
# Information-theoretic score projection (simplified FST / FairProjection)
# ---------------------------------------------------------------------------
#
# ``postproc_score_projection`` computes the KL information projection of the
# per-sample Bernoulli scores onto a group-mean-parity constraint set. For a
# constraint on group means, the minimizer of sum_i KL(Bern(p'_i)||Bern(p_i))
# subject to mean_{i in g}(p'_i) = m is an exponential tilt -- a *constant
# per-group logit shift* delta_g -- found here by bisection. ``criterion``:
#
# - ``dp``: equalize each group's mean score to the overall validation mean
#   (score-level demographic parity in expectation);
# - ``eopp``: equalize each group's mean score *among validation positives*
#   (a plug-in soft-TPR parity target); the fitted tilt is applied to all
#   group members at test time.
#
# ``tol`` allows partial projection: groups within +/- tol of the target are
# untouched; others are tilted only to the nearest edge of the band (the
# KL-minimal point satisfying the relaxed constraint). Rank order within
# each group is preserved exactly (constant logit shift is monotone).
#
# This is the closed-form special case of Optimized Score Transformation
# (Wei, Ramamurthy & Calmon 2020) and FairProjection (Alghamdi et al. 2022)
# for binary scores under group-mean constraints. The full methods handle
# general constraint sets and multiclass outputs; integrating the authors'
# reference implementations is tracked as future work (neither ships in
# AIF360 as of 0.6.1).

def _tilt_to_mean(p: np.ndarray, target: float, *, tol_root: float = 1e-8) -> float:
    """Find delta such that mean(sigmoid(logit(p) + delta)) == target."""
    z = np.log(np.clip(p, _EPS, 1.0 - _EPS) / np.clip(1.0 - p, _EPS, 1.0 - _EPS))

    def mean_at(delta: float) -> float:
        return float(np.mean(1.0 / (1.0 + np.exp(-(z + delta)))))

    lo, hi = -20.0, 20.0
    target = float(np.clip(target, _EPS, 1.0 - _EPS))
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if mean_at(mid) < target:
            lo = mid
        else:
            hi = mid
        if hi - lo < tol_root:
            break
    return 0.5 * (lo + hi)


def fit_score_projection(
    p_val: np.ndarray,
    y_val: np.ndarray,
    A_val: pd.Series,
    *,
    criterion: str = "dp",
    tol: float = 0.0,
    min_group_n: int = 20,
) -> Dict[str, float]:
    """Fit per-group logit tilts on validation. Returns {group: delta}."""
    a = A_val.astype(str).to_numpy()
    p_val = np.asarray(p_val, dtype=float)
    y_val = np.asarray(y_val, dtype=int)

    if criterion == "dp":
        sel = np.ones(len(p_val), dtype=bool)
    elif criterion == "eopp":
        sel = y_val == 1
    else:
        raise ValueError(f"Unknown criterion '{criterion}' (dp|eopp)")

    target = float(np.mean(p_val[sel])) if sel.any() else float(np.mean(p_val))
    tilts: Dict[str, float] = {}
    for g in np.unique(a):
        mask = (a == g) & sel
        if int(mask.sum()) < int(min_group_n):
            tilts[str(g)] = 0.0
            continue
        m_g = float(np.mean(p_val[mask]))
        if abs(m_g - target) <= float(tol):
            tilts[str(g)] = 0.0
            continue
        band_target = target + np.sign(m_g - target) * float(tol)
        tilts[str(g)] = _tilt_to_mean(p_val[mask], band_target)
    return tilts


def apply_score_projection(p: np.ndarray, A: pd.Series, tilts: Dict[str, float]) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    a = A.astype(str).to_numpy()
    z = np.log(np.clip(p, _EPS, 1.0 - _EPS) / np.clip(1.0 - p, _EPS, 1.0 - _EPS))
    out = z.copy()
    for g, delta in tilts.items():
        mask = a == g
        if mask.any():
            out[mask] = z[mask] + float(delta)
    return 1.0 / (1.0 + np.exp(-out))
