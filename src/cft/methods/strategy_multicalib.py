"""Multicalibration and multiaccuracy post-processing.

- ``postproc_multicalib`` (Hebert-Johnson, Kim, Reingold & Rothblum 2018):
  iteratively patch the score so that it is calibrated conditionally on
  (subgroup, score-bin) cells. Subgroups here are the sensitive-attribute
  groups (optionally intersected with a secondary attribute upstream via
  ``sensitive_combo``). The fitted artifact is an ordered list of
  (bin-edges, cell -> additive offset) patches -- small, inspectable, and
  applied identically to test scores. This is the principled answer to
  "calibration for many (small) subgroups" and the natural strong baseline
  for worst-group / intersectional metrics.

- ``postproc_multiaccuracy`` (Kim, Ghorbani & Zou 2019): boosting-style
  correction driven by an auditor regressed on the residual y - p over the
  feature representation; whenever the auditor finds predictable residual
  structure, the score is updated in logit space against it. With the
  default feature set (transformed X plus one-hot A) the auditor can find
  group-correlated bias; with ``features: x`` the deployed corrector is a
  function of X alone (no observed A needed at inference).

Both fit exclusively on the validation split (the base model stays locked)
and replay the fitted update sequence on test scores.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from ..models.tabular import select_threshold
from .strategy_types import MethodContext, MethodResult

_EPS = 1e-6


def _to_dense(X: Any) -> np.ndarray:
    if hasattr(X, "toarray"):
        return np.asarray(X.toarray(), dtype=float)
    return np.asarray(X, dtype=float)


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, _EPS, 1.0 - _EPS)
    return np.log(p / (1.0 - p))


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-z))


# ---------------------------------------------------------------------------
# Multiaccuracy boost
# ---------------------------------------------------------------------------

def _make_auditor(kind: str, seed: int):
    if kind == "linear":
        from sklearn.linear_model import Ridge

        return Ridge(alpha=1.0)
    if kind == "tree":
        from sklearn.tree import DecisionTreeRegressor

        return DecisionTreeRegressor(max_depth=3, min_samples_leaf=25, random_state=seed)
    raise ValueError(f"Unknown auditor '{kind}' (linear|tree)")


def fit_multiaccuracy(
    p_val: np.ndarray,
    y_val: np.ndarray,
    Phi_val: np.ndarray,
    *,
    auditor: str = "tree",
    eta: float = 0.5,
    alpha: float = 5e-3,
    max_iters: int = 20,
    seed: int = 42,
) -> Tuple[List[Any], np.ndarray]:
    """Fit the auditor sequence on validation; return (auditors, p_val_new)."""
    p = np.asarray(p_val, dtype=float).copy()
    auditors: List[Any] = []
    for _ in range(int(max_iters)):
        resid = y_val - p
        h = _make_auditor(auditor, seed)
        h.fit(Phi_val, resid)
        pred = np.asarray(h.predict(Phi_val), dtype=float)
        if float(np.mean(np.abs(pred))) < float(alpha):
            break
        p = _sigmoid(_logit(p) + float(eta) * pred)
        auditors.append(h)
    return auditors, p


def apply_multiaccuracy(
    p: np.ndarray, Phi: np.ndarray, auditors: List[Any], *, eta: float
) -> np.ndarray:
    out = np.asarray(p, dtype=float).copy()
    for h in auditors:
        out = _sigmoid(_logit(out) + float(eta) * np.asarray(h.predict(Phi), dtype=float))
    return out


# ---------------------------------------------------------------------------
# HKRR-style multicalibration over (group x score-bin) cells
# ---------------------------------------------------------------------------

def _bin_edges(p: np.ndarray, bins: int) -> np.ndarray:
    qs = np.linspace(0.0, 1.0, int(bins) + 1)
    edges = np.quantile(p, qs)
    edges[0], edges[-1] = -np.inf, np.inf
    return edges


def fit_multicalibration(
    p_val: np.ndarray,
    y_val: np.ndarray,
    A_val: pd.Series,
    *,
    bins: int = 10,
    alpha: float = 0.02,
    min_cell_n: int = 50,
    max_iters: int = 30,
    z_guard: float = 2.0,
    seed: int = 42,
) -> Tuple[List[Tuple[np.ndarray, Dict[Tuple[str, int], float]]], np.ndarray]:
    """Fit ordered (edges, {(group, bin): offset}) patches on validation.

    A cell is patched only when its miscalibration is both material
    (|gap| > alpha) and statistically distinguishable from sampling noise
    (|gap| > z_guard * SE, with SE the standard error of the cell residual
    mean). Without the SE guard, vanilla HKRR patching chases noise in
    small cells and perturbs already-calibrated scores whenever a cell's
    sampling fluctuation crosses alpha by chance -- the small-intersection
    regime this framework targets is exactly where that happens.
    """
    p = np.asarray(p_val, dtype=float).copy()
    y_val = np.asarray(y_val, dtype=int)
    a = A_val.astype(str).to_numpy()
    groups = np.unique(a)
    patches: List[Tuple[np.ndarray, Dict[Tuple[str, int], float]]] = []

    for _ in range(int(max_iters)):
        edges = _bin_edges(p, bins)
        bin_idx = np.digitize(p, edges[1:-1], right=False)
        offsets: Dict[Tuple[str, int], float] = {}
        for g in groups:
            g_mask = a == g
            for b in range(int(bins)):
                cell = g_mask & (bin_idx == b)
                n = int(cell.sum())
                if n < int(min_cell_n):
                    continue
                resid = y_val[cell] - p[cell]
                gap = float(np.mean(resid))
                if abs(gap) <= float(alpha):
                    continue
                se = float(np.std(resid, ddof=1) / np.sqrt(n)) if n > 1 else np.inf
                if abs(gap) <= float(z_guard) * se:
                    continue
                offsets[(str(g), b)] = gap
        if not offsets:
            break
        for (g, b), off in offsets.items():
            cell = (a == g) & (bin_idx == b)
            p[cell] = np.clip(p[cell] + off, _EPS, 1.0 - _EPS)
        patches.append((edges, offsets))
    return patches, p


def apply_multicalibration(
    p: np.ndarray,
    A: pd.Series,
    patches: List[Tuple[np.ndarray, Dict[Tuple[str, int], float]]],
) -> np.ndarray:
    out = np.asarray(p, dtype=float).copy()
    a = A.astype(str).to_numpy()
    for edges, offsets in patches:
        bin_idx = np.digitize(out, edges[1:-1], right=False)
        for (g, b), off in offsets.items():
            cell = (a == g) & (bin_idx == b)
            if cell.any():
                out[cell] = np.clip(out[cell] + off, _EPS, 1.0 - _EPS)
    return out


# ---------------------------------------------------------------------------
# Strategy entry point
# ---------------------------------------------------------------------------

def apply_multicalib_strategy(
    ctx: MethodContext,
    method: str,
    params: Dict[str, Any],
    p_val: Any,
    p_test: Any,
    yhat_val: Any,
    yhat_test: Any,
    deferred_masks: dict[str, Optional[Any]],
) -> Optional[MethodResult]:
    if method not in {"postproc_multiaccuracy", "postproc_multicalib"}:
        return None

    ds = ctx.ds
    p_val = np.asarray(p_val, dtype=float)
    p_test = np.asarray(p_test, dtype=float)
    y_val = ds.y_val.to_numpy(dtype=int)

    if method == "postproc_multiaccuracy":
        auditor = str(params.get("auditor", "tree")).lower()
        eta = float(params.get("eta", 0.5))
        alpha = float(params.get("alpha", 5e-3))
        max_iters = int(params.get("max_iters", 20))
        features = str(params.get("features", "x_plus_a")).lower()
        if features not in {"x", "x_plus_a"}:
            raise ValueError(f"Unknown features '{features}' (x|x_plus_a)")

        Phi_val = _to_dense(ctx.X_val_transformed)
        Phi_test = _to_dense(ctx.X_test_transformed)
        if features == "x_plus_a":
            a_order = [str(v) for v in ds.A_values]
            def onehot(A: pd.Series) -> np.ndarray:
                a = A.astype(str).to_numpy()
                return np.stack([(a == g).astype(float) for g in a_order], axis=1)
            Phi_val = np.hstack([Phi_val, onehot(ds.A_val)])
            Phi_test = np.hstack([Phi_test, onehot(ds.A_test)])

        auditors, new_p_val = fit_multiaccuracy(
            p_val, y_val, Phi_val,
            auditor=auditor, eta=eta, alpha=alpha, max_iters=max_iters, seed=int(ctx.seed),
        )
        new_p_test = apply_multiaccuracy(p_test, Phi_test, auditors, eta=eta)
        params.setdefault("auditor", auditor)
        params.setdefault("eta", eta)
        params.setdefault("alpha", alpha)
        params.setdefault("max_iters", max_iters)
        params.setdefault("features", features)
        params.setdefault("n_boost_rounds", len(auditors))
        # X-only auditors deploy without observed A; including A requires it.
        params.setdefault("deploy_requires_A", features == "x_plus_a")

    else:  # postproc_multicalib
        bins = int(params.get("bins", 10))
        alpha = float(params.get("alpha", 0.02))
        min_cell_n = int(params.get("min_cell_n", 50))
        max_iters = int(params.get("max_iters", 30))
        z_guard = float(params.get("z_guard", 2.0))
        patches, new_p_val = fit_multicalibration(
            p_val, y_val, ds.A_val,
            bins=bins, alpha=alpha, min_cell_n=min_cell_n, max_iters=max_iters,
            z_guard=z_guard, seed=int(ctx.seed),
        )
        new_p_test = apply_multicalibration(p_test, ds.A_test, patches)
        params.setdefault("bins", bins)
        params.setdefault("alpha", alpha)
        params.setdefault("min_cell_n", min_cell_n)
        params.setdefault("max_iters", max_iters)
        params.setdefault("z_guard", z_guard)
        params.setdefault("n_patch_rounds", len(patches))
        params.setdefault("n_patches", int(sum(len(o) for _, o in patches)))
        params.setdefault("deploy_requires_A", True)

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

    new_yhat_val = (new_p_val >= thr).astype(int)
    new_yhat_test = (new_p_test >= thr).astype(int)
    return MethodResult(
        new_p_val, new_p_test, new_yhat_val, new_yhat_test,
        None, None, None, None, deferred_masks, params,
    )
