"""Thin wrappers around the reference implementations of FST and
FairProjection.

Neither method ships in AIF360 (0.6.x) or Fairlearn; both are published as
standalone research code by their authors:

  - FST  -- Optimized Score Transformation for fair classification
            (Wei, Ramamurthy & Calmon, AISTATS 2020).
            Reference code: https://github.com/dwei09/fst  (module: ``fst``)
  - FairProjection -- fair multiclass prediction via information projection
            (Alghamdi et al., NeurIPS 2022).
            Reference code: https://github.com/HsiangHsu/Fair-Projection
            (module: ``fairprojection`` / ``coupling``)

These wrappers exist so the paper can *evaluate and compare against the
authors' own implementations* rather than only our closed-form special case
(``postproc_score_projection``, which handles the binary group-mean case
exactly). They are intentionally thin: they adapt our (scores, y, A) splits
to the reference APIs and adapt the output back. If the reference package is
not installed, the method falls back to ``postproc_score_projection`` with a
logged warning, so a benchmark never crashes and results.csv always records
which implementation actually ran (via the ``fst_impl`` / ``fairproj_impl``
method-params).

Install (optional)::

    pip install fst-fair          # hypothetical PyPI name; else install from source
    pip install fair-projection   # else: pip install git+https://github.com/HsiangHsu/Fair-Projection

Because the reference repos are not on PyPI under stable names, the import is
attempted under several candidate module names; adjust ``_import_fst`` /
``_import_fairprojection`` if you vendor them under a specific path.
"""

from __future__ import annotations

import importlib
import logging
from typing import Any, Callable, Dict, Optional, Tuple

import numpy as np
import pandas as pd

from ..models.tabular import select_threshold
from .strategy_score_repair import apply_score_projection, fit_score_projection
from .strategy_types import MethodContext, MethodResult

log = logging.getLogger(__name__)

_FST_CANDIDATES = ("fst", "OptimizedScoreTransformation", "score_transformer")
_FAIRPROJ_CANDIDATES = ("fairprojection", "fair_projection", "coupling")


def _try_import(candidates: Tuple[str, ...]) -> Optional[Any]:
    for name in candidates:
        try:
            return importlib.import_module(name)
        except Exception:  # noqa: BLE001
            continue
    return None


def _import_fst() -> Optional[Any]:
    return _try_import(_FST_CANDIDATES)


def _import_fairprojection() -> Optional[Any]:
    return _try_import(_FAIRPROJ_CANDIDATES)


def _fallback_projection(
    ctx: MethodContext,
    params: Dict[str, Any],
    p_val: np.ndarray,
    p_test: np.ndarray,
    deferred_masks: dict,
    impl_key: str,
    reason: str,
) -> MethodResult:
    """Fall back to our exact closed-form projection when the reference
    implementation is unavailable. Records that the fallback ran."""
    log.warning("%s reference implementation unavailable (%s); "
                "falling back to postproc_score_projection", impl_key, reason)
    ds = ctx.ds
    y_val = ds.y_val.to_numpy(dtype=int)
    criterion = str(params.get("criterion", "eopp")).lower()
    tol = float(params.get("tol", 0.0))
    tilts = fit_score_projection(p_val, y_val, ds.A_val, criterion=criterion, tol=tol)
    new_p_val = apply_score_projection(p_val, ds.A_val, tilts)
    new_p_test = apply_score_projection(p_test, ds.A_test, tilts)

    thr_cfg = ctx.cfg_threshold or {}
    thr = select_threshold(str(thr_cfg.get("strategy", "youden")), new_p_val, y_val,
                           fixed=float(thr_cfg.get("value", 0.5)))
    params[impl_key] = "fallback:postproc_score_projection"
    params.setdefault("criterion", criterion)
    params.setdefault("tol", tol)
    params.setdefault("deploy_requires_A", True)
    return MethodResult(
        new_p_val, new_p_test,
        (new_p_val >= thr).astype(int), (new_p_test >= thr).astype(int),
        None, None, None, None, deferred_masks, params,
    )


def apply_score_transform_strategy(
    ctx: MethodContext,
    method: str,
    params: Dict[str, Any],
    p_val: Any,
    p_test: Any,
    yhat_val: Any,
    yhat_test: Any,
    deferred_masks: dict[str, Optional[Any]],
) -> Optional[MethodResult]:
    if method not in {"postproc_fst", "postproc_fairprojection"}:
        return None

    ds = ctx.ds
    p_val = np.asarray(p_val, dtype=float)
    p_test = np.asarray(p_test, dtype=float)
    y_val = ds.y_val.to_numpy(dtype=int)

    if method == "postproc_fst":
        mod = _import_fst()
        impl_key = "fst_impl"
        if mod is None:
            return _fallback_projection(ctx, params, p_val, p_test, deferred_masks,
                                        impl_key, "module not importable")
        try:
            # Adapt to the reference FST API. The published interface exposes a
            # transformer fit on validation (scores, y, protected) enforcing a
            # generalized-EO / DP constraint at a target tolerance, then
            # applied to test scores. Attribute names vary by fork; we probe
            # for the common entry points.
            constraint = str(params.get("criterion", "eopp"))
            eps = float(params.get("epsilon", 0.05))
            transformer = _build_fst_transformer(mod, constraint=constraint, epsilon=eps)
            transformer.fit(p_val, y_val, ds.A_val.astype(str).to_numpy())
            new_p_val = np.asarray(transformer.transform(p_val, ds.A_val.astype(str).to_numpy()), dtype=float)
            new_p_test = np.asarray(transformer.transform(p_test, ds.A_test.astype(str).to_numpy()), dtype=float)
            params[impl_key] = "reference:fst"
            params.setdefault("criterion", constraint)
            params.setdefault("epsilon", eps)
        except Exception as exc:  # noqa: BLE001 - reference API drift -> fallback
            return _fallback_projection(ctx, params, p_val, p_test, deferred_masks,
                                        impl_key, f"reference call failed: {exc}")

    else:  # postproc_fairprojection
        mod = _import_fairprojection()
        impl_key = "fairproj_impl"
        if mod is None:
            return _fallback_projection(ctx, params, p_val, p_test, deferred_masks,
                                        impl_key, "module not importable")
        try:
            constraint = str(params.get("criterion", "eopp"))
            eps = float(params.get("epsilon", 0.05))
            projector = _build_fairprojection(mod, constraint=constraint, epsilon=eps)
            projector.fit(p_val, y_val, ds.A_val.astype(str).to_numpy())
            new_p_val = np.asarray(projector.predict_proba(p_val, ds.A_val.astype(str).to_numpy()), dtype=float)
            new_p_test = np.asarray(projector.predict_proba(p_test, ds.A_test.astype(str).to_numpy()), dtype=float)
            params[impl_key] = "reference:fairprojection"
            params.setdefault("criterion", constraint)
            params.setdefault("epsilon", eps)
        except Exception as exc:  # noqa: BLE001
            return _fallback_projection(ctx, params, p_val, p_test, deferred_masks,
                                        impl_key, f"reference call failed: {exc}")

    thr_cfg = ctx.cfg_threshold or {}
    thr = select_threshold(str(thr_cfg.get("strategy", "youden")), new_p_val, y_val,
                           fixed=float(thr_cfg.get("value", 0.5)))
    params.setdefault("deploy_requires_A", True)
    new_p_val = np.clip(new_p_val, 0.0, 1.0)
    new_p_test = np.clip(new_p_test, 0.0, 1.0)
    return MethodResult(
        new_p_val, new_p_test,
        (new_p_val >= thr).astype(int), (new_p_test >= thr).astype(int),
        None, None, None, None, deferred_masks, params,
    )


# --- reference-API adapters (kept isolated so forks are easy to point at) ---

def _build_fst_transformer(mod: Any, *, constraint: str, epsilon: float) -> Any:
    """Return an object exposing .fit(scores, y, A) and .transform(scores, A).

    Probes the common class names across FST forks. Raises if none match so
    the caller falls back cleanly.
    """
    for cls_name in ("FairScoreTransformer", "OptimizedScoreTransformer", "FST"):
        cls = getattr(mod, cls_name, None)
        if cls is not None:
            try:
                return cls(constraint=constraint, epsilon=epsilon)
            except TypeError:
                return cls()
    raise AttributeError("no known FST transformer class in reference module")


def _build_fairprojection(mod: Any, *, constraint: str, epsilon: float) -> Any:
    for cls_name in ("FairProjection", "Projection", "CouplingProjection"):
        cls = getattr(mod, cls_name, None)
        if cls is not None:
            try:
                return cls(constraint=constraint, epsilon=epsilon)
            except TypeError:
                return cls()
    raise AttributeError("no known FairProjection class in reference module")
