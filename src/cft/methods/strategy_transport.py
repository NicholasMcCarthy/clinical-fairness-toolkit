"""Transport-based counterfactual methods (FlipTest-style).

The flip-based ``cf_*`` methods hold all non-sensitive features fixed while
substituting the sensitive attribute -- a ceteris-paribus flip that assumes
A has no descendants among the other features. Under proxy leakage this
makes flip-based Delta a loose lower bound on attribute dependence: a model
that ignores its A input entirely but uses A-correlated proxies has
Delta(x) = 0 everywhere while remaining strongly attribute-dependent.

This module implements the Level-1 descendant-aware alternative: a
group-conditional optimal-transport map in feature space (Black, Yeom &
Fredrikson 2020, "FlipTest"), approximated per-feature by quantile matching
(the independent-coupling / comonotone approximation, cf. Feldman et al.
2015 applied in feature space). The transported counterfactual of x from
group g to group g' moves every non-frozen numeric feature to the same
within-group quantile in g', so A-correlated features move *with* the
attribute instead of being frozen.

Definitions:

- ``T_{g->g'}(x)_j = Q_{g',j}(F_{g,j}(x_j))`` for numeric feature j, with
  empirical CDF/quantile functions fitted on the training split.
- Categorical features and any feature listed in ``frozen_features`` are
  left unchanged (the practical stand-in for "non-descendants of A" --
  domain knowledge enters only here).
- ``delta_ot(x) = max_{g'} f(T(x), g') - min_{g'} f(T(x), g')`` where the
  observed group contributes the original score. This is the transport
  analogue of flip-Delta and is expected to dominate it whenever the
  A-probe AUC is high (proxy leakage present).

Deployment note: unlike flip-Delta (which never reads the observed
attribute), transport requires knowing the *source* group of each patient,
so all transport methods carry ``deploy_requires_A: true``.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from .strategy_types import MethodContext, MethodResult


class QuantileTransportMap:
    """Per-feature quantile transport between sensitive groups.

    Fitted on the training split; transports numeric, non-frozen columns.
    """

    def __init__(self, frozen_features: Optional[Sequence[str]] = None) -> None:
        self.frozen = set(frozen_features or [])
        self.sorted_: Dict[str, Dict[str, np.ndarray]] = {}
        self.numeric_cols_: List[str] = []
        self.groups_: List[str] = []

    def fit(self, X: pd.DataFrame, A: pd.Series) -> "QuantileTransportMap":
        a = A.astype(str).to_numpy()
        self.groups_ = sorted(np.unique(a).tolist())
        numeric = X.select_dtypes(include=[np.number]).columns.tolist()
        self.numeric_cols_ = [c for c in numeric if c not in self.frozen]
        for col in self.numeric_cols_:
            x = X[col].to_numpy(dtype=float)
            self.sorted_[col] = {}
            for g in self.groups_:
                vals = np.sort(x[a == g])
                if len(vals) >= 2:
                    self.sorted_[col][g] = vals
        return self

    def transport_frame(self, X: pd.DataFrame, from_group: str, to_group: str) -> pd.DataFrame:
        """Return a copy of X with numeric features moved g -> g'."""
        from_group, to_group = str(from_group), str(to_group)
        out = X.copy()
        if from_group == to_group:
            return out
        for col in self.numeric_cols_:
            per_group = self.sorted_.get(col, {})
            src = per_group.get(from_group)
            dst = per_group.get(to_group)
            if src is None or dst is None:
                continue  # group unseen/tiny at fit time -> leave feature
            x = out[col].to_numpy(dtype=float)
            u = np.searchsorted(src, x, side="right") / float(len(src))
            u = np.clip(u, 0.0, 1.0)
            out[col] = np.quantile(dst, u, method="linear")
        return out


def transported_counterfactual_scores(
    predict_fn: Callable[[pd.DataFrame, pd.Series], np.ndarray],
    X: pd.DataFrame,
    A_obs: pd.Series,
    a_values: Sequence[str],
    tmap: QuantileTransportMap,
    *,
    p_obs: Optional[np.ndarray] = None,
    sensitive_name: str = "A",
) -> Dict[str, np.ndarray]:
    """Score transported counterfactuals f(T_{g->g'}(x), g') for all g'.

    Returns a dict keyed by target group; each entry has one score per row.
    Rows whose observed group equals the target keep their observed score
    (supplied via ``p_obs`` or computed with the identity transport).
    """
    a_obs = A_obs.astype(str).to_numpy()
    n = len(X)
    out: Dict[str, np.ndarray] = {}
    if p_obs is None:
        p_obs = predict_fn(X, pd.Series(a_obs, index=X.index, name=sensitive_name))
    p_obs = np.asarray(p_obs, dtype=float)

    for target in [str(v) for v in a_values]:
        scores = np.array(p_obs, copy=True)
        for g in np.unique(a_obs):
            g = str(g)
            if g == target:
                continue
            mask = a_obs == g
            if not mask.any():
                continue
            X_t = tmap.transport_frame(X.loc[mask], g, target)
            A_t = pd.Series([target] * int(mask.sum()), index=X_t.index, name=sensitive_name)
            scores[mask] = np.asarray(predict_fn(X_t, A_t), dtype=float)
        out[target] = scores
    return out


def delta_from_scores(p_by_target: Dict[str, np.ndarray]) -> np.ndarray:
    mat = np.stack(list(p_by_target.values()), axis=0)
    return mat.max(axis=0) - mat.min(axis=0)


def compute_delta_ot(
    ctx: MethodContext,
    split: str,
    *,
    frozen_features: Optional[Sequence[str]] = None,
    tmap: Optional[QuantileTransportMap] = None,
) -> tuple[np.ndarray, Dict[str, np.ndarray], QuantileTransportMap]:
    """Convenience wrapper: transported counterfactual scores + delta_OT."""
    ds = ctx.ds
    if tmap is None:
        tmap = QuantileTransportMap(frozen_features).fit(ds.X_train, ds.A_train)
    if split == "val":
        X, A, p_obs = ds.X_val, ds.A_val, np.asarray(ctx.p_val, dtype=float)
    elif split == "test":
        X, A, p_obs = ds.X_test, ds.A_test, np.asarray(ctx.p_test, dtype=float)
    else:
        raise ValueError(f"Unknown split '{split}'")
    p_by_target = transported_counterfactual_scores(
        ctx.predict_proba_with_A,
        X,
        A,
        [str(v) for v in ds.A_values],
        tmap,
        p_obs=p_obs,
        sensitive_name=ds.sensitive_name,
    )
    return delta_from_scores(p_by_target), p_by_target, tmap


def apply_transport_strategy(
    ctx: MethodContext,
    method: str,
    params: Dict[str, Any],
    p_val: Any,
    p_test: Any,
    yhat_val: Any,
    yhat_test: Any,
    deferred_masks: dict[str, Optional[Any]],
) -> Optional[MethodResult]:
    if method != "cf_transport":
        return None

    ds = ctx.ds
    aggregate = str(params.get("aggregate", "avg")).lower()
    if aggregate not in {"avg", "min", "sensitivity"}:
        raise ValueError(f"Unknown cf_transport aggregate '{aggregate}' (avg|min|sensitivity)")
    weights = str(params.get("weights", "empirical")).lower()
    if weights not in {"empirical", "uniform"}:
        raise ValueError(f"Unknown cf_transport weights '{weights}' (empirical|uniform)")
    frozen = list(params.get("frozen_features", []) or [])

    tmap = QuantileTransportMap(frozen).fit(ds.X_train, ds.A_train)
    delta_val, p_by_val, _ = compute_delta_ot(ctx, "val", tmap=tmap)
    delta_test, p_by_test, _ = compute_delta_ot(ctx, "test", tmap=tmap)

    a_order = [str(v) for v in ds.A_values]
    if weights == "uniform":
        w = np.full(len(a_order), 1.0 / max(len(a_order), 1))
    else:
        counts = ds.A_train.astype(str).value_counts(normalize=True)
        w = counts.reindex(a_order).fillna(0.0).to_numpy(dtype=float)
        w = w / w.sum() if w.sum() > 0 else np.full(len(a_order), 1.0 / max(len(a_order), 1))

    def aggregate_scores(p_by: Dict[str, np.ndarray], p_obs: np.ndarray) -> np.ndarray:
        mat = np.stack([p_by[a] for a in a_order], axis=0)
        if aggregate == "avg":
            return np.einsum("g,gn->n", w, mat)
        if aggregate == "min":
            return mat.min(axis=0)
        return np.asarray(p_obs, dtype=float)  # sensitivity: keep observed

    new_p_val = aggregate_scores(p_by_val, p_val)
    new_p_test = aggregate_scores(p_by_test, p_test)
    new_yhat_val = (new_p_val >= ctx.thr).astype(int)
    new_yhat_test = (new_p_test >= ctx.thr).astype(int)

    params.setdefault("aggregate", aggregate)
    params.setdefault("weights", weights)
    params.setdefault("frozen_features", frozen)
    params.setdefault("n_transported_features", len(tmap.numeric_cols_))
    # Transport needs the observed source group per patient at inference.
    params.setdefault("deploy_requires_A", True)
    params.setdefault("delta_ot_val_mean", float(np.mean(delta_val)))
    params.setdefault("delta_ot_test_mean", float(np.mean(delta_test)))

    return MethodResult(
        new_p_val,
        new_p_test,
        new_yhat_val,
        new_yhat_test,
        delta_val,
        delta_test,
        p_by_val,
        p_by_test,
        deferred_masks,
        params,
    )
