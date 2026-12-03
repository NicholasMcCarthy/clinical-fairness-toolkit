from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np

from .hparam_search import Candidate, select_best_candidate
from .inference_cf import (
    cf_sensitivity_delta,
    cf_swap_majority,
    cf_worstcase_min,
    mix_logits_with_weights,
    mix_with_weights,
    softmin_with_weights,
    stack_scores,
)
from ..metrics.fairness import fairness_metrics
from ..metrics.utility import utility_metrics

from .strategy_types import MethodContext, MethodResult


def apply_counterfactual_strategy(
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

    if method == "cf_swap":
        out_val = cf_swap_majority(ctx.predict_proba_with_A, ds.X_val, A_train=ds.A_train, sensitive_name=ds.sensitive_name)
        out_test = cf_swap_majority(ctx.predict_proba_with_A, ds.X_test, A_train=ds.A_train, sensitive_name=ds.sensitive_name)
        p_val = out_val.p
        p_test = out_test.p
        p_by_a_val = out_val.p_by_a
        p_by_a_test = out_test.p_by_a
        delta_val = cf_sensitivity_delta(p_by_a_val)
        delta_test = cf_sensitivity_delta(p_by_a_test)
        yhat_val = (p_val >= ctx.thr).astype(int)
        yhat_test = (p_test >= ctx.thr).astype(int)
        return MethodResult(p_val, p_test, yhat_val, yhat_test, delta_val, delta_test, p_by_a_val, p_by_a_test, deferred_masks, params)

    if method == "cf_avg":
        weights = str(params.get("weights", params.get("weight_source", "uniform"))).lower()
        use_logits = bool(params.get("use_logits", False))
        p_by_a_val = ctx.ensure_p_by_a("val")
        p_by_a_test = ctx.ensure_p_by_a("test")
        scores_val = stack_scores(p_by_a_val, ctx.weight_order)
        scores_test = stack_scores(p_by_a_test, ctx.weight_order)

        if weights == "learned":
            # Learned weights: delegate to the learned sub-handler below
            pass
        else:
            weight_source = weights
            temperature = float(params.get("temperature", 1.0)) if weights == "conditional" else None
            weights_val = ctx.build_weight_matrix("val", weight_source, temperature, None)
            weights_test = ctx.build_weight_matrix("test", weight_source, temperature, None)
            if weights == "conditional":
                params.setdefault("weight_source", weight_source)
                params.setdefault("temperature", temperature)

            if use_logits:
                p_val = mix_logits_with_weights(scores_val, weights_val)
                p_test = mix_logits_with_weights(scores_test, weights_test)
            else:
                p_val = mix_with_weights(scores_val, weights_val)
                p_test = mix_with_weights(scores_test, weights_test)

            yhat_val = (p_val >= ctx.thr).astype(int)
            yhat_test = (p_test >= ctx.thr).astype(int)
            delta_val = cf_sensitivity_delta(p_by_a_val)
            delta_test = cf_sensitivity_delta(p_by_a_test)
            return MethodResult(p_val, p_test, yhat_val, yhat_test, delta_val, delta_test, p_by_a_val, p_by_a_test, deferred_masks, params)

    if method == "cf_dro_kl":
        p_by_a_val = ctx.ensure_p_by_a("val")
        p_by_a_test = ctx.ensure_p_by_a("test")
        scores_val = stack_scores(p_by_a_val, ctx.weight_order)
        scores_test = stack_scores(p_by_a_test, ctx.weight_order)
        weight_source = params.get("weight_source", "empirical")
        tau = float(params.get("tau", 0.1))
        weights_val = ctx.build_weight_matrix("val", weight_source, None, None)
        weights_test = ctx.build_weight_matrix("test", weight_source, None, None)
        p_val = softmin_with_weights(scores_val, weights_val, tau)
        p_test = softmin_with_weights(scores_test, weights_test, tau)
        params.setdefault("weight_source", weight_source)
        params.setdefault("tau", tau)
        yhat_val = (p_val >= ctx.thr).astype(int)
        yhat_test = (p_test >= ctx.thr).astype(int)
        delta_val = cf_sensitivity_delta(p_by_a_val)
        delta_test = cf_sensitivity_delta(p_by_a_test)
        return MethodResult(p_val, p_test, yhat_val, yhat_test, delta_val, delta_test, p_by_a_val, p_by_a_test, deferred_masks, params)

    if method == "cf_worstcase_min":
        p_by_a_val = ctx.ensure_p_by_a("val")
        p_by_a_test = ctx.ensure_p_by_a("test")
        p_val = cf_worstcase_min(p_by_a_val)
        p_test = cf_worstcase_min(p_by_a_test)
        yhat_val = (p_val >= ctx.thr).astype(int)
        yhat_test = (p_test >= ctx.thr).astype(int)
        delta_val = cf_sensitivity_delta(p_by_a_val)
        delta_test = cf_sensitivity_delta(p_by_a_test)
        return MethodResult(p_val, p_test, yhat_val, yhat_test, delta_val, delta_test, p_by_a_val, p_by_a_test, deferred_masks, params)

    if method == "cf_sensitivity":
        p_by_a_val = ctx.ensure_p_by_a("val")
        p_by_a_test = ctx.ensure_p_by_a("test")
        delta_val = cf_sensitivity_delta(p_by_a_val)
        delta_test = cf_sensitivity_delta(p_by_a_test)
        return MethodResult(p_val, p_test, yhat_val, yhat_test, delta_val, delta_test, p_by_a_val, p_by_a_test, deferred_masks, params)

    if method == "cf_dro_kl_constrained":
        if not ctx.include_sensitive:
            raise RuntimeError("cf_dro_kl_constrained requires include_sensitive=true")
        p_by_a_val = ctx.ensure_p_by_a("val")
        p_by_a_test = ctx.ensure_p_by_a("test")
        scores_val = stack_scores(p_by_a_val, ctx.weight_order)
        scores_test = stack_scores(p_by_a_test, ctx.weight_order)

        y_val_np = ds.y_val.to_numpy(dtype=int)
        base_metrics = utility_metrics(y_val_np, p_val, (p_val >= ctx.thr).astype(int), decision_threshold=ctx.thr)
        target_metric = str(params.get("target_metric", "auroc")).lower()
        metric_base = float(base_metrics.get(target_metric, np.nan))
        eps = float(params.get("epsilon", 0.02))
        target_value = params.get("target_value")
        tau_max = float(params.get("tau_max", 0.2))
        tau_min = float(params.get("tau_min", 1e-5))
        search_steps = int(params.get("search_steps", 12))

        weights_val_emp = ctx.build_weight_matrix("val", "empirical", None, None)
        weights_test_emp = ctx.build_weight_matrix("test", "empirical", None, None)

        if target_value is None:
            threshold_utility = metric_base - eps
        else:
            threshold_utility = float(target_value)

        def evaluate_tau(tau: float) -> tuple[Candidate, Any, Any, Any, Any]:
            p_val_tau = softmin_with_weights(scores_val, weights_val_emp, tau)
            p_test_tau = softmin_with_weights(scores_test, weights_test_emp, tau)
            yhat_val_tau = (p_val_tau >= ctx.thr).astype(int)
            yhat_test_tau = (p_test_tau >= ctx.thr).astype(int)
            um = utility_metrics(y_val_np, p_val_tau, yhat_val_tau, decision_threshold=ctx.thr)
            fm = fairness_metrics(y_val_np, p_val_tau, yhat_val_tau, ds.A_val)
            cand = Candidate(
                param=tau,
                utility=float(um.get(target_metric, np.nan)),
                fairness=float(fm.get("eopp_gap", np.inf)),
            )
            return cand, p_val_tau, p_test_tau, yhat_val_tau, yhat_test_tau

        feasible = None
        hi = tau_max
        for _ in range(12):
            cand, pv, pt, yv_c, yt_c = evaluate_tau(hi)
            if np.isfinite(cand.utility) and cand.utility >= threshold_utility:
                feasible = (cand, pv, pt, yv_c, yt_c)
                break
            hi *= 0.5
            if hi < tau_min:
                break

        if feasible is None:
            params["tau_selected"] = None
            params.setdefault("target_metric", target_metric)
            if target_value is None:
                params["epsilon"] = eps
            else:
                params["target_value"] = float(target_value)
            return MethodResult(p_val, p_test, yhat_val, yhat_test, None, None, None, None, deferred_masks, params)

        best_cand, best_pv, best_pt, best_yv, best_yt = feasible
        lo = 0.0
        for _ in range(search_steps):
            mid = 0.5 * (lo + hi)
            if mid < tau_min:
                break
            cand_mid, pv_mid, pt_mid, yv_mid, yt_mid = evaluate_tau(mid)
            if np.isfinite(cand_mid.utility) and cand_mid.utility >= threshold_utility:
                lo = mid
                if cand_mid.fairness < best_cand.fairness - 1e-6:
                    best_cand = cand_mid
                    best_pv, best_pt, best_yv, best_yt = pv_mid, pt_mid, yv_mid, yt_mid
            else:
                hi = mid

        tau_selected = float(best_cand.param)
        params.setdefault("tau_selected", tau_selected)
        params.setdefault("target_metric", target_metric)
        if target_value is None:
            params.setdefault("epsilon", eps)
        else:
            params.setdefault("target_value", float(target_value))
        params.setdefault("tau_max", tau_max)
        params.setdefault("tau_min", tau_min)
        params.setdefault("search_steps", search_steps)
        p_val = best_pv
        p_test = best_pt
        yhat_val = best_yv
        yhat_test = best_yt
        delta_val = cf_sensitivity_delta(p_by_a_val)
        delta_test = cf_sensitivity_delta(p_by_a_test)
        return MethodResult(p_val, p_test, yhat_val, yhat_test, delta_val, delta_test, p_by_a_val, p_by_a_test, deferred_masks, params)

    if method == "cf_avg" and str(params.get("weights", "")).lower() == "learned":
        if not ctx.include_sensitive:
            raise RuntimeError("cf_avg with weights=learned requires include_sensitive=true")
        p_by_a_val = ctx.ensure_p_by_a("val")
        p_by_a_test = ctx.ensure_p_by_a("test")
        scores_val = stack_scores(p_by_a_val, ctx.weight_order)
        scores_test = stack_scores(p_by_a_test, ctx.weight_order)
        y_val_np = ds.y_val.to_numpy(dtype=int)
        auroc_base = float(
            utility_metrics(y_val_np, p_val, (p_val >= ctx.thr).astype(int), decision_threshold=ctx.thr).get("auroc", np.nan)
        )
        eps = float(params.get("epsilon", 0.02))
        budget = int(params.get("search_budget", 32))
        rng = np.random.default_rng(ctx.seed)

        candidates: List[Candidate] = []
        weight_vectors: List[Any] = []
        for _ in range(max(1, budget)):
            raw = rng.normal(size=len(ctx.weight_order))
            w = np.exp(raw - raw.max())
            w = w / w.sum()
            p_val_cand = scores_val @ w
            yhat_val_cand = (p_val_cand >= ctx.thr).astype(int)
            um = utility_metrics(y_val_np, p_val_cand, yhat_val_cand, decision_threshold=ctx.thr)
            fm = fairness_metrics(y_val_np, p_val_cand, yhat_val_cand, ds.A_val)
            candidates.append(Candidate(param=w, utility=float(um.get("auroc", np.nan)), fairness=float(fm.get("eopp_gap", np.inf))))
            weight_vectors.append(w)

        best = select_best_candidate(candidates, baseline_utility=auroc_base, epsilon=eps)
        if best is None:
            params["weights"] = None
            params["epsilon"] = eps
            weights_val = ctx.build_weight_matrix("val", "empirical", None, None)
            weights_test = ctx.build_weight_matrix("test", "empirical", None, None)
            p_val = mix_with_weights(scores_val, weights_val)
            p_test = mix_with_weights(scores_test, weights_test)
        else:
            w = np.asarray(best.param, dtype=float)
            params.setdefault("epsilon", eps)
            params.setdefault("weights", w.tolist())
            p_val = scores_val @ w
            p_test = scores_test @ w

        yhat_val = (p_val >= ctx.thr).astype(int)
        yhat_test = (p_test >= ctx.thr).astype(int)
        delta_val = cf_sensitivity_delta(p_by_a_val)
        delta_test = cf_sensitivity_delta(p_by_a_test)
        return MethodResult(p_val, p_test, yhat_val, yhat_test, delta_val, delta_test, p_by_a_val, p_by_a_test, deferred_masks, params)

    return None
