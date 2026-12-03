from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np

from .inference_cf import cf_sensitivity_delta
from .threshold_postproc import (
    apply_cost_sensitive_threshold,
    apply_group_thresholds,
    apply_randomized_demographic_parity,
    fit_dp_slack_opt_thresholds,
    fit_dp_slack_thresholds,
    fit_eodds_slack_opt_thresholds,
    fit_eodds_slack_thresholds,
    fit_eo_slack_opt_thresholds,
    fit_eo_slack_thresholds,
    fit_eopp_thresholds,
    fit_equal_opportunity_thresholds,
    fit_equalized_odds_thresholds,
    fit_group_selection_rate_thresholds,
    fit_min_npv_thresholds,
    fit_min_ppv_thresholds,
    fit_min_sensitivity_thresholds,
    fit_min_specificity_thresholds,
)

from .strategy_types import MethodContext, MethodResult


def apply_postproc_strategy(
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
    y_val_np = ds.y_val.to_numpy(dtype=int)

    if method == "thresh_eopp":
        gt = fit_eopp_thresholds(p_val, y_val_np, ds.A_val)
        yhat_val = apply_group_thresholds(p_val, ds.A_val, gt)
        yhat_test = apply_group_thresholds(p_test, ds.A_test, gt)
        return MethodResult(p_val, p_test, yhat_val, yhat_test, None, None, None, None, deferred_masks, params)

    if method == "thresh_dp":
        target_rate = float(params.get("target_rate", float(np.mean(yhat_val))))
        gt = fit_group_selection_rate_thresholds(p_val, ds.A_val, target_rate=target_rate)
        yhat_val = apply_group_thresholds(p_val, ds.A_val, gt)
        yhat_test = apply_group_thresholds(p_test, ds.A_test, gt)
        params.setdefault("target_rate", target_rate)
        return MethodResult(p_val, p_test, yhat_val, yhat_test, None, None, None, None, deferred_masks, params)

    if method == "thresh_delta_aware":
        if not ctx.include_sensitive:
            raise RuntimeError("thresh_delta_aware requires include_sensitive=true")

        p_by_a_val = ctx.ensure_p_by_a("val")
        p_by_a_test = ctx.ensure_p_by_a("test")
        delta_val = cf_sensitivity_delta(p_by_a_val)
        delta_test = cf_sensitivity_delta(p_by_a_test)

        mode = str(params.get("mode", "linear")).lower()
        alpha = float(params.get("alpha", 0.15))
        q_low = float(params.get("q_low", 0.10))
        q_high = float(params.get("q_high", 0.90))
        center_q = float(params.get("center_q", 0.50))
        thr_min = float(params.get("thr_min", 0.01))
        thr_max = float(params.get("thr_max", 0.99))
        thr_base = float(ctx.thr)

        q_low = float(np.clip(q_low, 0.0, 1.0))
        q_high = float(np.clip(q_high, 0.0, 1.0))
        center_q = float(np.clip(center_q, 0.0, 1.0))
        if q_high < q_low:
            q_low, q_high = q_high, q_low

        d_center = float(np.quantile(delta_val, center_q)) if delta_val.size else 0.0
        d_scale = float(np.quantile(delta_val, q_high) - np.quantile(delta_val, q_low)) if delta_val.size else 1.0
        d_scale = float(max(d_scale, 1e-9))

        def adjusted_thresholds(delta: Any) -> Any:
            if mode == "step":
                q = float(params.get("delta_quantile", 0.80))
                q = float(np.clip(q, 0.0, 1.0))
                d_cut = float(np.quantile(delta_val, q)) if delta_val.size else 0.0
                thr_hi = float(np.clip(thr_base + abs(alpha), thr_min, thr_max))
                thr_lo = float(np.clip(thr_base - abs(alpha) * 0.0, thr_min, thr_max))
                return np.where(delta > d_cut, thr_hi, thr_lo).astype(float)

            z = (delta.astype(float) - d_center) / d_scale
            thr = thr_base + alpha * z
            return np.clip(thr, thr_min, thr_max)

        thr_val = adjusted_thresholds(delta_val)
        thr_test = adjusted_thresholds(delta_test)
        yhat_val = (p_val >= thr_val).astype(int)
        yhat_test = (p_test >= thr_test).astype(int)

        params.setdefault("mode", mode)
        params.setdefault("alpha", alpha)
        params.setdefault("q_low", q_low)
        params.setdefault("q_high", q_high)
        params.setdefault("center_q", center_q)
        params.setdefault("thr_min", thr_min)
        params.setdefault("thr_max", thr_max)
        params.setdefault("delta_center", d_center)
        params.setdefault("delta_scale", d_scale)
        return MethodResult(p_val, p_test, yhat_val, yhat_test, delta_val, delta_test, p_by_a_val, p_by_a_test, deferred_masks, params)

    if method == "postproc_dp_randomized":
        target_rate = float(params.get("target_rate", float(np.mean(yhat_val))))
        yhat_val = apply_randomized_demographic_parity(p_val, ds.A_val, target_rate=target_rate, seed=ctx.seed)
        yhat_test = apply_randomized_demographic_parity(p_test, ds.A_test, target_rate=target_rate, seed=ctx.seed + 1)
        params.setdefault("target_rate", target_rate)
        return MethodResult(p_val, p_test, yhat_val, yhat_test, None, None, None, None, deferred_masks, params)

    if method == "postproc_eopp_randomized":
        mode = params.get("target_mode", "max")
        target_value = params.get("target_value")
        gt = fit_equal_opportunity_thresholds(
            p_val,
            y_val_np,
            ds.A_val,
            mode=str(mode),
            target_value=None if target_value is None else float(target_value),
        )
        yhat_val = apply_group_thresholds(p_val, ds.A_val, gt)
        yhat_test = apply_group_thresholds(p_test, ds.A_test, gt)
        params.setdefault("target_mode", mode)
        if target_value is not None:
            params.setdefault("target_value", float(target_value))
        return MethodResult(p_val, p_test, yhat_val, yhat_test, None, None, None, None, deferred_masks, params)

    if method == "postproc_eodds_randomized":
        mode = str(params.get("mode", "mean"))
        gt = fit_equalized_odds_thresholds(
            p_val,
            y_val_np,
            ds.A_val,
            mode=mode,
        )
        yhat_val = apply_group_thresholds(p_val, ds.A_val, gt)
        yhat_test = apply_group_thresholds(p_test, ds.A_test, gt)
        params.setdefault("mode", mode)
        return MethodResult(p_val, p_test, yhat_val, yhat_test, None, None, None, None, deferred_masks, params)

    if method == "postproc_min_sensitivity":
        min_tpr = float(params.get("min_tpr", 0.9))
        gt = fit_min_sensitivity_thresholds(p_val, y_val_np, ds.A_val, min_tpr=min_tpr)
        yhat_val = apply_group_thresholds(p_val, ds.A_val, gt)
        yhat_test = apply_group_thresholds(p_test, ds.A_test, gt)
        params.setdefault("min_tpr", min_tpr)
        return MethodResult(p_val, p_test, yhat_val, yhat_test, None, None, None, None, deferred_masks, params)

    if method == "postproc_eopp_slack":
        slack = float(params.get("slack", 0.05))
        min_tpr = params.get("min_tpr")
        gt = fit_eo_slack_thresholds(
            p_val,
            y_val_np,
            ds.A_val,
            slack=slack,
            min_tpr=None if min_tpr is None else float(min_tpr),
        )
        yhat_val = apply_group_thresholds(p_val, ds.A_val, gt)
        yhat_test = apply_group_thresholds(p_test, ds.A_test, gt)
        params.setdefault("slack", slack)
        if min_tpr is not None:
            params.setdefault("min_tpr", float(min_tpr))
        return MethodResult(p_val, p_test, yhat_val, yhat_test, None, None, None, None, deferred_masks, params)

    if method == "postproc_eopp_slack_opt":
        slack = float(params.get("slack", 0.05))
        opt_metric = str(params.get("opt_metric", "sensitivity"))
        min_tpr = params.get("min_tpr")
        gt, info = fit_eo_slack_opt_thresholds(
            p_val,
            y_val_np,
            ds.A_val,
            slack=slack,
            opt_metric=opt_metric,
            min_tpr=None if min_tpr is None else float(min_tpr),
        )
        yhat_val = apply_group_thresholds(p_val, ds.A_val, gt)
        yhat_test = apply_group_thresholds(p_test, ds.A_test, gt)
        params.setdefault("slack", slack)
        params.setdefault("opt_metric", info.get("opt_metric", opt_metric))
        if min_tpr is not None:
            params.setdefault("min_tpr", float(min_tpr))
        if info:
            params.setdefault("feasible_all", info.get("feasible_all"))
            params.setdefault("feasible_groups", info.get("feasible_groups"))
            params.setdefault("total_groups", info.get("total_groups"))
            if "max_violation" in info:
                params.setdefault("max_violation", info["max_violation"])
        return MethodResult(p_val, p_test, yhat_val, yhat_test, None, None, None, None, deferred_masks, params)

    if method == "postproc_eodds_slack":
        slack = float(params.get("slack", 0.05))
        fpr_slack = params.get("fpr_slack")
        min_tpr = params.get("min_tpr")
        gt = fit_eodds_slack_thresholds(
            p_val,
            y_val_np,
            ds.A_val,
            tpr_slack=slack,
            fpr_slack=None if fpr_slack is None else float(fpr_slack),
            min_tpr=None if min_tpr is None else float(min_tpr),
        )
        yhat_val = apply_group_thresholds(p_val, ds.A_val, gt)
        yhat_test = apply_group_thresholds(p_test, ds.A_test, gt)
        params.setdefault("slack", slack)
        if fpr_slack is not None:
            params.setdefault("fpr_slack", float(fpr_slack))
        if min_tpr is not None:
            params.setdefault("min_tpr", float(min_tpr))
        return MethodResult(p_val, p_test, yhat_val, yhat_test, None, None, None, None, deferred_masks, params)

    if method == "postproc_eodds_slack_opt":
        slack = float(params.get("slack", 0.05))
        fpr_slack = params.get("fpr_slack")
        opt_metric = str(params.get("opt_metric", "sensitivity"))
        min_tpr = params.get("min_tpr")
        gt, info = fit_eodds_slack_opt_thresholds(
            p_val,
            y_val_np,
            ds.A_val,
            tpr_slack=slack,
            fpr_slack=None if fpr_slack is None else float(fpr_slack),
            opt_metric=opt_metric,
            min_tpr=None if min_tpr is None else float(min_tpr),
        )
        yhat_val = apply_group_thresholds(p_val, ds.A_val, gt)
        yhat_test = apply_group_thresholds(p_test, ds.A_test, gt)
        params.setdefault("slack", slack)
        params.setdefault("opt_metric", info.get("opt_metric", opt_metric))
        if fpr_slack is not None:
            params.setdefault("fpr_slack", float(fpr_slack))
        if min_tpr is not None:
            params.setdefault("min_tpr", float(min_tpr))
        if info:
            params.setdefault("feasible_all", info.get("feasible_all"))
            params.setdefault("feasible_groups", info.get("feasible_groups"))
            params.setdefault("total_groups", info.get("total_groups"))
            if "max_violation" in info:
                params.setdefault("max_violation", info["max_violation"])
        return MethodResult(p_val, p_test, yhat_val, yhat_test, None, None, None, None, deferred_masks, params)

    if method == "postproc_dp_slack":
        slack = float(params.get("slack", 0.05))
        gt = fit_dp_slack_thresholds(p_val, y_val_np, ds.A_val, slack=slack)
        yhat_val = apply_group_thresholds(p_val, ds.A_val, gt)
        yhat_test = apply_group_thresholds(p_test, ds.A_test, gt)
        params.setdefault("slack", slack)
        return MethodResult(p_val, p_test, yhat_val, yhat_test, None, None, None, None, deferred_masks, params)

    if method == "postproc_dp_slack_opt":
        slack = float(params.get("slack", 0.05))
        opt_metric = str(params.get("opt_metric", "sensitivity"))
        min_tpr = params.get("min_tpr")
        gt, info = fit_dp_slack_opt_thresholds(
            p_val,
            y_val_np,
            ds.A_val,
            slack=slack,
            opt_metric=opt_metric,
            min_tpr=None if min_tpr is None else float(min_tpr),
        )
        yhat_val = apply_group_thresholds(p_val, ds.A_val, gt)
        yhat_test = apply_group_thresholds(p_test, ds.A_test, gt)
        params.setdefault("slack", slack)
        params.setdefault("opt_metric", info.get("opt_metric", opt_metric))
        if min_tpr is not None:
            params.setdefault("min_tpr", float(min_tpr))
        if info:
            params.setdefault("feasible_all", info.get("feasible_all"))
            params.setdefault("feasible_groups", info.get("feasible_groups"))
            params.setdefault("total_groups", info.get("total_groups"))
            if "max_violation" in info:
                params.setdefault("max_violation", info["max_violation"])
        return MethodResult(p_val, p_test, yhat_val, yhat_test, None, None, None, None, deferred_masks, params)

    if method == "postproc_cost_sensitive":
        fn_cost = float(params.get("fn_cost", 5.0))
        fp_cost = float(params.get("fp_cost", 1.0))
        thr_cs = apply_cost_sensitive_threshold(p_val, ds.y_val.to_numpy(dtype=int), fn_cost=fn_cost, fp_cost=fp_cost)
        yhat_val = (p_val >= thr_cs).astype(int)
        yhat_test = (p_test >= thr_cs).astype(int)
        params.setdefault("fn_cost", fn_cost)
        params.setdefault("fp_cost", fp_cost)
        params.setdefault("cost_threshold", float(thr_cs))
        return MethodResult(p_val, p_test, yhat_val, yhat_test, None, None, None, None, deferred_masks, params)

    if method == "postproc_min_specificity":
        min_tnr = float(params.get("min_tnr", 0.95))
        gt = fit_min_specificity_thresholds(p_val, y_val_np, ds.A_val, min_tnr=min_tnr)
        yhat_val = apply_group_thresholds(p_val, ds.A_val, gt)
        yhat_test = apply_group_thresholds(p_test, ds.A_test, gt)
        params.setdefault("min_tnr", min_tnr)
        return MethodResult(p_val, p_test, yhat_val, yhat_test, None, None, None, None, deferred_masks, params)

    if method == "postproc_min_ppv":
        min_ppv = float(params.get("min_ppv", 0.8))
        gt = fit_min_ppv_thresholds(p_val, y_val_np, ds.A_val, min_ppv=min_ppv)
        yhat_val = apply_group_thresholds(p_val, ds.A_val, gt)
        yhat_test = apply_group_thresholds(p_test, ds.A_test, gt)
        params.setdefault("min_ppv", min_ppv)
        return MethodResult(p_val, p_test, yhat_val, yhat_test, None, None, None, None, deferred_masks, params)

    if method == "postproc_min_npv":
        min_npv = float(params.get("min_npv", 0.95))
        gt = fit_min_npv_thresholds(p_val, y_val_np, ds.A_val, min_npv=min_npv)
        yhat_val = apply_group_thresholds(p_val, ds.A_val, gt)
        yhat_test = apply_group_thresholds(p_test, ds.A_test, gt)
        params.setdefault("min_npv", min_npv)
        return MethodResult(p_val, p_test, yhat_val, yhat_test, None, None, None, None, deferred_masks, params)

    return None
