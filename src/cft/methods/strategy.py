from __future__ import annotations

from typing import Any, Dict, Optional

from .strategy_counterfactual import apply_counterfactual_strategy
from .strategy_deferral import apply_deferral_strategy
from .strategy_external import apply_external_strategy
from .strategy_postproc import apply_postproc_strategy
from .strategy_score_repair import apply_score_repair_strategy
from .strategy_fairtransform import apply_score_transform_strategy
from .strategy_multicalib import apply_multicalib_strategy
from .strategy_transport import apply_transport_strategy
from .strategy_types import MethodContext, MethodResult


def apply_method_strategy(ctx: MethodContext) -> MethodResult:
    method = ctx.method
    params = dict(ctx.method_params)

    p_val = ctx.p_val
    p_test = ctx.p_test
    yhat_val = ctx.yhat_val
    yhat_test = ctx.yhat_test
    deferred_masks: dict[str, Optional[Any]] = {"val": None, "test": None}

    if method in {"postproc_dp", "postproc_eopp", "postproc_eodds"}:
        solver = str(params.get("solver", "slack_opt")).lower()
        params.setdefault("solver", solver)
        tol = params.get("tol")
        if tol is None:
            tol = params.get("slack")
        tol = float(tol) if tol is not None else None
        objective = params.get("objective")
        floor_metric = params.get("floor_metric")
        floor_value = params.get("floor_value")

        if params.get("cost_sensitive"):
            method = "postproc_cost_sensitive"
        elif floor_metric in {"specificity", "ppv", "npv"}:
            if floor_value is None:
                raise ValueError("floor_value is required when floor_metric is set")
            if floor_metric == "specificity":
                params["min_tnr"] = float(floor_value)
                method = "postproc_min_specificity"
            elif floor_metric == "ppv":
                params["min_ppv"] = float(floor_value)
                method = "postproc_min_ppv"
            else:
                params["min_npv"] = float(floor_value)
                method = "postproc_min_npv"
        else:
            if floor_metric in {"sensitivity", "recall", "tpr"} and floor_value is not None:
                params["min_tpr"] = float(floor_value)

            if solver == "threshold":
                if method == "postproc_dp":
                    if "target_rate" not in params:
                        raise ValueError("postproc_dp with solver=threshold requires target_rate")
                    method = "thresh_dp"
                elif method == "postproc_eopp":
                    method = "thresh_eopp"
                else:
                    raise ValueError("postproc_eodds does not support solver=threshold")
            elif solver == "randomized":
                method = "postproc_dp_randomized" if method == "postproc_dp" else (
                    "postproc_eopp_randomized" if method == "postproc_eopp" else "postproc_eodds_randomized"
                )
            elif solver in {"reject_error", "reject_error_opt", "slack_reject_error", "slack_reject_error_opt"}:
                if solver in {"reject_error", "reject_error_opt"}:
                    params.setdefault("slack", float(tol) if tol is not None else 0.0)
                else:
                    if tol is None:
                        tol = 0.05
                    params["slack"] = float(tol)
                    params.setdefault("tol", float(tol))
                if method == "postproc_dp":
                    method = {
                        "reject_error": "postproc_dp_reject_error",
                        "reject_error_opt": "postproc_dp_reject_error_opt",
                        "slack_reject_error": "postproc_dp_slack_reject_error",
                        "slack_reject_error_opt": "postproc_dp_slack_reject_error_opt",
                    }[solver]
                elif method == "postproc_eopp":
                    method = {
                        "reject_error": "postproc_eopp_reject_error",
                        "reject_error_opt": "postproc_eopp_reject_error_opt",
                        "slack_reject_error": "postproc_eopp_slack_reject_error",
                        "slack_reject_error_opt": "postproc_eopp_slack_reject_error_opt",
                    }[solver]
                else:
                    if tol is not None:
                        params.setdefault("fpr_slack", float(tol))
                    method = {
                        "reject_error": "postproc_eodds_reject_error",
                        "reject_error_opt": "postproc_eodds_reject_error_opt",
                        "slack_reject_error": "postproc_eodds_slack_reject_error",
                        "slack_reject_error_opt": "postproc_eodds_slack_reject_error_opt",
                    }[solver]

                if solver.endswith("_opt"):
                    if objective is None:
                        objective = "sensitivity"
                    params["objective"] = str(objective)
                    params["opt_metric"] = str(objective)
            elif solver in {"slack", "slack_opt"}:
                if solver == "slack" and objective is not None:
                    raise ValueError("postproc slack solver does not accept an objective; use slack_opt")
                if tol is None:
                    tol = 0.05
                params["slack"] = float(tol)
                params.setdefault("tol", float(tol))
                if method == "postproc_dp":
                    method = "postproc_dp_slack" if solver == "slack" else "postproc_dp_slack_opt"
                elif method == "postproc_eopp":
                    method = "postproc_eopp_slack" if solver == "slack" else "postproc_eopp_slack_opt"
                else:
                    params.setdefault("fpr_slack", float(tol))
                    method = "postproc_eodds_slack" if solver == "slack" else "postproc_eodds_slack_opt"

                if solver == "slack_opt":
                    if objective is None:
                        objective = "sensitivity"
                    params["objective"] = str(objective)
                    params["opt_metric"] = str(objective)
            else:
                raise ValueError(f"Unsupported solver for postproc methods: {solver}")

    # cf_avg, cf_swap, deferral_delta, deferral_error_risk: normalize params
    # but keep the canonical method name (sub-strategies route on params).
    if method == "cf_avg":
        weights = str(params.get("weights", params.get("weight_source", "uniform"))).lower()
        use_logits = bool(params.get("use_logits", False))
        if weights not in {"uniform", "empirical", "conditional", "learned"}:
            raise ValueError(f"Unknown cf_avg weights: {weights}")
        if weights == "learned" and use_logits:
            raise ValueError("cf_avg learned weights do not support use_logits")
        params.setdefault("weights", weights)
        params.setdefault("use_logits", use_logits)

    if method == "cf_swap":
        reference = str(params.get("reference", "majority")).lower()
        if reference != "majority":
            raise ValueError("cf_swap currently supports reference=majority only")
        params.setdefault("reference", reference)

    if method == "deferral_delta":
        mode = str(params.get("mode", "default")).lower()
        params.setdefault("mode", mode)
    if method == "deferral_error_risk":
        risk_mode = str(params.get("risk_mode", "balanced")).lower()
        params.setdefault("risk_mode", risk_mode)

    if method in {"baseline", "reweight_group", "reweight_group_label"}:
        return MethodResult(p_val, p_test, yhat_val, yhat_test, None, None, None, None, deferred_masks, params)

    out = apply_score_repair_strategy(ctx, method, params, p_val, p_test, yhat_val, yhat_test, deferred_masks)
    if out is not None:
        return out

    out = apply_score_transform_strategy(ctx, method, params, p_val, p_test, yhat_val, yhat_test, deferred_masks)
    if out is not None:
        return out

    out = apply_multicalib_strategy(ctx, method, params, p_val, p_test, yhat_val, yhat_test, deferred_masks)
    if out is not None:
        return out

    out = apply_transport_strategy(ctx, method, params, p_val, p_test, yhat_val, yhat_test, deferred_masks)
    if out is not None:
        return out

    out = apply_postproc_strategy(ctx, method, params, p_val, p_test, yhat_val, yhat_test, deferred_masks)
    if out is not None:
        return out

    out = apply_external_strategy(ctx, method, params, p_val, p_test, yhat_val, yhat_test, deferred_masks)
    if out is not None:
        return out

    out = apply_counterfactual_strategy(ctx, method, params, p_val, p_test, yhat_val, yhat_test, deferred_masks)
    if out is not None:
        return out

    out = apply_deferral_strategy(ctx, method, params, p_val, p_test, yhat_val, yhat_test, deferred_masks)
    if out is not None:
        return out

    return MethodResult(p_val, p_test, yhat_val, yhat_test, None, None, None, None, deferred_masks, params)
