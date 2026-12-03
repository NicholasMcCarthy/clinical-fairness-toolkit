from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np
import pandas as pd

from .inference_cf import cf_sensitivity_delta
from .threshold_postproc import (
    apply_group_thresholds,
    fit_dp_slack_opt_thresholds,
    fit_dp_slack_thresholds,
    fit_eodds_slack_opt_thresholds,
    fit_eodds_slack_thresholds,
    fit_eo_slack_opt_thresholds,
    fit_eo_slack_thresholds,
    fit_eopp_thresholds,
    fit_equalized_odds_thresholds,
    fit_min_sensitivity_thresholds,
)
from ..models.tabular import maybe_calibrate, select_threshold, train_model
from ..utils.features import build_preprocessor, make_model_frame, transform

from .strategy_types import MethodContext, MethodResult


def _compute_error_risk_scores(probs: Any, yhat: Any, mode: str) -> Any:
    mode_lc = mode.lower()
    if mode_lc == "precision":
        return np.where(yhat == 1, 1.0 - probs, 0.0)
    if mode_lc == "balanced":
        return np.where(yhat == 1, 1.0 - probs, probs)
    raise ValueError(f"Unknown error-risk mode '{mode}'")


def _apply_error_risk_deferral(
    p_val: Any,
    p_test: Any,
    base_threshold: float,
    params: Dict[str, Any],
    *,
    default_mode: str = "balanced",
) -> tuple[Any, Any, dict[str, Optional[Any]]]:
    mode = str(params.get("mode", default_mode)).lower()
    if mode not in {"balanced", "precision"}:
        raise ValueError(f"Unknown reject risk mode '{mode}'")

    yhat_val_base = (p_val >= base_threshold).astype(int)
    yhat_test_base = (p_test >= base_threshold).astype(int)
    scores_val = _compute_error_risk_scores(p_val, yhat_val_base, mode)
    scores_test = _compute_error_risk_scores(p_test, yhat_test_base, mode)

    score_threshold_cfg = params.get("score_threshold")
    coverage_cfg = params.get("coverage")

    if score_threshold_cfg is None:
        coverage_target = float(coverage_cfg if coverage_cfg is not None else 0.9)
        coverage_target = min(max(coverage_target, 0.0), 1.0)
        score_threshold = float(np.quantile(scores_val, coverage_target))
        params.setdefault("coverage", coverage_target)
    else:
        score_threshold = float(score_threshold_cfg)
        if coverage_cfg is not None:
            params.setdefault("coverage", float(coverage_cfg))

    keep_val = scores_val <= score_threshold
    keep_test = scores_test <= score_threshold
    params.setdefault("score_threshold", float(score_threshold))
    params.setdefault("mode", mode)
    coverage_effective = float(keep_test.mean()) if keep_test.size else 0.0
    params.setdefault("coverage_effective", coverage_effective)
    deferred_masks: dict[str, Optional[Any]] = {
        "val": (~keep_val).astype(bool),
        "test": (~keep_test).astype(bool),
    }
    return keep_val, keep_test, deferred_masks


def apply_deferral_strategy(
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

    if method == "deferral_delta" and str(params.get("mode", "default")).lower() != "cascade":
        if not ctx.include_sensitive:
            raise RuntimeError("deferral_delta requires include_sensitive=true")
        signal = str(params.get("signal", "flip")).lower()
        if signal not in {"flip", "transport"}:
            raise ValueError(f"Unknown deferral_delta signal '{signal}' (flip|transport)")
        if signal == "transport":
            # Descendant-aware sensitivity: delta over transported
            # counterfactuals (FlipTest-style). Unlike flip-delta this
            # needs the observed group per patient at inference.
            from .strategy_transport import QuantileTransportMap, compute_delta_ot

            frozen = list(params.get("frozen_features", []) or [])
            tmap = QuantileTransportMap(frozen).fit(ctx.ds.X_train, ctx.ds.A_train)
            delta_val, p_by_a_val, _ = compute_delta_ot(ctx, "val", tmap=tmap)
            delta_test, p_by_a_test, _ = compute_delta_ot(ctx, "test", tmap=tmap)
            params.setdefault("frozen_features", frozen)
            params.setdefault("deploy_requires_A", True)
        else:
            p_by_a_val = ctx.ensure_p_by_a("val")
            p_by_a_test = ctx.ensure_p_by_a("test")
            delta_val = cf_sensitivity_delta(p_by_a_val)
            delta_test = cf_sensitivity_delta(p_by_a_test)
        params.setdefault("signal", signal)
        delta_threshold = params.get("delta_threshold")
        coverage_target = float(params.get("coverage", 0.9))
        if delta_threshold is None:
            delta_threshold = float(np.quantile(delta_val, coverage_target))
        mask_val = delta_val <= float(delta_threshold)
        mask_test = delta_test <= float(delta_threshold)
        deferred_masks = {
            "val": (~mask_val).astype(bool),
            "test": (~mask_test).astype(bool),
        }
        params.setdefault("delta_threshold", float(delta_threshold))
        params.setdefault("coverage", coverage_target)
        return MethodResult(p_val, p_test, yhat_val, yhat_test, delta_val, delta_test, p_by_a_val, p_by_a_test, deferred_masks, params)

    if method == "deferral_random":
        # Random-deferral control: abstain on a uniformly random subset at
        # the target coverage. This is the null baseline against which
        # signal-driven deferral (delta / uncertainty) must be compared --
        # any fairness "gain" also achieved by random deferral at matched
        # coverage is a coverage artifact, not a property of the signal.
        coverage_target = float(params.get("coverage", 0.9))
        coverage_target = min(max(coverage_target, 0.0), 1.0)
        rng = np.random.default_rng(int(ctx.seed))

        def random_keep(n: int) -> Any:
            keep = np.zeros(n, dtype=bool)
            k = int(round(coverage_target * n))
            if k > 0:
                keep[rng.choice(n, size=k, replace=False)] = True
            return keep

        mask_val = random_keep(len(p_val))
        mask_test = random_keep(len(p_test))
        deferred_masks = {
            "val": (~mask_val).astype(bool),
            "test": (~mask_test).astype(bool),
        }
        params.setdefault("coverage", coverage_target)
        return MethodResult(p_val, p_test, yhat_val, yhat_test, None, None, None, None, deferred_masks, params)

    if method == "deferral_uncertainty":
        signal = str(params.get("signal", "margin")).lower()
        coverage = params.get("coverage")
        if coverage is None:
            defer_rate = params.get("defer_rate")
            if defer_rate is None:
                coverage = 0.9
            else:
                coverage = 1.0 - float(defer_rate)
        coverage = float(coverage)
        coverage = float(np.clip(coverage, 0.0, 1.0))

        if signal == "margin":
            score_val = -np.abs(p_val - ctx.thr)
            score_test = -np.abs(p_test - ctx.thr)
        elif signal == "entropy":
            eps = 1e-12
            pv = np.clip(p_val, eps, 1.0 - eps)
            pt = np.clip(p_test, eps, 1.0 - eps)
            score_val = -(pv * np.log(pv) + (1.0 - pv) * np.log(1.0 - pv))
            score_test = -(pt * np.log(pt) + (1.0 - pt) * np.log(1.0 - pt))
        else:
            raise ValueError(f"Unsupported deferral_uncertainty signal: {signal}")

        cutoff = float(np.quantile(score_val, coverage)) if score_val.size else float("nan")
        keep_val = score_val <= cutoff
        keep_test = score_test <= cutoff
        deferred_masks = {
            "val": (~keep_val).astype(bool),
            "test": (~keep_test).astype(bool),
        }
        yhat_val = (p_val >= ctx.thr).astype(int)
        yhat_test = (p_test >= ctx.thr).astype(int)
        params.setdefault("signal", signal)
        params.setdefault("coverage", coverage)
        return MethodResult(p_val, p_test, yhat_val, yhat_test, None, None, None, None, deferred_masks, params)

    if method == "deferral_error_risk":
        default_mode = "balanced" if str(params.get("risk_mode", "balanced")).lower() not in {"fp", "precision"} else "precision"
        _, _, deferred_masks = _apply_error_risk_deferral(
            p_val,
            p_test,
            ctx.thr,
            params,
            default_mode=default_mode,
        )
        return MethodResult(p_val, p_test, yhat_val, yhat_test, None, None, None, None, deferred_masks, params)

    if method == "postproc_eopp_slack_reject_error":
        slack = float(params.get("slack", 0.05))
        min_tpr = params.get("min_tpr")
        keep_val, keep_test, deferred_masks = _apply_error_risk_deferral(
            p_val,
            p_test,
            ctx.thr,
            params,
            default_mode="balanced",
        )
        gt = fit_eo_slack_thresholds(
            p_val[keep_val],
            y_val_np[keep_val],
            pd.Series(ds.A_val.to_numpy()[keep_val]),
            slack=slack,
            min_tpr=None if min_tpr is None else float(min_tpr),
        )
        params.setdefault("slack", slack)
        if min_tpr is not None:
            params.setdefault("min_tpr", float(min_tpr))
        yhat_val = apply_group_thresholds(p_val, ds.A_val, gt)
        yhat_test = apply_group_thresholds(p_test, ds.A_test, gt)
        return MethodResult(p_val, p_test, yhat_val, yhat_test, None, None, None, None, deferred_masks, params)

    if method == "postproc_eopp_slack_reject_error_opt":
        slack = float(params.get("slack", 0.05))
        opt_metric = str(params.get("opt_metric", "sensitivity"))
        min_tpr = params.get("min_tpr")
        keep_val, keep_test, deferred_masks = _apply_error_risk_deferral(
            p_val,
            p_test,
            ctx.thr,
            params,
            default_mode="balanced",
        )
        gt, info = fit_eo_slack_opt_thresholds(
            p_val[keep_val],
            y_val_np[keep_val],
            pd.Series(ds.A_val.to_numpy()[keep_val]),
            slack=slack,
            opt_metric=opt_metric,
            min_tpr=None if min_tpr is None else float(min_tpr),
        )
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
        yhat_val = apply_group_thresholds(p_val, ds.A_val, gt)
        yhat_test = apply_group_thresholds(p_test, ds.A_test, gt)
        return MethodResult(p_val, p_test, yhat_val, yhat_test, None, None, None, None, deferred_masks, params)

    if method == "postproc_eodds_slack_reject_error":
        slack = float(params.get("slack", 0.05))
        fpr_slack = params.get("fpr_slack")
        min_tpr = params.get("min_tpr")
        keep_val, keep_test, deferred_masks = _apply_error_risk_deferral(
            p_val,
            p_test,
            ctx.thr,
            params,
            default_mode="balanced",
        )
        gt = fit_eodds_slack_thresholds(
            p_val[keep_val],
            y_val_np[keep_val],
            pd.Series(ds.A_val.to_numpy()[keep_val]),
            tpr_slack=slack,
            fpr_slack=None if fpr_slack is None else float(fpr_slack),
            min_tpr=None if min_tpr is None else float(min_tpr),
        )
        params.setdefault("slack", slack)
        if fpr_slack is not None:
            params.setdefault("fpr_slack", float(fpr_slack))
        if min_tpr is not None:
            params.setdefault("min_tpr", float(min_tpr))
        yhat_val = apply_group_thresholds(p_val, ds.A_val, gt)
        yhat_test = apply_group_thresholds(p_test, ds.A_test, gt)
        return MethodResult(p_val, p_test, yhat_val, yhat_test, None, None, None, None, deferred_masks, params)

    if method == "postproc_eodds_slack_reject_error_opt":
        slack = float(params.get("slack", 0.05))
        fpr_slack = params.get("fpr_slack")
        opt_metric = str(params.get("opt_metric", "sensitivity"))
        min_tpr = params.get("min_tpr")
        keep_val, keep_test, deferred_masks = _apply_error_risk_deferral(
            p_val,
            p_test,
            ctx.thr,
            params,
            default_mode="balanced",
        )
        gt, info = fit_eodds_slack_opt_thresholds(
            p_val[keep_val],
            y_val_np[keep_val],
            pd.Series(ds.A_val.to_numpy()[keep_val]),
            tpr_slack=slack,
            fpr_slack=None if fpr_slack is None else float(fpr_slack),
            opt_metric=opt_metric,
            min_tpr=None if min_tpr is None else float(min_tpr),
        )
        params.setdefault("slack", slack)
        if fpr_slack is not None:
            params.setdefault("fpr_slack", float(fpr_slack))
        params.setdefault("opt_metric", info.get("opt_metric", opt_metric))
        if min_tpr is not None:
            params.setdefault("min_tpr", float(min_tpr))
        if info:
            params.setdefault("feasible_all", info.get("feasible_all"))
            params.setdefault("feasible_groups", info.get("feasible_groups"))
            params.setdefault("total_groups", info.get("total_groups"))
            if "max_violation" in info:
                params.setdefault("max_violation", info["max_violation"])
        yhat_val = apply_group_thresholds(p_val, ds.A_val, gt)
        yhat_test = apply_group_thresholds(p_test, ds.A_test, gt)
        return MethodResult(p_val, p_test, yhat_val, yhat_test, None, None, None, None, deferred_masks, params)

    if method == "postproc_dp_slack_reject_error":
        slack = float(params.get("slack", 0.05))
        keep_val, keep_test, deferred_masks = _apply_error_risk_deferral(
            p_val,
            p_test,
            ctx.thr,
            params,
            default_mode="balanced",
        )
        gt = fit_dp_slack_thresholds(
            p_val[keep_val],
            y_val_np[keep_val],
            pd.Series(ds.A_val.to_numpy()[keep_val]),
            slack=slack,
        )
        params.setdefault("slack", slack)
        yhat_val = apply_group_thresholds(p_val, ds.A_val, gt)
        yhat_test = apply_group_thresholds(p_test, ds.A_test, gt)
        return MethodResult(p_val, p_test, yhat_val, yhat_test, None, None, None, None, deferred_masks, params)

    if method == "postproc_dp_slack_reject_error_opt":
        slack = float(params.get("slack", 0.05))
        opt_metric = str(params.get("opt_metric", "sensitivity"))
        min_tpr = params.get("min_tpr")
        keep_val, keep_test, deferred_masks = _apply_error_risk_deferral(
            p_val,
            p_test,
            ctx.thr,
            params,
            default_mode="balanced",
        )
        gt, info = fit_dp_slack_opt_thresholds(
            p_val[keep_val],
            y_val_np[keep_val],
            pd.Series(ds.A_val.to_numpy()[keep_val]),
            slack=slack,
            opt_metric=opt_metric,
            min_tpr=None if min_tpr is None else float(min_tpr),
        )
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
        yhat_val = apply_group_thresholds(p_val, ds.A_val, gt)
        yhat_test = apply_group_thresholds(p_test, ds.A_test, gt)
        return MethodResult(p_val, p_test, yhat_val, yhat_test, None, None, None, None, deferred_masks, params)

    if method == "postproc_eopp_reject_error":
        keep_val, keep_test, deferred_masks = _apply_error_risk_deferral(
            p_val,
            p_test,
            ctx.thr,
            params,
            default_mode="balanced",
        )
        gt = fit_eopp_thresholds(p_val[keep_val], y_val_np[keep_val], pd.Series(ds.A_val.to_numpy()[keep_val]))
        yhat_val = apply_group_thresholds(p_val, ds.A_val, gt)
        yhat_test = apply_group_thresholds(p_test, ds.A_test, gt)
        return MethodResult(p_val, p_test, yhat_val, yhat_test, None, None, None, None, deferred_masks, params)

    if method == "postproc_eopp_reject_error_opt":
        slack = float(params.get("slack", 0.0))
        opt_metric = str(params.get("opt_metric", "sensitivity"))
        min_tpr = params.get("min_tpr")
        keep_val, keep_test, deferred_masks = _apply_error_risk_deferral(
            p_val,
            p_test,
            ctx.thr,
            params,
            default_mode="balanced",
        )
        gt, info = fit_eo_slack_opt_thresholds(
            p_val[keep_val],
            y_val_np[keep_val],
            pd.Series(ds.A_val.to_numpy()[keep_val]),
            slack=slack,
            opt_metric=opt_metric,
            min_tpr=None if min_tpr is None else float(min_tpr),
        )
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
        yhat_val = apply_group_thresholds(p_val, ds.A_val, gt)
        yhat_test = apply_group_thresholds(p_test, ds.A_test, gt)
        return MethodResult(p_val, p_test, yhat_val, yhat_test, None, None, None, None, deferred_masks, params)

    if method == "postproc_eodds_reject_error":
        keep_val, keep_test, deferred_masks = _apply_error_risk_deferral(
            p_val,
            p_test,
            ctx.thr,
            params,
            default_mode="balanced",
        )
        gt = fit_equalized_odds_thresholds(
            p_val[keep_val],
            y_val_np[keep_val],
            pd.Series(ds.A_val.to_numpy()[keep_val]),
        )
        yhat_val = apply_group_thresholds(p_val, ds.A_val, gt)
        yhat_test = apply_group_thresholds(p_test, ds.A_test, gt)
        return MethodResult(p_val, p_test, yhat_val, yhat_test, None, None, None, None, deferred_masks, params)

    if method == "postproc_eodds_reject_error_opt":
        slack = float(params.get("slack", 0.0))
        fpr_slack = params.get("fpr_slack")
        opt_metric = str(params.get("opt_metric", "sensitivity"))
        min_tpr = params.get("min_tpr")
        keep_val, keep_test, deferred_masks = _apply_error_risk_deferral(
            p_val,
            p_test,
            ctx.thr,
            params,
            default_mode="balanced",
        )
        gt, info = fit_eodds_slack_opt_thresholds(
            p_val[keep_val],
            y_val_np[keep_val],
            pd.Series(ds.A_val.to_numpy()[keep_val]),
            tpr_slack=slack,
            fpr_slack=None if fpr_slack is None else float(fpr_slack),
            opt_metric=opt_metric,
            min_tpr=None if min_tpr is None else float(min_tpr),
        )
        params.setdefault("slack", slack)
        if fpr_slack is not None:
            params.setdefault("fpr_slack", float(fpr_slack))
        params.setdefault("opt_metric", info.get("opt_metric", opt_metric))
        if min_tpr is not None:
            params.setdefault("min_tpr", float(min_tpr))
        if info:
            params.setdefault("feasible_all", info.get("feasible_all"))
            params.setdefault("feasible_groups", info.get("feasible_groups"))
            params.setdefault("total_groups", info.get("total_groups"))
            if "max_violation" in info:
                params.setdefault("max_violation", info["max_violation"])
        yhat_val = apply_group_thresholds(p_val, ds.A_val, gt)
        yhat_test = apply_group_thresholds(p_test, ds.A_test, gt)
        return MethodResult(p_val, p_test, yhat_val, yhat_test, None, None, None, None, deferred_masks, params)

    if method == "postproc_dp_reject_error":
        keep_val, keep_test, deferred_masks = _apply_error_risk_deferral(
            p_val,
            p_test,
            ctx.thr,
            params,
            default_mode="balanced",
        )
        slack = float(params.get("slack", 0.0))
        gt = fit_dp_slack_thresholds(
            p_val[keep_val],
            y_val_np[keep_val],
            pd.Series(ds.A_val.to_numpy()[keep_val]),
            slack=slack,
        )
        params.setdefault("slack", slack)
        yhat_val = apply_group_thresholds(p_val, ds.A_val, gt)
        yhat_test = apply_group_thresholds(p_test, ds.A_test, gt)
        return MethodResult(p_val, p_test, yhat_val, yhat_test, None, None, None, None, deferred_masks, params)

    if method == "postproc_dp_reject_error_opt":
        slack = float(params.get("slack", 0.0))
        opt_metric = str(params.get("opt_metric", "sensitivity"))
        min_tpr = params.get("min_tpr")
        keep_val, keep_test, deferred_masks = _apply_error_risk_deferral(
            p_val,
            p_test,
            ctx.thr,
            params,
            default_mode="balanced",
        )
        gt, info = fit_dp_slack_opt_thresholds(
            p_val[keep_val],
            y_val_np[keep_val],
            pd.Series(ds.A_val.to_numpy()[keep_val]),
            slack=slack,
            opt_metric=opt_metric,
            min_tpr=None if min_tpr is None else float(min_tpr),
        )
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
        yhat_val = apply_group_thresholds(p_val, ds.A_val, gt)
        yhat_test = apply_group_thresholds(p_test, ds.A_test, gt)
        return MethodResult(p_val, p_test, yhat_val, yhat_test, None, None, None, None, deferred_masks, params)

    if method == "postproc_min_sensitivity_reject_error":
        min_tpr = float(params.get("min_tpr", 0.9))
        keep_val, keep_test, deferred_masks = _apply_error_risk_deferral(
            p_val,
            p_test,
            ctx.thr,
            params,
            default_mode="balanced",
        )
        gt = fit_min_sensitivity_thresholds(
            p_val[keep_val],
            y_val_np[keep_val],
            pd.Series(ds.A_val.to_numpy()[keep_val]),
            min_tpr=min_tpr,
        )
        params.setdefault("min_tpr", min_tpr)
        yhat_val = apply_group_thresholds(p_val, ds.A_val, gt)
        yhat_test = apply_group_thresholds(p_test, ds.A_test, gt)
        return MethodResult(p_val, p_test, yhat_val, yhat_test, None, None, None, None, deferred_masks, params)

    if method == "deferral_delta" and str(params.get("mode", "default")).lower() == "cascade":
        if not ctx.include_sensitive:
            raise RuntimeError("deferral_delta mode=cascade requires include_sensitive=true for the primary model")
        p_by_a_val = ctx.ensure_p_by_a("val")
        p_by_a_test = ctx.ensure_p_by_a("test")
        delta_val = cf_sensitivity_delta(p_by_a_val)
        delta_test = cf_sensitivity_delta(p_by_a_test)
        delta_threshold = params.get("delta_threshold")
        coverage_target = float(params.get("coverage", 0.9))
        if delta_threshold is None:
            delta_threshold = float(np.quantile(delta_val, coverage_target))
        mask_val_primary = delta_val <= float(delta_threshold)
        mask_test_primary = delta_test <= float(delta_threshold)

        Xtr2_df = make_model_frame(ds.X_train, ds.A_train, sensitive_name=ds.sensitive_name, include_sensitive=False)
        Xva2_df = make_model_frame(ds.X_val, ds.A_val, sensitive_name=ds.sensitive_name, include_sensitive=False)
        Xte2_df = make_model_frame(ds.X_test, ds.A_test, sensitive_name=ds.sensitive_name, include_sensitive=False)

        bundle2 = build_preprocessor(Xtr2_df)
        bundle2.transformer.fit(Xtr2_df)
        Xtr2 = transform(bundle2, Xtr2_df)
        Xva2 = transform(bundle2, Xva2_df)
        Xte2 = transform(bundle2, Xte2_df)

        model2_cfg = dict(ctx.cfg_model)
        model2 = train_model(model2_cfg, Xtr2, ds.y_train.to_numpy(dtype=int), sample_weight=None, seed=ctx.seed + 1)
        model2 = maybe_calibrate(model2, model2_cfg.get("calibration", "none"), Xva2, ds.y_val.to_numpy(dtype=int), seed=ctx.seed + 1)

        p_val2 = model2.predict_proba(Xva2)[:, 1]
        p_test2 = model2.predict_proba(Xte2)[:, 1]

        thr2 = ctx.cfg_threshold.get("value", 0.5)
        thr_strategy = ctx.cfg_threshold.get("strategy", "youden")
        thr2 = float(thr2)
        if thr_strategy != "fixed":
            thr2 = select_threshold(
                thr_strategy,
                p_val2,
                ds.y_val.to_numpy(dtype=int),
                fixed=float(ctx.cfg_threshold.get("value", 0.5)),
            )

        p_val_comb = np.where(mask_val_primary, p_val, p_val2)
        p_test_comb = np.where(mask_test_primary, p_test, p_test2)
        yhat_val = np.where(mask_val_primary, p_val >= ctx.thr, p_val2 >= thr2).astype(int)
        yhat_test = np.where(mask_test_primary, p_test >= ctx.thr, p_test2 >= thr2).astype(int)
        p_val = p_val_comb
        p_test = p_test_comb
        params.setdefault("delta_threshold", float(delta_threshold))
        params.setdefault("coverage", coverage_target)
        return MethodResult(p_val, p_test, yhat_val, yhat_test, delta_val, delta_test, p_by_a_val, p_by_a_test, deferred_masks, params)

    return None
