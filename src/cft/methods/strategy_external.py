from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np

from .aif360_postproc import (
    aif360_calibrated_eq_odds,
    aif360_equalized_odds,
    aif360_reject_option,
)

from .strategy_types import MethodContext, MethodResult


def apply_external_strategy(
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

    if method in {"aif360_dp", "aif360_eopp", "aif360_eodds", "aif360_eodds_lp", "aif360_calibrated_eodds", "aif360_reject_option"}:
        allow_multiclass = bool(params.get("allow_multiclass_sensitive", False))
        if not allow_multiclass and len(ds.A_values) != 2:
            ctx.logger.warning(
                "aif360_requires_binary_sensitive",
                dataset=ctx.dataset_name,
                method=method,
                groups=len(ds.A_values),
            )
            raise ValueError("AIF360 postprocessing requires binary sensitive groups")
        try:
            if method == "aif360_eodds_lp":
                yhat_val, yhat_test = aif360_equalized_odds(
                    ds.X_val,
                    ds.y_val,
                    ds.A_val,
                    ds.X_test,
                    ds.y_test,
                    ds.A_test,
                    p_val,
                    p_test,
                    ds.sensitive_name,
                    ctx.seed,
                )
            elif method == "aif360_calibrated_eodds":
                cost_constraint = str(params.get("cost_constraint", "weighted")).lower()
                if cost_constraint not in {"fpr", "fnr", "weighted"}:
                    raise ValueError(f"Invalid cost_constraint for aif360_calibrated_eodds: {cost_constraint}")
                threshold = float(params.get("threshold", ctx.thr))
                yhat_val, yhat_test = aif360_calibrated_eq_odds(
                    ds.X_val,
                    ds.y_val,
                    ds.A_val,
                    ds.X_test,
                    ds.y_test,
                    ds.A_test,
                    p_val,
                    p_test,
                    ds.sensitive_name,
                    ctx.seed,
                    cost_constraint=cost_constraint,
                    threshold=threshold,
                )
                params.setdefault("cost_constraint", cost_constraint)
                params.setdefault("threshold", threshold)
            else:
                # aif360_dp/eopp/eodds and aif360_reject_option are all
                # AIF360 RejectOptionClassification (Kamiran, Karim & Zhang
                # 2012) with different target metrics; the explicit
                # aif360_reject_option name defaults to the original
                # DP-targeting formulation.
                default_constraint = "eodds"
                if method in {"aif360_dp", "aif360_reject_option"}:
                    default_constraint = "dp"
                elif method == "aif360_eopp":
                    default_constraint = "eopp"
                constraint = str(params.get("constraint", default_constraint)).lower()
                metric_map = {
                    "dp": "Statistical parity difference",
                    "eopp": "Equal opportunity difference",
                    "eodds": "Average odds difference",
                }
                if constraint not in metric_map:
                    raise ValueError(f"Invalid AIF360 constraint: {constraint}")
                tol = params.get("tol", params.get("slack", 0.05))
                tol = float(tol)
                yhat_val, yhat_test = aif360_reject_option(
                    ds.X_val,
                    ds.y_val,
                    ds.A_val,
                    ds.X_test,
                    ds.y_test,
                    ds.A_test,
                    p_val,
                    p_test,
                    ds.sensitive_name,
                    metric_name=metric_map[constraint],
                    metric_lb=-tol,
                    metric_ub=tol,
                    low_class_thresh=float(params.get("low_class_thresh", 0.01)),
                    high_class_thresh=float(params.get("high_class_thresh", 0.99)),
                    num_class_thresh=int(params.get("num_class_thresh", 100)),
                    num_roc_margin=int(params.get("num_roc_margin", params.get("num_ROC_margin", 50))),
                )
                params.setdefault("constraint", constraint)
                params.setdefault("tol", tol)
                params.setdefault("low_class_thresh", float(params.get("low_class_thresh", 0.01)))
                params.setdefault("high_class_thresh", float(params.get("high_class_thresh", 0.99)))
                params.setdefault("num_class_thresh", int(params.get("num_class_thresh", 100)))
                params.setdefault("num_roc_margin", int(params.get("num_roc_margin", params.get("num_ROC_margin", 50))))
        except ImportError:
            params["skipped_missing_aif360"] = True
            ctx.logger.warning("aif360_not_installed_skipping", dataset=ctx.dataset_name, method=method)
            return MethodResult(p_val, p_test, yhat_val, yhat_test, None, None, None, None, deferred_masks, params)

        return MethodResult(p_val, p_test, yhat_val, yhat_test, None, None, None, None, deferred_masks, params)

    if method in {"fairlearn_dp", "fairlearn_eopp", "fairlearn_eodds"}:
        optimizer_cls = ctx.fairlearn_optimizer_cls
        if optimizer_cls is None:
            params["skipped_missing_fairlearn"] = True
            ctx.logger.warning("fairlearn_not_installed_skipping", dataset=ctx.dataset_name, method=method)
            return MethodResult(p_val, p_test, yhat_val, yhat_test, None, None, None, None, deferred_masks, params)

        constraint_map = {
            "fairlearn_dp": "demographic_parity",
            "fairlearn_eopp": "true_positive_rate_parity",
            "fairlearn_eodds": "equalized_odds",
        }
        constraint = constraint_map[method]

        objective_raw = str(params.get("objective", "accuracy")).lower()
        suite_to_fair = {
            "accuracy": "accuracy_score",
            "balanced_accuracy": "balanced_accuracy_score",
            "sensitivity": "true_positive_rate",
            "specificity": "true_negative_rate",
            "selection_rate": "selection_rate",
        }
        fair_to_suite = {v: k for k, v in suite_to_fair.items()}
        if objective_raw in suite_to_fair:
            objective_suite = objective_raw
            objective = suite_to_fair[objective_raw]
        elif objective_raw in fair_to_suite:
            objective_suite = fair_to_suite[objective_raw]
            objective = objective_raw
        else:
            raise ValueError(f"Unsupported Fairlearn objective: {objective_raw}")

        tol = params.get("tol", params.get("slack"))
        if tol is not None:
            tol = float(tol)

        if constraint == "equalized_odds" and tol is not None:
            ctx.logger.info(
                "fairlearn_eodds_dropping_tol",
                dataset=ctx.dataset_name,
                method=method,
                tol=tol,
            )
            tol = None  # Fairlearn rejects relaxed constraints for equalized_odds

        if constraint == "equalized_odds" and objective in {"selection_rate", "true_positive_rate", "true_negative_rate"}:
            ctx.logger.warning(
                "fairlearn_objective_unsupported_for_eodds",
                dataset=ctx.dataset_name,
                method=method,
                objective=objective,
            )
            raise ValueError("Fairlearn objective not supported for equalized_odds")
        groups_val = ds.A_val.astype(str).to_numpy()
        y_val_np = ds.y_val.to_numpy(dtype=int)
        degenerate_groups = []
        for group in np.unique(groups_val):
            mask = groups_val == group
            ys = y_val_np[mask]
            if ys.size == 0 or np.all(ys == 0) or np.all(ys == 1):
                degenerate_groups.append(group)
        if degenerate_groups:
            params["skipped_degenerate"] = degenerate_groups
            ctx.logger.warning(
                "skipping_fairlearn_due_to_degenerate_labels",
                dataset=ctx.dataset_name,
                method=method,
                groups=degenerate_groups,
            )
            return MethodResult(p_val, p_test, yhat_val, yhat_test, None, None, None, None, deferred_masks, params)

        optimizer = optimizer_cls(
            constraints=constraint,
            estimator=ctx.model,
            objective=objective,
            grid_size=int(params.get("grid_size", 1000)),
            flip=bool(params.get("flip", False)),
            predict_method=str(params.get("predict_method", "predict_proba")),
            prefit=True,
            tol=tol,
        )
        optimizer.fit(
            ctx.X_val_transformed,
            y_val_np,
            sensitive_features=groups_val,
        )
        yhat_val = np.asarray(
            optimizer.predict(ctx.X_val_transformed, sensitive_features=groups_val, random_state=ctx.seed),
            dtype=int,
        )
        yhat_test = np.asarray(
            optimizer.predict(ctx.X_test_transformed, sensitive_features=ds.A_test.astype(str), random_state=ctx.seed),
            dtype=int,
        )
        params.setdefault("constraint", constraint)
        params.setdefault("objective", objective_suite)
        params.setdefault("tol", tol)
        params.setdefault("objective_impl", objective)
        return MethodResult(p_val, p_test, yhat_val, yhat_test, None, None, None, None, deferred_masks, params)

    return None
