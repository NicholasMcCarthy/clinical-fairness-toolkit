from __future__ import annotations

from typing import Any, Dict, List


try:
    from cft.cli import METHODS as CLI_METHODS
except Exception:  # pragma: no cover
    CLI_METHODS = set()


ALL_UI_METHODS: List[str] = sorted(str(m) for m in CLI_METHODS)


METHOD_DESCRIPTIONS: Dict[str, str] = {
    "baseline": "No mitigation. Uses model probabilities and chosen threshold.",
    "reweight_group": "Training-time reweighting by sensitive group.",
    "reweight_group_label": "Training-time reweighting by group x label.",
    "reweight_aif360": "AIF360 Reweighing preprocessing (training-time sample weights).",
    "postproc_dp": "Demographic parity post-processing (generic; set solver param).",
    "postproc_eopp": "Equal opportunity post-processing (generic; set solver param).",
    "postproc_eodds": "Equalized odds post-processing (generic; set solver param).",
    "postproc_dp_randomized": "Randomized post-processing to target demographic parity.",
    "postproc_eopp_randomized": "Randomized post-processing to target equal opportunity.",
    "postproc_eodds_randomized": "Randomized post-processing to target equalized odds.",
    "postproc_eopp_slack": "Group thresholds constrained within equal-opportunity slack band.",
    "postproc_eodds_slack": "Group thresholds constrained within equalized-odds slack band.",
    "postproc_dp_slack": "Group thresholds constrained within demographic-parity slack band.",
    "postproc_min_sensitivity": "Group thresholds to enforce minimum sensitivity (TPR floor).",
    "postproc_min_specificity": "Group thresholds to enforce minimum specificity (TNR floor).",
    "postproc_min_ppv": "Group thresholds to enforce minimum positive predictive value.",
    "postproc_min_npv": "Group thresholds to enforce minimum negative predictive value.",
    "postproc_cost_sensitive": "Threshold chosen for asymmetric clinical FP/FN costs.",
    "thresh_delta_aware": "Per-instance threshold adjustment based on counterfactual sensitivity.",
    "cf_swap": "Counterfactual swap (set reference param; default=majority).",
    "cf_avg": "Counterfactual averaging (set weights param: uniform/empirical/conditional/learned).",
    "cf_dro_kl": "Soft-min robust aggregation (KL-DRO over counterfactual group scores).",
    "cf_dro_kl_constrained": "Constrained KL-DRO selected under AUROC tolerance.",
    "cf_worstcase_min": "Worst-case counterfactual score (min over sensitive values).",
    "cf_sensitivity": "Reports counterfactual sensitivity delta(x) only.",
    "deferral_delta": "Defers high counterfactual-sensitivity samples (set mode: default/cascade).",
    "deferral_error_risk": "Defers high predicted error-risk samples (set risk_mode: balanced/fp).",
    "deferral_uncertainty": "Defers uncertain predictions (set signal: margin/entropy).",
    "fairlearn_dp": "Fairlearn ThresholdOptimizer targeting demographic parity.",
    "fairlearn_eopp": "Fairlearn ThresholdOptimizer targeting equal opportunity (TPR parity).",
    "fairlearn_eodds": "Fairlearn ThresholdOptimizer targeting equalized odds.",
    "aif360_dp": "AIF360 reject-option classification targeting demographic parity.",
    "aif360_eopp": "AIF360 reject-option classification targeting equal opportunity.",
    "aif360_eodds": "AIF360 reject-option classification targeting equalized odds.",
    "aif360_eodds_lp": "AIF360 LP-based equalized odds post-processing.",
    "aif360_calibrated_eodds": "AIF360 calibrated equalized odds post-processing.",
    # Slack-opt variants (maximize objective within fairness constraint)
    "postproc_dp_slack_opt": "DP slack with objective optimization.",
    "postproc_eopp_slack_opt": "Equal opportunity slack with objective optimization.",
    "postproc_eodds_slack_opt": "Equalized odds slack with objective optimization.",
    # Reject-error variants (defer uncertain, then apply fairness thresholds)
    "postproc_dp_reject_error": "DP thresholds on retained subset after error-risk deferral.",
    "postproc_dp_reject_error_opt": "DP thresholds (optimized) after error-risk deferral.",
    "postproc_eopp_reject_error": "EOpp thresholds on retained subset after error-risk deferral.",
    "postproc_eopp_reject_error_opt": "EOpp thresholds (optimized) after error-risk deferral.",
    "postproc_eodds_reject_error": "EOdds thresholds on retained subset after error-risk deferral.",
    "postproc_eodds_reject_error_opt": "EOdds thresholds (optimized) after error-risk deferral.",
    # Slack + reject-error hybrids
    "postproc_dp_slack_reject_error": "DP slack thresholds after error-risk deferral.",
    "postproc_dp_slack_reject_error_opt": "DP slack (optimized) after error-risk deferral.",
    "postproc_eopp_slack_reject_error": "EOpp slack thresholds after error-risk deferral.",
    "postproc_eopp_slack_reject_error_opt": "EOpp slack (optimized) after error-risk deferral.",
    "postproc_eodds_slack_reject_error": "EOdds slack thresholds after error-risk deferral.",
    "postproc_eodds_slack_reject_error_opt": "EOdds slack (optimized) after error-risk deferral.",
    "postproc_min_sensitivity_reject_error": "Min-sensitivity thresholds after error-risk deferral.",
    # Internal dispatch targets
    "thresh_eopp": "Group-specific thresholds for equal opportunity (via postproc_eopp solver=threshold).",
    "thresh_dp": "Group-specific thresholds for demographic parity (via postproc_dp solver=threshold).",
}


METHOD_PARAM_HINTS: Dict[str, List[Dict[str, str]]] = {
    "postproc_cost_sensitive": [
        {"name": "fn_cost", "default": "5.0", "desc": "Relative cost of false negatives"},
        {"name": "fp_cost", "default": "1.0", "desc": "Relative cost of false positives"},
    ],
    "postproc_dp_randomized": [
        {"name": "target_rate", "default": "mean(yhat_val)", "desc": "Target positive prediction rate"},
    ],
    "postproc_eopp_randomized": [
        {"name": "target_mode", "default": "max", "desc": "Target mode: max, mean, fixed target_value"},
        {"name": "target_value", "default": "None", "desc": "Optional explicit TPR target"},
    ],
    "postproc_min_sensitivity": [
        {"name": "min_tpr", "default": "0.90", "desc": "Minimum per-group sensitivity"},
    ],
    "postproc_eopp_slack": [
        {"name": "slack", "default": "0.05", "desc": "Allowed TPR deviation from mean"},
    ],
    "cf_avg": [
        {"name": "weights", "default": "uniform", "desc": "uniform, empirical, conditional, or learned"},
        {"name": "use_logits", "default": "false", "desc": "Average in logit space"},
        {"name": "temperature", "default": "1.0", "desc": "Smoothing (conditional weights only)"},
    ],
    "cf_swap": [
        {"name": "reference", "default": "majority", "desc": "Reference group for swap"},
    ],
    "cf_dro_kl": [
        {"name": "tau", "default": "0.1", "desc": "Robustness temperature for soft-min"},
        {"name": "weight_source", "default": "empirical", "desc": "Weight prior for DRO"},
    ],
    "cf_dro_kl_constrained": [
        {"name": "epsilon", "default": "0.02", "desc": "Allowed AUROC drop from baseline"},
        {"name": "tau_max", "default": "0.2", "desc": "Upper bound for tau search"},
        {"name": "search_steps", "default": "12", "desc": "Binary-search iterations"},
    ],
    "deferral_delta": [
        {"name": "mode", "default": "default", "desc": "default or cascade"},
        {"name": "coverage", "default": "0.9", "desc": "Target retained coverage"},
    ],
    "deferral_error_risk": [
        {"name": "risk_mode", "default": "balanced", "desc": "balanced or fp (precision-first)"},
        {"name": "coverage", "default": "0.9", "desc": "Target retained coverage"},
    ],
    "deferral_uncertainty": [
        {"name": "signal", "default": "margin", "desc": "margin or entropy"},
        {"name": "coverage", "default": "0.9", "desc": "Target retained coverage"},
    ],
    "aif360_calibrated_eodds": [
        {"name": "cost_constraint", "default": "weighted", "desc": "weighted, fpr, or fnr"},
    ],
}


METHOD_REFERENCES: Dict[str, str] = {
    "fairlearn_dp": "https://fairlearn.org/",
    "fairlearn_eopp": "https://fairlearn.org/",
    "fairlearn_eodds": "https://fairlearn.org/",
    "aif360_dp": "https://aif360.readthedocs.io/",
    "aif360_eopp": "https://aif360.readthedocs.io/",
    "aif360_eodds": "https://aif360.readthedocs.io/",
    "aif360_eodds_lp": "https://aif360.readthedocs.io/",
    "aif360_calibrated_eodds": "https://aif360.readthedocs.io/",
    "reweight_aif360": "https://aif360.readthedocs.io/",
}


METRIC_GROUPS: Dict[str, List[str]] = {
    "Clinical": ["precision", "recall", "specificity", "npv", "f1", "coverage"],
    "Fairness": [
        "dp_gap",
        "eopp_gap",
        "eodds_gap",
        "worst_group_accuracy",
        "precision_gap",
        "recall_gap",
        "specificity_gap",
        "cf_sensitivity_mean",
    ],
    "ML": ["auroc", "auprc", "accuracy", "balanced_accuracy", "brier", "ece_10"],
}


METRIC_DIRECTION: Dict[str, str] = {
    "auroc": "high",
    "auprc": "high",
    "accuracy": "high",
    "balanced_accuracy": "high",
    "brier": "low",
    "ece_10": "low",
    "precision": "high",
    "recall": "high",
    "specificity": "high",
    "npv": "high",
    "f1": "high",
    "coverage": "high",
    "dp_gap": "low",
    "eopp_gap": "low",
    "eodds_gap": "low",
    "worst_group_accuracy": "high",
    "precision_gap": "low",
    "recall_gap": "low",
    "specificity_gap": "low",
    "cf_sensitivity_mean": "low",
    "cf_sensitivity_median": "low",
}


METRIC_DESCRIPTIONS: Dict[str, str] = {
    "auroc": "Area under ROC curve (higher is better).",
    "auprc": "Area under precision-recall curve (higher is better under class imbalance).",
    "accuracy": "Overall fraction of correct labels.",
    "balanced_accuracy": "Average recall across classes.",
    "brier": "Mean squared probability error (lower is better).",
    "ece_10": "Expected calibration error with 10 bins (lower is better).",
    "precision": "Positive predictive value: TP/(TP+FP).",
    "recall": "Sensitivity/TPR: TP/(TP+FN).",
    "specificity": "TNR: TN/(TN+FP).",
    "npv": "Negative predictive value: TN/(TN+FN).",
    "f1": "Harmonic mean of precision and recall.",
    "coverage": "Share of non-deferred samples for reject methods.",
    "dp_gap": "Demographic parity gap across groups (lower is better).",
    "eopp_gap": "Equal-opportunity (TPR) gap across groups (lower is better).",
    "eodds_gap": "Equalized-odds gap across groups (lower is better).",
    "worst_group_accuracy": "Minimum group accuracy (higher is better).",
    "precision_gap": "Gap in precision across groups (lower is better).",
    "recall_gap": "Gap in sensitivity across groups (lower is better).",
    "specificity_gap": "Gap in specificity across groups (lower is better).",
    "cf_sensitivity_mean": "Mean counterfactual sensitivity delta(x).",
    "cf_sensitivity_median": "Median counterfactual sensitivity delta(x).",
}


def method_description(name: str) -> str:
    return METHOD_DESCRIPTIONS.get(name, "Method available in benchmark engine.")


def method_param_hints(name: str) -> List[Dict[str, str]]:
    return METHOD_PARAM_HINTS.get(name, [])


def method_reference(name: str) -> str:
    return METHOD_REFERENCES.get(name, "")


def metric_group(metric: str) -> str:
    for group, metrics in METRIC_GROUPS.items():
        if metric in metrics:
            return group
    return "Other"


def metric_direction(metric: str) -> str:
    return METRIC_DIRECTION.get(metric, "high")


def metric_description(metric: str) -> str:
    return METRIC_DESCRIPTIONS.get(metric, metric)


def metrics_for_view(view: str, available: List[str]) -> List[str]:
    if view == "All":
        preferred = METRIC_GROUPS["Clinical"] + METRIC_GROUPS["Fairness"] + METRIC_GROUPS["ML"]
        ordered = [m for m in preferred if m in available]
        ordered.extend([m for m in available if m not in ordered])
        return ordered
    group_metrics = METRIC_GROUPS.get(view, [])
    return [m for m in group_metrics if m in available]


def metric_group_color(metric: str) -> str:
    group = metric_group(metric)
    if group == "Clinical":
        return "#eaf4ff"
    if group == "Fairness":
        return "#ecf9ef"
    if group == "ML":
        return "#f3ecff"
    return "#f7f7f7"
