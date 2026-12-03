from __future__ import annotations

import warnings
from typing import Any, Dict, Tuple


# ---------------------------------------------------------------------------
# Retained binary research methods; the clinical capability gate is in tasks.py.
# ---------------------------------------------------------------------------

METHODS = {
    # Baselines
    "baseline",
    "reweight_group",
    "reweight_group_label",
    "reweight_aif360",
    # Generic postproc dispatchers (route via solver param)
    "postproc_dp",
    "postproc_eopp",
    "postproc_eodds",
    # DP variants
    "postproc_dp_randomized",
    "postproc_dp_slack",
    "postproc_dp_slack_opt",
    "postproc_dp_reject_error",
    "postproc_dp_reject_error_opt",
    "postproc_dp_slack_reject_error",
    "postproc_dp_slack_reject_error_opt",
    # Equal opportunity variants
    "postproc_eopp_randomized",
    "postproc_eopp_slack",
    "postproc_eopp_slack_opt",
    "postproc_eopp_reject_error",
    "postproc_eopp_reject_error_opt",
    "postproc_eopp_slack_reject_error",
    "postproc_eopp_slack_reject_error_opt",
    # Equalized odds variants
    "postproc_eodds_randomized",
    "postproc_eodds_slack",
    "postproc_eodds_slack_opt",
    "postproc_eodds_reject_error",
    "postproc_eodds_reject_error_opt",
    "postproc_eodds_slack_reject_error",
    "postproc_eodds_slack_reject_error_opt",
    # Clinical floor constraints
    "postproc_min_sensitivity",
    "postproc_min_sensitivity_reject_error",
    "postproc_min_specificity",
    "postproc_min_ppv",
    "postproc_min_npv",
    # Cost-sensitive + delta-aware + group-threshold
    "postproc_cost_sensitive",
    "thresh_delta_aware",
    "thresh_dp",
    "thresh_eopp",
    # Score repair (calibration / optimal transport / projection)
    "postproc_recalibrate_group",
    "postproc_ot_repair",
    "postproc_score_projection",
    "postproc_fst",
    "postproc_fairprojection",
    # Multi-group post-processing
    "postproc_multiaccuracy",
    "postproc_multicalib",
    # Counterfactual methods
    "cf_avg",
    "cf_swap",
    "cf_worstcase_min",
    "cf_sensitivity",
    "cf_transport",
    # Deferral methods
    "deferral_delta",
    "deferral_error_risk",
    "deferral_uncertainty",
    "deferral_random",
    # External: Fairlearn
    "fairlearn_dp",
    "fairlearn_eopp",
    "fairlearn_eodds",
    # External: AIF360
    "aif360_dp",
    "aif360_eopp",
    "aif360_eodds",
    "aif360_eodds_lp",
    "aif360_calibrated_eodds",
    "aif360_reject_option",
}

# Deprecated methods: still recognised (to avoid crashing existing configs)
# but produce a warning, fall through to baseline predictions, and are
# excluded from canonical benchmark runs and primary analyses.
DEPRECATED_METHODS = {
    "cf_dro_kl",
    "cf_dro_kl_constrained",
}

# ---------------------------------------------------------------------------
# Method roles — structured metadata for reproducibility artefacts
# ---------------------------------------------------------------------------
# Roles: core, training_comparator, external_baseline, null_control,
#        diagnostic, conservative_aggregation, deprecated
METHOD_ROLES: Dict[str, str] = {}
for _m in METHODS:
    if _m == "baseline":
        METHOD_ROLES[_m] = "core"
    elif _m.startswith("reweight_"):
        METHOD_ROLES[_m] = "training_comparator"
    elif _m.startswith("fairlearn_") or _m.startswith("aif360_"):
        METHOD_ROLES[_m] = "external_baseline"
    elif _m == "deferral_random":
        METHOD_ROLES[_m] = "null_control"
    elif _m == "cf_sensitivity":
        METHOD_ROLES[_m] = "diagnostic"
    elif _m == "cf_worstcase_min":
        METHOD_ROLES[_m] = "conservative_aggregation"
    else:
        METHOD_ROLES[_m] = "core"
for _m in DEPRECATED_METHODS:
    METHOD_ROLES[_m] = "deprecated"


def normalize_method_config(method: str, params: Dict[str, Any]) -> Tuple[str, Dict[str, Any]]:
    """Validate method name and return (method, params) unchanged.

    No alias resolution is performed.  All method names must be canonical.
    Deprecated methods are recognised but emit a warning.
    """
    method = str(method)
    if method in DEPRECATED_METHODS:
        warnings.warn(
            f"Method '{method}' is deprecated and excluded from canonical "
            f"benchmark analyses.  It will fall through to baseline "
            f"predictions.  See the revision plan for rationale.",
            DeprecationWarning,
            stacklevel=2,
        )
        return method, dict(params)
    if method not in METHODS:
        raise ValueError(
            f"Unknown method: {method}.  Use one of the {len(METHODS)} "
            f"canonical names (see cft.methods.catalog.METHODS)."
        )
    return method, dict(params)


def method_family(method: str) -> str:
    if method.startswith("fairlearn_"):
        return "fairlearn"
    if method.startswith("aif360_"):
        return "aif360"
    if method.startswith("postproc_") or method.startswith("thresh_"):
        return "postproc"
    if method.startswith("cf_"):
        return "cf"
    if method.startswith("deferral_"):
        return "deferral"
    if method.startswith("reweight_"):
        return "train_time"
    if method == "baseline":
        return "baseline"
    return "other"


# ---------------------------------------------------------------------------
# Attribute-availability taxonomy
# ---------------------------------------------------------------------------

# Methods whose mitigation layer itself consumes the *observed* sensitive
# attribute per patient at prediction time (group-conditioned thresholds,
# group-wise score transforms, transport from the observed source group).
_MITIGATION_NEEDS_A_PREFIXES = ("fairlearn_", "aif360_")
_MITIGATION_NEEDS_A = {
    "postproc_min_sensitivity", "postproc_min_sensitivity_reject_error",
    "postproc_min_specificity", "postproc_min_ppv", "postproc_min_npv",
    # group-specific threshold / randomized decision rules
    "postproc_dp", "postproc_eopp", "postproc_eodds",
    # group-wise score transforms
    "postproc_recalibrate_group",
    "postproc_ot_repair",
    "postproc_score_projection",
    "postproc_multicalib",
    # transport needs the observed source group
    "cf_transport",
}

# Methods that *replace* the sensitive input entirely (enumerate/average/
# marginalize over all values of A), so the observed attribute is not read
# at prediction time even though the base model has an A input slot.
_REPLACES_OBSERVED_A = {
    "cf_avg", "cf_swap", "cf_worstcase_min",
    # Deprecated but still recognised for backward compat:
    "cf_dro_kl", "cf_dro_kl_constrained",
}


def mitigation_requires_a(method: str, params: Dict[str, Any] | None = None) -> bool:
    """Does the mitigation layer need the observed A per patient at inference?

    Param-dependent cases: postproc_multiaccuracy needs A only when the
    auditor features include A (features=x_plus_a); deferral_delta needs A
    only for the transport signal.
    """
    params = params or {}
    if method == "postproc_multiaccuracy":
        return str(params.get("features", "x_plus_a")).lower() == "x_plus_a"
    if method == "deferral_delta":
        return str(params.get("signal", "flip")).lower() == "transport"
    if method.startswith(_MITIGATION_NEEDS_A_PREFIXES):
        return True
    if method in _MITIGATION_NEEDS_A:
        return True
    if method.startswith("postproc_dp_") or method.startswith("postproc_eopp_") or method.startswith("postproc_eodds_"):
        return True
    return False


def deploy_requires_a(method: str, params: Dict[str, Any] | None = None, *, include_sensitive: bool = True) -> bool:
    """Does deployment require the observed A per patient, all told?

    True if either (a) the mitigation layer needs it, or (b) the deployed
    score is still f(x, a_obs) and the base model consumes A
    (include_sensitive). CF-replacement methods (averaging, swap, DRO,
    worst-case) never read the observed attribute, so for them deployment
    is A-free regardless of the base model's input slot.
    """
    params = params or {}
    if mitigation_requires_a(method, params):
        return True
    if method in _REPLACES_OBSERVED_A:
        return False
    return bool(include_sensitive)
