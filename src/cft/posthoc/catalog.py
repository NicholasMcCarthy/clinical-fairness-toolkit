"""Native task capability metadata. Defaults remain baseline-only."""

POSTHOC = {
    "multiclass_lp": {"task":"multiclass", "label":"Multiclass transition LP", "objective":"Conditional confusion-matrix parity", "reference":"putzel2022"},
    "multiclass_fairprojection": {"task":"multiclass", "label":"FairProjection (KL)", "objective":"Information projection under score-moment constraints", "reference":"alghamdi2022"},
    "multiclass_ot_dp": {"task":"multiclass", "label":"Optimal-transport DP", "objective":"Multiclass demographic parity", "reference":"xian2023"},
    "multiclass_linearpost": {"task":"multiclass", "label":"LinearPost (attribute-aware)", "objective":"Linear fair-risk adjustment", "reference":"xian2024"},
    "regression_wasserstein": {"task":"regression", "label":"Wasserstein barycenter", "objective":"Prediction-distribution parity", "reference":"chzhen2020"},
    "regression_partial_transport": {"task":"regression", "label":"Partial Wasserstein repair", "objective":"Risk / distribution-parity trade-off", "reference":"chzhen2022"},
    "regression_group_conformal": {"task":"regression", "label":"Group conformal intervals", "objective":"Group-conditional uncertainty coverage", "reference":"romano2020"},
    "survival_multicalibration": {"task":"survival", "label":"Pseudo-observation multicalibration", "objective":"Primary-group / risk-bin calibration", "reference":"ye2025"},
    "survival_csd": {"task":"survival", "label":"Conformalized survival distributions", "objective":"Survival distribution calibration", "reference":"qi2024"},
    "survival_equisurv": {"task":"survival", "label":"EquiSurv curve averaging", "objective":"Sensitive-input invariance",
                         "reference":"zhao2023", "native_incompatible":"EquiSurv requires source-model curves under alternative sensitive inputs. Native audit-excluded baselines cannot supply a meaningful intervention. Use average_sensitive_curves with an explicit external curve adapter."},
}


def native_methods(task):
    return [name for name, spec in POSTHOC.items() if spec["task"] == task and not spec.get("native_incompatible")]
