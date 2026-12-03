"""Interactive report-config builder.

``cft create-config`` walks the user through the study context, dataset and
mitigation choices, then writes a ready-to-run report configuration YAML.

The interactive layer is deliberately thin; all config assembly happens in
the pure :func:`assemble_config` function so it can be unit-tested without a
terminal.  Defaults are intentionally empty (users should supply their own
context); the *hints* carry the descriptive guidance.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import yaml


# ---------------------------------------------------------------------------
# Field specification (empty defaults, descriptive hints)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Field:
    key: str                 # dotted path in the answers dict
    prompt: str              # short prompt
    hint: str                # descriptive guidance shown to the user
    example: str = ""        # illustrative example (not a default)
    multi: bool = False      # comma-separated list


FIELDS: List[Field] = [
    Field("project.name", "Project name",
          "A short title for this audit.",
          "30-day readmission fairness audit"),
    Field("project.intended_use", "Intended use",
          "What clinical decision will this model support?",
          "Support referral of discharged patients to transitional care"),
    Field("project.target_population", "Target population",
          "Which patients is the model intended for?",
          "Adults discharged after an index hospital admission"),
    Field("project.clinical_setting", "Clinical setting",
          "Care context, e.g. primary_care, secondary_care, emergency, ICU.",
          "secondary_care"),
    Field("project.prediction_horizon", "Prediction horizon",
          "Over what time window is the outcome predicted?",
          "30 days"),
    Field("project.decision_consequence", "Decision consequence",
          "What happens to a patient flagged high-risk, and the harm of errors?",
          "Additional follow-up; false negatives risk delayed intervention"),
    Field("project.intended_users", "Intended users",
          "Who will act on the model output? (comma-separated)",
          "hospital_clinicians, care_coordinators", multi=True),
    Field("dataset.name", "Dataset name",
          "A registered dataset (e.g. heart_failure_clinical, diabetes_uci, "
          "support2) or 'custom'.",
          "heart_failure_clinical"),
    Field("dataset.sensitive_attr", "Primary sensitive attribute",
          "The main protected attribute column (must be binary for "
          "fairlearn/AIF360 methods).",
          "sex"),
    Field("dataset.label", "Outcome (label) column",
          "The binary outcome column to predict.",
          "DEATH_EVENT"),
    Field("dataset.secondary_sensitive", "Secondary attributes",
          "Additional attributes for subgroup and intersectional analysis "
          "(comma-separated). Leave blank for none.",
          "race, age_group", multi=True),
    Field("model.name", "Model type",
          "logreg (logistic regression) or hgb (histogram gradient boosting).",
          "logreg"),
    Field("model.calibration", "Probability calibration",
          "sigmoid (Platt, safe for small data), isotonic (large data), or none.",
          "sigmoid"),
    Field("threshold.strategy", "Threshold strategy",
          "youden, f1, or fixed. Fixed uses the value 0.5 unless changed.",
          "youden"),
    Field("frameworks", "Reporting frameworks",
          "Framework profiles to generate (comma-separated). Currently: tripod_ai.",
          "tripod_ai", multi=True),
    Field("attestations.ethics_approval", "Ethics approval",
          "Ethics approval reference or a justified 'not applicable'.",
          "Not applicable (public de-identified dataset)"),
    Field("attestations.data_availability_statement", "Data availability",
          "Where the data can be obtained.",
          "UCI Machine Learning Repository"),
    Field("attestations.known_health_inequalities", "Known health inequalities",
          "Documented inequalities relevant to this population (comma-separated).",
          "Sex differences in heart-failure presentation and treatment", multi=True),
]


# ---------------------------------------------------------------------------
# Default representative mitigation set (one per family, where applicable)
# ---------------------------------------------------------------------------

DEFAULT_METHODS: List[str] = [
    "baseline",                 # no mitigation
    "reweight_group",           # training-time reweighting
    "postproc_eopp_slack",      # threshold post-processing (equal opportunity)
    "postproc_min_sensitivity", # clinical-floor guardrail
    "postproc_recalibrate_group",  # score-repair / groupwise recalibration
    "cf_avg",                   # counterfactual averaging
    "deferral_uncertainty",     # selective prediction / deferral
    "fairlearn_eopp",           # fairlearn baseline (optional dep)
    "aif360_eodds",             # AIF360 baseline (optional dep)
]

DEFAULT_METHOD_CONFIGS: Dict[str, Dict[str, Any]] = {
    "postproc_eopp_slack": {"slack": 0.05},
    "postproc_min_sensitivity": {"min_tpr": 0.90},
    "cf_avg": {"weights": "uniform"},
    "deferral_uncertainty": {"signal": "margin", "coverage": 0.90},
}


# ---------------------------------------------------------------------------
# Config assembly (pure, testable)
# ---------------------------------------------------------------------------


def _set_nested(d: Dict[str, Any], dotted: str, value: Any) -> None:
    parts = dotted.split(".")
    cur = d
    for p in parts[:-1]:
        cur = cur.setdefault(p, {})
    cur[parts[-1]] = value


def _get(answers: Dict[str, Any], dotted: str, default: Any = None) -> Any:
    cur: Any = answers
    for p in dotted.split("."):
        if not isinstance(cur, dict) or p not in cur:
            return default
        cur = cur[p]
    return cur


def assemble_config(answers: Dict[str, Any]) -> Dict[str, Any]:
    """Assemble a full report config dict from collected answers.

    ``answers`` may be a flat dotted-key dict or a nested dict; both are
    supported.  Empty answers are omitted so the resulting config stays clean.
    """
    # Normalise flat dotted keys into nested form
    nested: Dict[str, Any] = {}
    for k, v in answers.items():
        if "." in k:
            _set_nested(nested, k, v)
        else:
            nested[k] = v

    def val(path: str, default: Any = "") -> Any:
        return _get(nested, path, default)

    dataset_name = str(val("dataset.name") or "synthetic")
    sensitive = str(val("dataset.sensitive_attr") or "")
    label = str(val("dataset.label") or "")
    secondary = _as_list(val("dataset.secondary_sensitive"))
    model_name = str(val("model.name") or "logreg")
    calibration = str(val("model.calibration") or "sigmoid")
    thr_strategy = str(val("threshold.strategy") or "youden")
    frameworks = _as_list(val("frameworks")) or ["tripod_ai"]

    dataset_block: Dict[str, Any] = {
        "name": dataset_name,
        "raw_dir": "data/raw",
        "processed_dir": "data/processed",
    }
    if sensitive:
        dataset_block["sensitive_attr"] = sensitive
    if label:
        dataset_block["label"] = label
    if secondary:
        dataset_block["extra_attributes"] = secondary

    # Metrics: wire secondary + intersectional (primary | secondary)
    metrics_block: Dict[str, Any] = {
        "compute_delta_baseline": True,
        "secondary_sensitive": secondary,
        "intersectional": [],
        "min_group_n": 30,
    }
    if secondary and sensitive:
        metrics_block["intersectional"] = [
            f"{sensitive}|{sec}" for sec in secondary
        ]

    # Project block (only include non-empty fields)
    project_block: Dict[str, Any] = {}
    for key in ["name", "intended_use", "target_population", "clinical_setting",
                "prediction_horizon", "decision_consequence"]:
        v = val(f"project.{key}")
        if v:
            project_block[key] = v
    users = _as_list(val("project.intended_users"))
    if users:
        project_block["intended_users"] = users

    # Attestations (only non-empty)
    attest_block: Dict[str, Any] = {}
    for key in ["ethics_approval", "data_availability_statement"]:
        v = val(f"attestations.{key}")
        if v:
            attest_block[key] = v
    inequalities = _as_list(val("attestations.known_health_inequalities"))
    if inequalities:
        attest_block["known_health_inequalities"] = inequalities

    cfg: Dict[str, Any] = {
        "seed": 42,
        "dataset": dataset_block,
        "features": {"include_sensitive": True},
        "model": {
            "name": model_name,
            "params": {"C": 1.0} if model_name == "logreg" else {},
            "calibration": calibration,
        },
        "threshold": {"strategy": thr_strategy, "value": 0.5},
        "metrics": metrics_block,
        "outputs": {
            "runs_dir": "outputs/runs",
            "results_csv": "outputs/results.csv",
        },
        "reporting": {
            "project": project_block,
            "frameworks": list(frameworks),
            "methods": list(DEFAULT_METHODS),
            "method_configs": {k: dict(v) for k, v in DEFAULT_METHOD_CONFIGS.items()},
            "attestations": attest_block,
            "report": {
                "formats": ["html", "json"],
                "output_dir": f"outputs/reports/{dataset_name}",
            },
        },
    }
    return cfg


def _as_list(value: Any) -> List[str]:
    if value is None:
        return []
    if isinstance(value, list):
        return [str(v).strip() for v in value if str(v).strip()]
    s = str(value).strip()
    if not s:
        return []
    return [part.strip() for part in s.split(",") if part.strip()]


# ---------------------------------------------------------------------------
# Interactive wizard
# ---------------------------------------------------------------------------


def run_wizard(
    output_path: str,
    *,
    input_fn=input,
    print_fn=print,
) -> Dict[str, Any]:
    """Run the interactive wizard and write a config YAML.

    ``input_fn``/``print_fn`` are injectable for testing. Returns the
    assembled config dict.
    """
    print_fn("")
    print_fn("=== Clinical Fairness Report — configuration wizard ===")
    print_fn("Press Enter to leave a field blank. Hints show what to provide.")
    print_fn("")

    answers: Dict[str, Any] = {}
    for field in FIELDS:
        print_fn(f"{field.prompt}")
        print_fn(f"  hint: {field.hint}")
        if field.example:
            print_fn(f"  e.g.: {field.example}")
        try:
            raw = input_fn("  > ")
        except (EOFError, KeyboardInterrupt):
            raw = ""
        raw = (raw or "").strip()
        if raw:
            answers[field.key] = _as_list(raw) if field.multi else raw
        print_fn("")

    cfg = assemble_config(answers)

    with open(output_path, "w", encoding="utf-8") as f:
        yaml.dump(cfg, f, default_flow_style=False, sort_keys=False, allow_unicode=True)

    print_fn(f"Wrote report config to: {output_path}")
    print_fn(f"Run it with:  python -m cft.cli report --config {output_path}")
    return cfg
