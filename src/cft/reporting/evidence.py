"""Canonical evidence model for clinical fairness reports.

The ``EvidenceBundle`` is a structured, serialisable container that holds
all evidence produced by a single reporting run.  Framework profiles
(TRIPOD+AI, etc.) select and organise items from this bundle rather than
running separate analytical pipelines.

Design principle: evidence is always classified as one of:
  - **complete** (``computed``) -- fully derived from supplied data
  - **partial** -- some, but not all, required evidence is available
  - **declared** -- supplied by the user as metadata or attestation
  - **expert_judgement_required** -- cannot be resolved by software
  - **missing** (``not_assessable``) -- required information unavailable
  - **not_applicable** -- justified as outside the study scope
"""

from __future__ import annotations

import copy
import datetime as dt
import hashlib
import json
import platform
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import yaml

from cft.metrics.fairness import _calibration_slope_intercept
from cft.metrics.utility import net_benefit_curve


# ---------------------------------------------------------------------------
# Evidence status taxonomy (string-typed for JSON serialisation)
# ---------------------------------------------------------------------------

EVIDENCE_COMPUTED = "computed"                 # available calculated evidence, not checklist compliance
EVIDENCE_PARTIAL = "partial"                   # partial automated evidence
EVIDENCE_DECLARED = "declared"                 # user-supplied metadata
EVIDENCE_EXPERT_REQUIRED = "expert_judgement_required"
EVIDENCE_NOT_ASSESSABLE = "not_assessable"     # missing
EVIDENCE_NOT_APPLICABLE = "not_applicable"

# Human-facing labels for report rendering.
STATUS_DISPLAY = {
    EVIDENCE_COMPUTED: "Computed evidence",
    EVIDENCE_PARTIAL: "Partial",
    EVIDENCE_DECLARED: "Declared",
    EVIDENCE_EXPERT_REQUIRED: "Expert Judgement Required",
    EVIDENCE_NOT_ASSESSABLE: "Missing",
    EVIDENCE_NOT_APPLICABLE: "Not Applicable",
}


# ---------------------------------------------------------------------------
# Disclaimer text (design doc section 2.6)
# ---------------------------------------------------------------------------

REPORT_DISCLAIMER = (
    "This report provides automated and user-supplied evidence aligned with "
    "selected reporting and governance frameworks. It does not establish "
    "regulatory compliance, conformity, clinical safety or freedom from bias."
)


# ---------------------------------------------------------------------------
# Renderer -> report-section labels (for framework map "location")
# ---------------------------------------------------------------------------

RENDERER_SECTIONS = {
    "study_context": "Intended Use & Context",
    "data_quality": "Data & Cohort",
    "model_specification": "Model Specification",
    "performance": "Overall Performance",
    "subgroup_performance": "Subgroup Performance",
    "clinical_utility": "Clinical Utility",
    "mitigation": "Mitigation & Trade-offs",
    "limitations": "Limitations",
    "provenance": "Provenance",
}


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


@dataclass
class MetricEstimate:
    """A single metric value with context and uncertainty metadata."""

    metric: str
    value: Optional[float]
    group_attribute: Optional[str] = None
    group_value: Optional[str] = None
    n: Optional[int] = None
    events: Optional[int] = None
    threshold: Optional[float] = None
    split: str = "test"
    status: str = "estimable"
    confidence_interval: Optional[Tuple[float, float]] = None
    method: Optional[str] = None
    warnings: List[str] = field(default_factory=list)
    reason: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        d: Dict[str, Any] = {
            "metric": self.metric,
            "value": _safe_float(self.value),
            "split": self.split,
            "status": self.status,
        }
        if self.group_attribute is not None:
            d["group_attribute"] = self.group_attribute
        if self.group_value is not None:
            d["group_value"] = self.group_value
        if self.n is not None:
            d["n"] = self.n
        if self.events is not None:
            d["events"] = self.events
        if self.threshold is not None:
            d["threshold"] = _safe_float(self.threshold)
        if self.confidence_interval is not None:
            d["confidence_interval"] = [
                _safe_float(self.confidence_interval[0]),
                _safe_float(self.confidence_interval[1]),
            ]
        if self.method is not None:
            d["method"] = self.method
        if self.warnings:
            d["warnings"] = self.warnings
        if self.reason:
            d['reason'] = self.reason
        return d


@dataclass
class SubgroupAnalysis:
    """Per-group metrics and fairness gaps for one stratification attribute."""

    attribute: str
    kind: str  # "primary" | "secondary" | "intersectional"
    groups: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    gaps: Dict[str, float] = field(default_factory=dict)
    descriptive_gaps: Dict[str, Any] = field(default_factory=dict)
    descriptive_gap_warnings: Dict[str, str] = field(default_factory=dict)
    small_group_warning: str = ""

    def to_dict(self) -> Dict[str, Any]:
        result = {
            "attribute": self.attribute,
            "kind": self.kind,
            "groups": _safe_floats_recursive(self.groups),
            "gaps": _safe_floats_recursive(self.gaps),
        }
        if self.descriptive_gaps:
            result["descriptive_gaps"] = _safe_floats_recursive(self.descriptive_gaps)
            result["descriptive_gap_warnings"] = self.descriptive_gap_warnings
            result["small_group_warning"] = self.small_group_warning
        return result


@dataclass
class FrameworkItem:
    """One item in a reporting-framework evidence map."""

    item_id: str
    title: str
    requirement: str
    evidence_status: str  # one of the EVIDENCE_* constants
    evidence_summary: str = ""
    origin: str = ""             # where the evidence came from
    report_location: str = ""    # which report section presents it
    output_value: str = ""       # the resolved content/value shown
    declaration: Optional[str] = None
    limitations: Optional[str] = None
    follow_up: Optional[str] = None

    @property
    def status_label(self) -> str:
        return STATUS_DISPLAY.get(self.evidence_status, self.evidence_status)

    def to_dict(self) -> Dict[str, Any]:
        d: Dict[str, Any] = {
            "item_id": self.item_id,
            "title": self.title,
            "requirement": self.requirement,
            "evidence_status": self.evidence_status,
            "status_label": self.status_label,
            "evidence_summary": self.evidence_summary,
            "origin": self.origin,
            "report_location": self.report_location,
            "output_value": self.output_value,
        }
        if self.declaration:
            d["declaration"] = self.declaration
        if self.limitations:
            d["limitations"] = self.limitations
        if self.follow_up:
            d["follow_up"] = self.follow_up
        return d


@dataclass
class EvidenceBundle:
    """Canonical evidence container for a clinical fairness report."""

    # Run metadata
    run_id: str = ""
    timestamp: str = ""
    seed: int = 42
    schema_version: str = "1.0"
    task_type: str = "classification"
    survival_analysis: Dict[str, Any] = field(default_factory=dict)
    task_analysis: Dict[str, Any] = field(default_factory=dict)

    # Software environment
    software: Dict[str, str] = field(default_factory=dict)

    # Study context (declared by user)
    project_name: str = ""
    intended_use: str = ""
    intended_users: List[str] = field(default_factory=list)
    target_population: str = ""
    clinical_setting: str = ""
    prediction_horizon: str = ""
    decision_consequence: str = ""

    # Data provenance
    dataset_name: str = ""
    dataset_variant: str = ""
    sensitive_attribute: str = ""
    label_name: str = ""
    n_train: int = 0
    n_val: int = 0
    n_test: int = 0
    prevalence_train: float = 0.0
    prevalence_val: float = 0.0
    prevalence_test: float = 0.0

    # Cohort representation (per-group counts on test)
    group_counts: Dict[str, Dict[str, int]] = field(default_factory=dict)

    # Model provenance
    model_type: str = ""
    model_params: Dict[str, Any] = field(default_factory=dict)
    calibration: str = ""
    include_sensitive_in_model: Optional[bool] = None
    threshold_strategy: str = ""
    threshold_value: Optional[float] = None

    # Config provenance
    config_hash: str = ""
    resolved_config: Dict[str, Any] = field(default_factory=dict)

    # Overall performance (test split)
    overall_performance: List[MetricEstimate] = field(default_factory=list)

    # Subgroup performance (primary attribute; flat, for compatibility)
    subgroup_performance: List[MetricEstimate] = field(default_factory=list)

    # Disparity / fairness gap estimates (primary attribute)
    disparity_estimates: List[MetricEstimate] = field(default_factory=list)

    # Structured subgroup analyses (primary + secondary + intersectional)
    subgroup_analyses: List[SubgroupAnalysis] = field(default_factory=list)

    # Calibration analysis (overall + per primary group)
    calibration_analysis: Dict[str, Any] = field(default_factory=dict)

    # Clinical utility (DCA)
    clinical_utility: Dict[str, Any] = field(default_factory=dict)

    # Mitigation results (per-method comparison)
    mitigation_results: List[Dict[str, Any]] = field(default_factory=list)

    # Framework evidence maps
    framework_evidence_maps: Dict[str, List[FrameworkItem]] = field(default_factory=dict)

    # Attestations (user-declared)
    attestations: Dict[str, Any] = field(default_factory=dict)

    # Warnings and limitations
    warnings: List[str] = field(default_factory=list)
    limitations: List[str] = field(default_factory=list)
    report_notes: List[Dict[str, Any]] = field(default_factory=list)
    model_selection: Dict[str, Any] = field(default_factory=dict)

    # Disclaimer
    disclaimer: str = REPORT_DISCLAIMER

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "task_type": self.task_type,
            "survival_analysis": _safe_floats_recursive(self.survival_analysis),
            "task_analysis": _safe_floats_recursive(self.task_analysis),
            "run_id": self.run_id,
            "timestamp": self.timestamp,
            "seed": self.seed,
            "disclaimer": self.disclaimer,
            "software": self.software,
            "study_context": {
                "project_name": self.project_name,
                "intended_use": self.intended_use,
                "intended_users": self.intended_users,
                "target_population": self.target_population,
                "clinical_setting": self.clinical_setting,
                "prediction_horizon": self.prediction_horizon,
                "decision_consequence": self.decision_consequence,
            },
            "data_provenance": {
                "dataset_name": self.dataset_name,
                "dataset_variant": self.dataset_variant,
                "sensitive_attribute": self.sensitive_attribute,
                "label_name": self.label_name,
                "n_train": self.n_train,
                "n_val": self.n_val,
                "n_test": self.n_test,
                "prevalence_train": _safe_float(self.prevalence_train),
                "prevalence_val": _safe_float(self.prevalence_val),
                "prevalence_test": _safe_float(self.prevalence_test),
            },
            "cohort_representation": self.group_counts,
            "model_provenance": {
                "model_type": self.model_type,
                "model_params": self.model_params,
                "calibration": self.calibration,
                "include_sensitive_in_model": self.include_sensitive_in_model,
                "threshold_strategy": self.threshold_strategy,
                "threshold_value": _safe_float(self.threshold_value),
            },
            "config_hash": self.config_hash,
            "overall_performance": [m.to_dict() for m in self.overall_performance],
            "subgroup_performance": [m.to_dict() for m in self.subgroup_performance],
            "disparity_estimates": [m.to_dict() for m in self.disparity_estimates],
            "subgroup_analyses": [a.to_dict() for a in self.subgroup_analyses],
            "calibration_analysis": _safe_floats_recursive(self.calibration_analysis),
            "clinical_utility": _safe_floats_recursive(self.clinical_utility),
            "mitigation_results": _safe_floats_recursive(self.mitigation_results),
            "framework_evidence_maps": {
                k: [item.to_dict() for item in items]
                for k, items in self.framework_evidence_maps.items()
            },
            "attestations": self.attestations,
            "warnings": self.warnings,
            "limitations": self.limitations,
            "report_notes": copy.deepcopy(self.report_notes),
            "model_selection": copy.deepcopy(self.model_selection),
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, sort_keys=False)

    @classmethod
    def from_dict(cls, value, *, resolved_config=None):
        """Load recorded evidence for presentation; do not infer execution facts."""
        from dataclasses import fields
        def construct(kind, data):
            allowed={f.name for f in fields(kind)}
            return kind(**{k:copy.deepcopy(v) for k,v in data.items() if k in allowed})
        result=construct(cls,value)
        for section in ('study_context','data_provenance','model_provenance'):
            for key,item in value.get(section,{}).items():
                if key in {f.name for f in fields(cls)}:
                    setattr(result,key,copy.deepcopy(item))
        result.group_counts=copy.deepcopy(value.get('cohort_representation',{}))
        for key in ('overall_performance','subgroup_performance','disparity_estimates'):
            setattr(result,key,[construct(MetricEstimate,item) for item in value.get(key,[])])
        result.subgroup_analyses=[construct(SubgroupAnalysis,item) for item in value.get('subgroup_analyses',[])]
        result.framework_evidence_maps={name:[construct(FrameworkItem,item) for item in items]
                                        for name,items in value.get('framework_evidence_maps',{}).items()}
        result.resolved_config=copy.deepcopy(resolved_config or {})
        return result


# ---------------------------------------------------------------------------
# Builder: construct an EvidenceBundle from _run_one() outputs
# ---------------------------------------------------------------------------


def build_evidence_bundle(
    metrics: Dict[str, Any],
    preds: pd.DataFrame,
    cfg: Dict[str, Any],
    *,
    reporting_cfg: Optional[Dict[str, Any]] = None,
    methods_results: Optional[List[Tuple[str, Dict[str, Any], pd.DataFrame]]] = None,
) -> EvidenceBundle:
    """Build an ``EvidenceBundle`` from a completed experiment run."""
    reporting_cfg = reporting_cfg or {}
    project = reporting_cfg.get("project", {})
    attestations = reporting_cfg.get("attestations", {})

    run_id = str(metrics.get("run_id", ""))
    timestamp = dt.datetime.utcnow().isoformat(timespec="seconds") + "Z"
    seed = int(metrics.get("seed", cfg.get("seed", 42)))

    software = _software_environment()

    cfg_blob = json.dumps(cfg, sort_keys=True).encode("utf-8")
    config_hash = hashlib.sha256(cfg_blob).hexdigest()[:16]

    dataset_name = str(metrics.get("dataset_base", metrics.get("dataset", "")))
    dataset_variant = str(metrics.get("dataset_variant", ""))
    sensitive_attr = str(cfg.get("dataset", {}).get("sensitive_attr", "") or "")

    test_preds = preds[preds["split"] == "test"]
    val_preds = preds[preds["split"] == "val"]
    n_test = len(test_preds)
    n_val = len(val_preds)
    n_train = metrics.get("analysis_provenance", {}).get("n_train", 0)

    prevalence_test = float(test_preds["y"].mean()) if n_test > 0 else 0.0
    prevalence_val = float(val_preds["y"].mean()) if n_val > 0 else 0.0

    thr = float(metrics["threshold"]) if metrics.get("threshold") is not None else None
    test_metrics = metrics.get("test", {})

    # Group counts (primary attribute) on test split
    group_counts: Dict[str, Dict[str, int]] = {}
    if "A" in test_preds.columns and n_test > 0:
        for g, grp in test_preds.groupby("A"):
            group_counts[str(g)] = {
                "n": len(grp),
                "events": int(grp["y"].sum()),
            }

    # -- Overall performance ------------------------------------------------
    overall_perf: List[MetricEstimate] = []
    thresholded = {"precision", "recall", "f1", "specificity", "npv",
                   "pos_rate", "net_benefit"}
    for mname in ["auroc", "auprc", "brier", "ece_10", "accuracy",
                   "balanced_accuracy", "precision", "recall", "f1",
                   "specificity", "npv", "pos_rate", "net_benefit"]:
        val = test_metrics.get(mname)
        if val is None:
            continue
        overall_perf.append(MetricEstimate(
            metric=mname,
            value=float(val),
            n=n_test,
            events=int(test_preds["y"].sum()) if n_test > 0 else None,
            threshold=thr if mname in thresholded else None,
            split="test",
            warnings=[f"At threshold={thr:.4f}"] if mname in thresholded and thr is not None else [],
        ))

    # -- Structured subgroup analyses (primary + secondary + intersectional)-
    subgroup_analyses: List[SubgroupAnalysis] = []

    primary_analysis = _subgroup_analysis_from_metrics(
        sensitive_attr or "group", test_metrics, "primary", thr,
    )
    if primary_analysis is not None:
        # attach events from group_counts where available
        for g, info in group_counts.items():
            if g in primary_analysis.groups:
                primary_analysis.groups[g]["events"] = info["events"]
        subgroup_analyses.append(primary_analysis)

    extra_sensitive = test_metrics.get("extra_sensitive", {})
    for attr_name, attr_metrics in extra_sensitive.items():
        kind = "intersectional" if "|" in str(attr_name) else "secondary"
        analysis = _subgroup_analysis_from_metrics(
            str(attr_name), attr_metrics, kind, thr,
        )
        if analysis is not None:
            subgroup_analyses.append(analysis)

    # Optional descriptive view: retain the size-filtered metrics above for
    # auditability; use observed per-group rates for an explicitly warned view.
    report_cfg = cfg.get("reporting", {}).get("report", {})
    if report_cfg.get("small_group_gaps") == "include_with_warning":
        size_warning_n = max(30, int(cfg.get("metrics", {}).get("min_group_n", 0)))
        for analysis in subgroup_analyses:
            _add_descriptive_small_group_gaps(analysis, size_warning_n)

    # -- Flat primary subgroup + disparity (backward compatibility) ---------
    subgroup_perf: List[MetricEstimate] = []
    disparity_est: List[MetricEstimate] = []
    if primary_analysis is not None:
        for g_name, g_data in primary_analysis.groups.items():
            n_g = int(g_data.get("n", 0))
            for mname in ["tpr", "fpr", "accuracy", "precision", "tnr",
                           "brier", "ece", "calib_slope", "calib_intercept",
                           "pos_rate"]:
                val = g_data.get(mname)
                if val is None:
                    continue
                est = MetricEstimate(
                    metric=mname,
                    value=float(val),
                    group_attribute=sensitive_attr,
                    group_value=str(g_name),
                    n=n_g,
                    split="test",
                    threshold=thr if mname in ("tpr", "fpr", "precision",
                                                "tnr", "pos_rate") else None,
                )
                if n_g < 30:
                    est.warnings.append(f"Small group (n={n_g})")
                    est.status = "high_uncertainty"
                subgroup_perf.append(est)
        for mname, val in primary_analysis.gaps.items():
            if val is None:
                continue
            disparity_est.append(MetricEstimate(
                metric=mname,
                value=float(val),
                n=n_test,
                split="test",
                threshold=thr,
            ))

    # -- Calibration analysis ----------------------------------------------
    calibration_analysis = _build_calibration_analysis(test_preds, test_metrics)

    # -- Clinical utility (DCA) ---------------------------------------------
    clinical_util: Dict[str, Any] = {}
    if n_test > 0:
        y_test = test_preds["y"].to_numpy(dtype=int)
        p_test = test_preds["p"].to_numpy(dtype=float)
        try:
            clinical_util["dca_curve"] = net_benefit_curve(y_test, p_test)
            clinical_util["decision_threshold"] = thr
            nb_val = test_metrics.get("net_benefit")
            if nb_val is not None:
                clinical_util["net_benefit_at_threshold"] = float(nb_val)
            nb_ta = test_metrics.get("net_benefit_treat_all")
            if nb_ta is not None:
                clinical_util["net_benefit_treat_all"] = float(nb_ta)
            clinical_util["prevalence"] = prevalence_test
        except Exception:
            pass

    # -- Mitigation results -------------------------------------------------
    mitigation_list: List[Dict[str, Any]] = []
    if methods_results:
        baseline_test = None
        for m_name, m_metrics, _ in methods_results:
            if m_name == "baseline":
                baseline_test = m_metrics.get("test", {})
                break
        for m_name, m_metrics, _ in methods_results:
            m_test = m_metrics.get("test", {})
            entry: Dict[str, Any] = {
                "method": m_name,
                "method_family": str(m_metrics.get("method_family", "")),
                "method_params": m_metrics.get("method_params", {}),
            }
            for k in ["auroc", "auprc", "brier", "balanced_accuracy",
                       "recall", "specificity", "precision", "npv", "f1",
                       "net_benefit", "coverage", "dp_gap", "eopp_gap",
                       "eodds_gap", "worst_group_accuracy", "specificity_gap"]:
                v = m_test.get(k)
                if v is not None:
                    entry[k] = _safe_float(float(v))
            # Deltas vs baseline for headline metrics
            if baseline_test is not None and m_name != "baseline":
                for k in ["auroc", "recall", "eopp_gap", "dp_gap"]:
                    bv = baseline_test.get(k)
                    mv = m_test.get(k)
                    if bv is not None and mv is not None:
                        entry[f"delta_{k}"] = _safe_float(float(mv) - float(bv))
            entry["deploy_requires_A"] = bool(m_metrics.get("deploy_requires_A", False))
            entry["mitigation_requires_A"] = bool(m_metrics.get("mitigation_requires_A", False))
            mitigation_list.append(entry)

    # -- Warnings -----------------------------------------------------------
    warnings_list_bundle: List[str] = []
    if 0 < n_test < 100:
        warnings_list_bundle.append(
            f"Test set is small (n={n_test}); estimates may be unstable."
        )
    for g_name, g_info in group_counts.items():
        if g_info["n"] < 30:
            warnings_list_bundle.append(
                f"Group '{g_name}' has only {g_info['n']} test samples; "
                f"subgroup estimates are unreliable."
            )
        if g_info["events"] < 10:
            warnings_list_bundle.append(
                f"Group '{g_name}' has only {g_info['events']} events; "
                f"event-conditioned metrics (sensitivity, PPV) are unreliable."
            )
    # Intersectional support warnings
    for analysis in subgroup_analyses:
        if analysis.kind == "intersectional":
            tiny = [g for g, d in analysis.groups.items() if int(d.get("n", 0)) < 30]
            if tiny:
                warnings_list_bundle.append(
                    f"Intersectional strata ({analysis.attribute}) with <30 samples: "
                    f"{', '.join(tiny[:6])}{'...' if len(tiny) > 6 else ''}."
                )

    # -- Limitations --------------------------------------------------------
    limitations: List[str] = []

    bundle = EvidenceBundle(
        run_id=run_id,
        timestamp=timestamp,
        seed=seed,
        software=software,
        project_name=str(project.get("name", "")),
        intended_use=str(project.get("intended_use", "")).strip(),
        intended_users=list(project.get("intended_users", [])),
        target_population=str(project.get("target_population", "")).strip(),
        clinical_setting=str(project.get("clinical_setting", "")),
        prediction_horizon=str(project.get("prediction_horizon", "")),
        decision_consequence=str(project.get("decision_consequence", "")).strip(),
        dataset_name=dataset_name,
        dataset_variant=dataset_variant,
        sensitive_attribute=sensitive_attr,
        label_name=str(cfg.get("dataset", {}).get("label", "")),
        n_train=n_train,
        n_val=n_val,
        n_test=n_test,
        prevalence_test=prevalence_test,
        prevalence_val=prevalence_val,
        group_counts=group_counts,
        model_type=str(cfg.get("model", {}).get("name", "")),
        model_params=dict(cfg.get("model", {}).get("params", {})),
        calibration=str(cfg.get("model", {}).get("calibration", "")),
        include_sensitive_in_model=cfg.get("features", {}).get("include_sensitive"),
        threshold_strategy=str(cfg.get("threshold", {}).get("strategy", "")),
        threshold_value=thr,
        config_hash=config_hash,
        resolved_config=copy.deepcopy(cfg),
        overall_performance=overall_perf,
        subgroup_performance=subgroup_perf,
        disparity_estimates=disparity_est,
        subgroup_analyses=subgroup_analyses,
        calibration_analysis=calibration_analysis,
        clinical_utility=clinical_util,
        mitigation_results=mitigation_list,
        attestations=attestations,
        warnings=warnings_list_bundle,
        limitations=limitations,
    )
    from .notes import record_execution, record_data_warnings
    provenance = metrics.get('analysis_provenance', {})
    if provenance.get('origin') == 'executed' and provenance.get('recorded_by') == 'cft.runtime.run' and all(k in provenance for k in ('model_fit','preprocessing_fit')):
        record_execution(bundle, model_fit=provenance['model_fit'], preprocessing_fit=provenance['preprocessing_fit'],
                         threshold_fit=provenance.get('threshold_selection'), calibration_fit=provenance.get('calibration_fit'),
                         evaluation=provenance.get('evaluation','not recorded'))
    elif provenance:
        from .notes import add_note
        details={key:value for key,value in provenance.items() if key in
                 ('model_fit','preprocessing_fit','threshold_selection','calibration_fit','evaluation') and value is not None}
        if details:
            add_note(bundle,'user_input','supplied.analysis','model','Supplied analysis details',
                     'supplied_metrics.analysis_provenance',details=details)
    record_data_warnings(bundle, 'cft.binary_data_assessment')
    if metrics.get('model_selection'):
        from cft.runtime.model_selection import attach_selection
        bundle.model_params=copy.deepcopy(metrics['selected_model_params'])
        attach_selection(bundle,metrics['model_selection'])
    return bundle


# ---------------------------------------------------------------------------
# Subgroup / calibration helpers
# ---------------------------------------------------------------------------


_GROUP_METRIC_KEYS = ["n", "pos_rate", "tpr", "fpr", "accuracy", "precision",
                      "tnr", "brier", "ece", "calib_slope", "calib_intercept"]
_GAP_KEYS = ["dp_gap", "eopp_gap", "eodds_gap", "precision_gap", "recall_gap",
             "specificity_gap", "group_ece_gap", "worst_group_accuracy",
             "worst_group_ece", "worst_group_brier", "worst_calib_slope_dev",
             "n_groups", "n_groups_excluded"]


def _add_descriptive_small_group_gaps(analysis: SubgroupAnalysis, size_warning_n: int) -> None:
    """Include small groups for descriptive comparisons, never impute rates.

    Undefined rates (for example sensitivity with no events) are omitted.
    At least two defined rates are required for each gap. Equalized odds
    requires both its sensitivity-gap and FPR-gap components to be defined.
    """
    small = {g for g, row in analysis.groups.items() if row.get("n", 0) < size_warning_n}
    if not small:
        return
    analysis.small_group_warning = (
        f"Small-group gaps: descriptive estimates include groups with n < {size_warning_n}; "
        "these gaps can be unstable and driven by very few patients or events. "
        "They are exploratory point estimates, not evidence of a reliable difference or absence of bias. "
        "Each gap uses groups with a defined rate; rates with zero denominators are omitted. "
        "A dash means fewer than two groups have defined rates. "
        "Worst-group accuracy uses all observed groups. "
        "The original size-filtered metrics remain in the evidence file."
    )
    def summary(key: str, minimum: bool = False):
        values = []
        names = []
        for name, row in analysis.groups.items():
            value = row.get(key)
            if value is not None and np.isfinite(value):
                values.append(float(value))
                names.append(name)
        value = (min(values) if minimum else max(values) - min(values)) \
            if len(values) >= (1 if minimum else 2) else None
        return value, names

    summaries = {}
    for metric, rate in {"dp_gap": "pos_rate", "eopp_gap": "tpr", "recall_gap": "tpr",
                         "specificity_gap": "tnr", "precision_gap": "precision",
                         "group_ece_gap": "ece", "_fpr_gap": "fpr",
                         "worst_group_accuracy": "accuracy"}.items():
        summaries[metric] = summary(rate, metric == "worst_group_accuracy")
    eo, eo_names = summaries["eopp_gap"]
    fpr, fpr_names = summaries.pop("_fpr_gap")
    summaries["eodds_gap"] = (max(eo, fpr) if eo is not None and fpr is not None else None,
                               list(set(eo_names) | set(fpr_names)))
    for metric, (value, names) in summaries.items():
        analysis.descriptive_gaps[metric] = value
        if value is None:
            analysis.descriptive_gap_warnings[metric] = "Not estimated: fewer than two defined group rates (or an equalized-odds component is unavailable)."
        elif small.intersection(names):
            analysis.descriptive_gap_warnings[metric] = "Small groups included; unstable descriptive estimate."


def _subgroup_analysis_from_metrics(
    attribute: str,
    metrics_block: Dict[str, Any],
    kind: str,
    thr: float,
) -> Optional[SubgroupAnalysis]:
    """Build a SubgroupAnalysis from a fairness metrics block (per_group + gaps)."""
    per_group = metrics_block.get("per_group")
    if not per_group:
        return None
    groups: Dict[str, Dict[str, Any]] = {}
    for g_name, g_data in per_group.items():
        row: Dict[str, Any] = {}
        for k in _GROUP_METRIC_KEYS:
            v = g_data.get(k)
            if v is not None:
                row[k] = _safe_float(float(v)) if isinstance(v, (int, float)) else v
        row["n"] = int(g_data.get("n", 0))
        groups[str(g_name)] = row
    gaps: Dict[str, Any] = {}
    for k in _GAP_KEYS:
        v = metrics_block.get(k)
        if v is not None:
            gaps[k] = _safe_float(float(v)) if isinstance(v, (int, float)) else v
    return SubgroupAnalysis(attribute=attribute, kind=kind, groups=groups, gaps=gaps)


def _reliability_bins(y: np.ndarray, p: np.ndarray, *, bins: int = 10) -> Dict[str, List[float]]:
    y = np.asarray(y, dtype=float)
    p = np.clip(np.asarray(p, dtype=float), 0.0, 1.0)
    edges = np.linspace(0.0, 1.0, bins + 1)
    mean_pred: List[float] = []
    obs_freq: List[float] = []
    counts: List[int] = []
    for i, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
        mask = (p >= lo) & (p < hi) if i < bins - 1 else (p >= lo) & (p <= hi)
        if not np.any(mask):
            continue
        mean_pred.append(float(p[mask].mean()))
        obs_freq.append(float(y[mask].mean()))
        counts.append(int(mask.sum()))
    return {"mean_pred": mean_pred, "obs_freq": obs_freq, "count": counts}


def _build_calibration_analysis(
    test_preds: pd.DataFrame,
    test_metrics: Dict[str, Any],
) -> Dict[str, Any]:
    if test_preds.empty:
        return {}
    y = test_preds["y"].to_numpy(dtype=int)
    p = test_preds["p"].to_numpy(dtype=float)
    slope, intercept = _calibration_slope_intercept(y, p)
    analysis: Dict[str, Any] = {
        "observed_label": "Observed frequency",
        "estimator": {"method":"empirical_frequency", "binning":"equal_width", "bins":10},
        "overall": {
            "slope": _safe_float(slope),
            "intercept": _safe_float(intercept),
            "bins": _reliability_bins(y, p),
        }
    }
    # Per primary-group reliability (preds only carries the primary attribute)
    if "A" in test_preds.columns:
        per_group: Dict[str, Any] = {}
        for g, grp in test_preds.groupby("A"):
            if len(grp) < 20:
                continue
            yg = grp["y"].to_numpy(dtype=int)
            pg = grp["p"].to_numpy(dtype=float)
            gs, gi = _calibration_slope_intercept(yg, pg)
            per_group[str(g)] = {
                "slope": _safe_float(gs),
                "intercept": _safe_float(gi),
                "bins": _reliability_bins(yg, pg, bins=6),
            }
        if per_group:
            analysis["per_group"] = per_group
    return analysis


def _software_environment() -> Dict[str, str]:
    from cft import __version__
    software = {
        "cft": __version__,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
    }
    for mod_name, key in [("sklearn", "scikit_learn"), ("numpy", "numpy"),
                          ("pandas", "pandas")]:
        try:
            mod = __import__(mod_name)
            software[key] = mod.__version__
        except Exception:
            pass
    from importlib.metadata import version, PackageNotFoundError
    for package in ("fairlearn", "aif360"):
        try:
            software[package] = version(package)
        except PackageNotFoundError:
            pass
    return software


# ---------------------------------------------------------------------------
# Framework profile loading + evidence mapping
# ---------------------------------------------------------------------------


def load_framework_profile(framework_id: str) -> List[Dict[str, Any]]:
    """Load a framework profile YAML and return item definitions."""
    profiles_dir = Path(__file__).parent / "profiles"
    path = profiles_dir / f"{framework_id}.yaml"
    if not path.exists():
        raise ValueError(
            f"Unknown framework '{framework_id}'. "
            f"Available: {[p.stem for p in profiles_dir.glob('*.yaml')]}"
        )
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return data.get("items", [])


def map_evidence_to_framework(
    bundle: EvidenceBundle,
    framework_id: str,
) -> List[FrameworkItem]:
    """Map evidence bundle contents to a framework's checklist items."""
    items_defs = load_framework_profile(framework_id)
    result: List[FrameworkItem] = []

    for item_def in items_defs:
        evidence_paths = item_def.get("evidence_paths", [])
        default_status = item_def.get("default_evidence_type", EVIDENCE_EXPERT_REQUIRED)
        renderer = item_def.get("renderer")

        status, summary = _resolve_evidence(bundle, evidence_paths, default_status)
        required_missing=[p for p in item_def.get('required_evidence',[]) if not _has_evidence(bundle,p)]
        if required_missing and status in (EVIDENCE_COMPUTED,EVIDENCE_PARTIAL):
            status=EVIDENCE_PARTIAL
            summary+=' Not demonstrated: '+', '.join(required_missing)+'.'
        model_only={'model_provenance','overall_performance','subgroup_performance','disparity_estimates','calibration_analysis','clinical_utility','mitigation_results','predictor_specification','preprocessing','validation_strategy','overall_uncertainty','subgroup_uncertainty'}
        if bundle.task_analysis.get('audit_status')=='descriptive' and evidence_paths and set(evidence_paths)<=model_only:
            status=EVIDENCE_NOT_APPLICABLE;summary='Dataset-only audit: no prediction model was evaluated.'
        origin = _item_origin(bundle, evidence_paths, status)
        location = RENDERER_SECTIONS.get(renderer, "—") if renderer else "—"
        output_value = _item_output(bundle, renderer, status, evidence_paths)

        result.append(FrameworkItem(
            item_id=item_def["item_id"],
            title=item_def["title"],
            requirement=item_def["requirement"],
            evidence_status=status,
            evidence_summary=summary,
            origin=origin,
            report_location=location,
            output_value=output_value,
        ))
    return result


def _resolve_evidence(
    bundle: EvidenceBundle,
    evidence_paths: List[str],
    default_status: str,
) -> Tuple[str, str]:
    """Determine evidence status and a short summary for an item."""
    if not evidence_paths:
        if default_status == EVIDENCE_EXPERT_REQUIRED:
            return EVIDENCE_EXPERT_REQUIRED, "Requires human assessment."
        return EVIDENCE_NOT_ASSESSABLE, "No automated evidence available."

    found: List[str] = []
    missing: List[str] = []
    declared: List[str] = []
    for path in evidence_paths:
        if _has_evidence(bundle, path):
            found.append(path)
        elif _has_declared(bundle, path):
            declared.append(path)
        else:
            missing.append(path)

    if found and not missing and not declared:
        return EVIDENCE_COMPUTED, f"Computed from: {', '.join(found)}."
    if found and (missing or declared):
        detail = f"Available: {', '.join(found)}."
        if declared:
            detail += f" Declared: {', '.join(declared)}."
        if missing:
            detail += f" Missing: {', '.join(missing)}."
        return EVIDENCE_PARTIAL, detail
    if declared and not found:
        return EVIDENCE_DECLARED, f"User-declared: {', '.join(declared)}."
    # Nothing found or declared
    if default_status == EVIDENCE_EXPERT_REQUIRED:
        return EVIDENCE_EXPERT_REQUIRED, "Requires human assessment."
    return EVIDENCE_NOT_ASSESSABLE, "No evidence supplied for this item."


def _has_evidence(bundle: EvidenceBundle, path: str) -> bool:
    """Check if a named (computed) evidence path has data in the bundle."""
    mapping = {
        "overall_performance": bundle.task_analysis.get('audit_status')!='descriptive' and any(m.value is not None and m.metric in ('accuracy','auroc','recall','specificity','mae','rmse','r2','macro_f1','weighted_f1','harrell_c','uno_c','td_auc','ipcw_brier','brier','log_loss','multiclass_brier') for m in bundle.overall_performance),
        "subgroup_performance": bundle.task_analysis.get('audit_status')!='descriptive' and (any(m.value is not None for m in bundle.subgroup_performance) or any(any(v is not None for k,v in g.items() if k in ('tpr','accuracy','mae','rmse')) for a in bundle.subgroup_analyses for g in a.groups.values())),
        "disparity_estimates": bool(bundle.disparity_estimates),
        "calibration_analysis": bool(bundle.calibration_analysis),
        "clinical_utility": bool(bundle.clinical_utility),
        "mitigation_results": bool(bundle.mitigation_results),
        "cohort_representation": bool(bundle.group_counts or bundle.task_analysis.get('descriptive_audit',{}).get('overall',{}).get('n')),
        "data_provenance": bool(bundle.task_analysis.get('provenance',{}).get('sha256')),
        "model_provenance": False,
        "study_context": False,
        "study_context.fairness_rationale": False,
        "overall_uncertainty": any(m.value is not None for m in bundle.overall_performance) and all(m.confidence_interval is not None for m in bundle.overall_performance if m.value is not None),
        "subgroup_uncertainty": bool(bundle.subgroup_analyses) and all(g.get('confidence_intervals') for a in bundle.subgroup_analyses for g in a.groups.values()),
        "software_environment": bool(bundle.software),
        "limitations_warnings": bool(bundle.warnings or bundle.limitations or any(n.get('section')=='limitations' for n in bundle.report_notes)),
    }
    return mapping.get(path, False)


def _has_declared(bundle: EvidenceBundle, path: str) -> bool:
    """Check if a path is satisfied by user-declared content."""
    declared={
        'data_provenance':bool(bundle.dataset_name),
        'model_provenance':bool(bundle.model_type),
        'predictor_specification':bool(bundle.attestations.get('predictors') or bundle.resolved_config.get('dataset',{}).get('predictor_columns') or bundle.resolved_config.get('features',{}).get('predictor_columns')),
        'preprocessing':bool(bundle.attestations.get('preprocessing')),
        'validation_strategy':bool(bundle.attestations.get('evaluation_design')),
        'study_context.fairness_rationale':bool(bundle.attestations.get('fairness_rationale') or bundle.resolved_config.get('reporting',{}).get('project',{}).get('fairness_rationale')),
    }
    if path in declared:return declared[path]
    if path == "attestations":
        return any(bool(v) for v in bundle.attestations.values())
    if path.startswith("attestations."):
        key = path.split(".", 1)[1]
        return bool(bundle.attestations.get(key))
    if path == "study_context":
        return bool(bundle.intended_use or bundle.project_name
                    or bundle.target_population)
    if path.startswith("study_context."):
        key = path.split(".", 1)[1]
        return bool(getattr(bundle, key, None))
    return False


def _item_origin(bundle: EvidenceBundle, evidence_paths: List[str], status: str) -> str:
    if status in (EVIDENCE_COMPUTED, EVIDENCE_PARTIAL):
        return "Calculated/recorded evidence; see item details"
    if status == EVIDENCE_DECLARED:
        if any(p in ('model_provenance','data_provenance','predictor_specification','preprocessing','validation_strategy') for p in evidence_paths):
            return 'Supplied model/data specification or context'
        for path in evidence_paths:
            if path.startswith("attestations"):
                return "config: reporting.attestations"
            if path.startswith("study_context"):
                return "config: reporting.project"
        return "config: reporting"
    if status == EVIDENCE_EXPERT_REQUIRED:
        return "Human assessment required"
    return "Not provided in inputs"


def _item_output(
    bundle: EvidenceBundle,
    renderer: Optional[str],
    status: str,
    evidence_paths: List[str],
) -> str:
    """Produce a concise resolved value shown in the framework map."""
    if status in (EVIDENCE_EXPERT_REQUIRED, EVIDENCE_NOT_ASSESSABLE):
        return "—"

    def _first(seq: List[MetricEstimate], name: str) -> Optional[float]:
        for m in seq:
            if m.metric == name:
                return m.value
        return None

    # Attestation-backed declared items
    if status == EVIDENCE_DECLARED:
        for path in evidence_paths:
            if path.startswith("attestations."):
                key = path.split(".", 1)[1]
                val = bundle.attestations.get(key)
                return _truncate(_stringify(val))
            if path.startswith("study_context."):
                key = path.split(".", 1)[1]
                return _truncate(_stringify(getattr(bundle, key, "")))
        if bundle.intended_use:
            return _truncate(bundle.intended_use)
        if bundle.attestations:
            filled = [f"{k}" for k, v in bundle.attestations.items() if v]
            return _truncate(", ".join(filled)) if filled else "—"
        return "—"

    # Computed / partial items -> renderer-specific summary
    if renderer == "study_context":
        return _truncate(bundle.intended_use or bundle.project_name or "—")
    if renderer == "data_quality":
        role='dataset' if bundle.task_analysis.get('audit_status')=='descriptive' else 'evaluation' if bundle.task_analysis.get('audit_input_contract') else 'test'
        return f"{bundle.n_test} {role} records; {len(bundle.group_counts)} groups"
    if renderer == "model_specification":
        return f"{bundle.model_type}; calibration={bundle.calibration}"
    if renderer == "performance":
        if bundle.task_type in ("regression", "multiclass"):
            key = "mae" if bundle.task_type == "regression" else "macro_f1"
            value = _first(bundle.overall_performance, key)
            return f"{key}={value:.3f}" if value is not None else "computed"
        if bundle.task_type == "right_censored_survival":
            value = _first(bundle.overall_performance, "td_auc")
            return f"Time-dependent AUC={value:.3f}" if value is not None else "computed"
        auroc = _first(bundle.overall_performance, "auroc")
        return f"AUROC={auroc:.3f}" if auroc is not None else "computed"
    if renderer == "subgroup_performance":
        gap = _first(bundle.disparity_estimates, "eopp_gap")
        n_an = len(bundle.subgroup_analyses)
        gap_s = f"EOpp gap={gap:.3f}" if gap is not None else "gaps computed"
        return f"{n_an} attribute(s); {gap_s}"
    if renderer == "clinical_utility":
        nb = bundle.clinical_utility.get("net_benefit_at_threshold")
        thr = bundle.clinical_utility.get("decision_threshold")
        if nb is not None and thr is not None:
            return f"Net benefit={nb:.3f} at pt={thr:.2f}"
        return "DCA computed"
    if renderer == "mitigation":
        return f"{len(bundle.mitigation_results)} method(s) compared"
    if renderer == "limitations":
        count=len({n['text'] for n in bundle.report_notes if n.get('section')=='limitations'} | set(bundle.warnings) | set(bundle.limitations))
        return f"{count} recorded note(s)"
    if renderer == "provenance":
        return f"hash {bundle.config_hash}"
    return "computed"


# ---------------------------------------------------------------------------
# Serialisation helpers
# ---------------------------------------------------------------------------


def _stringify(val: Any) -> str:
    if val is None:
        return ""
    if isinstance(val, (list, tuple)):
        return "; ".join(str(v) for v in val)
    return str(val)


def _truncate(text: str, limit: int = 90) -> str:
    text = " ".join(str(text).split())
    if len(text) <= limit:
        return text or "—"
    return text[: limit - 1].rstrip() + "…"


def _safe_float(v: Any) -> Any:
    if isinstance(v, float) and (np.isnan(v) or np.isinf(v)):
        return None
    return v


def _safe_floats_recursive(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _safe_floats_recursive(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_safe_floats_recursive(v) for v in obj]
    if isinstance(obj, float):
        return _safe_float(obj)
    if isinstance(obj, np.floating):
        return _safe_float(float(obj))
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.ndarray):
        return _safe_floats_recursive(obj.tolist())
    return obj
