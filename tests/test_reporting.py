"""Tests for the clinical fairness reporting module.

Uses the synthetic dataset (no download needed) and calls _run_one()
directly, matching the existing test pattern.
"""

import json

import numpy as np
import pandas as pd
import pytest

from cft.cli import _run_one
from cft.reporting import plots
from cft.reporting.config_wizard import (
    DEFAULT_METHODS,
    assemble_config,
    run_wizard,
    _as_list,
)
from cft.reporting.evidence import (
    EVIDENCE_COMPUTED,
    EVIDENCE_DECLARED,
    EVIDENCE_EXPERT_REQUIRED,
    EVIDENCE_NOT_APPLICABLE,
    EVIDENCE_NOT_ASSESSABLE,
    EVIDENCE_PARTIAL,
    STATUS_DISPLAY,
    EvidenceBundle,
    FrameworkItem,
    MetricEstimate,
    SubgroupAnalysis,
    build_evidence_bundle,
    load_framework_profile,
    map_evidence_to_framework,
    _subgroup_analysis_from_metrics,
    _reliability_bins,
    _safe_float,
    _safe_floats_recursive,
)
from cft.reporting.render import (
    render_html_report,
    write_report_outputs,
    _build_subgroup_sections,
    _build_kpis,
    _fmt,
)

_VALID_STATUSES = {
    EVIDENCE_COMPUTED, EVIDENCE_PARTIAL, EVIDENCE_DECLARED,
    EVIDENCE_EXPERT_REQUIRED, EVIDENCE_NOT_ASSESSABLE, EVIDENCE_NOT_APPLICABLE,
}


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _base_cfg(dataset_name: str = "synthetic") -> dict:
    return {
        "seed": 42,
        "outputs": {"runs_dir": "outputs/runs", "results_csv": "outputs/results_test.csv"},
        "dataset": {"name": dataset_name, "raw_dir": "data/raw", "processed_dir": "data/processed"},
        "features": {"include_sensitive": True},
        "model": {"name": "logreg", "params": {}, "calibration": "none"},
        "threshold": {"strategy": "youden", "value": 0.5},
        "metrics": {"compute_delta_baseline": True, "secondary_sensitive": [], "intersectional": []},
        "method": {"name": "baseline", "params": {}},
    }


def _reporting_cfg() -> dict:
    return {
        "project": {
            "name": "Test Report",
            "intended_use": "Risk stratification for testing",
            "intended_users": ["researchers"],
            "target_population": "Synthetic population",
            "clinical_setting": "test_environment",
            "prediction_horizon": "N/A",
            "decision_consequence": "No real consequence (test)",
        },
        "frameworks": ["tripod_ai"],
        "attestations": {
            "ethics_approval": "Not applicable (synthetic data)",
            "data_availability_statement": "Synthetic data generated at runtime",
        },
    }


@pytest.fixture(scope="module")
def baseline_run():
    """Run baseline once and reuse across tests."""
    cfg = _base_cfg()
    metrics, preds = _run_one(cfg, "baseline")
    return cfg, metrics, preds


# ---------------------------------------------------------------------------
# MetricEstimate tests
# ---------------------------------------------------------------------------


class TestMetricEstimate:
    def test_basic_to_dict(self):
        est = MetricEstimate(metric="auroc", value=0.85, n=100, split="test")
        d = est.to_dict()
        assert d["metric"] == "auroc"
        assert d["value"] == 0.85
        assert d["n"] == 100
        assert d["split"] == "test"

    def test_nan_value_serialises(self):
        est = MetricEstimate(metric="gap", value=float("nan"))
        d = est.to_dict()
        assert d["value"] is None

    def test_group_fields(self):
        est = MetricEstimate(
            metric="tpr",
            value=0.9,
            group_attribute="sex",
            group_value="female",
            n=50,
            events=10,
            threshold=0.3,
        )
        d = est.to_dict()
        assert d["group_attribute"] == "sex"
        assert d["group_value"] == "female"
        assert d["threshold"] == 0.3

    def test_confidence_interval(self):
        est = MetricEstimate(
            metric="auroc", value=0.85,
            confidence_interval=(0.80, 0.90),
        )
        d = est.to_dict()
        assert d["confidence_interval"] == [0.80, 0.90]


# ---------------------------------------------------------------------------
# FrameworkItem tests
# ---------------------------------------------------------------------------


class TestFrameworkItem:
    def test_to_dict(self):
        item = FrameworkItem(
            item_id="16",
            title="Model performance",
            requirement="Report performance with CIs",
            evidence_status=EVIDENCE_COMPUTED,
            evidence_summary="AUROC and subgroup metrics available",
        )
        d = item.to_dict()
        assert d["item_id"] == "16"
        assert d["evidence_status"] == "computed"

    def test_optional_fields(self):
        item = FrameworkItem(
            item_id="1",
            title="Title",
            requirement="Identify the study",
            evidence_status=EVIDENCE_DECLARED,
            declaration="User declared study title",
        )
        d = item.to_dict()
        assert "declaration" in d


# ---------------------------------------------------------------------------
# EvidenceBundle tests
# ---------------------------------------------------------------------------


class TestEvidenceBundle:
    def test_empty_bundle_serialises(self):
        bundle = EvidenceBundle()
        d = bundle.to_dict()
        assert d["schema_version"] == "1.0"
        assert isinstance(d["overall_performance"], list)
        assert isinstance(d["framework_evidence_maps"], dict)

    def test_to_json_roundtrip(self):
        bundle = EvidenceBundle(
            run_id="test-001",
            project_name="Test",
            overall_performance=[
                MetricEstimate(metric="auroc", value=0.85),
            ],
        )
        json_str = bundle.to_json()
        parsed = json.loads(json_str)
        assert parsed["run_id"] == "test-001"
        assert len(parsed["overall_performance"]) == 1

    def test_disclaimer_present(self):
        bundle = EvidenceBundle()
        d = bundle.to_dict()
        assert "regulatory compliance" in d["disclaimer"].lower() or \
               "does not establish" in d["disclaimer"]


# ---------------------------------------------------------------------------
# build_evidence_bundle tests
# ---------------------------------------------------------------------------


class TestBuildEvidenceBundle:
    def test_builds_from_run_output(self, baseline_run):
        cfg, metrics, preds = baseline_run
        bundle = build_evidence_bundle(metrics, preds, cfg)

        assert bundle.run_id == metrics["run_id"]
        assert bundle.dataset_name == "synthetic"
        assert bundle.model_type == "logreg"
        assert bundle.n_test > 0
        assert len(bundle.overall_performance) > 0
        assert any(m.metric == "auroc" for m in bundle.overall_performance)

    def test_overall_performance_has_key_metrics(self, baseline_run):
        cfg, metrics, preds = baseline_run
        bundle = build_evidence_bundle(metrics, preds, cfg)
        metric_names = {m.metric for m in bundle.overall_performance}
        assert "auroc" in metric_names
        assert "auprc" in metric_names
        assert "brier" in metric_names
        assert "recall" in metric_names
        assert "specificity" in metric_names

    def test_subgroup_performance_populated(self, baseline_run):
        cfg, metrics, preds = baseline_run
        bundle = build_evidence_bundle(metrics, preds, cfg)
        assert len(bundle.subgroup_performance) > 0
        # Should have metrics for each group
        groups = {m.group_value for m in bundle.subgroup_performance}
        assert len(groups) >= 2

    def test_disparity_estimates_populated(self, baseline_run):
        cfg, metrics, preds = baseline_run
        bundle = build_evidence_bundle(metrics, preds, cfg)
        assert len(bundle.disparity_estimates) > 0
        gap_names = {m.metric for m in bundle.disparity_estimates}
        assert "dp_gap" in gap_names or "eopp_gap" in gap_names

    def test_clinical_utility_populated(self, baseline_run):
        cfg, metrics, preds = baseline_run
        bundle = build_evidence_bundle(metrics, preds, cfg)
        assert "dca_curve" in bundle.clinical_utility or "decision_threshold" in bundle.clinical_utility

    def test_group_counts_populated(self, baseline_run):
        cfg, metrics, preds = baseline_run
        bundle = build_evidence_bundle(metrics, preds, cfg)
        assert len(bundle.group_counts) >= 2
        for g_name, g_info in bundle.group_counts.items():
            assert "n" in g_info
            assert "events" in g_info
            assert g_info["n"] > 0

    def test_with_reporting_cfg(self, baseline_run):
        cfg, metrics, preds = baseline_run
        rcfg = _reporting_cfg()
        bundle = build_evidence_bundle(
            metrics, preds, cfg, reporting_cfg=rcfg
        )
        assert bundle.project_name == "Test Report"
        assert bundle.intended_use == "Risk stratification for testing"
        assert bundle.attestations.get("ethics_approval") is not None

    def test_with_mitigation_results(self, baseline_run):
        cfg, metrics, preds = baseline_run
        # Run a second method
        cfg2 = _base_cfg()
        cfg2["method"] = {"name": "postproc_eopp_slack", "params": {"slack": 0.05}}
        metrics2, preds2 = _run_one(cfg2, "postproc_eopp_slack")

        bundle = build_evidence_bundle(
            metrics, preds, cfg,
            methods_results=[
                ("baseline", metrics, preds),
                ("postproc_eopp_slack", metrics2, preds2),
            ],
        )
        assert len(bundle.mitigation_results) == 2
        methods = [m["method"] for m in bundle.mitigation_results]
        assert "baseline" in methods
        assert "postproc_eopp_slack" in methods

    def test_json_serialisation_no_nan(self, baseline_run):
        cfg, metrics, preds = baseline_run
        bundle = build_evidence_bundle(metrics, preds, cfg)
        json_str = bundle.to_json()
        # JSON should not contain NaN or Infinity
        assert "NaN" not in json_str
        assert "Infinity" not in json_str
        # Should be valid JSON
        parsed = json.loads(json_str)
        assert isinstance(parsed, dict)

    def test_software_environment(self, baseline_run):
        cfg, metrics, preds = baseline_run
        bundle = build_evidence_bundle(metrics, preds, cfg)
        assert "python" in bundle.software
        assert "scikit_learn" in bundle.software


# ---------------------------------------------------------------------------
# Framework profile tests
# ---------------------------------------------------------------------------


class TestFrameworkProfile:
    def test_load_tripod_ai(self):
        items = load_framework_profile("tripod_ai")
        assert len(items) > 0
        item_ids = [i["item_id"] for i in items]
        assert "16" in item_ids  # Model performance
        assert "14" in item_ids  # Fairness approaches

    def test_load_unknown_framework_raises(self):
        with pytest.raises(ValueError, match="Unknown framework"):
            load_framework_profile("nonexistent_framework")

    def test_map_evidence_produces_items(self, baseline_run):
        cfg, metrics, preds = baseline_run
        bundle = build_evidence_bundle(
            metrics, preds, cfg, reporting_cfg=_reporting_cfg()
        )
        items = map_evidence_to_framework(bundle, "tripod_ai")
        assert len(items) > 0
        assert all(isinstance(item, FrameworkItem) for item in items)

    def test_map_evidence_has_computed_items(self, baseline_run):
        cfg, metrics, preds = baseline_run
        bundle = build_evidence_bundle(metrics, preds, cfg)
        items = map_evidence_to_framework(bundle, "tripod_ai")
        computed = [i for i in items if i.evidence_status == EVIDENCE_COMPUTED]
        assert len(computed) > 0, "Expected at least some computed evidence items"

    def test_map_evidence_has_expert_items(self, baseline_run):
        cfg, metrics, preds = baseline_run
        bundle = build_evidence_bundle(metrics, preds, cfg)
        items = map_evidence_to_framework(bundle, "tripod_ai")
        expert = [i for i in items if i.evidence_status == EVIDENCE_EXPERT_REQUIRED]
        assert len(expert) > 0, "Expected some items requiring expert judgement"

    def test_framework_items_have_required_fields(self, baseline_run):
        cfg, metrics, preds = baseline_run
        bundle = build_evidence_bundle(metrics, preds, cfg)
        items = map_evidence_to_framework(bundle, "tripod_ai")
        for item in items:
            assert item.item_id
            assert item.title
            assert item.requirement
            assert item.evidence_status in _VALID_STATUSES

    def test_framework_items_have_origin_and_output(self, baseline_run):
        cfg, metrics, preds = baseline_run
        bundle = build_evidence_bundle(
            metrics, preds, cfg, reporting_cfg=_reporting_cfg()
        )
        items = map_evidence_to_framework(bundle, "tripod_ai")
        for item in items:
            assert item.origin  # every item has a stated origin
            assert item.report_location is not None
            assert item.output_value  # every item has a resolved output cell
            assert item.status_label in STATUS_DISPLAY.values()

    def test_declared_item_shows_config_output(self, baseline_run):
        cfg, metrics, preds = baseline_run
        bundle = build_evidence_bundle(
            metrics, preds, cfg, reporting_cfg=_reporting_cfg()
        )
        items = map_evidence_to_framework(bundle, "tripod_ai")
        # Item 4b (intended use / users) should be declared with config origin
        declared = [i for i in items if i.evidence_status == EVIDENCE_DECLARED]
        assert any("config" in i.origin for i in declared)


# ---------------------------------------------------------------------------
# HTML rendering tests
# ---------------------------------------------------------------------------


class TestHTMLRendering:
    def test_render_produces_html(self, baseline_run):
        cfg, metrics, preds = baseline_run
        bundle = build_evidence_bundle(
            metrics, preds, cfg, reporting_cfg=_reporting_cfg()
        )
        html = render_html_report(bundle)
        assert "<!doctype html>" in html.lower()
        assert "Clinical Fairness Report" in html

    def test_render_contains_disclaimer(self, baseline_run):
        cfg, metrics, preds = baseline_run
        bundle = build_evidence_bundle(metrics, preds, cfg)
        html = render_html_report(bundle)
        assert "does not establish" in html

    def test_render_contains_performance_table(self, baseline_run):
        cfg, metrics, preds = baseline_run
        bundle = build_evidence_bundle(metrics, preds, cfg)
        html = render_html_report(bundle)
        assert "AUROC" in html
        assert "Overall performance" in html

    def test_render_contains_subgroup_section(self, baseline_run):
        cfg, metrics, preds = baseline_run
        bundle = build_evidence_bundle(metrics, preds, cfg)
        html = render_html_report(bundle)
        assert "Subgroup performance" in html

    def test_render_contains_executive_summary(self, baseline_run):
        cfg, metrics, preds = baseline_run
        bundle = build_evidence_bundle(metrics, preds, cfg)
        html = render_html_report(bundle)
        assert "Executive summary" in html
        assert "kpi" in html  # KPI cards present

    def test_render_contains_plots(self, baseline_run):
        cfg, metrics, preds = baseline_run
        bundle = build_evidence_bundle(metrics, preds, cfg)
        html = render_html_report(bundle)
        if plots.is_available():
            assert "data:image/png;base64" in html

    def test_render_clinical_utility_explanation(self, baseline_run):
        cfg, metrics, preds = baseline_run
        bundle = build_evidence_bundle(metrics, preds, cfg)
        html = render_html_report(bundle)
        assert "decision curve analysis" in html.lower()
        assert "net benefit" in html.lower()

    def test_render_with_framework_map(self, baseline_run):
        cfg, metrics, preds = baseline_run
        bundle = build_evidence_bundle(
            metrics, preds, cfg, reporting_cfg=_reporting_cfg()
        )
        fw_items = map_evidence_to_framework(bundle, "tripod_ai")
        html = render_html_report(
            bundle, framework_items=fw_items, framework_id="tripod_ai"
        )
        assert "TRIPOD+AI" in html
        assert "Framework evidence map" in html
        assert "badge" in html  # Status badges
        # New status labels present
        assert "Complete" in html or "Declared" in html
        # Framework map columns
        assert "Origin" in html
        assert "Report location" in html

    def test_render_with_mitigation(self, baseline_run):
        cfg, metrics, preds = baseline_run
        cfg2 = _base_cfg()
        cfg2["method"] = {"name": "postproc_min_sensitivity", "params": {"min_tpr": 0.9}}
        metrics2, preds2 = _run_one(cfg2, "postproc_min_sensitivity")

        bundle = build_evidence_bundle(
            metrics, preds, cfg,
            methods_results=[
                ("baseline", metrics, preds),
                ("postproc_min_sensitivity", metrics2, preds2),
            ],
        )
        html = render_html_report(bundle)
        assert "Mitigation" in html
        assert "postproc_min_sensitivity" in html

    def test_render_contains_provenance(self, baseline_run):
        cfg, metrics, preds = baseline_run
        bundle = build_evidence_bundle(metrics, preds, cfg)
        html = render_html_report(bundle)
        assert "Provenance" in html
        assert "Config hash" in html


class TestWriteReportOutputs:
    def test_writes_artefacts(self, baseline_run, tmp_path):
        cfg, metrics, preds = baseline_run
        bundle = build_evidence_bundle(metrics, preds, cfg)
        html = render_html_report(bundle)

        out_dir = str(tmp_path / "report_out")
        artefacts = write_report_outputs(out_dir, bundle, html)

        assert "report_html" in artefacts
        assert "evidence_json" in artefacts
        assert (tmp_path / "report_out" / "report.html").exists()
        assert (tmp_path / "report_out" / "evidence.json").exists()
        assert (tmp_path / "report_out" / "manifest.json").exists()

    def test_evidence_json_valid(self, baseline_run, tmp_path):
        cfg, metrics, preds = baseline_run
        bundle = build_evidence_bundle(metrics, preds, cfg)
        html = render_html_report(bundle)

        out_dir = str(tmp_path / "report_json")
        write_report_outputs(out_dir, bundle, html)

        evidence_path = tmp_path / "report_json" / "evidence.json"
        with open(evidence_path, "r") as f:
            data = json.load(f)
        assert data["schema_version"] == "1.0"
        assert "overall_performance" in data


# ---------------------------------------------------------------------------
# Helper tests
# ---------------------------------------------------------------------------


class TestHelpers:
    def test_safe_float_nan(self):
        assert _safe_float(float("nan")) is None

    def test_safe_float_inf(self):
        assert _safe_float(float("inf")) is None

    def test_safe_float_normal(self):
        assert _safe_float(0.5) == 0.5

    def test_safe_floats_recursive(self):
        data = {"a": float("nan"), "b": [1.0, float("inf")], "c": {"d": 0.5}}
        result = _safe_floats_recursive(data)
        assert result["a"] is None
        assert result["b"][0] == 1.0
        assert result["b"][1] is None
        assert result["c"]["d"] == 0.5

    def test_fmt_handles_none_and_nan(self):
        assert _fmt(None) == "—"
        assert _fmt(float("nan")) == "—"
        assert _fmt(0.12345, 3) == "0.123"

    def test_build_subgroup_sections(self, baseline_run):
        cfg, metrics, preds = baseline_run
        bundle = build_evidence_bundle(metrics, preds, cfg)
        sections = _build_subgroup_sections(bundle)
        assert len(sections) >= 1
        primary = sections[0]
        assert "columns" in primary
        assert "rows" in primary
        assert len(primary["rows"]) >= 2

    def test_build_kpis(self, baseline_run):
        cfg, metrics, preds = baseline_run
        bundle = build_evidence_bundle(metrics, preds, cfg)
        perf = {m.metric: m.value for m in bundle.overall_performance}
        kpis = _build_kpis(bundle, perf)
        labels = {k["label"] for k in kpis}
        assert "AUROC" in labels
        assert "EOpp gap" in labels


# ---------------------------------------------------------------------------
# Calibration analysis
# ---------------------------------------------------------------------------


class TestCalibration:
    def test_reliability_bins(self):
        import numpy as np
        y = np.array([0, 0, 1, 1, 0, 1, 1, 1, 0, 1])
        p = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95])
        bins = _reliability_bins(y, p, bins=5)
        assert "mean_pred" in bins
        assert "obs_freq" in bins
        assert "count" in bins
        assert len(bins["mean_pred"]) == len(bins["obs_freq"])

    def test_calibration_analysis_populated(self, baseline_run):
        cfg, metrics, preds = baseline_run
        bundle = build_evidence_bundle(metrics, preds, cfg)
        assert "overall" in bundle.calibration_analysis
        overall = bundle.calibration_analysis["overall"]
        assert "slope" in overall
        assert "intercept" in overall
        assert "bins" in overall

    def test_calibration_per_group(self, baseline_run):
        cfg, metrics, preds = baseline_run
        bundle = build_evidence_bundle(metrics, preds, cfg)
        # Synthetic has 2 groups with plenty of samples
        assert "per_group" in bundle.calibration_analysis


# ---------------------------------------------------------------------------
# Intersectional / secondary subgroup analysis
# ---------------------------------------------------------------------------


class TestSubgroupAnalyses:
    def test_primary_analysis_present(self, baseline_run):
        cfg, metrics, preds = baseline_run
        bundle = build_evidence_bundle(metrics, preds, cfg)
        kinds = {a.kind for a in bundle.subgroup_analyses}
        assert "primary" in kinds

    def test_subgroup_analysis_from_metrics(self):
        block = {
            "per_group": {
                "0": {"n": 100, "tpr": 0.8, "fpr": 0.2, "pos_rate": 0.4},
                "1": {"n": 80, "tpr": 0.7, "fpr": 0.3, "pos_rate": 0.5},
            },
            "eopp_gap": 0.1,
            "dp_gap": 0.1,
        }
        analysis = _subgroup_analysis_from_metrics("sex", block, "primary", 0.3)
        assert analysis is not None
        assert analysis.attribute == "sex"
        assert analysis.kind == "primary"
        assert set(analysis.groups.keys()) == {"0", "1"}
        assert analysis.gaps["eopp_gap"] == 0.1

    def test_intersectional_extraction(self, baseline_run):
        """Inject an intersectional extra_sensitive block and verify extraction."""
        cfg, metrics, preds = baseline_run
        # Copy metrics and inject an intersectional block
        m2 = json.loads(json.dumps(metrics))
        m2["test"]["extra_sensitive"] = {
            "A|region": {
                "per_group": {
                    "0|north": {"n": 120, "tpr": 0.82, "fpr": 0.18, "pos_rate": 0.4},
                    "0|south": {"n": 90, "tpr": 0.75, "fpr": 0.22, "pos_rate": 0.45},
                    "1|north": {"n": 15, "tpr": 0.60, "fpr": 0.30, "pos_rate": 0.5},
                },
                "eopp_gap": 0.22,
                "dp_gap": 0.1,
            }
        }
        bundle = build_evidence_bundle(m2, preds, cfg)
        inter = [a for a in bundle.subgroup_analyses if a.kind == "intersectional"]
        assert len(inter) == 1
        assert inter[0].attribute == "A|region"
        assert "0|north" in inter[0].groups
        # Small stratum should trigger a warning
        assert any("Intersectional" in w for w in bundle.warnings)

    def test_secondary_extraction(self, baseline_run):
        cfg, metrics, preds = baseline_run
        m2 = json.loads(json.dumps(metrics))
        m2["test"]["extra_sensitive"] = {
            "region": {
                "per_group": {
                    "north": {"n": 200, "tpr": 0.8, "fpr": 0.2, "pos_rate": 0.4},
                    "south": {"n": 180, "tpr": 0.78, "fpr": 0.21, "pos_rate": 0.42},
                },
                "eopp_gap": 0.02,
            }
        }
        bundle = build_evidence_bundle(m2, preds, cfg)
        secondary = [a for a in bundle.subgroup_analyses if a.kind == "secondary"]
        assert len(secondary) == 1
        assert secondary[0].attribute == "region"


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------


def test_mitigation_extremes_follow_direction_ties_and_missing_values():
    from cft.reporting.render import _build_mitigation_rows
    bundle = EvidenceBundle(mitigation_results=[
        {'method': 'baseline', 'auroc': .8001, 'recall': .9, 'specificity': .5, 'precision': .6, 'npv': .9, 'dp_gap': .2, 'eopp_gap': .1},
        {'method': 'one', 'auroc': .8002, 'recall': .8, 'specificity': .7, 'precision': .8, 'npv': .8, 'dp_gap': .1, 'eopp_gap': .1},
        {'method': 'two', 'auroc': .7, 'recall': .7, 'specificity': .8, 'dp_gap': None, 'eopp_gap': .1, 'coverage': .8},
    ])
    rows = _build_mitigation_rows(bundle)
    assert rows[0]['highlights']['auroc'] == rows[1]['highlights']['auroc'] == 'metric-best'
    assert rows[2]['highlights']['auroc'] == 'metric-worst'
    assert rows[0]['highlights']['specificity'] == 'metric-worst'
    assert rows[2]['highlights']['specificity'] == 'metric-best'
    assert rows[1]['highlights']['precision'] == 'metric-best'
    assert rows[0]['highlights']['npv'] == 'metric-best'
    assert rows[1]['highlights']['npv'] == 'metric-worst'
    assert rows[0]['highlights']['dp_gap'] == 'metric-worst'
    assert rows[1]['highlights']['dp_gap'] == 'metric-best'
    assert 'dp_gap' not in rows[2]['highlights']
    assert all('eopp_gap' not in row['highlights'] for row in rows)
    assert rows[2]['highlights']['coverage'] == 'metric-worst'


def test_descriptive_small_group_gaps_are_computed_warned_and_preserve_filtered_values():
    from cft.metrics.fairness import fairness_metrics
    from cft.reporting.evidence import _add_descriptive_small_group_gaps
    y = np.array([0, 1, 0, 1, 0, 1])
    p = np.array([.1, .9, .2, .8, .2, .4])
    a = pd.Series(['large'] * 4 + ['small'] * 2)
    metrics = fairness_metrics(y, p, (p >= .5).astype(int), a, min_group_n=3)
    analysis = _subgroup_analysis_from_metrics('AgeBand', metrics, 'secondary', .5)
    assert analysis.gaps['dp_gap'] is None
    _add_descriptive_small_group_gaps(analysis, 3)
    assert analysis.gaps['dp_gap'] is None
    assert analysis.descriptive_gaps['dp_gap'] == .5
    assert analysis.descriptive_gaps['eopp_gap'] == 1.0
    assert analysis.descriptive_gaps['worst_group_accuracy'] == .5
    section = _build_subgroup_sections(EvidenceBundle(subgroup_analyses=[analysis]))[0]
    assert len(section['gap_items']) == 7
    dp = next(g for g in section['gap_items'] if g['label'] == 'Demographic parity gap')
    assert dp['value'] == '0.500' and dp['warning']
    assert section['small_group_warning']
    assert analysis.to_dict()['descriptive_gaps']['dp_gap'] == .5


def test_descriptive_gaps_never_treat_undefined_rates_as_zero():
    from cft.reporting.evidence import _add_descriptive_small_group_gaps
    analysis = SubgroupAnalysis('Sex|AgeBand', 'intersectional', groups={
        'one': {'n': 2, 'pos_rate': .2, 'tpr': None, 'fpr': .2, 'accuracy': .8},
        'two': {'n': 4, 'pos_rate': .8, 'tpr': .8, 'fpr': .3, 'accuracy': .6},
    }, gaps={'dp_gap': None})
    _add_descriptive_small_group_gaps(analysis, 30)
    assert analysis.descriptive_gaps['dp_gap'] == pytest.approx(.6)
    assert analysis.descriptive_gaps['eopp_gap'] is None
    assert analysis.descriptive_gaps['eodds_gap'] is None
    section = _build_subgroup_sections(EvidenceBundle(subgroup_analyses=[analysis]))[0]
    eo = next(g for g in section['gap_items'] if g['label'] == 'Equal-opportunity gap')
    assert eo['value'] == 'Unavailable' and not eo['available'] and 'Not estimated' in eo['warning']


class TestPlots:
    def test_three_tradeoff_panels_omit_unsupported_gaps(self, monkeypatch):
        if not plots.is_available():
            return
        captured = {}
        def capture(fig, **kwargs):
            captured['fig'] = fig
            return 'data:image/png;base64,test'
        monkeypatch.setattr(plots, '_fig_to_base64', capture)
        results = [
            {'method': 'baseline', 'recall': .8, 'specificity': .7, 'dp_gap': .2, 'eopp_gap': .1},
            {'method': 'deferral_error_risk', 'recall': .9, 'specificity': .8, 'dp_gap': None, 'eopp_gap': None},
            {'method': 'postproc_dp', 'recall': .7, 'specificity': .8, 'dp_gap': .1, 'eopp_gap': .2},
        ]
        assert plots.mitigation_tradeoff_panels(results) is not None
        fig = captured['fig']
        assert len(fig.axes) == 3
        assert 'DP gap' in fig.axes[0].get_xlabel()
        assert 'Sensitivity' in fig.axes[0].get_ylabel()
        assert 'Specificity' in fig.axes[1].get_ylabel()
        assert 'Equal-opportunity' in fig.axes[2].get_xlabel()
        assert all(len(ax.collections) == 2 for ax in fig.axes)
        plots.plt.close(fig)

    def test_reliability_plot(self, baseline_run):
        cfg, metrics, preds = baseline_run
        bundle = build_evidence_bundle(metrics, preds, cfg)
        img = plots.reliability_plot(bundle.calibration_analysis)
        if plots.is_available():
            assert img is not None
            assert img.startswith("<img")
            assert "base64" in img

    def test_dca_plot(self, baseline_run):
        cfg, metrics, preds = baseline_run
        bundle = build_evidence_bundle(metrics, preds, cfg)
        img = plots.dca_plot(bundle.clinical_utility)
        if plots.is_available():
            assert img is not None
            assert "base64" in img

    def test_subgroup_bar_plot(self, baseline_run):
        cfg, metrics, preds = baseline_run
        bundle = build_evidence_bundle(metrics, preds, cfg)
        primary = bundle.subgroup_analyses[0]
        img = plots.subgroup_bar_plot({"groups": primary.groups})
        if plots.is_available():
            assert img is not None

    def test_tradeoff_plot(self, baseline_run):
        cfg, metrics, preds = baseline_run
        cfg2 = _base_cfg()
        cfg2["method"] = {"name": "postproc_eopp_slack", "params": {"slack": 0.05}}
        metrics2, preds2 = _run_one(cfg2, "postproc_eopp_slack")
        bundle = build_evidence_bundle(
            metrics, preds, cfg,
            methods_results=[("baseline", metrics, preds),
                             ("postproc_eopp_slack", metrics2, preds2)],
        )
        img = plots.mitigation_tradeoff_plot(bundle.mitigation_results)
        if plots.is_available():
            assert img is not None

    def test_empty_data_returns_none(self):
        assert plots.reliability_plot({}) is None
        assert plots.dca_plot({}) is None
        assert plots.subgroup_bar_plot({"groups": {}}) is None
        assert plots.mitigation_tradeoff_plot([]) is None


# ---------------------------------------------------------------------------
# Config wizard
# ---------------------------------------------------------------------------


class TestConfigWizard:
    def test_as_list(self):
        assert _as_list("a, b, c") == ["a", "b", "c"]
        assert _as_list("") == []
        assert _as_list(None) == []
        assert _as_list(["x", "y"]) == ["x", "y"]

    def test_assemble_minimal(self):
        cfg = assemble_config({"dataset.name": "heart_failure_clinical"})
        assert cfg["dataset"]["name"] == "heart_failure_clinical"
        assert cfg["features"]["include_sensitive"] is True
        assert "reporting" in cfg
        assert cfg["reporting"]["methods"] == DEFAULT_METHODS

    def test_assemble_full_and_intersectional_wiring(self):
        answers = {
            "project.name": "Test Audit",
            "project.intended_use": "Triage",
            "project.intended_users": "clinicians, nurses",
            "dataset.name": "diabetes_uci",
            "dataset.sensitive_attr": "gender",
            "dataset.label": "readmitted",
            "dataset.secondary_sensitive": "race, age_group",
            "model.name": "hgb",
            "model.calibration": "isotonic",
            "frameworks": "tripod_ai",
        }
        cfg = assemble_config(answers)
        assert cfg["dataset"]["sensitive_attr"] == "gender"
        assert cfg["dataset"]["extra_attributes"] == ["race", "age_group"]
        assert cfg["metrics"]["secondary_sensitive"] == ["race", "age_group"]
        # Intersectional strata = primary | each secondary
        assert "gender|race" in cfg["metrics"]["intersectional"]
        assert "gender|age_group" in cfg["metrics"]["intersectional"]
        assert cfg["model"]["name"] == "hgb"
        assert cfg["model"]["calibration"] == "isotonic"
        assert cfg["reporting"]["project"]["intended_users"] == ["clinicians", "nurses"]

    def test_assemble_calibration_default(self):
        cfg = assemble_config({"dataset.name": "x"})
        # Calibration should default to a non-none value
        assert cfg["model"]["calibration"] == "sigmoid"

    def test_assemble_nested_answers(self):
        answers = {"project": {"name": "Nested"}, "dataset": {"name": "synthetic"}}
        cfg = assemble_config(answers)
        assert cfg["reporting"]["project"]["name"] == "Nested"
        assert cfg["dataset"]["name"] == "synthetic"

    def test_run_wizard_writes_yaml(self, tmp_path):
        import yaml as _yaml
        # Provide scripted answers via injected input_fn
        answers_iter = iter([
            "My Audit",            # project.name
            "Triage patients",     # intended_use
            "Adults",              # target_population
            "secondary_care",      # clinical_setting
            "30 days",             # prediction_horizon
            "Follow-up referral",  # decision_consequence
            "clinicians",          # intended_users
            "heart_failure_clinical",  # dataset.name
            "sex",                 # sensitive_attr
            "DEATH_EVENT",         # label
            "",                    # secondary (blank)
            "logreg",              # model.name
            "sigmoid",             # calibration
            "youden",              # threshold
            "tripod_ai",           # frameworks
            "N/A",                 # ethics
            "UCI",                 # data availability
            "",                    # known inequalities (blank)
        ])
        out = tmp_path / "wizard_config.yaml"
        cfg = run_wizard(str(out), input_fn=lambda _prompt: next(answers_iter, ""),
                         print_fn=lambda *a, **k: None)
        assert out.exists()
        loaded = _yaml.safe_load(out.read_text(encoding="utf-8"))
        assert loaded["reporting"]["project"]["name"] == "My Audit"
        assert loaded["dataset"]["sensitive_attr"] == "sex"
        assert loaded["model"]["calibration"] == "sigmoid"
