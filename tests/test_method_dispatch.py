"""Tests for the method catalog: canonical names, normalization, family
assignment, method count, taxonomy flags (mitigation_requires_A /
deploy_requires_A), demo auto-discovery, and benchmark config validity."""

from __future__ import annotations

import glob

import pytest
import yaml

from cft.cli import METHODS, method_family, normalize_method_config
from cft.methods.catalog import DEPRECATED_METHODS, deploy_requires_a, mitigation_requires_a


# ====================================================================
# Normalization and canonical names
# ====================================================================

def test_normalize_validates_canonical_names():
    for m in ["baseline", "cf_avg", "deferral_delta", "postproc_eopp"]:
        canonical, params = normalize_method_config(m, {})
        assert canonical == m

    with pytest.raises(ValueError, match="Unknown method"):
        normalize_method_config("nonexistent_method", {})


def test_no_aliases_in_methods():
    for m in METHODS:
        canonical, _ = normalize_method_config(m, {})
        assert canonical == m, f"{m} normalizes to {canonical}"


def test_methods_count():
    from cft.methods.catalog import DEPRECATED_METHODS
    # 62 active + 2 deprecated = 64 historical
    assert len(METHODS) == 62
    assert len(DEPRECATED_METHODS) == 2
    assert len(METHODS | DEPRECATED_METHODS) == 64


# ====================================================================
# Family assignment
# ====================================================================

@pytest.mark.parametrize(
    ("method", "expected_family"),
    [
        ("baseline", "baseline"),
        ("reweight_group", "train_time"),
        ("postproc_eopp", "postproc"),
        ("thresh_delta_aware", "postproc"),
        ("thresh_dp", "postproc"),
        ("thresh_eopp", "postproc"),
        ("cf_avg", "cf"),
        ("cf_transport", "cf"),
        ("deferral_delta", "deferral"),
        ("deferral_random", "deferral"),
        ("fairlearn_dp", "fairlearn"),
        ("aif360_eodds", "aif360"),
        ("aif360_reject_option", "aif360"),
        ("postproc_recalibrate_group", "postproc"),
        ("postproc_ot_repair", "postproc"),
        ("postproc_multiaccuracy", "postproc"),
        ("postproc_multicalib", "postproc"),
        ("postproc_score_projection", "postproc"),
        ("postproc_fst", "postproc"),
        ("postproc_fairprojection", "postproc"),
        ("unknown_runtime_method", "other"),
    ],
)
def test_method_family_contract(method, expected_family):
    assert method_family(method) == expected_family


# ====================================================================
# Taxonomy flags (mitigation_requires_A / deploy_requires_A)
# ====================================================================

class TestTaxonomyFlags:
    def test_group_threshold_methods_need_a(self):
        for m in ("postproc_eopp_slack", "postproc_dp_randomized", "fairlearn_dp",
                  "postproc_min_sensitivity", "postproc_min_sensitivity_reject_error",
                  "postproc_min_specificity", "postproc_min_npv", "postproc_min_ppv",
                  "aif360_calibrated_eodds", "aif360_reject_option",
                  "postproc_recalibrate_group", "postproc_ot_repair",
                  "postproc_score_projection", "postproc_multicalib", "cf_transport"):
            assert mitigation_requires_a(m), m

    def test_a_free_mitigations(self):
        for m in ("baseline", "reweight_group",
                  "postproc_cost_sensitive", "thresh_delta_aware", "cf_avg",
                  "cf_swap", "cf_dro_kl_constrained", "cf_worstcase_min",
                  "deferral_uncertainty", "deferral_random"):
            assert not mitigation_requires_a(m), m

    def test_param_dependent_flags(self):
        assert mitigation_requires_a("postproc_multiaccuracy", {"features": "x_plus_a"})
        assert not mitigation_requires_a("postproc_multiaccuracy", {"features": "x"})
        assert mitigation_requires_a("deferral_delta", {"signal": "transport"})
        assert not mitigation_requires_a("deferral_delta", {"signal": "flip"})
        assert not mitigation_requires_a("deferral_delta", {})

    def test_deploy_flag_semantics(self):
        assert not deploy_requires_a("cf_avg", include_sensitive=True)
        assert not deploy_requires_a("cf_worstcase_min", include_sensitive=True)
        assert deploy_requires_a("baseline", include_sensitive=True)
        assert not deploy_requires_a("baseline", include_sensitive=False)
        assert deploy_requires_a("deferral_delta", {"signal": "flip"}, include_sensitive=True)
        assert deploy_requires_a("postproc_ot_repair", include_sensitive=False)


# ====================================================================
# Demo auto-discovery of catalog
# ====================================================================

class TestDemoAutoDiscovery:
    def test_demo_lists_all_catalog_methods(self):
        from cft.demo.catalog import ALL_UI_METHODS
        assert set(ALL_UI_METHODS) == set(str(m) for m in METHODS)
        for m in ("cf_transport", "postproc_multicalib", "postproc_multiaccuracy",
                  "postproc_score_projection", "aif360_reject_option", "deferral_random"):
            assert m in set(ALL_UI_METHODS)


# ====================================================================
# Benchmark config validity
# ====================================================================

class TestBenchmarkConfigsValid:
    def test_all_config_method_names_canonical(self):
        for f in sorted(glob.glob("configs/benchmarks/*.yaml")):
            cfg = yaml.safe_load(open(f))
            if not isinstance(cfg, dict) or "matrix" not in cfg:
                continue
            methods = cfg["matrix"].get("methods") or []
            for m in methods:
                name = m if isinstance(m, str) else m.get("name")
                all_known = METHODS | DEPRECATED_METHODS
                assert name in all_known, f"{f}: unknown method {name}"

    def test_benchmark_configs_have_min_group_n(self):
        for f in sorted(glob.glob("configs/benchmarks/*.yaml")):
            cfg = yaml.safe_load(open(f))
            if not isinstance(cfg, dict) or "base" not in cfg:
                continue
            assert cfg["base"].get("metrics", {}).get("min_group_n") == 30, f
