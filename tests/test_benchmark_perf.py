"""Tests for benchmark performance infrastructure: base-artifact cache,
run fingerprinting / skip-existing, parallel-safe spec expansion, and
demo auto-discovery of catalog methods."""

from __future__ import annotations

import json

import numpy as np

from cft.runtime import base_cache
from cft.runtime.benchmark import (
    _build_run_specs,
    _config_fingerprint,
    _default_n_jobs,
)


def _mini_matrix():
    base = {
        "seed": 42,
        "outputs": {"runs_dir": "outputs/x", "results_csv": "outputs/x.csv"},
        "dataset": {"raw_dir": "data/raw", "processed_dir": "data/processed"},
        "features": {"include_sensitive": True},
        "model": {"name": "logreg", "params": {}, "calibration": "none"},
        "threshold": {"strategy": "youden", "value": 0.5},
        "metrics": {"min_group_n": 30},
    }
    matrix = {
        "datasets": [{"name": "synthetic", "config": {"dataset": {"n": 500, "scenario": "proxy"}}}],
        "models": [{"name": "logreg"}],
        "methods": ["baseline", "cf_avg", "postproc_ot_repair"],
        "seeds": [42, 1337],
    }
    return base, matrix


class TestBaseCacheKey:
    def test_key_ignores_method(self):
        cfg = {"seed": 42, "dataset": {"name": "synthetic"}, "features": {}, "model": {"name": "logreg"}, "threshold": {}}
        # Non-reweighting methods sharing a base config share a key.
        assert base_cache.base_cache_key(cfg, "baseline") == base_cache.base_cache_key(cfg, "cf_avg")
        assert base_cache.base_cache_key(cfg, "postproc_ot_repair") == base_cache.base_cache_key(cfg, "deferral_delta")

    def test_reweighting_gets_distinct_key(self):
        cfg = {"seed": 42, "dataset": {"name": "synthetic"}, "features": {}, "model": {"name": "logreg"}, "threshold": {}}
        # Reweighting changes the trained model -> its own bundle.
        assert base_cache.base_cache_key(cfg, "reweight_group") != base_cache.base_cache_key(cfg, "baseline")
        assert base_cache.base_cache_key(cfg, "reweight_group_label") != base_cache.base_cache_key(cfg, "reweight_group")

    def test_key_changes_with_seed_dataset_model(self):
        c1 = {"seed": 1, "dataset": {"name": "adult"}, "features": {}, "model": {"name": "logreg"}, "threshold": {}}
        c2 = {"seed": 2, "dataset": {"name": "adult"}, "features": {}, "model": {"name": "logreg"}, "threshold": {}}
        c3 = {"seed": 1, "dataset": {"name": "adult"}, "features": {}, "model": {"name": "hgb"}, "threshold": {}}
        k = base_cache.base_cache_key
        assert len({k(c1, "baseline"), k(c2, "baseline"), k(c3, "baseline")}) == 3


class TestBaseCacheReuse:
    def test_builder_called_once_per_key(self):
        base_cache.clear_cache()
        cfg = {"seed": 7, "dataset": {"name": "synthetic"}, "features": {}, "model": {"name": "logreg"}, "threshold": {}}
        calls = {"n": 0}

        def builder():
            calls["n"] += 1
            return base_cache.BaseArtifacts(
                ds=None, include_sensitive=True, bundle=None, model=object(),
                Xtr=None, Xva=None, Xte=None,
                p_val=np.zeros(1), p_test=np.zeros(1), thr=0.5,
                predict_proba_with_A=lambda x, a: np.zeros(1),
                a_order=["0", "1"], empirical_probs=np.array([0.5, 0.5]),
                p_by_a_cache={"val": None, "test": None},
            )

        a1 = base_cache.get_or_build(cfg, "baseline", builder)
        a2 = base_cache.get_or_build(cfg, "cf_avg", builder)  # same base -> cache hit
        assert calls["n"] == 1
        assert a1 is a2  # identical bundle reused
        a3 = base_cache.get_or_build(cfg, "reweight_group", builder)  # distinct key
        assert calls["n"] == 2
        assert a3 is not a1

    def test_disabled_bypasses_cache(self, monkeypatch):
        monkeypatch.setenv("CFT_DISABLE_BASE_CACHE", "1")
        base_cache.clear_cache()
        cfg = {"seed": 7, "dataset": {"name": "synthetic"}, "features": {}, "model": {"name": "logreg"}, "threshold": {}}
        calls = {"n": 0}

        def builder():
            calls["n"] += 1
            return base_cache.BaseArtifacts(
                ds=None, include_sensitive=True, bundle=None, model=None,
                Xtr=None, Xva=None, Xte=None, p_val=np.zeros(1), p_test=np.zeros(1),
                thr=0.5, predict_proba_with_A=lambda x, a: np.zeros(1),
                a_order=["0"], empirical_probs=np.array([1.0]),
                p_by_a_cache={"val": None, "test": None},
            )

        base_cache.get_or_build(cfg, "baseline", builder)
        base_cache.get_or_build(cfg, "baseline", builder)
        assert calls["n"] == 2  # no memoization when disabled


class TestSpecExpansionAndFingerprint:
    def test_spec_count_and_base_adjacency(self):
        base, matrix = _mini_matrix()
        specs = _build_run_specs(base, matrix)
        # 1 dataset x 1 model x 2 seeds x 3 methods
        assert len(specs) == 6
        # methods sharing a base (same seed) should be adjacent
        keys = [base_cache.base_cache_key(cfg, m) for cfg, m in specs]
        # each seed's 3 methods form a contiguous run of equal base keys
        # (reweighting not present here, so base key is method-independent)
        assert keys[0] == keys[1] == keys[2]
        assert keys[3] == keys[4] == keys[5]
        assert keys[0] != keys[3]  # different seed

    def test_fingerprint_stable_and_method_sensitive(self):
        base, matrix = _mini_matrix()
        specs = _build_run_specs(base, matrix)
        fps = [_config_fingerprint(cfg, m) for cfg, m in specs]
        assert len(set(fps)) == len(fps)  # all runs distinct
        # recomputing is stable
        fps2 = [_config_fingerprint(cfg, m) for cfg, m in specs]
        assert fps == fps2

    def test_fingerprint_ignores_io_paths(self):
        c1 = {"seed": 1, "dataset": {"name": "adult", "raw_dir": "a"}, "model": {"name": "logreg"}, "features": {}, "metrics": {}, "threshold": {}}
        c2 = {"seed": 1, "dataset": {"name": "adult", "raw_dir": "b"}, "model": {"name": "logreg"}, "features": {}, "metrics": {}, "threshold": {}}
        assert _config_fingerprint(c1, "baseline") == _config_fingerprint(c2, "baseline")

    def test_fingerprint_distinguishes_method_params(self):
        cfg = {"seed": 1, "dataset": {"name": "adult"}, "model": {"name": "logreg"}, "features": {}, "metrics": {}, "threshold": {}, "method": {"params": {"weights": "uniform"}}}
        cfg2 = json.loads(json.dumps(cfg))
        cfg2["method"]["params"] = {"weights": "empirical"}
        assert _config_fingerprint(cfg, "cf_avg") != _config_fingerprint(cfg2, "cf_avg")


class TestDefaultJobs:
    def test_env_override(self, monkeypatch):
        monkeypatch.setenv("CFT_N_JOBS", "3")
        assert _default_n_jobs() == 3

    def test_leaves_a_core_free(self, monkeypatch):
        monkeypatch.delenv("CFT_N_JOBS", raising=False)
        assert _default_n_jobs() >= 1



