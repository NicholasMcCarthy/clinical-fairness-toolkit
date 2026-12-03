"""Tests for experiment scripts: proxy_sweep generator, proxy-visibility
script, gap-closure direction classifier, Folktables shift assembly, and
marginal-vs-intersectional helpers."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cft.datasets.synthetic import load_synthetic


def _load_script(name: str):
    spec = importlib.util.spec_from_file_location(name, f"scripts/{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestProxySweepGenerator:
    def test_probe_rises_as_proxy_strength_rises(self):
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import roc_auc_score

        def probe_auc(s):
            ds = load_synthetic(scenario="proxy_sweep", proxy_strength=s, n=4000, seed=0)
            X = ds.X_train.to_numpy()
            A = ds.A_train.to_numpy()
            clf = LogisticRegression(max_iter=500).fit(X, A)
            return roc_auc_score(ds.A_test.to_numpy(), clf.predict_proba(ds.X_test.to_numpy())[:, 1])

        low, high = probe_auc(0.0), probe_auc(1.0)
        assert high > low + 0.15  # proxy leakage clearly increases

    def test_label_rate_stable_across_strength(self):
        rates = [load_synthetic(scenario="proxy_sweep", proxy_strength=s, n=5000, seed=1).y_train.mean()
                 for s in (0.0, 0.5, 1.0)]
        assert max(rates) - min(rates) < 0.1  # total effect held roughly constant

    def test_registered_scenario(self):
        from cft.datasets.registry import SYNTHETIC_SCENARIOS
        assert "proxy_sweep" in SYNTHETIC_SCENARIOS


class TestProxyVisibilityScript:
    def test_run_point_trend(self):
        pv = _load_script("proxy_strength_visibility")
        r0 = pv.run_point(0.0, seed=0, n=4000)
        r1 = pv.run_point(1.0, seed=0, n=4000)
        # flip-delta collapses, delta_OT stays up, probe rises
        assert r1["flip_delta"] < r0["flip_delta"]
        assert r1["delta_ot"] > r1["flip_delta"]
        assert r1["probe_auc"] > r0["probe_auc"]


class TestGapClosureClassifier:
    def test_leveling_down_detected(self):
        gc = _load_script("gap_closure_direction")
        base = {"adv": {"tpr": 0.8, "n": 100, "pos_rate": 0.5, "base_rate": 0.5},
                "dis": {"tpr": 0.5, "n": 100, "pos_rate": 0.3, "base_rate": 0.5}}
        # advantaged drops to 0.55, disadvantaged unchanged -> leveling down
        meth = {"adv": {"tpr": 0.55, "n": 100, "pos_rate": 0.4, "base_rate": 0.5},
                "dis": {"tpr": 0.5, "n": 100, "pos_rate": 0.3, "base_rate": 0.5}}
        out = gc._classify(base, meth, "tpr")
        assert out["direction"] == "leveling_down"

    def test_leveling_up_detected(self):
        gc = _load_script("gap_closure_direction")
        base = {"adv": {"tpr": 0.8, "n": 100}, "dis": {"tpr": 0.5, "n": 100}}
        meth = {"adv": {"tpr": 0.8, "n": 100}, "dis": {"tpr": 0.75, "n": 100}}
        out = gc._classify(base, meth, "tpr")
        assert out["direction"] == "leveling_up"

    def test_widened_detected(self):
        gc = _load_script("gap_closure_direction")
        base = {"adv": {"tpr": 0.7, "n": 100}, "dis": {"tpr": 0.6, "n": 100}}
        meth = {"adv": {"tpr": 0.9, "n": 100}, "dis": {"tpr": 0.5, "n": 100}}
        out = gc._classify(base, meth, "tpr")
        assert out["direction"] == "widened"


class TestFolktablesShiftAssembly:
    def test_assemble_fit_deploy_sources(self):
        fs = _load_script("folktables_shift")
        fit = load_synthetic(scenario="proxy_sweep", proxy_strength=0.3, n=3000, seed=1)
        deploy = load_synthetic(scenario="proxy_sweep", proxy_strength=0.8, n=3000, seed=2)
        assembled = fs._assemble_fit_deploy(fit, deploy)
        # train/val from fit, test from deploy
        assert assembled.X_train.equals(fit.X_train)
        assert len(assembled.X_test) == len(deploy.X_test)
        assert list(assembled.X_test.columns) == list(fit.X_train.columns)

    def test_pipeline_runs_on_assembled_split(self):
        fs = _load_script("folktables_shift")
        fit = load_synthetic(scenario="proxy_sweep", proxy_strength=0.3, n=2000, seed=1)
        deploy = load_synthetic(scenario="proxy_sweep", proxy_strength=0.8, n=2000, seed=2)
        assembled = fs._assemble_fit_deploy(fit, deploy)
        m = fs._run_pipeline_on_split(assembled, "postproc_ot_repair", 42)
        vals = fs._extract(m)
        assert np.isfinite(vals["auroc"]) and np.isfinite(vals["eopp_gap"])


class TestMarginalIntersectionalHelpers:
    def test_gaps_extraction(self):
        mvi = _load_script("marginal_vs_intersectional")
        metrics = {"test": {"eopp_gap": 0.2,
                            "extra_sensitive": {"sex|race": {"eopp_gap": 0.5}}}}
        marg, inter = mvi._gaps(metrics, "sex", "race", "eopp_gap")
        assert marg == 0.2 and inter == 0.5
