"""Tests for the statistical inference infrastructure: Jeffreys intervals,
net_benefit_curve, MDE, BH-FDR, and paired bootstrap determinism."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


class TestJeffreysInterval:
    def test_coverage_at_known_proportion(self):
        """Jeffreys 95% CI should cover the true proportion ~95% of the time."""
        from scripts.compute_statistics import jeffreys_interval
        rng = np.random.default_rng(0)
        true_p = 0.3
        n = 50
        covered = 0
        n_trials = 2000
        for _ in range(n_trials):
            k = rng.binomial(n, true_p)
            _, lo, hi = jeffreys_interval(k, n, alpha=0.05)
            if lo <= true_p <= hi:
                covered += 1
        coverage = covered / n_trials
        assert 0.93 <= coverage <= 0.97, f"coverage={coverage:.3f}"

    def test_degenerate_cases(self):
        from scripts.compute_statistics import jeffreys_interval
        # All successes
        mean, lo, hi = jeffreys_interval(10, 10)
        assert mean > 0.9
        assert hi <= 1.0
        # All failures
        mean, lo, hi = jeffreys_interval(0, 10)
        assert mean < 0.1
        assert lo >= 0.0

    def test_posterior_mean_between_0_and_1(self):
        from scripts.compute_statistics import jeffreys_interval
        for k in range(11):
            mean, lo, hi = jeffreys_interval(k, 10)
            assert 0 <= lo <= mean <= hi <= 1


class TestNetBenefitCurve:
    def test_matches_single_point(self):
        """Curve at a single threshold should match the scalar net_benefit."""
        from cft.metrics.utility import net_benefit, net_benefit_curve
        rng = np.random.default_rng(1)
        y = rng.integers(0, 2, 200)
        p = rng.uniform(0, 1, 200)
        pt = 0.2
        curve = net_benefit_curve(y, p, thresholds=[pt])
        scalar = net_benefit(y, (p >= pt).astype(int), threshold=pt)
        assert abs(curve["net_benefit"][0] - scalar) < 1e-10

    def test_treat_all_identity(self):
        """Treat-all NB should equal prevalence - (1-prevalence)*pt/(1-pt)."""
        from cft.metrics.utility import net_benefit_curve
        rng = np.random.default_rng(2)
        y = np.array([1] * 30 + [0] * 70)
        p = rng.uniform(0, 1, 100)
        curve = net_benefit_curve(y, p, thresholds=[0.1, 0.3])
        prev = 0.3
        for i, pt in enumerate([0.1, 0.3]):
            expected = prev - (1 - prev) * pt / (1 - pt)
            assert abs(curve["treat_all"][i] - expected) < 1e-10

    def test_treat_none_is_zero(self):
        from cft.metrics.utility import net_benefit_curve
        curve = net_benefit_curve(np.array([0, 1, 0, 1]), np.array([0.1, 0.9, 0.2, 0.8]))
        assert all(v == 0.0 for v in curve["treat_none"])

    def test_default_thresholds_covers_standard_range(self):
        from cft.metrics.utility import DCA_DEFAULT_THRESHOLDS
        assert len(DCA_DEFAULT_THRESHOLDS) >= 15
        assert min(DCA_DEFAULT_THRESHOLDS) <= 0.02
        assert max(DCA_DEFAULT_THRESHOLDS) >= 0.45


class TestMDE:
    def test_mde_decreases_with_n(self):
        from scripts.compute_statistics import minimum_detectable_effect
        mde_small = minimum_detectable_effect([50, 50], [10, 10])
        mde_large = minimum_detectable_effect([500, 500], [100, 100])
        assert mde_small["mde_tpr_gap"] > mde_large["mde_tpr_gap"]

    def test_mde_nan_on_too_few_groups(self):
        from scripts.compute_statistics import minimum_detectable_effect
        result = minimum_detectable_effect([100], [20])
        assert np.isnan(result["mde_tpr_gap"])


class TestBHFDR:
    def test_monotonicity(self):
        from scripts.compute_statistics import bh_fdr
        pvals = np.array([0.001, 0.01, 0.05, 0.10, 0.50])
        adjusted = bh_fdr(pvals)
        assert np.all(adjusted >= pvals)
        assert np.all(adjusted <= 1.0)

    def test_all_significant_stays_significant(self):
        from scripts.compute_statistics import bh_fdr
        pvals = np.array([0.001, 0.002, 0.003])
        adjusted = bh_fdr(pvals)
        assert np.all(adjusted < 0.05)

    def test_empty(self):
        from scripts.compute_statistics import bh_fdr
        assert len(bh_fdr(np.array([]))) == 0


class TestPairedBootstrapDeterminism:
    def test_same_seed_same_result(self):
        from scripts.compute_statistics import paired_bootstrap
        rng = np.random.default_rng(99)
        n = 200
        df = pd.DataFrame({
            "y": rng.integers(0, 2, n),
            "p": rng.uniform(0, 1, n),
            "yhat": rng.integers(0, 2, n),
            "A": rng.choice(["a", "b"], n),
        })
        base_df = pd.DataFrame({
            "y": df["y"],
            "p": rng.uniform(0, 1, n),
            "yhat": rng.integers(0, 2, n),
            "A": df["A"],
        })
        r1 = paired_bootstrap(df, base_df, n_boot=100, seed=42, min_group_n=5)
        r2 = paired_bootstrap(df, base_df, n_boot=100, seed=42, min_group_n=5)
        assert r1["dp_gap_delta_boot_lo"] == r2["dp_gap_delta_boot_lo"]
        assert r1["eopp_gap_delta_boot_hi"] == r2["eopp_gap_delta_boot_hi"]
