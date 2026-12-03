"""Tests for fairness and calibration metrics: NaN semantics, min_group_n
floor, worst-group accuracy, and group calibration slopes."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from cft.metrics.fairness import fairness_metrics


def _toy(n_a=200, n_b=200, n_tiny=3, seed=0):
    rng = np.random.default_rng(seed)
    y = np.concatenate([
        rng.integers(0, 2, n_a),
        rng.integers(0, 2, n_b),
        np.zeros(n_tiny, dtype=int),  # tiny group: all negative -> TPR undefined
    ])
    p = rng.uniform(0, 1, n_a + n_b + n_tiny)
    yhat = (p >= 0.5).astype(int)
    A = pd.Series(["a"] * n_a + ["b"] * n_b + ["tiny"] * n_tiny)
    return y, p, yhat, A


# ---------- NaN semantics and min_group_n floor ----------

class TestFairnessMetricsNaNAndFloor:
    def test_undefined_tpr_is_excluded_not_zero(self):
        y, p, yhat, A = _toy()
        m = fairness_metrics(y, p, yhat, A)
        assert np.isnan(m["per_group"]["tiny"]["tpr"])
        tprs = [m["per_group"][g]["tpr"] for g in ("a", "b")]
        assert m["eopp_gap"] == pytest.approx(abs(tprs[0] - tprs[1]), abs=1e-12)

    def test_min_group_n_excludes_small_groups_from_gaps(self):
        y, p, yhat, A = _toy()
        m = fairness_metrics(y, p, yhat, A, min_group_n=30)
        pr = [m["per_group"][g]["pos_rate"] for g in ("a", "b")]
        assert m["dp_gap"] == pytest.approx(abs(pr[0] - pr[1]), abs=1e-12)
        assert m["n_groups_excluded"] == 1
        assert m["per_group"]["tiny"]["included_in_gaps"] is False
        assert m["per_group"]["tiny"]["n"] == 3

    def test_all_groups_included_when_floor_zero(self):
        y, p, yhat, A = _toy()
        m = fairness_metrics(y, p, yhat, A, min_group_n=0)
        assert m["n_groups_excluded"] == 0
        assert m["n_groups"] == 3

    def test_worst_group_accuracy_respects_floor(self):
        y, p, yhat, A = _toy()
        m_all = fairness_metrics(y, p, yhat, A, min_group_n=0)
        m_floor = fairness_metrics(y, p, yhat, A, min_group_n=30)
        accs_big = [m_floor["per_group"][g]["accuracy"] for g in ("a", "b")]
        assert m_floor["worst_group_accuracy"] == pytest.approx(min(accs_big))
        assert m_all["worst_group_accuracy"] <= m_floor["worst_group_accuracy"] + 1e-12


# ---------- Group calibration slopes / ECE ----------

class TestGroupCalibrationMetrics:
    def test_slope_detects_planted_distortion(self):
        rng = np.random.default_rng(1)
        n = 3000
        tp = rng.uniform(0.05, 0.95, 2 * n)
        y = (rng.uniform(0, 1, 2 * n) < tp).astype(int)
        p = tp.copy()
        eps = 1e-6
        z = np.log(np.clip(tp[n:], eps, 1 - eps) / np.clip(1 - tp[n:], eps, 1 - eps))
        p[n:] = 1 / (1 + np.exp(-0.5 * z))
        A = pd.Series(["a"] * n + ["b"] * n)
        m = fairness_metrics(y, p, (p >= 0.5).astype(int), A, min_group_n=30)
        assert abs(m["per_group"]["a"]["calib_slope"] - 1.0) < 0.15
        assert m["per_group"]["b"]["calib_slope"] > 1.6
        assert m["worst_calib_slope_dev"] > 0.6
        assert np.isfinite(m["worst_group_ece"]) and np.isfinite(m["group_ece_gap"])

    def test_degenerate_group_calibration_is_nan(self):
        rng = np.random.default_rng(2)
        n = 500
        p = rng.uniform(0, 1, n + 5)
        y = np.concatenate([(rng.uniform(0, 1, n) < p[:n]).astype(int), np.zeros(5, dtype=int)])
        A = pd.Series(["a"] * n + ["tiny"] * 5)
        m = fairness_metrics(y, p, (p >= 0.5).astype(int), A, min_group_n=30)
        assert np.isnan(m["per_group"]["tiny"]["calib_slope"])
        assert np.isfinite(m["worst_group_ece"])
