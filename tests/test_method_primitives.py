"""Unit tests for method primitives: OT repair, group recalibration,
KL score projection, quantile transport map, delta_OT proxy detection,
multicalibration, and multiaccuracy."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


# ====================================================================
# OT repair (strategy_score_repair)
# ====================================================================

class TestOTRepair:
    def _scores(self, seed=1, n=2000):
        rng = np.random.default_rng(seed)
        p_a = rng.beta(2, 5, n)
        p_b = rng.beta(5, 2, n)
        p = np.concatenate([p_a, p_b])
        A = pd.Series(["a"] * n + ["b"] * n)
        return p, A

    def test_full_repair_aligns_distributions(self):
        from cft.methods.strategy_score_repair import _apply_ot_repair, _fit_ot_repair
        p, A = self._scores()
        sbg, grid, bary = _fit_ot_repair(p, A, weights="empirical", min_group_n=20)
        out = _apply_ot_repair(p, A, sbg, grid, bary, repair_amount=1.0)
        a_mask = (A == "a").to_numpy()
        qs = np.linspace(0.05, 0.95, 19)
        qa = np.quantile(out[a_mask], qs)
        qb = np.quantile(out[~a_mask], qs)
        assert np.max(np.abs(qa - qb)) < 0.02

    def test_within_group_rank_preserved(self):
        from cft.methods.strategy_score_repair import _apply_ot_repair, _fit_ot_repair
        p, A = self._scores()
        sbg, grid, bary = _fit_ot_repair(p, A, weights="empirical", min_group_n=20)
        out = _apply_ot_repair(p, A, sbg, grid, bary, repair_amount=1.0)
        for g in ("a", "b"):
            mask = (A == g).to_numpy()
            order_before = np.argsort(p[mask], kind="stable")
            after_sorted = out[mask][order_before]
            assert np.all(np.diff(after_sorted) >= -1e-12)

    def test_zero_repair_is_identity(self):
        from cft.methods.strategy_score_repair import _apply_ot_repair, _fit_ot_repair
        p, A = self._scores()
        sbg, grid, bary = _fit_ot_repair(p, A, weights="empirical", min_group_n=20)
        out = _apply_ot_repair(p, A, sbg, grid, bary, repair_amount=0.0)
        assert np.allclose(out, p)


# ====================================================================
# Group recalibration (strategy_score_repair)
# ====================================================================

class TestGroupRecalibration:
    def test_group_platt_fixes_groupwise_miscalibration(self):
        from cft.methods.strategy_score_repair import _apply_by_group, _fit_calibrators
        from cft.metrics.utility import expected_calibration_error

        rng = np.random.default_rng(2)
        n = 4000
        true_p = rng.uniform(0.05, 0.95, 2 * n)
        y = (rng.uniform(0, 1, 2 * n) < true_p).astype(int)
        p = true_p.copy()
        p[n:] = np.clip(true_p[n:] ** 0.4, 0, 1)
        A = pd.Series(["a"] * n + ["b"] * n)
        per_group, fallback = _fit_calibrators(p, y, A, calibrator="platt", min_group_n=100)
        out = _apply_by_group(p, A, per_group, fallback)
        ece_before = expected_calibration_error(y[n:], p[n:], bins=10)
        ece_after = expected_calibration_error(y[n:], out[n:], bins=10)
        assert ece_after < ece_before * 0.5

    def test_tiny_group_falls_back_to_global(self):
        from cft.methods.strategy_score_repair import _fit_calibrators
        rng = np.random.default_rng(3)
        p = rng.uniform(0, 1, 503)
        y = (rng.uniform(0, 1, 503) < p).astype(int)
        A = pd.Series(["a"] * 250 + ["b"] * 250 + ["tiny"] * 3)
        per_group, fallback = _fit_calibrators(p, y, A, calibrator="platt", min_group_n=50)
        assert per_group["tiny"] is fallback


# ====================================================================
# KL score projection (strategy_score_repair)
# ====================================================================

class TestScoreProjection:
    def _scores(self, seed=8, n=4000):
        rng = np.random.default_rng(seed)
        p = np.concatenate([rng.beta(2, 5, n), rng.beta(5, 2, n)])
        y = (rng.uniform(0, 1, 2 * n) < p).astype(int)
        A = pd.Series(["a"] * n + ["b"] * n)
        return p, y, A

    def test_dp_projection_equalizes_group_means(self):
        from cft.methods.strategy_score_repair import apply_score_projection, fit_score_projection
        p, y, A = self._scores()
        tilts = fit_score_projection(p, y, A, criterion="dp", tol=0.0)
        out = apply_score_projection(p, A, tilts)
        m_a = float(out[(A == "a").to_numpy()].mean())
        m_b = float(out[(A == "b").to_numpy()].mean())
        assert abs(m_a - m_b) < 1e-3
        assert abs(m_a - float(p.mean())) < 1e-3

    def test_rank_preserved_within_groups(self):
        from cft.methods.strategy_score_repair import apply_score_projection, fit_score_projection
        p, y, A = self._scores(seed=9)
        tilts = fit_score_projection(p, y, A, criterion="dp")
        out = apply_score_projection(p, A, tilts)
        for g in ("a", "b"):
            mask = (A == g).to_numpy()
            order = np.argsort(p[mask], kind="stable")
            assert np.all(np.diff(out[mask][order]) >= -1e-12)

    def test_tol_band_leaves_near_target_groups_untouched(self):
        from cft.methods.strategy_score_repair import fit_score_projection
        p, y, A = self._scores(seed=10)
        tilts = fit_score_projection(p, y, A, criterion="dp", tol=0.5)
        assert all(abs(d) < 1e-12 for d in tilts.values())

    def test_eopp_projection_equalizes_positive_means_on_val(self):
        from cft.methods.strategy_score_repair import apply_score_projection, fit_score_projection
        p, y, A = self._scores(seed=11)
        tilts = fit_score_projection(p, y, A, criterion="eopp", tol=0.0)
        out = apply_score_projection(p, A, tilts)
        pos = y == 1
        m_a = float(out[pos & (A == "a").to_numpy()].mean())
        m_b = float(out[pos & (A == "b").to_numpy()].mean())
        assert abs(m_a - m_b) < 5e-3


# ====================================================================
# Quantile transport map and delta_OT (strategy_transport)
# ====================================================================

class TestTransportMap:
    def test_quantile_map_moves_distribution(self):
        from cft.methods.strategy_transport import QuantileTransportMap
        rng = np.random.default_rng(0)
        n = 4000
        X = pd.DataFrame({
            "x1": np.concatenate([rng.normal(0, 1, n), rng.normal(2, 1, n)]),
            "cat": ["c"] * (2 * n),
        })
        A = pd.Series(["a"] * n + ["b"] * n)
        tmap = QuantileTransportMap().fit(X, A)
        Xa = X.iloc[:n]
        Xt = tmap.transport_frame(Xa, "a", "b")
        assert abs(Xt["x1"].mean() - 2.0) < 0.1
        order = np.argsort(Xa["x1"].to_numpy())
        assert np.all(np.diff(Xt["x1"].to_numpy()[order]) >= -1e-12)
        assert (Xt["cat"] == "c").all()

    def test_frozen_features_are_not_transported(self):
        from cft.methods.strategy_transport import QuantileTransportMap
        rng = np.random.default_rng(1)
        n = 1000
        X = pd.DataFrame({
            "x1": np.concatenate([rng.normal(0, 1, n), rng.normal(3, 1, n)]),
            "age": np.concatenate([rng.normal(50, 5, n), rng.normal(70, 5, n)]),
        })
        A = pd.Series(["a"] * n + ["b"] * n)
        tmap = QuantileTransportMap(frozen_features=["age"]).fit(X, A)
        Xt = tmap.transport_frame(X.iloc[:n], "a", "b")
        assert np.allclose(Xt["age"].to_numpy(), X.iloc[:n]["age"].to_numpy())
        assert abs(Xt["x1"].mean() - 3.0) < 0.15


class TestDeltaOTSeesProxyDependence:
    def test_flip_delta_blind_transport_delta_not(self):
        from cft.methods.strategy_transport import (
            QuantileTransportMap, delta_from_scores, transported_counterfactual_scores,
        )
        rng = np.random.default_rng(2)
        n = 3000
        X = pd.DataFrame({"x1": np.concatenate([rng.normal(-1, 0.5, n), rng.normal(1, 0.5, n)])})
        A = pd.Series(["a"] * n + ["b"] * n)

        def predict_fn(X_df, A_s):
            return _sigmoid(2.0 * X_df["x1"].to_numpy())

        p_a = predict_fn(X, pd.Series(["a"] * (2 * n)))
        p_b = predict_fn(X, pd.Series(["b"] * (2 * n)))
        flip_delta = np.abs(p_a - p_b)
        assert float(flip_delta.max()) < 1e-12

        tmap = QuantileTransportMap().fit(X, A)
        p_by = transported_counterfactual_scores(predict_fn, X, A, ["a", "b"], tmap)
        delta_ot = delta_from_scores(p_by)
        assert float(np.mean(delta_ot)) > 0.3

    def test_delta_ot_matches_flip_when_no_proxies(self):
        from cft.methods.strategy_transport import (
            QuantileTransportMap, delta_from_scores, transported_counterfactual_scores,
        )
        rng = np.random.default_rng(3)
        n = 3000
        X = pd.DataFrame({"x1": rng.normal(0, 1, 2 * n)})
        A = pd.Series(["a"] * n + ["b"] * n)

        def predict_fn(X_df, A_s):
            bump = (A_s.astype(str).to_numpy() == "b").astype(float)
            return _sigmoid(X_df["x1"].to_numpy() + 1.0 * bump)

        p_a = predict_fn(X, pd.Series(["a"] * (2 * n)))
        p_b = predict_fn(X, pd.Series(["b"] * (2 * n)))
        flip_delta = np.abs(p_a - p_b)

        tmap = QuantileTransportMap().fit(X, A)
        p_by = transported_counterfactual_scores(predict_fn, X, A, ["a", "b"], tmap)
        delta_ot = delta_from_scores(p_by)
        assert abs(float(np.mean(delta_ot)) - float(np.mean(flip_delta))) < 0.05


# ====================================================================
# Multiaccuracy (strategy_multicalib)
# ====================================================================

class TestMultiaccuracy:
    def test_boost_removes_planted_subgroup_bias(self):
        from cft.methods.strategy_multicalib import apply_multiaccuracy, fit_multiaccuracy
        rng = np.random.default_rng(4)
        n = 6000
        Phi = rng.normal(0, 1, (n, 5))
        true_p = _sigmoid(Phi[:, 1])
        y = (rng.uniform(0, 1, n) < true_p).astype(int)
        biased = np.where(Phi[:, 0] > 0, np.clip(true_p - 0.2, 0.01, 0.99), true_p)

        sub = Phi[:, 0] > 0
        before = abs(float(np.mean(y[sub] - biased[sub])))
        auditors, p_fit = fit_multiaccuracy(
            biased, y, Phi, auditor="tree", eta=0.5, alpha=5e-3, max_iters=25, seed=0,
        )
        after = abs(float(np.mean(y[sub] - p_fit[sub])))
        assert len(auditors) >= 1
        assert after < before * 0.35
        replay = apply_multiaccuracy(biased, Phi, auditors, eta=0.5)
        assert np.allclose(replay, p_fit, atol=1e-10)


# ====================================================================
# Multicalibration (strategy_multicalib)
# ====================================================================

class TestMulticalibration:
    def _planted(self, seed=5, n=8000):
        rng = np.random.default_rng(seed)
        true_p = rng.uniform(0.05, 0.95, n)
        y = (rng.uniform(0, 1, n) < true_p).astype(int)
        A = pd.Series(rng.choice(["a", "b"], n))
        p = true_p.copy()
        mask = (A == "b").to_numpy() & (true_p > 0.5)
        p[mask] = np.clip(true_p[mask] + 0.15, 0.01, 0.99)
        return p, y, A

    def test_patches_reduce_cellwise_miscalibration(self):
        from cft.methods.strategy_multicalib import fit_multicalibration
        p, y, A = self._planted()
        mask = (A == "b").to_numpy() & (p > 0.55)
        before = abs(float(np.mean(y[mask] - p[mask])))
        patches, p_fit = fit_multicalibration(p, y, A, bins=10, alpha=0.02, min_cell_n=50)
        after = abs(float(np.mean(y[mask] - p_fit[mask])))
        assert len(patches) >= 1
        assert after < max(before * 0.4, 0.03)

    def test_patch_replay_matches_fit_on_same_data(self):
        from cft.methods.strategy_multicalib import apply_multicalibration, fit_multicalibration
        p, y, A = self._planted(seed=6)
        patches, p_fit = fit_multicalibration(p, y, A, bins=10, alpha=0.02, min_cell_n=50)
        replay = apply_multicalibration(p, A, patches)
        assert np.allclose(replay, p_fit, atol=1e-10)

    def test_nearly_untouched_when_calibrated(self):
        from cft.methods.strategy_multicalib import fit_multicalibration
        rng = np.random.default_rng(7)
        n = 6000
        true_p = rng.uniform(0.05, 0.95, n)
        y = (rng.uniform(0, 1, n) < true_p).astype(int)
        A = pd.Series(rng.choice(["a", "b"], n))
        patches, p_fit = fit_multicalibration(true_p, y, A, bins=10, alpha=0.05, min_cell_n=50)
        assert len(patches) <= 2
        assert float(np.abs(p_fit - true_p).mean()) < 0.02
