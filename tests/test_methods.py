import numpy as np
import pytest

from cft.cli import _run_one
from cft.datasets.registry import load_dataset
from cft.methods.aif360_postproc import aif360_reweighing_weights
from cft.utils.features import make_model_frame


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


def test_constrained_cf_dro_respects_auroc_tolerance():
    cfg = _base_cfg()
    base_metrics, _ = _run_one(cfg, "baseline")
    auroc_base = float(base_metrics["test"].get("auroc"))

    cfg_cdro = _base_cfg()
    cfg_cdro["method"] = {"name": "cf_dro_kl_constrained", "params": {"epsilon": 0.02}}
    metrics, _ = _run_one(cfg_cdro, "cf_dro_kl_constrained")
    test = metrics["test"]
    tau_selected = test.get("method_tau_selected")
    auroc_new = float(test.get("auroc"))

    assert tau_selected is None or isinstance(tau_selected, (float, int))
    if tau_selected is not None:
        assert auroc_new >= auroc_base - 0.02 - 1e-6


def test_cf_avg_learned_runs_and_logs_weights():
    cfg = _base_cfg()
    cfg["method"] = {"name": "cf_avg", "params": {"weights": "learned", "epsilon": 0.02, "search_budget": 8}}
    metrics, _ = _run_one(cfg, "cf_avg")
    test = metrics["test"]
    assert "method_weights" in test


def test_cf_avg_logit_variants_run():
    cfg = _base_cfg()
    for weights in ["uniform", "empirical", "conditional"]:
        cfg_m = _base_cfg()
        cfg_m["method"] = {"name": "cf_avg", "params": {"weights": weights, "use_logits": True}}
        metrics, preds = _run_one(cfg_m, "cf_avg")
        assert np.isfinite(float(metrics["test"].get("auroc")))
        assert not preds.empty


def test_deferral_delta_cascade_runs():
    cfg = _base_cfg()
    cfg["method"] = {"name": "deferral_delta", "params": {"mode": "cascade", "coverage": 0.9}}
    metrics, preds = _run_one(cfg, "deferral_delta")
    assert np.isfinite(float(metrics["test"].get("auroc")))
    assert set(preds["split"].unique()) == {"val", "test"}


def test_deferral_error_risk_defers_cases():
    cfg = _base_cfg()
    cfg["method"] = {"name": "deferral_error_risk", "params": {"risk_mode": "balanced", "score_threshold": 0.05}}
    metrics, preds = _run_one(cfg, "deferral_error_risk")
    coverage = metrics["test"].get("coverage")
    assert coverage is not None
    assert coverage < 1.0
    assert "deferred" in preds.columns
    assert bool(preds["deferred"].any())


def test_deferral_error_risk_fp_mode():
    cfg = _base_cfg()
    cfg["method"] = {"name": "deferral_error_risk", "params": {"risk_mode": "fp", "score_threshold": 0.05}}
    metrics, preds = _run_one(cfg, "deferral_error_risk")
    coverage = metrics["test"].get("coverage")
    assert coverage is not None
    assert coverage < 1.0
    assert "deferred" in preds.columns
    assert bool(preds["deferred"].any())


def test_make_model_frame_excludes_sensitive_when_requested():
    ds = load_dataset("synthetic", raw_dir="data/raw", seed=42, dataset_cfg={})
    X_no_A = make_model_frame(ds.X_train, ds.A_train, sensitive_name=ds.sensitive_name, include_sensitive=False)
    assert ds.sensitive_name not in X_no_A.columns


def test_postproc_eopp_randomized_runs():
    cfg = _base_cfg()
    cfg["method"] = {"name": "postproc_eopp_randomized", "params": {"target_mode": "mean"}}
    metrics, _ = _run_one(cfg, "postproc_eopp_randomized")
    assert np.isfinite(float(metrics["test"].get("auroc")))


def test_postproc_min_sensitivity_runs():
    cfg = _base_cfg()
    cfg["method"] = {"name": "postproc_min_sensitivity", "params": {"min_tpr": 0.8}}
    metrics, _ = _run_one(cfg, "postproc_min_sensitivity")
    assert np.isfinite(float(metrics["test"].get("auroc")))


def test_postproc_cost_sensitive_runs():
    cfg = _base_cfg()
    cfg["method"] = {"name": "postproc_cost_sensitive", "params": {"fn_cost": 8, "fp_cost": 1}}
    metrics, _ = _run_one(cfg, "postproc_cost_sensitive")
    assert np.isfinite(float(metrics["test"].get("auroc")))


@pytest.mark.parametrize("method", ["fairlearn_eodds", "fairlearn_dp"])
def test_fairlearn_postprocessors_run(method):
    pytest.importorskip("fairlearn")
    cfg = _base_cfg()
    cfg["method"] = {"name": method, "params": {}}
    metrics, _ = _run_one(cfg, method)
    assert np.isfinite(float(metrics["test"].get("auroc")))


@pytest.mark.parametrize(
    "method",
    [
        "aif360_eodds_lp",
        "aif360_calibrated_eodds",
        "aif360_eodds",
    ],
)
def test_aif360_postprocessors_run(method):
    pytest.importorskip("aif360")
    cfg = _base_cfg()
    cfg["method"] = {"name": method, "params": {}}
    metrics, _ = _run_one(cfg, method)
    assert np.isfinite(float(metrics["test"].get("auroc")))


def test_aif360_reweighing_weights_nontrivial():
    pytest.importorskip("aif360")
    ds = load_dataset(
        "synthetic",
        raw_dir="data/raw",
        seed=42,
        dataset_cfg={"scenario": "balanced", "processed_dir": "data/processed_tests_aif360", "force_rebuild": True},
    )
    weights = aif360_reweighing_weights(ds.X_train, ds.y_train, ds.A_train, ds.sensitive_name)
    assert weights.shape[0] == len(ds.X_train)
    assert np.ptp(weights) > 0


@pytest.mark.parametrize(
    "scenario, expectation",
    [
        ("spurious", None),
        ("causal", None),
        ("proxy", None),
        ("interaction", None),
        ("balanced", "balanced"),
        ("imbalanced", "imbalanced"),
        ("structural_bias", None),
        ("multiclass", "multiclass"),
    ],
)
def test_synthetic_loader_extended_scenarios(scenario, expectation):
    ds = load_dataset(
        "synthetic",
        raw_dir="data/raw",
        seed=42,
        dataset_cfg={
            "scenario": scenario,
            "processed_dir": f"data/processed_tests_{scenario}",
            "force_rebuild": True,
        },
    )
    assert len(ds.X_train) > 0
    if expectation == "balanced":
        rate = float(ds.y_train.mean())
        assert 0.4 < rate < 0.6
    elif expectation == "imbalanced":
        rate = float(ds.y_train.mean())
        assert rate < 0.3
    elif expectation == "multiclass":
        assert len(ds.A_values) >= 3


@pytest.mark.parametrize("method,key", [
    ("postproc_fst", "fst_impl"),
    ("postproc_fairprojection", "fairproj_impl"),
])
def test_fst_fairprojection_fallback(method, key):
    """FST/FairProjection fall back to closed-form projection when reference
    packages are absent."""
    cfg = _base_cfg()
    cfg["dataset"]["scenario"] = "structural_bias"
    cfg["dataset"]["n"] = 3000
    cfg["metrics"] = {"min_group_n": 30}
    metrics, _ = _run_one(cfg, method)
    impl = metrics["method_params"].get(key, "")
    assert "fallback" in impl
    assert np.isfinite(metrics["test"]["auroc"])
