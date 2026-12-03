"""Censoring and task-contract checks for the optional baseline survival audit."""
import numpy as np
import pandas as pd
import pytest

from cft.reporting.survival import decision_metrics, generate_survival_report, horizon_weights


def test_early_censoring_is_not_a_negative_outcome():
    risk = np.array([.8, .1, .99])
    result = decision_metrics(risk, np.array([True, False, False]),
                              np.array([False, True, False]), np.array([1., 1., 0.]), .5)
    assert result["tpr"] == result["tnr"] == 1
    assert result["pos_rate"] == pytest.approx(2 / 3)
    assert result["brier"] == pytest.approx((.2**2 + .1**2) / 3)


def test_no_supported_outcomes_is_undefined():
    result = decision_metrics(np.array([.2]), np.array([False]), np.array([False]), np.array([0.]), .5)
    assert result["tpr"] is result["tnr"] is result["accuracy"] is result["brier"] is None
    assert result["td_auc"] is None


def test_survival_rejects_classification_interventions():
    with pytest.raises(ValueError, match="not validated for survival"):
        generate_survival_report({"reporting": {"methods": ["postproc_dp"]}})


def test_train_reference_censoring_weights():
    pytest.importorskip("lifelines")
    pytest.importorskip("sksurv")
    from sksurv.util import Surv
    # A censoring event at day 2 reduces G to 2/3; early-censored subjects
    # contribute neither a true negative nor an observed case.
    train = Surv.from_arrays([True, False, True, True], [1., 2., 4., 6.])
    case, control, weights = horizon_weights(train, np.array([1., 2., 5.]), np.array([True, False, False]), 3.)
    np.testing.assert_array_equal(case, [True, False, False])
    np.testing.assert_array_equal(control, [False, False, True])
    np.testing.assert_allclose(weights, [1., 0., 1.5])


@pytest.mark.parametrize("model_name", ["coxph", "survival_forest"])
def test_native_coxph_standard_report(tmp_path, model_name):
    pytest.importorskip("lifelines")
    pytest.importorskip("sksurv")
    rng = np.random.default_rng(384)
    n = 500
    age = rng.normal(65, 8, n)
    failure = rng.exponential(25 * np.exp(-.05 * (age - 65)))
    censor = rng.exponential(40, n)
    source = tmp_path / "survival.csv"
    pd.DataFrame({"age": age, "sex": rng.choice(["F", "M"], n),
                  "time": np.minimum(failure, censor), "event": failure <= censor}).to_csv(source, index=False)
    cfg = {"seed": 42, "task": {"type": "right_censored_survival"},
           "dataset": {"train_csv": str(source), "duration": "time", "event": "event", "sensitive_attr": "sex", "extra_attributes": ["AgeBand"]},
           "features": {"predictor_columns": ["age"]}, "model": {"name": "coxph", "params": {"penalizer": .1}},
           "threshold": {"strategy": "fixed", "value": .2},
           "metrics": {"horizons": [5, 10], "primary_horizon": 10, "secondary_sensitive": ["AgeBand"], "bootstrap_samples": 0},
           "reporting": {"project": {"name": "Synthetic survival audit"}, "report": {"output_dir": str(tmp_path / "report"), "include_analysis_details": True}}}
    cfg["model"] = {"name": model_name, "params": {"penalizer": .1} if model_name == "coxph" else {"n_estimators": 15, "min_samples_leaf": 10}}
    bundle = generate_survival_report(cfg)
    assert bundle.task_type == "right_censored_survival"
    assert not bundle.mitigation_results
    assert not bundle.clinical_utility
    assert bundle.n_train + bundle.n_val + bundle.n_test == n
    assert all(m.value is None or np.isfinite(m.value) for m in bundle.overall_performance)
    report = (tmp_path / "report/report.html").read_text(encoding="utf-8")
    assert "Clinical Fairness Report" in report
    assert "Cumulative/dynamic AUC" in report
    assert "IPCW Brier" in report
    assert ("Model coefficients and diagnostics" if model_name == "coxph" else "Survival model diagnostics") in report
    assert "Not estimated." in report
    assert not bundle.task_analysis.get('interventions')
    predictions = pd.read_csv(tmp_path / "report/survival_predictions.csv")
    assert (predictions.risk_5d <= predictions.risk_10d).all()
    membership = pd.read_csv(tmp_path / "report/partition_membership.csv")
    assert membership.source_row.nunique() == n
