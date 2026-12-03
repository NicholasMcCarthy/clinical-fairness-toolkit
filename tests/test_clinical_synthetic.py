"""Clinical teaching scenarios and validation-only threshold objectives."""

import numpy as np
import pytest

from cft.cli import _default_base_cfg, _run_one
from cft.datasets.registry import load_dataset
from cft.datasets.synthetic import CLINICAL_SCENARIO_OBJECTIVES
from cft.models.tabular import select_threshold


@pytest.mark.parametrize("scenario", sorted(CLINICAL_SCENARIO_OBJECTIVES))
def test_clinical_scenario_is_reproducible_and_distinct(tmp_path, scenario):
    cfg = {"scenario": scenario, "n": 1000, "processed_dir": str(tmp_path)}
    first = load_dataset("synthetic", raw_dir=tmp_path, seed=17, dataset_cfg=cfg)
    again = load_dataset("synthetic", raw_dir=tmp_path, seed=17, dataset_cfg=cfg)
    assert first.y_train.equals(again.y_train)
    assert first.X_train.equals(again.X_train)
    assert len(first.A_values) == 2
    assert 0 < first.y_train.sum() < len(first.y_train)


def test_clinical_scenarios_do_not_share_name_only_cache(tmp_path):
    cfg = {"n": 2000, "processed_dir": str(tmp_path)}
    rule_in = load_dataset("synthetic", raw_dir=tmp_path, seed=42,
                           dataset_cfg={**cfg, "scenario": "clinical_rule_in"})
    screening = load_dataset("synthetic", raw_dir=tmp_path, seed=42,
                             dataset_cfg={**cfg, "scenario": "clinical_screening"})
    assert rule_in.y_train.mean() > screening.y_train.mean()


@pytest.mark.parametrize("objective,floor_metric", [
    ("precision", "recall"),
    ("npv", "recall"),
    ("recall", "specificity"),
    ("specificity", "recall"),
    ("balanced_accuracy", None),
])
def test_clinical_threshold_meets_guardrails(objective, floor_metric):
    y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    p = np.array([0.1, 0.2, 0.35, 0.7, 0.3, 0.55, 0.8, 0.9])
    threshold = select_threshold("clinical", p, y, objective=objective,
                                 floor_metric=floor_metric, floor_value=0.5)
    pred = p >= threshold
    assert 0.05 <= pred.mean() <= 0.95
    if floor_metric == "recall":
        assert pred[y == 1].mean() >= 0.5
    if floor_metric == "specificity":
        assert (~pred[y == 0]).mean() >= 0.5


def test_clinical_threshold_raises_when_no_feasible_boundary():
    with pytest.raises(ValueError, match="No validation threshold"):
        select_threshold("clinical", np.array([0.1, 0.2, 0.3, 0.4]),
                         np.array([0, 0, 1, 1]), objective="precision",
                         floor_metric="recall", floor_value=1.1)


@pytest.mark.parametrize("scenario", ["clinical_rule_in", "clinical_rule_out"])
def test_run_auto_selects_clinical_objective_on_validation(tmp_path, scenario):
    cfg = _default_base_cfg()
    cfg["dataset"].update({"scenario": scenario, "n": 1000,
                           "processed_dir": str(tmp_path / "processed")})
    cfg["outputs"] = {"runs_dir": str(tmp_path / "runs"),
                      "results_csv": str(tmp_path / "results.csv")}
    cfg["method"] = {"name": "baseline", "params": {}}
    metrics, preds = _run_one(cfg, "baseline")
    val = preds[preds["split"] == "val"]
    objective, floor, minimum = CLINICAL_SCENARIO_OBJECTIVES[scenario]
    expected = select_threshold("clinical", val["p"].to_numpy(), val["y"].to_numpy(),
                                objective=objective, floor_metric=floor, floor_value=minimum)
    assert metrics["threshold"] == pytest.approx(expected)
