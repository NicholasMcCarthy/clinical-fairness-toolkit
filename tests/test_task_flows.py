import copy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from cft.datasets.task_data import load_task_data
from cft.runtime.task_audit import class_metrics, generate_task_report, regression_metrics
from cft.runtime.task_benchmark import plan_task_benchmark, run_task_benchmark
from cft.tasks import CORE_DATASETS, DEFAULT_MODELS, method_capability, validate_methods
from cft.utils.config import _normalize_config


def test_explicit_audit_category_exclusions_preserve_targets_source_rows_and_groups(tmp_path):
    frame=pd.DataFrame({'x':np.arange(300),'patient':np.repeat(np.arange(100),3),
                        'gender':['Unknown/Invalid']*3+['F','M','F']*99,
                        'race':['Unknown']*300,'outcome':['a','b','c']*100})
    path=tmp_path/'input.csv';frame.to_csv(path,index=False)
    cfg=_normalize_config({'seed':42,'task':{'type':'multiclass'},'dataset':{'name':'custom','csv':str(path),
        'label':'outcome','sensitive_attr':'gender','extra_attributes':['race'],'group_id':'patient'}})
    assert len(load_task_data(cfg).frame)==300
    cfg['dataset']['exclude_values']={'gender':['Unknown/Invalid','Unknown']}
    data=load_task_data(cfg)
    assert len(data.frame)==297 and set(data.frame.outcome)=={'a','b','c'}
    assert set(data.frame.gender)=={'F','M'} and set(data.frame.race)=={'Unknown'}
    assert set(data.frame.__source_row)==set(range(3,300))
    assert data.provenance['row_exclusions'][0]['excluded_rows']==3
    groups=[set(data.frame.iloc[data.parts[split]].patient) for split in ['train','val','test']]
    assert not groups[0]&groups[1] and not groups[0]&groups[2] and not groups[1]&groups[2]
    cfg['dataset']['exclude_values']={'outcome':['a']}
    with pytest.raises(ValueError,match='sensitive/audit'):load_task_data(cfg)


def test_task_defaults_and_method_contract():
    for task, models in DEFAULT_MODELS.items():
        cfg = _normalize_config({"task": {"type": task}})
        assert cfg["model"]["name"] == models[0]
        assert method_capability(task, "baseline")["status"] == "supported"
        if task != "binary":
            assert cfg["features"]["include_sensitive"] is False
            with pytest.raises(ValueError, match="not validated"):
                validate_methods({"task": {"type": task}, "reporting": {"methods": ["thresh_dp"]}})
    with pytest.raises(ValueError, match="Unknown task"):
        _normalize_config({"task": {"type": "made_up"}})


def test_default_suites_are_health_only_and_task_separate():
    for task in DEFAULT_MODELS:
        _, plans = plan_task_benchmark(f"configs/benchmarks/{task}.yaml")
        assert {p["dataset"] for p in plans} == set(CORE_DATASETS[task])
        assert {p["task"] for p in plans} == {task}
        expected=set(DEFAULT_MODELS[task]) | ({'tweedie'} if task=='regression' else set())
        assert {p["model"] for p in plans} == expected
        if task=='regression':
            assert all(p['dataset']=='meps_expenditure' for p in plans if p['model']=='tweedie')
        assert all("baseline" in p["config"]["reporting"]["methods"] for p in plans)
        if task != "binary":
            assert all(p["config"]["reporting"]["methods"] == ["baseline"] for p in plans)


def _fixture(tmp_path, task, grouped=False):
    rng = np.random.default_rng(37)
    n = 360
    x = rng.normal(size=n)
    frame = pd.DataFrame({"x": x, "sex": rng.choice(["F", "M"], n), "age_group": rng.choice(["young", "old"], n),
                          "y": pd.cut(x + rng.normal(scale=.5, size=n), [-np.inf, -.5, .5, np.inf], labels=["a", "b", "c"]).astype(str) if task == "multiclass" else 3*x + rng.normal(size=n)})
    if grouped:
        frame["patient"] = np.repeat(np.arange(n//3), 3)
    path = tmp_path / "data.csv"
    frame.to_csv(path, index=False)
    cfg = _normalize_config({"seed": 42, "task": {"type": task},
            "dataset": {"name": "custom", "csv": str(path), "label": "y", "sensitive_attr": "sex", "extra_attributes": ["age_group"]},
            "metrics": {"secondary_sensitive": ["age_group"], "intersectional": [["sex", "age_group"]]},
            "reporting": {"report": {"output_dir": str(tmp_path / "report")}}})
    if grouped:
        cfg["dataset"]["group_id"] = "patient"
    return cfg


@pytest.mark.parametrize("task,model", [("regression", "ridge"), ("regression", "hgb_regressor"), ("multiclass", "logreg"), ("multiclass", "hgb")])
def test_native_report_end_to_end(tmp_path, task, model):
    cfg = _fixture(tmp_path, task)
    cfg["model"]["name"] = model
    bundle = generate_task_report(cfg)
    assert bundle.n_train + bundle.n_val + bundle.n_test == 360
    assert not bundle.mitigation_results
    assert not bundle.clinical_utility
    assert len(bundle.subgroup_analyses) >= 3
    text = (tmp_path / "report/report.html").read_text(encoding="utf-8")
    assert "Clinical Fairness Report" in text
    assert "Not estimated." in text
    assert not bundle.task_analysis.get('interventions')
    if task == "regression":
        assert "Mean absolute error" in text
        assert "MAE gap" in text
        assert "Harrell" not in text
        assert "Sensitivity disparity" not in text
    else:
        assert "Macro F1" in text
        assert "[class=" in text
        predictions = pd.read_csv(tmp_path / "report/predictions.csv")
        np.testing.assert_allclose(predictions.filter(like="p_class=").sum(axis=1), 1)


def test_native_grouped_split_and_audit_only_features(tmp_path):
    cfg = _fixture(tmp_path, "regression", grouped=True)
    data = load_task_data(cfg)
    assert data.predictors == ["x"]
    groups = [set(data.frame.iloc[data.parts[s]].patient) for s in ("train", "val", "test")]
    assert not (groups[0] & groups[1] or groups[0] & groups[2] or groups[1] & groups[2])


def test_metrics_handle_direction_and_undefined_class_rates():
    result = regression_metrics(np.array([1., 2.]), np.array([3., 4.]))
    assert result["mae"] == result["mean_residual"] == 2
    class_result = class_metrics(np.array(["a", "a"]), np.array([.1, .2]), np.array(["a", "b"]), "b")
    assert class_result["tpr"] is None
    assert class_result["fpr"] == .5


def test_benchmark_writes_task_metrics_and_can_resume(tmp_path):
    cfg = _fixture(tmp_path, "regression")
    cfg["reporting"]["methods"] = ["baseline"]
    spec = {"base": cfg, "core_only": False, "output_dir": str(tmp_path / "suite"),
            "matrix": {"datasets": ["custom"], "models": ["ridge"], "methods": ["baseline"], "seeds": [42]}}
    path = tmp_path / "suite.yaml"
    path.write_text(yaml.safe_dump(spec), encoding="utf-8")
    rows = run_task_benchmark(path)
    assert rows[0]["status"] == "executed"
    assert "mae" in rows[0] and "auroc" not in rows[0]
    assert (tmp_path / "suite/index.html").exists()
    assert run_task_benchmark(path, skip_existing=True)[0]["fingerprint"] == rows[0]["fingerprint"]


def test_custom_binary_group_split(tmp_path):
    from cft.datasets.custom_csv import load_custom_csv
    cfg = _fixture(tmp_path, "regression", grouped=True)
    path = Path(cfg["dataset"]["csv"])
    frame = pd.read_csv(path)
    frame["y"] = (frame.y > 0).astype(int)
    frame.to_csv(path, index=False)
    ds = load_custom_csv(train_csv=path, sensitive_name="sex", label_name="y", group_id="patient", extra_attrs=["age_group"])
    assert "patient" not in ds.X_train
    assert sum(len(s) for s in (ds.y_train, ds.y_val, ds.y_test)) == len(frame)


def test_streamlit_default_workspace():
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1]/"src/cft/demo/app.py")).run(timeout=30)
    assert not app.exception
    assert app.title[0].value == "Clinical Fairness Toolkit"
    assert app.selectbox[0].value == "binary"


def test_report_escapes_supplied_context(tmp_path):
    cfg = _fixture(tmp_path, "regression")
    cfg["reporting"]["project"] = {"name": "<script>untrusted()</script>"}
    generate_task_report(cfg)
    report = (tmp_path / "report/report.html").read_text(encoding="utf-8")
    assert "<script>untrusted()" not in report
    assert "&lt;script&gt;untrusted()" in report


def test_binary_task_run_rejects_unvalidated_method_before_loading():
    from cft.cli import cmd_run
    with pytest.raises(ValueError, match="not validated"):
        cmd_run("configs/tasks/binary.yaml", "aif360_dp")


def test_workspace_meps_normalizes_extension_strings(monkeypatch, tmp_path):
    import sys
    import types
    from cft.datasets import meps
    source = tmp_path / "meps.csv"
    pd.DataFrame({"HISPANX": [2]*40, "RACEV2X": [1, 2]*20, "PANEL": [19]*40, "x": range(40)}).to_csv(source, index=False)
    monkeypatch.setattr(meps, "workspace_meps_file", lambda *a: source)
    def preprocess(frame):
        frame["RACE"] = pd.Series(["White", "Other"]*20, dtype="string")
        frame["UTILIZATION"] = [0, 1]*20
        return frame
    class FakePanel:
        def __init__(self, custom_preprocessing=preprocess):
            pass
    class FakeStandard:
        def __init__(self, df, custom_preprocessing):
            self.frame = custom_preprocessing(df)
            assert self.frame.RACE.dtype == object
            self.frame["RACE"] = [1, 0]*20
            self.label_names, self.protected_attribute_names = ["UTILIZATION"], ["RACE"]
        def convert_to_dataframe(self):
            return self.frame[["x", "RACE", "UTILIZATION"]], {}
    module = types.ModuleType("aif360.datasets")
    module.MEPSDataset19, module.StandardDataset = FakePanel, FakeStandard
    monkeypatch.setitem(sys.modules, "aif360.datasets", module)
    result = meps.load_meps(raw_dir=tmp_path, workspace_source=True)
    assert set(result.A_values) == {"White", "Non-White"}
