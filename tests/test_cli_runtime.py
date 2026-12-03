"""Tests for CLI runtime contracts: _default_base_cfg, _run_one, cmd_run,
cmd_benchmark, cmd_summarize, and script wrappers."""

from __future__ import annotations

import json
import importlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import runpy
import yaml


def _cli_module():
    return importlib.import_module("cft.cli")


def _fast_cfg(tmp_path):
    cfg = _cli_module()._default_base_cfg()
    cfg["dataset"].update(
        {
            "name": "synthetic",
            "raw_dir": str(tmp_path / "raw"),
            "processed_dir": str(tmp_path / "processed"),
            "force_rebuild": True,
            "n": 400,
        }
    )
    cfg["metrics"] = {"compute_delta_baseline": True, "secondary_sensitive": [], "intersectional": []}
    cfg["method"] = {"name": "baseline", "params": {}}
    return cfg


def test_default_base_cfg_contract_shape():
    cfg = _cli_module()._default_base_cfg()
    assert cfg["seed"] == 42
    assert cfg["dataset"]["name"] == "synthetic"
    assert cfg["features"]["include_sensitive"] is True
    assert cfg["model"]["name"] == "logreg"
    assert cfg["threshold"]["strategy"] == "auto"


def test_run_one_baseline_runtime_contract(tmp_path):
    metrics, preds = _cli_module()._run_one(_fast_cfg(tmp_path), "baseline")

    assert metrics["method"] == "baseline"
    assert metrics["method_family"] == "baseline"
    assert metrics["dataset_base"] == "synthetic"
    assert np.isfinite(float(metrics["test"]["auroc"]))

    assert set(preds["split"].unique()) == {"val", "test"}
    assert {"split", "y", "p", "yhat", "A"}.issubset(set(preds.columns))


def test_run_one_cf_requires_include_sensitive(tmp_path):
    cfg = _fast_cfg(tmp_path)
    cfg["features"]["include_sensitive"] = False
    cfg["method"] = {"name": "cf_avg", "params": {}}

    with pytest.raises(RuntimeError, match="requires include_sensitive=true"):
        _cli_module()._run_one(cfg, "cf_avg")


def test_cmd_benchmark_synthetic_smoke(tmp_path, monkeypatch):
    runtime_benchmark = importlib.import_module("cft.runtime.benchmark")
    orig_default_base_cfg = runtime_benchmark._default_base_cfg

    def _tmp_base_cfg():
        cfg = orig_default_base_cfg()
        cfg["outputs"] = {
            "runs_dir": str(tmp_path / "runs"),
            "results_csv": str(tmp_path / "results.csv"),
        }
        cfg["dataset"].update(
            {
                "name": "synthetic",
                "raw_dir": str(tmp_path / "raw"),
                "processed_dir": str(tmp_path / "processed"),
                "force_rebuild": True,
                "n": 300,
            }
        )
        cfg["method"] = {"name": "baseline", "params": {}}
        return cfg

    monkeypatch.setattr("cft.runtime.benchmark._default_base_cfg", _tmp_base_cfg)

    _cli_module().cmd_benchmark(
        config_path=None,
        datasets=["synthetic"],
        models=["logreg"],
        methods=["baseline"],
        seeds=[42],
        method_param_kv=None,
        include_sensitive_flag=None,
    )

    rows = pd.read_csv(tmp_path / "results.csv")
    assert len(rows) == 1
    assert rows.loc[0, "dataset"] == "synthetic"
    assert rows.loc[0, "method"] == "baseline"


def test_script_wrappers_call_cli_with_expected_args(monkeypatch):
    called = []

    def _fake_check_call(cmd):
        called.append(cmd)

    monkeypatch.setattr("subprocess.check_call", _fake_check_call)

    root = Path(__file__).resolve().parents[1]
    summarize_mod = runpy.run_path(str(root / "scripts" / "summarize_results.py"))

    summarize_mod["main"]()

    assert called[0][:4] == ["python", "-m", "cft.cli", "summarize"]
    assert "--aggregate-out" in called[0]


# ====================================================================
# cmd_run / cmd_summarize artifact contracts
# ====================================================================

def _write_cfg(path: Path, runs_dir: Path, results_csv: Path, *, seed: int = 42) -> None:
    cfg = {
        "seed": seed,
        "outputs": {"runs_dir": str(runs_dir), "results_csv": str(results_csv)},
        "dataset": {
            "name": "synthetic", "raw_dir": str(path.parent / "raw"),
            "processed_dir": str(path.parent / "processed"),
            "force_rebuild": True, "n": 400,
        },
        "features": {"include_sensitive": True},
        "model": {"name": "logreg", "params": {}, "calibration": "none"},
        "threshold": {"strategy": "youden", "value": 0.5},
        "metrics": {"compute_delta_baseline": True, "secondary_sensitive": [], "intersectional": []},
        "method": {"name": "baseline", "params": {}},
    }
    path.write_text(yaml.safe_dump(cfg, sort_keys=True), encoding="utf-8")


def test_cmd_run_writes_artifacts_and_flattens_test_metrics(tmp_path):
    cfg_path = tmp_path / "run.yaml"
    runs_dir = tmp_path / "runs"
    results_csv = tmp_path / "results.csv"
    _write_cfg(cfg_path, runs_dir, results_csv)

    _cli_module().cmd_run(str(cfg_path), "baseline")

    run_dirs = [p for p in runs_dir.iterdir() if p.is_dir()]
    assert len(run_dirs) == 1
    run_dir = run_dirs[0]

    assert (run_dir / "config.json").exists()
    assert (run_dir / "metrics.json").exists()
    assert (run_dir / "preds.parquet").exists()

    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    preds = pd.read_parquet(run_dir / "preds.parquet")
    assert {"split", "y", "p", "yhat", "A"}.issubset(set(preds.columns))

    rows = pd.read_csv(results_csv)
    assert len(rows) == 1
    assert any(col.startswith("test_") for col in rows.columns)
    assert "test_per_group" not in rows.columns


def test_cmd_summarize_writes_flat_results_and_aggregate(tmp_path):
    runs_dir = tmp_path / "runs"
    results_in_run = tmp_path / "results_in_run.csv"
    cfg_path_1 = tmp_path / "run_seed_1.yaml"
    cfg_path_2 = tmp_path / "run_seed_2.yaml"
    _write_cfg(cfg_path_1, runs_dir, results_in_run, seed=41)
    _write_cfg(cfg_path_2, runs_dir, results_in_run, seed=42)

    _cli_module().cmd_run(str(cfg_path_1), "baseline")
    _cli_module().cmd_run(str(cfg_path_2), "baseline")

    out_csv = tmp_path / "results.csv"
    agg_csv = tmp_path / "results_agg.csv"
    _cli_module().cmd_summarize(str(runs_dir), str(out_csv), str(agg_csv))

    rows = pd.read_csv(out_csv)
    assert len(rows) == 2
    assert "test_per_group" not in rows.columns

    agg = pd.read_csv(agg_csv)
    assert len(agg) == 1
    assert str(agg.loc[0, "n_runs"]).startswith("2")
