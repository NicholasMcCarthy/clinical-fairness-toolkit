"""Tests for the Streamlit demo: model training + evaluation, score-only
evaluation, CSV upload/split, and model pickle upload."""

from __future__ import annotations

import pickle

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from cft.datasets.registry import load_dataset
from cft.demo.csv_dataset import build_dataset_split_from_uploaded, split_validation_indices_for_scores
from cft.demo.engine import evaluate_method_on_split, evaluate_methods_from_scores, train_demo_model_bundle
from cft.demo.model_upload import load_uploaded_model_bytes


def _sample_df(n: int = 200) -> pd.DataFrame:
    rows = []
    for i in range(n):
        rows.append({
            "age": 30 + (i % 20), "lab": float(i % 7) / 7.0,
            "sex": "F" if i % 2 == 0 else "M",
            "outcome": "yes" if i % 3 == 0 else "no",
        })
    return pd.DataFrame(rows)


# ====================================================================
# Demo engine (model-based)
# ====================================================================

class TestDemoEngine:
    def test_baseline_and_cf_avg_run(self):
        ds = load_dataset("synthetic", raw_dir="data/raw", seed=42, dataset_cfg={})
        bundle = train_demo_model_bundle(
            ds, model_cfg={"name": "logreg", "params": {}, "calibration": "none"},
            threshold_cfg={"strategy": "youden", "value": 0.5},
            include_sensitive=True, seed=42,
        )
        baseline = evaluate_method_on_split(ds, bundle, method="baseline", dataset_name="demo_synth", seed=42)
        cf_avg = evaluate_method_on_split(ds, bundle, method="cf_avg", dataset_name="demo_synth", seed=42)
        assert np.isfinite(float(baseline.metrics["test"]["auroc"]))
        assert np.isfinite(float(cf_avg.metrics["test"]["auroc"]))
        assert not baseline.preds.empty
        assert not cf_avg.preds.empty


# ====================================================================
# Demo engine (score-only)
# ====================================================================

class TestDemoEngineScores:
    def test_score_only_methods_run_and_skip_cf_methods(self):
        ds = load_dataset("synthetic", raw_dir="data/raw", seed=42, dataset_cfg={})
        rng = np.random.default_rng(42)
        p_val = rng.uniform(0.05, 0.95, size=len(ds.y_val))
        p_test = rng.uniform(0.05, 0.95, size=len(ds.y_test))
        outputs = evaluate_methods_from_scores(
            ds, p_val=p_val, p_test=p_test, threshold=0.5,
            methods=["baseline", "postproc_eopp", "cf_avg", "fairlearn_dp"],
            seed=42, dataset_name="score_demo",
        )
        assert "baseline" in outputs
        assert "postproc_eopp" in outputs
        assert "cf_avg" in outputs
        assert np.isfinite(float(outputs["baseline"].metrics["test"]["auroc"]))
        assert "method_skipped_reason" in outputs["cf_avg"].metrics["test"]


# ====================================================================
# CSV upload / split
# ====================================================================

class TestDemoCsvDataset:
    def test_split_is_deterministic_for_same_seed(self):
        df = _sample_df()
        ds1, s1 = build_dataset_split_from_uploaded(
            df, label_col="outcome", sensitive_col="sex", positive_label="yes",
            seed=42, train_fraction=0.7, val_fraction=0.15, test_fraction=0.15,
        )
        ds2, s2 = build_dataset_split_from_uploaded(
            df, label_col="outcome", sensitive_col="sex", positive_label="yes",
            seed=42, train_fraction=0.7, val_fraction=0.15, test_fraction=0.15,
        )
        assert s1.train_rows == s2.train_rows
        assert ds1.y_train.equals(ds2.y_train)

    def test_uses_uploaded_validation_frame_when_provided(self):
        train_df = _sample_df(120)
        val_df = _sample_df(60)
        ds, summary = build_dataset_split_from_uploaded(
            train_df, validation_df=val_df, label_col="outcome",
            sensitive_col="sex", positive_label="yes", seed=7,
            validation_to_val_fraction=0.4,
        )
        assert summary.mode == "uploaded_validation"
        assert len(ds.X_train) == 120
        assert len(ds.X_val) + len(ds.X_test) == 60

    def test_split_validation_indices_for_scores_deterministic(self):
        val_df = _sample_df(90)
        v1, t1 = split_validation_indices_for_scores(val_df, label_col="outcome", seed=42, validation_to_val_fraction=0.5)
        v2, t2 = split_validation_indices_for_scores(val_df, label_col="outcome", seed=42, validation_to_val_fraction=0.5)
        assert (v1 == v2).all()
        assert (t1 == t2).all()


# ====================================================================
# Model upload
# ====================================================================

class TestDemoModelUpload:
    def test_load_uploaded_pickle_model(self):
        X = pd.DataFrame({"x1": [0.0, 1.0, 2.0, 3.0], "x2": [1.0, 0.0, 1.0, 0.0]})
        y = np.array([0, 0, 1, 1])
        clf = LogisticRegression(max_iter=200).fit(X, y)
        payload = pickle.dumps(clf)
        uploaded = load_uploaded_model_bytes(payload, "model.pkl", trusted=True)
        assert uploaded.metadata["has_predict_proba"] is True
        assert uploaded.metadata["type"].endswith("LogisticRegression")
