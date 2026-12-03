"""Tests for dataset loading: frame-split helpers, custom CSV loader,
dataset registry (aliases, caching, extra attributes), and dataset-specific
loaders (diabetes patient-level split, German credit age_group, MEPS,
SUPPORT2)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from cft.datasets._frame_split import split_frame, split_from_train_test
from cft.datasets.base import DatasetSplit
from cft.datasets.custom_csv import load_custom_csv
from cft.datasets.registry import DATASET_SPECS, load_dataset
from cft.datasets import registry


# ---------- helpers ----------

def _toy_df(n=800, seed=0):
    rng = np.random.default_rng(seed)
    race = rng.choice(["A", "B"], n, p=[0.6, 0.4])
    sex = rng.choice(["M", "F"], n)
    x1 = rng.normal(0, 1, n) + (race == "A") * 0.5
    y = (rng.uniform(0, 1, n) < 0.4).astype(int)
    return pd.DataFrame({
        "pid": np.arange(n), "race": race, "sex": sex, "x1": x1,
        "label": np.where(y == 1, "pos", "neg"),
    })


def _dummy_split(*, with_extra_attr: bool) -> DatasetSplit:
    cols = {"x": [0.1, 0.2, 0.3, 0.4]}
    if with_extra_attr:
        cols["race"] = ["a", "b", "a", "b"]
    X = pd.DataFrame(cols)
    y = pd.Series([0, 1, 0, 1], name="y")
    A = pd.Series([0, 1, 0, 1], name="A").astype("category")
    return DatasetSplit(
        X_train=X.iloc[:2].reset_index(drop=True),
        y_train=y.iloc[:2].reset_index(drop=True),
        A_train=A.iloc[:2].reset_index(drop=True),
        X_val=X.iloc[2:3].reset_index(drop=True),
        y_val=y.iloc[2:3].reset_index(drop=True),
        A_val=A.iloc[2:3].reset_index(drop=True),
        X_test=X.iloc[3:].reset_index(drop=True),
        y_test=y.iloc[3:].reset_index(drop=True),
        A_test=A.iloc[3:].reset_index(drop=True),
        feature_names=list(X.columns),
        sensitive_name="A", label_name="y", A_values=[0, 1],
    )


# ====================================================================
# Frame-split helpers
# ====================================================================

class TestFrameSplitHelpers:
    def test_split_frame_shapes_and_binarize(self):
        ds = split_frame(_toy_df(1000), sensitive_name="race", label_name="label",
                         positive_label="pos", drop_cols=["pid"], seed=1)
        n = len(ds.X_train) + len(ds.X_val) + len(ds.X_test)
        assert n == 1000
        assert set(ds.y_train.unique()) <= {0, 1}
        assert "pid" not in ds.feature_names and "race" not in ds.feature_names
        assert set(ds.A_values) == {"A", "B"}

    def test_split_from_train_test_preserves_test(self):
        train = _toy_df(1000, seed=1)
        test = _toy_df(300, seed=2)
        ds = split_from_train_test(train, test, sensitive_name="race", label_name="label",
                                   positive_label="pos", drop_cols=["pid"], val_frac_of_train=0.25)
        assert len(ds.X_test) == 300
        assert len(ds.X_val) == int(0.25 * 1000)
        assert len(ds.X_train) == 1000 - int(0.25 * 1000)

    def test_binarize_requires_positive_for_multiclass(self):
        df = _toy_df(300)
        df["label"] = np.random.default_rng(0).choice(["a", "b", "c"], len(df))
        with pytest.raises(ValueError, match="positive_label"):
            split_frame(df, sensitive_name="race", label_name="label", seed=0)

    def test_numeric_01_label_passthrough(self):
        df = _toy_df(400)
        df["label"] = np.random.default_rng(0).integers(0, 2, len(df))
        ds = split_frame(df, sensitive_name="race", label_name="label", drop_cols=["pid"], seed=0)
        assert set(ds.y_train.unique()) <= {0, 1}


# ====================================================================
# Custom CSV loader
# ====================================================================

class TestCustomCsvLoader:
    def test_train_test_mode(self, tmp_path):
        _toy_df(1000, 1).to_csv(tmp_path / "train.csv", index=False)
        _toy_df(300, 2).to_csv(tmp_path / "test.csv", index=False)
        ds = load_custom_csv(
            train_csv=tmp_path / "train.csv", test_csv=tmp_path / "test.csv",
            sensitive_name="race", label_name="label", label_positive="pos",
            extra_attrs=["sex"], drop_cols=["pid"],
        )
        assert len(ds.X_test) == 300
        assert "sex" in ds.feature_names
        assert ds.sensitive_name == "race"

    def test_single_csv_mode(self, tmp_path):
        _toy_df(1000, 1).to_csv(tmp_path / "all.csv", index=False)
        ds = load_custom_csv(
            train_csv=tmp_path / "all.csv", sensitive_name="race",
            label_name="label", label_positive="pos", drop_cols=["pid"],
        )
        n = len(ds.X_train) + len(ds.X_val) + len(ds.X_test)
        assert n == 1000

    def test_missing_file_errors(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            load_custom_csv(train_csv=tmp_path / "nope.csv", sensitive_name="race", label_name="label")

    def test_via_registry_and_no_cache_collision(self, tmp_path):
        a = tmp_path / "a.csv"; b = tmp_path / "b.csv"
        _toy_df(600, 1).to_csv(a, index=False)
        df_b = _toy_df(600, 9); df_b["race"] = "A"
        df_b.to_csv(b, index=False)
        ds_a = load_dataset("custom", raw_dir=str(tmp_path), seed=42, dataset_cfg={
            "name": "custom", "train_csv": str(a), "sensitive_attr": "race",
            "label": "label", "label_positive": "pos", "drop_columns": ["pid"],
            "processed_dir": str(tmp_path / "proc")})
        ds_b = load_dataset("custom", raw_dir=str(tmp_path), seed=42, dataset_cfg={
            "name": "custom", "train_csv": str(b), "sensitive_attr": "race",
            "label": "label", "label_positive": "pos", "drop_columns": ["pid"],
            "processed_dir": str(tmp_path / "proc")})
        assert set(ds_a.A_values) == {"A", "B"}
        assert set(ds_b.A_values) == {"A"}


# ====================================================================
# Dataset registry (aliases, caching, specs)
# ====================================================================

class TestDatasetRegistry:
    def test_specs_present(self):
        for name in ("meps", "support2", "custom"):
            assert name in DATASET_SPECS

    def test_alias_defaults_folktables_use_cached_processed(self, monkeypatch, tmp_path):
        captured = {}
        monkeypatch.setattr(registry, "processed_exists", lambda *a, **k: True)

        def fake_load_processed(processed_dir, dataset_name, *, sensitive_name, label_name):
            captured.update({"dataset_name": dataset_name, "sensitive_name": sensitive_name, "label_name": label_name})
            return _dummy_split(with_extra_attr=True)

        monkeypatch.setattr(registry, "load_processed", fake_load_processed)
        ds = registry.load_dataset("acs_income", raw_dir=tmp_path / "raw", seed=7, dataset_cfg={"processed_dir": str(tmp_path / "processed")})
        assert captured["dataset_name"] == "folktables_acs_income"
        assert captured["sensitive_name"] == "SEX"
        assert captured["label_name"] == "label"
        assert isinstance(ds, DatasetSplit)

    def test_alias_defaults_diabetes_and_heart_failure(self, monkeypatch, tmp_path):
        calls = []
        monkeypatch.setattr(registry, "processed_exists", lambda *a, **k: True)

        def fake_load_processed(_pd, dataset_name, *, sensitive_name, label_name):
            calls.append((dataset_name, sensitive_name, label_name))
            return _dummy_split(with_extra_attr=True)

        monkeypatch.setattr(registry, "load_processed", fake_load_processed)
        registry.load_dataset("diabetes", raw_dir=tmp_path / "raw", seed=7, dataset_cfg={"processed_dir": str(tmp_path / "processed")})
        registry.load_dataset("heart_failure", raw_dir=tmp_path / "raw", seed=7, dataset_cfg={"processed_dir": str(tmp_path / "processed")})
        assert ("diabetes_uci", "gender", "readmitted") in calls
        assert ("heart_failure_clinical", "sex", "DEATH_EVENT") in calls

    def test_synthetic_defaults_when_cache_missing(self, monkeypatch, tmp_path):
        captured = {}
        expected = _dummy_split(with_extra_attr=False)
        monkeypatch.setattr(registry, "processed_exists", lambda *a, **k: False)

        def fake(*, sensitive_name, label_name, seed, n, scenario, proxy_strength=0.5):
            captured.update({"sensitive_name": sensitive_name, "label_name": label_name, "seed": seed, "n": n, "scenario": scenario})
            return expected

        monkeypatch.setattr(registry, "load_synthetic", fake)
        ds = registry.load_dataset("synthetic", raw_dir=tmp_path / "raw", seed=99, dataset_cfg={"processed_dir": str(tmp_path / "processed")})
        assert captured == {"sensitive_name": "A", "label_name": "y", "seed": 99, "n": 5000, "scenario": "spurious"}
        assert ds is expected

    def test_cache_reused_only_when_extra_attrs_exist(self, monkeypatch, tmp_path):
        monkeypatch.setattr(registry, "processed_exists", lambda *a, **k: True)
        cached = _dummy_split(with_extra_attr=False)
        rebuilt = _dummy_split(with_extra_attr=True)
        calls = {"load_processed": 0, "load_adult": 0}

        monkeypatch.setattr(registry, "load_processed", lambda *a, **k: (calls.__setitem__("load_processed", calls["load_processed"] + 1), cached)[1])
        monkeypatch.setattr(registry, "load_adult", lambda **k: (calls.__setitem__("load_adult", calls["load_adult"] + 1), rebuilt)[1])

        ds = registry.load_dataset("adult", raw_dir=tmp_path / "raw", seed=1,
                                   dataset_cfg={"processed_dir": str(tmp_path / "processed"), "extra_attributes": ["race"]})
        assert calls["load_processed"] == 1
        assert calls["load_adult"] == 1
        assert ds is rebuilt

    def test_cache_reused_when_extra_attrs_present(self, monkeypatch, tmp_path):
        monkeypatch.setattr(registry, "processed_exists", lambda *a, **k: True)
        cached = _dummy_split(with_extra_attr=True)
        calls = {"load_adult": 0}
        monkeypatch.setattr(registry, "load_processed", lambda *a, **k: cached)
        monkeypatch.setattr(registry, "load_adult", lambda **k: (calls.__setitem__("load_adult", calls["load_adult"] + 1), _dummy_split(with_extra_attr=True))[1])

        ds = registry.load_dataset("adult", raw_dir=tmp_path / "raw", seed=1,
                                   dataset_cfg={"processed_dir": str(tmp_path / "processed"), "extra_attributes": ["race"]})
        assert calls["load_adult"] == 0
        assert ds is cached


# ====================================================================
# Dataset-specific loaders
# ====================================================================

class TestDiabetesPatientSplit:
    def _make_csv(self, tmp_path, rng, n_patients=400, max_enc=4):
        rows = []
        eid = 0
        for pid in range(n_patients):
            gender = "Male" if pid % 2 == 0 else "Female"
            for _ in range(int(rng.integers(1, max_enc + 1))):
                eid += 1
                rows.append({
                    "encounter_id": eid, "patient_nbr": 10_000 + pid,
                    "gender": gender, "race": "GroupA" if pid % 3 else "GroupB",
                    "age": "[50-60)", "time_in_hospital": int(rng.integers(1, 14)),
                    "num_medications": int(rng.integers(1, 40)),
                    "readmitted": rng.choice(["<30", ">30", "NO"]),
                })
        df = pd.DataFrame(rows)
        raw = tmp_path / "raw"
        (raw / "diabetes").mkdir(parents=True)
        df.to_csv(raw / "diabetes" / "diabetic_data.csv", index=False)
        return raw, df

    def test_no_patient_straddles_splits(self, tmp_path):
        raw, raw_df = self._make_csv(tmp_path, np.random.default_rng(4))
        from cft.datasets.diabetes import load_diabetes
        ds = load_diabetes(raw_dir=raw, seed=7)
        n_total = len(ds.X_train) + len(ds.X_val) + len(ds.X_test)
        assert n_total == len(raw_df)
        assert 0.55 <= len(ds.X_train) / n_total <= 0.72
        assert 0.10 <= len(ds.X_val) / n_total <= 0.22

    def test_patient_partition_is_disjoint(self, tmp_path):
        rows = []
        rng = np.random.default_rng(5)
        eid = 0
        for pid in range(300):
            for _ in range(int(rng.integers(1, 5))):
                eid += 1
                rows.append({
                    "encounter_id": eid, "patient_nbr": pid,
                    "gender": "Male" if pid % 2 else "Female",
                    "marker": pid,
                    "readmitted": rng.choice(["<30", ">30", "NO"]),
                })
        df = pd.DataFrame(rows)
        raw = tmp_path / "raw"
        (raw / "diabetes").mkdir(parents=True)
        df.to_csv(raw / "diabetes" / "diabetic_data.csv", index=False)
        from cft.datasets.diabetes import load_diabetes
        ds = load_diabetes(raw_dir=raw, seed=11)
        tr = set(ds.X_train["marker"].astype(int))
        va = set(ds.X_val["marker"].astype(int))
        te = set(ds.X_test["marker"].astype(int))
        assert tr.isdisjoint(va) and tr.isdisjoint(te) and va.isdisjoint(te)
        assert len(tr) + len(va) + len(te) == 300


class TestGermanCreditAgeGroup:
    def test_age_group_derivation(self, tmp_path):
        rng = np.random.default_rng(6)
        n = 300
        df = pd.DataFrame({
            "status": rng.choice(["a", "b"], n), "duration": rng.integers(4, 72, n),
            "amount": rng.integers(250, 20000, n),
            "personal_status_sex": rng.choice(["male : single", "female : divorced"], n),
            "age": rng.integers(19, 75, n), "credit_risk": rng.integers(0, 2, n),
        })
        raw = tmp_path / "raw"
        (raw / "german").mkdir(parents=True)
        df.to_csv(raw / "german" / "german_credit_data.csv", index=False)
        from cft.datasets.german_credit import load_german_credit
        ds = load_german_credit(raw_dir=raw, seed=3, sensitive_name="age_group")
        assert set(ds.A_train.astype(str).unique()) <= {">25", "<=25"}
        joined = pd.concat([
            pd.DataFrame({"age": ds.X_train["age"].to_numpy(), "A": ds.A_train.astype(str).to_numpy()}),
            pd.DataFrame({"age": ds.X_test["age"].to_numpy(), "A": ds.A_test.astype(str).to_numpy()}),
        ])
        assert ((joined["age"] > 25) == (joined["A"] == ">25")).all()


class TestMepsLoader:
    def test_missing_data_gives_actionable_error(self):
        pytest.importorskip("aif360")
        from cft.datasets.meps import load_meps
        with pytest.raises((RuntimeError, ImportError)) as ei:
            load_meps(raw_dir="/nonexistent")
        assert "custom" in str(ei.value).lower() or "aif360" in str(ei.value).lower()


class TestSupport2Loader:
    def test_local_csv(self, tmp_path):
        rng = np.random.default_rng(3)
        n = 900
        df = pd.DataFrame({
            "age": rng.uniform(18, 95, n), "sex": rng.choice(["male", "female"], n),
            "race": rng.choice(["white", "black"], n), "meanbp": rng.normal(80, 20, n),
            "hospdead": rng.integers(0, 2, n),
            "d.time": rng.integers(1, 2000, n), "totcst": rng.uniform(1e3, 9e4, n),
        })
        (tmp_path / "support2").mkdir()
        df.to_csv(tmp_path / "support2" / "support2.csv", index=False)
        from cft.datasets.support2 import load_support2
        ds = load_support2(raw_dir=tmp_path, seed=42, extra_attrs=["race"])
        assert ds.sensitive_name == "sex"
        assert "d.time" not in ds.feature_names and "totcst" not in ds.feature_names
        assert "race" in ds.feature_names
        assert set(ds.y_train.unique()) <= {0, 1}
