from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Union, cast

from .adult import load_adult
from .compas import load_compas
from .custom_csv import load_custom_csv
from .diabetes import load_diabetes
from .heart_failure import load_heart_failure
from .meps import load_meps
from .support2 import load_support2
from .fairlearn import (
    load_fairlearn_bank_marketing,
    load_fairlearn_credit_card,
    load_fairlearn_diabetes_hospital,
)
from .folktables import (
    load_folktables_acs_health_insurance,
    load_folktables_acs_income,
    load_folktables_acs_employment,
)
from .german_credit import load_german_credit
from .processed import load_processed, processed_exists, write_processed
from .synthetic import Scenario, load_synthetic


FOLKTABLES_ALIASES = {
    "folktables": "folktables_acs_income",
    "folktables_acs_income": "folktables_acs_income",
    "acs_income": "folktables_acs_income",
    "folktables_acs_employment": "folktables_acs_employment",
    "acs_employment": "folktables_acs_employment",
    "folktables_acs_health_insurance": "folktables_acs_health_insurance",
    "acs_health_insurance": "folktables_acs_health_insurance",
}

DIABETES_ALIASES = {
    "diabetes": "diabetes_uci",
    "diabetes_uci": "diabetes_uci",
}

HEART_FAILURE_ALIASES = {
    "heart_failure": "heart_failure_clinical",
    "heart_failure_clinical": "heart_failure_clinical",
}

FAIRLEARN_ALIASES = {
    "bank_marketing": "fairlearn_bank_marketing",
    "fairlearn_bank_marketing": "fairlearn_bank_marketing",
    "credit_card": "fairlearn_credit_card",
    "fairlearn_credit_card": "fairlearn_credit_card",
    "diabetes_hospital": "fairlearn_diabetes_hospital",
    "fairlearn_diabetes_hospital": "fairlearn_diabetes_hospital",
}

SYNTHETIC_SCENARIOS = {
    "spurious",
    "causal",
    "proxy",
    "interaction",
    "balanced",
    "imbalanced",
    "structural_bias",
    "multiclass",
    "proxy_sweep",
    "clinical_rule_in",
    "clinical_rule_out",
    "clinical_screening",
    "clinical_confirmatory",
    "clinical_triage",
}


@dataclass(frozen=True)
class DatasetSpec:
    canonical: str
    loader_name: str
    default_sensitive: str
    default_label: str
    kwargs_builder: Optional[Callable[[Dict[str, Any], Union[str, Path], int, Any, Any], Dict[str, Any]]] = None


def _with_extra_attrs(
    dataset_cfg: Dict[str, Any],
    raw_dir: Union[str, Path],
    seed: int,
    sensitive: Any,
    label: Any,
) -> Dict[str, Any]:
    return {
        "raw_dir": raw_dir,
        "sensitive_name": str(sensitive),
        "label_name": str(label),
        "seed": seed,
        "extra_attrs": list(dataset_cfg.get("extra_attributes", [])),
    }


def _compas_kwargs(
    dataset_cfg: Dict[str, Any],
    raw_dir: Union[str, Path],
    seed: int,
    sensitive: Any,
    label: Any,
) -> Dict[str, Any]:
    kwargs = _with_extra_attrs(dataset_cfg, raw_dir, seed, sensitive, label)
    kwargs["apply_standard_filter"] = bool(dataset_cfg.get("apply_standard_filter", True))
    return kwargs


def _folktables_kwargs(
    dataset_cfg: Dict[str, Any],
    raw_dir: Union[str, Path],
    seed: int,
    sensitive: Any,
    label: Any,
) -> Dict[str, Any]:
    kwargs = _with_extra_attrs(dataset_cfg, raw_dir, seed, sensitive, label)
    kwargs["year"] = int(dataset_cfg.get("year", 2018))
    kwargs["horizon"] = str(dataset_cfg.get("horizon", "1-Year"))
    kwargs["state"] = str(dataset_cfg.get("state", "CA"))
    return kwargs


def _synthetic_kwargs(
    dataset_cfg: Dict[str, Any],
    _raw_dir: Union[str, Path],
    seed: int,
    sensitive: Any,
    label: Any,
) -> Dict[str, Any]:
    scenario_s = str(dataset_cfg.get("scenario", "spurious"))
    if scenario_s not in SYNTHETIC_SCENARIOS:
        raise ValueError(f"Unknown synthetic scenario: {scenario_s}")
    return {
        "sensitive_name": str(sensitive),
        "label_name": str(label),
        "seed": seed,
        "n": int(dataset_cfg.get("n", 5000)),
        "scenario": cast(Scenario, scenario_s),
        "proxy_strength": float(dataset_cfg.get("proxy_strength", 0.5)),
    }


def _meps_kwargs(
    dataset_cfg: Dict[str, Any],
    raw_dir: Union[str, Path],
    seed: int,
    sensitive: Any,
    label: Any,
) -> Dict[str, Any]:
    return {
        "raw_dir": raw_dir,
        "panel": str(dataset_cfg.get("panel", "19")),
        "workspace_source": bool(dataset_cfg.get("workspace_source", False)),
        "sensitive_name": str(sensitive),
        "label_name": str(label),
        "seed": seed,
        "extra_attrs": list(dataset_cfg.get("extra_attributes", [])),
    }


def _support2_kwargs(
    dataset_cfg: Dict[str, Any],
    raw_dir: Union[str, Path],
    seed: int,
    sensitive: Any,
    label: Any,
) -> Dict[str, Any]:
    return {
        "raw_dir": raw_dir,
        "sensitive_name": str(sensitive),
        "label_name": str(label),
        "seed": seed,
        "extra_attrs": list(dataset_cfg.get("extra_attributes", [])),
        "drop_cols": list(dataset_cfg.get("drop_columns", [])),
    }


def _custom_csv_kwargs(
    dataset_cfg: Dict[str, Any],
    _raw_dir: Union[str, Path],
    seed: int,
    sensitive: Any,
    label: Any,
) -> Dict[str, Any]:
    train_csv = dataset_cfg.get("train_csv") or dataset_cfg.get("csv")
    if not train_csv:
        raise ValueError(
            "custom dataset requires `train_csv` (and optional `test_csv`) in the "
            "dataset config. See docs/custom_datasets.md."
        )
    return {
        "train_csv": train_csv,
        "test_csv": dataset_cfg.get("test_csv"),
        "sensitive_name": str(sensitive),
        "label_name": str(label),
        "label_positive": dataset_cfg.get("label_positive"),
        "seed": seed,
        "extra_attrs": list(dataset_cfg.get("extra_attributes", [])),
        "drop_cols": list(dataset_cfg.get("drop_columns", [])),
        "train_frac": float(dataset_cfg.get("train_frac", 0.64)),
        "val_frac": float(dataset_cfg.get("val_frac", 0.16)),
        "val_frac_of_train": float(dataset_cfg.get("val_frac_of_train", 0.2)),
        "group_id": dataset_cfg.get("group_id"),
        "predictor_columns": dataset_cfg.get('predictor_columns'),
    }


DATASET_SPECS: Dict[str, DatasetSpec] = {
    "adult": DatasetSpec(
        canonical="adult",
        loader_name="load_adult",
        default_sensitive="sex",
        default_label="income",
        kwargs_builder=_with_extra_attrs,
    ),
    "compas": DatasetSpec(
        canonical="compas",
        loader_name="load_compas",
        default_sensitive="race",
        default_label="two_year_recid",
        kwargs_builder=_compas_kwargs,
    ),
    "folktables_acs_income": DatasetSpec(
        canonical="folktables_acs_income",
        loader_name="load_folktables_acs_income",
        default_sensitive="SEX",
        default_label="label",
        kwargs_builder=_folktables_kwargs,
    ),
    "folktables_acs_employment": DatasetSpec(
        canonical="folktables_acs_employment",
        loader_name="load_folktables_acs_employment",
        default_sensitive="SEX",
        default_label="label",
        kwargs_builder=_folktables_kwargs,
    ),
    "folktables_acs_health_insurance": DatasetSpec(
        canonical="folktables_acs_health_insurance",
        loader_name="load_folktables_acs_health_insurance",
        default_sensitive="SEX",
        default_label="label",
        kwargs_builder=_folktables_kwargs,
    ),
    "german_credit": DatasetSpec(
        canonical="german_credit",
        loader_name="load_german_credit",
        default_sensitive="personal_status_sex",
        default_label="credit_risk",
        kwargs_builder=_with_extra_attrs,
    ),
    "diabetes_uci": DatasetSpec(
        canonical="diabetes_uci",
        loader_name="load_diabetes",
        default_sensitive="gender",
        default_label="readmitted",
        kwargs_builder=_with_extra_attrs,
    ),
    "heart_failure_clinical": DatasetSpec(
        canonical="heart_failure_clinical",
        loader_name="load_heart_failure",
        default_sensitive="sex",
        default_label="DEATH_EVENT",
        kwargs_builder=_with_extra_attrs,
    ),
    "fairlearn_bank_marketing": DatasetSpec(
        canonical="fairlearn_bank_marketing",
        loader_name="load_fairlearn_bank_marketing",
        default_sensitive="age_group",
        default_label="y",
        kwargs_builder=_with_extra_attrs,
    ),
    "fairlearn_credit_card": DatasetSpec(
        canonical="fairlearn_credit_card",
        loader_name="load_fairlearn_credit_card",
        default_sensitive="x2",
        default_label="default",
        kwargs_builder=_with_extra_attrs,
    ),
    "fairlearn_diabetes_hospital": DatasetSpec(
        canonical="fairlearn_diabetes_hospital",
        loader_name="load_fairlearn_diabetes_hospital",
        default_sensitive="race",
        default_label="readmitted",
        kwargs_builder=_with_extra_attrs,
    ),
    "synthetic": DatasetSpec(
        canonical="synthetic",
        loader_name="load_synthetic",
        default_sensitive="A",
        default_label="y",
        kwargs_builder=_synthetic_kwargs,
    ),
    "meps": DatasetSpec(
        canonical="meps",
        loader_name="load_meps",
        default_sensitive="RACE",
        default_label="UTILIZATION",
        kwargs_builder=_meps_kwargs,
    ),
    "support2": DatasetSpec(
        canonical="support2",
        loader_name="load_support2",
        default_sensitive="sex",
        default_label="hospdead",
        kwargs_builder=_support2_kwargs,
    ),
    "custom": DatasetSpec(
        canonical="custom",
        loader_name="load_custom_csv",
        default_sensitive="A",
        default_label="y",
        kwargs_builder=_custom_csv_kwargs,
    ),
}


def _resolve_canonical(name: str) -> str:
    canonical = FOLKTABLES_ALIASES.get(name, name)
    canonical = DIABETES_ALIASES.get(canonical, canonical)
    canonical = HEART_FAILURE_ALIASES.get(canonical, canonical)
    canonical = FAIRLEARN_ALIASES.get(canonical, canonical)
    return canonical

def load_dataset(name: str, *, raw_dir: Union[str, Path], seed: int, dataset_cfg: Dict[str, Any]):
    name = name.lower()

    canonical = _resolve_canonical(name)
    if canonical == "fairlearn_diabetes_hospital":
        import warnings

        warnings.warn(
            "fairlearn_diabetes_hospital is DEPRECATED: it is the same underlying "
            "dataset as diabetes_uci (Strack et al. 2014, Diabetes 130-US "
            "Hospitals) with different preprocessing. Use diabetes_uci with "
            "sensitive_attr: race (and gender via extra_attributes) instead. "
            "Benchmarks including both double-count one distribution.",
            DeprecationWarning,
            stacklevel=2,
        )
    spec = DATASET_SPECS.get(canonical)

    processed_dir = dataset_cfg.get("processed_dir", "data/processed")
    sensitive = dataset_cfg.get("sensitive_attr")
    label = dataset_cfg.get("label")
    extra_attrs = dataset_cfg.get("extra_attributes", [])
    force_rebuild = bool(dataset_cfg.get("force_rebuild", False))
    if sensitive is None:
        sensitive = spec.default_sensitive if spec is not None else "A"
    if label is None:
        label = spec.default_label if spec is not None else "y"

    # Custom CSV datasets are keyed by user-supplied file paths, not by a
    # canonical name, so the shared processed-parquet cache (keyed on name
    # only) would collide across different CSVs or serve stale data. Always
    # load them fresh from the provided files.
    # Synthetic variants depend on scenario, seed, n and proxy_strength. The
    # shared name-only parquet cache cannot distinguish those requests.
    bypass_cache = canonical in {"custom", "synthetic"}

    if processed_exists(processed_dir, canonical) and not force_rebuild and not bypass_cache:
        # If processed data already exists, ensure it is compatible with the
        # current request (in particular, that any requested extra attributes
        # are present). If not, fall back to rebuilding from raw.
        ds_cached = load_processed(
            processed_dir,
            canonical,
            sensitive_name=str(sensitive),
            label_name=str(label),
        )
        missing_attrs = [
            attr
            for attr in extra_attrs
            if attr != sensitive and attr not in ds_cached.X_train.columns
        ]
        if not missing_attrs:
            return ds_cached

    if spec is None:
        raise ValueError(f"Unknown dataset: {name}")

    builder = spec.kwargs_builder or _with_extra_attrs
    loader = cast(Callable[..., Any], globals()[spec.loader_name])
    ds = loader(**builder(dataset_cfg, raw_dir, seed, sensitive, label))
    if not bypass_cache:
        write_processed(processed_dir, canonical, ds)
    return ds
