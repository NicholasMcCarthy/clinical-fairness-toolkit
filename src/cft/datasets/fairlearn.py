from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Union

import numpy as np
import pandas as pd

from cft.datasets.base import DatasetSplit


def _fetch_fairlearn_dataset(fetch_fn, *, data_home: Path):
    try:
        return fetch_fn(as_frame=True, data_home=str(data_home), cache=True, return_X_y=False)
    except Exception as exc:  # pragma: no cover - optional dependency
        raise ImportError("fairlearn is required for fairlearn_* datasets") from exc


def _split_dataset(
    X: pd.DataFrame,
    y: pd.Series,
    sensitive_name: str,
    label_name: str,
    *,
    seed: int,
    extra_attrs: Optional[List[str]] = None,
) -> DatasetSplit:
    df = X.copy()
    df.replace("?", pd.NA, inplace=True)
    obj_cols = df.select_dtypes(include=["object", "string", "category"]).columns
    if len(obj_cols) > 0:
        df[obj_cols] = df[obj_cols].fillna("Unknown").astype(str)
    num_cols = df.select_dtypes(include=["number"]).columns
    for col in num_cols:
        if df[col].isna().any():
            df[col] = df[col].fillna(df[col].median())
    # Binarize target: some fairlearn datasets have labels in {1, 2} rather
    # than {0, 1}. Map the smaller value to 0 and the larger to 1.
    raw_y = y.to_numpy()
    unique_labels = np.unique(raw_y[~pd.isna(raw_y)])
    if len(unique_labels) == 2 and set(unique_labels) != {0, 1}:
        pos = max(unique_labels)
        raw_y = (raw_y == pos).astype(int)
    df["__label__"] = raw_y
    df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)

    n = len(df)
    n_train = int(0.64 * n)
    n_val = int(0.16 * n)
    train_df = df.iloc[:n_train].reset_index(drop=True)
    val_df = df.iloc[n_train : n_train + n_val].reset_index(drop=True)
    test_df = df.iloc[n_train + n_val :].reset_index(drop=True)

    extra_attrs = extra_attrs or []

    def to_split(d: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
        A = d[sensitive_name].astype("category")
        y_split = d["__label__"].astype(int)
        X_split = d.drop(columns=["__label__"])
        for attr in extra_attrs:
            if attr == sensitive_name or attr in X_split.columns:
                continue
            if attr not in d.columns:
                raise ValueError(f"Extra attribute {attr} not found in dataset")
            X_split[attr] = d[attr].values
        return X_split, y_split, A

    X_train, y_train, A_train = to_split(train_df)
    X_val, y_val, A_val = to_split(val_df)
    X_test, y_test, A_test = to_split(test_df)

    feature_names = list(X_train.columns)
    A_values = sorted(pd.unique(A_train).tolist())

    return DatasetSplit(
        X_train=X_train,
        y_train=y_train,
        A_train=A_train,
        X_val=X_val,
        y_val=y_val,
        A_val=A_val,
        X_test=X_test,
        y_test=y_test,
        A_test=A_test,
        feature_names=feature_names,
        sensitive_name=sensitive_name,
        label_name=label_name,
        A_values=A_values,
    )


def load_fairlearn_bank_marketing(
    *,
    raw_dir: Union[str, Path],
    sensitive_name: str = "age_group",
    label_name: str = "y",
    seed: int = 42,
    extra_attrs: Optional[List[str]] = None,
) -> DatasetSplit:
    from fairlearn.datasets import fetch_bank_marketing

    data_home = Path(raw_dir) / "fairlearn"
    bunch = _fetch_fairlearn_dataset(fetch_bank_marketing, data_home=data_home)
    X = bunch.data.copy()
    target = bunch.target
    if isinstance(target, pd.DataFrame):
        target = target.iloc[:, 0]
    y = pd.Series(target, name=label_name)

    if sensitive_name == "age_group":
        # V1 is the anonymized age column in fairlearn's bank marketing dataset.
        age_col = "age" if "age" in X.columns else ("V1" if "V1" in X.columns else None)
        if age_col is None:
            raise ValueError("age_group requested but neither 'age' nor 'V1' column found in bank marketing data")
        bins = [0, 25, 45, 65, 120]
        labels = ["<25", "25-44", "45-64", "65+"]
        X["age_group"] = pd.cut(X[age_col].astype(float), bins=bins, labels=labels, right=False)
    if sensitive_name not in X.columns:
        raise ValueError(f"Sensitive column {sensitive_name} missing from bank marketing data")

    return _split_dataset(X, y, sensitive_name, label_name, seed=seed, extra_attrs=extra_attrs)


def load_fairlearn_credit_card(
    *,
    raw_dir: Union[str, Path],
    sensitive_name: str = "x2",
    label_name: str = "default",
    seed: int = 42,
    extra_attrs: Optional[List[str]] = None,
) -> DatasetSplit:
    from fairlearn.datasets import fetch_credit_card

    data_home = Path(raw_dir) / "fairlearn"
    bunch = _fetch_fairlearn_dataset(fetch_credit_card, data_home=data_home)
    X = bunch.data.copy()
    target = bunch.target
    if isinstance(target, pd.DataFrame):
        target = target.iloc[:, 0]
    y = pd.Series(target, name=label_name)

    if sensitive_name not in X.columns:
        raise ValueError(f"Sensitive column {sensitive_name} missing from credit card data")

    return _split_dataset(X, y, sensitive_name, label_name, seed=seed, extra_attrs=extra_attrs)


def load_fairlearn_diabetes_hospital(
    *,
    raw_dir: Union[str, Path],
    sensitive_name: str = "race",
    label_name: str = "readmitted",
    seed: int = 42,
    extra_attrs: Optional[List[str]] = None,
) -> DatasetSplit:
    from fairlearn.datasets import fetch_diabetes_hospital

    data_home = Path(raw_dir) / "fairlearn"
    bunch = _fetch_fairlearn_dataset(fetch_diabetes_hospital, data_home=data_home)
    X = bunch.data.copy()
    target = bunch.target
    if isinstance(target, pd.DataFrame):
        target = target.iloc[:, 0]
    y = pd.Series(target, name=label_name)

    if sensitive_name not in X.columns:
        raise ValueError(f"Sensitive column {sensitive_name} missing from diabetes hospital data")

    return _split_dataset(X, y, sensitive_name, label_name, seed=seed, extra_attrs=extra_attrs)
