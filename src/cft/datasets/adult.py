from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple, Union

import pandas as pd
import requests

from cft.datasets.base import DatasetSplit


UCI_ADULT_TRAIN_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.data"
UCI_ADULT_TEST_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.test"


def _download(url: str, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    r = requests.get(url, timeout=60)
    r.raise_for_status()
    out_path.write_bytes(r.content)


def prepare_adult(raw_dir: Union[str, Path]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    raw_dir = Path(raw_dir)
    train_path = raw_dir / "adult" / "adult.data"
    test_path = raw_dir / "adult" / "adult.test"
    if not train_path.exists():
        _download(UCI_ADULT_TRAIN_URL, train_path)
    if not test_path.exists():
        _download(UCI_ADULT_TEST_URL, test_path)

    cols = [
        "age",
        "workclass",
        "fnlwgt",
        "education",
        "education_num",
        "marital_status",
        "occupation",
        "relationship",
        "race",
        "sex",
        "capital_gain",
        "capital_loss",
        "hours_per_week",
        "native_country",
        "income",
    ]
    # If `names` is provided, pandas treats the file as headerless.
    train: pd.DataFrame = pd.read_csv(train_path, names=cols, skipinitialspace=True)
    test: pd.DataFrame = pd.read_csv(test_path, names=cols, skiprows=1, skipinitialspace=True)

    # Clean
    for df in (train, test):
        df.replace("?", pd.NA, inplace=True)
        df.dropna(inplace=True)
        df["income"] = df["income"].astype(str).str.replace(".", "", regex=False)
        df["income"] = (df["income"].str.strip() == ">50K").astype(int)
        df["sex"] = df["sex"].str.strip()
        df["race"] = df["race"].str.strip()
    return train.reset_index(drop=True), test.reset_index(drop=True)


def load_adult(
    *,
    raw_dir: Union[str, Path],
    sensitive_name: str = "sex",
    label_name: str = "income",
    seed: int = 42,
    extra_attrs: Optional[List[str]] = None,
) -> DatasetSplit:
    train, test = prepare_adult(raw_dir)
    df = pd.concat([train, test], ignore_index=True)
    df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)

    n = len(df)
    n_train = int(0.64 * n)
    n_val = int(0.16 * n)
    train_df = df.iloc[:n_train].reset_index(drop=True)
    val_df = df.iloc[n_train : n_train + n_val].reset_index(drop=True)
    test_df = df.iloc[n_train + n_val :].reset_index(drop=True)

    extra_attrs = extra_attrs or []

    def to_split(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series, pd.Series]:
        A = df[sensitive_name].astype("category")
        y = df[label_name].astype(int)
        X = df.drop(columns=[label_name, sensitive_name])
        for attr in extra_attrs:
            if attr == sensitive_name or attr in X.columns:
                continue
            if attr not in df.columns:
                raise ValueError(f"Extra attribute {attr} not found in Adult dataset")
            X[attr] = df[attr].values
        return X, y, A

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
