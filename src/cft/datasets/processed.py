from __future__ import annotations

from pathlib import Path
from typing import Union

import pandas as pd

from cft.datasets.base import DatasetSplit


def processed_exists(processed_dir: Union[str, Path], dataset_name: str) -> bool:
    base = Path(processed_dir) / dataset_name
    return (base / "train.parquet").exists() and (base / "val.parquet").exists() and (base / "test.parquet").exists()


def load_processed(processed_dir: Union[str, Path], dataset_name: str, *, sensitive_name: str, label_name: str) -> DatasetSplit:
    base = Path(processed_dir) / dataset_name
    train = pd.read_parquet(base / "train.parquet")
    val = pd.read_parquet(base / "val.parquet")
    test = pd.read_parquet(base / "test.parquet")

    def to_split(df: pd.DataFrame):
        if sensitive_name not in df.columns:
            raise ValueError(f"Processed dataset missing sensitive column {sensitive_name}")
        if label_name not in df.columns:
            raise ValueError(f"Processed dataset missing label column {label_name}")
        A = df[sensitive_name].astype("category")
        y = df[label_name].astype(int)
        X = df.drop(columns=[sensitive_name, label_name])
        return X, y, A

    X_train, y_train, A_train = to_split(train)
    X_val, y_val, A_val = to_split(val)
    X_test, y_test, A_test = to_split(test)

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
        feature_names=list(X_train.columns),
        sensitive_name=sensitive_name,
        label_name=label_name,
        A_values=A_values,
    )


def write_processed(processed_dir: Union[str, Path], dataset_name: str, ds: DatasetSplit) -> None:
    base = Path(processed_dir) / dataset_name
    base.mkdir(parents=True, exist_ok=True)

    for split_name, X, y, A in (
        ("train", ds.X_train, ds.y_train, ds.A_train),
        ("val", ds.X_val, ds.y_val, ds.A_val),
        ("test", ds.X_test, ds.y_test, ds.A_test),
    ):
        df = X.copy()
        df[ds.label_name] = y
        df[ds.sensitive_name] = A
        df.to_parquet(base / f"{split_name}.parquet", index=False)
