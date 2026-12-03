from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import requests

from cft.datasets.base import DatasetSplit


GERMAN_CSV_URL = "https://raw.githubusercontent.com/selva86/datasets/refs/heads/master/GermanCredit.csv"

def _download_csv(out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    resp = requests.get(GERMAN_CSV_URL, timeout=60)
    resp.raise_for_status()
    content = resp.content
    if content.lstrip().startswith(b"<"):
        raise RuntimeError(
            "German credit download returned HTML; please verify GERMAN_CSV_URL."
        )
    out_path.write_bytes(content)


def load_german_credit(
    *,
    raw_dir: Union[str, Path],
    sensitive_name: str = "personal_status_sex",
    label_name: str = "credit_risk",
    seed: int = 42,
    extra_attrs: Optional[List[str]] = None,
) -> DatasetSplit:
    """Load German Credit dataset (cleaned CSV variant).

    Sensitive attribute notes:

    - ``personal_status_sex`` (historical default) conflates sex with
      marital status; it is documented that individual sex is NOT
      recoverable from this field in the released data. Fairness results
      computed on it should not be described as "sex" disparities.
    - ``age_group`` (recommended) binarizes age at 25 following
      Kamiran & Calders (2009), the standard fairness treatment of this
      dataset. Pass ``sensitive_name="age_group"`` to use it.
    """

    raw_dir = Path(raw_dir)
    csv_path = raw_dir / "german" / "german_credit_data.csv"
    if not csv_path.exists():
        _download_csv(csv_path)

    df = pd.read_csv(csv_path)
    unnamed_cols = [c for c in df.columns if str(c).startswith("Unnamed") or str(c).strip() == ""]
    if unnamed_cols:
        df = df.drop(columns=unnamed_cols)

    if label_name not in df.columns:
        raise ValueError(f"Label column {label_name} missing from German credit data")

    if sensitive_name == "age_group":
        if "age" not in df.columns:
            raise ValueError("age_group requested but 'age' column not present in German credit data")
        df["age_group"] = np.where(df["age"].astype(float) > 25.0, ">25", "<=25")

    if df[label_name].dtype == object:
        mapping = {"good": 1, "bad": 0}
        df[label_name] = df[label_name].astype(str).str.lower().map(mapping)
    df[label_name] = df[label_name].astype(int)

    if sensitive_name not in df.columns:
        raise ValueError(f"Sensitive column {sensitive_name} missing from German credit data")

    df[sensitive_name] = df[sensitive_name].astype("category")

    df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)

    n = len(df)
    n_train = int(0.7 * n)
    n_val = int(0.15 * n)
    train_df = df.iloc[:n_train].reset_index(drop=True)
    val_df = df.iloc[n_train : n_train + n_val].reset_index(drop=True)
    test_df = df.iloc[n_train + n_val :].reset_index(drop=True)

    extra_attrs = extra_attrs or []

    def to_split(d: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series, pd.Series]:
        A = d[sensitive_name].astype("category")
        y = d[label_name].astype(int)
        X = d.drop(columns=[label_name, sensitive_name])
        for attr in extra_attrs:
            if attr == sensitive_name or attr in X.columns:
                continue
            if attr not in d.columns:
                raise ValueError(f"Extra attribute {attr} not found in German credit data")
            X[attr] = d[attr].values
        return X, y, A

    X_train, y_train, A_train = to_split(train_df)
    X_val, y_val, A_val = to_split(val_df)
    X_test, y_test, A_test = to_split(test_df)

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
        A_values=sorted(pd.unique(A_train).tolist()),
    )
