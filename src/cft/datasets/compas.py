from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple, Union

import pandas as pd
import requests

from cft.datasets.base import DatasetSplit


COMPAS_URL = "https://raw.githubusercontent.com/propublica/compas-analysis/master/compas-scores-two-years.csv"


def _download(url: str, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    r = requests.get(url, timeout=60)
    r.raise_for_status()
    out_path.write_bytes(r.content)


def prepare_compas(raw_dir: Union[str, Path], *, apply_standard_filter: bool = True) -> pd.DataFrame:
    raw_dir = Path(raw_dir)
    path = raw_dir / "compas" / "compas-scores-two-years.csv"
    if not path.exists():
        _download(COMPAS_URL, path)
    df = pd.read_csv(path)

    if apply_standard_filter:
        # Standard ProPublica cohort filter used in many benchmarks.
        df = df[
            (df["days_b_screening_arrest"].between(-30, 30))
            & (df["is_recid"] != -1)
            & (df["c_charge_degree"] != "O")
            & (df["score_text"] != "N/A")
        ]

    # Binary label: two-year recidivism
    df["two_year_recid"] = df["two_year_recid"].astype(int)
    df["race"] = df["race"].astype(str)
    return df.reset_index(drop=True)


def load_compas(
    *,
    raw_dir: Union[str, Path],
    sensitive_name: str = "race",
    label_name: str = "two_year_recid",
    seed: int = 42,
    apply_standard_filter: bool = True,
    extra_attrs: Optional[List[str]] = None,
) -> DatasetSplit:
    df = prepare_compas(raw_dir, apply_standard_filter=apply_standard_filter)

    keep = [
        "age",
        "sex",
        "race",
        "juv_fel_count",
        "juv_misd_count",
        "juv_other_count",
        "priors_count",
        "c_charge_degree",
        "two_year_recid",
    ]
    df = df[keep].copy()
    df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)

    n = len(df)
    n_train = int(0.64 * n)
    n_val = int(0.16 * n)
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
                raise ValueError(f"Extra attribute {attr} not found in COMPAS dataset")
            X[attr] = d[attr].values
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
