from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple, Union

import pandas as pd
import requests
import zipfile

from cft.datasets.base import DatasetSplit


UCI_HEART_FAILURE_ZIP_URL = (
    "https://archive.ics.uci.edu/static/public/519/heart+failure+clinical+records.zip"
)


def _download_zip(out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    resp = requests.get(UCI_HEART_FAILURE_ZIP_URL, timeout=120)
    resp.raise_for_status()
    content = resp.content
    if content.lstrip().startswith(b"<"):
        # Guard against HTML error pages being saved as ZIP.
        raise RuntimeError(
            "Heart failure UCI download returned HTML; please verify UCI_HEART_FAILURE_ZIP_URL."
        )
    out_path.write_bytes(content)


def _ensure_heart_failure_csv(raw_dir: Union[str, Path]) -> Path:
    raw_dir = Path(raw_dir)
    data_dir = raw_dir / "heart_failure"
    csv_path = data_dir / "heart_failure_clinical_records_dataset.csv"
    if csv_path.exists():
        return csv_path

    zip_path = data_dir / "heart_failure_uci.zip"
    if not zip_path.exists():
        _download_zip(zip_path)

    data_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        members = zf.namelist()
        target_name: Optional[str] = None
        for name in members:
            if name.lower().endswith("heart_failure_clinical_records_dataset.csv"):
                target_name = name
                break
        if target_name is None:
            raise RuntimeError(
                "Could not find heart_failure_clinical_records_dataset.csv in downloaded Heart Failure UCI ZIP"
            )
        zf.extract(target_name, path=data_dir)
        extracted_path = data_dir / target_name
        if extracted_path.name != "heart_failure_clinical_records_dataset.csv":
            final_path = data_dir / "heart_failure_clinical_records_dataset.csv"
            extracted_path.replace(final_path)
            csv_path = final_path
        else:
            csv_path = extracted_path

    return csv_path


def load_heart_failure(
    *,
    raw_dir: Union[str, Path],
    sensitive_name: str = "sex",
    label_name: str = "DEATH_EVENT",
    seed: int = 42,
    extra_attrs: Optional[List[str]] = None,
) -> DatasetSplit:
    """Load UCI Heart Failure clinical records dataset.

    Prediction target: all-cause mortality during follow-up, given by
    ``DEATH_EVENT`` (1 = death, 0 = survival).

    Sensitive attribute: sex (0/1 in the original data, encoded here as a
    categorical group variable). Each row corresponds to a distinct
    patient; we treat all records as independent samples.
    """

    csv_path = _ensure_heart_failure_csv(raw_dir)
    df = pd.read_csv(csv_path)
    # Follow-up duration is known after baseline and must not predict death.
    # Historical processed caches must be rebuilt for this corrected contract.
    df = df.drop(columns=["time"], errors="ignore")

    if label_name not in df.columns:
        raise ValueError(f"Label column {label_name} missing from Heart Failure data")
    if sensitive_name not in df.columns:
        raise ValueError(f"Sensitive column {sensitive_name} missing from Heart Failure data")

    # Ensure numeric target 0/1.
    df[label_name] = df[label_name].astype(int)

    # Sensitive attribute as categorical (0/1 codes in original file).
    df[sensitive_name] = df[sensitive_name].astype(int)

    # No ID columns to drop in the standard UCI version; keep all features.

    # Shuffle deterministically and split.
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
                raise ValueError(f"Extra attribute {attr} not found in Heart Failure data")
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
