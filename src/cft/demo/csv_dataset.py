from __future__ import annotations

import io
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from cft.datasets.base import DatasetSplit


@dataclass(frozen=True)
class SplitSummary:
    mode: str
    seed: int
    train_rows: int
    val_rows: int
    test_rows: int
    positive_label: str
    negative_label: str


def parse_csv_bytes(content: bytes) -> pd.DataFrame:
    if not content:
        raise ValueError("Uploaded CSV is empty")
    df = pd.read_csv(io.BytesIO(content))
    if df.empty:
        raise ValueError("CSV has no rows")
    return df


def infer_binary_labels(series: pd.Series) -> List[str]:
    values = sorted(str(v) for v in pd.unique(series.dropna()))
    if len(values) != 2:
        raise ValueError(f"Target must have exactly 2 unique values; found {len(values)}")
    return values


def _binarize_target(series: pd.Series, positive_label: str, *, expected_values: Optional[List[str]] = None) -> Tuple[pd.Series, str]:
    values = expected_values if expected_values is not None else infer_binary_labels(series)
    if positive_label not in values:
        raise ValueError(f"Positive label '{positive_label}' not found in target values {values}")
    y = (series.astype(str) == positive_label).astype(int)
    negative_label = values[0] if values[1] == positive_label else values[1]
    return y, negative_label


def _safe_split(df: pd.DataFrame, *, test_size: float, seed: int, target_for_stratify: pd.Series) -> Tuple[pd.DataFrame, pd.DataFrame]:
    if test_size <= 0.0:
        return df.copy(), df.iloc[0:0].copy()
    if test_size >= 1.0:
        return df.iloc[0:0].copy(), df.copy()
    try:
        return train_test_split(
            df,
            test_size=test_size,
            random_state=seed,
            stratify=target_for_stratify,
        )
    except ValueError:
        return train_test_split(
            df,
            test_size=test_size,
            random_state=seed,
            stratify=None,
        )


def _validate_columns(train_df: pd.DataFrame, validation_df: Optional[pd.DataFrame]) -> None:
    if validation_df is None:
        return
    train_cols = list(train_df.columns)
    val_cols = list(validation_df.columns)
    missing = sorted(set(train_cols) - set(val_cols))
    extra = sorted(set(val_cols) - set(train_cols))
    if missing or extra:
        raise ValueError(
            "Validation CSV columns must match training CSV columns. "
            f"Missing={missing}, Extra={extra}"
        )


def build_dataset_split_from_uploaded(
    train_df: pd.DataFrame,
    *,
    label_col: str,
    sensitive_col: str,
    positive_label: str,
    seed: int = 42,
    validation_df: Optional[pd.DataFrame] = None,
    train_fraction: float = 0.70,
    val_fraction: float = 0.15,
    test_fraction: float = 0.15,
    validation_to_val_fraction: float = 0.50,
) -> Tuple[DatasetSplit, SplitSummary]:
    if label_col == sensitive_col:
        raise ValueError("Target and sensitive attribute must be different columns")
    for name, df in (("train", train_df), ("validation", validation_df)):
        if df is None:
            continue
        if label_col not in df.columns:
            raise ValueError(f"{name} CSV missing target column '{label_col}'")
        if sensitive_col not in df.columns:
            raise ValueError(f"{name} CSV missing sensitive column '{sensitive_col}'")

    _validate_columns(train_df, validation_df)

    if validation_df is not None:
        mode = "uploaded_validation"
        train_part = train_df.reset_index(drop=True).copy()
        val_source = validation_df.reset_index(drop=True).copy()
        y_source = val_source[label_col].astype(str)
        val_part, test_part = _safe_split(
            val_source,
            test_size=float(1.0 - validation_to_val_fraction),
            seed=seed,
            target_for_stratify=y_source,
        )
    else:
        mode = "single_csv_random"
        total = float(train_fraction + val_fraction + test_fraction)
        if not np.isclose(total, 1.0, atol=1e-6):
            raise ValueError("train_fraction + val_fraction + test_fraction must equal 1.0")

        all_rows = train_df.reset_index(drop=True).copy()
        y_all = all_rows[label_col].astype(str)
        train_part, holdout = _safe_split(
            all_rows,
            test_size=float(1.0 - train_fraction),
            seed=seed,
            target_for_stratify=y_all,
        )
        holdout_ratio = val_fraction + test_fraction
        val_ratio_within_holdout = float(val_fraction / holdout_ratio)
        val_part, test_part = _safe_split(
            holdout,
            test_size=float(1.0 - val_ratio_within_holdout),
            seed=seed,
            target_for_stratify=holdout[label_col].astype(str),
        )

    target_values = infer_binary_labels(train_part[label_col].astype(str))

    def convert(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series, pd.Series]:
        work = df.reset_index(drop=True).copy()
        y, _ = _binarize_target(work[label_col], positive_label, expected_values=target_values)
        A = work[sensitive_col].astype("category")
        X = work.drop(columns=[label_col, sensitive_col])
        return X, y, A

    X_train, y_train, A_train = convert(train_part)
    X_val, y_val, A_val = convert(val_part)
    X_test, y_test, A_test = convert(test_part)

    _, negative_label = _binarize_target(train_part[label_col], positive_label, expected_values=target_values)
    ds = DatasetSplit(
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
        sensitive_name=sensitive_col,
        label_name=label_col,
        A_values=sorted(str(v) for v in pd.unique(A_train.astype(str))),
    )
    summary = SplitSummary(
        mode=mode,
        seed=int(seed),
        train_rows=int(len(X_train)),
        val_rows=int(len(X_val)),
        test_rows=int(len(X_test)),
        positive_label=str(positive_label),
        negative_label=str(negative_label),
    )
    return ds, summary


def split_validation_indices_for_scores(
    validation_df: pd.DataFrame,
    *,
    label_col: str,
    seed: int,
    validation_to_val_fraction: float,
) -> Tuple[np.ndarray, np.ndarray]:
    source = validation_df.reset_index(drop=True).copy()
    source["__row_id__"] = np.arange(len(source), dtype=int)
    y_source = source[label_col].astype(str)
    val_part, test_part = _safe_split(
        source,
        test_size=float(1.0 - validation_to_val_fraction),
        seed=seed,
        target_for_stratify=y_source,
    )
    val_ids = np.asarray(val_part["__row_id__"], dtype=int)
    test_ids = np.asarray(test_part["__row_id__"], dtype=int)
    return val_ids, test_ids


def frame_preview(df: pd.DataFrame, limit: int = 10) -> Dict[str, Any]:
    head = df.head(limit)
    return {
        "rows": int(len(df)),
        "columns": int(len(df.columns)),
        "column_names": list(df.columns),
        "sample": head,
    }
