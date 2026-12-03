"""Shared helpers for building DatasetSplit objects from dataframes.

Factored out of the individual loaders so new datasets (MEPS, SUPPORT2,
user-provided CSVs) don't re-implement the split/encode/extra-attribute
logic. Two entry points:

- ``split_frame``: shuffle one dataframe into train/val/test (64/16/20 by
  default) and build a DatasetSplit.
- ``split_from_train_test``: honor a user-provided train/test partition,
  carving the validation split out of train, and build a DatasetSplit.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np
import pandas as pd

from cft.datasets.base import DatasetSplit


def _binarize_label(series: pd.Series, positive_label: Optional[str]) -> pd.Series:
    """Coerce a label column to 0/1.

    - If already numeric with values in {0,1}, cast to int.
    - If ``positive_label`` is given, 1 where the value equals it (string
      comparison), else 0.
    - Otherwise, if exactly two unique values, map the larger/"truthy" one
      to 1 deterministically (sorted order) and warn-free.
    """
    if positive_label is not None:
        return (series.astype(str) == str(positive_label)).astype(int)
    if pd.api.types.is_numeric_dtype(series):
        uniq = set(pd.unique(series.dropna()))
        if uniq <= {0, 1}:
            return series.astype(int)
        # numeric but not 0/1: threshold at the positive value if binary
        if len(uniq) == 2:
            hi = max(uniq)
            return (series == hi).astype(int)
    # non-numeric with two categories: map sorted-last to 1
    cats = sorted(str(v) for v in pd.unique(series.dropna()))
    if len(cats) != 2:
        raise ValueError(
            f"Label column has {len(cats)} unique values {cats[:5]}; "
            "specify `positive_label` (or `label_positive`) to binarize."
        )
    return (series.astype(str) == cats[-1]).astype(int)


def _to_split(
    d: pd.DataFrame,
    *,
    sensitive_name: str,
    label_name: str,
    positive_label: Optional[str],
    extra_attrs: List[str],
    drop_cols: List[str],
) -> Tuple[pd.DataFrame, pd.Series, pd.Series]:
    A = d[sensitive_name].astype(str).astype("category")
    y = _binarize_label(d[label_name], positive_label)
    to_drop = [c for c in ([label_name, sensitive_name, '__cft_tuning_group'] + list(drop_cols)) if c in d.columns]
    X = d.drop(columns=to_drop)
    if '__cft_tuning_group' in d:
        X.attrs['cft_group_ids'] = d['__cft_tuning_group'].astype(str).tolist()
        X.attrs['cft_group_name'] = 'DUID'
    for attr in extra_attrs:
        if attr == sensitive_name or attr in X.columns:
            continue
        if attr not in d.columns:
            raise ValueError(f"Extra attribute '{attr}' not found in data columns")
        X[attr] = d[attr].values
    return X, y, A


def _finalize(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    *,
    sensitive_name: str,
    label_name: str,
    positive_label: Optional[str],
    extra_attrs: List[str],
    drop_cols: List[str],
) -> DatasetSplit:
    for name, d in (("train", train_df), ("val", val_df), ("test", test_df)):
        for col in (sensitive_name, label_name):
            if col not in d.columns:
                raise ValueError(f"Column '{col}' missing from {name} split")

    X_train, y_train, A_train = _to_split(
        train_df, sensitive_name=sensitive_name, label_name=label_name,
        positive_label=positive_label, extra_attrs=extra_attrs, drop_cols=drop_cols,
    )
    X_val, y_val, A_val = _to_split(
        val_df, sensitive_name=sensitive_name, label_name=label_name,
        positive_label=positive_label, extra_attrs=extra_attrs, drop_cols=drop_cols,
    )
    X_test, y_test, A_test = _to_split(
        test_df, sensitive_name=sensitive_name, label_name=label_name,
        positive_label=positive_label, extra_attrs=extra_attrs, drop_cols=drop_cols,
    )

    # Align columns across splits (a category absent from one split, etc.).
    cols = list(X_train.columns)
    X_val = X_val.reindex(columns=cols)
    X_test = X_test.reindex(columns=cols)

    A_values = sorted(pd.unique(A_train.astype(str)).tolist())
    return DatasetSplit(
        X_train=X_train, y_train=y_train, A_train=A_train,
        X_val=X_val, y_val=y_val, A_val=A_val,
        X_test=X_test, y_test=y_test, A_test=A_test,
        feature_names=cols,
        sensitive_name=sensitive_name,
        label_name=label_name,
        A_values=A_values,
    )


def split_frame(
    df: pd.DataFrame,
    *,
    sensitive_name: str,
    label_name: str,
    seed: int = 42,
    positive_label: Optional[str] = None,
    extra_attrs: Optional[List[str]] = None,
    drop_cols: Optional[List[str]] = None,
    train_frac: float = 0.64,
    val_frac: float = 0.16,
) -> DatasetSplit:
    """Shuffle one dataframe into train/val/test and build a DatasetSplit."""
    extra_attrs = extra_attrs or []
    drop_cols = drop_cols or []
    df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    n = len(df)
    n_train = int(train_frac * n)
    n_val = int(val_frac * n)
    train_df = df.iloc[:n_train].reset_index(drop=True)
    val_df = df.iloc[n_train : n_train + n_val].reset_index(drop=True)
    test_df = df.iloc[n_train + n_val :].reset_index(drop=True)
    return _finalize(
        train_df, val_df, test_df,
        sensitive_name=sensitive_name, label_name=label_name,
        positive_label=positive_label, extra_attrs=extra_attrs, drop_cols=drop_cols,
    )


def split_from_train_test(
    train_full: pd.DataFrame,
    test_df: pd.DataFrame,
    *,
    sensitive_name: str,
    label_name: str,
    seed: int = 42,
    positive_label: Optional[str] = None,
    extra_attrs: Optional[List[str]] = None,
    drop_cols: Optional[List[str]] = None,
    val_frac_of_train: float = 0.2,
) -> DatasetSplit:
    """Build a DatasetSplit honoring a user-provided train/test partition.

    The validation split is carved from ``train_full`` (default 20%), so the
    user's test set is never touched during tuning. Columns are intersected
    across the two frames so mismatched auxiliary columns don't error.
    """
    extra_attrs = extra_attrs or []
    drop_cols = drop_cols or []

    common = [c for c in train_full.columns if c in set(test_df.columns)]
    missing_required = [c for c in (sensitive_name, label_name) if c not in common]
    if missing_required:
        raise ValueError(
            f"train and test must share columns {sensitive_name!r} and {label_name!r}; "
            f"missing from the shared set: {missing_required}"
        )
    train_full = train_full[common].copy()
    test_df = test_df[common].copy()

    train_full = train_full.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    n_val = int(val_frac_of_train * len(train_full))
    val_df = train_full.iloc[:n_val].reset_index(drop=True)
    train_df = train_full.iloc[n_val:].reset_index(drop=True)
    return _finalize(
        train_df, val_df, test_df,
        sensitive_name=sensitive_name, label_name=label_name,
        positive_label=positive_label, extra_attrs=extra_attrs, drop_cols=drop_cols,
    )
