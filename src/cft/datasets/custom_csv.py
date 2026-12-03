"""User-provided CSV dataset loader.

Lets you benchmark the full method suite against your own data without
writing any code -- just point a dataset config at a train/test CSV pair
(or a single CSV to be split automatically) and name the sensitive and
label columns. See docs/custom_datasets.md for the end-to-end recipe.

Config shape (in a benchmark or run config)::

    dataset:
      name: custom
      train_csv: /path/to/train.csv     # required
      test_csv:  /path/to/test.csv      # optional; if omitted, single-CSV
                                        # split is used (train_frac/val_frac)
      sensitive_attr: race              # required: a column name
      label: readmitted                 # required: a column name
      label_positive: "<30"             # optional: value mapped to y=1
                                        # (needed for non-0/1 labels)
      extra_attributes: [sex]           # optional: extra sensitive columns
                                        # kept as features for intersectional
      drop_columns: [patient_id]        # optional: identifier columns to drop
      val_frac_of_train: 0.2            # optional (train/test mode)
      train_frac: 0.64                  # optional (single-CSV mode)
      val_frac: 0.16                    # optional (single-CSV mode)
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Union

import pandas as pd

from cft.datasets._frame_split import split_frame, split_from_train_test
from cft.datasets.base import DatasetSplit


def _read_csv(path: Union[str, Path]) -> pd.DataFrame:
    p = Path(path).expanduser()
    if not p.exists():
        raise FileNotFoundError(f"custom dataset CSV not found: {p}")
    return pd.read_csv(p)


def load_custom_csv(
    *,
    train_csv: Union[str, Path],
    sensitive_name: str,
    label_name: str,
    test_csv: Optional[Union[str, Path]] = None,
    label_positive: Optional[str] = None,
    seed: int = 42,
    extra_attrs: Optional[List[str]] = None,
    drop_cols: Optional[List[str]] = None,
    train_frac: float = 0.64,
    val_frac: float = 0.16,
    val_frac_of_train: float = 0.2,
    group_id: Optional[str] = None,
    predictor_columns: Optional[List[str]] = None,
) -> DatasetSplit:
    """Load a user-provided CSV dataset.

    If ``test_csv`` is given, the user's train/test partition is honored and
    the validation split is carved from train (test is never used for
    tuning). Otherwise ``train_csv`` is split into train/val/test.
    """
    extra_attrs = extra_attrs or []
    drop_cols = drop_cols or []
    train_df = _read_csv(train_csv)
    if predictor_columns is not None:
        missing=set(predictor_columns)-set(train_df)
        if missing:raise ValueError('Declared predictors absent from custom CSV: '+', '.join(sorted(missing)))
        if label_name in predictor_columns or group_id in predictor_columns:raise ValueError('Outcome and group identifier cannot be predictors')
        retained=set(predictor_columns)|{label_name,sensitive_name,group_id}|set(extra_attrs)
        drop_cols=list(set(drop_cols)|(set(train_df)-retained))
    if group_id:
        from sklearn.model_selection import GroupShuffleSplit
        from cft.datasets._frame_split import _finalize
        if group_id not in train_df or train_df[group_id].isna().any():
            raise ValueError("Grouped custom input requires complete group identifiers")
        if test_csv is not None:
            test_df = _read_csv(test_csv)
            if group_id not in test_df or test_df[group_id].isna().any() or set(test_df[group_id]) & set(train_df[group_id]):
                raise ValueError("Train/test group identifiers overlap or are missing")
            development = train_df
        else:
            dev, test = next(GroupShuffleSplit(n_splits=1, test_size=1-train_frac-val_frac, random_state=seed).split(train_df, groups=train_df[group_id]))
            development, test_df = train_df.iloc[dev], train_df.iloc[test]
        a, b = next(GroupShuffleSplit(n_splits=1, test_size=val_frac_of_train if test_csv else val_frac/(train_frac+val_frac), random_state=seed).split(development, groups=development[group_id]))
        return _finalize(development.iloc[a], development.iloc[b], test_df, sensitive_name=sensitive_name,
                         label_name=label_name, positive_label=label_positive, extra_attrs=extra_attrs,
                         drop_cols=list(set(drop_cols + [group_id])))

    if test_csv is not None:
        test_df = _read_csv(test_csv)
        return split_from_train_test(
            train_df,
            test_df,
            sensitive_name=sensitive_name,
            label_name=label_name,
            seed=seed,
            positive_label=label_positive,
            extra_attrs=extra_attrs,
            drop_cols=drop_cols,
            val_frac_of_train=val_frac_of_train,
        )

    return split_frame(
        train_df,
        sensitive_name=sensitive_name,
        label_name=label_name,
        seed=seed,
        positive_label=label_positive,
        extra_attrs=extra_attrs,
        drop_cols=drop_cols,
        train_frac=train_frac,
        val_frac=val_frac,
    )
