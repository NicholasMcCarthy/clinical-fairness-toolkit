from __future__ import annotations

from dataclasses import dataclass

from typing import Any, List

import pandas as pd


@dataclass(frozen=True)
class DatasetSplit:
    X_train: pd.DataFrame
    y_train: pd.Series
    A_train: pd.Series

    X_val: pd.DataFrame
    y_val: pd.Series
    A_val: pd.Series

    X_test: pd.DataFrame
    y_test: pd.Series
    A_test: pd.Series

    feature_names: List[str]
    sensitive_name: str
    label_name: str
    A_values: List[Any]
