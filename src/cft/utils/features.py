from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


@dataclass(frozen=True)
class FeatureBundle:
    transformer: ColumnTransformer
    numeric_cols: List[str]
    categorical_cols: List[str]


def infer_column_types(X: pd.DataFrame) -> Tuple[List[str], List[str]]:
    numeric_cols: List[str] = []
    categorical_cols: List[str] = []
    for c in X.columns:
        if pd.api.types.is_numeric_dtype(X[c]):
            numeric_cols.append(c)
        else:
            categorical_cols.append(c)
    return numeric_cols, categorical_cols


def build_preprocessor(X_train: pd.DataFrame, *, categorical_extra: Iterable[str] = ()) -> FeatureBundle:
    numeric_cols, categorical_cols = infer_column_types(X_train)
    for c in categorical_extra:
        if c not in categorical_cols:
            categorical_cols.append(c)

    num_pipe = Pipeline(
        steps=[
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler(with_mean=True, with_std=True)),
        ]
    )
    # Handle API change: sklearn>=1.2 uses `sparse_output` instead of `sparse`.
    ohe_kwargs = {"handle_unknown": "ignore"}
    if "sparse_output" in OneHotEncoder.__init__.__code__.co_varnames:
        ohe_kwargs["sparse_output"] = False
    else:  # pragma: no cover -- older sklearn
        ohe_kwargs["sparse"] = False
    cat_pipe = Pipeline(
        steps=[
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(**ohe_kwargs)),
        ]
    )

    transformer = ColumnTransformer(
        transformers=[
            ("num", num_pipe, numeric_cols),
            ("cat", cat_pipe, categorical_cols),
        ],
        remainder="drop",
    )

    return FeatureBundle(transformer=transformer, numeric_cols=numeric_cols, categorical_cols=categorical_cols)


def make_model_frame(X_base: pd.DataFrame, A: pd.Series, *, sensitive_name: str, include_sensitive: bool) -> pd.DataFrame:
    if not include_sensitive:
        return X_base
    X = X_base.copy()
    X[sensitive_name] = A.astype("category")
    return X


def transform(bundle: FeatureBundle, X: pd.DataFrame) -> np.ndarray:
    out = bundle.transformer.transform(X)
    # Ensure dense array.
    return np.asarray(out)
