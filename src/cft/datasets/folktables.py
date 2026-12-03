from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple, Type, Union

import pandas as pd

from cft.datasets.base import DatasetSplit


def _load_folktables_task(
    task_cls: Type,
    *,
    raw_dir: Union[str, Path],
    sensitive_name: str,
    label_name: str,
    seed: int,
    year: int,
    horizon: str,
    state: str,
    extra_attrs: Optional[List[str]] = None,
) -> DatasetSplit:
    """Shared loader for Folktables tasks."""

    try:
        from folktables import ACSDataSource
    except Exception as e:  # pragma: no cover
        raise RuntimeError(
            "folktables is required. Install with: pip install -e '.[folktables]'"
        ) from e

    data_source = ACSDataSource(survey_year=str(year), horizon=horizon, survey="person")
    acs_data = data_source.get_data(states=[state], download=True)
    X, y, _ = task_cls.df_to_numpy(acs_data)

    feature_names = task_cls.features
    X_df = pd.DataFrame(X, columns=feature_names)
    y_s = pd.Series(y.astype(int), name=label_name)

    if sensitive_name not in X_df.columns:
        raise ValueError(f"Sensitive attribute {sensitive_name} not in Folktables features")

    A_s = X_df[sensitive_name].astype("category")
    X_base = X_df.drop(columns=[sensitive_name])

    df = X_base.copy()

    extra_attrs = extra_attrs or []
    if extra_attrs:
        acs_df = acs_data.reset_index(drop=True)
        for attr in extra_attrs:
            if attr == sensitive_name or attr in df.columns:
                continue
            if attr in acs_df.columns:
                df[attr] = pd.Series(acs_df[attr].to_numpy(), name=attr)
            elif attr in X_df.columns:
                df[attr] = pd.Series(X_df[attr].to_numpy(), name=attr)
            else:
                raise ValueError(
                    f"Extra attribute {attr} not found in Folktables dataset columns"
                )

    df[label_name] = y_s
    df[sensitive_name] = A_s
    df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)

    n = len(df)
    n_train = int(0.64 * n)
    n_val = int(0.16 * n)
    train_df = df.iloc[:n_train].reset_index(drop=True)
    val_df = df.iloc[n_train : n_train + n_val].reset_index(drop=True)
    test_df = df.iloc[n_train + n_val :].reset_index(drop=True)

    def to_split(d: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series, pd.Series]:
        A = d[sensitive_name].astype("category")
        y = d[label_name].astype(int)
        X = d.drop(columns=[label_name, sensitive_name])
        for attr in extra_attrs:
            if attr == sensitive_name or attr in X.columns:
                continue
            if attr not in d.columns:
                raise ValueError(f"Extra attribute {attr} not found in Folktables dataset")
            X[attr] = d[attr].values
        return X, y, A

    X_train, y_train, A_train = to_split(train_df)
    X_val, y_val, A_val = to_split(val_df)
    X_test, y_test, A_test = to_split(test_df)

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


def load_folktables_acs_income(
    *,
    raw_dir: Union[str, Path],
    sensitive_name: str = "SEX",
    label_name: str = "label",
    seed: int = 42,
    year: int = 2018,
    horizon: str = "1-Year",
    state: str = "CA",
    extra_attrs: Optional[List[str]] = None,
) -> DatasetSplit:
    try:
        from folktables import ACSIncome
    except Exception as e:  # pragma: no cover
        raise RuntimeError(
            "folktables is required for ACSIncome. Install with: pip install -e '.[folktables]'"
        ) from e

    return _load_folktables_task(
        ACSIncome,
        raw_dir=raw_dir,
        sensitive_name=sensitive_name,
        label_name=label_name,
        seed=seed,
        year=year,
        horizon=horizon,
        state=state,
        extra_attrs=extra_attrs,
    )


def load_folktables_acs_employment(
    *,
    raw_dir: Union[str, Path],
    sensitive_name: str = "SEX",
    label_name: str = "label",
    seed: int = 42,
    year: int = 2018,
    horizon: str = "1-Year",
    state: str = "CA",
    extra_attrs: Optional[List[str]] = None,
) -> DatasetSplit:
    try:
        from folktables import ACSEmployment
    except Exception as e:  # pragma: no cover
        raise RuntimeError(
            "folktables is required for ACSEmployment. Install with: pip install -e '.[folktables]'"
        ) from e

    return _load_folktables_task(
        ACSEmployment,
        raw_dir=raw_dir,
        sensitive_name=sensitive_name,
        label_name=label_name,
        seed=seed,
        year=year,
        horizon=horizon,
        state=state,
        extra_attrs=extra_attrs,
    )


def load_folktables_acs_health_insurance(
    *,
    raw_dir: Union[str, Path],
    sensitive_name: str = "SEX",
    label_name: str = "label",
    seed: int = 42,
    year: int = 2018,
    horizon: str = "1-Year",
    state: str = "CA",
    extra_attrs: Optional[List[str]] = None,
) -> DatasetSplit:
    try:
        from folktables import ACSHealthInsurance
    except Exception as e:  # pragma: no cover
        raise RuntimeError(
            "folktables is required for ACSHealthInsurance. Install with: pip install -e '.[folktables]'"
        ) from e

    return _load_folktables_task(
        ACSHealthInsurance,
        raw_dir=raw_dir,
        sensitive_name=sensitive_name,
        label_name=label_name,
        seed=seed,
        year=year,
        horizon=horizon,
        state=state,
        extra_attrs=extra_attrs,
    )
