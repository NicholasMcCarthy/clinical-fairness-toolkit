from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import requests
import zipfile

from cft.datasets.base import DatasetSplit


UCI_DIABETES_ZIP_URL = (
    "https://archive.ics.uci.edu/static/public/296/diabetes+130-us+hospitals+for+years+1999-2008.zip"
)


def _download_zip(out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    resp = requests.get(UCI_DIABETES_ZIP_URL, timeout=120)
    resp.raise_for_status()
    content = resp.content
    if content.lstrip().startswith(b"<"):
        # Basic guard against HTML error pages being saved as ZIP.
        raise RuntimeError(
            "Diabetes UCI download returned HTML; please verify UCI_DIABETES_ZIP_URL."
        )
    out_path.write_bytes(content)


def _ensure_diabetic_csv(raw_dir: Union[str, Path]) -> Path:
    raw_dir = Path(raw_dir)
    data_dir = raw_dir / "diabetes"
    csv_path = data_dir / "diabetic_data.csv"
    if csv_path.exists():
        return csv_path

    zip_path = data_dir / "diabetes_uci.zip"
    if not zip_path.exists():
        _download_zip(zip_path)

    data_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        members = zf.namelist()
        target_name: Optional[str] = None
        for name in members:
            # The archive typically contains "diabetic_data.csv" at top level.
            if name.lower().endswith("diabetic_data.csv"):
                target_name = name
                break
        if target_name is None:
            raise RuntimeError("Could not find diabetic_data.csv in downloaded Diabetes UCI ZIP")
        zf.extract(target_name, path=data_dir)
        extracted_path = data_dir / target_name
        # If the file is inside a subdirectory, move/rename it.
        if extracted_path.name != "diabetic_data.csv":
            final_path = data_dir / "diabetic_data.csv"
            extracted_path.replace(final_path)
            csv_path = final_path
        else:
            csv_path = extracted_path

    return csv_path


def load_diabetes(
    *,
    raw_dir: Union[str, Path],
    sensitive_name: str = "gender",
    label_name: str = "readmitted",
    seed: int = 42,
    extra_attrs: Optional[List[str]] = None,
) -> DatasetSplit:
    """Load UCI Diabetes 130-US hospitals dataset.

    Prediction target: 30-day readmission. We binarize the original
    ``readmitted`` column so that ``y = 1`` if ``readmitted == "<30"`` and
    ``y = 0`` otherwise (``">30"`` or ``"NO"``).

    Sensitive attribute: gender ("Male" / "Female"). Encounters with
    other/unknown gender codes are dropped.

    Splitting is performed at the *patient* level (grouped by
    ``patient_nbr``): all encounters for a given patient are assigned to
    the same split. Splitting by encounter would leak information, since
    ~17% of patients have repeat encounters that would otherwise appear
    in both train and test (Strack et al., 2014).
    """

    csv_path = _ensure_diabetic_csv(raw_dir)
    df = pd.read_csv(csv_path)

    if label_name not in df.columns:
        raise ValueError(f"Label column {label_name} missing from Diabetes UCI data")
    if sensitive_name not in df.columns:
        raise ValueError(f"Sensitive column {sensitive_name} missing from Diabetes UCI data")

    # Basic cleaning: treat "?" as missing, then fill missing categorical
    # values with an explicit "Unknown" token so that downstream one-hot
    # encoding does not encounter mixed float/str categories.
    df.replace("?", pd.NA, inplace=True)
    obj_cols = df.select_dtypes(include="object").columns
    if len(obj_cols) > 0:
        df[obj_cols] = df[obj_cols].fillna("Unknown")

    # Keep encounters with well-defined binary gender only.
    df[sensitive_name] = df[sensitive_name].astype(str).str.strip()
    df = df[df[sensitive_name].isin(["Male", "Female"])]

    # Binarize readmission target: positive class is "<30".
    df[label_name] = df[label_name].astype(str).str.strip()
    df[label_name] = (df[label_name] == "<30").astype(int)

    # Patient-level (grouped) split: shuffle unique patients, then assign
    # whole patients to train/val/test so that repeat encounters of the
    # same patient never straddle a split boundary. Boundaries are chosen
    # on cumulative encounter counts so split *sizes* stay close to
    # 64/16/20 even though assignment is by patient.
    if "patient_nbr" in df.columns:
        rng = np.random.default_rng(seed)
        patients = df["patient_nbr"].to_numpy()
        unique_patients = pd.unique(patients)
        perm = rng.permutation(len(unique_patients))
        shuffled_patients = unique_patients[perm]

        enc_counts = df["patient_nbr"].value_counts()
        cum = enc_counts.loc[shuffled_patients].to_numpy().cumsum()
        n = len(df)
        n_train_target = int(0.64 * n)
        n_val_target = int(0.16 * n)
        train_cut = int(np.searchsorted(cum, n_train_target, side="left")) + 1
        val_cut = int(np.searchsorted(cum, n_train_target + n_val_target, side="left")) + 1
        val_cut = max(val_cut, train_cut + 1)

        train_patients = set(shuffled_patients[:train_cut])
        val_patients = set(shuffled_patients[train_cut:val_cut])

        membership = df["patient_nbr"].map(
            lambda pid: 0 if pid in train_patients else (1 if pid in val_patients else 2)
        )
        # Shuffle rows within each split for downstream determinism parity.
        df = df.assign(__split__=membership.values)
        df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
        train_df = df[df["__split__"] == 0].drop(columns=["__split__"]).reset_index(drop=True)
        val_df = df[df["__split__"] == 1].drop(columns=["__split__"]).reset_index(drop=True)
        test_df = df[df["__split__"] == 2].drop(columns=["__split__"]).reset_index(drop=True)
        tuning_groups = train_df['patient_nbr'].astype(str).tolist()
        for d in (train_df, val_df, test_df):
            for col in ["encounter_id", "patient_nbr"]:
                if col in d.columns:
                    d.drop(columns=[col], inplace=True)
    else:
        # Fallback: no patient identifier available; encounter-level split.
        for col in ["encounter_id"]:
            if col in df.columns:
                df = df.drop(columns=[col])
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
                raise ValueError(f"Extra attribute {attr} not found in Diabetes UCI data")
            X[attr] = d[attr].values
        return X, y, A

    X_train, y_train, A_train = to_split(train_df)
    X_val, y_val, A_val = to_split(val_df)
    X_test, y_test, A_test = to_split(test_df)
    if 'tuning_groups' in locals():
        X_train.attrs['cft_group_ids'] = tuning_groups
        X_train.attrs['cft_group_name'] = 'patient_nbr'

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
