from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

import pandas as pd


@dataclass
class ValidationReport:
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    infos: List[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return len(self.errors) == 0


def validate_artifacts(
    train_df: Optional[pd.DataFrame],
    validation_df: Optional[pd.DataFrame] = None,
    *,
    model: Any = None,
    model_outputs_df: Optional[pd.DataFrame] = None,
) -> ValidationReport:
    report = ValidationReport()
    report.infos.append(f"Artifact status: training_data={'yes' if train_df is not None else 'no'}")
    report.infos.append(f"Artifact status: validation_data={'yes' if validation_df is not None else 'no'}")
    report.infos.append(f"Artifact status: model={'yes' if model is not None else 'no'}")
    report.infos.append(f"Artifact status: model_outputs={'yes' if model_outputs_df is not None else 'no'}")

    if model is not None and model_outputs_df is not None:
        report.warnings.append("Both model and model outputs were uploaded; choose one inference source in the model panel")

    if train_df is None:
        report.errors.append("Training CSV is required")
        return report

    if train_df.empty:
        report.errors.append("Training CSV has no rows")
        return report

    if len(train_df.columns) < 3:
        report.errors.append("Training CSV must include at least 3 columns (features + target + sensitive attribute)")

    if train_df.columns.duplicated().any():
        report.errors.append("Training CSV has duplicate column names")

    if len(train_df) < 100:
        report.warnings.append("Training CSV has fewer than 100 rows; metrics may be unstable")

    missing_share = float(train_df.isna().mean().mean())
    if missing_share > 0.30:
        report.warnings.append("Training CSV has high missingness (>30% cells missing)")

    constant_cols = [c for c in train_df.columns if train_df[c].nunique(dropna=True) <= 1]
    if constant_cols:
        report.warnings.append(f"Constant columns detected: {constant_cols[:8]}")

    if validation_df is not None:
        if validation_df.empty:
            report.errors.append("Validation CSV has no rows")
        if validation_df.columns.duplicated().any():
            report.errors.append("Validation CSV has duplicate column names")

        train_cols = set(train_df.columns)
        val_cols = set(validation_df.columns)
        missing_cols = sorted(train_cols - val_cols)
        extra_cols = sorted(val_cols - train_cols)
        if missing_cols or extra_cols:
            report.errors.append(
                "Validation CSV schema mismatch. "
                f"Missing columns: {missing_cols}; extra columns: {extra_cols}"
            )

    if model_outputs_df is not None:
        score_columns = [c for c in model_outputs_df.columns if str(c).lower() in {"score", "p", "prob", "probability", "prediction_score"}]
        if not score_columns:
            report.errors.append("Model outputs CSV must include one score column (score, p, prob, probability, or prediction_score)")
        if validation_df is None:
            report.errors.append("Model outputs upload requires a validation CSV to align scores")
        elif len(model_outputs_df) != len(validation_df):
            report.errors.append(
                f"Model outputs rows ({len(model_outputs_df)}) must match validation CSV rows ({len(validation_df)})"
            )
        else:
            report.infos.append(f"Model outputs rows: {len(model_outputs_df)}")

    if model is not None:
        compatibility = validate_model_compatibility(model, [c for c in train_df.columns])
        report.errors.extend(compatibility["errors"])
        report.warnings.extend(compatibility["warnings"])
        report.infos.extend(compatibility["infos"])

    report.infos.append(f"Training rows: {len(train_df)}")
    report.infos.append(f"Training columns: {len(train_df.columns)}")
    if validation_df is not None:
        report.infos.append(f"Validation rows: {len(validation_df)}")
    return report


def validate_target_and_sensitive(df: pd.DataFrame, *, target_col: str, sensitive_col: str) -> ValidationReport:
    report = ValidationReport()
    if target_col not in df.columns:
        report.errors.append(f"Target column '{target_col}' not found")
        return report
    if sensitive_col not in df.columns:
        report.errors.append(f"Sensitive column '{sensitive_col}' not found")
        return report
    if target_col == sensitive_col:
        report.errors.append("Target and sensitive columns must be different")

    target_values = pd.unique(df[target_col].dropna())
    if len(target_values) != 2:
        report.errors.append(f"Target must be binary; found {len(target_values)} unique values")

    sensitive_values = pd.unique(df[sensitive_col].dropna())
    if len(sensitive_values) < 2:
        report.errors.append("Sensitive attribute must have at least two groups")
    elif len(sensitive_values) > 12:
        report.warnings.append("Sensitive attribute has many groups; fairness metrics may be noisy")

    group_counts = df[sensitive_col].value_counts(dropna=False)
    if not group_counts.empty and int(group_counts.min()) < 10:
        report.warnings.append("At least one sensitive group has <10 samples")

    return report


def validate_model_compatibility(model: Any, columns: Sequence[str]) -> Dict[str, List[str]]:
    errors: List[str] = []
    warnings: List[str] = []
    infos: List[str] = []

    if not hasattr(model, "predict_proba"):
        errors.append("Uploaded model does not implement predict_proba")
        return {"errors": errors, "warnings": warnings, "infos": infos}

    model_type = f"{type(model).__module__}.{type(model).__name__}"
    infos.append(f"Model type: {model_type}")

    if hasattr(model, "n_features_in_"):
        n_features = int(getattr(model, "n_features_in_"))
        infos.append(f"Model expects {n_features} input features")
        if n_features not in (len(columns), len(columns) - 1, len(columns) - 2):
            warnings.append(
                "Model feature count does not match raw CSV columns. "
                "If the model is not a full preprocessing pipeline, predictions may fail."
            )

    feature_names = getattr(model, "feature_names_in_", None)
    if feature_names is not None:
        model_cols = set(str(c) for c in feature_names)
        data_cols = set(str(c) for c in columns)
        missing = sorted(model_cols - data_cols)
        if missing:
            errors.append(f"CSV is missing model-required columns: {missing[:15]}")

    return {"errors": errors, "warnings": warnings, "infos": infos}
