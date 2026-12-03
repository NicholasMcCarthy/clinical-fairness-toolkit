from __future__ import annotations

import json
import hashlib
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import streamlit as st

from cft.demo.anonymize import AnonymizeConfig, apply_anonymization
from cft.demo.catalog import (
    ALL_UI_METHODS,
    METRIC_GROUPS,
    method_description,
    method_param_hints,
    method_reference,
    metric_description,
    metric_direction,
    metric_group_color,
    metrics_for_view,
)
from cft.demo.csv_dataset import (
    SplitSummary,
    build_dataset_split_from_uploaded,
    frame_preview,
    infer_binary_labels,
    parse_csv_bytes,
    split_validation_indices_for_scores,
)
from cft.demo.engine import (
    ALL_METHODS,
    DEFAULT_METHODS,
    DemoMethodResult,
    build_uploaded_model_bundle,
    evaluate_method_on_split,
    evaluate_methods_from_scores,
    metrics_table,
    train_demo_model_bundle,
)
from cft.demo.model_upload import UploadedModel, describe_model, load_uploaded_model_bytes
from cft.demo.radar import create_radar_figure, create_tradeoff_figure
from cft.demo.report import ReportBundle, build_report_bundle, write_report_outputs
from cft.demo.state import PANELS, panel_statuses, status_icon
from cft.demo.validation import ValidationReport, validate_artifacts, validate_target_and_sensitive
from cft.datasets.base import DatasetSplit
from cft.datasets.registry import load_dataset
from cft.datasets.synthetic import CLINICAL_SCENARIO_OBJECTIVES
from cft.models.tabular import select_threshold
from cft.utils.io import ensure_dir, write_json, write_parquet


KNOWN_SCORE_COLUMNS = ["score", "p", "prob", "probability", "prediction_score"]
PREDEFINED_DATASETS = [
    "adult",
    "compas",
    "german_credit",
    "folktables_acs_income",
    "folktables_acs_employment",
    "folktables_acs_health_insurance",
    "diabetes_uci",
    "heart_failure_clinical",
    "synthetic",
]


DEFAULT_STATE: Dict[str, Any] = {
    "session_id": "",
    "upload_done": False,
    "validate_done": False,
    "triage_done": False,
    "model_done": False,
    "baseline_done": False,
    "methods_done": False,
    "radar_done": False,
    "report_done": False,
    "train_df": None,
    "validation_df": None,
    "model_outputs_df": None,
    "anonymization_logs": [],
    "uploaded_model": None,
    "validation_report": None,
    "triage_config": None,
    "dataset_split": None,
    "split_summary": None,
    "model_bundle": None,
    "model_source_mode": None,
    "score_inputs": None,
    "baseline_result": None,
    "method_results": None,
    "method_errors": {},
    "comparison_df": None,
    "report_bundle": None,
    "dataset_label": "",
    "data_description": "",
    "outcome_description": "",
    "upload_error": "",
    "preloaded_ds": None,
    "preloaded_dataset_name": None,
    "upload_mode": "upload_csv",
}


def _init_state() -> None:
    for key, value in DEFAULT_STATE.items():
        if key not in st.session_state:
            st.session_state[key] = value
    if not st.session_state["session_id"]:
        st.session_state["session_id"] = uuid.uuid4().hex[:10]


def _reset_after(stage: str) -> None:
    if stage == "upload":
        keys = [
            "validate_done",
            "triage_done",
            "model_done",
            "baseline_done",
            "methods_done",
            "radar_done",
            "report_done",
            "validation_report",
            "triage_config",
            "dataset_split",
            "split_summary",
            "model_bundle",
            "model_source_mode",
            "score_inputs",
            "baseline_result",
            "method_results",
            "method_errors",
            "comparison_df",
            "report_bundle",
        ]
    elif stage == "triage":
        keys = [
            "model_done",
            "baseline_done",
            "methods_done",
            "radar_done",
            "report_done",
            "dataset_split",
            "split_summary",
            "model_bundle",
            "model_source_mode",
            "score_inputs",
            "baseline_result",
            "method_results",
            "method_errors",
            "comparison_df",
            "report_bundle",
        ]
    elif stage == "model":
        keys = [
            "baseline_done",
            "methods_done",
            "radar_done",
            "report_done",
            "baseline_result",
            "method_results",
            "method_errors",
            "comparison_df",
            "report_bundle",
        ]
    else:
        keys = []

    for key in keys:
        if isinstance(DEFAULT_STATE.get(key), bool):
            st.session_state[key] = False
        elif isinstance(DEFAULT_STATE.get(key), dict):
            st.session_state[key] = {}
        elif isinstance(DEFAULT_STATE.get(key), list):
            st.session_state[key] = []
        else:
            st.session_state[key] = None


def _inject_css() -> None:
    st.markdown(
        """
<style>
.stMarkdown table { font-size: 12px; }
.stMarkdown th, .stMarkdown td { padding: 4px 6px; }
.metric-legend { display: inline-block; padding: 2px 8px; border-radius: 8px; margin-right: 6px; font-size: 12px; }
.metric-clinical { background: #eaf4ff; }
.metric-fairness { background: #ecf9ef; }
.metric-ml { background: #f3ecff; }
</style>
        """,
        unsafe_allow_html=True,
    )


def _split_to_frame(X: pd.DataFrame, y: pd.Series, A: pd.Series, *, label_name: str, sensitive_name: str) -> pd.DataFrame:
    out = X.copy()
    out[label_name] = y.to_numpy(dtype=int)
    out[sensitive_name] = A.astype(str).to_numpy()
    return out


def _build_frames_from_ds(ds: DatasetSplit) -> Tuple[pd.DataFrame, pd.DataFrame]:
    train_df = _split_to_frame(ds.X_train, ds.y_train, ds.A_train, label_name=ds.label_name, sensitive_name=ds.sensitive_name)
    val_df = _split_to_frame(ds.X_val, ds.y_val, ds.A_val, label_name=ds.label_name, sensitive_name=ds.sensitive_name)
    test_df = _split_to_frame(ds.X_test, ds.y_test, ds.A_test, label_name=ds.label_name, sensitive_name=ds.sensitive_name)
    validation_df = pd.concat([val_df, test_df], ignore_index=True)
    return train_df, validation_df


def _render_sidebar() -> None:
    if hasattr(st.sidebar, "page_link"):
        st.sidebar.page_link("app.py", label="Fairness Adjustment Lab", icon="⚖️")
        st.sidebar.page_link("pages/About_and_Guide.py", label="About and Guide", icon="ℹ️")
        st.sidebar.page_link("pages/Glossary.py", label="Glossary", icon="📚")
    else:
        st.sidebar.markdown("- ⚖️ Fairness Adjustment Lab")
        st.sidebar.markdown("- ℹ️ About and Guide")
        st.sidebar.markdown("- 📚 Glossary")
    st.sidebar.markdown("---")
    st.sidebar.caption("Workflow")
    state_flags = {
        "upload_done": st.session_state["upload_done"],
        "validate_done": st.session_state["validate_done"],
        "triage_done": st.session_state["triage_done"],
        "model_done": st.session_state["model_done"],
        "baseline_done": st.session_state["baseline_done"],
        "methods_done": st.session_state["methods_done"],
        "radar_done": st.session_state["radar_done"],
        "report_done": st.session_state["report_done"],
    }
    statuses = panel_statuses(state_flags)
    if st.session_state.get("upload_error"):
        statuses["Upload"] = "error"
    report = st.session_state.get("validation_report")
    if isinstance(report, ValidationReport):
        if report.errors:
            statuses["Validate"] = "error"
        elif report.warnings:
            statuses["Validate"] = "warning"
    panel_anchors = {
        "Fairness Adjustment Lab": "methods-comparison",
    }
    for panel in PANELS:
        slug = panel_anchors.get(panel, panel.lower().replace(" ", "-").replace("/", ""))
        icon = status_icon(statuses[panel])
        st.sidebar.markdown(f"{icon} [{panel}](#{slug})")


def _show_validation_report(report: ValidationReport) -> None:
    for msg in report.errors:
        st.error(msg)
    for msg in report.warnings:
        st.warning(msg)
    for msg in report.infos:
        st.info(msg)


def _parse_method_params(raw: str) -> Dict[str, Dict[str, Any]]:
    if not raw.strip():
        return {}
    payload = json.loads(raw)
    if not isinstance(payload, dict):
        raise ValueError("Method params JSON must be a mapping from method -> params")
    out: Dict[str, Dict[str, Any]] = {}
    for key, value in payload.items():
        if isinstance(value, dict):
            out[str(key)] = value
    return out


def _pick_score_column(df: pd.DataFrame) -> str:
    col_map = {str(c).lower(): str(c) for c in df.columns}
    for c in KNOWN_SCORE_COLUMNS:
        if c in col_map:
            return col_map[c]
    raise ValueError("Model outputs CSV must include score, p, prob, probability, or prediction_score")


def _column_profile(series: pd.Series, *, max_levels: int = 8) -> str:
    s = series.dropna()
    if s.empty:
        return "No non-null values"
    if pd.api.types.is_numeric_dtype(s) and s.nunique() > max_levels:
        q1 = float(s.quantile(0.25))
        q3 = float(s.quantile(0.75))
        med = float(s.median())
        return f"median={med:.3g}, IQR=[{q1:.3g}, {q3:.3g}], min={float(s.min()):.3g}, max={float(s.max()):.3g}"
    counts = s.astype(str).value_counts().head(max_levels)
    top = ", ".join([f"{k}: {int(v)}" for k, v in counts.items()])
    return f"levels={int(s.astype(str).nunique())}; top={top}"


def _rowwise_split_table(result: DemoMethodResult, split_summary: Optional[SplitSummary]) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    show_test = True
    if split_summary is not None and int(split_summary.test_rows) == 0:
        show_test = False
    for split in ["val", "test"]:
        if split == "test" and not show_test:
            continue
        metrics = result.metrics.get(split, {})
        row = {"split": split}
        for k, v in metrics.items():
            if k in {"per_group", "extra_sensitive"}:
                continue
            row[k] = v
        rows.append(row)
    return pd.DataFrame(rows)


def _style_table_html(
    df: pd.DataFrame,
    *,
    metric_cols: List[str],
    baseline_method_col: Optional[str] = None,
    highlight_extremes: bool = True,
) -> str:
    if df.empty:
        return "<p>No rows.</p>"
    styler = df.style
    styler = styler.format(precision=4, na_rep="-")
    styler = styler.set_properties(**{"text-align": "center", "padding": "4px 6px"})
    styler = styler.set_table_styles([
        {"selector": "th", "props": [("text-align", "center"), ("padding", "4px 6px"), ("font-size", "12px")]},
        {"selector": "td", "props": [("font-size", "12px")]},
    ])

    for col in metric_cols:
        if col not in df.columns:
            continue
        numeric = pd.to_numeric(df[col], errors="coerce")
        if numeric.notna().sum() == 0:
            continue
        lo = float(numeric.min())
        hi = float(numeric.max())
        direction = metric_direction(col)
        group_bg = metric_group_color(col)

        def color_func(v: Any, _lo: float = lo, _hi: float = hi, _dir: str = direction, _bg: str = group_bg) -> str:
            try:
                x = float(v)
            except Exception:
                return f"background-color: {_bg};"
            if not np.isfinite(x):
                return f"background-color: {_bg};"
            if (not np.isfinite(_lo)) or (not np.isfinite(_hi)) or abs(_hi - _lo) <= 1e-12:
                return f"background-color: {_bg};"
            t = (x - _lo) / (_hi - _lo)
            if not np.isfinite(t):
                return f"background-color: {_bg};"
            if _dir == "low":
                t = 1.0 - t
            t = max(0.0, min(1.0, t))
            red = int((1.0 - t) * 248 + t * 223)
            green = int((1.0 - t) * 226 + t * 246)
            blue = int((1.0 - t) * 226 + t * 223)
            return f"background-color: rgb({red},{green},{blue});"

        styler = _styler_map_compat(styler, color_func, subset=[col])

        if highlight_extremes:
            best = float(numeric.min()) if direction == "low" else float(numeric.max())
            worst = float(numeric.max()) if direction == "low" else float(numeric.min())

            def extrema_func(v: Any, _best: float = best, _worst: float = worst) -> str:
                try:
                    x = float(v)
                except Exception:
                    return ""
                if abs(x - _best) <= 1e-12:
                    return "font-weight: bold; border: 2px solid #3aa15f;"
                if abs(x - _worst) <= 1e-12:
                    return "border: 2px solid #ca5a5a;"
                return ""

            styler = _styler_map_compat(styler, extrema_func, subset=[col])

    if baseline_method_col and baseline_method_col in df.columns:
        mask = df[baseline_method_col].astype(str) == "baseline"
        idx = list(df[mask].index)
        if idx:
            styler = styler.set_properties(subset=pd.IndexSlice[idx, :], **{"font-weight": "bold"})

    col_labels: Dict[str, str] = {}
    for col in df.columns:
        desc = metric_description(col)
        if col in metric_cols:
            bg = metric_group_color(col)
            col_labels[col] = f"<span title='{desc}' style='background:{bg}; padding:2px 6px; border-radius:6px;'>{col}</span>"
        else:
            col_labels[col] = f"<span title='{desc}'>{col}</span>"
    styler = styler.relabel_index([col_labels[c] for c in df.columns], axis=1)
    return styler.to_html(escape=False)


def _styler_map_compat(styler: Any, func: Any, *, subset: List[str]) -> Any:
    if hasattr(styler, "map"):
        return styler.map(func, subset=subset)
    if hasattr(styler, "applymap"):
        return styler.applymap(func, subset=subset)
    raise RuntimeError("Unsupported pandas Styler API: expected map() or applymap()")


def _render_metric_legend() -> None:
    st.markdown(
        """
<span class='metric-legend metric-clinical'>Clinical</span>
<span class='metric-legend metric-fairness'>Fairness</span>
<span class='metric-legend metric-ml'>ML</span>
        """,
        unsafe_allow_html=True,
    )


def _merge_results_with_errors(results_df: pd.DataFrame, errors: Dict[str, str]) -> pd.DataFrame:
    if not errors:
        return results_df
    rows = []
    for method, msg in errors.items():
        rows.append({"method": method, "status": "error", "error": msg})
    err_df = pd.DataFrame(rows)
    if results_df is None or results_df.empty:
        return err_df
    if "status" not in results_df.columns:
        results_df = results_df.copy()
        results_df["status"] = "ok"
    return pd.concat([results_df, err_df], ignore_index=True, sort=False)


def _build_method_selector(default_methods: List[str]) -> List[str]:
    st.caption("Hover each method's ? icon for description and references.")
    query = st.text_input("Filter methods", value="")
    methods = [m for m in sorted(set(ALL_UI_METHODS) | set(ALL_METHODS)) if query.lower() in m.lower()]
    selected: List[str] = []
    cols = st.columns(2)
    for idx, method in enumerate(methods):
        desc = method_description(method)
        ref = method_reference(method)
        help_text = desc if not ref else f"{desc}\nReference: {ref}"
        with cols[idx % 2]:
            checked = st.checkbox(method, value=method in default_methods, help=help_text, key=f"method_{method}")
            if checked:
                selected.append(method)
    return selected


def main() -> None:
    st.set_page_config(page_title="Clinical Fairness Toolkit", page_icon="⚖️", layout="wide")
    workspace = st.sidebar.radio("Workspace", ["Clinical task audits", "Binary research lab"])
    if workspace == "Clinical task audits":
        from cft.demo.task_app import render_task_app
        render_task_app()
        return
    _init_state()
    _inject_css()
    _render_sidebar()

    st.title("Fairness Adjustment Lab")

    # Upload panel
    st.markdown("<a id='upload'></a>", unsafe_allow_html=True)
    with st.container(border=True):
        st.subheader("1) Upload")
        upload_mode = st.radio(
            "Data source",
            options=["upload_csv", "predefined_dataset"],
            format_func=lambda x: "Upload CSV artifacts" if x == "upload_csv" else "Use predefined benchmark dataset",
            horizontal=True,
        )
        st.session_state["upload_mode"] = upload_mode

        predefined_name = None
        predefined_seed = 42
        predefined_raw_dir = "data/raw"
        predefined_processed_dir = "data/processed"
        predefined_scenario = "spurious"
        if upload_mode == "predefined_dataset":
            ds_cols = st.columns(4)
            with ds_cols[0]:
                predefined_name = st.selectbox("Dataset", options=PREDEFINED_DATASETS, key="predefined_name")
            with ds_cols[1]:
                predefined_seed = int(st.number_input("Dataset seed", min_value=1, max_value=999999, value=42, step=1, key="predefined_seed"))
            with ds_cols[2]:
                predefined_raw_dir = st.text_input("Raw dir", value="data/raw", key="predefined_raw_dir")
            with ds_cols[3]:
                predefined_processed_dir = st.text_input("Processed dir", value="data/processed", key="predefined_processed_dir")
            if predefined_name == "synthetic":
                predefined_scenario = st.selectbox("Synthetic scenario", options=["spurious", "causal", "proxy", "interaction", "clinical_rule_in", "clinical_rule_out", "clinical_screening", "clinical_confirmatory", "clinical_triage"], key="predefined_scenario")

        col1, col2 = st.columns([2, 1])
        with col1:
            train_file = st.file_uploader("Training CSV", type=["csv"], key="upload_train_csv")
            validation_file = st.file_uploader("Optional validation CSV", type=["csv"], key="upload_val_csv")
            model_file = st.file_uploader("Optional trained model (.joblib/.pkl)", type=["joblib", "pkl", "pickle"], key="upload_model")
            model_digest=hashlib.sha256(model_file.getvalue()).hexdigest() if model_file is not None else 'none'
            trust_uploaded_model = st.checkbox('I trust this model file and understand that loading it can execute code', value=False, key='trust_legacy_model_'+model_digest)
            model_outputs_file = st.file_uploader(
                "Optional model outputs for validation CSV (score/probability per row)",
                type=["csv"],
                key="upload_model_outputs",
                help="Use this instead of uploading a model. Rows should align with the uploaded validation CSV.",
            )
        with col2:
            dataset_label = st.text_input("Data label", value=st.session_state["dataset_label"])
            data_description = st.text_area("Data description", value=st.session_state["data_description"], height=120)
            outcome_description = st.text_area(
                "Outcome description",
                value=st.session_state["outcome_description"],
                height=120,
                placeholder="Example: Positive means patient sent to surgery; Negative means no surgery",
            )

        train_preview_df = None
        val_preview_df = None
        if upload_mode == "upload_csv" and train_file is not None:
            try:
                train_preview_df = parse_csv_bytes(train_file.getvalue())
            except Exception:
                train_preview_df = None
        if upload_mode == "upload_csv" and validation_file is not None:
            try:
                val_preview_df = parse_csv_bytes(validation_file.getvalue())
            except Exception:
                val_preview_df = None

        with st.expander("Optional in-session anonymization before ingest"):
            st.caption("Supports remove/tokenize actions for training and validation CSVs.")
            train_cols = list(train_preview_df.columns) if isinstance(train_preview_df, pd.DataFrame) else []
            val_cols = list(val_preview_df.columns) if isinstance(val_preview_df, pd.DataFrame) else []
            left, right = st.columns(2)
            with left:
                st.write("Training CSV anonymization")
                train_remove = st.multiselect("Remove columns (train)", options=train_cols, key="anon_train_remove")
                train_tok = st.multiselect("Tokenize columns (train)", options=[c for c in train_cols if c not in train_remove], key="anon_train_tok")
            with right:
                st.write("Validation CSV anonymization")
                val_remove = st.multiselect("Remove columns (validation)", options=val_cols, key="anon_val_remove")
                val_tok = st.multiselect("Tokenize columns (validation)", options=[c for c in val_cols if c not in val_remove], key="anon_val_tok")

        if st.button("Load uploaded artifacts", type="primary"):
            try:
                if upload_mode == "upload_csv":
                    if train_file is None:
                        raise ValueError("Training CSV is required")
                    train_df = parse_csv_bytes(train_file.getvalue())
                    val_df = parse_csv_bytes(validation_file.getvalue()) if validation_file is not None else None
                    model_outputs_df = parse_csv_bytes(model_outputs_file.getvalue()) if model_outputs_file is not None else None
                    preloaded_ds = None
                    preloaded_name = None
                else:
                    if not predefined_name:
                        raise ValueError("Select a predefined dataset")
                    dataset_cfg: Dict[str, Any] = {
                        "raw_dir": predefined_raw_dir,
                        "processed_dir": predefined_processed_dir,
                    }
                    if predefined_name == "synthetic":
                        dataset_cfg["scenario"] = predefined_scenario
                    preloaded_ds = load_dataset(
                        predefined_name,
                        raw_dir=predefined_raw_dir,
                        seed=predefined_seed,
                        dataset_cfg=dataset_cfg,
                    )
                    train_df, val_df = _build_frames_from_ds(preloaded_ds)
                    model_outputs_df = None
                    preloaded_name = predefined_name

                logs: List[str] = []
                train_cfg = AnonymizeConfig(remove_columns=list(train_remove), tokenize_columns=list(train_tok))
                train_df, train_logs = apply_anonymization(train_df, train_cfg)
                logs.extend([f"train: {x}" for x in train_logs])

                if val_df is not None:
                    val_cfg = AnonymizeConfig(remove_columns=list(val_remove), tokenize_columns=list(val_tok))
                    val_df, val_logs = apply_anonymization(val_df, val_cfg)
                    logs.extend([f"validation: {x}" for x in val_logs])

                uploaded_model: Optional[UploadedModel] = None
                if model_file is not None:
                    uploaded_model = load_uploaded_model_bytes(model_file.getvalue(), model_file.name, trusted=trust_uploaded_model)

                st.session_state["train_df"] = train_df
                st.session_state["validation_df"] = val_df
                st.session_state["model_outputs_df"] = model_outputs_df
                st.session_state["uploaded_model"] = uploaded_model
                st.session_state["anonymization_logs"] = logs
                st.session_state["dataset_label"] = dataset_label.strip() or (preloaded_name or "Uploaded dataset")
                st.session_state["data_description"] = data_description.strip()
                st.session_state["outcome_description"] = outcome_description.strip()
                st.session_state["preloaded_ds"] = preloaded_ds
                st.session_state["preloaded_dataset_name"] = preloaded_name
                st.session_state["upload_done"] = True
                st.session_state["upload_error"] = ""
                _reset_after("upload")
            except Exception as exc:
                st.session_state["upload_error"] = str(exc)
                st.session_state["upload_done"] = False

        if st.session_state["upload_error"]:
            st.error(st.session_state["upload_error"])

        if isinstance(st.session_state.get("train_df"), pd.DataFrame):
            preview = frame_preview(st.session_state["train_df"])
            st.write(f"Rows: {preview['rows']}, columns: {preview['columns']}")
            st.dataframe(preview["sample"], use_container_width=True)

        for msg in st.session_state.get("anonymization_logs", []):
            st.caption(msg)

        if st.session_state.get("uploaded_model") is not None:
            st.success(describe_model(st.session_state["uploaded_model"]))
            for warning in st.session_state["uploaded_model"].warnings:
                st.warning(warning)

        if isinstance(st.session_state.get("model_outputs_df"), pd.DataFrame):
            st.success(f"Model outputs uploaded: {len(st.session_state['model_outputs_df'])} rows")
        if st.session_state.get("preloaded_dataset_name"):
            st.success(f"Predefined dataset loaded: {st.session_state['preloaded_dataset_name']}")

    # Validate panel
    st.markdown("<a id='validate'></a>", unsafe_allow_html=True)
    with st.container(border=True):
        st.subheader("2) Validate")
        if not st.session_state["upload_done"]:
            st.info("Complete upload first.")
        else:
            if st.button("Run validation checks"):
                report = validate_artifacts(
                    st.session_state["train_df"],
                    st.session_state["validation_df"],
                    model=st.session_state["uploaded_model"].model if st.session_state["uploaded_model"] else None,
                    model_outputs_df=st.session_state.get("model_outputs_df"),
                )
                st.session_state["validation_report"] = report
                st.session_state["validate_done"] = bool(report.ok)
            if st.session_state.get("validation_report") is not None:
                _show_validation_report(st.session_state["validation_report"])

    # Triage panel
    st.markdown("<a id='triage'></a>", unsafe_allow_html=True)
    with st.container(border=True):
        st.subheader("3) Triage")
        train_df: Optional[pd.DataFrame] = st.session_state.get("train_df")
        preloaded_ds: Optional[DatasetSplit] = st.session_state.get("preloaded_ds")
        if not st.session_state["validate_done"] or train_df is None:
            st.info("Validation must be complete before triage.")
        else:
            columns = list(train_df.columns)
            if preloaded_ds is not None:
                label_col = str(preloaded_ds.label_name)
                st.text_input("Target column", value=label_col, disabled=True)
            else:
                default_target = st.session_state.get("triage_config", {}).get("label_col") if st.session_state.get("triage_config") else columns[-1]
                label_col = st.selectbox("Target column", options=columns, index=columns.index(default_target) if default_target in columns else 0)
            st.caption(_column_profile(train_df[label_col]))

            target_report = ValidationReport()
            positive_options: List[str] = []
            try:
                positive_options = infer_binary_labels(train_df[label_col].astype(str))
            except Exception as exc:
                target_report.errors.append(str(exc))

            if positive_options:
                positive_label = st.selectbox("Positive class label", options=positive_options, index=len(positive_options) - 1)
            else:
                positive_label = ""

            sensitive_candidates = [c for c in columns if c != label_col]
            if preloaded_ds is not None:
                sensitive_col = str(preloaded_ds.sensitive_name)
                st.text_input("Sensitive attribute", value=sensitive_col, disabled=True)
            else:
                default_sensitive = st.session_state.get("triage_config", {}).get("sensitive_col") if st.session_state.get("triage_config") else sensitive_candidates[0]
                sensitive_col = st.selectbox(
                    "Sensitive attribute",
                    options=sensitive_candidates,
                    index=sensitive_candidates.index(default_sensitive) if default_sensitive in sensitive_candidates else 0,
                )
            st.caption(_column_profile(train_df[sensitive_col]))

            secondary_options = [c for c in sensitive_candidates if c != sensitive_col]
            secondary_sensitive = st.multiselect("Secondary sensitive attributes (optional)", options=secondary_options)
            sample_left = train_df[sensitive_col].astype(str).dropna().head(2).tolist()
            sample_right_source = secondary_sensitive[0] if secondary_sensitive else label_col
            sample_right = train_df[sample_right_source].astype(str).dropna().head(2).tolist()
            sample_hint = ", ".join([f"{l}|{r}" for l, r in zip(sample_left, sample_right)]) if sample_left and sample_right else "sex|race"
            intersections_raw = st.text_input(
                "Intersectional attributes (comma separated, use | for combos)",
                value="",
                placeholder=f"Example: {sensitive_col}|{sample_right_source} (e.g. {sample_hint})",
            )

            attr_report = validate_target_and_sensitive(train_df, target_col=label_col, sensitive_col=sensitive_col)
            target_report.errors.extend(attr_report.errors)
            target_report.warnings.extend(attr_report.warnings)
            _show_validation_report(target_report)

            if preloaded_ds is not None:
                split_mode = "predefined"
                st.caption("Using predefined dataset split from loader (train/val/test).")
            elif st.session_state.get("validation_df") is not None:
                split_mode = st.radio(
                    "Split mode",
                    options=["single_csv_random", "uploaded_validation"],
                    format_func=lambda x: "Random split from one CSV" if x == "single_csv_random" else "Use uploaded validation CSV",
                )
            else:
                split_mode = "single_csv_random"
                st.caption("No validation CSV uploaded: random split will be used.")

            if split_mode == "predefined":
                train_fraction = 0.64
                val_fraction = 0.16
                test_fraction = 0.20
                validation_to_val_fraction = 0.5
            elif split_mode == "single_csv_random":
                train_fraction = st.slider("Train fraction", 0.50, 0.90, 0.70, 0.01)
                val_fraction = st.slider("Validation fraction", 0.05, 0.30, 0.15, 0.01)
                test_fraction = float(1.0 - train_fraction - val_fraction)
                st.write(f"Test fraction: {test_fraction:.2f}")
                validation_to_val_fraction = 0.5
            else:
                train_fraction = 1.0
                val_fraction = 0.5
                test_fraction = 0.5
                validation_to_val_fraction = st.slider(
                    "Within validation CSV: fraction for adjustment/validation",
                    0.20,
                    1.00,
                    0.50,
                    0.05,
                )

            include_sensitive = st.checkbox("Include sensitive attribute in model features", value=True)
            seed = st.number_input("Random seed", min_value=1, max_value=999999, value=42, step=1)

            if st.button("Save triage settings"):
                if target_report.errors:
                    st.error("Resolve triage errors before saving settings")
                elif split_mode == "single_csv_random" and test_fraction < 0.0:
                    st.error("Train + validation fractions must be <= 1.0")
                else:
                    intersections = [part.strip() for part in intersections_raw.split(",") if part.strip()]
                    st.session_state["triage_config"] = {
                        "label_col": label_col,
                        "positive_label": positive_label,
                        "sensitive_col": sensitive_col,
                        "secondary_sensitive": secondary_sensitive,
                        "intersectional": intersections,
                        "split_mode": split_mode,
                        "train_fraction": float(train_fraction),
                        "val_fraction": float(val_fraction),
                        "test_fraction": float(test_fraction),
                        "validation_to_val_fraction": float(validation_to_val_fraction),
                        "include_sensitive": bool(include_sensitive),
                        "seed": int(seed),
                    }
                    st.session_state["triage_done"] = True
                    _reset_after("triage")

    # Train / inspect model panel
    st.markdown("<a id='train--inspect-model'></a>", unsafe_allow_html=True)
    with st.container(border=True):
        st.subheader("4) Train / Inspect Model")
        triage_cfg = st.session_state.get("triage_config")
        if not st.session_state["triage_done"] or triage_cfg is None:
            st.info("Complete triage first.")
        else:
            uploaded_model: Optional[UploadedModel] = st.session_state.get("uploaded_model")
            has_scores = isinstance(st.session_state.get("model_outputs_df"), pd.DataFrame)
            source_options = ["train"]
            if uploaded_model is not None:
                source_options.append("uploaded_model")
            if has_scores and st.session_state.get("validation_df") is not None:
                source_options.append("uploaded_scores")

            source = st.radio(
                "Inference source",
                options=source_options,
                format_func=lambda x: {
                    "train": "Train in UI",
                    "uploaded_model": "Use uploaded model",
                    "uploaded_scores": "Use uploaded model outputs",
                }[x],
            )

            if source == "train":
                model_name = st.selectbox("Model", options=["logreg", "hgb"])
                model_params: Dict[str, Any] = {}
                if model_name == "logreg":
                    model_params["C"] = st.number_input("C", min_value=0.01, max_value=20.0, value=1.0, step=0.01)
                    model_params["max_iter"] = int(st.number_input("max_iter", min_value=100, max_value=5000, value=1000, step=50))
                else:
                    model_params["max_depth"] = int(st.number_input("max_depth", min_value=2, max_value=20, value=8, step=1))
                    model_params["max_iter"] = int(st.number_input("max_iter", min_value=50, max_value=500, value=200, step=10))
                    model_params["learning_rate"] = st.number_input("learning_rate", min_value=0.01, max_value=0.3, value=0.05, step=0.01)
                calibration = st.selectbox("Calibration", options=["none", "sigmoid", "isotonic"])
            elif source == "uploaded_model":
                st.success(describe_model(uploaded_model))
                model_name = "uploaded_model"
                model_params = {}
                calibration = "none"
            else:
                st.success("Using uploaded model outputs aligned to validation CSV")
                model_name = "uploaded_scores"
                model_params = {}
                calibration = "none"

            clinical_objective = CLINICAL_SCENARIO_OBJECTIVES.get(predefined_scenario) if predefined_name == "synthetic" else None
            threshold_options = ["auto", "youden", "f1", "fixed"] if clinical_objective else ["youden", "f1", "fixed"]
            threshold_strategy = st.selectbox("Threshold strategy", options=threshold_options)
            threshold_value = st.number_input("Fixed threshold value", min_value=0.01, max_value=0.99, value=0.5, step=0.01)

            if st.button("Prepare model and split data"):
                try:
                    if triage_cfg.get("split_mode") == "predefined" and st.session_state.get("preloaded_ds") is not None:
                        ds = st.session_state["preloaded_ds"]
                        summary = SplitSummary(
                            mode="predefined_dataset",
                            seed=int(triage_cfg["seed"]),
                            train_rows=int(len(ds.X_train)),
                            val_rows=int(len(ds.X_val)),
                            test_rows=int(len(ds.X_test)),
                            positive_label=str(triage_cfg["positive_label"]),
                            negative_label="0" if str(triage_cfg["positive_label"]) != "0" else "1",
                        )
                    else:
                        ds, summary = build_dataset_split_from_uploaded(
                            st.session_state["train_df"],
                            label_col=triage_cfg["label_col"],
                            sensitive_col=triage_cfg["sensitive_col"],
                            positive_label=triage_cfg["positive_label"],
                            seed=int(triage_cfg["seed"]),
                            validation_df=st.session_state["validation_df"] if triage_cfg["split_mode"] == "uploaded_validation" else None,
                            train_fraction=float(triage_cfg["train_fraction"]),
                            val_fraction=float(triage_cfg["val_fraction"]),
                            test_fraction=float(triage_cfg["test_fraction"]),
                            validation_to_val_fraction=float(triage_cfg["validation_to_val_fraction"]),
                        )

                    threshold_cfg = {"strategy": threshold_strategy, "value": float(threshold_value)}
                    if threshold_strategy == "auto" and clinical_objective:
                        threshold_cfg.update({"strategy": "clinical", "objective": clinical_objective[0],
                                              "floor_metric": clinical_objective[1], "floor_value": clinical_objective[2]})
                    st.session_state["dataset_split"] = ds
                    st.session_state["split_summary"] = summary
                    st.session_state["model_source_mode"] = source
                    st.session_state["score_inputs"] = None
                    st.session_state["model_bundle"] = None

                    if source == "train":
                        model_cfg = {"name": model_name, "params": model_params, "calibration": calibration}
                        model_bundle = train_demo_model_bundle(
                            ds,
                            model_cfg=model_cfg,
                            threshold_cfg=threshold_cfg,
                            include_sensitive=bool(triage_cfg["include_sensitive"]),
                            seed=int(triage_cfg["seed"]),
                        )
                        st.session_state["model_bundle"] = model_bundle
                    elif source == "uploaded_model":
                        model_bundle = build_uploaded_model_bundle(
                            ds,
                            uploaded_model=uploaded_model.model,
                            threshold_cfg=threshold_cfg,
                            include_sensitive=bool(triage_cfg["include_sensitive"]),
                            seed=int(triage_cfg["seed"]),
                        )
                        st.session_state["model_bundle"] = model_bundle
                    else:
                        if triage_cfg["split_mode"] != "uploaded_validation":
                            raise ValueError("Uploaded model outputs require split mode: uploaded validation CSV")
                        outputs_df: pd.DataFrame = st.session_state["model_outputs_df"]
                        score_col = _pick_score_column(outputs_df)
                        val_ids, test_ids = split_validation_indices_for_scores(
                            st.session_state["validation_df"],
                            label_col=triage_cfg["label_col"],
                            seed=int(triage_cfg["seed"]),
                            validation_to_val_fraction=float(triage_cfg["validation_to_val_fraction"]),
                        )
                        scores = pd.to_numeric(outputs_df[score_col], errors="coerce")
                        if scores.isna().any():
                            raise ValueError("Model outputs score column contains non-numeric values")
                        p_val = np.asarray(scores.iloc[val_ids], dtype=float)
                        p_test = np.asarray(scores.iloc[test_ids], dtype=float)
                        thr = select_threshold(
                            str(threshold_cfg["strategy"]),
                            p_val,
                            ds.y_val.to_numpy(dtype=int),
                            fixed=float(threshold_value),
                            objective=threshold_cfg.get("objective"),
                            floor_metric=threshold_cfg.get("floor_metric"),
                            floor_value=float(threshold_cfg.get("floor_value", 0.0)),
                        )
                        st.session_state["score_inputs"] = {
                            "p_val": p_val,
                            "p_test": p_test,
                            "threshold": float(thr),
                            "score_col": score_col,
                        }

                    st.session_state["model_done"] = True
                    _reset_after("model")
                    st.success("Model inputs ready")
                except Exception as exc:
                    st.error(str(exc))

            if st.session_state.get("split_summary") is not None:
                summary: SplitSummary = st.session_state["split_summary"]
                st.caption(f"Split mode: {summary.mode}; rows train/val/test = {summary.train_rows}/{summary.val_rows}/{summary.test_rows}")

    # Fairness evaluation panel
    st.markdown("<a id='fairness-evaluation'></a>", unsafe_allow_html=True)
    with st.container(border=True):
        st.subheader("5) Fairness Evaluation")
        if not st.session_state["model_done"]:
            st.info("Prepare a model source first.")
        else:
            metric_view = st.radio("Metric view", options=["All", "Clinical", "Fairness", "ML"], horizontal=True)
            _render_metric_legend()
            if st.button("Run baseline evaluation"):
                triage_cfg = st.session_state["triage_config"]
                metrics_cfg = {
                    "compute_delta_baseline": True,
                    "secondary_sensitive": triage_cfg.get("secondary_sensitive", []),
                    "intersectional": triage_cfg.get("intersectional", []),
                }
                try:
                    if st.session_state.get("model_source_mode") == "uploaded_scores":
                        score_inputs = st.session_state.get("score_inputs")
                        outputs = evaluate_methods_from_scores(
                            st.session_state["dataset_split"],
                            p_val=score_inputs["p_val"],
                            p_test=score_inputs["p_test"],
                            threshold=float(score_inputs["threshold"]),
                            methods=["baseline"],
                            seed=int(triage_cfg["seed"]),
                            dataset_name=st.session_state.get("dataset_label", "uploaded"),
                            metrics_cfg=metrics_cfg,
                        )
                        baseline_result = outputs["baseline"]
                    else:
                        baseline_result = evaluate_method_on_split(
                            st.session_state["dataset_split"],
                            st.session_state["model_bundle"],
                            method="baseline",
                            method_params={},
                            dataset_name=st.session_state.get("dataset_label", "uploaded"),
                            seed=int(triage_cfg["seed"]),
                            metrics_cfg=metrics_cfg,
                        )
                    st.session_state["baseline_result"] = baseline_result
                    st.session_state["baseline_done"] = True
                    st.success("Baseline metrics ready")
                except Exception as exc:
                    st.error(str(exc))

            baseline_result = st.session_state.get("baseline_result")
            if isinstance(baseline_result, DemoMethodResult):
                split_df = _rowwise_split_table(baseline_result, st.session_state.get("split_summary"))
                visible_metric_cols = metrics_for_view(metric_view, [c for c in split_df.columns if c != "split"])
                display_df = split_df[[c for c in ["split"] + visible_metric_cols if c in split_df.columns]].copy()
                st.markdown(_style_table_html(display_df, metric_cols=visible_metric_cols, highlight_extremes=True), unsafe_allow_html=True)

                per_group = baseline_result.metrics.get("test", {}).get("per_group")
                if isinstance(per_group, dict) and per_group:
                    group_df = pd.DataFrame(per_group).T.reset_index().rename(columns={"index": "group"})
                    group_metric_cols = metrics_for_view(metric_view, [c for c in group_df.columns if c != "group"])
                    show_cols = [c for c in ["group"] + group_metric_cols if c in group_df.columns]
                    st.write("Per-group test metrics")
                    st.markdown(_style_table_html(group_df[show_cols], metric_cols=group_metric_cols, highlight_extremes=True), unsafe_allow_html=True)

    # Adjustment lab
    st.markdown("<a id='methods-comparison'></a>", unsafe_allow_html=True)
    with st.container(border=True):
        st.subheader("6) Fairness Adjustment Lab")
        if not st.session_state["baseline_done"]:
            st.info("Run baseline evaluation first.")
        else:
            run_tab, hint_tab = st.tabs(["Run methods", "Parameter hints"])
            with run_tab:
                defaults = [m for m in DEFAULT_METHODS if m != "baseline"]
                selected_methods = _build_method_selector(defaults)
                params_json = st.text_area(
                    "Optional method params JSON",
                    value="{}",
                    help="Format: {\"method_name\": {\"param\": value}}",
                )

                if st.button("Run selected methods"):
                    try:
                        parsed_params = _parse_method_params(params_json)
                        triage_cfg = st.session_state["triage_config"]
                        metrics_cfg = {
                            "compute_delta_baseline": True,
                            "secondary_sensitive": triage_cfg.get("secondary_sensitive", []),
                            "intersectional": triage_cfg.get("intersectional", []),
                        }
                        methods = ["baseline"] + [m for m in selected_methods if m != "baseline"]
                        outputs: Dict[str, DemoMethodResult] = {}
                        method_errors: Dict[str, str] = {}

                        if st.session_state.get("model_source_mode") == "uploaded_scores":
                            score_inputs = st.session_state.get("score_inputs")
                            outputs = evaluate_methods_from_scores(
                                st.session_state["dataset_split"],
                                p_val=score_inputs["p_val"],
                                p_test=score_inputs["p_test"],
                                threshold=float(score_inputs["threshold"]),
                                methods=methods,
                                seed=int(triage_cfg["seed"]),
                                dataset_name=st.session_state.get("dataset_label", "uploaded"),
                                metrics_cfg=metrics_cfg,
                                method_params=parsed_params,
                            )
                        else:
                            for method in methods:
                                try:
                                    outputs[method] = evaluate_method_on_split(
                                        st.session_state["dataset_split"],
                                        st.session_state["model_bundle"],
                                        method=method,
                                        method_params=parsed_params.get(method, {}),
                                        dataset_name=st.session_state.get("dataset_label", "uploaded"),
                                        seed=int(triage_cfg["seed"]),
                                        metrics_cfg=metrics_cfg,
                                    )
                                except Exception as exc:
                                    method_errors[method] = str(exc)

                        out_root = ensure_dir(Path("outputs") / "demo" / st.session_state["session_id"] / "runs")
                        for method_name, result in outputs.items():
                            method_dir = ensure_dir(out_root / method_name)
                            write_json(method_dir / "metrics.json", result.metrics)
                            write_parquet(method_dir / "preds.parquet", result.preds)

                        comparison = metrics_table(outputs)
                        comparison = _merge_results_with_errors(comparison, method_errors)
                        st.session_state["method_results"] = outputs
                        st.session_state["method_errors"] = method_errors
                        st.session_state["comparison_df"] = comparison
                        st.session_state["methods_done"] = True
                        st.success("Method comparison complete")
                    except Exception as exc:
                        st.error(str(exc))

                comparison_df = st.session_state.get("comparison_df")
                if isinstance(comparison_df, pd.DataFrame) and not comparison_df.empty:
                    metric_view = st.radio("Comparison metric view", options=["All", "Clinical", "Fairness", "ML"], horizontal=True, key="compare_view")
                    metric_cols = metrics_for_view(metric_view, [c for c in comparison_df.columns if c not in {"method", "status", "error"}])
                    show_cols = [c for c in ["method", "status", "error"] + metric_cols if c in comparison_df.columns]

                    sort_cols = [c for c in show_cols if c not in {"error"}]
                    default_sort = "method"
                    if metric_cols:
                        default_sort = metric_cols[0]
                    sort_col = st.selectbox(
                        "Sort comparison by",
                        options=sort_cols,
                        index=sort_cols.index(default_sort) if default_sort in sort_cols else 0,
                        key="compare_sort_col",
                    )
                    sort_dir = st.radio(
                        "Sort direction",
                        options=["Ascending", "Descending"],
                        horizontal=True,
                        key="compare_sort_dir",
                    )

                    sorted_df = comparison_df[show_cols].copy()
                    ascending = sort_dir == "Ascending"
                    if sort_col in sorted_df.columns:
                        numeric_sort = pd.to_numeric(sorted_df[sort_col], errors="coerce")
                        if numeric_sort.notna().any() and sort_col not in {"method", "status"}:
                            sorted_df = sorted_df.assign(_sort_numeric=numeric_sort)
                            sorted_df = sorted_df.sort_values(by="_sort_numeric", ascending=ascending, na_position="last").drop(columns=["_sort_numeric"])
                        else:
                            sorted_df = sorted_df.sort_values(by=sort_col, ascending=ascending, na_position="last")

                    st.markdown(
                        _style_table_html(
                            sorted_df,
                            metric_cols=metric_cols,
                            baseline_method_col="method",
                            highlight_extremes=True,
                        ),
                        unsafe_allow_html=True,
                    )

            with hint_tab:
                st.caption("Parameter hints are shown only for selected methods.")
                selected_for_hints = [m for m in ALL_UI_METHODS if st.session_state.get(f"method_{m}")]
                if not selected_for_hints:
                    st.info("Select methods in the Run tab to view parameter hints.")
                for method in selected_for_hints:
                    hints = method_param_hints(method)
                    with st.expander(method):
                        st.write(method_description(method))
                        ref = method_reference(method)
                        if ref:
                            st.caption(f"Reference: {ref}")
                        if hints:
                            st.table(pd.DataFrame(hints))
                        else:
                            st.caption("No explicit params documented; method typically runs with defaults.")

    # Radar panel
    st.markdown("<a id='radar-plots'></a>", unsafe_allow_html=True)
    with st.container(border=True):
        st.subheader("7) Radar Plots")
        comparison_df = st.session_state.get("comparison_df")
        if not isinstance(comparison_df, pd.DataFrame) or comparison_df.empty:
            st.info("Run fairness adjustment methods first.")
        else:
            clean_df = comparison_df.copy()
            if "status" in clean_df.columns:
                clean_df = clean_df[clean_df["status"].fillna("ok") == "ok"]
            radar_view = st.radio("Radar view", options=["All", "Clinical", "Fairness", "ML"], horizontal=True)
            highlight = st.multiselect(
                "Highlight methods (multiple supported)",
                options=list(clean_df["method"].astype(str).unique()),
                default=[m for m in ["baseline"] if m in set(clean_df["method"].astype(str))],
            )
            radar_fig = create_radar_figure(clean_df, view=radar_view, highlighted_methods=highlight, baseline_method="baseline")
            if radar_fig is not None:
                st.plotly_chart(radar_fig, use_container_width=True)
            tradeoff_fig = create_tradeoff_figure(clean_df, baseline_method="baseline", recommended_method=st.session_state.get("report_bundle").recommended_method if st.session_state.get("report_bundle") else None)
            if tradeoff_fig is not None:
                st.plotly_chart(tradeoff_fig, use_container_width=True)
            st.session_state["radar_done"] = True

    # Report panel
    st.markdown("<a id='report'></a>", unsafe_allow_html=True)
    with st.container(border=True):
        st.subheader("8) Report")
        comparison_df = st.session_state.get("comparison_df")
        if not isinstance(comparison_df, pd.DataFrame) or comparison_df.empty:
            st.info("Run methods first to generate a report.")
        else:
            clean_df = comparison_df.copy()
            if "status" in clean_df.columns:
                clean_df = clean_df[clean_df["status"].fillna("ok") == "ok"]

            base_row = clean_df[clean_df["method"] == "baseline"]
            base_auroc = float(base_row.iloc[0]["auroc"]) if not base_row.empty and "auroc" in base_row.columns else np.nan
            base_auprc = float(base_row.iloc[0]["auprc"]) if not base_row.empty and "auprc" in base_row.columns else np.nan

            st.caption("Set decision tolerances. Recommendation picks strongest fairness gains under these acceptance floors.")
            col_a, col_b, col_c = st.columns(3)
            with col_a:
                max_auroc_drop = st.slider("Max allowed AUROC drop", 0.0, 0.20, 0.03, 0.005)
            with col_b:
                max_auprc_drop = st.slider("Max allowed AUPRC drop", 0.0, 0.20, 0.03, 0.005)
            with col_c:
                min_coverage = st.slider("Min required coverage", 0.0, 1.0, 0.80, 0.01)

            if np.isfinite(base_auroc):
                st.info(f"Current baseline AUROC: {base_auroc:.4f} -> acceptance floor: {base_auroc - max_auroc_drop:.4f}")
            if np.isfinite(base_auprc):
                st.info(f"Current baseline AUPRC: {base_auprc:.4f} -> acceptance floor: {base_auprc - max_auprc_drop:.4f}")

            if st.button("Generate report"):
                context = {
                    "dataset_label": st.session_state.get("dataset_label", "Uploaded dataset"),
                    "data_description": st.session_state.get("data_description", ""),
                    "outcome_description": st.session_state.get("outcome_description", ""),
                }
                report_bundle = build_report_bundle(
                    clean_df,
                    context=context,
                    max_auroc_drop=max_auroc_drop,
                    max_auprc_drop=max_auprc_drop,
                    min_coverage=min_coverage,
                )
                st.session_state["report_bundle"] = report_bundle
                out_dir = ensure_dir(Path("outputs") / "demo" / st.session_state["session_id"])
                html_path, pdf_path = write_report_outputs(str(out_dir), report_bundle)
                st.success(f"Saved report HTML to {html_path}")
                if pdf_path is None:
                    st.warning("PDF generation unavailable (reportlab not installed)")
                else:
                    st.success(f"Saved report PDF to {pdf_path}")
                st.session_state["report_done"] = True

            report_bundle: Optional[ReportBundle] = st.session_state.get("report_bundle")
            if report_bundle is not None:
                st.write(f"Recommended method: {report_bundle.recommended_method}")
                st.caption(report_bundle.recommendation_reason)
                st.download_button(
                    "Download HTML report",
                    data=report_bundle.html,
                    file_name="fairness_adjustment_report.html",
                    mime="text/html",
                )
                if report_bundle.pdf_bytes is not None:
                    st.download_button(
                        "Download PDF report",
                        data=report_bundle.pdf_bytes,
                        file_name="fairness_adjustment_report.pdf",
                        mime="application/pdf",
                    )


if __name__ == "__main__":
    main()
