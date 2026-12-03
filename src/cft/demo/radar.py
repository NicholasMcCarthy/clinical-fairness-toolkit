from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


AXES_CATALOG: Dict[str, List[Tuple[str, str, bool]]] = {
    "All": [
        ("auroc", "AUROC", False),
        ("balanced_accuracy", "Balanced Accuracy", False),
        ("brier", "Calibration (Brier)", True),
        ("recall", "Sensitivity", False),
        ("specificity", "Specificity", False),
        ("precision", "PPV", False),
        ("dp_gap", "DP Gap", True),
        ("eopp_gap", "EOpp Gap", True),
        ("worst_group_accuracy", "Worst-group Acc", False),
        ("cf_sensitivity_mean", "CF Stability", True),
    ],
    "Clinical": [
        ("recall", "Sensitivity", False),
        ("specificity", "Specificity", False),
        ("precision", "PPV", False),
        ("npv", "NPV", False),
        ("f1", "F1", False),
    ],
    "Fairness": [
        ("dp_gap", "DP Gap", True),
        ("eopp_gap", "EOpp Gap", True),
        ("eodds_gap", "EOdds Gap", True),
        ("worst_group_accuracy", "Worst-group Acc", False),
        ("precision_gap", "Precision Gap", True),
        ("recall_gap", "Recall Gap", True),
        ("specificity_gap", "Specificity Gap", True),
    ],
    "ML": [
        ("auroc", "AUROC", False),
        ("auprc", "AUPRC", False),
        ("accuracy", "Accuracy", False),
        ("balanced_accuracy", "Balanced Accuracy", False),
        ("brier", "Brier", True),
        ("ece_10", "ECE(10)", True),
    ],
}


def build_radar_frame(comparison_df: pd.DataFrame, *, view: str = "All") -> Tuple[pd.DataFrame, List[Tuple[str, str, bool]]]:
    if comparison_df.empty:
        return pd.DataFrame(), []

    requested_axes = AXES_CATALOG.get(view, AXES_CATALOG["All"])
    axes = [axis for axis in requested_axes if axis[0] in comparison_df.columns]
    if not axes:
        return pd.DataFrame(), []

    rows: List[Dict[str, float]] = []
    for _, row in comparison_df.iterrows():
        out: Dict[str, float] = {"method": str(row["method"])}
        for key, _, invert in axes:
            value = float(row[key]) if key in row and pd.notna(row[key]) else np.nan
            if invert and pd.notna(value):
                value = -value
            out[key] = value
        rows.append(out)
    frame = pd.DataFrame(rows)

    normalized = frame.copy()
    for key, _, _ in axes:
        col = pd.to_numeric(frame[key], errors="coerce")
        lo = float(col.min()) if col.notna().any() else 0.0
        hi = float(col.max()) if col.notna().any() else 1.0
        if hi - lo <= 1e-12:
            normalized[key] = 1.0
        else:
            normalized[key] = (col - lo) / (hi - lo)
    return normalized, axes


def create_radar_figure(
    comparison_df: pd.DataFrame,
    *,
    view: str = "All",
    highlighted_methods: Optional[List[str]] = None,
    baseline_method: str = "baseline",
):
    frame, axes = build_radar_frame(comparison_df, view=view)
    if frame.empty:
        return None

    import plotly.graph_objects as go

    highlighted = set(highlighted_methods or [])
    categories = [label for _, label, _ in axes]
    fig = go.Figure()

    for _, row in frame.iterrows():
        method = str(row["method"])
        values = [float(row[key]) for key, _, _ in axes]
        values.append(values[0])

        if method == baseline_method:
            line = {"width": 4, "color": "#000000"}
            opacity = 0.95
            fill = "toself"
            fillcolor = "rgba(0,0,0,0.08)"
        elif method in highlighted:
            line = {"width": 3}
            opacity = 0.80
            fill = "toself"
            fillcolor = None
        else:
            line = {"width": 1}
            opacity = 0.25
            fill = "toself"
            fillcolor = None

        fig.add_trace(
            go.Scatterpolar(
                r=values,
                theta=categories + [categories[0]],
                fill=fill,
                fillcolor=fillcolor,
                name=method,
                opacity=opacity,
                line=line,
            )
        )

    fig.update_layout(
        title=f"{view} Radar",
        polar={"radialaxis": {"visible": True, "range": [0.0, 1.0]}},
        showlegend=True,
        margin={"l": 20, "r": 20, "t": 60, "b": 20},
    )
    return fig


def create_tradeoff_figure(
    comparison_df: pd.DataFrame,
    *,
    baseline_method: str = "baseline",
    recommended_method: Optional[str] = None,
):
    if comparison_df.empty or "dp_gap" not in comparison_df.columns or "auroc" not in comparison_df.columns:
        return None

    import plotly.express as px

    plot_df = comparison_df.copy()
    plot_df["dp_gap"] = pd.to_numeric(plot_df["dp_gap"], errors="coerce")
    plot_df["auroc"] = pd.to_numeric(plot_df["auroc"], errors="coerce")
    plot_df = plot_df.dropna(subset=["dp_gap", "auroc"])
    if plot_df.empty:
        return None

    plot_df["highlight"] = "other"
    plot_df.loc[plot_df["method"] == baseline_method, "highlight"] = "baseline"
    if recommended_method:
        plot_df.loc[plot_df["method"] == recommended_method, "highlight"] = "recommended"

    fig = px.scatter(
        plot_df,
        x="dp_gap",
        y="auroc",
        color="method",
        symbol="highlight",
        size=plot_df["highlight"].map({"baseline": 16, "recommended": 14, "other": 9}),
        hover_data=[c for c in ["eopp_gap", "balanced_accuracy", "precision", "recall"] if c in plot_df.columns],
        title="DP Gap vs AUROC",
    )
    fig.update_xaxes(title="DP gap (lower is better)")
    fig.update_yaxes(title="AUROC (higher is better)")
    return fig
