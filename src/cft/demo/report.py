from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd
from jinja2 import Template

from cft.demo.catalog import metric_description, metric_direction
from cft.demo.explanations import choose_recommended_method, clinical_text, ml_text, policy_text
from cft.demo.radar import create_radar_figure, create_tradeoff_figure
from cft.utils.io import ensure_dir, write_text


try:
    import plotly.io as _plotly_io
    PLOTLY_IO = _plotly_io
except Exception:  # pragma: no cover
    PLOTLY_IO = None

try:
    from reportlab.lib import pagesizes as _rl_pagesizes
    from reportlab.pdfgen import canvas as _rl_canvas
    RL_CANVAS = _rl_canvas
    RL_LETTER = _rl_pagesizes.letter
except Exception:  # pragma: no cover
    RL_CANVAS = None
    RL_LETTER = None


@dataclass(frozen=True)
class ReportBundle:
    html: str
    pdf_bytes: Optional[bytes]
    recommended_method: Optional[str]
    recommendation_reason: str


def build_report_bundle(
    comparison_df: pd.DataFrame,
    *,
    context: Dict[str, Any],
    max_auroc_drop: float = 0.03,
    max_auprc_drop: float = 0.03,
    min_coverage: float = 0.80,
) -> ReportBundle:
    recommended_method, reason = choose_recommended_method(
        comparison_df,
        max_auroc_drop=max_auroc_drop,
        max_auprc_drop=max_auprc_drop,
        min_coverage=min_coverage,
    )
    if comparison_df.empty:
        selected_row: Dict[str, Any] = {}
    else:
        if recommended_method is None:
            selected_row = comparison_df.iloc[0].to_dict()
        else:
            chosen = comparison_df[comparison_df["method"] == recommended_method]
            selected_row = (chosen.iloc[0] if not chosen.empty else comparison_df.iloc[0]).to_dict()

    clinical = clinical_text(selected_row, str(context.get("outcome_description", "")))
    policy = policy_text(selected_row)
    ml = ml_text(selected_row)

    radar_html = _plot_html(create_radar_figure(comparison_df, view="All", highlighted_methods=[recommended_method] if recommended_method else [], baseline_method="baseline"))
    radar_clinical_html = _plot_html(create_radar_figure(comparison_df, view="Clinical", highlighted_methods=[recommended_method] if recommended_method else [], baseline_method="baseline"))
    radar_fairness_html = _plot_html(create_radar_figure(comparison_df, view="Fairness", highlighted_methods=[recommended_method] if recommended_method else [], baseline_method="baseline"))
    radar_ml_html = _plot_html(create_radar_figure(comparison_df, view="ML", highlighted_methods=[recommended_method] if recommended_method else [], baseline_method="baseline"))
    tradeoff_html = _plot_html(create_tradeoff_figure(comparison_df, baseline_method="baseline", recommended_method=recommended_method))

    html = _render_html(
        context=context,
        comparison_df=comparison_df,
        recommended_method=recommended_method,
        recommendation_reason=reason,
        clinical_text_value=clinical,
        policy_text_value=policy,
        ml_text_value=ml,
        radar_html=radar_html,
        radar_clinical_html=radar_clinical_html,
        radar_fairness_html=radar_fairness_html,
        radar_ml_html=radar_ml_html,
        tradeoff_html=tradeoff_html,
    )
    pdf_bytes = _render_pdf(
        context=context,
        recommended_method=recommended_method,
        recommendation_reason=reason,
        clinical_text_value=clinical,
        policy_text_value=policy,
        ml_text_value=ml,
    )
    return ReportBundle(
        html=html,
        pdf_bytes=pdf_bytes,
        recommended_method=recommended_method,
        recommendation_reason=reason,
    )


def write_report_outputs(out_dir: str, report: ReportBundle) -> Tuple[Path, Optional[Path]]:
    target = ensure_dir(out_dir)
    html_path = target / "report.html"
    write_text(html_path, report.html)
    pdf_path: Optional[Path] = None
    if report.pdf_bytes is not None:
        pdf_path = target / "report.pdf"
        pdf_path.write_bytes(report.pdf_bytes)
    return html_path, pdf_path


def _styled_table_html(comparison_df: pd.DataFrame) -> str:
    if comparison_df.empty:
        return "<p>No methods evaluated.</p>"
    df = comparison_df.copy()
    metric_cols = [c for c in df.columns if c != "method"]

    styler = df.style
    styler = styler.format(precision=4, na_rep="-")
    styler = styler.set_properties(**{"text-align": "center", "padding": "4px"})
    styler = styler.set_table_styles([{"selector": "th", "props": [("text-align", "center"), ("padding", "4px")]}])

    for col in metric_cols:
        if col not in df.columns:
            continue
        numeric = pd.to_numeric(df[col], errors="coerce")
        if numeric.notna().sum() == 0:
            continue
        lo = float(numeric.min())
        hi = float(numeric.max())
        if abs(hi - lo) <= 1e-12:
            continue
        direction = metric_direction(col)

        def color_func(v: Any, _lo: float = lo, _hi: float = hi, _dir: str = direction) -> str:
            try:
                x = float(v)
            except Exception:
                return ""
            if not np.isfinite(x):
                return ""
            if (not np.isfinite(_lo)) or (not np.isfinite(_hi)) or abs(_hi - _lo) <= 1e-12:
                return ""
            t = (x - _lo) / (_hi - _lo)
            if not np.isfinite(t):
                return ""
            if _dir == "low":
                t = 1.0 - t
            t = max(0.0, min(1.0, t))
            red = int((1.0 - t) * 248 + t * 220)
            green = int((1.0 - t) * 230 + t * 248)
            blue = int((1.0 - t) * 230 + t * 220)
            return f"background-color: rgb({red},{green},{blue});"

        styler = _styler_map_compat(styler, color_func, subset=[col])

    if "method" in df.columns:
        baseline_mask = df["method"].astype(str) == "baseline"
        baseline_idx = list(df[baseline_mask].index)
        if baseline_idx:
            styler = styler.set_properties(subset=pd.IndexSlice[baseline_idx, :], **{"font-weight": "bold"})

    rename = {
        c: f"<span title='{metric_description(c)}'>{c}</span>"
        for c in df.columns
    }
    styler = styler.relabel_index(list(rename.values()), axis=1)
    return styler.to_html(escape=False)


def _styler_map_compat(styler: Any, func: Any, *, subset: list[str]) -> Any:
    if hasattr(styler, "map"):
        return styler.map(func, subset=subset)
    if hasattr(styler, "applymap"):
        return styler.applymap(func, subset=subset)
    raise RuntimeError("Unsupported pandas Styler API: expected map() or applymap()")


def _render_html(
    *,
    context: Dict[str, Any],
    comparison_df: pd.DataFrame,
    recommended_method: Optional[str],
    recommendation_reason: str,
    clinical_text_value: str,
    policy_text_value: str,
    ml_text_value: str,
    radar_html: str,
    radar_clinical_html: str,
    radar_fairness_html: str,
    radar_ml_html: str,
    tradeoff_html: str,
) -> str:
    table_html = _styled_table_html(comparison_df)
    template = Template(
        """
<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>Fairness Adjustment Report</title>
  <style>
    body { font-family: Georgia, 'Times New Roman', serif; margin: 20px; color: #202224; }
    h1, h2, h3 { color: #1f3b4d; margin-top: 18px; }
    .card { border: 1px solid #d6dce0; border-radius: 8px; padding: 10px; margin-bottom: 12px; }
    table { border-collapse: collapse; width: 100%; font-size: 12px; }
    th, td { border: 1px solid #d6dce0; padding: 4px; text-align: center; }
    th { background: #f2f5f7; }
    .plot { border: 1px solid #dfe5ea; border-radius: 8px; padding: 8px; margin-bottom: 10px; }
  </style>
</head>
<body>
  <h1>Fairness Adjustment Lab Report</h1>
  <div class="card">
    <strong>Dataset label:</strong> {{ context.dataset_label }}<br />
    <strong>Data description:</strong> {{ context.data_description }}<br />
    <strong>Outcome description:</strong> {{ context.outcome_description }}
  </div>

  <h2>Clinical Interpretation</h2>
  <div class="card">{{ clinical_text_value }}</div>

  <h2>Policy Interpretation</h2>
  <div class="card">{{ policy_text_value }}</div>

  <h2>General ML Interpretation</h2>
  <div class="card">{{ ml_text_value }}</div>

  <h2>Recommendation</h2>
  <div class="card">
    <strong>Recommended method:</strong> {{ recommended_method }}<br />
    <strong>Reason:</strong> {{ recommendation_reason }}
  </div>

  <h2>Method Comparison</h2>
  {{ table_html | safe }}

  <h2>Tradeoff Plot (DP vs AUROC)</h2>
  <div class="plot">{{ tradeoff_html | safe }}</div>

  <h2>Radar Plots</h2>
  <h3>All Metrics</h3>
  <div class="plot">{{ radar_html | safe }}</div>
  <h3>Clinical</h3>
  <div class="plot">{{ radar_clinical_html | safe }}</div>
  <h3>Fairness</h3>
  <div class="plot">{{ radar_fairness_html | safe }}</div>
  <h3>ML</h3>
  <div class="plot">{{ radar_ml_html | safe }}</div>
</body>
</html>
        """
    )
    return template.render(
        context=context,
        table_html=table_html,
        recommended_method=recommended_method or "N/A",
        recommendation_reason=recommendation_reason,
        clinical_text_value=clinical_text_value,
        policy_text_value=policy_text_value,
        ml_text_value=ml_text_value,
        radar_html=radar_html,
        radar_clinical_html=radar_clinical_html,
        radar_fairness_html=radar_fairness_html,
        radar_ml_html=radar_ml_html,
        tradeoff_html=tradeoff_html,
    )


def _plot_html(fig: Any) -> str:
    if fig is None:
        return "<p>Plot unavailable for current data.</p>"
    if PLOTLY_IO is None:
        return "<p>Plot rendering unavailable (plotly not installed).</p>"
    return PLOTLY_IO.to_html(fig, include_plotlyjs="cdn", full_html=False)


def _render_pdf(
    *,
    context: Dict[str, Any],
    recommended_method: Optional[str],
    recommendation_reason: str,
    clinical_text_value: str,
    policy_text_value: str,
    ml_text_value: str,
) -> Optional[bytes]:
    if RL_CANVAS is None or RL_LETTER is None:
        return None

    from io import BytesIO

    buf = BytesIO()
    c = RL_CANVAS.Canvas(buf, pagesize=RL_LETTER)
    _, height = RL_LETTER
    y = height - 50

    def line(text: str, step: int = 14) -> None:
        nonlocal y
        c.drawString(40, y, text[:140])
        y -= step

    line("Fairness Adjustment Lab Report", step=20)
    line(f"Dataset label: {context.get('dataset_label', '')}")
    line(f"Data description: {context.get('data_description', '')}")
    line(f"Outcome description: {context.get('outcome_description', '')}", step=20)
    line("Clinical interpretation:")
    line(clinical_text_value, step=20)
    line("Policy interpretation:")
    line(policy_text_value, step=20)
    line("General ML interpretation:")
    line(ml_text_value, step=20)
    line(f"Recommended method: {recommended_method or 'N/A'}")
    line(f"Reason: {recommendation_reason}")

    c.showPage()
    c.save()
    return buf.getvalue()
