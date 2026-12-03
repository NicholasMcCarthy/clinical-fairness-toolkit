"""HTML report renderer for clinical fairness evidence bundles.

Generates a compact, modern, self-contained HTML report (no external CSS
or JS).  Plots are embedded as base64 PNGs.  Framework evidence maps are
rendered as a checklist with status, origin, report location and resolved
output value for each item.
"""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Any, Dict, List, Optional

from jinja2 import Template

from cft.reporting import plots
from cft.reporting.evidence import (
    EVIDENCE_COMPUTED,
    EVIDENCE_DECLARED,
    EVIDENCE_EXPERT_REQUIRED,
    EVIDENCE_NOT_APPLICABLE,
    EVIDENCE_NOT_ASSESSABLE,
    EVIDENCE_PARTIAL,
    STATUS_DISPLAY,
    EvidenceBundle,
    FrameworkItem,
)
from cft.utils.io import ensure_dir, write_json, write_text


# ---------------------------------------------------------------------------
# Status badge CSS classes
# ---------------------------------------------------------------------------

STATUS_CSS = {
    EVIDENCE_COMPUTED: "b-complete",
    EVIDENCE_PARTIAL: "b-partial",
    EVIDENCE_DECLARED: "b-declared",
    EVIDENCE_EXPERT_REQUIRED: "b-expert",
    EVIDENCE_NOT_ASSESSABLE: "b-missing",
    EVIDENCE_NOT_APPLICABLE: "b-na",
}

FRAMEWORK_DISPLAY = {
    "tripod_ai": "TRIPOD+AI",
    "probast_ai": "PROBAST+AI",
    "future_ai": "FUTURE-AI",
    "decide_ai": "DECIDE-AI",
    "spirit_ai": "SPIRIT-AI",
    "consort_ai": "CONSORT-AI",
}

# Column display labels for subgroup tables
_COL_LABELS = {
    "n": "N", "events": "Events", "pos_rate": "Selection",
    "tpr": "Sensitivity", "fpr": "FPR", "precision": "PPV",
    "tnr": "Specificity", "accuracy": "Accuracy", "brier": "Brier",
    "ece": "ECE", "calib_slope": "Calib. slope",
}
_SUBGROUP_COLS = ["n", "events", "tpr", "fpr", "precision", "tnr",
                  "pos_rate", "brier", "ece", "calib_slope"]

_GAP_LABELS = {
    "dp_gap": "Demographic parity gap", "eopp_gap": "Equal-opportunity gap",
    "eodds_gap": "Equalized-odds gap", "precision_gap": "PPV gap",
    "specificity_gap": "Specificity gap", "group_ece_gap": "Calibration (ECE) gap",
    "worst_group_accuracy": "Worst-group accuracy",
    "worst_group_ece": "Worst-group ECE",
    "mean_prediction_gap": "Mean prediction difference",
}
_HEADLINE_GAPS = ["eopp_gap", "dp_gap", "eodds_gap", "specificity_gap",
                  "precision_gap", "group_ece_gap", "worst_group_accuracy"]


def _fmt(v: Any, nd: int = 3) -> str:
    if v is None:
        return "—"
    try:
        f = float(v)
    except (TypeError, ValueError):
        return str(v)
    if f != f:  # NaN
        return "—"
    return f"{f:.{nd}f}"


def _fmt_int(v: Any) -> str:
    if v is None:
        return "—"
    try:
        return str(int(v))
    except (TypeError, ValueError):
        return str(v)


# ---------------------------------------------------------------------------
# Template (compact, modern, self-contained)
# ---------------------------------------------------------------------------

_TEMPLATE_STR = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>Clinical Fairness Report — {{ b.project_name or b.dataset_name }}</title>
<style>
  :root{
    --bg:#f6f7f9; --card:#ffffff; --ink:#1e293b; --muted:#64748b;
    --line:#e5e8ec; --line2:#eef1f4; --brand:#2563eb; --brand-d:#1d4ed8;
    --good:#16a34a; --warn:#ea580c; --bad:#dc2626; --info:#0891b2;
    --radius:10px; --user-input:#2463a6;
  }
  *{box-sizing:border-box;}
  html{scroll-behavior:smooth;}
  body{
    font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,Helvetica,Arial,sans-serif;
    margin:0;background:var(--bg);color:var(--ink);font-size:13px;line-height:1.5;
  }
  body.font-consolas,body.font-hybrid{
    font-family:Consolas,'Cascadia Mono','Liberation Mono',monospace;
    line-height:1.6;
  }
  h1,h2,h3,.lbl{
    font-family:'Segoe UI',Roboto,Helvetica,Arial,sans-serif;
  }
  .user-input,.user-input code,code.user-input{
    font-family:'Segoe UI',Roboto,Helvetica,Arial,sans-serif;
    color:#2463a6;
  }
  .subgroup-comparison{display:grid;grid-template-columns:minmax(230px,.8fr) minmax(0,1.2fr);gap:16px;align-items:start;margin-top:12px;}
  .subgroup-comparison.no-plot{grid-template-columns:minmax(0,1fr);}
  .gap-table{font-size:11.5px;}
  .gap-table th:first-child{width:75%;}
  .subgroup-plot{min-width:0;}
  .subgroup-plot img{width:100%;max-width:520px;}
  @media(max-width:760px){.subgroup-comparison{grid-template-columns:1fr;}.subgroup-plot{max-width:520px;margin:auto;}}
  .kv dd{min-width:0;overflow-wrap:anywhere;}
  .wrap{max-width:1040px;margin:0 auto;padding:22px 20px 60px;}
  header.top{margin-bottom:14px;}
  h1{font-size:22px;margin:0 0 2px;letter-spacing:-.01em;}
  .sub{color:var(--muted);font-size:12px;}
  h2{font-size:15px;margin:26px 0 10px;padding-bottom:5px;border-bottom:1px solid var(--line);
     letter-spacing:-.01em;display:flex;align-items:center;gap:8px;}
  h2 .num{display:inline-flex;align-items:center;justify-content:center;
     width:20px;height:20px;background:var(--brand);color:#fff;border-radius:6px;
     font-size:11px;font-weight:700;}
  h3{font-size:13px;margin:14px 0 6px;color:var(--ink);}
  .disc{background:#fffbeb;border:1px solid #fde68a;border-radius:var(--radius);
     padding:9px 13px;font-size:11.5px;color:#78350f;margin:12px 0 18px;}
  .card{background:var(--card);border:1px solid var(--line);border-radius:var(--radius);
     padding:14px 16px;margin-bottom:12px;box-shadow:0 1px 2px rgba(16,24,40,.04);}
  .lbl{font-size:10.5px;font-weight:700;color:var(--muted);text-transform:uppercase;
     letter-spacing:.6px;margin-bottom:8px;}
  /* KPI grid */
  .kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(120px,1fr));gap:10px;}
  .kpi{background:var(--card);border:1px solid var(--line);border-radius:var(--radius);
     padding:11px 13px;box-shadow:0 1px 2px rgba(16,24,40,.04);}
  .kpi .v{font-size:20px;font-weight:700;letter-spacing:-.02em;}
  .kpi .k{font-size:11px;color:var(--muted);margin-top:1px;}
  .kpi .hint{font-size:10px;color:var(--muted);margin-top:3px;}
  .kpi.good{border-left:3px solid var(--good);}
  .kpi.warn{border-left:3px solid var(--warn);}
  .kpi.info{border-left:3px solid var(--info);}
  .kpi.brand{border-left:3px solid var(--brand);}
  /* tables */
  table{border-collapse:collapse;width:100%;font-size:12px;}
  th,td{border-bottom:1px solid var(--line2);padding:6px 9px;text-align:left;}
  thead th{background:#f8fafc;color:var(--muted);font-weight:600;font-size:11px;
     text-transform:uppercase;letter-spacing:.4px;border-bottom:1px solid var(--line);}
  td.num,th.num{text-align:right;font-variant-numeric:tabular-nums;}
  tbody tr:hover{background:#fafcff;}
  .kv{display:grid;grid-template-columns:170px 1fr;gap:2px 12px;font-size:12.5px;}
  .kv-row{display:contents;}
  .kv dt{color:var(--muted);}
  .kv dd{margin:0;}
  /* two-column plot layout */
  .row{display:grid;grid-template-columns:1fr 1fr;gap:12px;}
  @media(max-width:760px){.row{grid-template-columns:1fr;}}
  .plot-card{background:var(--card);border:1px solid var(--line);border-radius:var(--radius);
     padding:10px;box-shadow:0 1px 2px rgba(16,24,40,.04);}
  /* badges */
  .badge{display:inline-block;padding:2px 8px;border-radius:999px;font-size:10.5px;
     font-weight:600;white-space:nowrap;}
  .b-complete{background:#dcfce7;color:#166534;}
  .b-partial{background:#fef3c7;color:#92400e;}
  .b-declared{background:#dbeafe;color:#1e40af;}
  .b-expert{background:#ffedd5;color:#9a3412;}
  .b-missing{background:#fee2e2;color:#991b1b;}
  .b-na{background:#f1f5f9;color:#475569;}
  .tag{display:inline-block;padding:1px 7px;border-radius:6px;font-size:10px;
     font-weight:600;background:#eef2ff;color:#3730a3;margin-left:6px;}
  .note{font-size:11px;color:var(--muted);margin-top:8px;}
  td.metric-best{color:#14532d;background:#dcfce7;font-weight:700;}
  td.metric-worst{color:#7f1d1d;background:#fee2e2;font-weight:700;}
  .mitigation-table td:first-child{overflow-wrap:anywhere;}
  .tradeoff-panel{margin-top:12px;}
  .warnbox{background:#fff7ed;border:1px solid #fed7aa;border-radius:8px;
     padding:7px 11px;font-size:11.5px;margin-bottom:6px;color:#7c2d12;}
  ul.clean{margin:4px 0;padding-left:18px;}
  ul.clean li{margin-bottom:3px;}
  /* TOC */
  nav.toc{background:var(--card);border:1px solid var(--line);border-radius:var(--radius);
     padding:10px 14px;margin-bottom:16px;columns:2;column-gap:24px;font-size:12px;}
  nav.toc a{color:var(--brand-d);text-decoration:none;}
  nav.toc a:hover{text-decoration:underline;}
  nav.toc ol{margin:0;padding-left:18px;}
  nav.toc li{margin-bottom:3px;break-inside:avoid;}
  .legend{display:flex;flex-wrap:wrap;gap:6px;margin-bottom:10px;}
  footer{margin-top:26px;text-align:center;color:var(--muted);font-size:10.5px;}
  code{
    font-family:Consolas,'Cascadia Mono','Liberation Mono',monospace;
    color:#1e293b;background:transparent;padding:0;font-size:11px;
  }
  @media print{
    @page{
      size:A4;margin:12mm 12mm 16mm;
      @bottom-left{content:"clinical-fairness-toolkit v{{ toolkit_version }}";font-family:Consolas,monospace;font-size:8.5px;color:#64748b;}
      @bottom-right{content:"Page " counter(page) " / " counter(pages);font-family:Consolas,monospace;font-size:8.5px;color:#64748b;}
    }
    *{-webkit-print-color-adjust:exact;print-color-adjust:exact;}
    body{background:#fff;font-size:11px;}
    .wrap{max-width:none;padding:0;}
    .card,.kpi,.plot-card{box-shadow:none;background:#fff;border:1px solid #e5e8ec;border-radius:8px;}
    .kpi.brand{border-left:3px solid #2563eb;}
    .kpi.good{border-left:3px solid #16a34a;}
    .kpi.warn{border-left:3px solid #ea580c;}
    .kpi.info{border-left:3px solid #0891b2;}
    .kpi,.plot-card,tr{break-inside:avoid;}
    .card,table,.disc{break-inside:avoid;page-break-inside:avoid;}
    /* Long evidence maps cannot fit a page; repeat headers and retain rows. */
    .framework-card,.framework-card table{break-inside:auto;page-break-inside:auto;}
    h2,h3{break-after:avoid;}
    h2{display:block;}
    .kpis{display:flex;flex-wrap:wrap;gap:8px;}
    .kpi{width:calc(25% - 8px);margin-bottom:8px;}
    .row{display:block;}
    .row>.card,.row>.plot-card{margin-bottom:12px;}
    .kv{display:block;font-size:10.5px;}
    .kv-row{display:table;width:100%;table-layout:fixed;break-inside:avoid;}
    .kv dt,.kv dd{display:table-cell;vertical-align:top;padding-bottom:4px;}
    .kv dt{width:142px;padding-right:12px;}
    .kv dd{margin:0;}
    h2 .num{display:inline-block;background:#2563eb;color:#fff;border-radius:6px;text-align:center;line-height:20px;margin-right:8px;}
    #model+.card,#provenance+.card,#limitations+.card,#limitations+.card+.card{break-inside:avoid;}
    footer{display:none;}
    .plot-card img{max-height:100mm;}
    .tradeoff-panel img{max-height:none;}
    .subgroup-comparison{display:table;width:100%;table-layout:fixed;break-inside:avoid;}
    .gap-panel{display:table-cell;width:40%;padding-right:12px;vertical-align:top;}
    .subgroup-plot{display:table-cell;width:60%;vertical-align:top;}
    .subgroup-plot img{max-height:70mm;}
    .gap-table{font-size:9px;}
    table{font-size:9.5px;}
    th,td{padding:5px;overflow-wrap:anywhere;}
    thead{display:table-header-group;}
    thead th{font-size:9px;letter-spacing:0;}
    .badge{white-space:normal;font-size:8.5px;padding:2px 4px;}
    .note{font-size:9px;}
    code{overflow-wrap:anywhere;}
    nav.toc{display:none;}
  }
</style>
</head>
<body class="font-{{ report_font }}">
<div class="wrap">

<header class="top">
  <div class="sub">clinical-fairness-toolkit · v{{ toolkit_version }}</div>
  <h1>Clinical Fairness Report</h1>
  <div class="sub">
    <span class="user-input">{{ b.project_name or b.dataset_name }}</span>
    {% if b.dataset_name %} · dataset: <code class="user-input">{{ b.dataset_name }}{{ "/" ~ b.dataset_variant if b.dataset_variant }}</code>{% endif %}
    {% if b.run_id %} · run <code>{{ b.run_id }}</code>{% endif %}
    {% if b.timestamp %} · {{ b.timestamp }}{% endif %}
  </div>
</header>

{% macro annotations(section) -%}
{% for n in report_notes.get(section, []) %}
{% if n.details %}<details class="card" data-note-category="{{ n.category }}" data-note-source="{{ n.source }}"><summary>{{ n.text }}</summary><dl class="kv">
{% for key,value in n.details.items() %}<dt>{{ key }}</dt><dd{% if n.category == 'user_input' %} class="user-input"{% endif %}>{{ value }}</dd>{% endfor %}</dl></details>
{% else %}<div class="{{ 'disc' if section == 'banner' else 'warnbox' if n.severity == 'warning' else 'note' }}{% if n.category == 'user_input' %} user-input{% endif %}" data-note-category="{{ n.category }}" data-note-source="{{ n.source }}">{{ n.text }}</div>{% endif %}
{% endfor %}
{%- endmacro %}
{{ annotations('banner') }}
{% if report_notices %}<details class="card"><summary>Supplied analysis notes</summary>{% for notice in report_notices %}<p class="user-input" data-note-category="user_input" data-note-source="configuration.reporting.report.notices">{{ notice }}</p>{% endfor %}</details>{% endif %}

<nav class="toc">
<ol>
  <li><a href="#summary">Executive summary</a></li>
  <li><a href="#context">Intended use &amp; context</a></li>
  <li><a href="#data">Data &amp; cohort</a></li>
  <li><a href="#model">Model specification</a></li>
  <li><a href="#performance">Overall performance</a></li>
  <li><a href="#subgroups">Subgroup performance &amp; fairness</a></li>
  <li><a href="#utility">Clinical utility</a></li>
  {% if b.mitigation_results or native_posthoc %}<li><a href="#mitigation">Mitigation &amp; trade-offs</a></li>{% endif %}
  {% if framework_items %}<li><a href="#framework">Framework evidence map</a></li>{% endif %}
  <li><a href="#limitations">Limitations &amp; warnings</a></li>
  <li><a href="#provenance">Provenance</a></li>
</ol>
</nav>

<!-- Executive summary -->
<h2 id="summary"><span class="num">1</span> Executive summary</h2>
{% if audit_mode %}<div class="warnbox" data-note-category="method_use" data-note-source="cft.audit_coverage">
<strong>{{ 'Dataset-only descriptive audit' if audit_mode == 'descriptive' else 'Partial audit' }}</strong>.
{{ b.n_test }} records; {{ coverage.get('observed_outcomes', 0) }} observed outcome records;
{{ coverage.get('predicted_rows', 0) }} usable predictions; {{ coverage.get('paired_rows', 0) }} outcome/prediction pairs.
Unavailable metrics are marked below with reasons. No predictive model or preprocessing was fitted in this audit.
</div>{% endif %}
<div class="kpis">
  {% for k in kpis %}
  <div class="kpi {{ k.tone }}">
    <div class="v">{{ k.value }}</div>
    <div class="k">{{ k.label }}</div>
    {% if k.hint %}<div class="hint">{{ k.hint }}</div>{% endif %}
  </div>
  {% endfor %}
</div>
{{ annotations('summary') }}

<!-- Context -->
<h2 id="context"><span class="num">2</span> Intended use &amp; context</h2>
<div class="card">
  <dl class="kv">
    {% if b.intended_use %}<div class="kv-row"><dt>Intended use</dt><dd class="user-input">{{ b.intended_use }}</dd></div>{% endif %}
    {% if b.target_population %}<div class="kv-row"><dt>Target population</dt><dd class="user-input">{{ b.target_population }}</dd></div>{% endif %}
    {% if b.clinical_setting %}<div class="kv-row"><dt>Clinical setting</dt><dd class="user-input">{{ b.clinical_setting }}</dd></div>{% endif %}
    {% if b.prediction_horizon %}<div class="kv-row"><dt>Prediction horizon</dt><dd class="user-input">{{ b.prediction_horizon }}</dd></div>{% endif %}
    {% if b.decision_consequence %}<div class="kv-row"><dt>Decision consequence</dt><dd class="user-input">{{ b.decision_consequence }}</dd></div>{% endif %}
    {% if b.intended_users %}<div class="kv-row"><dt>Intended users</dt><dd class="user-input">{{ b.intended_users | join(', ') }}</dd></div>{% endif %}
    {% if not b.intended_use and not b.target_population %}<div class="kv-row"><dt>Context</dt><dd>Not supplied.</dd></div>{% endif %}
  </dl>
</div>
{% if attestation_rows %}
<div class="card">
  <div class="lbl">User attestations</div>
  <dl class="kv">
    {% for k, v in attestation_rows %}<div class="kv-row"><dt>{{ k }}</dt><dd class="user-input">{{ v }}</dd></div>{% endfor %}
  </dl>
</div>
{% endif %}

<!-- Data -->
{{ annotations('context') }}
<h2 id="data"><span class="num">3</span> Data &amp; cohort</h2>
{% if b.task_analysis.get('audit_input_contract') %}
<div class="card"><div class="lbl">Supplied audit inputs</div>
  <p>{% if audit_mode == 'descriptive' %}Dataset records: {{ b.n_test }}. No model evaluated.{% else %}Supplied evaluation records: {{ b.n_test }}; calibration: {{ b.n_val }}. Model training cohort: not supplied.{% endif %}</p>
  <table><thead><tr><th>Group ({{ b.sensitive_attribute }})</th><th>N</th></tr></thead><tbody>
  {% for name, info in b.group_counts.items() %}<tr><td>{{ name }}</td><td>{{ info.n }}</td></tr>{% endfor %}
  </tbody></table>
</div>
{% elif is_native %}
<div class="card"><div class="lbl">{{ b.task_type }} cohort</div>
  <p>Training: {{ b.n_train }}; validation: {{ b.n_val }}; test: {{ b.n_test }}.</p>
  <table><thead><tr><th>Measure</th><th>Value</th></tr></thead><tbody>
  {% for row in b.task_analysis.cohort_rows %}<tr><td>{{ row.label }}</td><td>{{ row.value }}</td></tr>{% endfor %}
  </tbody></table>
</div>
{% else %}
<div class="row">
  <div class="card">
    <div class="lbl">Splits</div>
    <table>
      <thead><tr><th>Split</th><th class="num">N</th><th class="num">{{ 'Estimated horizon risk' if is_survival else 'Prevalence' }}</th></tr></thead>
      <tbody>
        {% if is_survival %}<tr><td>Training</td><td class="num">{{ b.n_train }}</td><td class="num">{{ prev_train }}</td></tr>{% endif %}
        <tr><td>Validation</td><td class="num">{{ b.n_val }}</td><td class="num">{{ prev_val }}</td></tr>
        <tr><td>Test</td><td class="num">{{ b.n_test }}</td><td class="num">{{ prev_test }}</td></tr>
      </tbody>
    </table>

  </div>
  <div class="card">
    <div class="lbl">Test-set groups ({{ b.sensitive_attribute or 'sensitive attribute' }})</div>
    <table>
      <thead><tr><th>Group</th><th class="num">N</th><th class="num">{{ 'Events by horizon' if is_survival else 'Events' }}</th><th class="num">{{ 'Horizon risk' if is_survival else 'Prev.' }}</th></tr></thead>
      <tbody>
        {% for g in group_rows %}
        <tr><td>{{ g.name }}</td><td class="num">{{ g.n }}</td><td class="num">{{ g.events }}</td><td class="num">{{ g.prev }}</td></tr>
        {% endfor %}
      </tbody>
    </table>
  </div>
</div>
{% endif %}

{{ annotations('data') }}
<!-- Model -->
{% if is_survival %}
<div class="card"><div class="lbl">Survival cohort and follow-up</div>
  <table><thead><tr><th>Measure</th><th>Value</th></tr></thead><tbody>
  {% for row in b.survival_analysis.cohort_rows %}<tr><td>{{ row.label }}</td><td>{{ row.value }}</td></tr>{% endfor %}
  </tbody></table>
</div>
{% if plot_survival %}<div class="plot-card">{{ plot_survival | safe }}</div>{% endif %}
{% endif %}
{% if descriptive %}
<div class="card"><div class="lbl">Resolved input roles</div><table><thead><tr><th>Role</th><th>Column</th><th>Observed values</th><th>Status</th></tr></thead><tbody>
{% for row in b.task_analysis.input_roles %}<tr><td>{{ row.role }}</td><td class="user-input">{{ row.column or 'Not supplied' }}</td><td>{{ b.n_test-row.missing_n }}</td><td>{{ 'Column present' if row.present else 'Unavailable' }}</td></tr>{% endfor %}
</tbody></table>
{% if b.task_analysis.classes %}<p>Outcome classes: {{ b.task_analysis.classes|join(', ') }}{% if b.task_analysis.positive_class is not none %}; positive class: {{ b.task_analysis.positive_class }}{% endif %}.</p>{% endif %}
</div>
<div class="card"><div class="lbl">Observed dataset summaries</div>
<p>Outcome records observed: {{ descriptive.overall.outcomes_observed }}; missing: {{ descriptive.overall.outcomes_missing }}. {{ descriptive.overall_summary }}</p>
<p class="note">{{ 'Means and proportions use supplied weights. ' if descriptive.weighted else '' }}{{ descriptive.quantile_method }}. Outcome distributions describe this dataset; they are not model fairness estimates.</p></div>
{% for a in descriptive.groups %}<div class="card"><h3>{{ a.attribute }} <span class="tag">{{ a.kind }}</span></h3>
<table><thead><tr><th>Group</th><th>N</th><th>{{ 'Weighted share' if descriptive.weighted else 'Share' }}</th><th>Outcome observed</th><th>Predictions</th><th>Observed outcome summary</th></tr></thead><tbody>
{% for row in a.rows %}<tr><td>{{ row.name }}</td><td>{{ row.n }}</td><td>{{ row.share_display }}</td><td>{{ row.outcomes_observed }}</td><td>{{ row.predictions_available }}</td><td>{{ row.summary }}</td></tr>{% endfor %}
</tbody></table></div>{% endfor %}
<div class="card"><div class="lbl">Column completeness</div><table><thead><tr><th>Column</th><th>Observed</th><th>Missing</th><th>Distinct observed values</th></tr></thead><tbody>
{% for row in descriptive.missingness %}<tr><td>{{ row.column }}</td><td>{{ row.observed_n }}</td><td>{{ row.missing_n }}</td><td>{{ row.unique_n }}</td></tr>{% endfor %}
</tbody></table></div>
{% endif %}
{% if plot_native %}<div class="plot-card">{{ plot_native | safe }}</div>{% endif %}
<h2 id="model"><span class="num">4</span> Model specification</h2>
{% if audit_mode == 'descriptive' %}<p>No model was evaluated in this dataset-only audit.</p>{% else %}
<div class="card">
  <dl class="kv">
    <div class="kv-row"><dt>Model type</dt><dd class="user-input">{{ b.model_type or 'Not recorded' }}</dd></div>
    <div class="kv-row"><dt>Hyperparameters</dt><dd{% if b.model_selection.get('recorded_by') != 'cft.runtime.model_selection' %} class="user-input"{% endif %}><code>{{ b.model_params or 'Not recorded' }}</code></dd></div>
    <div class="kv-row"><dt>{{ 'Output calibration' if b.task_type == 'regression' else 'Probability calibration' }}</dt><dd class="user-input">{{ calibration_label }}</dd></div>
    <div class="kv-row"><dt>Sensitive attribute in features</dt><dd class="user-input">{{ "Not recorded" if b.include_sensitive_in_model is none else "Yes" if b.include_sensitive_in_model else "No" }}</dd></div>
    <div class="kv-row"><dt>Threshold strategy</dt><dd><span class="user-input">{{ b.threshold_strategy or 'Not recorded' }}</span>{% if not is_native and b.threshold_value is not none %} (operating point = <span{% if b.threshold_strategy == 'fixed' %} class="user-input"{% endif %}>{{ thr }}</span>){% endif %}</dd></div>
  </dl>
</div>

<!-- Overall performance -->
{% endif %}
{% if include_analysis_details and is_survival and (b.survival_analysis.coefficient_rows or b.survival_analysis.ph_diagnostic) %}<div class="card"><div class="lbl">{{ 'Model coefficients and diagnostics' if b.survival_analysis.coefficient_rows else 'Survival model diagnostics' }}</div>
  {% if b.survival_analysis.coefficient_rows %}
  <table><thead><tr><th>Predictor</th><th class="num">Coefficient</th><th class="num">Hazard ratio</th><th class="num">95% HR interval</th></tr></thead><tbody>
  {% for row in b.survival_analysis.coefficient_rows %}<tr><td>{{ row.name }}</td><td class="num">{{ row.coef }}</td><td class="num">{{ row.hr }}</td><td class="num">{{ row.interval }}</td></tr>{% endfor %}
  </tbody></table>
  {% endif %}
  <div class="note">{{ b.survival_analysis.ph_diagnostic }}</div>
</div>{% endif %}
{{ annotations('model') }}
{% if audit_mode and b.task_analysis.get('method_status') %}<div class="card"><div class="lbl">Audit and requested-method status</div>
<table><thead><tr><th>Method</th><th>Status</th><th>Reason</th></tr></thead><tbody>
{% for row in b.task_analysis.method_status %}<tr><td>{{ row.method }}</td><td>{{ row.status }}</td><td>{{ row.get('reason','') }}</td></tr>{% endfor %}
</tbody></table></div>{% endif %}
{% if include_analysis_details and b.model_selection %}
<details class="card" data-note-category="{{ 'method_use' if b.model_selection.get('recorded_by') == 'cft.runtime.model_selection' else 'user_input' }}" data-note-source="model_selection">
<summary>Parameter search candidates</summary>
<table><thead><tr><th>Candidate</th><th>Parameters</th><th>{{ b.model_selection.objective }}</th><th>Status / diagnostics</th></tr></thead><tbody>
{% for row in b.model_selection.candidate_results %}<tr{% if row.candidate == b.model_selection.selected_candidate %} style="font-weight:600"{% endif %}>
<td>{{ row.candidate }}{% if row.candidate == b.model_selection.selected_candidate %} (selected){% endif %}</td><td><code>{{ row.params }}</code></td><td>{{ row.get('score', '—') }}</td><td>{{ row.status }}{% if row.get('reason') %}: {{ row.reason }}{% endif %}{% if row.get('warnings') %}<details><summary>Fit warnings</summary>{{ row.warnings | join('; ') }}</details>{% endif %}</td></tr>{% endfor %}
</tbody></table></details>
{% endif %}
<h2 id="performance"><span class="num">5</span> {{ 'Metric availability' if audit_mode == 'descriptive' else 'Overall performance' }}</h2>
{% if b.task_analysis.get('regression_diagnostics', {}).get('references') %}
<div class="card"><div class="lbl">Reference predictors</div>
<table><thead><tr><th>Reference</th><th>Fitted using</th><th class="num">MAE</th><th class="num">RMSE</th><th class="num">R²</th></tr></thead><tbody>
{% for row in b.task_analysis.regression_diagnostics.references %}
<tr><td>{{ row.label }}</td><td>{{ row.fit_partition }}</td><td class="num">{{ '%.3f'|format(row.mae) }}</td><td class="num">{{ '%.3f'|format(row.rmse) }}</td><td class="num">{{ '%.3f'|format(row.r2) if row.r2 is not none else '—' }}</td></tr>
{% endfor %}</tbody></table></div>
{% endif %}
{% if perf_rows %}<div class="card">
  <table>
    <thead><tr><th>Metric</th><th class="num">Value</th><th>Notes</th></tr></thead>
    <tbody>
      {% for m in perf_rows %}
<tr><td>{{ m.label }}</td><td class="num">{{ m.value }}</td><td class="note" style="margin:0">{{ m.note }}</td></tr>
      {% endfor %}
    </tbody>
  </table>
</div>{% endif %}
{% if availability_summary %}<div class="card"><div class="lbl">Unavailable evidence — reasons</div><table><thead><tr><th>Evidence</th><th>Reason</th></tr></thead><tbody>
{% for row in availability_summary %}<tr><td>{{ row.metrics|join(', ') }}</td><td>{{ row.reason }}</td></tr>{% endfor %}
</tbody></table></div>{% endif %}
{% if is_survival and b.survival_analysis.horizon_rows %}<div class="card"><div class="lbl">Horizon performance</div>
  <table><thead><tr><th>{{ b.survival_analysis.time_unit or "Time" }}</th><th class="num">Time-dependent AUC</th><th class="num">IPCW Brier</th><th class="num">Mean risk</th><th class="num">KM risk</th><th class="num">Early censored</th></tr></thead><tbody>
  {% for row in horizon_rows %}<tr><td>{{ row.horizon }}</td>{% for key in ['auc','brier','mean_risk','km_risk','early_censored'] %}<td class="num">{{ row[key] }}</td>{% endfor %}</tr>{% endfor %}
  </tbody></table>
</div>{% endif %}
{% if plot_calibration or plot_dca %}
<div class="row">
  {% if plot_calibration %}<div class="plot-card">{{ plot_calibration | safe }}
    {{ annotations('calibration') }}</div>{% endif %}
  {% if plot_dca %}<div class="plot-card">{{ plot_dca | safe }}
</div>{% endif %}
</div>
{% endif %}

{{ annotations('performance') }}
<!-- Subgroups -->
<h2 id="subgroups"><span class="num">6</span> Subgroup performance &amp; fairness</h2>
{{ annotations('subgroups') }}
{% for s in subgroup_sections %}
<div class="card">
  <h3 style="margin-top:0">{{ s.attribute }} <span class="tag">{{ s.kind_label }}</span></h3>
  <div style="overflow-x:auto">
  <table>
    <thead><tr><th>Group</th>{% for c in s.columns %}<th class="num">{{ c }}</th>{% endfor %}</tr></thead>
    <tbody>
      {% for r in s.rows %}
      <tr><td>{{ r.name }}{% if r.small %} <span class="badge b-missing">small</span>{% endif %}</td>
        {% for v in r.cells %}<td class="num">{{ v }}</td>{% endfor %}</tr>
      {% endfor %}
    </tbody>
  </table>
  </div>
  <div class="subgroup-comparison{% if not s.plot %} no-plot{% endif %}">
    {% if s.gap_items %}<div class="gap-panel">
      <table class="gap-table">
        <thead><tr><th>Fairness measure</th><th class="num">Value</th></tr></thead>
        <tbody>{% for gi in s.gap_items %}<tr><td>{{ gi.label }}{% if gi.warning %} <span class="badge b-partial" title="{{ gi.warning }}">{{ 'small n' if gi.available else 'unavailable' }}</span>{% endif %}</td><td class="num">{{ gi.value }}</td></tr>{% endfor %}</tbody>
      </table>
    </div>{% endif %}
    {% if s.plot %}<div class="subgroup-plot">{{ s.plot | safe }}</div>{% endif %}
  </div>
  {% if s.small_group_warning %}<div class="warnbox" data-note-category="data_warning" data-note-source="subgroup_counts" style="margin-top:10px">{{ s.small_group_warning }}</div>{% endif %}
  {% if s.coverage %}<p class="note">{{ s.coverage }}</p>{% endif %}
  {% if s.unavailable %}<table><thead><tr><th>Unavailable metrics</th><th>Groups</th><th>Reason</th></tr></thead><tbody>
  {% for item in s.unavailable %}<tr><td>{{ item.metrics|join(', ') }}</td><td>{{ item.groups|join(', ') }}</td><td>{{ item.reason }}</td></tr>{% endfor %}
  </tbody></table>{% endif %}
</div>
{% endfor %}
{% if not subgroup_sections %}
<div class="card note">{{ 'Descriptive group summaries appear in Data & cohort. Predictive fairness was not assessed.' if audit_mode == 'descriptive' else 'No subgroup analyses available; see the unavailable-evidence reasons.' }}</div>
{% endif %}

<!-- Clinical utility -->
<h2 id="utility"><span class="num">7</span> Clinical utility</h2>
<div class="card">
  {% if has_utility %}<dl class="kv">
    {% if nb_model != '—' %}<dt>Net benefit (model)</dt><dd>{{ nb_model }} at threshold {{ thr }}</dd>{% endif %}
    {% if nb_treat_all != '—' %}<dt>Net benefit (treat all)</dt><dd>{{ nb_treat_all }}</dd>{% endif %}
  </dl>{% elif plot_dca %}<p>See decision curve.</p>{% else %}<p>Not estimated.</p>{% endif %}
  {{ annotations('utility') }}
</div>

<!-- Mitigation -->
{% if mitigation_rows %}
<h2 id="mitigation"><span class="num">8</span> Mitigation &amp; trade-offs</h2>
<div class="card">
  <div style="overflow-x:auto">
  <table class="mitigation-table">
    <thead><tr>
      <th>Method</th><th>Family</th><th class="num">AUROC ↑</th><th class="num">Sens. ↑</th>
      <th class="num">Spec. ↑</th><th class="num">PPV ↑</th><th class="num">NPV ↑</th>
      <th class="num">EOpp gap ↓</th><th class="num">DP gap ↓</th>
      <th class="num">Coverage ↑</th><th>Needs A</th>
    </tr></thead>
    <tbody>
      {% for m in mitigation_rows %}
      <tr {% if m.is_baseline %}style="font-weight:600;background:#f8fafc"{% endif %}>
        <td><strong>{{ m.plot_id }}</strong> {{ m.method }}</td><td class="note" style="margin:0">{{ m.family }}</td>
        {% for metric in ['auroc','recall','specificity','precision','npv','eopp_gap','dp_gap','coverage'] %}
        <td class="num {{ m.highlights.get(metric, '') }}">{{ m[metric] }}</td>
        {% endfor %}
        <td>{% if m.needs_a %}<span class="badge b-partial">Yes</span>{% else %}<span class="badge b-complete">No</span>{% endif %}</td>
      </tr>
      {% endfor %}
    </tbody>
  </table>
  </div>
  {{ annotations('mitigation') }}
</div>
{% if b.task_type in ['classification', 'binary'] and b.task_analysis.get('method_status') %}
<div class="card"><div class="lbl">Method execution and fitting details</div>
<table><thead><tr><th>Method</th><th>Status</th><th>Reason / fitting specification</th></tr></thead><tbody>
{% for state in b.task_analysis.method_status %}
<tr><td>{{ state.method }}</td><td>{{ state.status }}</td><td>{{ state.get('reason', '') }}
{% if state.get('params') %}<details><summary>Fitting details</summary>
<p class="user-input">Configured inputs: {{ b.resolved_config.reporting.get('method_configs', {}).get(state.method, {}) }}</p>
<pre>{{ state.params }}</pre></details>{% endif %}</td></tr>
{% endfor %}</tbody></table>
</div>
{% endif %}
{% if plot_tradeoff %}<div class="plot-card tradeoff-panel">{{ plot_tradeoff | safe }}

</div>{% endif %}
{% endif %}

{{ native_posthoc | safe }}

<!-- Framework map -->
{% if framework_items %}
<h2 id="framework"><span class="num">{{ '9' if has_mitigation else '8' }}</span> Framework evidence map: {{ framework_display }}</h2>
<div class="card framework-card">
  <div class="legend">
    <span class="badge b-complete">Computed evidence</span>
    <span class="badge b-partial">Partial</span>
    <span class="badge b-declared">Declared</span>
    <span class="badge b-expert">Expert Judgement Required</span>
    <span class="badge b-missing">Missing</span>
    <span class="badge b-na">Not Applicable</span>
  </div>
  <div style="overflow-x:auto">
  <table>
    <thead><tr>
      <th>Item</th><th>Requirement</th><th>Status</th><th>Origin</th>
      <th>Report location</th><th>Output</th>
    </tr></thead>
    <tbody>
      {% for it in framework_items %}
      <tr>
        <td><strong>{{ it.item_id }}</strong><br><span class="note" style="margin:0">{{ it.title }}</span></td>
        <td class="note" style="margin:0">{{ it.requirement }}</td>
        <td><span class="badge {{ status_css(it.evidence_status) }}">{{ it.status_label }}</span></td>
        <td class="note" style="margin:0">{{ it.origin }}</td>
        <td class="note" style="margin:0">{{ it.report_location }}</td>
        <td class="note{% if it.evidence_status == 'declared' %} user-input{% endif %}" style="margin:0">{{ it.output_value }}</td>
      </tr>
      {% endfor %}
    </tbody>
  </table>
  </div>
  <div class="legend" style="margin-top:12px">
    {% for s, c in framework_summary %}<span class="badge {{ status_css(s) }}">{{ status_label(s) }}: {{ c }}</span>{% endfor %}
  </div>

</div>
{% endif %}

<!-- Limitations -->
<h2 id="limitations"><span class="num">{{ lim_num }}</span> Limitations &amp; warnings</h2>
{{ annotations('limitations') }}

<!-- Provenance -->
<h2 id="provenance"><span class="num">{{ prov_num }}</span> Provenance</h2>
<div class="card">
  <dl class="kv">
    <div class="kv-row"><dt>Run ID</dt><dd><code>{{ b.run_id }}</code></dd></div>
    <div class="kv-row"><dt>Timestamp</dt><dd>{{ b.timestamp }}</dd></div>
    <div class="kv-row"><dt>Audit seed</dt><dd class="user-input">{{ b.seed }}</dd></div>
    <div class="kv-row"><dt>Config hash</dt><dd><code>{{ b.config_hash }}</code></dd></div>
    <div class="kv-row"><dt>Schema version</dt><dd>{{ b.schema_version }}</dd></div>
    {% for k, v in software_rows %}<div class="kv-row"><dt>{{ k }}</dt><dd>{{ v }}</dd></div>{% endfor %}
  </dl>
</div>

<footer>
  Generated by clinical-fairness-toolkit v{{ toolkit_version }} (cft).
</footer>

</div>
</body>
</html>"""


def _get_template() -> Template:
    from jinja2 import Undefined
    return Template(_TEMPLATE_STR, undefined=Undefined, autoescape=True)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def render_html_report(
    bundle: EvidenceBundle,
    *,
    framework_items: Optional[List[FrameworkItem]] = None,
    framework_id: str = "tripod_ai",
) -> str:
    """Render a self-contained report; ``reporting.report.font_family`` selects
    the default ``hybrid`` style (Consolas body, sans-serif headings and supplied
    values), or an explicit ``sans`` / legacy ``consolas`` body preference.
    """

    from cft import __version__ as toolkit_version
    from .availability import ensure_availability,unavailable_summaries,descriptive_view
    ensure_availability(bundle)
    if bundle.task_type in ("classification", "binary"):
        # Share display order across tables and plot IDs without altering evidence.
        analysis = dict(bundle.task_analysis)
        if analysis.get("method_status"):
            analysis["method_status"] = _group_binary_postprocessors(analysis["method_status"])
        bundle = replace(bundle, mitigation_results=_group_binary_postprocessors(bundle.mitigation_results),
                         task_analysis=analysis)
    report_cfg = bundle.resolved_config.get("reporting", {}).get("report", {})
    report_font = str(report_cfg.get("font_family", "hybrid")).lower()
    if report_font not in {"sans", "consolas", "hybrid"}:
        report_font = "hybrid"

    from .notes import notes_for_report
    report_notes = notes_for_report(bundle)
    perf = {m.metric: m.value for m in bundle.overall_performance}
    is_survival = bundle.task_type == "right_censored_survival"
    is_native = bundle.task_type in ("multiclass", "regression")

    # -- KPI cards ----------------------------------------------------------
    kpis = _build_kpis(bundle, perf)
    if bundle.task_analysis.get('audit_status')=='descriptive':
        coverage=bundle.task_analysis.get('coverage',{})
        kpis=[{'label':label,'value':str(value),'tone':'brand','hint':''} for label,value in [
            ('Dataset records',bundle.n_test),('Observed outcome records',coverage.get('observed_outcomes',0)),
            ('Audit groups',len(bundle.group_counts)),('Models evaluated',0)]]
    else:
        for k in kpis:
            if k['value']=='—':k['value']='Unavailable'

    # -- Overall performance rows ------------------------------------------
    perf_rows = _build_perf_rows(bundle)

    # -- Group rows ---------------------------------------------------------
    group_rows = []
    for name, info in bundle.group_counts.items():
        n = info.get("n", 0)
        events = info.get("events")
        prev = info.get("km_risk") if is_survival else (events / n if n and events is not None else None)
        group_rows.append({
            "name": name, "n": _fmt_int(n), "events": _fmt_int(events),
            "prev": _fmt(prev, 3),
        })

    # -- Subgroup sections --------------------------------------------------
    subgroup_sections = _build_subgroup_sections(bundle)

    # -- Mitigation rows ----------------------------------------------------
    mitigation_rows = _build_mitigation_rows(bundle)
    from .native_interventions import render_native_interventions
    native_posthoc = render_native_interventions(bundle)
    has_mitigation = bool(mitigation_rows or native_posthoc)

    # -- Plots --------------------------------------------------------------
    plot_calibration = plots.reliability_plot(bundle.calibration_analysis)
    plot_dca = plots.dca_plot(bundle.clinical_utility)
    plot_tradeoff = plots.mitigation_tradeoff_panels(bundle.mitigation_results) \
        if bundle.mitigation_results else None

    # -- Calibration numbers -----------------------------------------------
    overall_cal = bundle.calibration_analysis.get("overall", {})
    calib_slope = _fmt(overall_cal.get("slope"), 2)
    calib_intercept = _fmt(overall_cal.get("intercept"), 2)

    # -- Clinical utility narrative ----------------------------------------
    nb_model_val = bundle.clinical_utility.get("net_benefit_at_threshold")
    nb_ta_val = bundle.clinical_utility.get("net_benefit_treat_all")

    # -- Framework summary --------------------------------------------------
    framework_summary = []
    if framework_items:
        counts: Dict[str, int] = {}
        for it in framework_items:
            counts[it.evidence_status] = counts.get(it.evidence_status, 0) + 1
        order = [EVIDENCE_COMPUTED, EVIDENCE_PARTIAL, EVIDENCE_DECLARED,
                 EVIDENCE_EXPERT_REQUIRED, EVIDENCE_NOT_ASSESSABLE,
                 EVIDENCE_NOT_APPLICABLE]
        framework_summary = [(s, counts[s]) for s in order if s in counts]

    # -- Section numbering --------------------------------------------------
    base_n = 9 if has_mitigation else 8
    if framework_items:
        lim_num = base_n + 1
    else:
        lim_num = base_n
    prov_num = lim_num + 1

    # -- Attestations / software rows --------------------------------------
    attestation_rows = [
        (k.replace("_", " ").capitalize(), _stringify(v))
        for k, v in bundle.attestations.items() if v
    ]
    software_rows = list(bundle.software.items())

    html = _get_template().render(
        b=bundle,
        audit_mode=bundle.task_analysis.get('audit_status'),
        coverage=bundle.task_analysis.get('coverage',{}),
        descriptive=descriptive_view(bundle),
        availability_summary=unavailable_summaries(bundle),
        horizon_rows=_horizon_rows(bundle),
        report_notes=report_notes,
        has_utility=bundle.clinical_utility.get("net_benefit_at_threshold") is not None,
        is_survival=is_survival,
        is_native=is_native,
        native_posthoc=native_posthoc,
        has_mitigation=has_mitigation,
        plot_native=plots.regression_plot(bundle.task_analysis.get("prediction_plot", {})) if bundle.task_type == "regression" else None,
        plot_survival=plots.survival_curve_plot(bundle.survival_analysis.get("km_curves", {}), bundle.survival_analysis.get("primary_horizon", 0), bundle.survival_analysis.get("time_unit", "days")) if is_survival else None,
        report_font=report_font,
        include_analysis_details=bool(report_cfg.get('include_analysis_details',False)),
        report_notices=report_cfg.get("notices", []),
        toolkit_version=toolkit_version,
        kpis=kpis,
        perf_rows=perf_rows,
        group_rows=group_rows,
        subgroup_sections=subgroup_sections,
        mitigation_rows=mitigation_rows,
        framework_items=framework_items or [],
        framework_summary=framework_summary,
        framework_display=FRAMEWORK_DISPLAY.get(framework_id, framework_id.upper()),
        plot_calibration=plot_calibration,
        plot_dca=plot_dca,
        plot_tradeoff=plot_tradeoff,
        calib_slope=calib_slope,
        calib_intercept=calib_intercept,
        nb_model=_fmt(nb_model_val, 4),
        nb_treat_all=_fmt(nb_ta_val, 4),
        prev_val=_fmt(bundle.prevalence_val, 3),
        prev_train=_fmt(bundle.prevalence_train, 3),
        prev_test=_fmt(bundle.prevalence_test, 3),
        thr=_fmt(bundle.threshold_value, 4),
        calibration_label=_calibration_label(bundle.calibration),
        attestation_rows=attestation_rows,
        software_rows=software_rows,
        lim_num=lim_num,
        prov_num=prov_num,
        status_css=lambda s: STATUS_CSS.get(s, "b-na"),
        status_label=lambda s: STATUS_DISPLAY.get(s, s),
    )
    return '\n'.join(line.rstrip() for line in html.splitlines())+'\n'


def write_report_outputs(
    out_dir: str,
    bundle: EvidenceBundle,
    html: str,
) -> Dict[str, str]:
    """Write all report artefacts to a directory."""
    from .availability import ensure_availability
    ensure_availability(bundle)
    target = ensure_dir(out_dir)
    artefacts: Dict[str, str] = {}

    html_path = target / "report.html"
    write_text(html_path, html)
    artefacts["report_html"] = str(html_path)

    evidence_path = target / "evidence.json"
    write_json(evidence_path, bundle.to_dict())
    artefacts["evidence_json"] = str(evidence_path)
    if bundle.model_selection:
        write_json(target / 'model_search.json',bundle.model_selection)
        artefacts['model_search']=str(target / 'model_search.json')
    native_rows = bundle.task_analysis.get("interventions", [])
    if native_rows:
        from .evidence import _safe_floats_recursive
        write_json(target / "posthoc_results.json", _safe_floats_recursive(native_rows))
        import pandas as pd
        pd.DataFrame([{"method":r["method"], "status":r["status"], "reason":r.get("reason", ""),
                       "fit_partition":r["fit_partition"], "calibration_n":r["calibration_n"],
                       **r.get("metrics", {})} for r in native_rows]).to_csv(target / "posthoc_results.csv", index=False)
        artefacts.update(posthoc_json=str(target / "posthoc_results.json"), posthoc_csv=str(target / "posthoc_results.csv"))

    if bundle.resolved_config:
        import yaml
        config_path = target / "resolved_config.yaml"
        write_text(config_path, yaml.dump(
            bundle.resolved_config, default_flow_style=False, sort_keys=True))
        artefacts["resolved_config"] = str(config_path)

    for fw_id, items in bundle.framework_evidence_maps.items():
        fw_path = target / f"framework_{fw_id}.json"
        write_json(fw_path, {
            "framework_id": fw_id,
            "items": [item.to_dict() for item in items],
        })
        artefacts[f"framework_{fw_id}"] = str(fw_path)

    manifest = {
        "run_id": bundle.run_id,
        "timestamp": bundle.timestamp,
        "schema_version": bundle.schema_version,
        "artefacts": artefacts,
    }
    write_json(target / "manifest.json", manifest)
    return artefacts


# ---------------------------------------------------------------------------
# Builders
# ---------------------------------------------------------------------------


def _build_kpis(bundle: EvidenceBundle, perf: Dict[str, float]) -> List[Dict[str, str]]:
    gaps = {m.metric: m.value for m in bundle.disparity_estimates}
    if bundle.task_type in ("regression", "multiclass"):
        keys = [("mae", "MAE"), ("rmse", "RMSE"), ("mean_residual", "Mean residual"), ("r2", "R-squared")] if bundle.task_type == "regression" else [("accuracy", "Accuracy"), ("macro_f1", "Macro F1"), ("weighted_f1", "Weighted F1"), ("log_loss", "Log loss")]
        return [{"label": label, "value": _fmt(perf.get(key)), "tone": "brand", "hint": ""} for key, label in keys]
    if bundle.task_type == "right_censored_survival":
        horizon = bundle.survival_analysis.get("primary_horizon")
        unit = bundle.survival_analysis.get("time_unit", "")
        horizon_label = f"{horizon} {unit}".strip() if horizon is not None else ""
        return [{"label": label, "value": _fmt(value), "tone": "brand", "hint": hint}
                for label, value, hint in [
                    ("Harrell C-index", perf.get("harrell_c"), ""),
                    (f"AUC ({horizon_label})" if horizon_label else "AUC", perf.get("td_auc"), ""),
                    ("Sensitivity", perf.get("recall"), ""),
                    ("Specificity", perf.get("specificity"), ""),
                    ("IPCW Brier", perf.get("ipcw_brier"), f"At {horizon_label}" if horizon_label else ""),
                    ("EOpp gap", gaps.get("eopp_gap"), "Sensitivity disparity"),
                    ("DP gap", gaps.get("dp_gap"), "Selection disparity")]]
    nb = bundle.clinical_utility.get("net_benefit_at_threshold")

    def tone_gap(v: Optional[float]) -> str:
        if v is None or v != v:
            return "info"
        return "info"  # A numerical gap is not an automatically acceptable clinical tolerance.

    kpis = [
        {"label": "AUROC", "value": _fmt(perf.get("auroc")), "tone": "brand",
         "hint": "Discrimination"},
        {"label": "AUPRC", "value": _fmt(perf.get("auprc")), "tone": "brand",
         "hint": "Precision–recall"},
        {"label": "Sensitivity", "value": _fmt(perf.get("recall")), "tone": "good",
         "hint": "TPR at threshold"},
        {"label": "Specificity", "value": _fmt(perf.get("specificity")), "tone": "good",
         "hint": "TNR at threshold"},
        {"label": "Brier", "value": _fmt(perf.get("brier")), "tone": "info",
         "hint": "Probability error"},
        {"label": "EOpp gap", "value": _fmt(gaps.get("eopp_gap")),
         "tone": tone_gap(gaps.get("eopp_gap")), "hint": "Sensitivity disparity"},
        {"label": "DP gap", "value": _fmt(gaps.get("dp_gap")),
         "tone": tone_gap(gaps.get("dp_gap")), "hint": "Selection disparity"},
    ]
    if nb is not None:
        kpis.append({"label": "Net benefit", "value": _fmt(nb, 4), "tone": "info",
                     "hint": "At operating threshold"})
    return kpis


def _build_perf_rows(bundle: EvidenceBundle) -> List[Dict[str, str]]:
    labels = {
        "auroc": "AUROC", "auprc": "AUPRC (avg precision)", "brier": "Brier score",
        "ece_10": "ECE (10-bin)", "accuracy": "Accuracy",
        "balanced_accuracy": "Balanced accuracy", "precision": "PPV (precision)",
        "recall": "Sensitivity (recall)", "f1": "F1", "specificity": "Specificity",
        "npv": "NPV", "pos_rate": "Selection rate", "net_benefit": "Net benefit",
    }
    rows = []
    labels.update({"mae": "Mean absolute error", "rmse": "Root mean squared error", "mean_residual": "Mean residual (prediction minus outcome)",
                   "mean_prediction": "Mean prediction", "mean_outcome": "Mean observed outcome", "r2": "R-squared",
                   "macro_f1": "Macro F1", "weighted_f1": "Frequency-weighted F1", "log_loss": "Multiclass log loss",
                   "multiclass_brier": "Multiclass Brier (sum over classes)", "macro_ovr_auc": "Macro one-versus-rest AUROC"})
    if bundle.task_type == "right_censored_survival":
        labels.update({"harrell_c": "Harrell C-index (all follow-up)", "uno_c": "Uno IPCW C-index (to horizon)",
                       "td_auc": "Cumulative/dynamic AUC (at horizon)", "ipcw_brier": "IPCW Brier (at horizon)",
                       "mean_risk": "Mean predicted event risk", "km_risk": "Kaplan-Meier event risk",
                       "effective_n": "Effective IPCW sample size"})
    for m in bundle.overall_performance:
        if bundle.task_analysis.get('audit_status')=='descriptive' and m.value is None:continue
        rows.append({
            "label": labels.get(m.metric, m.metric),
            "value": _fmt(m.value, 4) if m.value is not None else 'Not assessed' if m.status=='not_applicable' else 'Unavailable',
            "note": "; ".join(([m.reason] if m.reason and not bundle.task_analysis.get('audit_status') else [])+([f'N used={m.n}'] if bundle.task_analysis.get('audit_input_contract') and m.value is not None and m.n is not None else [])+m.warnings + ([f"95% bootstrap interval {m.confidence_interval[0]:.3f} to {m.confidence_interval[1]:.3f}"] if m.confidence_interval else [])),
        })
    return rows


def _horizon_rows(bundle):
    """Accept numeric evidence and older display-formatted horizon rows."""
    rows=[]
    aliases={'auc':'td_auc','brier':'ipcw_brier','mean_risk':'mean_predicted_risk'}
    for source in bundle.survival_analysis.get('horizon_rows',[]):
        row={'horizon':source.get('horizon')}
        for key in ('auc','brier','mean_risk','km_risk','early_censored'):
            value=source.get(key,source.get(aliases.get(key)))
            row[key]='Unavailable' if value is None or str(value) in ('—','','None','nan') else _fmt_int(value) if key=='early_censored' else _fmt(value,3)
        rows.append(row)
    return rows


def _build_subgroup_sections(bundle: EvidenceBundle) -> List[Dict[str, Any]]:
    from .availability import unavailable_summaries
    kind_labels = {"primary": "primary", "secondary": "secondary",
                   "intersectional": "intersectional"}
    sections = []
    for analysis in bundle.subgroup_analyses:
        # Determine which columns actually have data
        candidates = ["n", "mae", "rmse", "mean_residual", "mean_prediction", "mean_outcome", "r2"] if bundle.task_type == "regression" else _SUBGROUP_COLS
        present = [c for c in candidates if any(g.get(c) is not None for g in analysis.groups.values())]
        if bundle.task_analysis.get('coverage',{}).get('observed_outcomes')==0:present=[c for c in present if c!='events']
        regression_labels = {"mae": "MAE", "rmse": "RMSE", "mean_residual": "Mean residual", "mean_prediction": "Mean prediction", "mean_outcome": "Mean outcome", "r2": "R-squared"}
        columns = [regression_labels.get(c, _COL_LABELS.get(c, c)) for c in present]
        if bundle.task_type == "right_censored_survival":
            columns = [{"Brier": "IPCW Brier", "ECE": "KM cal. error", "Events": "Events by horizon"}.get(c, c) for c in columns]

        rows = []
        for g_name, g_data in analysis.groups.items():
            n_g = int(g_data.get("n", 0))
            cells = []
            for c in present:
                if c in ("n", "events"):
                    cells.append(_fmt_int(g_data.get(c)))
                else:
                    cells.append(_fmt(g_data.get(c), 3) if g_data.get(c) is not None else 'Unavailable')
            minimum=bundle.resolved_config.get('metrics',{}).get('min_group_n',30)
            rows.append({"name": g_name, "cells": cells, "small": n_g < minimum or any(0<g_data.get(k,n_g)<minimum for k in ('n_paired','n_predicted'))})

        gap_items = []
        gap_values = analysis.descriptive_gaps or analysis.gaps
        headline = ["mae_gap", "rmse_gap", "residual_gap", "worst_group_mae","mean_prediction_gap"] if bundle.task_type == "regression" else _HEADLINE_GAPS
        for gk in headline:
            if gk in gap_values:
                if bundle.task_analysis.get('coverage',{}).get('paired_rows')==0 and gap_values[gk] is None:continue  # Reasons remain in the availability table.
                gap_items.append({"label": {"mae_gap": "MAE gap", "rmse_gap": "RMSE gap", "residual_gap": "Signed residual gap", "worst_group_mae": "Worst-group MAE"}.get(gk, _GAP_LABELS.get(gk, gk)),
                                  "value": _fmt(gap_values.get(gk), 3) if gap_values.get(gk) is not None else 'Unavailable',
                                  "available": gap_values.get(gk) is not None,
                                  "warning": analysis.descriptive_gap_warnings.get(gk, "")})
        if bundle.task_type == "right_censored_survival":
            for item in gap_items:
                item["label"] = item["label"].replace("Calibration (ECE)", "Calibration (KM)")

        # Plot only when a manageable number of groups
        plot = None
        if bundle.task_type == "regression" and plots.is_available():
            plot = plots.regression_subgroup_plot(
                {"groups": {name:{**values,'n':values.get('n_paired',values['n'])} for name,values in analysis.groups.items()}}, title=f"{analysis.attribute} — regression subgroup performance",
                outcome_unit=bundle.task_analysis.get("outcome_unit", "outcome units"))
        elif plots.is_available() and 2 <= len(analysis.groups) <= 6:
            plot = plots.subgroup_bar_plot(
                {"groups": analysis.groups},
                title=f"{analysis.attribute} — subgroup rates",
            )

        sections.append({
            "attribute": analysis.attribute,
            "kind_label": kind_labels.get(analysis.kind, analysis.kind),
            "columns": columns,
            "rows": rows,
            "gap_items": gap_items,
            "small_group_warning": analysis.small_group_warning,
            "plot": plot,
            "unavailable": unavailable_summaries(bundle,attribute=analysis.attribute),
            "coverage": '; '.join(f'{g}: {v.get("n_predicted",v["n"])} predictions, {v.get("n_observed",v["n"])} outcomes, {v.get("n_paired",v["n"])} pairs' for g,v in analysis.groups.items()) if bundle.task_analysis.get('audit_status') else '',
        })
    return sections


def _group_binary_postprocessors(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Collect postproc_ entries at their first occurrence, preserving other order."""
    postprocessors = [row for row in rows if row.get("method", "").startswith("postproc_")]
    ordered = []
    inserted = False
    for row in rows:
        if row.get("method", "").startswith("postproc_"):
            if not inserted:
                ordered.extend(postprocessors)
                inserted = True
        else:
            ordered.append(row)
    return ordered


def _build_mitigation_rows(bundle: EvidenceBundle) -> List[Dict[str, Any]]:
    rows = []
    for index, m in enumerate(bundle.mitigation_results):
        rows.append({
            "plot_id": index,
            "method": m.get("method", ""),
            "family": m.get("method_family", ""),
            "auroc": _fmt(m.get("auroc"), 3),
            "recall": _fmt(m.get("recall"), 3),
            "specificity": _fmt(m.get("specificity"), 3),
            "precision": _fmt(m.get("precision"), 3),
            "npv": _fmt(m.get("npv"), 3),
            "eopp_gap": _fmt(m.get("eopp_gap"), 3),
            "dp_gap": _fmt(m.get("dp_gap"), 3),
            "coverage": _fmt(m.get("coverage", 1.0), 3),
            "needs_a": bool(m.get("deploy_requires_A")),
            "is_baseline": m.get("method") == "baseline",
            "highlights": {},
        })
    # Rank at the precision shown to readers, so identical printed values tie.
    # Neither missing values nor a constant column receive an extreme colour.
    for metric in ["auroc", "recall", "specificity", "precision", "npv", "eopp_gap", "dp_gap", "coverage"]:
        values = []
        for index, row in enumerate(rows):
            try:
                value = float(row[metric])
            except (TypeError, ValueError):
                continue
            if math.isfinite(value):
                values.append((index, value))
        if len(values) < 2:
            continue
        lo, hi = min(v for _, v in values), max(v for _, v in values)
        if lo == hi:
            continue
        best, worst = (lo, hi) if metric.endswith("_gap") else (hi, lo)
        for index, value in values:
            if value == best:
                rows[index]["highlights"][metric] = "metric-best"
            elif value == worst:
                rows[index]["highlights"][metric] = "metric-worst"
    return rows


def _calibration_label(calibration: str) -> str:
    c = str(calibration).lower()
    return {
        "": "Not recorded",
        "none": "None",
        "null": "Not recorded",
        "sigmoid": "Platt scaling (sigmoid)",
        "isotonic": "Isotonic regression",
    }.get(c, calibration)


def _stringify(val: Any) -> str:
    if val is None:
        return ""
    if isinstance(val, (list, tuple)):
        return "; ".join(str(v) for v in val)
    return str(val)
