"""Task-specific comparison section for the shared standard HTML/PDF report."""
import html
import json
import numpy as np
from . import plots


METRICS = {
    "regression": [("mae","MAE ↓",False), ("rmse","RMSE ↓",False),
        ("absolute_bias","|Mean bias| ↓",False), ("mae_gap","MAE gap ↓",False),
        ("residual_gap","Residual gap ↓",False), ("prediction_w2_gap","Prediction W₂ gap ↓",False),
        ("interval_coverage","Interval coverage",None), ("interval_width","Mean interval width",None)],
    "multiclass": [("accuracy","Accuracy ↑",True), ("macro_f1","Macro F1 ↑",True),
        ("dp_gap","Max class DP gap ↓",False), ("eopp_gap","Max class EOpp gap ↓",False),
        ("eodds_gap","Max class EO gap ↓",False), ("expected_accuracy","Expected policy accuracy ↑",True),
        ("expected_dp_gap","Expected policy DP gap ↓",False)],
    "survival": [("td_auc","Horizon AUC ↑",True), ("ipcw_brier","IPCW Brier ↓",False),
        ("tpr","Sensitivity ↑",True), ("tnr","Specificity ↑",True),
        ("dp_gap","DP gap ↓",False), ("eopp_gap","EOpp gap ↓",False),
        ("group_calibration_gap","KM calibration-error gap ↓",False)],
}


def render_native_interventions(bundle):
    rows = bundle.task_analysis.get("interventions", [])
    if not rows:
        return ""
    task = "survival" if bundle.task_type == "right_censored_survival" else bundle.task_type
    metrics = [(key, label, high) for key, label, high in METRICS[task]
               if any(key in row.get("metrics", {}) for row in rows)]
    def fmt(value):
        return f"{value:.3f}" if isinstance(value, (int, float)) and np.isfinite(value) else "—"
    extremes = {}
    for key, _, high in metrics:
        vals = [round(r["metrics"][key], 3) for r in rows if r["status"] == "executed"
                and isinstance(r.get("metrics", {}).get(key), (int, float)) and np.isfinite(r["metrics"][key])]
        if high is not None and vals and min(vals) != max(vals):
            extremes[key] = (max(vals), min(vals)) if high else (min(vals), max(vals))
    esc = lambda value: html.escape(str(value), quote=True)
    from .notes import notes_for_report
    captions = ''.join('<div class="note'+(' user-input' if n['category']=='user_input' else '')+'" data-note-category="'+esc(n['category'])+'" data-note-source="'+esc(n['source'])+'">'+esc(n['text'])+'</div>'
                       for n in notes_for_report(bundle).get('mitigation',[]))
    parts = ['<h2 id="mitigation"><span class="num">8</span> Mitigation &amp; trade-offs</h2>',
             '<div class="card">'+captions,
             '<div style="overflow-x:auto"><table><thead><tr><th>Method</th><th>Status</th>']
    parts.extend('<th class="num">'+esc(label)+'</th>' for _, label, _ in metrics)
    parts.append('<th>Needs group</th></tr></thead><tbody>')
    for i, row in enumerate(rows):
        parts.append('<tr><td><strong>'+str(i)+' '+esc(row['label'])+'</strong></td><td>'+esc(row['status'])+'</td>')
        for key, _, _ in metrics:
            value = row.get('metrics', {}).get(key)
            color = ''
            if key in extremes and isinstance(value, (int, float)) and np.isfinite(value):
                if round(value, 3) == extremes[key][0]: color = ' metric-best'
                elif round(value, 3) == extremes[key][1]: color = ' metric-worst'
            parts.append('<td class="num'+color+'">'+fmt(value)+'</td>')
        parts.append('<td>'+('Yes' if row.get('needs_group') else 'No')+'</td></tr>')
    parts.append('</tbody></table></div>')
    for row in rows:
        if row['status'] != 'executed':
            parts.append('<div class="warnbox" data-note-category="method_use" data-note-source="method_result">'+esc(row['label'])+': '+esc(row.get('reason', row['status']))+'</div>')
        for warning in row.get('warnings', []):
            parts.append('<div class="warnbox" data-note-category="method_use" data-note-source="method_result">'+esc(row['label'])+': '+esc(warning)+'</div>')
        if row.get('groups'):
            candidates = ['n','mae','rmse','mean_residual','accuracy','tpr','tnr','ece','interval_coverage','interval_width']
            cols = [c for c in candidates if any(c in v for v in row['groups'].values())]
            parts.append('<details><summary>'+esc(row['label'])+' — subgroup results</summary><div style="overflow-x:auto"><table><tr><th>Group</th>')
            parts.extend('<th>'+esc(c.replace('_',' '))+'</th>' for c in cols)
            parts.append('</tr>')
            for name, values in row['groups'].items():
                parts.append('<tr><td>'+esc(name)+'</td>')
                parts.extend('<td>'+esc(values.get(c, '—') if c == 'n' else fmt(values.get(c)))+'</td>' for c in cols)
                parts.append('</tr>')
            parts.append('</table></div></details>')
            if task == 'multiclass':
                parts.append('<details><summary>'+esc(row['label'])+' — class-specific group rates</summary><div style="overflow-x:auto"><table><tr><th>Group</th><th>Class</th><th>Cases</th><th>Sensitivity</th><th>FPR</th><th>Selection</th><th>Expected policy selection</th></tr>')
                for name, values in row['groups'].items():
                    for j, label in enumerate(bundle.task_analysis.get('classes', [])):
                        parts.append('<tr><td>'+esc(name)+'</td><td>'+esc(label)+'</td>')
                        counts=values.get('class_counts', [])
                        parts.append('<td>'+esc(counts[j] if j < len(counts) else '—')+'</td>')
                        for key in ['sensitivity_by_class','fpr_by_class','selection_by_class','expected_selection_by_class']:
                            array=values.get(key, [])
                            parts.append('<td>'+fmt(array[j] if j < len(array) else None)+'</td>')
                        parts.append('</tr>')
                parts.append('</table></div></details>')
        if row.get('reference'):
            ref = row['reference']
            parts.append('<details><summary>'+esc(row['label'])+' — fitting and reference</summary><p>'+esc(row['objective'])+'</p><p>Fit partition: '+esc(row['fit_partition'])+'; calibration patients: '+str(row['calibration_n'])+'. Parameters: <code class="user-input">'+esc(json.dumps(row.get('params',{})))+'</code>.</p><p>'+esc(ref['implementation_scope'])+'</p><p><a href="'+esc(ref['paper'])+'">Paper</a>')
            if ref.get('code'):
                parts.append(' · <a href="'+esc(ref['code'])+'">Pinned reference code</a>')
            parts.append('</p>')
            if row.get('fitting_diagnostics'):
                parts.append('<pre>'+esc(json.dumps(row['fitting_diagnostics'], indent=2))+'</pre>')
            parts.append('</details>')
    parts.append('</div>')
    plot = plots.native_tradeoff_plot(rows, task)
    if plot:
        parts.append('<div class="plot-card">'+plot+'</div>')
    return ''.join(parts)
