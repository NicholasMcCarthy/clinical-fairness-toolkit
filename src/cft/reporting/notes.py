"""Evidence-owned report annotations. Templates never infer a fitting history.

Notes have exactly three sources: observed data, an applied method's metadata,
or supplied context. Method descriptions are selected by an actual calculation
or explicit estimator record, never solely by the prediction-task name.
"""
import copy

CATEGORIES = {'data_warning', 'method_use', 'user_input'}
SECTIONS = {'banner','summary','context','data','model','performance','calibration','subgroups','utility','mitigation','limitations'}
METHOD_NOTES = {
    'report': ('banner', 'Automated evidence report; this does not establish clinical validity.'),
    'supplied_text': ('banner', 'Blue text identifies supplied configuration and context.'),
    'reliability': ('calibration', 'Diagonal: predicted and observed risk agree.'),
    'km_calibration': ('calibration', 'Observed risk: Kaplan–Meier within {binning} bins at {horizon:g} {time_unit}.'),
    'ipcw': ('subgroups', 'Outcome-dependent rates use IPCW at {horizon:g} {time_unit}; risk cutoff {threshold:g}.'),
    'ipcw_assumption': ('limitations', 'IPCW requires an appropriate censoring reference; dependent censoring can invalidate estimates.'),
    'km_assumption': ('limitations', 'Kaplan–Meier calibration assumes independent censoring within bins.'),
    'comparison': ('mitigation', 'Green/red: best/worst in the stated direction, including ties; not statistical significance.'),
    'deferral': ('mitigation', 'For deferral, compare retained-case performance with coverage.'),
    'policy_probabilities': ('mitigation', 'Decision-policy probabilities describe decisions, not outcome risk.'),
    'shared_dp': ('mitigation', 'OT-DP and LinearPost DP share an equivalent optimisation program.'),
    'conformal': ('mitigation', 'Interpret interval coverage and width together.'),
    'dca': ('utility', 'Net benefit uses the threshold’s specified benefit–harm trade-off.'),
}


def add_note(bundle, category, code, section, text, source, *, severity='info', details=None):
    if category not in CATEGORIES or section not in SECTIONS or not source or not str(text).strip():
        raise ValueError('A report note requires a supported category, source and text')
    note = dict(category=category, code=code, section=section, text=str(text), source=source,
                severity=severity)
    if details:
        note['details'] = copy.deepcopy(details)
    if not any(n.get('code') == code and n.get('section') == section for n in bundle.report_notes):
        bundle.report_notes.append(note)


def method_note(bundle, name, **parameters):
    section, template = METHOD_NOTES[name]
    add_note(bundle, 'method_use', 'method.'+name, section, template.format(**parameters),
             'cft.method_metadata.'+name)


def record_execution(bundle, *, model_fit, preprocessing_fit, threshold_fit=None, calibration_fit=None, evaluation=None, extra=None):
    """Called by the executing service, not reconstructed from config/task names."""
    details = {'Evaluation cohort':evaluation} if evaluation else {}
    if model_fit:
        details['Toolkit model fit'] = model_fit
    if preprocessing_fit:
        details['Toolkit preprocessing fit'] = preprocessing_fit
    if threshold_fit:
        details['Threshold selection'] = threshold_fit
    if calibration_fit:
        details['Probability calibrator fit'] = calibration_fit
    details.update(extra or {})
    if not details:
        return
    add_note(bundle, 'method_use', 'execution', 'model', 'Recorded analysis details',
             'cft.executed_pipeline', details=details)


def record_data_warnings(bundle, source, *, method_warnings=()):
    for i, warning in enumerate(bundle.warnings):
        if not any(n.get('text') == warning for n in bundle.report_notes):
            add_note(bundle, 'method_use' if warning in method_warnings else 'data_warning',
                     f'{source}.{i}', 'limitations', warning, source, severity='warning')


def notes_for_report(bundle):
    """Return display notes without changing evidence or trusting a config as execution proof."""
    import types
    view = types.SimpleNamespace(report_notes=copy.deepcopy(bundle.report_notes))
    if not bundle.resolved_config.get('reporting',{}).get('report',{}).get('include_analysis_details',False):
        view.report_notes = [n for n in view.report_notes if n.get('code') not in {'execution','model_selection'}]
    inline = set()
    for row in bundle.task_analysis.get('interventions',[]):
        if row.get('status') != 'executed' and row.get('reason'):
            inline.add(f"{row['label']}: {row['status']}: {row['reason']}")
    if bundle.mitigation_results:
        for row in bundle.task_analysis.get('method_status',[]):
            if row.get('status') != 'executed' and row.get('reason'):
                inline.add(f"{row['method']}: {row['status']}: {row['reason']}")
    view.report_notes = [n for n in view.report_notes if n.get('text') not in inline]
    method_note(view, 'report'); method_note(view, 'supplied_text')
    from .evidence import REPORT_DISCLAIMER
    if bundle.disclaimer and bundle.disclaimer != REPORT_DISCLAIMER:
        add_note(view,'user_input','supplied.disclaimer','banner',bundle.disclaimer,'supplied_evidence.disclaimer')
    bins = bundle.calibration_analysis.get('overall',{}).get('bins',{})
    if bins.get('mean_pred') and bins.get('obs_freq'):
        method_note(view, 'reliability')
    # Estimator identity/horizon are supplied by the calculation, not task_type.
    estimator = bundle.calibration_analysis.get('estimator',{})
    if estimator.get('method') == 'kaplan_meier' and all(estimator.get(k) is not None and str(estimator.get(k)) for k in ('binning','horizon','time_unit')):
        method_note(view, 'km_calibration', **{k:estimator[k] for k in ('binning','horizon','time_unit')})
    if len(bundle.mitigation_results)>1 or len(bundle.task_analysis.get('interventions',[]))>1:
        method_note(view, 'comparison')
    applied={r['method'] for r in bundle.mitigation_results if r.get('method') and r.get('status','executed')=='executed'}
    applied.update(r['method'] for r in bundle.task_analysis.get('interventions',[]) if r.get('status')=='executed')
    if any(name.startswith('deferral_') for name in applied):
        method_note(view,'deferral')
    if applied & {'multiclass_lp','multiclass_fairprojection','multiclass_ot_dp','multiclass_linearpost'}:
        method_note(view,'policy_probabilities')
    if {'multiclass_ot_dp','multiclass_linearpost'} <= applied:
        method_note(view,'shared_dp')
    if 'regression_group_conformal' in applied:
        method_note(view,'conformal')
    if any(m.metric in ('ipcw_brier','uno_c') and m.value is not None for m in bundle.overall_performance):
        method_note(view,'ipcw_assumption')
    if bundle.clinical_utility.get('net_benefit_at_threshold') is not None:
        method_note(view, 'dca')
    # Free-form imported records are context, not verified pipeline provenance.
    for i, text in enumerate(bundle.warnings):
        if text not in inline and not any(n['text'] == text for n in view.report_notes):
            add_note(view,'user_input',f'imported.warning.{i}','limitations',text,'imported_evidence.warnings',severity='warning')
    if bundle.limitations:
        add_note(view,'user_input','imported.context','limitations','Recorded context',
                 'imported_evidence.limitations', details={str(i+1):text for i,text in enumerate(bundle.limitations)})
    for i, item in enumerate(bundle.resolved_config.get('reporting',{}).get('notes',[])):
        item = {'text':item} if isinstance(item,str) else item
        add_note(view,'user_input',f'config.note.{i}',item.get('section','context'),item['text'],
                 'configuration.reporting.notes',severity=item.get('severity','info'))
    sections = {}
    for note in view.report_notes:
        if note.get('category') not in CATEGORIES or not note.get('source') or note.get('section') not in SECTIONS or not note.get('text'):
            raise ValueError('Unclassified report note; record its category and source')
        sections.setdefault(note['section'],[]).append(note)
    return sections
