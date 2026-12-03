"""Report prose follows recorded evidence, including opaque external models."""
import pytest
from cft.reporting.evidence import EvidenceBundle, MetricEstimate, SubgroupAnalysis
from cft.reporting.notes import add_note, method_note, record_execution, notes_for_report
from cft.reporting.render import render_html_report, _calibration_label


@pytest.mark.parametrize('task',['classification','multiclass','regression','right_censored_survival'])
def test_unknown_external_pipeline_never_inherits_fitting_claims(task):
    bundle=EvidenceBundle(task_type=task,model_type='Supplied model',n_test=17)
    text=render_html_report(bundle)
    for phrase in ['untouched','fit on training','fit training only','preprocessing fits','prespecified, with no validation','reverse-KM','Kaplan–Meier within']:
        assert phrase not in text
    assert 'Not recorded' in text
    assert not bundle.report_notes
    assert 'AUC (None' not in text and 'At None' not in text


def test_calibration_caption_requires_explicit_estimator_and_parameters():
    b=EvidenceBundle(task_type='right_censored_survival',calibration_analysis={'overall':{'bins':{'mean_pred':[.2,.8],'obs_freq':[.1,.9]}}})
    text=render_html_report(b)
    assert 'predicted and observed risk agree' in text
    assert 'Kaplan–Meier within' not in text
    b.calibration_analysis['estimator']={'method':'kaplan_meier','binning':'risk-quantile','horizon':24,'time_unit':'months'}
    text=render_html_report(b)
    assert 'Kaplan–Meier within risk-quantile bins at 24 months' in text
    b.calibration_analysis['estimator']['method']='other'
    assert 'Kaplan–Meier within' not in render_html_report(b)
    b.calibration_analysis['estimator'].update(method='kaplan_meier',horizon=None)
    assert 'Kaplan–Meier within' not in render_html_report(b)


def test_only_recorded_execution_is_shown_in_collapsible_details():
    b=EvidenceBundle()
    record_execution(b,model_fit='training',preprocessing_fit=None,threshold_fit='validation')
    assert 'Recorded analysis details' not in render_html_report(b)
    b.resolved_config={'reporting':{'report':{'include_analysis_details':True}}}
    text=render_html_report(b)
    assert 'Recorded analysis details</summary>' in text
    assert 'Toolkit model fit' in text and 'Toolkit preprocessing fit' not in text
    assert 'Threshold selection' in text
    assert _calibration_label('sigmoid')=='Platt scaling (sigmoid)'
    unknown=EvidenceBundle()
    record_execution(unknown,model_fit=None,preprocessing_fit=None)
    assert not unknown.report_notes


def test_supplied_notes_cannot_masquerade_as_computed_warnings_and_escape_html():
    b=EvidenceBundle(resolved_config={'reporting':{'notes':[{'category':'data_warning','text':'<script>claim</script>','section':'data'}]}})
    note=notes_for_report(b)['data'][0]
    assert note['category']=='user_input'
    text=render_html_report(b)
    assert '&lt;script&gt;claim&lt;/script&gt;' in text and '<script>claim</script>' not in text


def test_small_groups_and_actual_method_failures_remain_visible():
    b=EvidenceBundle(subgroup_analyses=[SubgroupAnalysis(attribute='sex',kind='primary',
        groups={'F':{'n':3,'tpr':None}},small_group_warning='Only 3 cases; sensitivity is unavailable.')])
    add_note(b,'method_use','failure','limitations','Requested method incompatible: no calibration support.','method_result',severity='warning')
    text=render_html_report(b)
    assert 'Only 3 cases' in text and 'no calibration support' in text


def test_evidence_round_trip_preserves_results_and_notes_without_inventing_metadata():
    b=EvidenceBundle(model_type='Opaque external',overall_performance=[MetricEstimate('mae',2.3,n=15)],
                     subgroup_analyses=[SubgroupAnalysis('sex','primary',groups={'F':{'n':3,'mae':2.3}})])
    add_note(b,'data_warning','sparse','limitations','Only 3 cases.','sample_counts',severity='warning')
    raw=b.to_dict();loaded=EvidenceBundle.from_dict(raw)
    assert loaded.to_dict()==raw
    assert 'Recorded analysis details' not in render_html_report(loaded)


def test_invalid_note_categories_or_sources_are_rejected():
    b=EvidenceBundle()
    with pytest.raises(ValueError):add_note(b,'generic','x','summary','claim','')
    with pytest.raises(ValueError):add_note(b,'method_use','x','typo','claim','source')


def test_method_guidance_follows_applied_methods_not_task_names():
    b=EvidenceBundle(task_type='regression',task_analysis={'interventions':[{'method':'regression_group_conformal','status':'incompatible'}]})
    assert not any(n['code']=='method.conformal' for group in notes_for_report(b).values() for n in group)
    b.task_analysis['interventions'][0]['status']='executed'
    assert any(n['code']=='method.conformal' for n in notes_for_report(b)['mitigation'])


def test_imported_predictions_do_not_get_a_guessed_model_or_threshold():
    import pandas as pd
    from cft.reporting.evidence import build_evidence_bundle
    preds=pd.DataFrame({'split':['test']*4,'y':[0,1,0,1],'p':[.1,.8,.2,.7],'A':['F','M','F','M']})
    b=build_evidence_bundle({'test':{'auroc':1.}},preds,{})
    assert b.model_type=='' and b.threshold_value is None and b.include_sensitive_in_model is None
    assert not any(n['code']=='execution' for n in b.report_notes)
    text=render_html_report(b)
    assert 'untouched' not in text and 'fit on validation' not in text
    claimed=build_evidence_bundle({'test':{'auroc':1.},'analysis_provenance':{
        'origin':'executed','recorded_by':'external_model','model_fit':'training','preprocessing_fit':None}},preds,{})
    assert not any(n['code']=='execution' for n in claimed.report_notes)
    assert next(n for n in claimed.report_notes if n['code']=='supplied.analysis')['category']=='user_input'
