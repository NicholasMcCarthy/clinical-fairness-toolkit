import copy
import json
import numpy as np
import pandas as pd
import pytest
from cft.cli import cmd_report
from cft.reporting.evidence import _has_evidence


def fixture(tmp_path,task,*,outcomes=True,mode='predictions'):
    ix=np.arange(60);frame=pd.DataFrame({'Sex':np.where(ix%2==0,'F','M'),'AgeBand':np.where(ix<30,'young','older')})
    cfg={'task':{'type':task},'dataset':{'label':'outcome','sensitive_attr':'Sex','extra_attributes':['AgeBand']},
        'inputs':{'mode':mode},'metrics':{'min_group_n':2,'secondary_sensitive':['AgeBand'],'intersectional':[['Sex','AgeBand']]},
        'reporting':{'methods':['baseline'],'report':{'output_dir':str(tmp_path/'report'),'small_group_gaps':'include_with_warning'}}}
    if task=='binary':
        frame['p']=np.where(ix%2==0,.8,.2);cfg['inputs'].update(prediction_column='p',positive_class=1)
        if outcomes:frame['outcome']=ix%2
    elif task=='multiclass':
        for j in range(3):frame[f'p{j}']=np.where(ix%2==j,.8,.1) if j<2 else .1
        cfg['inputs'].update(classes=['A','B','C'],probability_columns=['p0','p1','p2'])
        if outcomes:frame['outcome']=np.array(['A','B','C'])[ix%3]
    elif task=='regression':
        frame['prediction']=ix+1.;cfg['inputs']['prediction_column']='prediction'
        if outcomes:frame['outcome']=ix+.5
    else:
        frame['s5']=np.where(ix%2==0,.2,.8)
        cfg['dataset'].update(duration='time',event='event',time_unit='days')
        cfg['metrics'].update(horizons=[5.],primary_horizon=5.);cfg['inputs']['survival_columns']={5.:'s5'}
        if outcomes:frame['time']=ix%10+1.;frame['event']=(ix%3==0).astype(int)
    path=tmp_path/'table.csv';frame.to_csv(path,index=False);cfg['inputs']['evaluation_csv']=str(path)
    return cfg,frame,path


@pytest.mark.parametrize('task',['binary','multiclass','regression','survival'])
def test_outcome_free_prediction_audit_retains_independent_evidence(tmp_path,task):
    cfg,frame,path=fixture(tmp_path,task,outcomes=False)
    bundle=cmd_report(overrides=cfg)
    assert bundle.task_analysis['audit_status']=='partial'
    assert bundle.task_analysis['coverage']=={'rows':60,'observed_outcomes':0,'predicted_rows':60,'paired_rows':0,'missing_audit_attributes':[]}
    metrics={m.metric:m for m in bundle.overall_performance}
    assert metrics['mae' if task=='regression' else 'accuracy'].value is None
    assert metrics['mae' if task=='regression' else 'accuracy'].reason
    gaps=[a.gaps for a in bundle.subgroup_analyses if a.kind=='primary']
    if task=='regression':assert gaps[0]['mean_prediction_gap']==pytest.approx(1.)
    else:assert max(g['dp_gap'] for g in gaps)==pytest.approx(1.)
    assert not _has_evidence(bundle,'overall_performance')
    text=(tmp_path/'report/report.html').read_text(encoding='utf-8')
    assert 'Partial audit' in text and 'Unavailable evidence' in text
    saved=json.loads((tmp_path/'report/evidence.json').read_text(encoding='utf-8'))
    assert saved['task_analysis']['metric_availability']


@pytest.mark.parametrize('task',['binary','multiclass','regression','survival'])
def test_dataset_only_audit_is_not_model_fairness(tmp_path,task,monkeypatch):
    cfg,frame,path=fixture(tmp_path,task,mode='descriptive')
    import cft.runtime.task_audit as native
    def forbidden(*a,**kw):raise AssertionError('Dataset-only audit cannot train')
    monkeypatch.setattr(native,'generate_task_report',forbidden)
    bundle=cmd_report(overrides=cfg)
    desc=bundle.task_analysis['descriptive_audit']
    assert desc['overall']['n']==60 and len(desc['groups'])==3
    assert desc['overall']['outcomes_observed']==60 and desc['overall']['predictions_available']==0
    assert bundle.subgroup_analyses==[] and bundle.disparity_estimates==[] and bundle.model_type==''
    assert not _has_evidence(bundle,'overall_performance') and not _has_evidence(bundle,'subgroup_performance')
    assert _has_evidence(bundle,'cohort_representation')
    text=(tmp_path/'report/report.html').read_text(encoding='utf-8')
    assert 'Dataset-only descriptive audit' in text and 'Column completeness' in text
    if task=='survival':assert desc['overall']['right_censored']==40


def test_metric_specific_denominators_and_complete_pairs(tmp_path):
    cfg,frame,path=fixture(tmp_path,'regression');frame.loc[:9,'outcome']=np.nan;frame.to_csv(path,index=False)
    bundle=cmd_report(overrides=cfg)
    metrics={m.metric:m for m in bundle.overall_performance}
    assert metrics['mae'].value==pytest.approx(.5) and metrics['mae'].n==50
    assert metrics['mean_prediction'].n==60 and metrics['mean_outcome'].n==50
    assert bundle.task_analysis['coverage']['paired_rows']==50


def test_missing_sensitive_attribute_does_not_prevent_overall_performance(tmp_path):
    cfg,frame,path=fixture(tmp_path,'binary');cfg['dataset']['sensitive_attr']='Absent'
    bundle=cmd_report(overrides=cfg)
    assert next(m for m in bundle.overall_performance if m.metric=='accuracy').value==0.
    assert any(r['scope']=='gap' and r.get('attribute')=='Absent' and 'absent' in r['reason'] for r in bundle.task_analysis['metric_availability'])


def test_missing_named_binary_domain_is_partial_not_a_contradictory_mapping(tmp_path):
    cfg,frame,path=fixture(tmp_path,'binary',outcomes=False)
    cfg['inputs']['positive_class']='disease'
    bundle=cmd_report(overrides=cfg)
    assert bundle.task_analysis['audit_status']=='partial'
    assert any('Both binary class labels' in r['reason'] for r in bundle.task_analysis['metric_availability'])


def test_survival_retains_each_horizon_and_accepts_event_probability_columns(tmp_path):
    cfg,frame,path=fixture(tmp_path,'survival',outcomes=False)
    frame['risk5']=1-frame.pop('s5');frame['risk10']=.9;frame.loc[:9,'risk10']=np.nan;frame.to_csv(path,index=False)
    cfg['inputs'].pop('survival_columns');cfg['inputs']['risk_columns']={5.:'risk5',10.:'risk10'}
    cfg['metrics'].update(horizons=[5.,10.,20.],primary_horizon=5.)
    bundle=cmd_report(overrides=cfg)
    assert bundle.task_analysis['coverage']['predicted_rows']==60
    rows=bundle.survival_analysis['horizon_rows']
    assert rows[0]['mean_risk']==pytest.approx(.5) and rows[1]['mean_risk']==pytest.approx(.9)
    assert rows[2]['mean_risk'] is None
    available=bundle.task_analysis['metric_availability']
    assert any(r['scope']=='horizon' and r['metric']=='mean_risk' and r['n_used']==50 for r in available)
    assert any('outside supplied curve support' in r['reason'] for r in available)


def test_invalid_probabilities_are_not_downgraded_to_partial(tmp_path):
    cfg,frame,path=fixture(tmp_path,'multiclass',outcomes=False)
    frame.loc[0,'p0']=1.2;frame.loc[0,'p1']=np.nan;frame.to_csv(path,index=False)
    with pytest.raises(ValueError,match='Probabilities'):cmd_report(overrides=cfg)


def test_descriptive_cli_never_trains(tmp_path,monkeypatch):
    import sys
    from cft.cli import main
    cfg,frame,path=fixture(tmp_path,'regression',outcomes=False)
    monkeypatch.setattr(sys,'argv',['cft','report','--task','regression','--describe','--data',str(path),'--sensitive-attr','Sex','--output',str(tmp_path/'cli')])
    main();assert (tmp_path/'cli/report.html').is_file()


def test_decision_only_classifier_is_not_treated_as_probability(tmp_path):
    import joblib
    from sklearn.svm import SVC
    cfg,frame,path=fixture(tmp_path,'binary');frame['x']=np.arange(60)
    model=SVC().fit(frame[['x']],frame.outcome);model_path=tmp_path/'svc.joblib';joblib.dump(model,model_path)
    frame.to_csv(path,index=False);cfg['inputs'].update(mode='model',model_file=str(model_path),trusted_model=True)
    bundle=cmd_report(overrides=cfg);metrics={m.metric:m for m in bundle.overall_performance}
    assert metrics['accuracy'].value is not None and metrics['auroc'].value is not None
    assert metrics['brier'].value is None and metrics['ece'].value is None
    assert bundle.threshold_value is None and bundle.threshold_strategy=='supplied class decisions'


def test_frozen_regressor_uses_supported_rows_without_imputing_or_refitting(tmp_path,monkeypatch):
    import joblib
    from sklearn.linear_model import Ridge
    cfg,frame,path=fixture(tmp_path,'regression');frame['x']=np.arange(60,dtype=float)
    model=Ridge().fit(frame[['x']],frame.outcome);model_path=tmp_path/'ridge.joblib';joblib.dump(model,model_path)
    frame.loc[:4,'x']=np.nan;frame.to_csv(path,index=False)
    cfg['inputs'].update(mode='model',model_file=str(model_path),trusted_model=True)
    def forbidden(*a,**kw):raise AssertionError('No refit')
    monkeypatch.setattr(Ridge,'fit',forbidden)
    bundle=cmd_report(overrides=cfg)
    assert bundle.task_analysis['coverage']['predicted_rows']==55
    assert next(m for m in bundle.overall_performance if m.metric=='mae').n==55


def test_descriptive_ignores_model_and_calibration_inputs(tmp_path,monkeypatch):
    cfg,frame,path=fixture(tmp_path,'binary',mode='descriptive')
    cfg['inputs'].update(model_file='untrusted.pkl',trusted_model=False,calibration_csv=str(path))
    bundle=cmd_report(overrides=cfg)
    assert bundle.model_type=='' and bundle.n_val==0


def test_missing_probability_rows_preserve_coverage(tmp_path):
    cfg,frame,path=fixture(tmp_path,'multiclass')
    frame.loc[:6,'p0']=np.nan;frame.to_csv(path,index=False)
    bundle=cmd_report(overrides=cfg)
    assert bundle.task_analysis['coverage']['predicted_rows']==53
    assert next(m for m in bundle.overall_performance if m.metric=='accuracy').n==53


def test_survival_rankings_have_no_probability_or_threshold_metrics(tmp_path):
    pytest.importorskip('lifelines');pytest.importorskip('sksurv')
    cfg,frame,path=fixture(tmp_path,'survival');frame['ranking']=np.arange(60,dtype=float)
    frame.to_csv(path,index=False);cfg['inputs'].pop('survival_columns');cfg['inputs']['risk_score_column']='ranking'
    bundle=cmd_report(overrides=cfg);metrics={m.metric:m for m in bundle.overall_performance}
    assert metrics['harrell_c'].value is not None
    assert metrics['mean_risk'].value is None and metrics['ipcw_brier'].value is None and metrics['recall'].value is None
    assert bundle.threshold_value is None


@pytest.mark.parametrize('task',['binary','multiclass','regression','survival'])
def test_empty_dataset_audit_marks_every_model_metric_unavailable(tmp_path,task):
    cfg,frame,path=fixture(tmp_path,task,mode='descriptive');frame.iloc[:0].to_csv(path,index=False)
    bundle=cmd_report(overrides=cfg)
    assert bundle.n_test==0 and bundle.task_analysis['coverage']['predicted_rows']==0
    assert not _has_evidence(bundle,'overall_uncertainty')


@pytest.mark.parametrize('task',['binary','multiclass','regression','survival'])
def test_training_request_without_outcomes_returns_partial_without_training(tmp_path,task):
    cfg,frame,path=fixture(tmp_path,task,outcomes=False)
    cfg.pop('inputs');cfg['dataset'].update(name='custom',csv=str(path),train_csv=str(path))
    bundle=cmd_report(overrides=cfg)
    assert bundle.task_analysis['audit_status']=='partial' and bundle.task_analysis['requested_workflow']=='train'
    assert bundle.task_analysis['coverage']['predicted_rows']==0
    assert 'not performed' in bundle.task_analysis['method_status'][0]['reason']


def test_survival_incomplete_pairs_and_reference_keep_censoring_explicit(tmp_path):
    pytest.importorskip('lifelines');pytest.importorskip('sksurv')
    cfg,frame,path=fixture(tmp_path,'survival');frame.loc[:9,'event']=np.nan;frame.to_csv(path,index=False)
    ref=pd.DataFrame({'time':np.arange(1,31,dtype=float),'event':np.arange(30)%2})
    ref_path=tmp_path/'reference.csv';ref.to_csv(ref_path,index=False);cfg['inputs']['reference_csv']=str(ref_path)
    bundle=cmd_report(overrides=cfg);metrics={m.metric:m for m in bundle.overall_performance}
    assert bundle.task_analysis['coverage']['paired_rows']==50
    assert metrics['ipcw_brier'].value is not None and metrics['ipcw_brier'].n==50
    assert metrics['mean_risk'].n==60
    # Missing event values do not join the censored count.
    assert bundle.task_analysis['descriptive_audit']['overall']['event_status_missing']==10


def test_survival_cox_ranking_is_available_without_an_evaluation_horizon(tmp_path):
    pytest.importorskip('lifelines');pytest.importorskip('sksurv')
    import joblib
    from lifelines import CoxPHFitter
    cfg,frame,path=fixture(tmp_path,'survival');frame['x']=np.random.default_rng(7).normal(size=60)
    model=CoxPHFitter(penalizer=.1).fit(frame[['x','time','event']],'time','event')
    model_path=tmp_path/'cox.joblib';joblib.dump(model,model_path);frame.to_csv(path,index=False)
    cfg['metrics'].pop('horizons');cfg['metrics'].pop('primary_horizon')
    cfg['inputs']={'mode':'model','model_file':str(model_path),'trusted_model':True,'evaluation_csv':str(path)}
    bundle=cmd_report(overrides=cfg);metrics={m.metric:m for m in bundle.overall_performance}
    assert metrics['harrell_c'].value is not None and metrics['ipcw_brier'].value is None
    assert bundle.task_analysis['ranking_source']=='model.predict_log_partial_hazard'


def test_benchmark_does_not_label_an_untrained_partial_model_executed(tmp_path):
    import yaml
    from cft.runtime.task_benchmark import run_task_benchmark
    cfg,frame,path=fixture(tmp_path,'regression',outcomes=False);cfg.pop('inputs')
    cfg['dataset'].update(csv=str(path),train_csv=str(path))
    matrix={'base':cfg,'core_only':False,'matrix':{'datasets':['custom'],'models':['ridge'],'methods':['baseline'],'seeds':[42]},'output_dir':str(tmp_path/'bench')}
    source=tmp_path/'matrix.yaml';source.write_text(yaml.safe_dump(matrix),encoding='utf-8')
    rows=run_task_benchmark(source)
    assert rows[0]['status']=='partial' and 'not performed' in rows[0]['reason']


def test_survival_case_weights_retain_descriptions_without_unweighted_substitution(tmp_path):
    cfg,frame,path=fixture(tmp_path,'survival');frame['w']=np.where(frame.Sex=='F',1.,3.);frame.to_csv(path,index=False)
    cfg['dataset']['sample_weight']='w'
    bundle=cmd_report(overrides=cfg);metrics={m.metric:m for m in bundle.overall_performance}
    assert metrics['mean_risk'].value==pytest.approx(.35)
    assert metrics['harrell_c'].value is None and 'weights' in metrics['harrell_c'].reason
    assert bundle.task_analysis['descriptive_audit']['groups'][0]['rows']['F']['share']==pytest.approx(.25)


def test_missing_positive_definition_is_partial_but_contradictory_definition_is_error(tmp_path):
    cfg,frame,path=fixture(tmp_path,'binary');frame.outcome=np.where(frame.outcome==1,'yes','no');frame.to_csv(path,index=False)
    cfg['inputs'].pop('positive_class')
    bundle=cmd_report(overrides=cfg)
    assert bundle.task_analysis['audit_status']=='partial'
    assert any('positive_class' in r['reason'] for r in bundle.task_analysis['metric_availability'])
    cfg['inputs']['positive_class']='other'
    with pytest.raises(ValueError,match='positive_class'):cmd_report(overrides=cfg)


def test_declared_survival_event_mapping_is_applied_without_imputing_missing(tmp_path):
    cfg,frame,path=fixture(tmp_path,'survival',mode='descriptive')
    frame.event=np.where(frame.event==1,'dead','alive');frame.loc[0,'event']=None;frame.to_csv(path,index=False)
    cfg['dataset']['event_mapping']={'dead':1,'alive':0}
    bundle=cmd_report(overrides=cfg)
    assert bundle.task_analysis['descriptive_audit']['overall']['event_status_missing']==1
    assert bundle.task_analysis['descriptive_audit']['overall']['right_censored']==40
