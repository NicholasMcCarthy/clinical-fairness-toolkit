import copy
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from cft.cli import cmd_report


def config(tmp_path,task,frame,**inputs):
    path=tmp_path/'evaluation.csv';frame.to_csv(path,index=False)
    return {'task':{'type':task},'dataset':{'label':'y','sensitive_attr':'sex'},
        'inputs':{'mode':'predictions','evaluation_csv':str(path),**inputs},
        'reporting':{'methods':['baseline'],'report':{'output_dir':str(tmp_path/'report')}},
        'metrics':{'min_group_n':1}}


@pytest.mark.parametrize('task',['binary','multiclass','regression'])
def test_prediction_csv_native_targets_and_unknown_fit_history(tmp_path,task,monkeypatch):
    frame=pd.DataFrame({'sex':['F','M']*15,'y':np.arange(30)%3})
    if task=='binary':
        frame['y']=np.arange(30)%2;frame['prob']=.1+.8*frame.y;inputs={'prediction_column':'prob'}
    elif task=='multiclass':
        frame['y']=np.array(['z','a','m'])[frame.y];inputs={'classes':['z','a','m'],'probability_columns':['pz','pa','pm']}
        for c,col in zip(inputs['classes'],inputs['probability_columns']):frame[col]=np.where(frame.y==c,.8,.1)
    else:frame['prediction']=frame.y+.1;inputs={'prediction_column':'prediction'}
    cfg=config(tmp_path,task,frame,**inputs)
    from sklearn.linear_model import LogisticRegression,Ridge
    def forbidden(*a,**kw):raise AssertionError('No estimator fitting is allowed in an external audit')
    monkeypatch.setattr(LogisticRegression,'fit',forbidden);monkeypatch.setattr(Ridge,'fit',forbidden)
    bundle=cmd_report(overrides=cfg)
    perf={m.metric:m.value for m in bundle.overall_performance}
    assert perf['accuracy' if task!='regression' else 'mae']==pytest.approx(1. if task!='regression' else .1)
    assert bundle.n_test==30 and bundle.n_train==0 and bundle.model_selection=={}
    assert bundle.task_analysis['audit_input_contract']['model_fit']=='not performed'
    assert (tmp_path/'report/report.html').exists()
    assert not any(n.get('details',{}).get('model_fit')=='training' for n in bundle.report_notes)


@pytest.mark.parametrize('prediction_mode',[True,False])
def test_cli_roles_with_and_without_model_training(tmp_path,monkeypatch,prediction_mode):
    from cft.cli import main
    import sys
    frame=pd.DataFrame({'x':np.arange(80),'y':np.arange(80)*2.,'sex':['F','M']*40,'prediction':np.arange(80)*2.+1})
    path=tmp_path/'data.csv';frame.to_csv(path,index=False);out=tmp_path/'cli-report'
    args=['cft','report','--task','regression','--predictions' if prediction_mode else '--data',str(path),
        '--outcome','y','--sensitive-attr','sex','--output',str(out)]
    args+=['--prediction-column','prediction'] if prediction_mode else ['--predictors','x']
    monkeypatch.setattr(sys,'argv',args);main()
    assert (out/'report.html').exists()


@pytest.mark.parametrize('task',['binary','multiclass','regression'])
def test_frozen_sklearn_pipeline_matches_direct_predictions(tmp_path,task,monkeypatch):
    import joblib
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression,Ridge
    rng=np.random.default_rng(7);frame=pd.DataFrame({'x':rng.normal(size=60),'sex':np.arange(60)%2})
    x=frame[['x','sex']];y=frame.x*2+frame.sex if task=='regression' else np.arange(60)%(3 if task=='multiclass' else 2)
    model=make_pipeline(StandardScaler(),Ridge() if task=='regression' else LogisticRegression()).fit(x,y)
    expected=model.predict(x) if task=='regression' else model.predict_proba(x)
    path=tmp_path/'pipeline.joblib';joblib.dump(model,path);frame['y']=y
    cfg=config(tmp_path,task,frame,mode='model',model_file=str(path),trusted_model=True)
    def forbidden(*a,**kw):raise AssertionError('The supplied estimator must stay frozen')
    monkeypatch.setattr(type(model[-1]),'fit',forbidden)
    bundle=cmd_report(overrides=cfg)
    saved=pd.read_csv(tmp_path/'report/evaluation_predictions.csv')
    actual=saved['prediction'].to_numpy() if task in ('regression','binary') else saved.filter(like='prediction_').to_numpy()
    np.testing.assert_allclose(actual,expected[:,1] if task=='binary' else expected)
    assert bundle.include_sensitive_in_model is True


def test_interventions_need_separate_calibration_and_overlap_is_rejected(tmp_path):
    frame=pd.DataFrame({'sex':['F','M']*20,'y':np.arange(40)/4,'prediction':np.arange(40)/5})
    cfg=config(tmp_path,'regression',frame,prediction_column='prediction')
    cfg['reporting']['methods']=['baseline','regression_wasserstein']
    bundle=cmd_report(overrides=cfg)
    assert bundle.task_analysis['method_status'][1]['status']=='incompatible'
    cfg['inputs']['calibration_csv']=cfg['inputs']['evaluation_csv']
    with pytest.raises(ValueError,match='separate'):cmd_report(overrides=cfg)
    calibration=frame.copy();calibration['prediction']+=.1;path=tmp_path/'calibration.csv';calibration.to_csv(path,index=False)
    cfg['inputs']['calibration_csv']=str(path)
    bundle=cmd_report(overrides=cfg)
    assert bundle.task_analysis['method_status'][1]['status']=='executed'


def test_probability_contract_and_trust_fail_before_report(tmp_path):
    frame=pd.DataFrame({'sex':['F','M'],'y':[0,1],'prob':[.2,1.2]})
    cfg=config(tmp_path,'binary',frame,prediction_column='prob')
    with pytest.raises(ValueError,match='Probabilities'):cmd_report(overrides=cfg)
    cfg['inputs'].update(mode='model',model_file=str(tmp_path/'missing.pkl'))
    with pytest.raises(ValueError,match='trust'):cmd_report(overrides=cfg)


def test_context_only_config_combines_with_prediction_roles(tmp_path):
    import yaml
    frame=pd.DataFrame({'sex':['F','M']*5,'y':[0,1]*5,'prob':[.2,.8]*5})
    cfg=config(tmp_path,'binary',frame,prediction_column='prob')
    path=tmp_path/'context.yaml';path.write_text(yaml.safe_dump({'reporting':{'project':{'name':'Supplied context'}}}))
    bundle=cmd_report(str(path),overrides=cfg)
    assert bundle.project_name=='Supplied context' and bundle.threshold_strategy=='fixed'
    assert bundle.mitigation_results==[]


def test_named_binary_labels_require_explicit_positive_semantics(tmp_path):
    frame=pd.DataFrame({'sex':['F','M']*5,'y':['no','yes']*5,'prob':[.1,.9]*5})
    cfg=config(tmp_path,'binary',frame,prediction_column='prob',positive_class='yes')
    bundle=cmd_report(overrides=cfg)
    assert next(m.value for m in bundle.overall_performance if m.metric=='accuracy')==1.
    assert bundle.schema_version=='1.3'


@pytest.mark.parametrize('inputs',[{'mode':'prediction'},{'model_file':'model.pkl'},{'mode':'train','model_file':'model.pkl'}])
def test_external_input_typo_never_falls_back_to_training(inputs,monkeypatch):
    import cft.runtime.task_audit as audit
    def forbidden(*a,**kw):raise AssertionError('No implicit training fallback')
    monkeypatch.setattr(audit,'generate_task_report',forbidden)
    with pytest.raises(ValueError,match='mode'):
        cmd_report(overrides={'task':{'type':'regression'},'inputs':inputs})


def test_binary_postprocessors_use_calibration_only(tmp_path):
    rng=np.random.default_rng(3)
    frame=pd.DataFrame({'y':np.tile([0,1,1,0],40),'sex':np.tile(['F','F','M','M'],40),'prob':rng.uniform(.05,.95,160)})
    cfg=config(tmp_path,'binary',frame,prediction_column='prob')
    calibration=frame.copy();calibration['prob']=rng.uniform(.05,.95,160)
    path=tmp_path/'calibration.csv';calibration.to_csv(path,index=False)
    cfg['inputs']['calibration_csv']=str(path)
    cfg['reporting']['methods']=['baseline','thresh_dp','postproc_min_sensitivity','deferral_uncertainty']
    first=cmd_report(overrides=cfg)
    assert all(r['status']=='executed' for r in first.task_analysis['method_status'])
    frame.y=1-frame.y;frame.to_csv(cfg['inputs']['evaluation_csv'],index=False)
    second=cmd_report(overrides=cfg)
    assert [r.get('params') for r in first.mitigation_results]==[r.get('params') for r in second.mitigation_results]


@pytest.mark.parametrize('kind',['lifelines','sksurv_pipeline','curves'])
def test_survival_model_and_curve_inputs_preserve_censoring(tmp_path,kind,monkeypatch):
    pytest.importorskip('lifelines');pytest.importorskip('sksurv')
    import joblib
    from lifelines import CoxPHFitter
    rng=np.random.default_rng(9)
    frame=pd.DataFrame({'x':rng.normal(size=210),'time':rng.uniform(1,25,210),
        'event':rng.binomial(1,.7,210),'sex':np.tile(['F','M'],105),'pid':np.arange(210)})
    train=frame.iloc[:120].copy();evaluation=frame.iloc[120:].copy();horizon=5.
    model=CoxPHFitter(penalizer=.1).fit(train[['x','time','event']],'time','event')
    expected=1-model.predict_survival_function(evaluation[['x']],times=[horizon]).to_numpy().T[:,0]
    cfg=config(tmp_path,'survival',evaluation)
    cfg['dataset'].update(duration='time',event='event',group_id='pid',time_unit='days')
    cfg['metrics'].update(horizons=[horizon],primary_horizon=horizon)
    reference=tmp_path/'reference.csv';train.to_csv(reference,index=False);cfg['inputs']['reference_csv']=str(reference)
    if kind=='curves':
        evaluation['s5']=1-expected;evaluation.to_csv(cfg['inputs']['evaluation_csv'],index=False)
        cfg['inputs']['survival_columns']={horizon:'s5'}
    else:
        if kind=='sksurv_pipeline':
            from sklearn.pipeline import make_pipeline
            from sklearn.preprocessing import StandardScaler
            from sksurv.linear_model import CoxPHSurvivalAnalysis
            from sksurv.util import Surv
            model=make_pipeline(StandardScaler(),CoxPHSurvivalAnalysis()).fit(train[['x']],Surv.from_arrays(train.event.astype(bool),train.time))
            expected=1-np.array([curve(horizon) for curve in model[-1].predict_survival_function(model[:-1].transform(evaluation[['x']]))])
        path=tmp_path/'survival.joblib';joblib.dump(model,path)
        cfg['inputs'].update(mode='model',model_file=str(path),trusted_model=True)
        def forbidden(*a,**kw):raise AssertionError('Survival source model must not be fitted')
        monkeypatch.setattr(type(model),'fit',forbidden)
    bundle=cmd_report(overrides=cfg)
    saved=pd.read_csv(tmp_path/'report/evaluation_predictions.csv')
    np.testing.assert_allclose(saved.prediction_0,expected)
    perf={m.metric:m.value for m in bundle.overall_performance}
    assert 'ipcw_brier' in perf and perf['ipcw_brier']>=0
    assert bundle.n_train==0 and bundle.survival_analysis['primary_horizon']==5.
    assert bundle.task_analysis['audit_input_contract']['model_fit']=='not performed'
