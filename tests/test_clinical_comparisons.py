"""Actual optional postprocessors, strict statuses and external curve contracts."""
import copy
import hashlib
from types import SimpleNamespace
import numpy as np
import pandas as pd
import pytest
import yaml
from cft.posthoc.binary_external import EXTERNAL_BINARY, apply_clinical_external
from cft.posthoc.common import IncompatiblePostprocessor
from cft.posthoc.equisurv_adapter import external_equisurv, write_equisurv_curves
from cft.tasks import validate_methods


def context(name):
    rng=np.random.default_rng(4);n=400
    a=np.repeat(['F','M'],n//2);p=rng.uniform(.05,.95,n)
    y=rng.binomial(1,np.clip(p+np.where(a=='F',-.1,.1),.01,.99))
    pt=np.linspace(.01,.99,80);at=np.repeat(['F','M'],40)
    return SimpleNamespace(method=name,method_params={'reference_group':'M','num_class_thresh':15,'num_roc_margin':5},
        ds=SimpleNamespace(A_val=pd.Series(a),A_test=pd.Series(at),y_val=pd.Series(y),y_test=pd.Series(np.zeros(80)),sensitive_name='sex'),
        p_val=p,p_test=pt,yhat_val=(p>=.4).astype(int),yhat_test=(pt>=.4).astype(int),thr=.4,seed=42)


def test_shared_score_calibration_cache_matches_direct_fit_and_keys_outcomes(monkeypatch):
    from sklearn.linear_model import LogisticRegression
    from cft.metrics.fairness import _calibration_slope_intercept, _calibration_fit_cached
    ctx=context('fairlearn_dp');p=ctx.p_val;y=ctx.ds.y_val.to_numpy()
    z=np.log(p/(1-p));reference=LogisticRegression(C=1e6,max_iter=1000).fit(z[:,None],y)
    expected=(float(reference.coef_[0,0]),float(reference.intercept_[0]))
    _calibration_fit_cached.cache_clear();fit=LogisticRegression.fit;calls=[]
    def count(self,*args,**kwargs):calls.append(1);return fit(self,*args,**kwargs)
    monkeypatch.setattr(LogisticRegression,'fit',count)
    assert _calibration_slope_intercept(y,p)==expected
    assert _calibration_slope_intercept(y.copy(),p.copy())==expected and len(calls)==1
    changed=y.copy();changed[0]=1-changed[0]
    _calibration_slope_intercept(changed,p);assert len(calls)==2
    _calibration_fit_cached.cache_clear()


def test_training_probe_is_shared_across_methods_but_not_changed_base_seed(monkeypatch):
    import importlib
    from cft.cli import _run_one
    from cft.utils.config import _normalize_config
    module=importlib.import_module('cft.runtime.run');calls=[]
    def probe(*args,**kwargs):calls.append(1);return {'probe_test_marker':len(calls)}
    monkeypatch.setattr(module,'predict_A_from_X_probe',probe)
    cfg=_normalize_config({'seed':82391,'task':{'type':'binary'},'dataset':{'name':'synthetic','n':650},
        'features':{'include_sensitive':False},'metrics':{'compute_delta_baseline':False}})
    first,_=_run_one(copy.deepcopy(cfg),'baseline')
    second,_=_run_one(copy.deepcopy(cfg),'thresh_dp')
    assert first['probe_test_marker']==second['probe_test_marker']==1 and len(calls)==1
    cfg['seed']+=1
    third,_=_run_one(copy.deepcopy(cfg),'baseline')
    assert third['probe_test_marker']==2 and len(calls)==2


@pytest.mark.parametrize('method',EXTERNAL_BINARY)
def test_real_external_method_has_no_test_outcome_dependency(method):
    pytest.importorskip('fairlearn' if method.startswith('fairlearn') else 'aif360')
    ctx=context(method);before=ctx.p_test.copy()
    first=apply_clinical_external(ctx)
    ctx.ds.y_test[:]=1
    second=apply_clinical_external(ctx)
    np.testing.assert_array_equal(first.yhat_test,second.yhat_test)
    np.testing.assert_array_equal(first.p_test,second.p_test)
    np.testing.assert_array_equal(ctx.p_test,before)
    assert first.method_params['test_labels_used_for_fitting_or_prediction'] is False
    if method=='aif360_calibrated_eodds':assert np.any(first.p_test!=before)
    else:np.testing.assert_array_equal(first.p_test,before)


def test_external_no_group_collapse_or_unknown_group_fallback():
    ctx=context('fairlearn_dp');ctx.ds.A_test.iloc[0]='new'
    with pytest.raises(IncompatiblePostprocessor,match='No calibration support'):apply_clinical_external(ctx)
    pytest.importorskip('aif360')
    ctx=context('aif360_reject_option');ctx.ds.A_val.iloc[:20]='X'
    with pytest.raises(IncompatiblePostprocessor,match='exactly two'):apply_clinical_external(ctx)


def curve_fixture(tmp_path):
    source=tmp_path/'data.csv';source.write_text('x\n1\n2\n3\n4\n')
    parts={'train':pd.DataFrame({'source_row':[0,1],'sex':['F','M']}),
           'test':pd.DataFrame({'source_row':[3,2],'sex':['M','F']})}
    s=np.tile(np.array([[1.,.8,.6],[1.,.6,.2]])[None,:,:],(4,1,1))
    path=tmp_path/'curves.npz'
    write_equisurv_curves(path,source_rows=[0,1,2,3],training_rows=[0,1],group_values=['F','M'],times=[0,1,2],survival=s,dataset_path=source)
    cfg={'task':{'type':'survival'},'dataset':{'train_csv':str(source),'sensitive_attr':'sex','time_unit':'days'},
         'reporting':{'methods':['baseline','survival_equisurv']}}
    params={'curves_npz':str(path),'reference_weights':[.25,.75], 'source_uses_sensitive':True,
            'training_only_attested':True,'source_model':{'name':'external CoxPH','includes':['x','sex']}}
    cfg['posthoc']={'survival_equisurv':params}
    return cfg,parts,params


def test_equisurv_export_row_alignment_and_config_gate(tmp_path):
    cfg,parts,params=curve_fixture(tmp_path)
    assert 'survival_equisurv' in validate_methods(cfg)
    original,averaged,diagnostics=external_equisurv(params,cfg,parts,[1.,2.])
    np.testing.assert_allclose(original,[[.4,.8],[.2,.4]])
    np.testing.assert_allclose(averaged,[[.35,.7],[.35,.7]])
    assert diagnostics['source_training_rows']==2
    params['training_only_attested']=False
    with pytest.raises(IncompatiblePostprocessor,match='Declare'):external_equisurv(params,cfg,parts,[1.])


def test_equisurv_rejects_origin_hash_support_or_partition_mismatch(tmp_path):
    cfg,parts,params=curve_fixture(tmp_path)
    with pytest.raises(IncompatiblePostprocessor,match='support'):external_equisurv(params,cfg,parts,[3.])
    parts['train'].source_row=[0,2]
    with pytest.raises(IncompatiblePostprocessor,match='training rows'):external_equisurv(params,cfg,parts,[1.])
    parts['train'].source_row=[0,1];cfg['dataset']['landmark_days']=1
    with pytest.raises(IncompatiblePostprocessor,match='analysis origin'):external_equisurv(params,cfg,parts,[1.])


def test_binary_standard_report_retains_failed_method_without_baseline_substitute(tmp_path,monkeypatch):
    from cft import cli
    from cft.utils.config import _normalize_config
    actual=cli._run_one
    def execute(cfg,method):
        if method=='fairlearn_dp':raise ImportError('optional dependency test')
        return actual(cfg,method)
    monkeypatch.setattr(cli,'_run_one',execute)
    cfg=_normalize_config({'seed':42,'task':{'type':'binary'},'dataset':{'name':'synthetic','n':600},
        'features':{'include_sensitive':False},'metrics':{'compute_delta_baseline':False},
        'reporting':{'methods':['baseline','fairlearn_dp'],'report':{'output_dir':str(tmp_path/'report')}}})
    path=tmp_path/'config.yaml';path.write_text(yaml.safe_dump(cfg))
    bundle=cli.cmd_report(str(path))
    assert bundle.task_analysis['method_status'][1]['status']=='missing_dependency'
    assert [r['method'] for r in bundle.mitigation_results]==['baseline']
    assert 'missing_dependency' in (tmp_path/'report/report.html').read_text(encoding='utf-8')


def test_equisurv_standard_report_with_real_train_only_source_model(tmp_path):
    pytest.importorskip('lifelines');pytest.importorskip('sksurv')
    from lifelines import CoxPHFitter
    from cft.reporting.survival import generate_survival_report
    rng=np.random.default_rng(10);n=400
    age=rng.normal(60,8,n);sex=rng.choice(['F','M'],n)
    failure=rng.exponential(30*np.exp(-.03*(age-60)-.6*(sex=='M')))
    censor=rng.exponential(50,n)
    data=pd.DataFrame({'age':age,'sex':sex,'time':np.minimum(failure,censor),'event':failure<=censor})
    source=tmp_path/'survival.csv';data.to_csv(source,index=False)
    cfg={'seed':42,'task':{'type':'survival'},'dataset':{'train_csv':str(source),'duration':'time','event':'event','sensitive_attr':'sex','time_unit':'days'},
         'features':{'predictor_columns':['age']},'model':{'name':'coxph','params':{'penalizer':.1}},
         'threshold':{'strategy':'fixed','value':.5},'metrics':{'horizons':[5.,10.],'primary_horizon':10.,'bootstrap_samples':0},
         'reporting':{'methods':['baseline'],'report':{'output_dir':str(tmp_path/'report')}}}
    generate_survival_report(cfg)
    membership=pd.read_csv(tmp_path/'report/partition_membership.csv')
    training=membership.loc[membership.split=='train','source_row'].to_numpy()
    fit=data.loc[training,['age','time','event']].copy();fit['sex_code']=(data.loc[training,'sex']=='M').astype(int)
    model=CoxPHFitter(penalizer=.1).fit(fit,duration_col='time',event_col='event')
    times=[0.,5.,10.,15.];curves=[]
    for value in ['F','M']:
        x=data[['age']].copy();x['sex_code']=int(value=='M')
        s=model.predict_survival_function(x,times=times).to_numpy().T;s[:,0]=1
        curves.append(s)
    path=tmp_path/'curves.npz'
    write_equisurv_curves(path,source_rows=np.arange(n),training_rows=training,group_values=['F','M'],times=times,
                          survival=np.stack(curves,axis=1),dataset_path=source)
    cfg['reporting']['methods']=['baseline','survival_equisurv']
    cfg['posthoc']={'survival_equisurv':{'curves_npz':str(path),'reference_weights':[.5,.5],
        'source_uses_sensitive':True,'training_only_attested':True,
        'source_model':{'name':'CoxPH','params':{'penalizer':.1},'predictors':['age','sex_code']}}}
    bundle=generate_survival_report(cfg)
    rows=bundle.task_analysis['interventions']
    assert len(rows)==3 and all(r['status']=='executed' for r in rows),rows
    assert rows[1]['role']=='source_baseline' and rows[2]['calibration_n']==0
    text=(tmp_path/'report/report.html').read_text(encoding='utf-8')
    assert 'EquiSurv source model (observed sensitive input)' in text
    assert (tmp_path/'report/posthoc_survival_equisurv_predictions.csv').exists()
    assert bundle.include_sensitive_in_model is False
