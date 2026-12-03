"""Empirical floors, training-only selection and actual report integration."""
import copy
import json
from types import SimpleNamespace
import numpy as np
import pandas as pd
import pytest
from cft.posthoc.binary_floors import fit_floor,apply_clinical_floor
from cft.posthoc.common import IncompatiblePostprocessor
from cft.runtime.model_selection import search_model


@pytest.mark.parametrize('method',['postproc_min_specificity','postproc_min_npv','postproc_min_ppv'])
def test_floor_matches_independent_exhaustive_validation_search(method):
    p=np.tile(np.linspace(.95,.05,12),2);y=np.tile([1,1,1,0,1,0,1,0,0,0,0,0],2);a=np.repeat(['F','M'],12)
    thresholds,stats=fit_floor(p,y,a,method=method,floor=.7,minimum=2)
    for g in ['F','M']:
        mask=a==g;s=p[mask];v=y[mask];scores=[]
        for t in np.r_[np.nextafter(s.max(),np.inf),np.unique(s)]:
            pred=s>=t;tp=np.sum(pred&(v==1));tn=np.sum(~pred&(v==0));fp=np.sum(pred&(v==0));fn=np.sum(~pred&(v==1))
            numerator,denom=(tn,tn+fp) if method.endswith('specificity') else ((tn,tn+fn) if method.endswith('npv') else (tp,tp+fp))
            if denom>=2 and numerator/denom>=.7-1e-12:scores.append(.5*(tp/(tp+fn)+tn/(tn+fp)))
        assert stats[g]['achieved_validation_rate']>=.7 and stats[g]['denominator']>=2
        assert stats[g]['balanced_accuracy']==pytest.approx(max(scores))
        assert np.isfinite(thresholds[g])


def test_floor_infeasibility_and_undefined_predictive_values_are_explicit():
    for method in ['postproc_min_ppv','postproc_min_npv']:
        with pytest.raises(IncompatiblePostprocessor,match='infeasible'):
            fit_floor(np.full(20,.5),np.tile([0,1],10),np.repeat('F',20),method=method,floor=.9,minimum=5)


def test_floor_inference_never_reads_test_truth_and_needs_group():
    from cft.methods.catalog import mitigation_requires_a
    p=np.linspace(.01,.99,40);y=(p>.4).astype(int)
    ctx=SimpleNamespace(method='postproc_min_specificity',method_params={'min_tnr':.9,'min_denominator':2},
        p_val=p,p_test=p,ds=SimpleNamespace(y_val=pd.Series(y),A_val=pd.Series(['F']*20+['M']*20),A_test=pd.Series(['F']*20+['M']*20)))
    # Give each validation group both outcomes.
    ctx.ds.A_val=pd.Series(np.tile(['F','M'],20));ctx.ds.A_test=ctx.ds.A_val
    out=apply_clinical_floor(ctx)
    assert np.array_equal(out.p_test,p)
    assert mitigation_requires_a(ctx.method)
    assert 'fitted_groups' in out.method_params


@pytest.mark.parametrize('task,name',[('binary','logreg'),('multiclass','hgb'),('regression','ridge'),('regression','hgb_regressor')])
def test_search_is_seeded_grouped_and_preprocessing_sees_only_inner_fit(monkeypatch,task,name):
    import cft.runtime.model_selection as module
    rng=np.random.default_rng(4);n=240;x=pd.DataFrame({'x':rng.normal(size=n),'category':np.tile(['a','b'],120)})
    y=2*x.x.to_numpy()+rng.normal(size=n) if task=='regression' else np.digitize(x.x,[-.5,.5]) if task=='multiclass' else (x.x>0).astype(int).to_numpy()
    groups=np.repeat(np.arange(80),3);seen=[];actual=module.build_preprocessor
    def track(frame):seen.append(frame.index.tolist());return actual(frame)
    monkeypatch.setattr(module,'build_preprocessor',track)
    cfg={'seed':42,'model':{'name':name,'params':{'max_iter':12} if name.startswith('hgb') else ({'solver':'sag'} if name=='ridge' else {})},'tuning':{'enabled':True}}
    chosen,result=search_model(cfg,task,x,y,groups=groups,weights=np.linspace(1,2,n))
    assert result['rounds']==1 and len(result['candidate_results'])==3
    assert seen[0]==result['inner_fit_indices']
    assert not set(groups[result['inner_fit_indices']])&set(groups[result['inner_selection_indices']])
    assert not result['validation_used_for_selection'] and not result['test_used_for_selection']
    again,repeat=search_model(cfg,task,x,y,groups=groups,weights=np.linspace(1,2,n))
    assert again==chosen and repeat['candidate_results']==result['candidate_results']


def test_full_regression_tuning_is_invariant_to_outer_test_outcomes(tmp_path):
    from cft.runtime.task_audit import generate_task_report
    from cft.utils.config import _normalize_config
    rng=np.random.default_rng(5);n=300
    frame=pd.DataFrame({'x':rng.normal(size=n),'sex':np.tile(['F','M'],150)})
    frame['y']=3*frame.x+rng.normal(size=n);source=tmp_path/'data.csv';frame.to_csv(source,index=False)
    cfg=_normalize_config({'seed':42,'task':{'type':'regression'},'dataset':{'name':'custom','csv':str(source),'label':'y','sensitive_attr':'sex'},
        'model':{'name':'ridge','params':{'alpha':1.}},'tuning':{'enabled':True},'reporting':{'methods':['baseline'],'report':{'output_dir':str(tmp_path/'report')}}})
    first=generate_task_report(cfg)
    membership=pd.read_csv(tmp_path/'report/partition_membership.csv')
    frame.loc[membership.loc[membership.split=='test','source_row'],'y']+=10000;frame.to_csv(source,index=False)
    second=generate_task_report(cfg)
    assert first.model_selection==second.model_selection
    assert first.model_selection['outer_train_n']==first.n_train
    assert (tmp_path/'report/model_search.json').exists()
    assert 'Model parameter search' not in (tmp_path/'report/report.html').read_text(encoding='utf-8')
    from cft.reporting.render import render_html_report
    second.resolved_config['reporting']['report']['include_analysis_details']=True
    assert 'Model parameter search' in render_html_report(second)
    assert 'Parameter search candidates' in render_html_report(second)
    assert first.overall_performance[0].value!=second.overall_performance[0].value


def test_binary_search_reused_across_postprocessors_without_mutating_requested_config(monkeypatch):
    import cft.runtime.model_selection as module
    from cft.cli import _run_one
    from cft.utils.config import _normalize_config
    original=module.search_model;calls=[]
    def search(*args,**kwargs):calls.append(1);return original(*args,**kwargs)
    monkeypatch.setattr(module,'search_model',search)
    cfg=_normalize_config({'seed':71391,'task':{'type':'binary'},'dataset':{'name':'synthetic','n':600},
        'features':{'include_sensitive':False},'metrics':{'compute_delta_baseline':False},'tuning':{'enabled':True}})
    requested=copy.deepcopy(cfg)
    first,_=_run_one(cfg,'baseline')
    cfg['method']={'name':'postproc_min_ppv','params':{'min_ppv':0.,'min_denominator':1}}
    second,_=_run_one(cfg,'postproc_min_ppv')
    assert len(calls)==1 and first['model_selection']==second['model_selection']
    assert cfg['model']==requested['model']


def test_binary_group_metadata_never_enters_predictor_columns():
    from cft.datasets._frame_split import split_frame
    n=100;df=pd.DataFrame({'x':np.arange(n),'sex':np.tile(['F','M'],50),'y':np.tile([0,1],50),'__cft_tuning_group':np.repeat(np.arange(25),4)})
    split=split_frame(df,sensitive_name='sex',label_name='y',seed=42)
    assert split.feature_names==['x']
    assert len(split.X_train.attrs['cft_group_ids'])==len(split.X_train)


@pytest.mark.parametrize('name',['coxph','survival_forest'])
def test_optional_survival_search_uses_censored_targets(name):
    pytest.importorskip('lifelines');pytest.importorskip('sksurv')
    rng=np.random.default_rng(91);age=rng.normal(size=240)
    failure=rng.exponential(20*np.exp(-.3*age));censor=rng.exponential(50,240)
    cfg={'seed':42,'model':{'name':name,'params':{}},'tuning':{'enabled':True,
        'candidates':[{'penalizer':p} for p in [.01,.1,1.]] if name=='coxph' else [{'n_estimators':6,'min_samples_leaf':p} for p in [5,10,20]]}}
    _,result=search_model(cfg,'survival',pd.DataFrame({'age':age}),np.minimum(failure,censor),event=failure<=censor)
    assert result['objective']=='Harrell C-index'
    assert all(r['status']=='executed' for r in result['candidate_results']),result


@pytest.mark.parametrize('name',['coxph','survival_forest'])
def test_optional_survival_report_records_parameter_search(tmp_path,name):
    pytest.importorskip('lifelines');pytest.importorskip('sksurv')
    from cft.reporting.survival import generate_survival_report
    rng=np.random.default_rng(91);n=240;age=rng.normal(65,8,n)
    failure=rng.exponential(20*np.exp(-.03*(age-65)));censor=rng.exponential(50,n)
    source=tmp_path/'survival.csv'
    pd.DataFrame({'age':age,'sex':np.tile(['F','M'],n//2),'time':np.minimum(failure,censor),
                  'event':failure<=censor}).to_csv(source,index=False)
    cfg={'seed':42,'task':{'type':'right_censored_survival'},
        'dataset':{'train_csv':str(source),'duration':'time','event':'event','sensitive_attr':'sex'},
        'features':{'predictor_columns':['age']},'model':{'name':name,'params':{'penalizer':.1} if name=='coxph' else {'n_estimators':6}},
        'tuning':{'enabled':True},'threshold':{'strategy':'fixed','value':.2},
        'metrics':{'horizons':[5,10],'primary_horizon':10,'bootstrap_samples':0},
        'reporting':{'methods':['baseline'],'report':{'output_dir':str(tmp_path/'report'),'include_analysis_details':True}}}
    bundle=generate_survival_report(cfg)
    assert bundle.model_selection['outer_train_n']==bundle.n_train
    assert bundle.model_params==bundle.model_selection['selected_params']
    assert (tmp_path/'report/model_search.json').exists()
    assert 'Parameter search candidates' in (tmp_path/'report/report.html').read_text(encoding='utf-8')
