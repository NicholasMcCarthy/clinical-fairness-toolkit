"""Analytical programs, censoring contracts and actual report integration."""
import copy
import numpy as np
import pandas as pd
import pytest

from cft.posthoc.common import IncompatiblePostprocessor
from cft.posthoc.regression import WassersteinRepair, GroupConformal
from cft.posthoc.multiclass import MulticlassTransitionLP, FairProjection, LinearPost, sample_policy
from cft.posthoc.survival import (km_pseudo_risk, SurvivalMulticalibration,
                                 ConformalSurvivalDistribution, average_sensitive_curves)
from cft.posthoc.evaluation import multiclass_summary
from cft.tasks import method_capability


def test_transport_closes_location_gap_and_alpha_endpoints():
    p = np.r_[np.arange(50), np.arange(50)+20.].astype(float)
    a = np.repeat(['a','b'],50)
    full = WassersteinRepair().fit(p,a).transform(p,a)
    np.testing.assert_allclose(full[:50], full[50:])
    np.testing.assert_allclose(WassersteinRepair(alpha=1).fit(p,a).transform(p,a), p)
    partial = WassersteinRepair(alpha=.25).fit(p,a).transform(p,a)
    np.testing.assert_allclose(partial, .5*p+.5*full)
    with pytest.raises(IncompatiblePostprocessor, match='support'):
        WassersteinRepair().fit(p,a).transform([1.],['new'])


def test_group_conformal_rank_cluster_units_and_small_sample():
    obj = GroupConformal(miscoverage=.5).fit(np.zeros(6), [1,2,3,4,5,6], ['a']*6,
                                           cluster=[1,1,2,2,3,3])
    assert obj.counts['a'] == 3 and obj.radii['a'] == 4
    np.testing.assert_allclose(obj.transform([10.],['a']), [[6.,14.]])
    tiny = GroupConformal(miscoverage=.1).fit([0.,0.],[1.,2.],['a','a'])
    assert np.isinf(tiny.radii['a'])
    with pytest.raises(IncompatiblePostprocessor, match='weights'):
        GroupConformal().fit([1.,2.],[2.,3.],['a','b'], sample_weight=[1.,3.])


def _class_data():
    a = np.repeat(['a','b'],90)
    p = np.tile([.8,.1,.1],(180,1)); p[90:] = [.1,.8,.1]
    y = np.tile(np.arange(3),60)
    return p,y,a


@pytest.mark.parametrize('constraint',['dp','eopp','eodds'])
def test_transition_lp_conditional_constraints_and_joint_policy(constraint):
    p,y,a = _class_data()
    obj = MulticlassTransitionLP(constraint=constraint,tolerance=0).fit(p,y,a)
    assert obj.calibration_violation < 1e-8
    policy = obj.transform(p,a)
    np.testing.assert_allclose(policy.sum(axis=1),1)
    # In this balanced construction the fitted stochastic policies agree by group.
    np.testing.assert_allclose(policy[:90].mean(axis=0),policy[90:].mean(axis=0),atol=1e-8)
    np.testing.assert_array_equal(sample_policy(policy,7),sample_policy(policy,7))
    y[a=='b'] = 0
    if constraint != 'dp':
        with pytest.raises(IncompatiblePostprocessor,match='true class'):
            MulticlassTransitionLP(constraint=constraint).fit(p,y,a)


def test_fairprojection_matches_closed_form_kl_projection():
    p,_,a = _class_data()
    obj = FairProjection(tolerance=0).fit(p,a)
    policy = obj.transform(p,a)
    expected = np.sqrt(p[0]*p[-1]); expected /= expected.sum()
    np.testing.assert_allclose(policy,np.tile(expected,(len(p),1)),atol=2e-5)
    assert obj.calibration_violation < 2e-5


def test_linearpost_dual_decisions_are_valid_and_seeded():
    p,_,a = _class_data()
    obj = LinearPost(tolerance=0,seed=17).fit(p,a)
    assert obj.calibration_violation < 1e-8
    first = obj.transform(p,a)
    np.testing.assert_array_equal(first,obj.transform(p,a))
    assert np.isin(first,[0,1]).all()
    np.testing.assert_allclose(first.sum(axis=1),1)
    # The optimum common class distribution uses only classes 0 and 1.
    assert not first[:,2].any()
    with pytest.raises(IncompatiblePostprocessor,match='assume_conditional'):
        LinearPost(constraint='eodds')


def test_undefined_multiclass_gaps_are_not_zero():
    policy = np.eye(3)[[0,0,1,1]]
    metrics,_ = multiclass_summary([0,0,1,1],[0,0,1,1],policy,['a','a','b','b'], min_group_n=1)
    assert metrics['eopp_gap'] is None and metrics['eodds_gap'] is None


def test_uncensored_km_jackknife_equals_observed_horizon_outcome():
    time = np.arange(1.,21.)
    horizons = [5.,10.]
    pseudo = km_pseudo_risk(time,np.ones(20),horizons)
    np.testing.assert_allclose(pseudo,time[:,None] <= np.array(horizons),atol=1e-12)
    censored = km_pseudo_risk([1.,2.,3.,4.],[0,1,0,1],[2.5])[:,0]
    assert not np.allclose(censored,[0,1,0,0])
    with pytest.raises(IncompatiblePostprocessor,match='support'):
        km_pseudo_risk([1.,2.,3.],[0,1,0],[4.])


def test_survival_multicalibration_corrects_group_bias_and_coherent_horizons():
    t = np.tile(np.arange(1.,101.),2)
    a = np.repeat(['a','b'],100)
    risk = np.tile([.8,.9],(200,1));risk[100:]=[.1,.2]
    obj = SurvivalMulticalibration(tolerance=.001).fit(risk,t,np.ones(200),a,[25.,50.])
    pred = obj.transform(risk,a)
    for g in ['a','b']:
        np.testing.assert_allclose(pred[a==g].mean(axis=0),[.25,.5],atol=.002)
    assert np.all(np.diff(pred,axis=1)>=0) and np.all((pred>=0)&(pred<=1))


def test_csd_uncensored_quantile_calibration_and_tail_opt_in():
    times = np.linspace(1.,200.,200)
    curves = np.tile(1-times/200,(100,1))
    duration = np.arange(1.,101.)
    obj = ConformalSurvivalDistribution(n_samples=4).fit(curves,times,duration,np.ones(100),duration,np.ones(100))
    result = obj.transform(curves,times,[25.,50.,75.])
    np.testing.assert_allclose(1-result.mean(axis=0),[.25,.5,.75],atol=.025)
    assert np.all(np.diff(result,axis=1)<=0)
    with pytest.raises(IncompatiblePostprocessor,match='tail'):
        ConformalSurvivalDistribution().fit(.9+.1*curves,times,duration,np.ones(100),duration,np.ones(100))


def test_equisurv_primitive_and_native_compatibility_boundary():
    s = np.array([[[1.,.8,.6],[1.,.6,.2]]])
    np.testing.assert_allclose(average_sensitive_curves(s,[.25,.75]),[[1.,.65,.3]])
    assert method_capability('survival','survival_equisurv')['status']=='incompatible'


def test_changing_test_labels_cannot_change_fitted_postprocessors():
    from cft.posthoc.evaluation import run_native_posthoc
    val=np.r_[np.arange(30.),np.arange(30.)+20]
    a=np.repeat(['a','b'],30);truth=val+np.linspace(-2,2,60)
    cfg={'seed':42,'reporting':{'methods':['baseline','regression_wasserstein','regression_partial_transport','regression_group_conformal']}}
    first=run_native_posthoc(cfg,'regression',val,truth,a,val,truth,a)
    second=run_native_posthoc(cfg,'regression',val,truth,a,val,truth+1000,a)
    for name in first[1]:
        for key in first[1][name]:
            np.testing.assert_array_equal(first[1][name][key],second[1][name][key])
    assert first[0][0]['metrics']['mae'] != second[0][0]['metrics']['mae']


def test_weight_scaling_and_strict_conformal_sampling_contract():
    from cft.posthoc.common import weights, weighted_quantile
    np.testing.assert_allclose(weights([1e308,1e308],2),[.5,.5])
    with pytest.raises(ValueError,match='Quantiles'):
        weighted_quantile([1,2],[-.1])
    with pytest.raises(IncompatiblePostprocessor,match='Survey weights'):
        GroupConformal().fit([1,2],[2,3],['a','a'],sample_weight=[1,1.000001])


def test_multiclass_test_labels_do_not_fit_policy():
    from cft.posthoc.evaluation import run_native_posthoc
    p=np.tile([[.8,.1,.1],[.1,.8,.1],[.1,.1,.8]],(20,1))
    y=np.tile([0,1,2],20);a=np.repeat(['a','b'],30)
    cfg={'seed':42,'reporting':{'methods':['baseline','multiclass_lp','multiclass_fairprojection','multiclass_ot_dp','multiclass_linearpost']}}
    first=run_native_posthoc(cfg,'multiclass',p,y,a,p,y,a)
    second=run_native_posthoc(cfg,'multiclass',p,y,a,p,(y+1)%3,a)
    assert all(row['status']=='executed' for row in first[0]),first[0]
    for name in first[1]:
        for key in first[1][name]:
            np.testing.assert_array_equal(first[1][name][key],second[1][name][key])
    assert first[0][0]['metrics']['accuracy'] != second[0][0]['metrics']['accuracy']


@pytest.mark.parametrize('model',['coxph','survival_forest'])
def test_survival_postprocessors_standard_report(tmp_path,model):
    pytest.importorskip('lifelines');pytest.importorskip('sksurv')
    from cft.reporting.survival import generate_survival_report
    rng=np.random.default_rng(42);n=500
    age=rng.normal(65,8,n);failure=rng.exponential(20*np.exp(-.03*(age-65)))
    censor=rng.exponential(50,n)
    source=tmp_path/'survival.csv'
    pd.DataFrame({'age':age,'sex':rng.choice(['F','M'],n),'time':np.minimum(failure,censor),'event':failure<=censor}).to_csv(source,index=False)
    observed_source=source.read_bytes()
    cfg={'seed':42,'task':{'type':'survival'},'dataset':{'train_csv':str(source),'duration':'time','event':'event','sensitive_attr':'sex'},
         'features':{'predictor_columns':['age']},'model':{'name':model,'params':{'penalizer':.1} if model=='coxph' else {'n_estimators':15,'min_samples_leaf':5}},
         'threshold':{'strategy':'fixed','value':.5},'metrics':{'horizons':[5.,10.],'primary_horizon':10.,'bootstrap_samples':0},
         'reporting':{'methods':['baseline','survival_multicalibration','survival_csd'],'report':{'output_dir':str(tmp_path/'report')}},
         'posthoc':{'survival_csd':{'allow_linear_tail':True,'n_samples':8},'survival_multicalibration':{'min_cell':5}}}
    bundle=generate_survival_report(cfg)
    assert source.read_bytes()==observed_source
    states=bundle.task_analysis['interventions']
    assert all(r['status']=='executed' for r in states),states
    assert 'Mitigation &amp; trade-offs' in (tmp_path/'report/report.html').read_text(encoding='utf-8')
    assert (tmp_path/'report/posthoc_results.json').exists()
    assert (tmp_path/'report/fitted_survival_pipeline.joblib').exists()


@pytest.mark.parametrize('task,methods',[
    ('regression',['regression_wasserstein','regression_partial_transport','regression_group_conformal']),
    ('multiclass',['multiclass_lp','multiclass_fairprojection','multiclass_ot_dp','multiclass_linearpost'])])
def test_native_methods_render_standard_comparisons_and_test_labels_do_not_fit(tmp_path,task,methods):
    from cft.runtime.task_audit import generate_task_report
    from cft.utils.config import _normalize_config
    rng=np.random.default_rng(42);n=600;x=rng.normal(size=n)
    y=3*x+rng.normal(size=n) if task=='regression' else pd.cut(x,[-np.inf,-.5,.5,np.inf],labels=['a','b','c']).astype(str)
    source=tmp_path/'data.csv'
    pd.DataFrame({'x':x,'sex':rng.choice(['F','M'],n),'y':y}).to_csv(source,index=False)
    cfg=_normalize_config({'seed':42,'task':{'type':task},'dataset':{'name':'custom','csv':str(source),'label':'y','sensitive_attr':'sex'},
        'model':{'name':'ridge' if task=='regression' else 'logreg'},'metrics':{'min_group_n':10},
        'reporting':{'methods':['baseline']+methods,'report':{'output_dir':str(tmp_path/'report')}}})
    bundle=generate_task_report(cfg)
    states=bundle.task_analysis['interventions']
    assert len(states)==len(methods)+1
    assert all(r['status']=='executed' for r in states),states
    assert all(r['fit_partition']=='validation' for r in states[1:])
    text=(tmp_path/'report/report.html').read_text(encoding='utf-8')
    assert 'Mitigation &amp; trade-offs' in text and 'metric-best' in text
    if task=='regression':
        assert 'Regression subgroup error and signed residual bias' in text
    if task=='multiclass':
        assert 'class-specific group rates' in text
    assert (tmp_path/'report/fitted_native_pipeline.joblib').exists()
