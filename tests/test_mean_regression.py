"""Mean-target models and paired-output diagnostics with zeros, signs and weights."""
import copy
import json
import numpy as np
import pandas as pd
import pytest
from cft.reporting.regression_diagnostics import binned_outcomes
from cft.runtime.model_selection import search_model, fitting_weights


def test_binned_means_preserve_all_rows_weights_and_ties():
    values={'observed':[-9,0,3,8,100],'predicted':[-1,0,0,2,7],'weights':[1,2,3,4,5]}
    rows=binned_outcomes(values)
    assert sum(r['n'] for r in rows)==5
    assert sum(r['weight_sum'] for r in rows)==15
    assert np.average([r['mean_outcome'] for r in rows],weights=[r['weight_sum'] for r in rows])==pytest.approx(np.average(values['observed'],weights=values['weights']))
    assert any(r['n']==2 for r in rows)
    row=binned_outcomes({'observed':[0,10],'predicted':[3,3],'weights':[1,3]})[0]
    assert row['mean_outcome']==7.5 and row['mean_prediction']==3 and row['n']==2
    assert binned_outcomes({'observed':[],'predicted':[]})==[]
    with pytest.raises(ValueError):binned_outcomes({'observed':[1],'predicted':[2],'weights':[0]})


def test_generic_regression_figure_retains_negative_zero_and_extreme_values(monkeypatch):
    from cft.reporting import plots
    if not plots.is_available():pytest.skip('matplotlib unavailable')
    capture={};original=plots._fig_to_base64
    def inspect(fig):
        capture['n']=len(fig.axes[0].collections[0].get_offsets())
        capture['xlim']=fig.axes[0].get_xlim();capture['scale']=fig.axes[1].get_xscale()
        capture['titles']=[ax.get_title() for ax in fig.axes]
        return original(fig)
    monkeypatch.setattr(plots,'_fig_to_base64',inspect)
    result=plots.regression_plot({'observed':[-100,0,2,1e6],'predicted':[-10,0,4,1e4]})
    assert result and capture['n']==4 and capture['xlim'][0]<=-100 and capture['xlim'][1]>=1e6
    assert capture['scale']=='symlog' and 'Prediction calibration' not in capture['titles']


def test_mean_search_preserves_loss_and_weight_scale():
    rng=np.random.default_rng(14);n=240;x=pd.DataFrame({'x':rng.normal(size=n)})
    y=np.maximum(0,100+20*x.x.to_numpy()+rng.normal(0,20,n));weights=rng.uniform(100,10000,n)
    cfg={'seed':42,'task':{'regression_estimand':'mean'},'model':{'name':'ridge','params':{'alpha':1.},'fit_weight_normalization':'mean_one'},'tuning':{'enabled':True,'scoring':'rmse'}}
    chosen,first=search_model(cfg,'regression',x,y,weights=weights)
    again,second=search_model(cfg,'regression',x,y,weights=weights*1000)
    assert chosen==again and first['objective']=='RMSE'
    np.testing.assert_allclose([r['score'] for r in first['candidate_results']],[r['score'] for r in second['candidate_results']],rtol=1e-10)
    assert fitting_weights(cfg,weights).mean()==pytest.approx(1)
    cfg['model']={'name':'hgb_regressor','params':{'max_iter':8}}
    _,result=search_model(cfg,'regression',x,y)
    assert all(r['params'].get('loss','squared_error')=='squared_error' for r in result['candidate_results'])
    cfg['tuning']['candidates']=[{'loss':'absolute_error'}]
    with pytest.raises(RuntimeError,match='Mean regression cannot use'):search_model(cfg,'regression',x,y)


def test_tweedie_standard_report_preserves_zero_targets_and_training_references(tmp_path):
    from cft.runtime.task_audit import generate_task_report
    from cft.utils.config import _normalize_config
    rng=np.random.default_rng(19);n=360;x=rng.normal(size=n)
    y=np.where(rng.random(n)<.2,0,np.exp(5+.5*x+rng.normal(0,.6,n)))
    frame=pd.DataFrame({'x':x,'y':y,'sex':np.tile(['F','M'],n//2),'weight':rng.uniform(1000,50000,n)})
    path=tmp_path/'input.csv';frame.to_csv(path,index=False)
    cfg=_normalize_config({'seed':42,'task':{'type':'regression','regression_estimand':'mean'},
        'dataset':{'name':'custom','csv':str(path),'label':'y','sensitive_attr':'sex','sample_weight':'weight'},
        'model':{'name':'tweedie','params':{'power':1.5,'alpha':.1},'fit_weight_normalization':'mean_one'},
        'reporting':{'methods':['baseline'],'report':{'output_dir':str(tmp_path/'report')}}})
    first=generate_task_report(cfg);pred=pd.read_csv(tmp_path/'report/predictions.csv')
    assert (pred.prediction>0).all() and (pred.y==0).any()
    refs=first.task_analysis['regression_diagnostics']['references']
    membership=pd.read_csv(tmp_path/'report/partition_membership.csv');train=frame.loc[membership.loc[membership.split=='train','source_row']]
    assert refs[0]['constant']==pytest.approx(np.average(train.y,weights=train.weight))
    assert first.task_analysis['regression_diagnostics']['weighted']
    assert 'Reference predictors' in (tmp_path/'report/report.html').read_text(encoding='utf-8')
    frame.loc[pred.source_row,'y']*=100;frame.to_csv(path,index=False)
    second=generate_task_report(cfg)
    assert [r['constant'] for r in second.task_analysis['regression_diagnostics']['references']]==[r['constant'] for r in refs]
    assert second.model_params==first.model_params
