"""Smoke-test an installed wheel from an unrelated cwd (run with python -I).

--package-dir allows inspecting an unpacked wheel without modifying an existing
environment. CI instead installs the wheel in a fresh virtual environment.
"""
import argparse
import importlib.metadata
import importlib.util
import json
from pathlib import Path
import sys
import tempfile


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--package-dir',type=Path)
    parser.add_argument('--expected-prefix',type=Path);parser.add_argument('--require-survival',action='store_true')
    parser.add_argument('--app',action='store_true');parser.add_argument('--pdf',action='store_true');args=parser.parse_args()
    if args.package_dir:sys.path.insert(0,str(args.package_dir.resolve()))
    import cft
    location=Path(cft.__file__).resolve()
    expected=args.package_dir or args.expected_prefix
    if expected:assert location.is_relative_to(expected.resolve()),f'Imported the wrong checkout: {location}'
    distribution=importlib.metadata.distribution('clinical-fairness-toolkit')
    assert distribution.version==cft.__version__
    assert {'cft','cft-app'}<={p.name for p in distribution.entry_points}
    from cft.utils.resources import config_path
    from cft.reporting.evidence import load_framework_profile
    assert load_framework_profile('tripod_ai')
    assert config_path('tasks/external_regression.yaml').is_file()
    assert config_path('tasks/descriptive_regression.yaml').is_file()
    from cft.runtime.task_benchmark import plan_task_benchmark
    for task in ('binary','multiclass','regression','survival'):
        assert plan_task_benchmark(config_path(f'benchmarks/{task}.yaml'))[1]
    import numpy as np
    import pandas as pd
    import joblib
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression,Ridge
    from cft.cli import cmd_report
    results=[]
    with tempfile.TemporaryDirectory(prefix='cft-wheel-') as temporary:
        root=Path(temporary);rng=np.random.default_rng(43)
        for task in ('binary','multiclass','regression'):
            frame=pd.DataFrame({'x':rng.normal(size=90),'Sex':['F','M']*45})
            y=2*frame.x+rng.normal(size=90)*.2 if task=='regression' else np.arange(90)%(3 if task=='multiclass' else 2)
            if task=='binary':y=np.where(y==1,'yes','no')
            estimator=make_pipeline(StandardScaler(),Ridge() if task=='regression' else LogisticRegression()).fit(frame[['x']],y)
            frame['outcome']=y
            predictions=estimator.predict(frame[['x']]) if task=='regression' else estimator.predict_proba(frame[['x']])
            settings={'mode':'predictions'}
            if task=='binary':settings.update(positive_class='yes',classes=['no','yes'])
            if task in ('binary','regression'):
                frame['prediction']=predictions[:,1] if task=='binary' else predictions;settings['prediction_column']='prediction'
            else:
                columns=[f'p{i}' for i in range(3)];frame[columns]=predictions
                settings.update(classes=[0,1,2],probability_columns=columns)
            path=root/f'{task}.csv';frame.to_csv(path,index=False);settings['evaluation_csv']=str(path)
            cfg={'task':{'type':task},'dataset':{'label':'outcome','sensitive_attr':'Sex'},'inputs':settings,
                'reporting':{'methods':['baseline']}}
            first=cmd_report(overrides=cfg,output_dir=str(root/f'{task}-predictions'))
            model_path=root/f'{task}.joblib';joblib.dump(estimator,model_path)
            cfg['inputs']={'mode':'model','model_file':str(model_path),'trusted_model':True,'evaluation_csv':str(path)}
            if task=='binary':cfg['inputs']['positive_class']='yes'
            second=cmd_report(overrides=cfg,output_dir=str(root/f'{task}-model'))
            a={m.metric:m.value for m in first.overall_performance};b={m.metric:m.value for m in second.overall_performance}
            assert a.keys()==b.keys() and all((a[k] is None and b[k] is None) or (a[k] is not None and b[k] is not None and np.isclose(a[k],b[k],atol=1e-10)) for k in a)
            results.append(task+': model and prediction reports agree')
            cfg['inputs']={'mode':'descriptive','evaluation_csv':str(path)}
            described=cmd_report(overrides=cfg,output_dir=str(root/f'{task}-descriptive'))
            assert described.task_analysis['audit_status']=='descriptive' and described.task_analysis['coverage']['predicted_rows']==0
            no_outcome=root/f'{task}-no-outcome.csv';frame.drop(columns='outcome').to_csv(no_outcome,index=False)
            cfg['inputs']={**settings,'evaluation_csv':str(no_outcome)}
            partial=cmd_report(overrides=cfg,output_dir=str(root/f'{task}-partial'))
            assert partial.task_analysis['coverage']['observed_outcomes']==0 and partial.task_analysis['coverage']['predicted_rows']==len(frame)
            results.append(task+': descriptive and partial reports generated')
        survival=all(importlib.util.find_spec(m) is not None for m in ('lifelines','sksurv'))
        if args.require_survival:assert survival,'Survival extra is required for this smoke test'
        if survival:
            from lifelines import CoxPHFitter
            frame=pd.DataFrame({'x':rng.normal(size=200),'duration':rng.uniform(1,30,200),
                'event':rng.binomial(1,.65,200),'Sex':['F','M']*100,'pid':np.arange(200)})
            train,test=frame.iloc[:120].copy(),frame.iloc[120:].copy()
            estimator=CoxPHFitter(penalizer=.1).fit(train[['x','duration','event']],'duration','event')
            model_path=root/'survival.joblib';joblib.dump(estimator,model_path)
            reference=root/'reference.csv';train.to_csv(reference,index=False)
            data=root/'survival.csv';test.to_csv(data,index=False)
            cfg={'task':{'type':'survival'},'dataset':{'duration':'duration','event':'event','sensitive_attr':'Sex','group_id':'pid','time_unit':'days'},
                'metrics':{'horizons':[5.],'primary_horizon':5.},'inputs':{'mode':'model','model_file':str(model_path),'trusted_model':True,'evaluation_csv':str(data),'reference_csv':str(reference)}}
            bundle=cmd_report(overrides=cfg,output_dir=str(root/'survival-report'))
            assert any(m.metric=='ipcw_brier' for m in bundle.overall_performance)
            test['s5']=estimator.predict_survival_function(test[['x']],times=[5.]).to_numpy().T[:,0]
            test.to_csv(data,index=False);cfg['inputs'].update(mode='predictions',survival_columns={5.:'s5'})
            other=cmd_report(overrides=cfg,output_dir=str(root/'survival-predictions'))
            a={m.metric:m.value for m in bundle.overall_performance};b={m.metric:m.value for m in other.overall_performance}
            assert a.keys()==b.keys() and all((a[k] is None and b[k] is None) or (a[k] is not None and b[k] is not None and np.isclose(a[k],b[k],atol=1e-10)) for k in a)
            results.append('survival: CoxPH model and curve reports agree')
            cfg['inputs']['mode']='descriptive'
            described=cmd_report(overrides=cfg,output_dir=str(root/'survival-descriptive'))
            assert described.task_analysis['audit_status']=='descriptive'
            no_outcome=root/'survival-no-outcome.csv';test.drop(columns=['duration','event']).to_csv(no_outcome,index=False)
            cfg['inputs'].update(mode='predictions',evaluation_csv=str(no_outcome))
            partial=cmd_report(overrides=cfg,output_dir=str(root/'survival-partial'))
            assert partial.task_analysis['coverage']['observed_outcomes']==0
            assert partial.task_analysis['coverage']['predicted_rows']==len(test)
            results.append('survival: descriptive and outcome-free curve reports generated')
        if args.pdf:
            from cft.reporting.pdf import export_pdf
            pdf=export_pdf(root/'regression-model/report.html')
            assert pdf.read_bytes().startswith(b'%PDF-')
            results.append('matching PDF exported')
        if args.app:
            from streamlit.testing.v1 import AppTest
            app=AppTest.from_file(str(location.parent/'demo/app.py'),default_timeout=60).run()
            assert not app.exception
            assert app.title[0].value=='Clinical Fairness Toolkit'
            results.append('installed clinical app loads bundled defaults')
    print(json.dumps({'package':str(location),'version':cft.__version__,'checks':results},indent=2))


if __name__=='__main__':main()
