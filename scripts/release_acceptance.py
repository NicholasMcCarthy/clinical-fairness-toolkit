"""Installed-package acceptance matrix; no downloads or real patient data.

Run from an unrelated directory with the installed interpreter and -I. Only the
upload transport is replaced in AppTest; all role widgets/report actions run.
"""
import argparse
import copy
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import traceback


def cases(root,tasks):
    import joblib
    import numpy as np
    import pandas as pd
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression,Ridge
    rng=np.random.default_rng(43)
    for task in tasks:
        folder=root/task;folder.mkdir(parents=True,exist_ok=True)
        frame=pd.DataFrame({'x':rng.normal(size=240),'Sex':['F','M']*120,'pid':np.arange(240)})
        data={'name':'custom','label':'outcome','sensitive_attr':'Sex','group_id':'pid','predictor_columns':['x']}
        metrics={'bootstrap_samples':0,'min_group_n':10}
        if task=='survival':
            from lifelines import CoxPHFitter
            frame['time']=rng.uniform(1,30,len(frame));frame['event']=rng.binomial(1,.6,len(frame))
            reference=frame.iloc[:140].copy();reference.loc[reference.index[-1],'time']=40.
            model=CoxPHFitter(penalizer=.1).fit(reference[['x','time','event']],'time','event')
            frame=frame.iloc[140:].copy();frame[['s5','s10']]=model.predict_survival_function(frame[['x']],times=[5.,10.]).to_numpy().T
            reference_path=folder/'reference.csv';reference.to_csv(reference_path,index=False)
            settings={'survival_columns':{5.:'s5',10.:'s10'},'reference_csv':str(reference_path)}
            data.update(duration='time',event='event',time_unit='days');data.pop('label')
            metrics.update(horizons=[5.,10.],primary_horizon=5.)
        else:
            y=2*frame.x+rng.normal(size=len(frame))*.2 if task=='regression' else np.arange(len(frame))%(3 if task=='multiclass' else 2)
            model=make_pipeline(StandardScaler(),Ridge() if task=='regression' else LogisticRegression(max_iter=300)).fit(frame[['x']],y)
            frame['outcome']=y
            if task=='multiclass':
                frame[['p0','p1','p2']]=model.predict_proba(frame[['x']]);settings={'classes':[0,1,2],'probability_columns':['p0','p1','p2']}
            else:
                frame['prediction']=model.predict(frame[['x']]) if task=='regression' else model.predict_proba(frame[['x']])[:,1]
                settings={'prediction_column':'prediction',**({'positive_class':1,'classes':[0,1]} if task=='binary' else {})}
        table=folder/'evaluation.csv';frame.to_csv(table,index=False)
        artifact=folder/'model.joblib';joblib.dump(model,artifact)
        base={'task':{'type':task},'seed':42,'dataset':data,'metrics':metrics,'threshold':{'strategy':'fixed','value':.5},
              'features':{'include_sensitive':False,'predictor_columns':['x']},
              'model':{'name':{'binary':'logreg','multiclass':'logreg','regression':'ridge','survival':'coxph'}[task],'params':{'penalizer':.1} if task=='survival' else {}},
              'reporting':{'methods':['baseline'],'frameworks':[],'project':{'name':'Acceptance fixture','intended_use':'Synthetic software acceptance only.'},
                           'attestations':{'custom_note':'Preserve this unexposed field.'},'report':{'output_dir':str(folder/'report')}}}
        for mode in ('model','predictions','descriptive','partial','train'):
            cfg=copy.deepcopy(base)
            if mode=='train':cfg['dataset'].update(csv=str(table),train_csv=str(table));cfg['inputs']={'mode':'train'}
            else:
                cfg['inputs']={'mode':'predictions' if mode=='partial' else mode,'evaluation_csv':str(table),**settings}
                if mode=='model':cfg['inputs'].update(model_file=str(artifact),trusted_model=True)
                if mode=='partial':
                    no_y=folder/'no-outcomes.csv';frame.drop(columns=['time','event'] if task=='survival' else ['outcome']).to_csv(no_y,index=False)
                    cfg['inputs']['evaluation_csv']=str(no_y)
            yield task,mode,cfg


def metrics(evidence):
    return {m['metric']:m['value'] for m in evidence['overall_performance']}


def agree(left,right):
    import numpy as np
    assert left.keys()==right.keys(),(left.keys(),right.keys())
    assert all(left[k] is None and right[k] is None or left[k] is not None and right[k] is not None and np.isclose(left[k],right[k],atol=1e-9) for k in left),(left,right)


def cli_run(cfg,folder,pdf):
    import yaml
    folder.mkdir(parents=True,exist_ok=True);path=folder/'launch.yaml';path.write_text(yaml.safe_dump(cfg),encoding='utf-8')
    command=[sys.executable,'-I','-m','cft.cli','report','--config',str(path),'--output',str(folder)]
    if pdf:command.append('--pdf')
    env=os.environ.copy();env.pop('PYTHONPATH',None)
    result=subprocess.run(command,cwd=folder,env=env,capture_output=True,text=True,timeout=180)
    (folder/'cli.log').write_text(result.stdout+'\n'+result.stderr,encoding='utf-8')
    assert result.returncode==0,result.stderr[-4000:]
    assert (folder/'report.html').is_file()
    if pdf:assert (folder/'report.pdf').read_bytes().startswith(b'%PDF-')
    return json.loads((folder/'evidence.json').read_text(encoding='utf-8'))


def app_run(task,cfg,pdf):
    import yaml
    import streamlit as st
    from streamlit.testing.v1 import AppTest
    original=st.file_uploader;original_download_function=st.download_button
    script='''import streamlit as st
from io import BytesIO
from cft.demo.task_app import render_task_app
original=st.file_uploader
def upload(label,*args,**kwargs):
    if label.startswith('Load an analysis') and kwargs.get('key')==TASK_KEY:
        f=BytesIO(CONFIG_BYTES);f.name='acceptance.yaml';return f
    return original(label,*args,**kwargs)
st.file_uploader=upload
original_download=st.download_button
def download(label,data,*args,**kwargs):
    if label=='Save full modular configuration':st.session_state['acceptance_export']=data
    return original_download(label,data,*args,**kwargs)
st.download_button=download
render_task_app()
'''.replace('TASK_KEY',repr('load_analysis_'+task)).replace('CONFIG_BYTES',repr(yaml.safe_dump(cfg).encode()))
    try:
        app=AppTest.from_string(script,default_timeout=120).run()
        if task!='binary':next(w for w in app.selectbox if w.label=='Prediction task').select(task).run()
        assert not app.exception and not app.error,[e.value for e in list(app.exception)+list(app.error)]
        next(w for w in app.button if w.label=='Generate standard clinical report').click().run()
        assert not app.exception and not app.error,[e.value for e in list(app.exception)+list(app.error)]
        suffix={'model':'external_model','predictions':'external_predictions','descriptive':'descriptive','train':cfg['model']['name']}[cfg['inputs']['mode']]
        directory=Path(app.session_state[f'ready_task_config_{task}_custom_{suffix}']['directory'])
        if pdf:
            next(w for w in app.button if w.label=='Prepare matching PDF').click().run()
            assert not app.exception and (directory/'report.pdf').read_bytes().startswith(b'%PDF-')
        saved=yaml.safe_load(app.session_state['acceptance_export'])
        assert saved['reporting']['attestations']['custom_note']==cfg['reporting']['attestations']['custom_note']
        if task=='survival':assert saved['metrics']['horizons']==cfg['metrics']['horizons']
        return json.loads((directory/'evidence.json').read_text(encoding='utf-8')),saved
    finally:st.file_uploader=original;st.download_button=original_download_function


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--tasks',nargs='+',default=['binary','multiclass','regression','survival']);parser.add_argument('--app',action='store_true');parser.add_argument('--pdf',action='store_true')
    args=parser.parse_args();root=args.output.resolve();root.mkdir(parents=True,exist_ok=True)
    import cft
    results=[]
    for task,mode,cfg in cases(root,args.tasks):
        row={'task':task,'mode':mode}
        try:
            print('Checking',task,mode,flush=True)
            evidence=cli_run(cfg,root/task/(mode+'-cli'),args.pdf)
            print('CLI passed',task,mode,flush=True)
            if args.app:
                other,saved=app_run(task,cfg,args.pdf);agree(metrics(evidence),metrics(other))
                roundtrip=cli_run(saved,root/task/(mode+'-roundtrip'),False);agree(metrics(other),metrics(roundtrip))
            if mode in ('partial','descriptive'):assert evidence['task_analysis']['audit_status']==mode
            row['status']='passed'
        except Exception as exc:row.update(status='failed',reason=str(exc));(root/task/(mode+'-failure.txt')).write_text(traceback.format_exc(),encoding='utf-8')
        results.append(row);print(task,mode,row['status'],flush=True)
        (root/'acceptance.json').write_text(json.dumps({'version':cft.__version__,'package':cft.__file__,'python':sys.version,'app':args.app,'pdf':args.pdf,'results':results},indent=2),encoding='utf-8')
    raise SystemExit(int(any(r['status']!='passed' for r in results)))


if __name__=='__main__':main()
