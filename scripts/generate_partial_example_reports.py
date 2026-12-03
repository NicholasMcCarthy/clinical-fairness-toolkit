"""Reproduce standard partial/descriptive examples from explicitly synthetic data.

No downloaded health data or model fitting is used. These examples exercise the
report contracts; they are separate from the primary clinical benchmark suite.
"""
import argparse
import hashlib
import html
import json
from pathlib import Path
import shutil
from urllib.parse import quote
import numpy as np
import pandas as pd
import yaml
from cft.cli import cmd_report
from cft import __version__

ROOT=Path(__file__).resolve().parents[1]


def build_examples(*,pdf=False,output=None,work=None):
    destination=Path(output or ROOT/'examples/partial_reports').resolve()
    work=Path(work or ROOT/'output/partial_examples').resolve();(work/'inputs').mkdir(parents=True,exist_ok=True)
    (destination/'configs').mkdir(parents=True,exist_ok=True);(destination/'availability').mkdir(exist_ok=True)
    reports=[];rows=[]
    def relative(path):
        return path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else str(path)
    rng=np.random.default_rng(42);n=240;ix=np.arange(n)
    for task in ('binary','multiclass','regression','survival'):
        frame=pd.DataFrame({'Sex':np.where(ix%2==0,'F','M'),'AgeBand':np.asarray(['18–44','45–64','65+'])[ix%3]})
        inputs={};data={'name':'synthetic_'+task,'sensitive_attr':'Sex','extra_attributes':['AgeBand'],'label':'outcome'}
        metrics={'min_group_n':30,'secondary_sensitive':['AgeBand'],'intersectional':[['Sex','AgeBand']]}
        if task=='binary':
            frame['model_prob']=np.where(ix%2==0,.7,.35);frame['outcome']=rng.binomial(1,frame.model_prob)
            inputs.update(prediction_column='model_prob',positive_class=1)
        elif task=='multiclass':
            p=rng.dirichlet([2,2,1],n);frame[['p_low','p_medium','p_high']]=p
            frame['outcome']=[rng.choice(['low','medium','high'],p=row) for row in p]
            inputs.update(classes=['low','medium','high'],probability_columns=['p_low','p_medium','p_high'])
        elif task=='regression':
            frame['prediction']=20+ix*.2;frame['outcome']=frame.prediction+rng.normal(0,8,n)
            frame['weight']=1+ix%4;data.update(sample_weight='weight',outcome_unit='synthetic outcome units')
            inputs['prediction_column']='prediction'
        else:
            rate=np.where(ix%2==0,.12,.07);event_time=rng.exponential(1/rate);censor_time=rng.uniform(2,20,n)
            frame['time']=np.minimum(event_time,censor_time);frame['event']=(event_time<=censor_time).astype(int)
            frame['s5']=np.exp(-5*rate);data.update(duration='time',event='event',time_unit='days');data.pop('label')
            metrics.update(horizons=[5.],primary_horizon=5.);inputs['survival_columns']={5.:'s5'}
        for mode in ('descriptive','predictions'):
            name=f'{task.upper()}_'+('DATASET_ONLY' if mode=='descriptive' else 'PREDICTIONS_WITHOUT_OUTCOMES')
            table=frame.copy()
            if mode=='predictions':table=table.drop(columns=['time','event'] if task=='survival' else ['outcome'])
            input_path=work/'inputs'/f'{name}.csv';table.to_csv(input_path,index=False)
            cfg={'task':{'type':task},'dataset':data,'inputs':{'mode':mode,'evaluation_csv':relative(input_path),**inputs},
                 'metrics':metrics,'threshold':{'strategy':'fixed','value':.5},'reporting':{'methods':['baseline'],
                 'project':{'name':name.replace('_',' '),'intended_use':'Synthetic demonstration of report input contracts. These are not clinical data or a clinical benchmark.','target_population':'Explicitly simulated records; no patients.','decision_consequence':'No clinical action.'},
                 'attestations':{'data_origin':'Deterministic synthetic fixtures generated with seed 42. Outcome columns are deliberately withheld in the prediction-only example. No model is fitted.'},
                 'report':{'font_family':'hybrid','small_group_gaps':'include_with_warning','output_dir':relative(work/'reports'/name)}}}
            config=destination/'configs'/f'{name}.yaml';config.write_text(yaml.safe_dump(cfg,sort_keys=False,allow_unicode=True),encoding='utf-8')
            bundle=cmd_report(str(config),pdf=pdf)
            folder=work/'reports'/name;target=destination/f'{name}.html';shutil.copyfile(folder/'report.html',target)
            availability=destination/'availability'/f'{name}.json'
            availability.write_text(json.dumps({'coverage':bundle.task_analysis['coverage'],'metric_availability':bundle.task_analysis['metric_availability']},indent=2),encoding='utf-8')
            record={'task':task,'mode':mode,'file':target.name,'config':config.relative_to(destination).as_posix(),
                    'availability':availability.relative_to(destination).as_posix(),'sha256':hashlib.sha256(target.read_bytes()).hexdigest(),
                    'input_sha256':hashlib.sha256(input_path.read_bytes()).hexdigest(),'status':bundle.task_analysis['audit_status']}
            if pdf:
                copied=destination/f'{name}.pdf';shutil.copyfile(folder/'report.pdf',copied)
                record.update(pdf=copied.name,pdf_sha256=hashlib.sha256(copied.read_bytes()).hexdigest())
            reports.append(record)
            links=f'<a href="{quote(target.name)}">HTML</a> · <a href="{quote(record["config"])}">Config</a> · <a href="{quote(record["availability"])}">Availability JSON</a>'
            if pdf:links+=f' · <a href="{quote(record["pdf"])}">PDF</a>'
            rows.append('<tr><td>'+html.escape(task)+'</td><td>'+html.escape(record['status'])+'</td><td>'+links+'</td></tr>')
    manifest={'cft_version':__version__,'data_origin':'Synthetic input-contract demonstrations; separate from clinical benchmarks.','reports':reports}
    (destination/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    (destination/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>CFT partial/descriptive examples</title><style>body{font:16px Arial;margin:2em}table{border-collapse:collapse}td,th{padding:10px;border:1px solid #bbb;text-align:left}</style><h1>Standard partial and descriptive reports</h1><p>Explicitly synthetic records. These demonstrate software behaviour, not clinical models or clinical benchmark results.</p><table><tr><th>Task</th><th>Audit scope</th><th>Files</th></tr>'+''.join(rows)+'</table>',encoding='utf-8')
    return manifest


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--pdf',action='store_true');args=parser.parse_args()
    build_examples(pdf=args.pdf)
