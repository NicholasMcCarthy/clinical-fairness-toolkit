"""Demonstrate explicit external CoxPH curves in the standard survival report.

Uses existing native report partitions; source age/sex CoxPH fits training only.
Creates two companion reports, each with its paired attribute-aware source row.
Run in the optional survival environment after generate_clinical_example_reports.
"""
import argparse
import copy
import hashlib
import html
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import yaml
from lifelines import CoxPHFitter
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from cft.cli import cmd_report
from cft.posthoc.equisurv_adapter import write_equisurv_curves


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--reports-root',type=Path,required=True)
    args=parser.parse_args();root=args.reports_root.resolve();destination=root/'equisurv';destination.mkdir(exist_ok=True)
    records=[]
    for dataset in ('support2_survival','flchain'):
        baseline=root/'runs/survival'/f'{dataset}__coxph__seed42'
        cfg=yaml.safe_load((baseline/'resolved_config.yaml').read_text(encoding='utf-8'))
        membership=pd.read_csv(baseline/'partition_membership.csv')
        training=membership.loc[membership.split=='train','source_row'].to_numpy(dtype=int)
        source=Path(cfg['dataset']['train_csv']);raw=pd.read_csv(source);ds=cfg['dataset']
        sensitive=ds['sensitive_attr'];group=raw[sensitive].replace(ds.get('sensitive_mapping',{})).fillna('Unknown').astype(str)
        groups=sorted(group.iloc[training].unique())
        imputer,scaler=SimpleImputer(strategy='median'),StandardScaler()
        age=pd.to_numeric(raw['age'],errors='coerce').to_numpy().reshape(-1,1)
        scaler.fit(imputer.fit_transform(age[training]))
        scaled=scaler.transform(imputer.transform(age)).ravel()
        def features(alternative=None):
            result=pd.DataFrame({'age_scaled':scaled})
            for j,value in enumerate(groups[1:],1):
                result[f'sensitive_{j}']=(group.eq(value).to_numpy().astype(int) if alternative is None else np.full(len(raw),int(alternative==value)))
            return result
        fit=features().iloc[training].reset_index(drop=True)
        fit['duration']=pd.to_numeric(raw.iloc[training][ds['duration']]).to_numpy()-float(ds.get('landmark_days',0))
        observed=raw.iloc[training][ds['event']]
        fit['event']=(observed.map(ds['event_mapping']) if ds.get('event_mapping') else pd.to_numeric(observed)).to_numpy(dtype=bool)
        model=CoxPHFitter(penalizer=.1).fit(fit,duration_col='duration',event_col='event')
        horizons=cfg['metrics']['horizons'];times=np.unique(np.r_[0.,horizons,np.linspace(0,max(horizons),65)])
        curves=[]
        for value in groups:
            s=model.predict_survival_function(features(value),times=times).to_numpy().T
            s[:,0]=1.;curves.append(s)
        folder=destination/dataset;folder.mkdir(exist_ok=True)
        curve_file=folder/'external_curves.npz'
        write_equisurv_curves(curve_file,source_rows=np.arange(len(raw)),training_rows=training,
            group_values=groups,times=times,survival=np.stack(curves,axis=1),dataset_path=source,
            time_unit=ds.get('time_unit','days'),landmark_days=ds.get('landmark_days',0))
        model_file=folder/'external_coxph.joblib'
        joblib.dump({'model':model,'age_imputer':imputer,'age_scaler':scaler,'group_values':groups,'training_rows':training},model_file)
        cfg=copy.deepcopy(cfg);cfg.pop('provenance',None)
        cfg['reporting']['methods'].append('survival_equisurv')
        cfg['posthoc']['survival_equisurv']={'curves_npz':str(curve_file),'reference_weights':[1/len(groups)]*len(groups),
            'source_uses_sensitive':True,'training_only_attested':True,
            'source_model':{'name':'Separate age-and-sensitive-attribute CoxPH source', 'params':{'penalizer':.1},
                'predictors':['training-standardized age','sensitive-category indicators'],
                'preprocessing':'Training-only median age imputation and standardization',
                'model_file':str(model_file),'model_sha256':hashlib.sha256(model_file.read_bytes()).hexdigest()}}
        cfg['reporting']['project']['name']+=' — external EquiSurv demonstration'
        cfg['reporting']['report']['output_dir']=str(folder)
        cfg['reporting']['report']['notices'].append('EquiSurv demonstration uses a separately fitted age-and-sensitive-attribute CoxPH source. Isolate averaging effects against its paired source-model row. The native baseline and its original postprocessors retain their original predictors. Fixed uniform reference weights were not selected on test outcomes.')
        config=folder/'input_config.yaml';config.write_text(yaml.safe_dump(cfg,sort_keys=False,allow_unicode=True),encoding='utf-8')
        bundle=cmd_report(str(config))
        states=bundle.task_analysis['interventions']
        if any(r['status']=='failed' for r in states) or next(r for r in states if r['method']=='survival_equisurv')['status']!='executed':
            raise RuntimeError(f'EquiSurv comparison did not execute for {dataset}: {states}')
        records.append({'dataset':dataset,'report':f'{dataset}/report.html','config':f'{dataset}/input_config.yaml',
                        'method_status':bundle.task_analysis['method_status']})
    (destination/'manifest.json').write_text(json.dumps(records,indent=2),encoding='utf-8')
    rows=''.join('<li><a href="'+html.escape(r['report'])+'">'+html.escape(r['dataset'])+'</a> · <a href="'+html.escape(r['config'])+'">Complete config</a></li>' for r in records)
    (destination/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>EquiSurv integration examples</title><h1>EquiSurv integration examples</h1><p>Standard reports, with an explicitly separate training-only attribute-aware CoxPH source and its paired comparator. Three requested interventions; the extra source row is a baseline.</p><ul>'+rows+'</ul>',encoding='utf-8')
    index=root/'index.html'
    if index.exists():
        catalog=index.read_text(encoding='utf-8')
        if 'id="equisurv-examples"' not in catalog:
            index.write_text(catalog+'<h2 id="equisurv-examples">EquiSurv integration examples</h2><p><a href="equisurv/index.html">Open SUPPORT2 and FLCHAIN companion reports and full configurations</a>.</p>',encoding='utf-8')
    print(destination/'index.html',flush=True)


if __name__=='__main__':main()
