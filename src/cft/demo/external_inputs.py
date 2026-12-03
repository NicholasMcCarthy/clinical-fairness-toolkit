"""Controls for the frozen-input service shared with the CLI."""
import hashlib
import copy
from pathlib import Path
import pandas as pd
import streamlit as st


def remember_upload(settings,setting,path):
    if setting=='model_file' and settings.get(setting)!=str(path):settings['trusted_model']=False
    settings[setting]=str(path)


def external_controls(cfg,task,mode,folder,key):
    settings=cfg.setdefault('inputs',{});settings['mode']=mode
    def file_input(title,setting,types):
        upload=st.file_uploader(title,type=types,key=f'{key}_{setting}')
        if upload is not None:
            content=upload.getvalue();folder.mkdir(parents=True,exist_ok=True)
            path=folder/(setting+'_'+hashlib.sha256(content).hexdigest()[:16]+Path(upload.name).suffix)
            path.write_bytes(content);remember_upload(settings,setting,path)
        return settings.get(setting)
    path=file_input('Evaluation CSV / dataset (outcomes and predictions optional)','evaluation_csv',['csv'])
    if not path:
        st.caption('Supply prepared evaluation data. This workflow does not split data or fit preprocessing.')
        return False
    st.caption('Leave unavailable roles as Not supplied; the report will explain which evidence can be calculated.')
    try:frame=pd.read_csv(path,dtype=cfg.get('dataset',{}).get('dtypes'))
    except Exception as exc:st.error(str(exc));return False
    columns=list(frame);old=cfg.get('dataset',{})
    def choose(title,options,value=None):
        if not options:return None
        absent=value if value is not None and value not in options else None
        if absent is not None:options=options+[absent]
        return st.selectbox(title,options,index=options.index(value) if value in options else 0,key=f'{key}_{title}',format_func=lambda v:'Not supplied' if v is None else str(v)+(' (not found in CSV)' if v==absent else ''))
    outcome=choose('Observed event (0/1)' if task=='survival' else 'Observed outcome',[None]+columns,old.get('event' if task=='survival' else 'label'))
    sensitive=choose('Primary sensitive attribute',[None]+[c for c in columns if c!=outcome],old.get('sensitive_attr'))
    additional_options=list(dict.fromkeys([c for c in columns if c not in (outcome,sensitive)]+old.get('extra_attributes',[])))
    additional=st.multiselect('Additional audit attributes',additional_options,default=old.get('extra_attributes',[]),key=f'{key}_additional',format_func=lambda c:c if c in frame else c+' (not found in CSV)')
    identifier=choose('Patient / household identifier',[None]+[c for c in columns if c not in (outcome,sensitive)],old.get('group_id'))
    dataset=copy.deepcopy(old);dataset.update(name='custom',label=outcome,sensitive_attr=sensitive,extra_attributes=additional)
    if identifier is not None:dataset['group_id']=identifier
    else:dataset.pop('group_id',None)
    if old.get('dtypes'):dataset['dtypes']=old['dtypes']
    excluded={outcome,sensitive,identifier,*additional}
    if task=='survival':
        duration=choose('Observed follow-up duration',[None]+[c for c in columns if c not in excluded],old.get('duration'))
        dataset.update(duration=duration,event=outcome,time_unit=st.text_input('Duration / horizon units',value=old.get('time_unit',''),key=f'{key}_unit'))
        excluded.add(duration)
        if st.checkbox('Specify an evaluation horizon',value=bool(cfg['metrics'].get('horizons')),key=f'{key}_has_horizon'):
            old_horizons=cfg['metrics'].get('horizons',[]);primary=cfg['metrics'].get('primary_horizon')
            initial=float(primary) if primary is not None else float(old_horizons[0]) if len(old_horizons)==1 else None
            horizon=st.number_input('Primary evaluation horizon',min_value=.001,value=initial,key=f'{key}_horizon')
            extra=st.text_input('Additional evaluation horizons (comma separated)',value=','.join(str(h) for h in old_horizons if h!=initial),key=f'{key}_extra_horizons')
            try:other=[float(h.strip()) for h in extra.split(',') if h.strip()]
            except ValueError:st.error('Evaluation horizons must be numeric');return False
            cfg['metrics']['horizons']=list(dict.fromkeys(([horizon] if horizon is not None else [])+other))
            if horizon is not None:cfg['metrics']['primary_horizon']=horizon
            else:cfg['metrics'].pop('primary_horizon',None)
        else:
            cfg['metrics'].pop('horizons',None);cfg['metrics'].pop('primary_horizon',None)
    else:
        weight=choose('Sample weight column (optional)',[None]+[c for c in columns if c not in excluded],old.get('sample_weight'))
        if weight is not None:dataset['sample_weight']=weight;excluded.add(weight)
        else:dataset.pop('sample_weight',None)
    if task=='regression':dataset['outcome_unit']=st.text_input('Outcome units',value=old.get('outcome_unit','outcome units'),key=f'{key}_outcome_unit')
    if mode=='model':
        model=file_input('Saved fitted model / pipeline','model_file',['pkl','pickle','joblib'])
        settings['trusted_model']=st.checkbox('I trust this model file and acknowledge that pickle/joblib loading can execute code',value=settings.get('trusted_model') is True,key=f'{key}_trust_{Path(model).name if model else "none"}')
        predictor_options=list(dict.fromkeys([c for c in columns if c not in {outcome,dataset.get('duration'),identifier}]+old.get('predictor_columns',[])))
        predictors=st.multiselect('Predictors (leave empty to use saved feature names)',predictor_options,default=old.get('predictor_columns',[]),key=f'{key}_predictors',format_func=lambda c:c if c in frame else c+' (not found in CSV)')
        if predictors:dataset['predictor_columns']=predictors
        else:dataset.pop('predictor_columns',None)
        if task=='survival':settings['model_output']=choose('Stored model output',['auto','risk_score'],settings.get('model_output','auto'))
    elif mode=='descriptive':
        st.caption('Dataset-only audit: representation, missingness and observed outcomes. No model is trained or evaluated.')
    elif task in ('binary','regression'):
        settings['prediction_column']=choose('Positive-class probability' if task=='binary' else 'Numeric prediction',[None]+[c for c in columns if c not in excluded],settings.get('prediction_column'))
        if task=='binary':settings['decision_column']=choose('Class decisions (optional)',[None]+[c for c in columns if c not in excluded],settings.get('decision_column'))
    elif task=='multiclass':
        labels=st.text_input('Class labels in probability-column order (comma separated)',value=','.join(map(str,settings.get('classes',sorted(frame[outcome].dropna().astype(str).unique()) if outcome in frame else []))),key=f'{key}_classes')
        settings['classes']=[c.strip() for c in labels.split(',') if c.strip()]
        probability_options=list(dict.fromkeys([c for c in columns if c not in excluded]+settings.get('probability_columns',[])))
        settings['probability_columns']=st.multiselect('Probability columns in matching class order',probability_options,default=settings.get('probability_columns',[]),key=f'{key}_prob_columns',format_func=lambda c:c if c in frame else c+' (not found in CSV)')
        settings['decision_column']=choose('Class decisions (optional)',[None]+[c for c in columns if c not in excluded],settings.get('decision_column'))
    else:
        probability_type=choose('Probability type',['survival S(t)','event risk 1-S(t)'],'event risk 1-S(t)' if settings.get('risk_columns') else 'survival S(t)')
        map_key='risk_columns' if probability_type=='event risk 1-S(t)' else 'survival_columns'
        mapping=st.text_area('Survival curve columns (one TIME:COLUMN per line)',value='\n'.join(f'{t}:{c}' for t,c in settings.get(map_key,{}).items()),key=f'{key}_survival_columns_{map_key}')
        try:settings[map_key]={float(line.split(':',1)[0]):line.split(':',1)[1].strip() for line in mapping.splitlines() if line.strip()};settings.pop('survival_columns' if map_key=='risk_columns' else 'risk_columns',None)
        except (ValueError,IndexError):st.error('Use TIME:COLUMN for each survival probability column');return False
        settings['risk_score_column']=choose('Survival risk ranking (optional)',[None]+[c for c in columns if c not in excluded],settings.get('risk_score_column'))
        if settings['risk_score_column']:settings['risk_score_direction']=choose('Ranking direction',['higher_risk','lower_risk'],settings.get('risk_score_direction','higher_risk'))
    if task=='binary':
        positive=st.text_input('Positive outcome label',value='' if settings.get('positive_class') is None else str(settings['positive_class']),key=f'{key}_positive')
        if positive.strip():settings['positive_class']=positive
        else:settings.pop('positive_class',None)
        if mode=='predictions':
            labels=st.text_input('Binary outcome labels (comma separated)',value=','.join(map(str,settings.get('classes',sorted(frame[outcome].dropna().astype(str).unique()) if outcome in frame else [0,1]))),key=f'{key}_binary_classes')
            settings['classes']=[c.strip() for c in labels.split(',') if c.strip()]
    with st.expander('Calibration and censoring reference inputs (optional)',expanded=False):
        file_input('Separate calibration CSV for interventions','calibration_csv',['csv'])
        if task=='survival':file_input('Separate censoring-reference CSV for IPCW','reference_csv',['csv'])
        st.caption('Requested interventions fit separate calibration records; evaluation records never enter fitting.')
    cfg['dataset']=dataset;cfg['metrics'].update(secondary_sensitive=additional,intersectional=[[sensitive,a] for a in additional] if sensitive else [])
    cfg['threshold']={'strategy':'fixed','value':st.number_input('Fixed decision threshold',min_value=0.,max_value=1.,value=float(cfg.get('threshold',{}).get('value',.5)),key=f'{key}_threshold')} if task in ('binary','survival') else {'strategy':'not applicable'}
    return True
