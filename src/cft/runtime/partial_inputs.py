"""Prepared audit evidence with missing observations; no imputation or fitting."""
import numpy as np
import pandas as pd
from .external_inputs import label,model_parts,model_frame,MissingAuditInput,survival_frames,validate_probabilities


def needs_partial(cfg,frames,artifact):
    from cft.tasks import task_type
    task=task_type(cfg);data=cfg['dataset'];settings=cfg['inputs'];frame=frames['test']
    if any(part.empty for part in frames.values()):return True
    if settings['mode']=='descriptive' or (settings['mode']=='model' and artifact is None):return True
    attrs=[data.get('sensitive_attr')]+list(cfg.get('metrics',{}).get('secondary_sensitive',[]))
    attrs += [c for a in cfg.get('metrics',{}).get('intersectional',[]) for c in (a if isinstance(a,list) else a.split('|'))]
    roles=['duration','event'] if task=='survival' else ['label']
    for part in [f for s,f in frames.items() if s!='train']:
        if any(not data.get(k) or data[k] not in part or part[data[k]].isna().any() for k in roles):return True
        if any(not a or a not in part for a in attrs):return True
    if task=='survival' and (not cfg.get('metrics',{}).get('horizons') or not data.get('time_unit') or 'train' not in frames):return True
    if task=='survival' and data.get('sample_weight'):return True
    if task=='survival' and len(cfg.get('metrics',{}).get('horizons',[]))>1 and cfg.get('metrics',{}).get('primary_horizon') is None:return True
    if task=='survival' and artifact is None:
        grid=list(map(float,(settings.get('survival_columns') or settings.get('risk_columns') or {})))
        if grid and any(h<min(grid) or h>max(grid) for h in cfg.get('metrics',{}).get('horizons',[])):return True
    if settings.get('decision_column') or settings.get('risk_score_column') or settings.get('model_output')=='risk_score':return True
    if task=='binary' and settings.get('positive_class') in (None,''):
        domain=settings.get('classes')
        if artifact is not None:
            estimator,_=model_parts(artifact);domain=getattr(estimator,'classes_',domain)
        if domain is None and data.get('label') in frame:domain=frame[data['label']].dropna().unique()
        if domain is not None and not {label(c) for c in domain}<={'0','1'}:return True
    if task=='binary' and artifact is None and not settings.get('classes'):
        observed={label(v) for v in frame[data['label']].dropna()} if data.get('label') in frame else set()
        if not observed<={'0','1'} and len(observed)!=2:return True
    if artifact is not None:
        model,bundle=model_parts(artifact)
        columns=data.get('predictor_columns') or bundle.get('predictors') or getattr(model,'feature_names_in_',None)
        if columns is None and hasattr(model,'params_'):columns=list(model.params_.index)
        if columns is None or any(c not in frame for c in columns):return True
        if task in ('binary','multiclass') and (not hasattr(model,'predict_proba') or not hasattr(model,'classes_')):return True
        if task=='regression' and not hasattr(model,'predict'):return True
        if task=='survival' and not hasattr(model,'predict_survival_function'):return True
    else:
        if task=='multiclass' and not settings.get('classes'):return True
        if task=='binary' and settings.get('probability_columns') and not settings.get('classes'):return True
        columns=([settings['prediction_column']] if settings.get('prediction_column') else [])+settings.get('probability_columns',[])+list(settings.get('survival_columns',{}).values())+list(settings.get('risk_columns',{}).values())
        if not columns or any(c not in frame or frame[c].isna().any() for c in columns):return True
    return False


def numeric(frame,column,*,positive=False,event=False):
    """Missing is allowed; present invalid values are never quietly relabelled."""
    if not column or column not in frame:return np.full(len(frame),np.nan)
    values=pd.to_numeric(frame[column],errors='raise').to_numpy(dtype=float,na_value=np.nan)
    known=~np.isnan(values)
    if np.isinf(values).any() or (positive and np.any(values[known]<=0)) or (event and not np.isin(values[known],[0,1]).all()):
        raise ValueError(f'Invalid values in {column}: '+('event must be 0/1' if event else 'positive finite duration required' if positive else 'finite numeric values required'))
    return values


def frozen_predict(method,x,frame,columns):
    """Try the stored pipeline, then usable predictor-complete rows; never impute."""
    try:return np.asarray(method(x))
    except ValueError:
        complete=~frame[columns].isna().any(axis=1).to_numpy()
        if complete.all():raise
        if not complete.any():raise MissingAuditInput('The stored model cannot predict records with missing predictors; no preprocessing was fitted or imputed.')
        part=np.asarray(method(x.loc[complete] if isinstance(x,pd.DataFrame) else x[complete]))
        values=np.full((len(frame),)+part.shape[1:],np.nan,dtype=float if np.issubdtype(part.dtype,np.number) else object)
        values[complete]=part
        return values


def predictions(cfg,frame,artifact):
    from cft.tasks import task_type
    task=task_type(cfg);settings=cfg['inputs'];n=len(frame)
    result={'kind':None,'values':None,'mask':np.zeros(n,bool),'classes':None,'predictors':[],
            'reason':'No model predictions were supplied.','model':None}
    if n==0:result['reason']='The dataset contains no records; no model was evaluated.';return result
    if settings['mode']=='descriptive':return result
    model,bundle=model_parts(artifact) if artifact is not None else (None,{})
    if settings['mode']=='model' and model is None:
        result['reason']='A fitted model is unavailable; no model was trained.';return result
    result['model']=model
    classes=[label(c) for c in (settings.get('classes') or [])] or None
    if model is not None and task in ('binary','multiclass') and hasattr(model,'classes_'):
        fitted=[label(c) for c in model.classes_]
        if classes and classes!=fitted:raise ValueError('Declared classes disagree with model probability order')
        classes=fitted
    if classes and len(set(classes))!=len(classes):raise ValueError('Class labels must be unique')
    result['classes']=classes
    try:
        x=None
        if model is not None and not (task=='survival' and hasattr(model,'predict_survival_function') and settings.get('model_output')!='risk_score'):
            x,result['predictors']=model_frame(frame,model,bundle,cfg)
        if task=='survival':
            horizons=sorted(set(map(float,cfg.get('metrics',{}).get('horizons',[]))))
            if horizons and (not np.isfinite(horizons).all() or min(horizons)<=0):raise ValueError('Survival horizons must be finite and positive')
            if settings.get('survival_columns') and settings.get('risk_columns'):raise ValueError('Choose survival probabilities or event-risk probabilities, not both column mappings')
            mapping=(settings.get('survival_columns') or settings.get('risk_columns') or {}) if model is None else {}
            if mapping and settings.get('risk_score_column'):raise ValueError('Probability curves and a separate rank-score column cannot be combined in this input contract')
            if mapping:
                grid=sorted(map(float,mapping));columns=[next(v for k,v in mapping.items() if float(k)==t) for t in grid]
                if not np.isfinite(grid).all() or grid[0]<0 or np.any(np.diff(grid)<=0):raise ValueError('Curve times must be finite, unique, increasing and nonnegative')
                if any(c not in frame for c in columns):raise MissingAuditInput('One or more declared survival probability columns are absent')
                values=frame[columns].apply(pd.to_numeric,errors='raise').to_numpy(float)
                if settings.get('risk_columns'):values=1-values
                valid=~np.isnan(values).any(axis=1)
                from cft.posthoc.survival import validate_curves
                if valid.any():validate_curves(values[valid],grid)
                for row in values[~valid]:
                    known=~np.isnan(row)
                    if known.any():validate_curves(row[known][None,:],np.asarray(grid)[known])
                if not horizons:raise MissingAuditInput('Evaluation horizons were not supplied; survival probabilities cannot be mapped to audit times')
                out=np.full((n,len(horizons)),np.nan)
                issues={}
                for j,h in enumerate(horizons):
                    if h<min(grid) or h>max(grid):issues[h]='Horizon outside supplied curve support; no extrapolation is applied.';continue
                    if h in grid:out[:,j]=1-values[:,grid.index(h)]
                    else:
                        upper=int(np.searchsorted(grid,h));lower=upper-1
                        known=np.isfinite(values[:,lower])&np.isfinite(values[:,upper])
                        fraction=(h-grid[lower])/(grid[upper]-grid[lower])
                        out[known,j]=1-(values[known,lower]+fraction*(values[known,upper]-values[known,lower]))
                masks=np.isfinite(out);primary=cfg.get('metrics',{}).get('primary_horizon',horizons[0] if len(horizons)==1 else None)
                usable=masks[:,horizons.index(primary)] if primary in horizons else masks.any(axis=1)
                result.update(kind='survival_probability',values=out,mask=usable,masks_by_horizon=masks,horizons=horizons,horizon_issues=issues)
            elif model is not None and hasattr(model,'predict_survival_function') and horizons and settings.get('model_output')!='risk_score':
                try:risks,_,columns,_=survival_frames(cfg,{'test':frame},artifact,horizons)
                except ValueError:
                    columns=cfg['dataset'].get('predictor_columns') or bundle.get('predictors') or list(getattr(model,'feature_names_in_',[]))
                    if not columns or not set(columns)<=set(frame):raise
                    complete=~frame[columns].isna().any(axis=1).to_numpy()
                    if complete.all():raise
                    if not complete.any():raise MissingAuditInput('The stored survival model cannot predict records with missing predictors')
                    sub,_,_,_=survival_frames(cfg,{'test':frame.loc[complete].reset_index(drop=True)},artifact,horizons)
                    values=np.full((n,len(horizons)),np.nan);values[complete]=sub['test'];risks={'test':values}
                result.update(kind='survival_probability',values=risks['test'],mask=~np.isnan(risks['test']).any(axis=1),horizons=horizons,predictors=columns)
            elif settings.get('risk_score_column') or settings.get('model_output')=='risk_score':
                if model is not None and not hasattr(model,'predict'):raise MissingAuditInput('Declared risk-score model has no scalar predict interface')
                values=np.asarray(frozen_predict(model.predict,x,frame,result['predictors']),float) if model is not None else numeric(frame,settings.get('risk_score_column'))
                if values.shape!=(n,) or np.isinf(values).any():raise ValueError('Risk scores require a finite scalar per observed row')
                direction=settings.get('risk_score_direction','higher_risk')
                if direction not in ('higher_risk','lower_risk'):raise ValueError('risk_score_direction must be higher_risk or lower_risk')
                result.update(kind='risk_score',values=values if direction=='higher_risk' else -values,mask=~np.isnan(values))
            elif model is not None and hasattr(model,'predict_log_partial_hazard'):
                if x is None:x,result['predictors']=model_frame(frame,model,bundle,cfg)
                values=np.asarray(frozen_predict(model.predict_log_partial_hazard,x,frame,result['predictors']),float).reshape(-1)
                if values.shape!=(n,) or np.isinf(values).any():raise ValueError('Log-hazard rankings require finite scalar values')
                result.update(kind='risk_score',values=values,mask=~np.isnan(values),score_source='model.predict_log_partial_hazard')
            else:raise MissingAuditInput('Survival curves and evaluation horizons, or a declared risk score, were not supplied')
        elif task=='regression':
            if model is not None and not hasattr(model,'predict'):raise MissingAuditInput('Model has no numeric predict interface')
            if model is None and not settings.get('prediction_column'):raise MissingAuditInput('A numeric prediction column was not supplied')
            if model is None and settings['prediction_column'] not in frame:raise MissingAuditInput('Prediction column is absent: '+settings['prediction_column'])
            values=np.asarray(frozen_predict(model.predict,x,frame,result['predictors']),float) if model is not None else numeric(frame,settings.get('prediction_column'))
            if values.shape!=(n,) or np.isinf(values).any():raise ValueError('Regression predictions require a finite scalar per observed row')
            result.update(kind='numeric',values=values,mask=~np.isnan(values))
        else:
            column=settings.get('decision_column');probability_column=settings.get('prediction_column')
            columns=settings.get('probability_columns',[])
            if model is not None and hasattr(model,'predict_proba'):
                values=np.asarray(frozen_predict(model.predict_proba,x,frame,result['predictors']),float)
            elif model is not None and hasattr(model,'predict') or column:
                raw=np.asarray(frozen_predict(model.predict,x,frame,result['predictors']),object) if model is not None else (frame[column].to_numpy() if column in frame else np.full(n,None))
                if raw.shape!=(n,):raise ValueError('A single class decision is required per row')
                valid=pd.notna(raw);values=np.array([label(v) if ok else None for v,ok in zip(raw,valid)],object)
                if classes is None:raise MissingAuditInput('Decision-only inputs require the declared/model class domain')
                if len(classes)!=2 and task=='binary' or len(classes)<3 and task=='multiclass':raise ValueError('Declared decision classes do not match the prediction task')
                if not set(values[valid])<=set(classes):raise ValueError('Decisions disagree with the declared class domain')
                if task=='binary' and label(1 if settings.get('positive_class') in (None,'') else settings['positive_class']) not in classes:
                    if settings.get('positive_class') in (None,''):raise MissingAuditInput('A positive_class definition is required for named binary outcomes')
                    raise ValueError('Declared positive_class does not occur in the class domain')
                result.update(kind='decisions',values=values,mask=valid)
                if model is not None and task=='binary' and hasattr(model,'decision_function'):
                    score=np.asarray(frozen_predict(model.decision_function,x,frame,result['predictors']),float)
                    if score.shape!=(n,) or not np.isfinite(score[valid]).all():raise ValueError('Binary decision function requires finite scalar ranks')
                    pos=label(1 if settings.get('positive_class') in (None,'') else settings['positive_class'])
                    result['scores']=score if pos==classes[1] else -score
                result['reason']='' if valid.any() else 'Class decisions are missing.'
                return result
            elif task=='binary' and probability_column:
                if probability_column not in frame:raise MissingAuditInput('Probability column is absent: '+probability_column)
                positive=numeric(frame,probability_column)
                if np.any((positive[~np.isnan(positive)]<0)|(positive[~np.isnan(positive)]>1)):raise ValueError('Probabilities must be in [0,1]')
                if classes is None:
                    target=cfg['dataset'].get('label');observed={label(v) for v in frame[target].dropna()} if target in frame else set()
                    pos=label(1 if settings.get('positive_class') in (None,'') else settings['positive_class'])
                    if observed<={'0','1'} and pos in ('0','1'):classes=['0','1']
                    elif len(observed)==2:classes=sorted(observed)
                    else:raise MissingAuditInput('Both binary class labels must be declared when they cannot be recovered from evaluation outcomes.')
                pos=label(1 if settings.get('positive_class') in (None,'') else settings['positive_class'])
                if len(classes)!=2:raise ValueError('Supply both binary class labels')
                if pos not in classes:
                    if settings.get('positive_class') in (None,''):raise MissingAuditInput('A positive_class definition is required for named binary outcomes')
                    raise ValueError('Declared positive_class does not occur in the class domain')
                values=np.column_stack([positive if c==pos else 1-positive for c in classes])
            elif columns:
                if any(c not in frame for c in columns):raise MissingAuditInput('One or more declared probability columns are absent')
                values=frame[columns].apply(pd.to_numeric,errors='raise').to_numpy(float)
            else:raise MissingAuditInput('Probability columns or class decisions were not supplied')
            if values.ndim!=2:raise ValueError('Joint class probabilities require a two-dimensional matrix')
            valid=~np.isnan(values).any(axis=1)
            present=values[~np.isnan(values)]
            if not np.isfinite(present).all() or np.any((present<0)|(present>1)):raise ValueError('Probabilities must be finite and in [0,1]')
            if valid.any():validate_probabilities(values[valid],int(valid.sum()),classes or list(range(values.shape[1])))
            if classes is None:raise MissingAuditInput('Class ordering was not supplied; probabilities cannot be assigned to outcomes')
            if task=='binary' and label(1 if settings.get('positive_class') in (None,'') else settings['positive_class']) not in classes:
                if settings.get('positive_class') in (None,''):raise MissingAuditInput('A positive_class definition is required for named binary outcomes')
                raise ValueError('Declared positive_class does not occur in the class domain')
            if len(classes)!=(2 if task=='binary' else values.shape[1]) or task=='multiclass' and len(classes)<3:raise ValueError('Class domain does not match the task/probability columns')
            if values.shape!=(n,len(classes)):raise ValueError('Probability rows/columns do not match the cohort and class domain')
            result.update(kind='probabilities',values=values,mask=valid,classes=classes)
    except MissingAuditInput as exc:
        result['reason']=str(exc)
    if result['mask'].any():result['reason']=''
    elif result['kind']:result['reason']='No usable predictions are available for the primary audit output; other horizon evidence is retained where possible.' if result['kind']=='survival_probability' else 'All prediction values are missing.'
    return result
