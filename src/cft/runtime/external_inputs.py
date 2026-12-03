"""Read explicitly role-labelled audit inputs without fitting or splitting them."""
from pathlib import Path
import hashlib
import numpy as np
import pandas as pd
from cft.utils.model_io import load_model


class MissingAuditInput(ValueError):
    """Recoverable missing evidence, distinct from an invalid input contract."""


def label(value):
    if isinstance(value,(float,np.floating)) and np.isfinite(value) and value.is_integer():return str(int(value))
    return str(value)


def read_inputs(cfg):
    settings=cfg['inputs'];mode=settings.get('mode')
    if mode not in ('model','predictions','descriptive'):raise ValueError('inputs.mode must be model, predictions or descriptive')
    if mode!='descriptive' and cfg.get('tuning',{}).get('enabled'):raise ValueError('External auditing never fits/tunes the supplied model; disable tuning')
    frames={};provenance={}
    for role,key in [('test','evaluation_csv'),('val','calibration_csv'),('train','reference_csv')]:
        if mode=='descriptive' and role!='test':continue
        source=settings.get(key)
        if not source:continue
        path=Path(source);frame=pd.read_csv(path,dtype=cfg.get('dataset',{}).get('dtypes'))
        mapping=cfg.get('dataset',{}).get('event_mapping')
        event_column=cfg.get('dataset',{}).get('event')
        if mapping and event_column in frame:
            from cft.tasks import task_type
            if task_type(cfg)=='survival':
                normalized={label(k):v for k,v in mapping.items()};raw=frame[event_column]
                unknown={label(v) for v in raw.dropna()}-set(normalized)
                if unknown:raise ValueError('Event codes absent from the explicit event mapping: '+', '.join(sorted(unknown)))
                frame[event_column]=raw.map(lambda v:normalized[label(v)] if pd.notna(v) else np.nan)
        frames[role]=frame.reset_index(drop=True)
        group=cfg.get('dataset',{}).get('group_id')
        if group and (group not in frame or frame[group].isna().any()):raise ValueError('Each supplied partition needs complete patient/household identifiers')
        provenance[role]={'path':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'n':len(frame)}
    if 'test' not in frames:raise ValueError('External audits require inputs.evaluation_csv')
    # Separately named files do not prove separately sampled cohorts. Reject known overlap.
    for a,b in [('test','val'),('test','train'),('val','train')]:
        if a not in frames or b not in frames:continue
        if provenance[a]['sha256']==provenance[b]['sha256']:
            raise ValueError('Evaluation, calibration and censoring-reference data must be separate')
        group=cfg.get('dataset',{}).get('group_id')
        if group:
            if group not in frames[a] or group not in frames[b]:raise ValueError('The grouping identifier must be available in each supplied partition')
            if set(frames[a][group].map(label)) & set(frames[b][group].map(label)):
                raise ValueError('Patient/household identifiers overlap evaluation and development/reference data')
    artifact=None
    if mode=='model':
        if settings.get('model_file'):
            # Trust failures and corrupt/unsafe artifacts are never downgraded.
            try:artifact=load_model(settings['model_file'],trusted=settings.get('trusted_model',False))
            except (FileNotFoundError,ImportError) as exc:
                provenance['model']={'path':settings['model_file'],'status':'missing_dependency' if isinstance(exc,ImportError) else 'not_available','reason':str(exc)}
            else:provenance['model']={'path':settings['model_file'],'sha256':hashlib.sha256(Path(settings['model_file']).read_bytes()).hexdigest()}
    return frames,artifact,provenance


def model_parts(artifact):
    if isinstance(artifact,dict):
        if 'model' not in artifact:raise ValueError('A model bundle requires a model entry')
        return artifact['model'],artifact
    return artifact,{}


def model_frame(frame,model,bundle,cfg):
    columns=cfg['dataset'].get('predictor_columns') or bundle.get('predictors')
    if not columns and hasattr(model,'feature_names_in_'):columns=list(model.feature_names_in_)
    if not columns and hasattr(model,'params_'):columns=list(model.params_.index)
    if not columns:raise MissingAuditInput('Supply dataset.predictor_columns or a pipeline with feature_names_in_')
    missing=set(columns)-set(frame)
    if missing:raise MissingAuditInput('Missing model predictors: '+', '.join(sorted(missing)))
    forbidden={cfg['dataset'].get(k) for k in ('label','duration','event')}
    if set(columns)&(forbidden-{None}):raise ValueError('Outcome/time/event fields cannot be model predictors')
    x=frame[list(columns)].copy()
    for column in cfg['dataset'].get('categorical_columns',[]):
        if column in x:
            present=x[column].notna();x[column]=x[column].astype(object);x.loc[present,column]=x.loc[present,column].map(str)
    preprocessing=bundle.get('preprocessing')
    if preprocessing is not None:
        transformer=getattr(preprocessing,'transformer',preprocessing)
        x=transformer.transform(x)
    elif 'imputer' in bundle and 'scaler' in bundle:
        if 'log1p_columns' not in bundle and 'log1p_columns' not in cfg.get('features',{}):
            raise MissingAuditInput('Legacy survival bundle lacks transform metadata; supply features.log1p_columns explicitly (including []), or regenerate the bundle')
        for column in bundle.get('log1p_columns',cfg.get('features',{}).get('log1p_columns',[])):x[column]=np.log1p(x[column])
        x=pd.DataFrame(bundle['scaler'].transform(bundle['imputer'].transform(x)),columns=columns,index=frame.index)
    return x,list(columns)


def validate_probabilities(p,n,classes):
    p=np.asarray(p,float)
    if p.shape!=(n,len(classes)) or not np.isfinite(p).all() or np.any((p<0)|(p>1)) or not np.allclose(p.sum(axis=1),1,atol=1e-6):
        raise ValueError('Probabilities must be finite, in [0,1], and normalized in the declared class order')
    return p


def predict_frames(cfg,frames,artifact,task):
    settings=cfg['inputs'];output={};predictors=[];model,bundle=model_parts(artifact) if artifact is not None else (None,{})
    classes=settings.get('classes')
    if model is not None and task in ('binary','multiclass'):
        if not hasattr(model,'predict_proba') or not hasattr(model,'classes_'):
            raise ValueError('Classifier audit requires predict_proba and classes_ (or an explicit probability CSV)')
        fitted_classes=[label(c) for c in model.classes_]
        if classes is not None and [label(c) for c in classes]!=fitted_classes:
            raise ValueError('Declared classes disagree with the supplied model probability order')
        classes=fitted_classes
    classes=[label(c) for c in classes] if classes is not None else None
    if classes is not None and len(set(classes))!=len(classes):raise ValueError('Class labels must be unique')
    if task=='multiclass' and (classes is None or len(classes)<3 or len(set(classes))!=len(classes)):
        raise ValueError('Multiclass probabilities require an explicit unique class order with at least three classes')
    for split,frame in frames.items():
        if split=='train':continue  # Censoring reference is not a prediction/evaluation partition.
        if model is not None:
            x,predictors=model_frame(frame,model,bundle,cfg)
            p=model.predict(x) if task=='regression' else model.predict_proba(x)
        elif task=='regression':
            column=settings.get('prediction_column')
            if not column:raise ValueError('Prediction CSV requires inputs.prediction_column')
            p=frame[column].to_numpy(float)
        elif task=='binary' and settings.get('prediction_column'):
            positive=frame[settings['prediction_column']].to_numpy(float)
            if classes is None:
                observed={label(v) for f in frames.values() if cfg['dataset']['label'] in f for v in f[cfg['dataset']['label']].dropna()}
                classes=['0','1'] if observed<={'0','1'} else sorted(observed)
            if len(classes)!=2:raise ValueError('Binary class order must have two entries')
            pos=label(1 if settings.get('positive_class') in (None,'') else settings['positive_class'])
            if pos not in classes:raise ValueError('positive_class must occur in classes')
            p=np.column_stack([positive if c==pos else 1-positive for c in classes])
        else:
            columns=settings.get('probability_columns')
            if not columns or classes is None or len(columns)!=len(classes):raise ValueError('Supply aligned inputs.classes and probability_columns')
            p=frame[columns].to_numpy(float)
        if task=='regression':
            p=np.asarray(p,float)
            if p.shape!=(len(frame),) or not np.isfinite(p).all():raise ValueError('Regression predictions must be a finite scalar per row')
        else:p=validate_probabilities(p,len(frame),classes)
        output[split]=p
    return output,classes,predictors,model


def survival_frames(cfg,frames,artifact,horizons):
    settings=cfg['inputs'];model,bundle=model_parts(artifact) if artifact is not None else (None,{})
    predictors=[]
    def provider(split,times):
        nonlocal predictors
        frame=frames[split];times=np.asarray(times,float)
        if model is None:
            if settings.get('survival_columns') and settings.get('risk_columns'):raise ValueError('Choose survival or event-risk probability columns, not both')
            mapping=settings.get('survival_columns') or settings.get('risk_columns') or {}
            grid=np.array(sorted(map(float,mapping)))
            if not len(grid):raise ValueError('Survival prediction CSV requires inputs.survival_columns (time to S(time) column)')
            columns=[next(v for k,v in mapping.items() if float(k)==t) for t in grid]
            values=frame[columns].to_numpy(float)
            if settings.get('risk_columns'):values=1-values
            from cft.posthoc.survival import validate_curves
            validate_curves(values,grid)
            if times.min()<grid.min() or times.max()>grid.max():raise ValueError('Requested time outside supplied survival-curve grid; no extrapolation is applied')
            s=np.array([np.interp(times,grid,row) for row in values])
        else:
            x,predictors=model_frame(frame,model,bundle,cfg);estimator=model
            if not hasattr(estimator,'predict_survival_function') and hasattr(estimator,'steps'):
                x=estimator[:-1].transform(x);estimator=estimator.steps[-1][1]
            if not hasattr(estimator,'predict_survival_function'):raise ValueError('Survival model requires predict_survival_function; rank scores are not event probabilities')
            import inspect
            if 'times' in inspect.signature(estimator.predict_survival_function).parameters:
                result=estimator.predict_survival_function(x,times=times)
                s=result.to_numpy().T if isinstance(result,pd.DataFrame) else np.asarray(result)
            else:
                curves=estimator.predict_survival_function(x)
                s=np.array([np.atleast_1d(curve(times)) for curve in curves])
        from cft.posthoc.survival import validate_curves
        s,_=validate_curves(s,times)
        if s.shape!=(len(frame),len(times)):raise ValueError('Survival curve rows must align with evaluation patients')
        return s
    risks={s:1-provider(s,horizons) for s in frames if s!='train'}
    return risks,provider,predictors,model
