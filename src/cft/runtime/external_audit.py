"""Task-aware audits of frozen models or explicitly mapped prediction tables.

No estimator or preprocessing fit is permitted here. Calibration and censoring
reference records have distinct roles and are never inferred from evaluation rows.
"""
import copy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, log_loss, roc_auc_score

from cft.reporting.evidence import (EvidenceBundle, MetricEstimate, SubgroupAnalysis,
    _software_environment, _add_descriptive_small_group_gaps, map_evidence_to_framework)
from cft.reporting.render import render_html_report, write_report_outputs
from cft.tasks import task_type, validate_methods
from .external_inputs import label, read_inputs, predict_frames, survival_frames
from .task_audit import regression_metrics, class_metrics


def _weights(frame,cfg):
    column=cfg['dataset'].get('sample_weight')
    if not column:return None
    w=frame[column].to_numpy(float)
    if not np.isfinite(w).all() or np.any(w<=0):raise ValueError('Sample weights must be finite and strictly positive')
    return w


def _gap(groups,metric):
    values=[g.get(metric) for g in groups]
    return float(max(values)-min(values)) if len(values)>=2 and all(v is not None and np.isfinite(v) for v in values) else None


def _gaps(groups,task):
    if task=='regression':
        return {**{k:_gap(groups,v) for k,v in [('mae_gap','mae'),('rmse_gap','rmse'),('residual_gap','mean_residual')]},
                'worst_group_mae':max((g['mae'] for g in groups),default=None)}
    gaps={k:_gap(groups,v) for k,v in [('dp_gap','pos_rate'),('eopp_gap','tpr'),('specificity_gap','tnr'),('precision_gap','precision')]}
    fp=_gap(groups,'fpr');tp=gaps['eopp_gap']
    gaps.update(eodds_gap=max(tp,fp) if tp is not None and fp is not None else None,
                worst_group_accuracy=min((g['accuracy'] for g in groups if g.get('accuracy') is not None),default=None))
    return gaps


def binary_metrics(y,p,w=None,chosen=None):
    h=(p>=.5).astype(int) if chosen is None else np.asarray(chosen,int)
    result=class_metrics(y,p,h,1,w)
    weights=np.ones(len(y)) if w is None else w
    neg=h==0
    result.update(recall=result['tpr'],specificity=result['tnr'],
                  npv=float(weights[neg & (y==0)].sum()/weights[neg].sum()) if weights[neg].sum() else None,
                  auroc=float(roc_auc_score(y,p,sample_weight=w)) if np.unique(y).size==2 else None,
                  average_precision=float(average_precision_score(y,p,sample_weight=w)) if np.any(y==1) else None)
    return result


def _unavailable(methods,reason):
    return [{'method':m,'label':m.replace('_',' '),'status':'incompatible','reason':reason} for m in methods if m!='baseline']


def _binary_posthoc(cfg,frames,ys,ps,weights,threshold,baseline):
    from cft.posthoc.binary_external import EXTERNAL_BINARY,apply_clinical_external
    from cft.posthoc.binary_floors import FLOOR_METHODS,apply_clinical_floor
    from cft.posthoc.common import IncompatiblePostprocessor,check_groups
    from cft.methods.strategy_postproc import apply_postproc_strategy
    from cft.methods.strategy_deferral import apply_deferral_strategy
    rows=[{'method':'baseline','status':'executed','metrics':baseline}];adjusted={}
    names=cfg['reporting']['methods'];sensitive=cfg['dataset']['sensitive_attr']
    if not any(m!='baseline' for m in names):return [],{}
    if 'val' not in frames:return rows+_unavailable(names,'A separate calibration CSV is required'),adjusted
    for name in names:
        if name=='baseline':continue
        row={'method':name,'status':'executed','fit_partition':'supplied calibration','calibration_n':len(frames['val'])}
        try:
            if weights.get('val') is not None:raise IncompatiblePostprocessor('Binary postprocessor adapters do not accept calibration sample weights')
            a=frames['val'][sensitive];at=frames['test'][sensitive]
            if name!='deferral_uncertainty':
                check_groups(at,set(a))
                if any(np.unique(ys['val'][a.to_numpy()==g]).size<2 for g in set(a)):
                    raise IncompatiblePostprocessor('Both calibration outcomes are required within each fitted group')
            params=copy.deepcopy(cfg.get('reporting',{}).get('method_configs',{}).get(name,{}))
            params=params.get('params',params)
            ctx=SimpleNamespace(ds=SimpleNamespace(y_val=pd.Series(ys['val']),A_val=a,A_test=at),
                method=name,method_params=params,p_val=ps['val'],p_test=ps['test'],thr=threshold,
                seed=cfg['seed'],include_sensitive=False)
            if name in EXTERNAL_BINARY:r=apply_clinical_external(ctx)
            elif name in FLOOR_METHODS:r=apply_clinical_floor(ctx)
            else:
                fn=apply_deferral_strategy if name=='deferral_uncertainty' else apply_postproc_strategy
                r=fn(ctx,name,params,ps['val'],ps['test'],(ps['val']>=threshold).astype(int),(ps['test']>=threshold).astype(int),{'val':None,'test':None})
            if r is None:raise IncompatiblePostprocessor('No clinical adapter for this input contract')
            retained=np.ones(len(ps['test']),bool)
            if r.deferred_masks and r.deferred_masks.get('test') is not None:retained=~np.asarray(r.deferred_masks['test'],bool)
            if not retained.any():raise IncompatiblePostprocessor('No retained evaluation observations')
            p=np.asarray(r.p_test,float);h=np.asarray(r.yhat_test,int)
            w=weights['test'][retained] if weights['test'] is not None else None
            metrics=binary_metrics(ys['test'][retained],p[retained],w,h[retained]);groups=[]
            for g in sorted(set(at)):
                ix=retained & at.eq(g).to_numpy()
                if ix.sum()>=cfg['metrics'].get('min_group_n',30):
                    groups.append(binary_metrics(ys['test'][ix],p[ix],weights['test'][ix] if weights['test'] is not None else None,h[ix]))
            metrics.update(_gaps(groups,'binary'),coverage=float(retained.mean()))
            row.update(metrics=metrics,params=r.method_params)
            adjusted[name]={'probability':p,'decision':h,'deferred':~retained}
        except ImportError as exc:row.update(status='missing_dependency',reason=str(exc))
        except IncompatiblePostprocessor as exc:row.update(status='incompatible',reason=str(exc))
        except Exception as exc:row.update(status='failed',reason=f'{type(exc).__name__}: {exc}')
        rows.append(row)
    return rows,adjusted


def _survival(cfg,frames,prediction_frames,artifact,bundle,analyses_for):
    from cft.reporting.survival import (_libraries,horizon_weights,decision_metrics,calibration_bins,km_risk)
    libraries=_libraries();horizons=sorted(set(map(float,cfg['metrics'].get('horizons',[]))))
    primary=float(cfg['metrics'].get('primary_horizon',horizons[0] if len(horizons)==1 else -1))
    if not horizons or min(horizons)<=0 or primary not in horizons:raise ValueError('Supply positive metrics.horizons and a primary_horizon in that list')
    for frame in frames.values():
        duration=pd.to_numeric(frame[cfg['dataset']['duration']],errors='raise').to_numpy(float)
        raw=frame[cfg['dataset']['event']]
        if not np.isfinite(duration).all() or np.any(duration<=0) or not raw.isin([0,1,False,True]).all():
            raise ValueError('Survival requires positive finite duration and event explicitly coded 0/1')
        frame['duration']=duration;frame['event']=raw.astype(bool)
        group=cfg['dataset'].get('group_id')
        if group and frame[group].duplicated().any():raise ValueError('Survival audit requires one row per patient identifier')
    if cfg['dataset'].get('sample_weight'):raise ValueError('External survival IPCW does not support additional case/survey weights')
    risks,provider,predictors,model=survival_frames(cfg,prediction_frames,artifact,horizons)
    test=frames['test'];t=test.duration.to_numpy();e=test.event.to_numpy();p=risks['test'][:,horizons.index(primary)]
    reference=libraries[7].from_arrays(frames['train'].event,frames['train'].duration) if 'train' in frames else None
    threshold=bundle.threshold_value
    if threshold is None:raise ValueError('Survival horizon decisions require a fixed probability threshold')
    from .partial_survival import PartialSurvival
    from cft.reporting.availability import CORE_METRICS,record
    evidence=PartialSurvival(cfg,frames,{'kind':'survival_probability','values':risks['test'],'mask':np.ones(len(test),bool),'horizons':horizons})
    horizon_rows=[]
    for index,horizon in enumerate(horizons):
        metrics,reasons,used,_=evidence.stats(np.ones(len(test),bool),horizon)
        horizon_rows.append({'horizon':horizon,'auc':metrics['td_auc'],'brier':metrics['ipcw_brier'],'mean_risk':metrics['mean_risk'],'km_risk':metrics['km_risk'],'early_censored':int(np.sum(~e&(t<=horizon)))})
        for key in ('td_auc','ipcw_brier','mean_risk','km_risk'):record(bundle,'horizon',key,metrics[key],reasons.get(key,''),attribute=str(horizon),n=used[key])
    values,reasons,used,_=evidence.stats(np.ones(len(test),bool))
    overall={k:values[k] for k in CORE_METRICS['survival']+['pos_rate']}
    for key,value in overall.items():record(bundle,'overall',key,value,reasons.get(key,''),n=used[key])
    bundle.prevalence_test=km_risk(t,e,primary) if max(t)>primary else None
    bundle.prevalence_val=None;bundle.prevalence_train=None
    bins,ece=calibration_bins(t,e,p,primary);overall['ece']=ece
    def score(mask):
        values,reasons,used,support=evidence.stats(mask)
        return {**values,**support,'metric_reasons':reasons,'metric_n_used':used}
    bundle.subgroup_analyses=analyses_for(score,ys=e.astype(int))
    for a in bundle.subgroup_analyses:
        for group,values in a.groups.items():
            labels=test[a.attribute.split('|')].astype(str).agg('|'.join,axis=1).to_numpy();ix=labels==group
            values['events']=int(np.sum(e[ix] & (t[ix]<=primary)))
            values['km_risk']=km_risk(t[ix],e[ix],primary) if max(t[ix])>primary else None
    curves={}
    for group in sorted(test[bundle.sensitive_attribute].unique()):
        ix=test[bundle.sensitive_attribute].eq(group).to_numpy();km=libraries[1]().fit(t[ix],event_observed=e[ix])
        curves[group]={'time':km.survival_function_.index.tolist(),'survival':km.survival_function_.iloc[:,0].tolist()}
    bundle.calibration_analysis={'overall':{'bins':bins},'per_group':{},'observed_label':'KM event probability','title':f'Calibration at {primary:g} {cfg["dataset"].get("time_unit","time units")}',
        'estimator':{'method':'kaplan_meier','binning':'risk quantile','horizon':primary,'time_unit':cfg['dataset'].get('time_unit','time units')}}
    bundle.survival_analysis={'primary_horizon':primary,'time_unit':cfg['dataset'].get('time_unit','time units'),
        'horizon_rows':horizon_rows,'km_curves':curves,'cohort_rows':[{'label':'Evaluation patients','value':len(t)},
        {'label':'Observed events, all follow-up','value':int(e.sum())},{'label':'Right-censored, all follow-up','value':int((~e).sum())}]}
    from cft.reporting.notes import method_note,add_note
    method_note(bundle,'km_assumption')
    add_note(bundle,'method_use','right_censoring','data','Event=0 denotes right censoring, not permanent event absence.','cft.external_survival_input_contract')
    if reference is not None and 'ipcw_brier' in overall:
        method_note(bundle,'ipcw',horizon=primary,time_unit=cfg['dataset'].get('time_unit','time units'),threshold=threshold)
    methods=cfg['reporting']['methods'];rows=[];adjusted={}
    if any(m!='baseline' for m in methods):
        if 'val' not in frames or reference is None:rows=_unavailable(methods,'Survival interventions require separate calibration and censoring-reference CSVs')
        else:
            from cft.posthoc.survival_evaluation import run_survival_posthoc
            rows,adjusted,_=run_survival_posthoc(cfg,frames,risks,horizons,primary,reference,threshold,provider)
            bundle.task_analysis['interventions']=rows
    return overall,risks,[],predictors,model,rows,adjusted


def generate_external_report(cfg,*,framework=None,output_dir=None):
    from cft.utils.validation import validate_execution
    validate_execution(cfg)
    from .partial_inputs import needs_partial
    from .partial_audit import generate_partial_report
    from .external_inputs import MissingAuditInput
    frames,artifact,provenance=read_inputs(cfg)
    if needs_partial(cfg,frames,artifact):
        return generate_partial_report(cfg,frames,artifact,provenance,framework=framework,output_dir=output_dir)
    try:return _generate_complete_external_report(cfg,framework=framework,output_dir=output_dir,loaded=({s:f.copy(deep=True) for s,f in frames.items()},artifact,provenance))
    except MissingAuditInput:
        return generate_partial_report(cfg,frames,artifact,provenance,framework=framework,output_dir=output_dir)
    except ValueError:
        from .external_inputs import model_parts
        if artifact is None:raise
        model,bundle=model_parts(artifact)
        columns=cfg['dataset'].get('predictor_columns') or bundle.get('predictors') or list(getattr(model,'feature_names_in_',[]))
        if not columns or not set(columns)<=set(frames['test']) or not frames['test'][columns].isna().any().any():raise
        return generate_partial_report(cfg,frames,artifact,provenance,framework=framework,output_dir=output_dir)


def _generate_complete_external_report(cfg,*,framework=None,output_dir=None,loaded=None):
    cfg=copy.deepcopy(cfg);task=task_type(cfg)
    cfg.setdefault('seed',42);cfg.setdefault('metrics',{});cfg.setdefault('reporting',{})['methods']=validate_methods(cfg)
    frames,artifact,provenance=loaded or read_inputs(cfg);prediction_frames={s:f.copy(deep=True) for s,f in frames.items()}
    test=frames['test'];dataset=cfg['dataset'];sensitive=dataset.get('sensitive_attr')
    if not sensitive:raise ValueError('dataset.sensitive_attr is required')
    attributes=[(sensitive,'primary')]+[(a,'secondary') for a in cfg['metrics'].get('secondary_sensitive',dataset.get('extra_attributes',[]))]
    attributes += [('|'.join(a) if isinstance(a,list) else a,'intersectional') for a in cfg['metrics'].get('intersectional',[])]
    forbidden={dataset.get(k) for k in ('label','event','duration')}-{None}
    if any(set(attr.split('|'))&forbidden for attr,_ in attributes):
        raise ValueError('Outcome and follow-up fields cannot define sensitive audit strata')
    for split,frame in frames.items():
        if split=='train':continue
        for attr,_ in attributes:
            for column in attr.split('|'):
                if column not in frame:raise ValueError(f'Missing audit attribute: {column}')
                frame[column]=frame[column].fillna('Unknown').map(label)
    timestamp=datetime.now(timezone.utc).isoformat()
    bundle=EvidenceBundle(task_type={'binary':'classification','survival':'right_censored_survival'}.get(task,task),timestamp=timestamp,seed=cfg['seed'],
        schema_version='1.3',
        run_id=hashlib.sha256(timestamp.encode()).hexdigest()[:12],software=_software_environment(),resolved_config=cfg,
        config_hash=hashlib.sha256(json.dumps(cfg,sort_keys=True,default=str).encode()).hexdigest(),
        dataset_name=dataset.get('name') or Path(cfg['inputs']['evaluation_csv']).stem,
        sensitive_attribute=sensitive,label_name=dataset.get('event' if task=='survival' else 'label',''),
        n_train=0,n_val=len(frames.get('val',[])),n_test=len(test),attestations=cfg['reporting'].get('attestations',{}),
        threshold_strategy='fixed' if task in ('binary','survival') else 'not applicable',
        threshold_value=float(cfg.get('threshold',{}).get('value',.5)) if task in ('binary','survival') else None)
    if bundle.threshold_value is not None and not 0<=bundle.threshold_value<=1:raise ValueError('Risk threshold must be in [0,1]')
    if task in ('binary','survival') and cfg.get('threshold',{}).get('strategy','fixed')!='fixed':
        raise ValueError('External audits require a fixed threshold; evaluation outcomes cannot select it')
    for key,value in cfg['reporting'].get('project',{}).items():
        name='project_name' if key=='name' else key
        if name in ('project_name','intended_use','target_population','clinical_setting','prediction_horizon','decision_consequence','intended_users'):setattr(bundle,name,value)
    bundle.task_analysis={'provenance':{'sha256':provenance['test']['sha256'],'inputs':provenance},
        'audit_input_contract':{'mode':cfg['inputs']['mode'],'model_fit':'not performed','preprocessing_fit':'not performed'},
        'method_status':[{'method':'baseline','status':'executed'}]}
    minimum=cfg['metrics'].get('min_group_n',30)
    def analyses_for(score,ys=None,classes=None):
        analyses=[]
        for attr,kind in attributes:
            groups_labels=test[attr.split('|')].astype(str).agg('|'.join,axis=1).to_numpy()
            for j in range(len(classes)) if classes else [None]:
                groups={}
                for group in sorted(set(groups_labels)):
                    ix=groups_labels==group
                    values=score(ix,j) if j is not None else score(ix)
                    groups[group]={'n':int(ix.sum()),**values}
                    if ys is not None:groups[group]['events']=int(np.sum(ys[ix]==(j if j is not None else 1)))
                    if ix.sum()<minimum or (ys is not None and groups[group]['events']<10):bundle.warnings.append(f'{attr}, {group}: limited group/outcome support')
                eligible=[g for g in groups.values() if g['n']>=minimum]
                a=SubgroupAnalysis(attribute=attr+(f' [class={classes[j]}]' if j is not None else ''),kind=kind,groups=groups,gaps=_gaps(eligible,task))
                if any(g['n']<minimum for g in groups.values()):
                    a.small_group_warning=f'Groups with N < {minimum} are excluded from size-filtered gaps.'
                    if cfg['reporting'].get('report',{}).get('small_group_gaps')=='include_with_warning':
                        if task=='regression':
                            a.descriptive_gaps=_gaps(list(groups.values()),task)
                            a.descriptive_gap_warnings={k:'Small groups included; unstable descriptive estimate.' for k in a.descriptive_gaps}
                        else:_add_descriptive_small_group_gaps(a,minimum)
                analyses.append(a)
        return analyses
    if task=='survival':
        overall,predictions,classes,predictors,model,rows,adjusted=_survival(cfg,frames,prediction_frames,artifact,bundle,analyses_for)
        y=test.event.to_numpy(int);weights={}
    else:
        predictions,classes,predictors,model=predict_frames(cfg,prediction_frames,artifact,task)
        ys={};weights={s:_weights(f,cfg) for s,f in frames.items() if s!='train'}
        for s,f in frames.items():
            if s=='train':continue
            raw=f[dataset['label']]
            if raw.isna().any():raise ValueError('Observed outcomes cannot be missing')
            if task=='regression':
                ys[s]=raw.to_numpy(float)
                if not np.isfinite(ys[s]).all():raise ValueError('Regression outcomes must be finite')
            else:
                normalized=raw.map(label)
                if not set(normalized)<=set(classes):raise ValueError('Observed outcomes are absent from the declared/model class order')
                if task=='binary':
                    if len(classes)!=2:raise ValueError('Binary audit requires exactly two classes')
                    pos=label(1 if cfg['inputs'].get('positive_class') in (None,'') else cfg['inputs']['positive_class'])
                    if pos not in classes:raise ValueError('Supply inputs.positive_class for non-0/1 outcomes')
                    ys[s]=normalized.eq(pos).to_numpy(int);predictions[s]=predictions[s][:,classes.index(pos)]
                else:ys[s]=normalized.map({c:i for i,c in enumerate(classes)}).to_numpy(int)
        y,p,w=ys['test'],predictions['test'],weights['test'];rows=[];adjusted={}
        if task=='regression':
            overall=regression_metrics(y,p,w)
            bundle.subgroup_analyses=analyses_for(lambda ix:regression_metrics(y[ix],p[ix],w[ix] if w is not None else None))
            bundle.task_analysis.update(outcome_unit=dataset.get('outcome_unit','outcome units'),prediction_plot={'observed':y.tolist(),'predicted':p.tolist(),'weights':w.tolist() if w is not None else None})
            if np.all(y>=0) and np.any(p<0):bundle.warnings.append(f'{int(np.sum(p<0))} predictions are below zero while evaluation outcomes are nonnegative.')
        elif task=='binary':
            h=(p>=bundle.threshold_value).astype(int);overall=binary_metrics(y,p,w,h)
            bundle.subgroup_analyses=analyses_for(lambda ix:binary_metrics(y[ix],p[ix],w[ix] if w is not None else None,h[ix]),ys=y)
            overall.update(bundle.subgroup_analyses[0].gaps,coverage=1.)
            def bins_for(ix):
                bins={'mean_pred':[],'obs_freq':[],'count':[]};total=0.;error=0.
                for low in np.arange(10)/10:
                    mask=ix & (p>=low) & (p<low+.1 if low<.9 else p<=1)
                    if not mask.any():continue
                    ww=w[mask] if w is not None else None;mass=float(ww.sum()) if ww is not None else int(mask.sum())
                    predicted=float(np.average(p[mask],weights=ww));observed=float(np.average(y[mask],weights=ww))
                    bins['mean_pred'].append(predicted);bins['obs_freq'].append(observed);bins['count'].append(int(mask.sum()))
                    total+=mass;error+=mass*abs(predicted-observed)
                return {'bins':bins,'ece':error/total if total else None}
            bundle.calibration_analysis={'overall':bins_for(np.ones(len(y),bool)),
                'per_group':{g:bins_for(test[sensitive].eq(g).to_numpy()) for g in sorted(test[sensitive].unique())},
                'estimator':{'method':'weighted_empirical_frequency' if w is not None else 'empirical_frequency'}}
            overall['ece']=bundle.calibration_analysis['overall']['ece']
            rows,adjusted=_binary_posthoc(cfg,frames,ys,predictions,weights,bundle.threshold_value,overall)
            bundle.mitigation_results=[{**r,**r['metrics'],'deploy_requires_A':r['method'] not in ('baseline','deferral_uncertainty')} for r in rows if r['status']=='executed']
            bundle.prevalence_test=float(np.average(y,weights=w))
            bundle.prevalence_val=float(np.average(ys['val'],weights=weights.get('val'))) if 'val' in ys else None
            if np.unique(h).size==1:bundle.warnings.append('The fixed cutoff gives the same decision to every evaluation observation; zero decision-rate gaps can be uninformative.')
        else:
            chosen=p.argmax(axis=1);k=len(classes)
            overall={'accuracy':float(accuracy_score(y,chosen,sample_weight=w)),
                'macro_f1':float(f1_score(y,chosen,labels=np.arange(k),average='macro',sample_weight=w,zero_division=0)),
                'weighted_f1':float(f1_score(y,chosen,labels=np.arange(k),average='weighted',sample_weight=w,zero_division=0)),
                'macro_ovr_auc':float(roc_auc_score(y,p,labels=np.arange(k),multi_class='ovr',average='macro',sample_weight=w)) if len(np.unique(y))==k else None,
                'log_loss':float(log_loss(y,p,labels=np.arange(k),sample_weight=w)),
                'multiclass_brier':float(np.average(np.sum((p-np.eye(k)[y])**2,axis=1),weights=w))}
            bundle.subgroup_analyses=analyses_for(lambda ix,j:class_metrics(y[ix],p[ix,j],chosen[ix],j,w[ix] if w is not None else None),ys=y,classes=classes)
            bundle.task_analysis.update(classes=classes,decision_rule='argmax over jointly normalized class probabilities')
        if task in ('regression','multiclass') and any(m!='baseline' for m in cfg['reporting']['methods']):
            if 'val' not in frames:rows=_unavailable(cfg['reporting']['methods'],'A separate calibration CSV is required')
            else:
                from cft.posthoc.evaluation import run_native_posthoc
                rows,adjusted,_=run_native_posthoc(cfg,task,predictions['val'],ys['val'],frames['val'][sensitive].to_numpy(),
                    p,y,test[sensitive].to_numpy(),weights.get('val'),w,
                    frames['val'][dataset['group_id']].to_numpy() if dataset.get('group_id') else None)
                bundle.task_analysis['interventions']=rows
    bundle.model_type=type(model).__name__ if model is not None else 'Supplied predictions'
    bundle.model_params={'estimator':repr(model)} if model is not None else {}
    bundle.include_sensitive_in_model=bool(set(predictors)&{c for a,_ in attributes for c in a.split('|')}) if predictors else None
    bundle.task_analysis.update(predictor_columns=predictors,method_status=[{'method':'baseline','status':'executed'}]+[
        {k:r[k] for k in ('method','status','reason') if k in r} for r in rows if r['method']!='baseline'])
    bundle.warnings.extend(f"{r['method']}: {r['status']}: {r.get('reason','')}" for r in rows if r['status']!='executed')
    bundle.group_counts={g:{'n':int(n)} for g,n in test[sensitive].value_counts().items()}
    if task in ('binary','survival'):
        bundle.group_counts={g:{k:values[k] for k in ('n','events','km_risk') if k in values} for g,values in bundle.subgroup_analyses[0].groups.items()}
    available={r['metric']:r for r in bundle.task_analysis.get('metric_availability',[]) if r['scope']=='overall'}
    def missing_reason(key):
        if available.get(key,{}).get('reason'):return available[key]['reason']
        if task=='binary':
            return {'auroc':'Both outcome classes are required for AUROC.','average_precision':'No positive evaluation outcomes were observed.',
                'recall':'No positive evaluation outcomes were observed.','tpr':'No positive evaluation outcomes were observed.',
                'specificity':'No negative evaluation outcomes were observed.','tnr':'No negative evaluation outcomes were observed.',
                'fpr':'No negative evaluation outcomes were observed.','precision':'No predicted positive decisions at the configured threshold.',
                'npv':'No predicted negative decisions at the configured threshold.'}.get(key,'The recorded calculation returned no estimable value.')
        if task=='multiclass' and key=='macro_ovr_auc':return 'All declared outcome classes must be present for macro one-versus-rest AUROC.'
        if task=='regression' and key=='r2':return 'R-squared requires at least two paired, nonconstant outcomes.'
        return 'The recorded calculation returned no estimable value.'
    bundle.overall_performance=[MetricEstimate(metric=k,value=v,n=available.get(k,{}).get('n_used',len(test)),split='evaluation',status='estimable' if v is not None else 'not_available',reason=missing_reason(k) if v is None else None) for k,v in overall.items()]
    bundle.disparity_estimates=[MetricEstimate(metric=k,value=v,group_attribute=a.attribute,n=len(test)) for a in bundle.subgroup_analyses if a.kind=='primary' for k,v in a.gaps.items() if v is not None]
    from cft.reporting.notes import add_note,record_data_warnings
    if dataset.get('sample_weight'):
        add_note(bundle,'method_use','sample_weights','performance','Point estimates use supplied sample weights; design-based uncertainty is not estimated.','cft.external_weighted_metrics')
    add_note(bundle,'method_use','external_inputs','performance','The supplied model or predictions were not fitted by this audit. Training and preprocessing history are user-supplied.','cft.external_audit')
    record_data_warnings(bundle,'cft.external_data_assessment')
    frameworks=framework or cfg['reporting'].get('frameworks',['tripod_ai'])
    for fw in frameworks:bundle.framework_evidence_maps[fw]=map_evidence_to_framework(bundle,fw)
    destination=Path(output_dir or cfg['reporting'].get('report',{}).get('output_dir','outputs/reports'))
    primary_framework=frameworks[0] if frameworks else 'tripod_ai'
    write_report_outputs(destination,bundle,render_html_report(bundle,framework_items=bundle.framework_evidence_maps.get(primary_framework,[]),framework_id=primary_framework))
    saved=pd.DataFrame({'evaluation_row':np.arange(len(test)),'observed':y})
    values=np.asarray(predictions['test'])
    if values.ndim==1:saved['prediction']=values
    else:
        for j in range(values.shape[1]):saved[f'prediction_{j}']=values[:,j]
    saved.to_csv(destination/'evaluation_predictions.csv',index=False)
    return bundle
