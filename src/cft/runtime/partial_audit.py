"""Standard descriptive and partial evidence reports for every clinical task."""
import copy
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd

from cft.reporting.evidence import EvidenceBundle,MetricEstimate,SubgroupAnalysis,_software_environment,map_evidence_to_framework
from cft.reporting.availability import CORE_METRICS,GROUP_METRICS,record,ensure_availability
from cft.reporting.notes import add_note,method_note,record_data_warnings
from cft.reporting.render import render_html_report,write_report_outputs
from cft.tasks import task_type,validate_methods
from .external_inputs import label
from .partial_inputs import predictions,numeric
from .partial_metrics import classification_stats,regression_stats,reliability


def _summary(values,w):
    valid=np.isfinite(values);v=values[valid]
    if not len(v):return {'observed_n':0,'missing_n':len(values),'mean':None,'median':None,'q25':None,'q75':None}
    # Quantiles are empirical record summaries, not survey-weighted quantiles.
    return {'observed_n':int(valid.sum()),'missing_n':int((~valid).sum()),'mean':float(np.average(v,weights=w[valid])),
            'median':float(np.median(v)),'q25':float(np.quantile(v,.25)),'q75':float(np.quantile(v,.75))}


def _gap_value(groups,used,reasons,name,source,minimum,*,descriptive=False):
    support='n_predicted' if name in ('dp_gap','prediction_w2_gap','mean_prediction_gap') else 'n_paired'
    eligible=[g for g in groups if descriptive or groups[g][support]>=minimum]
    required=1 if name in ('worst_group_mae','worst_group_accuracy') else 2
    if len(eligible)<required:
        why='No observed outcome/prediction pairs are available.' if support=='n_paired' and not any(g[support] for g in groups.values()) else f'Fewer than {required} groups meet the usable-record size threshold.'
        return None,why,0
    missing=[g for g in eligible if groups[g].get(source) is None]
    if missing:return None,'Underlying '+source+' is unavailable in '+', '.join(missing)+'. '+reasons[missing[0]].get(source,''),0
    values=[groups[g][source] for g in eligible]
    if name=='worst_group_mae':return max(values),'',sum(groups[g][support] for g in eligible)
    if name=='worst_group_accuracy':return min(values),'',sum(groups[g][support] for g in eligible)
    if name=='eodds_gap':
        if any(groups[g].get('fpr') is None for g in eligible):return None,'A group false-positive rate is undefined.',0
        fp=[groups[g]['fpr'] for g in eligible]
        return max(max(values)-min(values),max(fp)-min(fp)),'',sum(groups[g][support] for g in eligible)
    return max(values)-min(values),'',sum(groups[g][support] for g in eligible)


def generate_partial_report(cfg,frames,artifact,provenance,*,framework=None,output_dir=None):
    cfg=copy.deepcopy(cfg);task=task_type(cfg);data=cfg['dataset'];settings=cfg['inputs'];frame=frames['test'];n=len(frame)
    cfg.setdefault('seed',42);metrics=cfg.setdefault('metrics',{});reporting=cfg.setdefault('reporting',{});reporting['methods']=validate_methods(cfg)
    descriptive=settings['mode']=='descriptive';weight_column=data.get('sample_weight');w=np.ones(n)
    training_reason=settings.get('training_unavailable_reason')
    if weight_column:
        if weight_column not in frame:raise ValueError('Declared sample-weight column is absent')
        w=numeric(frame,weight_column)
        if not np.isfinite(w).all() or np.any(w<=0):raise ValueError('Sample weights must be finite and strictly positive')
    prediction=predictions(cfg,frame,artifact)
    if artifact is None and provenance.get('model',{}).get('reason'):prediction['reason']=provenance['model']['reason']
    stamp=datetime.now(timezone.utc).isoformat();target=data.get('event' if task=='survival' else 'label')
    uses_threshold=task=='binary' and prediction['kind']=='probabilities' or task=='survival' and prediction['kind']=='survival_probability'
    threshold=float(cfg.get('threshold',{}).get('value',.5)) if uses_threshold else .5
    if not np.isfinite(threshold) or not 0<=threshold<=1:raise ValueError('Probability threshold must be in [0,1]')
    if uses_threshold and cfg.get('threshold',{}).get('strategy','fixed')!='fixed':raise ValueError('External/partial audits require a fixed threshold; no evaluation-set threshold fitting is performed')
    bundle=EvidenceBundle(task_type={'binary':'classification','survival':'right_censored_survival'}.get(task,task),schema_version='1.3',
        run_id=hashlib.sha256(stamp.encode()).hexdigest()[:12],timestamp=stamp,seed=cfg['seed'],software=_software_environment(),
        resolved_config=cfg,config_hash=hashlib.sha256(json.dumps(cfg,sort_keys=True,default=str).encode()).hexdigest(),
        dataset_name=data.get('name') or Path(settings['evaluation_csv']).stem,label_name=target or '',sensitive_attribute=data.get('sensitive_attr') or '',
        n_test=n,n_train=0,n_val=len(frames.get('val',[])),prevalence_train=None,prevalence_val=None,prevalence_test=None,
        threshold_strategy='fixed' if uses_threshold else 'supplied class decisions' if prediction['kind']=='decisions' else 'not applicable',
        threshold_value=threshold if uses_threshold else None,
        model_type=type(prediction['model']).__name__ if prediction['model'] is not None else 'Supplied predictions' if prediction['mask'].any() else '',
        model_params={'estimator':repr(prediction['model'])} if prediction['model'] is not None else {},
        attestations=reporting.get('attestations',{}))
    for key,value in reporting.get('project',{}).items():
        field='project_name' if key=='name' else key
        if field in ('project_name','intended_use','intended_users','target_population','clinical_setting','prediction_horizon','decision_consequence'):setattr(bundle,field,value)
    bundle.task_analysis={'audit_status':'descriptive' if descriptive and not training_reason else 'partial','outcome_unit':data.get('outcome_unit','outcome units'),
        'audit_input_contract':{'mode':settings['mode'],'model_fit':'not performed','preprocessing_fit':'not performed'},
        'provenance':{'sha256':provenance['test']['sha256'],'inputs':provenance},'predictor_columns':prediction['predictors'],
        'method_status':[{'method':'baseline','status':'not_applicable' if descriptive else 'executed' if prediction['mask'].any() else 'not_available',
                          'reason':'Dataset-only audit; no model was evaluated.' if descriptive else prediction['reason']}],
        'metric_availability':[]}
    if training_reason:
        bundle.task_analysis['requested_workflow']='train'
        bundle.task_analysis['method_status'][0].update(status='not_available',reason=training_reason)
    attrs=[]
    if data.get('sensitive_attr'):attrs.append((data['sensitive_attr'],'primary'))
    attrs += [(a,'secondary') for a in metrics.get('secondary_sensitive',data.get('extra_attributes',[]))]
    attrs += [('|'.join(a) if isinstance(a,list) else a,'intersectional') for a in metrics.get('intersectional',[])]
    attrs=list(dict.fromkeys(attrs));available=[];missing_attrs=[]
    forbidden={data.get(k) for k in ('label','event','duration')}-{None}
    for attr,kind in attrs:
        if set(attr.split('|'))&forbidden:raise ValueError('Outcome/follow-up fields cannot define sensitive audit strata')
        absent=[c for c in attr.split('|') if c not in frame]
        if absent:missing_attrs.append({'attribute':attr,'reason':'Audit columns absent: '+', '.join(absent)})
        else:available.append((attr,kind,frame[attr.split('|')].apply(lambda col:col.map(lambda v:'Unknown' if pd.isna(v) else label(v))).agg('|'.join,axis=1).to_numpy()))
    if not data.get('sensitive_attr'):missing_attrs.append({'attribute':'primary','reason':'No sensitive attribute was declared.'})
    observed=np.zeros(n,bool);y=np.full(n,np.nan);classes=prediction['classes'] or []
    positive=label(1 if settings.get('positive_class') in (None,'') else settings['positive_class']);survival=None
    if task=='survival':
        from .partial_survival import PartialSurvival
        survival=PartialSurvival(cfg,frames,prediction);observed=survival.observed;y=survival.event
        scorer=lambda mask,class_index=None:survival.stats(mask)
    elif task=='regression':
        y=numeric(frame,target);observed=np.isfinite(y)
        scorer=lambda mask,class_index=None:regression_stats(y,prediction['values'],prediction['mask'],mask,w,prediction['reason'])
    else:
        y=np.array([label(v) if pd.notna(v) else None for v in frame[target]],object) if target in frame else np.full(n,None,object)
        observed=pd.notna(y);domain=sorted(set(y[observed]))
        if classes and not set(domain)<=set(classes):raise ValueError('Observed outcomes disagree with the declared/model class domain')
        if prediction['kind'] is not None and task=='binary' and positive not in classes:raise ValueError('Supply an explicit positive_class in the binary class domain')
        if not classes:classes=domain;prediction['classes']=classes
        if task=='binary' and len(domain)>2:raise ValueError('Binary outcome contains more than two observed classes')
        scorer=lambda mask,class_index=None:classification_stats(y,observed,prediction,mask,w,task=task,threshold=threshold,positive=positive,class_index=class_index)
    all_rows=np.ones(n,bool);overall,reasons,used,support=scorer(all_rows)
    bundle.task_analysis['coverage']={'rows':n,'observed_outcomes':int(observed.sum()),'predicted_rows':int(prediction['mask'].sum()),
        'paired_rows':int((observed&prediction['mask']).sum()),'missing_audit_attributes':missing_attrs}
    bundle.task_analysis['input_roles']=[{'role':role,'column':data.get(role),'present':bool(data.get(role) in frame),'missing_n':int(frame[data[role]].isna().sum()) if data.get(role) in frame else n}
        for role in (['duration','event','sensitive_attr'] if task=='survival' else ['label','sensitive_attr'])]
    bundle.task_analysis.update(classes=classes,positive_class=positive if task=='binary' and positive in classes else None,prediction_kind=prediction['kind'],ranking_source=prediction.get('score_source'))
    # Dataset facts are kept separate from predictive performance and fairness.
    missingness=[{'column':str(c),'missing_n':int(frame[c].isna().sum()),'observed_n':int(frame[c].notna().sum()),
                 'unique_n':int(frame[c].nunique(dropna=True))} for c in frame]
    def descriptive_stats(mask):
        row={'n':int(mask.sum()),'share':float(w[mask].sum()/w.sum()) if w.sum() else None,'outcomes_observed':int((mask&observed).sum()),
             'outcomes_missing':int((mask&~observed).sum()),'predictions_available':int((mask&prediction['mask']).sum())}
        if task in ('binary','multiclass'):
            row['class_counts']={c:int(np.sum(mask&observed&(y==c))) for c in classes}
            mass=w[mask&observed].sum();row['class_prevalence']={c:float(w[mask&observed&(y==c)].sum()/mass) if mass else None for c in classes}
        elif task=='regression':row['outcome_summary']=_summary(y[mask],w[mask])
        else:
            row.update(events=int(np.sum(mask&np.isfinite(y)&(y==1))),right_censored=int(np.sum(mask&np.isfinite(y)&(y==0))),
                event_status_missing=int(np.sum(mask&~np.isfinite(y))),duration_summary=_summary(survival.time[mask],w[mask]))
        return row
    desc={'overall':descriptive_stats(all_rows),'missingness':missingness,'groups':[],
          'target_role':target or 'Not supplied','quantile_method':'unweighted empirical record quantiles','weighted_means_and_proportions':bool(weight_column)}
    for attr,kind,labels in available:
        rows={g:descriptive_stats(labels==g) for g in sorted(set(labels))}
        desc['groups'].append({'attribute':attr,'kind':kind,'rows':rows})
        if kind=='primary':bundle.group_counts={g:{'n':r['n']} for g,r in rows.items()}
    bundle.task_analysis['descriptive_audit']=desc
    extras=['mean_prediction','mean_outcome'] if task=='regression' else ['pos_rate'] if task in ('binary','survival') else []
    for key in dict.fromkeys(CORE_METRICS[task]+extras):
        value=overall.get(key);reason=reasons.get(key,'No model was evaluated.' if descriptive else 'Required evidence is unavailable.')
        model_independent=key in ('mean_outcome','km_risk')
        status='available' if value is not None else 'not_applicable' if descriptive and not model_independent else 'not_available'
        if descriptive and value is None and not model_independent:reason='Dataset-only descriptive audit; no model was evaluated.'
        bundle.overall_performance.append(MetricEstimate(metric=key,value=value,n=used.get(key,0),split='dataset' if descriptive else 'evaluation',status='estimable' if value is not None else status,reason=reason if value is None else None))
        record(bundle,'overall',key,value,reason,n=used.get(key,0),status=status)
    minimum=int(metrics.get('min_group_n',30))
    gap_sources={'mae_gap':'mae','rmse_gap':'rmse','residual_gap':'mean_residual','worst_group_mae':'mae','mean_prediction_gap':'mean_prediction'} if task=='regression' else {'dp_gap':'pos_rate','eopp_gap':'tpr','specificity_gap':'tnr','precision_gap':'precision','eodds_gap':'tpr','worst_group_accuracy':'accuracy'}
    if not descriptive:
        for attr,kind,labels in available:
            for class_index in range(len(classes)) if task=='multiclass' else [None]:
                name=attr+(f' [class={classes[class_index]}]' if class_index is not None else '')
                groups={};group_reasons={};group_used={}
                for g in sorted(set(labels)):
                    ix=labels==g;v,r,u,counts=scorer(ix,class_index)
                    groups[g]={'n':int(ix.sum()),**counts,**v};group_reasons[g]=r;group_used[g]=u
                    if task=='binary' and positive not in classes:groups[g]['events']=None
                    for metric in GROUP_METRICS[task]:record(bundle,'group',metric,v.get(metric),r.get(metric,prediction['reason'] or 'Required evidence is unavailable.'),attribute=name,group=g,n=u.get(metric,0),n_total=int(ix.sum()))
                    if ix.sum()<minimum or any(0<counts[k]<minimum for k in ('n_observed','n_predicted')) or task in ('binary','multiclass','survival') and counts['n_observed']>0 and counts.get('events',0)<10:bundle.warnings.append(f'{name}, {g}: limited observed/predicted group or outcome support.')
                a=SubgroupAnalysis(attribute=name,kind=kind,groups=groups)
                for key,source in gap_sources.items():
                    val,why,nn=_gap_value(groups,group_used,group_reasons,key,source,minimum)
                    a.gaps[key]=val;record(bundle,'gap',key,val,why,attribute=name,n=nn)
                if any(0<g['n_paired']<minimum or 0<g['n_predicted']<minimum or g['n']<minimum for g in groups.values()):
                    a.small_group_warning=f'Usable-record support below {minimum} is excluded from size-filtered gaps. Outcome-dependent rates use paired records; selection rates use all usable predictions.'
                    if reporting.get('report',{}).get('small_group_gaps')=='include_with_warning':
                        for key,source in gap_sources.items():
                            val,why,_=_gap_value(groups,group_used,group_reasons,key,source,minimum,descriptive=True)
                            a.descriptive_gaps[key]=val;a.descriptive_gap_warnings[key]='Small groups included; descriptive estimate. '+why
                bundle.subgroup_analyses.append(a)
    for a in missing_attrs:
        for metric in gap_sources:record(bundle,'gap',metric,None,a['reason'],attribute=a['attribute'],n=0)
    if not available:record(bundle,'section','subgroup_performance',None,'No declared audit stratification is available.',n=0)
    elif descriptive:record(bundle,'section','subgroup_performance',None,'Dataset-only audit: group outcome distributions are descriptive, not model performance.',n=0,status='not_applicable')
    if not descriptive and not bundle.subgroup_analyses and available:record(bundle,'section','subgroup_performance',None,'Class definitions are unavailable; class-specific subgroup metrics cannot be assigned.',n=0)
    if task=='regression':
        paired=observed&prediction['mask']
        if paired.any():bundle.task_analysis['prediction_plot']={'observed':y[paired].tolist(),'predicted':prediction['values'][paired].tolist(),'weights':w[paired].tolist() if weight_column else None}
    elif task=='binary' and prediction['kind']=='probabilities':
        paired=observed&prediction['mask'];prob=prediction['values'][:,classes.index(positive)]
        if paired.any():
            bundle.calibration_analysis={'overall':reliability((y[paired]==positive).astype(int),prob[paired],w[paired]),'per_group':{},'estimator':{'method':'weighted_empirical_frequency' if weight_column else 'empirical_frequency'}}
    elif task=='survival':
        bundle.survival_analysis={'primary_horizon':survival.primary,'time_unit':survival.unit or 'units not declared','horizon_rows':[],
            'km_curves':survival.km_curves(available[0][2] if available else np.full(n,'All records')),
            'cohort_rows':[{'label':'Observed duration/event pairs','value':int(observed.sum())},{'label':'Incomplete duration/event pairs','value':int((~observed).sum())}]}
        if bundle.survival_analysis['km_curves']:
            add_note(bundle,'method_use','descriptive_km','data','Kaplan–Meier estimates assume independent censoring within the displayed cohort/strata.','cft.partial_survival.kaplan_meier')
        for h in survival.horizons:
            values,rr,uu,_=survival.stats(all_rows,h)
            bundle.survival_analysis['horizon_rows'].append({'horizon':h,'auc':values.get('td_auc'),'brier':values.get('ipcw_brier'),'mean_risk':values.get('mean_risk'),'km_risk':values.get('km_risk'),'early_censored':int(np.sum(observed&(y==0)&(survival.time<=h)))})
            for key in ['td_auc','ipcw_brier','mean_risk','km_risk']:record(bundle,'horizon',key,values.get(key),rr.get(key,''),attribute=str(h),n=uu.get(key,0))
        if prediction['kind']=='survival_probability' and survival.primary is not None and survival.libraries and survival.unit and not survival.weighted:
            pair=observed&prediction['mask'];risk=survival.probability(survival.primary)
            if pair.any():
                from cft.reporting.survival import calibration_bins
                bins,_=calibration_bins(survival.time[pair],y[pair].astype(bool),risk[pair],survival.primary)
                bundle.calibration_analysis={'overall':{'bins':bins},'per_group':{},'observed_label':'KM event probability',
                    'estimator':{'method':'kaplan_meier','horizon':survival.primary,'time_unit':survival.unit,'binning':'risk quantile'}}
                method_note(bundle,'km_assumption')
        add_note(bundle,'method_use','censoring','data','Event=0 denotes right censoring. Duration summaries describe observed records, not reverse-KM median follow-up.','cft.partial_survival_contract')
    if not bundle.calibration_analysis.get('overall',{}).get('bins',{}).get('mean_pred'):
        record(bundle,'section','probability_calibration' if task=='regression' else 'calibration',None,
            'Probability calibration is not applicable to scalar regression expectations.' if task=='regression' else 'Observed outcomes and supported outcome probabilities/calibration-bin support are required.',
            n=0,status='not_applicable' if task=='regression' or descriptive else 'not_available')
    record(bundle,'section','clinical_utility',None,'Dataset-only audit; no model utility was assessed.' if descriptive else 'Clinical utility was not estimated; a justified decision/harm model and suitable outcome support are required.',n=0,status='not_applicable' if descriptive else 'not_available')
    for method in reporting['methods']:
        if method!='baseline':bundle.task_analysis['method_status'].append({'method':method,'status':'incompatible','reason':'The partial/descriptive audit does not execute interventions; complete the evaluation/calibration input contract.'})
    bundle.include_sensitive_in_model=bool(set(prediction['predictors'])&{c for a,_,_ in available for c in a.split('|')}) if prediction['predictors'] else None
    bundle.disparity_estimates=[MetricEstimate(metric=k,value=v,group_attribute=a.attribute,n=n) for a in bundle.subgroup_analyses if a.kind=='primary' for k,v in a.gaps.items() if v is not None]
    if (observed&prediction['mask']).sum()<n and prediction['mask'].any():add_note(bundle,'data_warning','paired_coverage','performance',f'Outcome-dependent metrics use available outcome/prediction pairs ({int((observed&prediction["mask"]).sum())}/{n} records). Selection/distribution summaries use all usable predictions; missingness may bias comparisons.','cft.partial_audit_coverage',severity='warning')
    if weight_column:add_note(bundle,'method_use','weights','data','Means and proportions use supplied weights. Displayed quantiles are unweighted record summaries; survey-design uncertainty is not estimated.','cft.partial_weighted_summaries')
    record_data_warnings(bundle,'cft.partial_data_assessment');ensure_availability(bundle)
    frameworks=framework or reporting.get('frameworks',[] if descriptive else ['tripod_ai'])
    for fw in frameworks:bundle.framework_evidence_maps[fw]=map_evidence_to_framework(bundle,fw)
    destination=output_dir or reporting.get('report',{}).get('output_dir','outputs/reports')
    primary_framework=frameworks[0] if frameworks else 'tripod_ai'
    write_report_outputs(destination,bundle,render_html_report(bundle,framework_items=bundle.framework_evidence_maps.get(primary_framework,[]),framework_id=primary_framework))
    return bundle
