"""Explicit evidence availability; missing values never become successful zeros."""
from .evidence import MetricEstimate

CORE_METRICS = {
    'binary': ['auroc','average_precision','accuracy','recall','specificity','precision','npv','brier','ece'],
    'multiclass': ['accuracy','macro_f1','weighted_f1','log_loss','multiclass_brier','macro_ovr_auc'],
    'regression': ['mae','rmse','mean_residual','r2'],
    'survival': ['harrell_c','uno_c','td_auc','ipcw_brier','recall','specificity','precision','accuracy','mean_risk','km_risk','effective_n'],
}
GROUP_METRICS = {
    'binary':['tpr','fpr','tnr','precision','npv','accuracy','pos_rate','auroc','brier','ece'],
    'multiclass':['tpr','fpr','tnr','precision','accuracy','pos_rate','brier'],
    'regression':['mae','rmse','mean_residual','r2','mean_prediction','mean_outcome'],
    'survival':['tpr','fpr','tnr','precision','accuracy','pos_rate','brier'],
}
GAP_METRICS = {
    'regression':{'mae_gap':'mae','rmse_gap':'rmse','residual_gap':'mean_residual','worst_group_mae':'mae','mean_prediction_gap':'mean_prediction'},
    'classification':{'dp_gap':'pos_rate','eopp_gap':'tpr','specificity_gap':'tnr','precision_gap':'precision','eodds_gap':'tpr','worst_group_accuracy':'accuracy','group_ece_gap':'ece'},
}


def canonical_task(bundle):
    return {'classification':'binary','right_censored_survival':'survival'}.get(bundle.task_type,bundle.task_type)


def record(bundle,scope,metric,value,reason='',*,attribute=None,group=None,n=None,n_total=None,status=None):
    item={'scope':scope,'metric':metric,'status':status or ('available' if value is not None else 'not_available'),
          'reason':reason if value is None else '', 'n_used':n,'n_total':n_total if n_total is not None else bundle.n_test,
          'category':'method_use','source':'cft.metric_requirements_and_observed_support'}
    if attribute is not None:item['attribute']=attribute
    if group is not None:item['group']=str(group)
    records=bundle.task_analysis.setdefault('metric_availability',[])
    identity=lambda r:(r['scope'],r['metric'],r.get('attribute'),r.get('group'))
    records[:]=[r for r in records if identity(r)!=identity(item)];records.append(item)
    return item


def ensure_availability(bundle):
    """Add truthful source-absence reasons to older/native evidence, without inventing causes."""
    task=canonical_task(bundle);existing=bundle.task_analysis.get('metric_availability',[])
    identities={(r['scope'],r['metric'],r.get('attribute'),r.get('group')) for r in existing}
    seen={m.metric for m in bundle.overall_performance}
    aliases={'average_precision':'auprc','ece':'ece_10'} if task=='binary' else {}
    for name in CORE_METRICS.get(task,[]):
        if aliases.get(name) in seen:continue  # Native binary names retain their established result interface.
        if name not in seen:
            bundle.overall_performance.append(MetricEstimate(metric=name,value=None,n=0,status='not_available',
                reason='Not calculated by the recorded audit workflow.'))
    for metric in bundle.overall_performance:
        if ('overall',metric.metric,None,None) not in identities:
            record(bundle,'overall',metric.metric,metric.value,metric.reason or 'The source calculation did not return an estimable value.',n=metric.n)
    for a in bundle.subgroup_analyses:
        for group,values in a.groups.items():
            for metric in GROUP_METRICS.get(task,[]):
                if ('group',metric,a.attribute,group) in identities:continue
                value=values.get(metric)
                reason=values.get('metric_reasons',{}).get(metric,'Not calculated in the recorded subgroup evidence.')
                if value is None:
                    if metric=='tpr' and values.get('events')==0:reason='No observed positive outcomes in this group.'
                    if metric in ('precision',) and values.get('pos_rate')==0:reason='No predicted positive decisions in this group.'
                record(bundle,'group',metric,value,reason,attribute=a.attribute,group=group,n=values.get('metric_n_used',{}).get(metric,values.get('n_paired',values.get('n'))))
        recorded_gaps=set(a.gaps)
        for metric in GAP_METRICS['regression' if task=='regression' else 'classification']:
            a.gaps.setdefault(metric,None)
        for metric,value in a.gaps.items():
            if ('gap',metric,a.attribute,None) not in identities:
                reason='Not calculated in the recorded gap evidence; no estimate is inferred from absent results.'
                if metric in recorded_gaps and value is None:
                    source=GAP_METRICS['regression' if task=='regression' else 'classification'].get(metric)
                    eligible=[g for g,v in a.groups.items() if v.get('n',0)>=bundle.resolved_config.get('metrics',{}).get('min_group_n',30)]
                    if len(eligible)<(1 if metric.startswith('worst_group_') else 2):reason='Insufficient groups meet the configured minimum group size.'
                    elif source and any(a.groups[g].get(source) is None for g in eligible):reason=f'Underlying {source} estimates are unavailable for one or more eligible groups; see subgroup metric reasons.'
                    else:reason='The recorded calculation returned no estimate; further support details were not recorded.'
                record(bundle,'gap',metric,value,reason,attribute=a.attribute)
    return bundle.task_analysis.get('metric_availability',[])


def unavailable_summaries(bundle,*,attribute=None):
    """Compact visible reasons (including print), with complete records retained in JSON."""
    buckets={}
    for row in bundle.task_analysis.get('metric_availability',[]):
        if row['status']=='available' or (attribute is not None and row.get('attribute')!=attribute):continue
        if attribute is None and row['scope'] not in ('overall','section','horizon'):
            if row['scope']!='gap' or row.get('attribute') in {a.attribute for a in bundle.subgroup_analyses}:continue
        key=(row['scope'],row.get('reason') or 'Required evidence was not supplied.')
        item=buckets.setdefault(key,{'scope':row['scope'],'reason':key[1],'metrics':[],'groups':[]})
        metric=row['metric']+(' @ '+row['attribute'] if attribute is None and row.get('attribute') else '')
        if metric not in item['metrics']:item['metrics'].append(metric)
        if row.get('group') is not None and row['group'] not in item['groups']:item['groups'].append(row['group'])
    result=list(buckets.values())
    if attribute is not None:
        global_reasons={r['reason'] for r in unavailable_summaries(bundle)}
        for row in result:
            if row['reason'] in global_reasons:row['reason']='Same requirement as the unavailable-evidence table above.'
    return result


def descriptive_view(bundle):
    data=bundle.task_analysis.get('descriptive_audit')
    if not data:return None
    def number(v):return 'Unavailable' if v is None else f'{v:,.3f}'
    def summary(row):
        if 'class_counts' in row:
            return '; '.join(f'{c}: {n} ('+(f'{row["class_prevalence"][c]:.1%}' if row['class_prevalence'][c] is not None else 'prevalence unavailable')+')' for c,n in row['class_counts'].items()) or 'Observed class labels unavailable'
        if 'outcome_summary' in row:
            s=row['outcome_summary'];return f'Mean {number(s["mean"])}; median {number(s["median"])}; Q1–Q3 {number(s["q25"])}–{number(s["q75"])}'
        s=row['duration_summary'];return f'Events {row["events"]}; right-censored {row["right_censored"]}; event status missing {row["event_status_missing"]}; observed duration median {number(s["median"])}'
    result={'overall':data['overall'],'overall_summary':summary(data['overall']),'groups':[],
            'missingness':data['missingness'],'weighted':data.get('weighted_means_and_proportions',False),
            'quantile_method':data.get('quantile_method','')}
    for a in data['groups']:
        rows=[{'name':g,**row,'share_display':f'{row["share"]:.1%}','summary':summary(row)} for g,row in a['rows'].items()]
        result['groups'].append({'attribute':a['attribute'],'kind':a['kind'],'rows':rows})
    return result
