"""Versioned document validation, sparse merges and execution-role checks.

Missing evidence is recoverable by the report service. Invalid declarations
raise before model loading/fitting. Validation never invents missing labels.
"""
import copy
import json
import math
from importlib.resources import files
from pathlib import Path
import yaml
from jsonschema import Draft202012Validator

CONFIG_VERSION='1.0'


class ConfigurationError(ValueError):
    def __init__(self,issues):
        self.issues=issues
        super().__init__('Invalid configuration:\n'+'\n'.join(f"- {i['path']}: {i['message']}" for i in issues))


def issue(path,message,kind='invalid',code='contract'):
    return {'path':path,'message':message,'kind':kind,'code':code}


class UniqueSafeLoader(yaml.SafeLoader):
    pass


def _mapping(loader,node,deep=False):
    loader.flatten_mapping(node);out={}
    for key_node,value_node in node.value:
        key=loader.construct_object(key_node,deep=deep)
        try:duplicate=key in out
        except TypeError:raise ConfigurationError([issue('$','Mapping keys must be scalar.')])
        if duplicate:raise ConfigurationError([issue(str(key),'Duplicate YAML/JSON key; values must not silently overwrite each other.')])
        out[key]=loader.construct_object(value_node,deep=deep)
    return out


UniqueSafeLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG,_mapping)


def parse_config(text):
    try:raw=yaml.load(text,Loader=UniqueSafeLoader)
    except yaml.YAMLError as exc:raise ConfigurationError([issue('$','Invalid safe YAML/JSON: '+str(exc))]) from exc
    return validate_document(raw)


def read_config(path):
    return parse_config(Path(path).read_text(encoding='utf-8'))


def _json_values(value,path='$'):
    if isinstance(value,dict):
        result={}
        for key,item in value.items():
            name=str(key)
            if name in result:raise ConfigurationError([issue(path,'Mapping keys collide after JSON conversion.')])
            result[name]=_json_values(item,path+'.'+name)
        return result
    if isinstance(value,list):return [_json_values(v,f'{path}[{n}]') for n,v in enumerate(value)]
    if isinstance(value,float) and not math.isfinite(value):raise ConfigurationError([issue(path,'Numbers must be finite; NaN and infinity are not configuration values.')])
    if value is None or isinstance(value,(str,int,float,bool)):return value
    raise ConfigurationError([issue(path,'Use JSON-compatible values; quote dates and other text.')])


def validate_document(raw):
    """Return a sparse migrated copy; no model/data/report defaults are injected."""
    if not isinstance(raw,dict):raise ConfigurationError([issue('$','Configuration must be a mapping.')])
    cfg=copy.deepcopy(raw);version=cfg.get('schema_version')
    if isinstance(version,bool) or 'schema_version' in cfg and version is None or version not in (None,1,'1','1.0'):raise ConfigurationError([issue('schema_version',f'Unsupported configuration version {version!r}; supported: {CONFIG_VERSION} (or unversioned legacy).')])
    if 'input' in cfg:
        if 'inputs' in cfg:raise ConfigurationError([issue('inputs','Both input and inputs were supplied; keep only the canonical inputs section.')])
        cfg['inputs']=cfg.pop('input')
    cfg['schema_version']=CONFIG_VERSION
    schema=json.loads(files('cft.schemas').joinpath('config-v1.json').read_text(encoding='utf-8'))
    errors=sorted(Draft202012Validator(schema).iter_errors(_json_values(cfg)),key=lambda e:str(list(e.absolute_path)))
    if errors:raise ConfigurationError([issue('.'.join(map(str,e.absolute_path)) or '$',('Unknown task '+repr(e.instance)+'. '+e.message) if list(e.absolute_path)==['task','type'] else e.message,'invalid','schema') for e in errors])
    return cfg


def merge_config(base,fragment):
    """Omissions preserve; scalars/lists/null replace. Both inputs stay unchanged."""
    result=validate_document(base);fragment=validate_document(fragment)
    def merge(target,updates):
        for key,value in updates.items():
            if isinstance(value,dict) and isinstance(target.get(key),dict):merge(target[key],value)
            else:target[key]=copy.deepcopy(value)
    merge(result,fragment)
    return validate_document(result)


def validate_execution(cfg):
    from cft.tasks import task_type
    cfg=validate_document(cfg);data=cfg.get('dataset',{});inputs=cfg.get('inputs',{});mode=inputs.get('mode','train');task=task_type(cfg)
    bad=[];missing=[]
    def reject(path,text):bad.append(issue(path,text))
    if inputs and 'mode' not in inputs:reject('inputs.mode','Nonempty inputs require an explicit mode; no implicit training fallback is allowed.')
    if mode=='train' and set(inputs)-{'mode'}:reject('inputs','Training data roles belong under dataset; model/prediction bindings require their own mode.')
    if mode=='train' and not data.get('name') and not (data.get('csv') or data.get('train_csv')):reject('dataset.name','Select a dataset or supply a cohort CSV for a custom audit.')
    if mode in ('model','predictions','descriptive') and not (inputs.get('evaluation_csv') or mode=='descriptive' and (data.get('csv') or data.get('train_csv'))):reject('inputs.evaluation_csv','A cohort CSV is required to generate even a descriptive report.')
    if mode in ('model','predictions') and cfg.get('tuning',{}).get('enabled'):reject('tuning.enabled','External auditing must not train or tune the supplied model.')
    split=data.get('split')
    if mode=='train' and split and (abs(sum(split.values())-1)>1e-8 or split.get('train',0)<=0 or split.get('test',0)<=0):reject('dataset.split','Fractions must sum to one, with positive train and test fractions.')
    horizons=cfg.get('metrics',{}).get('horizons',[]);primary=cfg.get('metrics',{}).get('primary_horizon')
    if primary is not None and horizons and primary not in horizons:reject('metrics.primary_horizon','Must be in metrics.horizons.')
    roles=['event','duration'] if task=='survival' else ['label']
    targets={data.get(r) for r in roles if data.get(r)}
    if task=='survival' and data.get('event') and data.get('event')==data.get('duration'):reject('dataset.event','Event and duration must be different columns.')
    attrs=([data['sensitive_attr']] if data.get('sensitive_attr') else [])+data.get('extra_attributes',[])+cfg.get('metrics',{}).get('secondary_sensitive',[])
    for group in cfg.get('metrics',{}).get('intersectional',[]):attrs+=group.split('|') if isinstance(group,str) else group
    if targets&set(attrs):reject('dataset.sensitive_attr','Outcome/follow-up columns cannot define sensitive audit strata.')
    predictors=data.get('predictor_columns');feature_predictors=cfg.get('features',{}).get('predictor_columns')
    if mode in ('train','model'):
        if predictors is not None and feature_predictors is not None and predictors!=feature_predictors:reject('features.predictor_columns','Conflicts with dataset.predictor_columns; declare one consistent predictor list.')
        if targets&set(predictors or feature_predictors or []):reject('dataset.predictor_columns','Outcome/follow-up columns cannot be predictors.')
    if mode=='train' and 'task' in cfg and predictors is not None and cfg.get('features',{}).get('include_sensitive') and data.get('sensitive_attr') not in predictors:
        reject('features.include_sensitive','Conflicts with the explicit predictor list; include the sensitive field in that list or disable this flag.')
    if mode=='predictions':
        output=[bool(inputs.get(k)) for k in ('prediction_column','probability_columns','decision_column','survival_columns','risk_columns','risk_score_column')]
        if sum(output)>1:reject('inputs','Choose one prediction representation; conflicting output roles are not silently preferred.')
        if task!='survival' and any(inputs.get(k) for k in ('survival_columns','risk_columns','risk_score_column')):reject('inputs','Survival outputs cannot be used for a classification or regression task.')
        if task=='survival' and any(inputs.get(k) for k in ('prediction_column','probability_columns','decision_column')):reject('inputs','Declare survival/event-risk probability times or a risk-score column for survival.')
        if task=='regression' and any(inputs.get(k) for k in ('probability_columns','decision_column')):reject('inputs','Regression requires scalar numeric predictions.')
        for name in ('survival_columns','risk_columns'):
            if inputs.get(name):
                try:times=list(map(float,inputs[name]));valid=all(math.isfinite(t) and t>=0 for t in times) and len(set(times))==len(times)
                except (ValueError,TypeError):valid=False
                if not valid:reject('inputs.'+name,'Curve times must be finite, unique, nonnegative numbers.')
        classes=inputs.get('classes')
        def label(v):return str(int(v)) if isinstance(v,float) and v.is_integer() else str(v)
        if classes:
            names=list(map(label,classes))
            if len(set(names))!=len(names):reject('inputs.classes','Class labels collide after label normalization.')
            if task=='binary' and len(names)!=2 or task=='multiclass' and len(names)<3:reject('inputs.classes','Class domain does not match the task.')
            if inputs.get('probability_columns') and len(names)!=len(inputs['probability_columns']):reject('inputs.probability_columns','Column count must match class-label order.')
            if task=='binary' and inputs.get('positive_class') is not None and label(inputs['positive_class']) not in names:reject('inputs.positive_class','Must occur in the declared class domain.')
    if mode in ('model','predictions') and task in ('binary','survival') and cfg.get('threshold',{}).get('strategy','fixed')!='fixed':reject('threshold.strategy','External probability decisions require a fixed threshold; evaluation outcomes cannot select it.')
    for role in roles+['sensitive_attr']:
        if not data.get(role):missing.append(issue('dataset.'+role,'Not supplied; dependent evidence will be unavailable.','missing_evidence','missing_role'))
    if mode=='model' and not inputs.get('model_file'):missing.append(issue('inputs.model_file','No fitted model was supplied.','missing_evidence','missing_model'))
    if bad:raise ConfigurationError(bad)
    return missing
