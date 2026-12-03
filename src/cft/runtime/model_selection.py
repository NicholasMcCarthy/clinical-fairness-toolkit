"""One prespecified inner holdout search, confined to the outer training data.

No validation/test inputs are accepted. Preprocessing fits inner training only;
the caller refits the selected model and preprocessing on full outer training.
Grouped units and supplied person weights follow the dataset's audit contract.
"""
import copy
import hashlib
import json
import warnings
import numpy as np
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.metrics import roc_auc_score, f1_score, mean_absolute_error, mean_squared_error
from cft.utils.features import build_preprocessor, transform


def candidates(name,base):
    variants={'logreg':[{'C':.1},{'C':10.}], 'ridge':[{'alpha':.1},{'alpha':10.}],
        'hgb':[{'max_leaf_nodes':7,'l2_regularization':10.,'learning_rate':.05},
               {'max_leaf_nodes':31,'l2_regularization':.1,'learning_rate':.1}],
        'hgb_regressor':[{'max_leaf_nodes':7,'l2_regularization':10.,'learning_rate':.05},
                        {'max_leaf_nodes':31,'l2_regularization':.1,'learning_rate':.1}],
        'tweedie':[{'alpha':.01},{'alpha':1.}],
        'coxph':[{'penalizer':.01},{'penalizer':1.}],
        'survival_forest':[{'min_samples_leaf':5,'min_samples_split':10},
                           {'min_samples_leaf':30,'min_samples_split':40}]}
    result=[]
    for params in [dict(base)]+[{**base,**v} for v in variants[name]]:
        if params not in result:result.append(params)
    return result


def make_estimator(task,name,params,seed):
    if task=='survival':
        if name=='coxph':
            from lifelines import CoxPHFitter
            return CoxPHFitter(**params)
        from cft.reporting.survival import _SurvivalForest
        return _SurvivalForest(seed,params)
    from sklearn.linear_model import LogisticRegression,Ridge,TweedieRegressor
    from sklearn.ensemble import HistGradientBoostingClassifier,HistGradientBoostingRegressor
    if name=='logreg':return LogisticRegression(**{**{'max_iter':1000,'solver':'lbfgs'},**params,'random_state':seed})
    if name=='ridge':return Ridge(**{**params,'random_state':seed})
    # Direct compound Poisson-Gamma strategy, adapted from sklearn's example:
    # https://scikit-learn.org/1.4/auto_examples/linear_model/plot_tweedie_regression_insurance_claims.html
    # Here sample weights are supplied by the task contract, not assumed exposure.
    if name=='tweedie':return TweedieRegressor(**{**{'power':1.5,'alpha':.1,'solver':'newton-cholesky','max_iter':300},**params})
    cls=HistGradientBoostingRegressor if name=='hgb_regressor' else HistGradientBoostingClassifier
    return cls(**{**params,'random_state':seed})


def fitting_weights(cfg,weights):
    """Optional scale-invariant fitting weights; evaluation retains original weights."""
    policy=cfg.get('model',{}).get('fit_weight_normalization','none')
    if policy not in ('none','mean_one'):raise ValueError('fit_weight_normalization must be none or mean_one')
    if weights is None:return None
    weights=np.asarray(weights,float)
    if not np.isfinite(weights).all() or np.any(weights<=0):raise ValueError('Fitting weights must be finite and positive')
    return weights/weights.mean() if policy=='mean_one' else weights


def validate_regression_estimand(cfg,params):
    if cfg.get('task',{}).get('regression_estimand')=='mean' and params.get('loss') in ('absolute_error','quantile'):
        raise ValueError('Mean regression cannot use median/quantile loss; keep the prediction target fixed')


def search_model(cfg,task,x,y,*,groups=None,weights=None,event=None):
    """Return full selected parameter dictionary and auditable selection evidence."""
    settings=cfg.get('tuning',{});seed=int(cfg['seed']);name=cfg['model']['name']
    if not settings.get('enabled'):return dict(cfg['model'].get('params',{})),{}
    if int(settings.get('rounds',1))!=1:raise ValueError('This illustrative search supports exactly one round')
    fraction=float(settings.get('selection_fraction',.2))
    if not 0<fraction<.5:raise ValueError('selection_fraction must be between zero and 0.5')
    y=np.asarray(y);n=len(y)
    if len(x)!=n or n<10:raise ValueError('Insufficient or mismatched outer-training observations')
    w=None if weights is None else np.asarray(weights,float)
    if w is not None and (w.shape!=(n,) or not np.isfinite(w).all() or np.any(w<=0)):
        raise ValueError('Training weights must be finite, positive and match observations')
    if groups is not None:
        groups=np.asarray(groups).astype(str)
        if groups.shape!=(n,):raise ValueError('Grouping must match outer training rows')
        fit,select=next(GroupShuffleSplit(n_splits=1,test_size=fraction,random_state=seed).split(x,groups=groups))
        assert not set(groups[fit]) & set(groups[select])
        splitting='grouped inner holdout'
    else:
        strata=np.asarray(event) if task=='survival' else (y if task in ('binary','multiclass') else None)
        fit,select=train_test_split(np.arange(n),test_size=fraction,random_state=seed,stratify=strata)
        splitting='stratified inner holdout' if strata is not None else 'inner holdout'
    if task in ('binary','multiclass') and set(y[fit])!=set(y):
        raise ValueError('Inner training does not contain all target classes; no row-wise grouping fallback')
    preprocessing=build_preprocessor(x.iloc[fit]);xf=preprocessing.transformer.fit_transform(x.iloc[fit]);xs=transform(preprocessing,x.iloc[select])
    configs=copy.deepcopy(settings.get('candidates')) if settings.get('candidates') is not None else candidates(name,cfg['model'].get('params',{}))
    if not isinstance(configs,list) or not 1<=len(configs)<=16:raise ValueError('Supply 1–16 complete candidate parameter dictionaries')
    records=[];best=None;best_score=-np.inf
    regression_scoring=settings.get('scoring','mae')
    if task=='regression' and regression_scoring not in ('mae','rmse'):raise ValueError('Regression tuning scoring must be mae or rmse')
    objective={'binary':'AUROC','multiclass':'macro F1','regression':regression_scoring.upper(),'survival':'Harrell C-index'}[task]
    for i,params in enumerate(configs):
        row={'candidate':i,'params':params,'status':'executed'}
        try:
            if not isinstance(params,dict) or any(k in params for k in ('random_state','seed','n_jobs')):
                raise ValueError('Candidate dictionaries cannot tune seeds or worker counts')
            if task=='regression':validate_regression_estimand(cfg,params)
            model=make_estimator(task,name,params,seed)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always')
                if task=='survival':
                    import pandas as pd
                    from sksurv.metrics import concordance_index_censored
                    frame=pd.DataFrame(xf,columns=[f'x{j}' for j in range(xf.shape[1])]);frame['duration']=y[fit];frame['event']=np.asarray(event)[fit]
                    model.fit(frame,duration_col='duration',event_col='event')
                    risk=model.predict_log_partial_hazard(pd.DataFrame(xs,columns=frame.columns[:-2])).to_numpy()
                    score=float(concordance_index_censored(np.asarray(event,bool)[select],y[select],risk)[0])
                else:
                    model.fit(xf,y[fit],sample_weight=fitting_weights(cfg,None if w is None else w[fit]))
                    ws=None if w is None else w[select]
                    if task=='binary':score=float(roc_auc_score(y[select],model.predict_proba(xs)[:,1],sample_weight=ws))
                    elif task=='multiclass':score=float(f1_score(y[select],model.predict(xs),labels=np.unique(y),average='macro',sample_weight=ws,zero_division=0))
                    else:
                        predicted=model.predict(xs)
                        score=float(mean_absolute_error(y[select],predicted,sample_weight=ws) if regression_scoring=='mae'
                                    else mean_squared_error(y[select],predicted,sample_weight=ws)**.5)
                row['warnings']=sorted(set(str(c.message) for c in caught))
            if not np.isfinite(score):raise ValueError('Nonfinite inner selection score')
            row['score']=score;utility=-score if task=='regression' else score
            if utility>best_score:best=i;best_score=utility
        except Exception as exc:
            row.update(status='failed',reason=f'{type(exc).__name__}: {exc}',score=None)
        records.append(row)
    if best is None:raise RuntimeError('All hyperparameter candidates failed: '+json.dumps(records))
    result={'status':'executed','recorded_by':'cft.runtime.model_selection','rounds':1,'objective':objective,'direction':'minimise' if task=='regression' else 'maximise',
        'selection_scope':'outer training only','split_method':splitting,'seed':seed,'outer_train_n':n,
        'inner_fit_n':len(fit),'inner_selection_n':len(select),'weighted':w is not None,
        'candidate_results':records,'selected_candidate':best,'selected_params':copy.deepcopy(configs[best]),
        'requested_params':copy.deepcopy(cfg['model'].get('params',{})), 'candidates':configs,
        'inner_fit_indices':fit.tolist(),'inner_selection_indices':select.tolist(),
        'grouped':groups is not None,'validation_used_for_selection':False,'test_used_for_selection':False}
    if groups is not None:
        result['group_ids_sha256']=hashlib.sha256(json.dumps(groups.tolist()).encode()).hexdigest()
    return copy.deepcopy(configs[best]),result


def attach_selection(bundle,result):
    if not result:return
    from cft.reporting.notes import add_note
    bundle.model_selection=copy.deepcopy(result)
    bundle.resolved_config['model']['params']=copy.deepcopy(result['selected_params'])
    bundle.resolved_config.setdefault('tuning',{})['candidates']=copy.deepcopy(result['candidates'])
    bundle.config_hash=hashlib.sha256(json.dumps(bundle.resolved_config,sort_keys=True).encode()).hexdigest()[:16]
    add_note(bundle,'method_use','model_selection','model','Model parameter search','executed_inner_training_search',
        details={'Search':result['split_method'],'Objective':result['objective'],'Candidate settings':len(result['candidate_results']),
                 'Inner fit / selection N':f"{result['inner_fit_n']} / {result['inner_selection_n']}",
                 'Selected parameters':result['selected_params'],'Selected inner score':result['candidate_results'][result['selected_candidate']]['score'],
                 'Final refit':'full outer training partition','Validation/test used for selection':'No'})
    for row in result['candidate_results']:
        if row['status']!='executed':
            add_note(bundle,'method_use',f"model_search.{row['candidate']}",'limitations',
                f"Tuning candidate {row['candidate']} failed: {row['reason']}",'candidate_fit',severity='warning')
