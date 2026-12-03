"""Empirical group-specific predictive-value/specificity floors for clinical audits.

Strict counterpart to methods/threshold_postproc.py metric-floor examples.
Maximise validation balanced accuracy subject to the requested floor and
denominator support; undefined/unattainable floors are never silently relaxed.
Sorted cumulative confusion counts evaluate every distinct score threshold.
"""
import numpy as np
from .common import IncompatiblePostprocessor, check_groups, vector, groups

FLOOR_METHODS = {'postproc_min_specificity':('min_tnr',.9),
                 'postproc_min_npv':('min_npv',.9), 'postproc_min_ppv':('min_ppv',.5)}


def fit_floor(scores, outcomes, labels, *, method, floor, minimum=5):
    p=vector(scores);y=np.asarray(outcomes);a=groups(labels,len(p))
    if y.shape!=p.shape or not np.isin(y,[0,1]).all() or np.any((p<0)|(p>1)):
        raise ValueError('Binary outcomes and probability scores must match')
    if method not in FLOOR_METHODS or not 0<=float(floor)<=1 or int(minimum)!=minimum or minimum<1:
        raise ValueError('Invalid floor method, target or minimum denominator')
    thresholds={};diagnostics={}
    for group in sorted(set(a)):
        ix=a==group;s=p[ix];v=y[ix].astype(int)
        positives=int(v.sum());negatives=len(v)-positives
        if not positives or not negatives:
            raise IncompatiblePostprocessor(f'{group}: both validation outcomes are required for balanced-accuracy optimisation')
        order=np.argsort(-s,kind='stable');s=s[order];v=v[order]
        ends=np.r_[np.flatnonzero(np.diff(s)!=0),len(s)-1]
        tp=np.r_[0,np.cumsum(v)[ends]];fp=np.r_[0,(np.arange(len(s))+1-np.cumsum(v))[ends]]
        fn=positives-tp;tn=negatives-fp
        cutoffs=np.r_[np.nextafter(s[0],np.inf),s[ends]]
        numerator,denominator=(tn,tn+fp) if method=='postproc_min_specificity' else ((tn,tn+fn) if method=='postproc_min_npv' else (tp,tp+fp))
        rate=np.divide(numerator,denominator,out=np.full(len(tp),np.nan),where=denominator>0)
        feasible=(denominator>=minimum)&np.isfinite(rate)&(rate>=floor-1e-12)
        if not feasible.any():
            supported=rate[denominator>=minimum]
            best=float(np.nanmax(supported)) if len(supported) else None
            raise IncompatiblePostprocessor(f'{group}: requested {floor:g} floor is infeasible with denominator >= {minimum}; best supported rate={best}')
        tpr=tp/positives;tnr=tn/negatives;balanced=(tpr+tnr)/2;accuracy=(tp+tn)/len(v)
        eligible=np.flatnonzero(feasible)
        chosen=eligible[np.lexsort((cutoffs[eligible],-accuracy[eligible],-tpr[eligible],-balanced[eligible]))[0]]
        thresholds[group]=float(cutoffs[chosen])
        diagnostics[group]={'threshold':thresholds[group],'achieved_validation_rate':float(rate[chosen]),
                            'denominator':int(denominator[chosen]),'balanced_accuracy':float(balanced[chosen])}
    return thresholds,diagnostics


def apply_clinical_floor(ctx):
    from cft.methods.strategy_types import MethodResult
    key,default=FLOOR_METHODS[ctx.method];params=dict(ctx.method_params)
    target=float(params.get(key,default));minimum=params.get('min_denominator',5)
    thresholds,diagnostics=fit_floor(ctx.p_val,ctx.ds.y_val,ctx.ds.A_val,
        method=ctx.method,floor=target,minimum=minimum)
    def predict(p,a):
        a=np.asarray(a).astype(str);check_groups(a,thresholds)
        return (np.asarray(p)>=np.array([thresholds[g] for g in a])).astype(int)
    hv=predict(ctx.p_val,ctx.ds.A_val);ht=predict(ctx.p_test,ctx.ds.A_test)
    params.update({key:target,'min_denominator':minimum,'fit_partition':'validation',
        'objective':'maximise balanced accuracy subject to empirical group floor',
        'fitted_groups':diagnostics,'score_origin':'unchanged base risk; group-specific decisions'})
    return MethodResult(ctx.p_val,ctx.p_test,hv,ht,None,None,None,None,{'val':None,'test':None},params)
