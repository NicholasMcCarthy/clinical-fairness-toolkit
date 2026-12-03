"""Metrics with explicit per-metric support on incomplete audit tables."""
import numpy as np
from sklearn.metrics import f1_score,log_loss,roc_auc_score,average_precision_score
from .task_audit import regression_metrics


def mean(x,w):return float(np.average(x,weights=w)) if len(x) else None


def reliability(y,p,w):
    bins={'mean_pred':[],'obs_freq':[],'count':[]};error=0.;mass=0.
    for i in range(10):
        ix=(p>=i/10)&((p<(i+1)/10) if i<9 else (p<=1))
        if not ix.any():continue
        ww=w[ix];a,b=mean(p[ix],ww),mean(y[ix],ww)
        bins['mean_pred'].append(a);bins['obs_freq'].append(b);bins['count'].append(int(ix.sum()))
        error+=ww.sum()*abs(a-b);mass+=ww.sum()
    return {'bins':bins,'ece':float(error/mass) if mass else None}


def regression_stats(y,p,predmask,mask,w,pred_reason):
    observed=mask & np.isfinite(y);predicted=mask & predmask;paired=observed & predicted
    values={'mean_outcome':mean(y[observed],w[observed]),'mean_prediction':mean(p[predicted],w[predicted]) if p is not None else None}
    reason={k:'Observed outcomes are unavailable.' if k=='mean_outcome' else pred_reason for k,v in values.items() if v is None}
    used={'mean_outcome':int(observed.sum()),'mean_prediction':int(predicted.sum())}
    for key in ('mae','rmse','mean_residual','r2'):values[key]=None;used[key]=int(paired.sum())
    if paired.any():values.update(regression_metrics(y[paired],p[paired],w[paired]))
    # These two summaries refer to all available observations, not just pairs.
    values['mean_outcome']=mean(y[observed],w[observed]);values['mean_prediction']=mean(p[predicted],w[predicted]) if p is not None else None
    for key in ('mae','rmse','mean_residual','r2'):
        if values[key] is None:reason[key]=('R-squared requires at least two paired, nonconstant outcomes.' if paired.any() else 'No observed outcome/prediction pairs are available.'+(' '+pred_reason if not predicted.any() and pred_reason else '')).strip()
    return values,reason,used,{'n_observed':int(observed.sum()),'n_predicted':int(predicted.sum()),'n_paired':int(paired.sum())}


def classification_stats(y,observed,prediction,mask,w,*,task,threshold,positive,class_index=None):
    classes=prediction['classes'] or [];predicted=mask & prediction['mask'];paired=predicted & observed
    no_pairs='No observed outcome/prediction pairs are available.'+(' '+prediction['reason'] if not predicted.any() and prediction['reason'] else '')
    values={};reason={};used={};chosen=np.full(len(y),None,object);prob=None
    if prediction['kind']=='probabilities':
        raw=prediction['values']
        if task=='binary':
            index=classes.index(positive);prob=raw[:,index]
            chosen[predicted]=np.where(prob[predicted]>=threshold,positive,next(c for c in classes if c!=positive))
        else:chosen[predicted]=np.asarray(classes)[raw[predicted].argmax(axis=1)]
    elif prediction['kind']=='decisions':chosen=prediction['values']
    if task=='multiclass' and class_index is None:
        keys=['accuracy','macro_f1','weighted_f1','log_loss','multiclass_brier','macro_ovr_auc']
        values={k:None for k in keys};used={k:int(paired.sum()) for k in keys}
        if paired.any():
            codes={c:i for i,c in enumerate(classes)};yy=np.array([codes[v] for v in y[paired]])
            hh=np.array([codes[v] for v in chosen[paired]])
            values.update(accuracy=mean(yy==hh,w[paired]),
                macro_f1=float(f1_score(yy,hh,labels=np.arange(len(classes)),average='macro',sample_weight=w[paired],zero_division=0)),
                weighted_f1=float(f1_score(yy,hh,labels=np.arange(len(classes)),average='weighted',sample_weight=w[paired],zero_division=0)))
            if prediction['kind']=='probabilities':
                pp=prediction['values'][paired]
                values.update(log_loss=float(log_loss(yy,pp,labels=np.arange(len(classes)),sample_weight=w[paired])),
                    multiclass_brier=mean(np.sum((pp-np.eye(len(classes))[yy])**2,axis=1),w[paired]))
                if len(np.unique(yy))==len(classes):values['macro_ovr_auc']=float(roc_auc_score(yy,pp,labels=np.arange(len(classes)),multi_class='ovr',average='macro',sample_weight=w[paired]))
                else:reason['macro_ovr_auc']='At least one declared class is absent from paired evaluation outcomes.'
        for k,v in values.items():
            if v is None:reason.setdefault(k,'Observed outcomes and joint class probabilities are required.' if k in ('log_loss','multiclass_brier','macro_ovr_auc') else 'No rows have both an observed outcome and a class decision.')
        if not paired.any():reason={k:no_pairs for k,v in values.items() if v is None}
        return values,reason,used,{'n_observed':int((mask&observed).sum()),'n_predicted':int(predicted.sum()),'n_paired':int(paired.sum())}
    target=classes[class_index] if class_index is not None else positive
    if task=='multiclass' and prediction['kind']=='probabilities':prob=prediction['values'][:,class_index]
    selected=chosen==target;event=(y==target)&observed
    values['pos_rate']=mean(selected[predicted],w[predicted]);used['pos_rate']=int(predicted.sum())
    if not predicted.any():reason['pos_rate']=prediction['reason']
    for name,den,num in [('tpr',paired&event,paired&event&selected),('fpr',paired&~event,paired&~event&selected),
            ('tnr',paired&~event,paired&~event&~selected),('precision',paired&selected,paired&event&selected),
            ('npv',paired&~selected,paired&~event&~selected)]:
        values[name]=float(w[num].sum()/w[den].sum()) if den.any() else None;used[name]=int(den.sum())
        if values[name] is None:reason[name]=('Observed outcomes are unavailable for these model decisions.' if not paired.any() else {
            'tpr':'No observed positives among paired rows.','fpr':'No observed negatives among paired rows.',
            'tnr':'No observed negatives among paired rows.','precision':'No predicted positives among paired rows.',
            'npv':'No predicted negatives among paired rows.'}[name])
    values['accuracy']=mean((chosen==y)[paired],w[paired]);used['accuracy']=int(paired.sum())
    if values['accuracy'] is None:reason['accuracy']='No rows have both an observed outcome and a class decision.'
    values['brier']=mean((prob[paired]-event[paired].astype(float))**2,w[paired]) if prob is not None else None
    used['brier']=int(paired.sum())
    if values['brier'] is None:reason['brier']='Observed outcomes and outcome probabilities are required; decisions are not probabilities.'
    if task=='binary':
        values.update(recall=values['tpr'],specificity=values['tnr']);used.update(recall=used['tpr'],specificity=used['tnr'])
        reason.update(recall=reason.get('tpr',''),specificity=reason.get('tnr',''))
        for name in ('auroc','average_precision','ece'):values[name]=None;used[name]=int(paired.sum())
        if prob is not None and paired.any():
            yy=event[paired].astype(int);pp=prob[paired]
            if len(np.unique(yy))==2:values['auroc']=float(roc_auc_score(yy,pp,sample_weight=w[paired]))
            if yy.any():values['average_precision']=float(average_precision_score(yy,pp,sample_weight=w[paired]))
            values['ece']=reliability(yy,pp,w[paired])['ece']
        elif prediction.get('scores') is not None and paired.any():
            yy=event[paired].astype(int);score=prediction['scores'][paired]
            if len(np.unique(yy))==2:values['auroc']=float(roc_auc_score(yy,score,sample_weight=w[paired]))
            if yy.any():values['average_precision']=float(average_precision_score(yy,score,sample_weight=w[paired]))
        for name in ('auroc','average_precision','ece'):
            if values[name] is None:reason[name]=('Both observed outcome classes and a usable risk ranking are required.' if name=='auroc' else 'Observed positive outcomes and a usable risk ranking are required.' if name=='average_precision' else 'Observed outcomes and probabilities are required for calibration.')
    if not paired.any():
        for k,v in values.items():
            if v is None and k!='pos_rate':reason[k]=no_pairs
    return values,reason,used,{'n_observed':int((mask&observed).sum()),'n_predicted':int(predicted.sum()),'n_paired':int(paired.sum()),'events':int((mask&event).sum())}
