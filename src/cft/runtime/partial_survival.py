"""Censoring-aware partial audits; absent outcomes are never coded as negatives."""
import numpy as np
from sklearn.metrics import roc_auc_score
from .partial_inputs import numeric
from cft.reporting.availability import CORE_METRICS


class PartialSurvival:
    def __init__(self,cfg,frames,prediction):
        self.cfg,self.frames,self.prediction=cfg,frames,prediction
        data=cfg['dataset'];frame=frames['test']
        self.weighted=bool(data.get('sample_weight'))
        self.weights=numeric(frame,data['sample_weight']) if self.weighted else np.ones(len(frame))
        self.time=numeric(frame,data.get('duration'),positive=True)
        self.event=numeric(frame,data.get('event'),event=True)
        self.observed=np.isfinite(self.time)&np.isfinite(self.event)
        self.horizons=prediction.get('horizons',sorted(set(map(float,cfg.get('metrics',{}).get('horizons',[])))))
        self.primary=cfg.get('metrics',{}).get('primary_horizon',self.horizons[0] if len(self.horizons)==1 else None)
        if self.primary is not None and self.horizons and self.primary not in self.horizons:raise ValueError('primary_horizon must be in the declared horizon list')
        self.unit=data.get('time_unit');self.reference=None;self.reference_reason='No independent censoring-reference data were supplied.'
        self.libraries=None
        try:
            from cft.reporting.survival import _libraries
            self.libraries=_libraries()
        except ImportError:pass
        group=data.get('group_id')
        for f in frames.values():
            if group and f[group].duplicated().any():raise ValueError('Survival audits require one record per patient identifier')
        if 'train' in frames:
            reference=frames['train'];rt=numeric(reference,data.get('duration'),positive=True);re=numeric(reference,data.get('event'),event=True)
            if reference.empty:self.reference_reason='The censoring-reference file has no records; this reference was not fitted.'
            elif not (np.isfinite(rt)&np.isfinite(re)).all():self.reference_reason='Censoring-reference duration/event fields are incomplete; this reference was not fitted.'
            elif self.libraries:self.reference=self.libraries[7].from_arrays(re.astype(bool),rt)
        if not self.libraries:self.reference_reason='Optional survival dependencies are unavailable; install the survival extra.'

    def probability(self,horizon):
        p=self.prediction
        return p['values'][:,self.horizons.index(horizon)] if p['kind']=='survival_probability' and horizon in self.horizons else None

    def stats(self,mask,horizon=None):
        from cft.reporting.survival import horizon_weights,decision_metrics,km_risk
        p=self.prediction;h=self.primary if horizon is None else horizon
        risk=self.probability(h);rank=p['values'] if p['kind']=='risk_score' else risk
        horizon_mask=p['masks_by_horizon'][:,self.horizons.index(h)] if p.get('masks_by_horizon') is not None and h in self.horizons else p['mask']
        predicted=mask&horizon_mask;paired=predicted&self.observed;known=mask&self.observed
        values={k:None for k in CORE_METRICS['survival']+['tpr','fpr','tnr','pos_rate','brier']};reasons={};used={k:0 for k in values}
        if risk is not None and predicted.any():
            values['mean_risk']=float(np.average(risk[predicted],weights=self.weights[predicted]));values['pos_rate']=float(np.average(risk[predicted]>=self.cfg.get('threshold',{}).get('value',.5),weights=self.weights[predicted]))
            used['mean_risk']=used['pos_rate']=int(predicted.sum())
        if self.libraries and not self.weighted and rank is not None and paired.any():
            try:values['harrell_c']=float(self.libraries[3](self.event[paired].astype(bool),self.time[paired],rank[paired])[0]);used['harrell_c']=int(paired.sum())
            except ValueError as exc:reasons['harrell_c']=str(exc)
        if self.libraries and not self.weighted and self.unit and h is not None and known.any() and max(self.time[known])>h:
            values['km_risk']=km_risk(self.time[known],self.event[known].astype(bool),h);used['km_risk']=int(known.sum())
        elif h is not None and known.any() and max(self.time[known])<=h:reasons['km_risk']='Observed durations do not extend beyond this horizon; no KM tail is extrapolated.'
        if self.reference is not None and not self.weighted and self.unit and h is not None and rank is not None and paired.any():
            t=self.time[paired];e=self.event[paired].astype(bool);rr=rank[paired]
            try:
                case,control,w=horizon_weights(self.reference,t,e,h)
                eligible=case|control
                if len(np.unique(case[eligible]))==2:
                    values['td_auc']=float(roc_auc_score(case[eligible],rr[eligible],sample_weight=w[eligible]));used['td_auc']=int(eligible.sum())
                else:reasons['td_auc']='Both horizon cases and observed controls are required.'
                if risk is not None:
                    measured=decision_metrics(risk[paired],case,control,w,self.cfg.get('threshold',{}).get('value',.5))
                    for key in ['tpr','fpr','tnr','precision','accuracy']:
                        values[key]=measured[key];used[key]=int(case.sum() if key=='tpr' else control.sum() if key in ('fpr','tnr') else eligible.sum())
                    values.update(recall=measured['tpr'],specificity=measured['tnr'],ipcw_brier=measured['brier'],brier=measured['brier'],effective_n=measured['effective_n'])
                    used.update(recall=int(case.sum()),specificity=int(control.sum()),ipcw_brier=int(paired.sum()),brier=int(paired.sum()),effective_n=int(eligible.sum()))
                    if not case.any():reasons['tpr']=reasons['recall']='No observed horizon events among paired records.'
                    if not control.any():reasons['fpr']=reasons['tnr']=reasons['specificity']='No patients observed beyond the horizon among paired records.'
                    if measured['precision'] is None:reasons['precision']='No outcome-supported predicted positive decisions at this cutoff.'
            except ValueError as exc:
                for key in ('td_auc','recall','specificity','precision','accuracy','ipcw_brier','effective_n','tpr','fpr','tnr','brier'):reasons[key]='Insufficient censoring support: '+str(exc)
            try:
                structured=self.libraries[7].from_arrays(e,t)
                values['uno_c']=float(self.libraries[4](self.reference,structured,rr,tau=h)[0]);used['uno_c']=int(paired.sum())
            except ValueError as exc:reasons['uno_c']='Insufficient comparable/censoring support: '+str(exc)
        for key,value in values.items():
            if value is not None:continue
            if key in ('mean_risk','pos_rate') and risk is not None and not predicted.any():default=p.get('horizon_issues',{}).get(h,'No usable probabilities are available at this horizon.')
            elif key in ('mean_risk','pos_rate','ipcw_brier','brier','recall','specificity','precision','accuracy','effective_n','tpr','fpr','tnr') and risk is None:
                default='Horizon event probabilities are unavailable; rank scores are not probabilities.'
            elif key=='harrell_c' and rank is None:default='A risk ranking and observed duration/event pairs are required.'
            elif self.weighted and key not in ('mean_risk','pos_rate'):default='This survival estimator does not implement additional case/survey weights; weighted descriptive summaries remain available.'
            elif not self.libraries and key not in ('mean_risk','pos_rate'):default='Optional survival dependencies are unavailable; install the survival extra.'
            elif h is None and key!='harrell_c':default='A primary evaluation horizon was not supplied.'
            elif not self.unit and key!='harrell_c':default='Duration/horizon units were not declared.'
            elif key in ('td_auc','uno_c','recall','specificity','precision','accuracy','ipcw_brier','effective_n','tpr','fpr','tnr','brier') and self.reference is None:default=self.reference_reason
            elif not known.any():default='Observed duration/event pairs are unavailable.'
            elif not paired.any() and key!='km_risk':default='No rows have both survival outcomes and usable model predictions.'
            else:default='No supported estimate is available at the declared horizon.'
            reasons.setdefault(key,default)
        return values,reasons,used,{'n_observed':int(known.sum()),'n_predicted':int(predicted.sum()),'n_paired':int(paired.sum()),
            'events':int(np.sum(self.event[known]==1)) if h is None else int(np.sum((self.event[known]==1)&(self.time[known]<=h)))}

    def km_curves(self,labels):
        if not self.libraries or self.weighted:return {}
        curves={}
        for group in sorted(set(labels)):
            ix=(labels==group)&self.observed
            if not ix.any():continue
            km=self.libraries[1]().fit(self.time[ix],event_observed=self.event[ix].astype(bool))
            curves[group]={'time':km.survival_function_.index.tolist(),'survival':km.survival_function_.iloc[:,0].tolist()}
        return curves
