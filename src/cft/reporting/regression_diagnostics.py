"""Paired-output regression diagnostics, independent of model and dataset identity."""
import numpy as np


def paired_arrays(values):
    y=np.asarray(values['observed'],float);p=np.asarray(values['predicted'],float)
    if y.ndim!=1 or p.shape!=y.shape or not np.isfinite(y).all() or not np.isfinite(p).all():
        raise ValueError('Regression diagnostics require matched, finite observed/predicted vectors')
    supplied=values.get('weights')
    w=np.ones(len(y)) if supplied is None else np.asarray(supplied,float)
    if w.shape!=y.shape or not np.isfinite(w).all() or np.any(w<=0):
        raise ValueError('Regression diagnostic weights must be finite, positive and match observations')
    return y,p,w


def binned_outcomes(values,bins=10):
    """Prediction-quantile bins retain ties; all paired observations contribute."""
    y,p,w=paired_arrays(values)
    if not len(y):return []
    edges=np.unique(np.quantile(p,np.linspace(0,1,min(bins,len(y))+1)))
    membership=np.searchsorted(edges[1:-1],p,side='right')
    rows=[]
    for label in np.unique(membership):
        mask=membership==label;weights=w[mask]
        rows.append({'n':int(mask.sum()),'weight_sum':float(weights.sum()),
                     'mean_prediction':float(np.average(p[mask],weights=weights)),
                     'mean_outcome':float(np.average(y[mask],weights=weights))})
    return rows
