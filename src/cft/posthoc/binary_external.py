"""Strict clinical adapters for Fairlearn 0.13 and AIF360 0.6 postprocessing.

References: Fairlearn ThresholdOptimizer (Hardt et al., 2016), AIF360
EqOddsPostprocessing (Hardt et al.), CalibratedEqOddsPostprocessing
(Pleiss et al., 2017), RejectOptionClassification (Kamiran et al., 2012).
Unlike retained research wrappers, these never substitute baseline on failure.
Prediction datasets contain dummy labels: test outcomes cannot enter inference.
See docs/clinical-intervention-comparisons.md for official source links.
"""
import inspect
import warnings
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from .common import IncompatiblePostprocessor, check_groups

EXTERNAL_BINARY = ('fairlearn_dp', 'fairlearn_eopp', 'fairlearn_eodds',
                   'aif360_eodds_lp', 'aif360_calibrated_eodds', 'aif360_reject_option')
BINARY_COMPARISONS = ('thresh_eopp', 'thresh_dp', 'postproc_min_sensitivity',
                     'deferral_uncertainty') + EXTERNAL_BINARY + ('postproc_min_specificity','postproc_min_npv','postproc_min_ppv')


class FrozenScores(ClassifierMixin, BaseEstimator):
    """Expose frozen probabilities as an already fitted sklearn classifier."""
    def __init__(self):
        self.classes_ = np.array([0, 1])

    def fit(self, *args, **kwargs):
        raise RuntimeError('The frozen source classifier must not be refitted')

    def predict_proba(self, x):
        p = np.asarray(x, float).reshape(-1)
        return np.column_stack([1-p, p])


def apply_clinical_external(ctx):
    from cft.methods.strategy_types import MethodResult
    ds, name, params = ctx.ds, ctx.method, dict(ctx.method_params)
    a, at = ds.A_val.astype(str).to_numpy(), ds.A_test.astype(str).to_numpy()
    y = ds.y_val.to_numpy(dtype=int)
    check_groups(at, set(a))
    bad = [g for g in sorted(set(a)) if len(np.unique(y[a == g])) < 2]
    if bad:
        raise IncompatiblePostprocessor('Both validation outcomes are required in groups: '+', '.join(bad))
    pv, pt = np.asarray(ctx.p_val).copy(), np.asarray(ctx.p_test).copy()
    params['fit_partition'] = 'validation'
    params['test_labels_used_for_fitting_or_prediction'] = False
    if name.startswith('fairlearn_'):
        try:
            from fairlearn.postprocessing import ThresholdOptimizer
        except ImportError as exc:
            raise ImportError('Install the optional fairlearn extra') from exc
        constraint = {'fairlearn_dp':'demographic_parity', 'fairlearn_eopp':'true_positive_rate_parity',
                      'fairlearn_eodds':'equalized_odds'}[name]
        options = dict(estimator=FrozenScores(), constraints=constraint,
                       objective=params.get('objective', 'balanced_accuracy_score'),
                       grid_size=int(params.get('grid_size', 1000)), flip=bool(params.get('flip', False)),
                       prefit=True, predict_method='predict_proba')
        tol = params.get('tol')
        if constraint == 'equalized_odds' and tol is not None:
            raise IncompatiblePostprocessor('Fairlearn equalized odds requires tol: null')
        if 'tol' in inspect.signature(ThresholdOptimizer).parameters:
            options['tol'] = tol
        elif tol is not None:
            raise IncompatiblePostprocessor('Installed Fairlearn lacks the requested tolerance interface')
        obj = ThresholdOptimizer(**options).fit(pv[:, None], y, sensitive_features=a)
        hv = obj.predict(pv[:, None], sensitive_features=a, random_state=ctx.seed)
        ht = obj.predict(pt[:, None], sensitive_features=at, random_state=ctx.seed)
        params.update(constraint=constraint, objective=options['objective'], grid_size=options['grid_size'],
                      tol=tol, score_origin='unchanged base risk; optimized randomized decisions')
    else:
        try:
            from aif360.datasets import BinaryLabelDataset
            from aif360.algorithms.postprocessing import EqOddsPostprocessing, CalibratedEqOddsPostprocessing, RejectOptionClassification
        except ImportError as exc:
            raise ImportError('Install the optional aif360 extra') from exc
        known = sorted(set(a))
        if len(known) != 2:
            raise IncompatiblePostprocessor('These AIF360 methods require exactly two sensitive groups; no implicit group collapse')
        ref = str(params.get('reference_group', ''))
        if ref not in known:
            raise IncompatiblePostprocessor('Specify reference_group from the two validation groups; no implicit privilege assignment')
        mapping = {g:i for i,g in enumerate(known)}
        other = next(g for g in known if g != ref)
        group_args = dict(privileged_groups=[{ds.sensitive_name:mapping[ref]}],
                          unprivileged_groups=[{ds.sensitive_name:mapping[other]}])
        def data(labels, groups, scores):
            frame = pd.DataFrame({'label':labels, ds.sensitive_name:[mapping[g] for g in groups]})
            result = BinaryLabelDataset(df=frame, label_names=['label'],
                                       protected_attribute_names=[ds.sensitive_name], favorable_label=1, unfavorable_label=0)
            result.scores = np.asarray(scores, float).reshape(-1,1)
            return result
        actual = data(y, a, pv)
        val = data(ctx.yhat_val, a, pv)
        test = data(ctx.yhat_test, at, pt)
        if name == 'aif360_eodds_lp':
            obj = EqOddsPostprocessing(seed=ctx.seed, **group_args)
        elif name == 'aif360_calibrated_eodds':
            obj = CalibratedEqOddsPostprocessing(cost_constraint=params.get('cost_constraint','weighted'), seed=ctx.seed, **group_args)
        else:
            tol = float(params.get('tol', .05))
            obj = RejectOptionClassification(**group_args, metric_name='Statistical parity difference',
                metric_lb=-tol, metric_ub=tol, num_class_thresh=int(params.get('num_class_thresh',50)),
                num_ROC_margin=int(params.get('num_roc_margin',15)))
        # Preserve global NumPy state despite upstream AIF360 seed handling.
        state = np.random.get_state()
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always')
                obj.fit(actual, val)
                if name == 'aif360_calibrated_eodds':
                    rates = [float(obj.priv_mix_rate),float(obj.unpriv_mix_rate)]
                    if not np.isfinite(rates).all() or any(r < 0 or r > 1 for r in rates):
                        raise IncompatiblePostprocessor('AIF360 calibrated mixing rates are outside [0,1]; source calibration assumptions are unsupported')
                    params['fitted_mixture_rates_reference_comparison'] = rates
                    ov, ot = obj.predict(val, threshold=ctx.thr), obj.predict(test, threshold=ctx.thr)
                    pv, pt = ov.scores.ravel(), ot.scores.ravel()
                else:
                    ov, ot = obj.predict(val), obj.predict(test)
                hv, ht = ov.labels.ravel(), ot.labels.ravel()
                params['upstream_warnings'] = sorted(set(str(w.message) for w in caught))
        finally:
            np.random.set_state(state)
        params.update(reference_group=ref, comparison_group=other,
                      base_decision_threshold=float(ctx.thr),
                      group_role_note='Algorithmic reference/comparison roles; not a clinical privilege declaration',
                      score_origin='AIF360 adjusted score mixture' if name == 'aif360_calibrated_eodds' else 'unchanged base risk; adjusted decisions')
        if name == 'aif360_calibrated_eodds':
            params['assumption_note'] = 'Calibration-preservation theory assumes group-calibrated source scores; not established by this audit.'
    if not (np.isfinite(pv).all() and np.isfinite(pt).all()):
        raise ValueError('External postprocessor produced nonfinite scores')
    return MethodResult(pv, pt, np.asarray(hv,int), np.asarray(ht,int), None, None, None, None,
                        {'val':None,'test':None}, params)
