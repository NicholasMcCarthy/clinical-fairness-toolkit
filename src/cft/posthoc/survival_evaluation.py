"""Fit on validation duration/event data, evaluate on untouched survival records."""
import numpy as np
from .catalog import POSTHOC
from .common import IncompatiblePostprocessor
from .evaluation import reference_metadata
from .survival import SurvivalMulticalibration, ConformalSurvivalDistribution, validate_curves


def run_survival_posthoc(cfg, parts, risk_by_split, horizons, primary, reference, threshold, curve_provider):
    from cft.reporting.survival import horizon_weights, decision_metrics, calibration_bins, _gap
    methods = cfg.get("reporting", {}).get("methods", ["baseline"])
    if not any(m != "baseline" for m in methods):
        return [], {}, {}
    sensitive = cfg['dataset']['sensitive_attr']
    val, test, train = parts['val'], parts['test'], parts['train']
    a = test[sensitive].to_numpy(); val_a = val[sensitive].to_numpy()
    time, event = test.duration.to_numpy(), test.event.to_numpy()
    case, control, weight = horizon_weights(reference, time, event, primary)
    minimum = cfg.get('metrics', {}).get('min_group_n', 30)
    states, predictions, objects = [], {}, {}
    def score(risk):
        validate_curves(1-risk, horizons)
        p = risk[:, horizons.index(primary)]
        metrics = decision_metrics(p, case, control, weight, threshold)
        metrics['ipcw_brier'] = metrics['brier']
        results = {}
        for g in sorted(set(a)):
            ix = a == g
            values = decision_metrics(p[ix], case[ix], control[ix], weight[ix], threshold)
            results[str(g)] = {'n':int(ix.sum()), 'events':int(case[ix].sum()), **values,
                              'ece':calibration_bins(time[ix], event[ix], p[ix], primary)[1]}
        eligible = [v for v in results.values() if v['n'] >= minimum]
        for key, field in [('dp_gap','pos_rate'), ('eopp_gap','tpr'), ('group_calibration_gap','ece')]:
            metrics[key] = _gap([g.get(field) for g in eligible])
        return metrics, results
    for name in methods:
        spec = POSTHOC.get(name, {'label':'Baseline', 'objective':'Unadjusted fitted model', 'reference':None})
        params = dict(cfg.get('posthoc', {}).get(name, {}))
        row = {'method':name, 'label':spec['label'], 'objective':spec['objective'], 'status':'executed',
               'fit_partition':'none' if name == 'baseline' else 'validation', 'calibration_n':len(val),
               'params':params, 'needs_group':name == 'survival_multicalibration'}
        if spec['reference']:
            row['reference'] = reference_metadata(spec['reference'])
        try:
            risk = risk_by_split['test'].copy(); obj = None
            if name == 'survival_multicalibration':
                censor_fields = params.pop('censoring_strata', [])
                if isinstance(censor_fields, str): censor_fields = [censor_fields]
                strata = val[censor_fields].astype(str).agg('|'.join, axis=1).to_numpy() if censor_fields else None
                obj = SurvivalMulticalibration(**params).fit(risk_by_split['val'], val.duration.to_numpy(),
                    val.event.to_numpy(), val_a, horizons, strata)
                risk = obj.transform(risk, a)
                row['fitting_diagnostics'] = {'mean_pseudo_residual_after_repair':obj.calibration_mean_error,
                    'max_auditor_error_after_repair':obj.max_calibration_error_after_repair,
                    'iterations_by_horizon':[len(s) for s in obj.steps], 'curve_repair':obj.repair_note,
                    'censoring_strata':censor_fields or ['pooled independent censoring assumed']}
                if max(obj.max_calibration_error_after_repair) > obj.tolerance:
                    row['warnings'] = ['The finite calibration target was not met after the iteration limit/curve repair; inspect fitting diagnostics.']
            elif name == 'survival_csd':
                grid = np.unique(np.r_[0., horizons, np.quantile(train.duration, np.linspace(0,1,min(256,len(train))))])
                val_s = curve_provider('val', grid)
                test_s = curve_provider('test', grid)
                obj = ConformalSurvivalDistribution(**{'seed':cfg['seed'], **params}).fit(val_s, grid,
                    val.duration.to_numpy(), val.event.to_numpy(), train.duration.to_numpy(), train.event.to_numpy())
                risk = 1-obj.transform(test_s, grid, horizons)
                row['fitting_diagnostics'] = {'linear_tail_uses':obj.tail_uses, 'quantile_crossing_fraction_before_repair':obj.crossing_fraction,
                    'calibration_patients':obj.calibration_n, 'simulation_draws_per_patient':obj.n_samples,
                    'note':'Calibration aid, not a group-parity guarantee. Explicit linear-tail modelling and quantile rearrangement can change discrimination.'}
            elif name == 'survival_equisurv':
                if not params.get('curves_npz'):
                    raise IncompatiblePostprocessor(POSTHOC[name]['native_incompatible'])
                from .equisurv_adapter import external_equisurv
                observed, risk, diagnostics = external_equisurv(params, cfg, parts, horizons)
                source_metrics, source_groups = score(observed)
                states.append({'method':'survival_equisurv_source', 'label':'EquiSurv source model (observed sensitive input)',
                    'role':'source_baseline', 'objective':'Paired unmodified external source model', 'status':'executed',
                    'fit_partition':'source model: training only (attested)', 'calibration_n':0, 'params':params,
                    'needs_group':True, 'metrics':source_metrics, 'groups':source_groups,
                    'reference':row.get('reference'), 'fitting_diagnostics':diagnostics})
                predictions['survival_equisurv_source'] = observed
                row.update(fit_partition='none: fixed configured reference mixture', calibration_n=0, fitting_diagnostics=diagnostics)
                row['warnings'] = ['External source model differs from the native baseline; isolate averaging effects using the paired source-model row. Input replacement does not establish observed-group parity or a causal effect.']
            metrics, group_results = score(risk)
            row.update(metrics=metrics, groups=group_results)
            predictions[name] = risk
            if obj is not None: objects[name] = obj
        except IncompatiblePostprocessor as exc:
            row.update(status='incompatible', reason=str(exc))
        except Exception as exc:
            row.update(status='failed', reason=f'{type(exc).__name__}: {exc}')
        states.append(row)
    return states, predictions, objects
