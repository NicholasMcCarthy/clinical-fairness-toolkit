"""Explicit external-curve report adapter; no pickle or executable model loading.

Zhao & Ng (2023), EquiSurv. The observed-sensitive source comparator is retained
so averaging is compared against the SAME source model, not solely a different
audit-excluded native baseline. Input replacement is not a causal intervention.
"""
import hashlib
from pathlib import Path
import numpy as np
from .common import IncompatiblePostprocessor
from .survival import average_sensitive_curves, validate_curves


def write_equisurv_curves(path, *, source_rows, training_rows, group_values, times,
                          survival, dataset_path, time_unit='days', landmark_days=0):
    """Export a frozen attribute-aware source model's alternative-input curves.

    Rows are zero-based original CSV rows, before landmark filtering. The model
    must have fitted only training_rows; do not include outcomes in this file.
    Source model specification and fixed mixture weights belong in the YAML.
    """
    np.savez_compressed(path, source_rows=np.asarray(source_rows),
        training_rows=np.asarray(training_rows), group_values=np.asarray(group_values,dtype=str),
        times=np.asarray(times,float), survival=np.asarray(survival,float),
        dataset_sha256=hashlib.sha256(Path(dataset_path).read_bytes()).hexdigest(),
        time_unit=time_unit, landmark_days=float(landmark_days))


def external_equisurv(params, cfg, parts, horizons):
    params = dict(params)
    if params.get('source_uses_sensitive') is not True or params.get('training_only_attested') is not True:
        raise IncompatiblePostprocessor('Declare source_uses_sensitive and training_only_attested; native audit-excluded curves are not a meaningful EquiSurv source')
    if not params.get('source_model'):
        raise IncompatiblePostprocessor('Declare source_model specification for the external curves')
    path = Path(params['curves_npz'])
    with np.load(path, allow_pickle=False) as saved:
        required = {'source_rows','training_rows','group_values','times','survival','dataset_sha256','time_unit','landmark_days'}
        if not required.issubset(saved.files):
            raise ValueError('Missing EquiSurv curve fields: '+', '.join(sorted(required-set(saved.files))))
        rows, training = np.asarray(saved['source_rows']), np.asarray(saved['training_rows'])
        groups = np.asarray(saved['group_values']).astype(str)
        times, curves = np.asarray(saved['times'],float), np.asarray(saved['survival'],float)
        source_hash, time_unit, landmark = str(saved['dataset_sha256'].item()), str(saved['time_unit'].item()), float(saved['landmark_days'].item())
    for ids in (rows, training):
        if ids.ndim != 1 or not len(ids) or not np.isfinite(ids.astype(float)).all() or not np.array_equal(ids,ids.astype(np.int64)) or len(set(ids)) != len(ids):
            raise ValueError('Curve row identifiers must be unique finite integer source-row IDs')
    if set(training) != set(parts['train'].source_row):
        raise IncompatiblePostprocessor('External model training rows must match this report training partition; test/validation fitting is forbidden')
    dataset_hash = hashlib.sha256(Path(cfg['dataset']['train_csv']).read_bytes()).hexdigest()
    if source_hash != dataset_hash or time_unit != cfg['dataset'].get('time_unit','days') or landmark != float(cfg['dataset'].get('landmark_days',0)):
        raise IncompatiblePostprocessor('External curves have a different dataset hash, time unit or analysis origin')
    if groups.ndim != 1 or len(groups) < 2 or len(set(groups)) != len(groups):
        raise ValueError('Declare unique alternative sensitive values')
    if curves.shape != (len(rows),len(groups),len(times)):
        raise ValueError('survival must have shape [source_rows, group_values, times]')
    validate_curves(curves.reshape(-1,len(times)), times)
    if times[0] != 0 or not np.allclose(curves[:,:,0],1):
        raise ValueError('External survival curves must start at S(0)=1 at the analysis origin')
    if max(horizons) > times[-1]:
        raise IncompatiblePostprocessor('External curves do not support every requested horizon; no implicit tail extrapolation')
    if 'reference_weights' not in params:
        raise IncompatiblePostprocessor('Prespecify reference_weights over group_values; weights cannot be chosen using test outcomes')
    row_index, group_index = {int(r):i for i,r in enumerate(rows)}, {g:i for i,g in enumerate(groups)}
    test = parts['test']; sensitive = cfg['dataset']['sensitive_attr']
    if not set(test.source_row).issubset(row_index) or not set(test[sensitive].astype(str)).issubset(group_index):
        raise IncompatiblePostprocessor('External curves do not cover every test patient and observed sensitive value')
    selected = curves[[row_index[int(r)] for r in test.source_row]]
    averaged = average_sensitive_curves(selected, params['reference_weights'])
    observed = selected[np.arange(len(test)),[group_index[str(g)] for g in test[sensitive]]]
    def risk(s):
        return 1-np.asarray([np.interp(horizons,times,row) for row in s])
    diagnostics = {'curves_sha256':hashlib.sha256(path.read_bytes()).hexdigest(), 'dataset_sha256':dataset_hash,
                   'source_model':params['source_model'], 'group_values':groups.tolist(),
                   'reference_weights':params['reference_weights'], 'source_training_rows':len(training),
                   'max_sensitive_input_curve_difference':float(np.ptp(selected,axis=1).max()),
                   'interpretation':'Fixed sensitive-input replacement. Compare against the paired source-model row. Neither observed-group DP nor causal fairness is guaranteed. Training-only source fitting is an analyst attestation, not verified by the curve file.'}
    return risk(observed), risk(averaged), diagnostics
