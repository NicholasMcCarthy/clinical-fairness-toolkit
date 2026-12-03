import copy
from pathlib import Path
import pytest
from cft.utils.validation import ConfigurationError,parse_config,merge_config,validate_document,validate_execution
from cft.utils.config import _normalize_config


def test_sparse_context_merge_never_changes_analysis_or_injects_defaults():
    base={'task':{'type':'regression'},'model':{'name':'hgb_regressor','params':{'max_iter':31}},'dataset':{'name':'custom','csv':'data.csv'},'reporting':{'project':{'name':'Old','intended_use':'Keep'},'attestations':{'approval':True}}}
    original=copy.deepcopy(base)
    fragment=parse_config('reporting:\n  project:\n    name: null\n  attestations:\n    approval: null\n')
    assert 'model' not in fragment and 'dataset' not in fragment
    merged=merge_config(base,fragment)
    assert base==original and merged['model']==base['model']
    assert merged['reporting']['project']=={'name':None,'intended_use':'Keep'}
    assert merged['reporting']['attestations']['approval'] is None


@pytest.mark.parametrize('text,field',[
    ('seed: true','seed'),('dataset: []','dataset'),('inputs: {mode: typo}','inputs.mode'),
    ('inputs: {mode: model, trusted_model: "yes"}','inputs.trusted_model'),
    ('inputs: {mode: predictions, prediciton_column: p}','inputs'),
    ('metrics: {bootstrap_samples: -1}','metrics.bootstrap_samples'),
    ('metrics: {min_group_n: 0}','metrics.min_group_n'),('threshold: {value: null}','threshold.value'),
    ('schema_version: "99"','schema_version'),('seed: 1\nseed: 2','seed'),
    ('schema_version: true','schema_version'),('model_file: wrong-place.pkl','$'),
    ('dataset: {sensitve_attr: Sex}','dataset'),
    ('model: {params: null}','model.params'),('seed: .nan','seed'),
    ('reporting: {attestations: {date: 2026-11-03}}','date'),
])
def test_invalid_documents_fail_with_field_path(text,field):
    with pytest.raises(ConfigurationError) as error:parse_config(text)
    assert field in str(error.value) and error.value.issues[0]['kind']=='invalid'


def test_safe_loader_rejects_executable_tags_and_migrates_single_input_alias():
    with pytest.raises(ConfigurationError):parse_config('!!python/object/apply:os.system ["echo unsafe"]')
    assert parse_config('input: {mode: descriptive}')['inputs']['mode']=='descriptive'
    with pytest.raises(ConfigurationError,match='Both input'):parse_config('input: {}\ninputs: {}')


def test_list_clear_and_unknown_extension_metadata_are_preserved():
    cfg=merge_config({'dataset':{'extra_attributes':['Race']},'extensions':{'unexposed':{'a':1}}},{'dataset':{'extra_attributes':[]}})
    assert cfg['dataset']['extra_attributes']==[] and cfg['extensions']['unexposed']=={'a':1}


@pytest.mark.parametrize('change,path',[
    ({'dataset':{'label':'Sex','sensitive_attr':'Sex'}},'dataset.sensitive_attr'),
    ({'inputs':{'mode':'predictions','evaluation_csv':'data.csv','prediction_column':'p','decision_column':'h'}},'inputs'),
    ({'inputs':{'mode':'predictions','evaluation_csv':'data.csv','classes':[1,'1'],'probability_columns':['p0','p1']}},'inputs.classes'),
    ({'metrics':{'horizons':[5.],'primary_horizon':10.}},'metrics.primary_horizon'),
    ({'dataset':{'predictor_columns':['x']},'features':{'predictor_columns':['other']}},'features.predictor_columns'),
])
def test_contradictory_contracts_are_not_partial_reports(change,path):
    cfg=merge_config({'task':{'type':'binary'},'dataset':{'name':'custom','label':'y'},'inputs':{'mode':'model','evaluation_csv':'data.csv'}},change)
    with pytest.raises(ConfigurationError,match=path):validate_execution(cfg)


def test_missing_evidence_is_distinct_from_invalid_declarations():
    cfg={'task':{'type':'survival'},'inputs':{'mode':'model','evaluation_csv':'data.csv'}}
    missing=validate_execution(cfg)
    assert {r['path'] for r in missing}=={'dataset.event','dataset.duration','dataset.sensitive_attr','inputs.model_file'}
    assert all(r['kind']=='missing_evidence' for r in missing)


def test_invalid_contract_prevents_loading_model(monkeypatch,tmp_path):
    import joblib
    from cft.cli import cmd_report
    monkeypatch.setattr(joblib,'load',lambda *args,**kwargs:pytest.fail('Validation must precede model loading'))
    with pytest.raises(ConfigurationError,match='sensitive'):
        cmd_report(overrides={'dataset':{'label':'Sex','sensitive_attr':'Sex'},'inputs':{'mode':'model','evaluation_csv':'data.csv','model_file':'model.pkl','trusted_model':True}})


def test_all_shipped_task_and_dataset_documents_validate():
    root=Path(__file__).resolve().parents[1]
    for folder in ('configs/tasks','configs/datasets','configs/comparisons','examples/reports/configs','examples/partial_reports/configs'):
        for path in (root/folder).glob('*.yaml'):parse_config(path.read_text(encoding='utf-8'))


def test_binary_custom_predictor_contract_excludes_unlisted_columns(tmp_path):
    import pandas as pd
    from cft.datasets.registry import load_dataset
    frame=pd.DataFrame({'x':range(100),'outcome':[0,1]*50,'Sex':['F','M']*50,'patient':range(100),'outcome_copy':[0,1]*50})
    path=tmp_path/'binary.csv';frame.to_csv(path,index=False)
    cfg={'name':'custom','csv':str(path),'label':'outcome','sensitive_attr':'Sex','group_id':'patient','predictor_columns':['x']}
    split=load_dataset('custom',raw_dir=tmp_path,seed=42,dataset_cfg=cfg)
    assert set(split.X_train)=={'x'}
    assert split.A_train.nunique()==2


def test_native_binary_metric_aliases_do_not_become_false_unavailable_rows():
    from cft.reporting.evidence import EvidenceBundle,MetricEstimate
    from cft.reporting.availability import ensure_availability
    bundle=EvidenceBundle(overall_performance=[MetricEstimate(metric='auprc',value=.4),MetricEstimate(metric='ece_10',value=.1)])
    ensure_availability(bundle)
    assert not {'average_precision','ece'}&{m.metric for m in bundle.overall_performance}


def test_clinical_defaults_and_explicit_predictors_keep_audit_roles_separate():
    cfg=_normalize_config({'task':{'type':'binary'},'dataset':{'name':'custom','sensitive_attr':'Sex','extra_attributes':['Race'],'predictor_columns':['x']}})
    assert cfg['features']['include_sensitive'] is False and cfg['features']['audit_only']==['Race']
    cfg=_normalize_config({'task':{'type':'binary'},'dataset':{'sensitive_attr':'Sex','extra_attributes':['Race'],'predictor_columns':['x']},'features':{'audit_only':[]}})
    assert cfg['features']['audit_only']==['Race']
    assert _normalize_config({})['features']['include_sensitive'] is True  # Retained research interface.
    cfg=_normalize_config({'dataset':{'predictor_columns':['x'],'sensitive_attr':'Sex'}})
    assert cfg['features']['include_sensitive'] is False
