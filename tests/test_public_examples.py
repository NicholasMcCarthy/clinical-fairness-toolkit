import hashlib
import json
from pathlib import Path
import yaml
from cft.reporting.evidence import EvidenceBundle,MetricEstimate,SubgroupAnalysis
from scripts.publish_clinical_examples import ROOT,publish_reports


def test_public_export_is_standard_portable_and_retains_calculation_provenance(tmp_path):
    source=tmp_path/'working';folder=source/'runs'/'example';folder.mkdir(parents=True)
    cfg={'task':{'type':'regression'},'dataset':{'name':'custom','csv':str(ROOT/'data/example.csv'),'label':'y','sensitive_attr':'Sex'},'model':{'name':'ridge'},'reporting':{'report':{'output_dir':str(folder)}}}
    bundle=EvidenceBundle(task_type='regression',dataset_name='Example',sensitive_attribute='Sex',n_test=4,
        model_type='Ridge',config_hash='original-calculation',resolved_config=cfg,
        overall_performance=[MetricEstimate(metric='mae',value=1.,n=4)],
        subgroup_analyses=[SubgroupAnalysis(attribute='Sex',kind='primary',groups={'F':{'n':2,'mae':1.,'rmse':1.,'mean_residual':0.},'M':{'n':2,'mae':1.,'rmse':1.,'mean_residual':0.}},gaps={'mae_gap':0.})])
    (folder/'evidence.json').write_text(bundle.to_json(),encoding='utf-8');original=(folder/'evidence.json').read_bytes()
    (folder/'resolved_config.yaml').write_text(yaml.safe_dump(cfg),encoding='utf-8')
    (source/'reports_manifest.json').write_text(json.dumps({'reports':[{'file':'REGRESSION_EXAMPLE _ RIDGE.html','config':'runs/example/resolved_config.yaml','task':'regression','dataset':'example','baseline':'ridge','method_status':[]}]}))
    public=tmp_path/'public';manifest=publish_reports(source,public,pdf=False,reused=True)
    assert (folder/'evidence.json').read_bytes()==original
    row=manifest['reports'][0]
    assert row['source_evidence_sha256']==hashlib.sha256(original).hexdigest()
    assert row['source_config_hash']=='original-calculation'
    text=(public/row['file']).read_text(encoding='utf-8')
    assert 'Clinical Fairness' in text and str(ROOT) not in text and str(tmp_path) not in text
    config=yaml.safe_load((public/row['config']).read_text(encoding='utf-8'))
    assert config['dataset']['csv']=='./data/example.csv'
    assert not list(public.rglob('*.joblib')) and not list(public.rglob('*.csv'))


def test_committed_public_report_manifest_matches_all_artifacts():
    root=ROOT/'examples/reports';manifest=json.loads((root/'manifest.json').read_text(encoding='utf-8'))
    assert {r['task'] for r in manifest['reports']}=={'binary','multiclass','regression','survival'}
    for row in manifest['reports']:
        for name,digest in [('file','sha256'),('pdf','pdf_sha256')]:
            assert hashlib.sha256((root/row[name]).read_bytes()).hexdigest()==row[digest]
        assert (root/row['config']).is_file()
        cfg=yaml.safe_load((root/row['config']).read_text(encoding='utf-8'))
        for k in ['csv','train_csv','test_csv','raw_dir','processed_dir']:
            path=cfg['dataset'].get(k)
            if path:assert not Path(path).is_absolute() and '\\' not in path
