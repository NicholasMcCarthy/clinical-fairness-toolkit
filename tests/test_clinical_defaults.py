"""Dataset defaults, real grouping keys and clinical UI model preservation."""
from pathlib import Path
import numpy as np
import pandas as pd
import yaml
from cft.tasks import CORE_DATASETS, validate_methods
from cft.demo.task_defaults import clinical_example_config
from cft.utils.config import load_config

ROOT=Path(__file__).resolve().parents[1]


def test_all_clinical_pairs_have_complete_modular_context():
    for task,names in CORE_DATASETS.items():
        for name in names:
            cfg=load_config(ROOT/f'configs/datasets/{task}_{name}.yaml').raw
            assert validate_methods(cfg)==['baseline']
            assert cfg['task']['type']==task
            project=cfg['reporting']['project']
            assert all(project.get(k) for k in ['name','intended_use','target_population','clinical_setting','prediction_horizon','decision_consequence','intended_users'])
            assert cfg['reporting']['attestations']['ethics_approval'] is None
            assert cfg['reporting']['attestations']['consent_or_waiver'] is None
            assert cfg['reporting']['attestations']['source_documentation'].startswith('https://')


def test_workspace_uses_context_without_overwriting_selected_model():
    cfg={'dataset':{'name':'hcv'},'model':{'name':'hgb','params':{'max_leaf_nodes':9}},'reporting':{'project':{},'report':{}}}
    plans=[{'dataset':'hcv','model':'hgb','config':cfg}]
    loaded=clinical_example_config('multiclass','hcv','hgb',plans)
    assert loaded['model']==cfg['model']
    assert loaded['reporting']['project']['name']=='HCV donor and disease categories'
    custom=clinical_example_config('multiclass','custom','hgb',plans)
    assert not custom['reporting']['project']['target_population']
    assert not custom['reporting']['attestations']


def test_meps_default_uses_dwelling_not_reused_family_letter(tmp_path):
    from cft.datasets.task_data import load_task_data
    path=tmp_path/'meps.csv';n=80
    pd.DataFrame({'DUID':np.repeat(np.arange(40),2),'FAMIDYR':['A']*n,'SEX':np.tile([1,2],40),
                  'PERWT23F':np.ones(n),'TOTEXP23':np.arange(n,dtype=float),'x':np.arange(n)}).to_csv(path,index=False)
    data=load_task_data({'seed':42,'task':{'type':'regression'},'dataset':{'name':'meps_expenditure','csv':str(path),
                         'predictor_columns':['x']}})
    assert data.provenance['grouped_by']=='DUID'
    units=[set(data.frame.iloc[ids].DUID) for ids in data.parts.values()]
    assert not(units[0]&units[1] or units[0]&units[2] or units[1]&units[2])


def test_support_drops_previous_model_findings_and_later_tiss(monkeypatch):
    from cft.datasets import support2
    n=200
    frame=pd.DataFrame({'sex':np.tile(['female','male'],100),'hospdead':np.tile([0,0,1,1],50),'x':np.arange(n),
                        **{name:np.arange(n) for name in ['aps','sps','surv2m','surv6m','avtisst']}})
    monkeypatch.setattr(support2,'_fetch_support2',lambda _:frame.copy())
    split=support2.load_support2(raw_dir='unused')
    assert not(set(['aps','sps','surv2m','surv6m','avtisst'])&set(split.X_train))
