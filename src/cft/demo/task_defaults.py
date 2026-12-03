"""Pure configuration helpers shared by the clinical workspace and tests."""
import copy
from pathlib import Path
import yaml
from cft.runtime.benchmark import _deep_update
from cft.utils.resources import config_path


def clinical_example_config(task, dataset, model, plans, config_root=None):
    root = Path(config_root) if config_root else config_path('datasets')
    first = next(p['dataset'] for p in plans)
    selected = [p for p in plans if p['dataset'] == (first if dataset == 'custom' else dataset) and p['model'] == model]
    if not selected:
        cfg = copy.deepcopy(next(p['config'] for p in plans if p['dataset'] == (first if dataset == 'custom' else dataset)))
        other = next((p['config']['model'] for p in plans if p['model'] == model), None)
        cfg['model'] = copy.deepcopy(other or {'name':model,'params':{}})
    else:
        cfg = copy.deepcopy(selected[0]['config'])
    selected_model = copy.deepcopy(cfg['model'])
    path = root/f'{task}_{dataset}.yaml'
    if dataset != 'custom' and path.exists():
        _deep_update(cfg, yaml.safe_load(path.read_text(encoding='utf-8')))
        cfg['model'] = selected_model
    elif dataset == 'custom':
        cfg['reporting']['project'] = {'name':'Clinical fairness audit', 'intended_use':'Retrospective research audit.',
                                     'target_population':'', 'clinical_setting':'', 'prediction_horizon':'',
                                     'decision_consequence':'No clinical action is deployed.', 'intended_users':['researchers']}
        cfg['reporting']['attestations'] = {}
        cfg['reporting']['report']['notices'] = []
    return cfg
