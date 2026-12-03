from __future__ import annotations

import copy
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Union

import yaml
from .validation import read_config,validate_document


@dataclass(frozen=True)
class Config:
    raw: Dict[str, Any]

    @property
    def seed(self) -> int:
        return int(self.raw.get("seed", 42))


def load_config(path: Union[str, Path]) -> Config:
    raw = read_config(path)
    return Config(raw=_normalize_config(raw))


def _normalize_config(raw: Dict[str, Any]) -> Dict[str, Any]:
    cfg = validate_document(raw)
    from cft.tasks import task_type, DEFAULT_MODELS
    task = task_type(cfg)

    cfg.setdefault("seed", 42)
    cfg.setdefault("outputs", {})
    cfg["outputs"].setdefault("runs_dir", "outputs/runs")
    cfg["outputs"].setdefault("results_csv", "outputs/results.csv")

    cfg.setdefault("dataset", {})
    cfg["dataset"].setdefault("processed_dir", "data/processed")
    cfg["dataset"].setdefault("raw_dir", "data/raw")
    cfg["dataset"].setdefault("split", {"train": 0.64, "val": 0.16, "test": 0.20})
    if not cfg['dataset'].get('name') and (cfg['dataset'].get('csv') or cfg['dataset'].get('train_csv')):cfg['dataset']['name']='custom'

    cfg.setdefault("features", {})
    if cfg['features'].get('predictor_columns') is not None and 'predictor_columns' not in cfg['dataset']:
        cfg['dataset']['predictor_columns']=copy.deepcopy(cfg['features']['predictor_columns'])
    # Retain the old research default only without an explicit clinical task or
    # predictor contract. A selected predictor list is authoritative.
    selected=cfg['dataset'].get('predictor_columns')
    cfg["features"].setdefault("include_sensitive", cfg['dataset'].get('sensitive_attr') in selected if selected is not None else task == 'binary' and 'task' not in cfg)
    if ('task' in cfg and 'audit_only' not in cfg['features']) or selected is not None:
        audit=list(cfg['dataset'].get('extra_attributes',[]))+list(cfg.get('metrics',{}).get('secondary_sensitive',[]))
        for strata in cfg.get('metrics',{}).get('intersectional',[]):audit+=strata.split('|') if isinstance(strata,str) else strata
        required=[c for c in audit if c!=cfg['dataset'].get('sensitive_attr') and c not in (selected or [])]
        cfg['features']['audit_only']=list(dict.fromkeys(cfg['features'].get('audit_only',[])+required))
    cfg["features"].setdefault("sensitive_combo", None)

    cfg.setdefault("model", {})
    cfg["model"].setdefault("name", DEFAULT_MODELS[task][0])
    cfg["model"].setdefault("params", {})
    cfg["model"].setdefault("calibration", "none")

    cfg.setdefault("threshold", {})
    cfg["threshold"].setdefault("strategy", "fixed" if cfg.get('inputs',{}).get('mode') in ('model','predictions','descriptive') else "auto")
    cfg["threshold"].setdefault("value", 0.5)

    cfg.setdefault("method", {})
    cfg["method"].setdefault("name", "baseline")

    cfg.setdefault("metrics", {})
    cfg["metrics"].setdefault("compute_delta_baseline", True)
    cfg["metrics"].setdefault("secondary_sensitive", [])
    cfg["metrics"].setdefault("intersectional", [])

    cfg.setdefault('reporting',{})
    for section in ('project','attestations','report'):
        if cfg['reporting'].get(section) is None:cfg['reporting'][section]={}
    cfg['reporting'].setdefault('methods',['baseline'])

    return cfg


def dump_config_json(cfg: Dict[str, Any]) -> str:
    return json.dumps(cfg, indent=2, sort_keys=True)
