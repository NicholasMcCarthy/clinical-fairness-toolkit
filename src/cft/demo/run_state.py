"""Content identity for UI results; output locations are not analysis inputs."""
import copy
import hashlib
import json
from pathlib import Path


def analysis_identity(config):
    cfg=copy.deepcopy(config)
    cfg.get('reporting',{}).get('report',{}).pop('output_dir',None)
    hashes={}
    def visit(value):
        if isinstance(value,dict):
            for key,item in value.items():
                if key in {'csv','train_csv','test_csv','evaluation_csv','validation_csv','calibration_csv','reference_csv','model_file','path','file','curves_npz'} and isinstance(item,str):
                    path=Path(item)
                    if path.is_file():hashes[str(path.resolve())]=hashlib.sha256(path.read_bytes()).hexdigest()
                elif isinstance(item,dict):visit(item)
    for key in ('dataset','model','inputs','posthoc'):visit(cfg.get(key,{}))
    return hashlib.sha256(json.dumps({'config':cfg,'files':hashes},sort_keys=True,default=str).encode()).hexdigest()
