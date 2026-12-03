from __future__ import annotations

import argparse
import subprocess
import time
from pathlib import Path
from typing import Any, Dict

import yaml

CF_METHOD_PREFIX = "cf_"
NEEDS_SENSITIVE = {"deferral_delta"}


def _load_yaml(path: str) -> Dict[str, Any]:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("Benchmark config must be a mapping")
    return data


def _write_tmp_yaml(payload: Dict[str, Any], tag: str) -> Path:
    out_dir = Path("outputs") / "_tmp_cfgs"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"benchmark_{tag}_{int(time.time())}.yaml"
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return path


def _filter_cf_methods(matrix: Dict[str, Any]) -> None:
    methods = matrix.get("methods", [])
    filtered = []
    for m in methods:
        name = str(m)
        if name.startswith(CF_METHOD_PREFIX) or name in NEEDS_SENSITIVE:
            continue
        filtered.append(m)
    matrix["methods"] = filtered


def main() -> None:
    parser = argparse.ArgumentParser(description="Run benchmark config across multiple seeds and variants")
    parser.add_argument("--config", default="configs/benchmarks/default.yaml", help="Benchmark config YAML")
    parser.add_argument("--drop-a", action="store_true", help="Also run drop-A ablation (removes cf_* methods)")
    parser.add_argument("--only-drop-a", action="store_true", help="Run only the drop-A ablation")
    args = parser.parse_args()

    base_cfg = _load_yaml(args.config)
    variants = []
    if not args.only_drop_a:
        variants.append(("standard", base_cfg))
    if args.drop_a or args.only_drop_a:
        drop_cfg = yaml.safe_load(yaml.safe_dump(base_cfg))
        drop_cfg.setdefault("base", {}).setdefault("features", {})["include_sensitive"] = False
        drop_cfg["base"].setdefault("features", {})["sensitive_combo"] = None
        matrix = drop_cfg.setdefault("matrix", {})
        _filter_cf_methods(matrix)
        variants.append(("dropA", drop_cfg))

    if not variants:
        raise ValueError("No variants selected; use --drop-a or omit --only-drop-a")

    for tag, cfg in variants:
        tmp = _write_tmp_yaml(cfg, tag)
        subprocess.check_call(["python", "-m", "cft.cli", "benchmark", "--config", str(tmp)])


if __name__ == "__main__":
    main()
