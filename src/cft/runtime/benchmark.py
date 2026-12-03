from __future__ import annotations

# pyright: reportGeneralTypeIssues=false, reportAttributeAccessIssue=false, reportCallIssue=false, reportArgumentType=false, reportAssignmentType=false

import json
import os
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import yaml

from ..utils.io import ensure_dir, make_run_id
from ..utils.logging import Logger


def _default_n_jobs() -> int:
    """Workers to use when unspecified. Env override CFT_N_JOBS wins;
    otherwise leave one core free."""
    env = os.environ.get("CFT_N_JOBS")
    if env:
        try:
            return max(1, int(env))
        except ValueError:
            pass
    cpu = os.cpu_count() or 1
    return max(1, cpu - 1)


def _base_group_key(cfg: Dict[str, Any], method: str) -> str:
    from .base_cache import base_cache_key

    return base_cache_key(cfg, method)


def _chunksize_for(planned: List[Tuple[str, str]], n_jobs: int) -> int:
    """Choose Pool.imap chunksize.

    Prefer chunks that keep methods sharing a base config together (to maximize
    per-process base-cache locality), but cap chunk size to maintain reasonable
    load balance across workers.
    """
    if not planned:
        return 1
    # Estimate typical base-group size from the plan by reading configs.
    groups: Dict[str, int] = {}
    for cfg_path, method in planned:
        try:
            cfg = json.loads(Path(cfg_path).read_text())
        except Exception:
            continue
        k = _base_group_key(cfg, method)
        groups[k] = groups.get(k, 0) + 1
    if not groups:
        return 1
    avg_group = max(1, sum(groups.values()) // len(groups))
    balanced = max(1, len(planned) // (n_jobs * 4))

    # If base-groups are tiny, use a larger balanced chunk to reduce scheduler
    # overhead; otherwise use the base-group size capped by a balanced chunk.
    if avg_group <= 2:
        return balanced
    return max(1, min(avg_group, balanced))

def _default_base_cfg() -> Dict[str, Any]:
    return {
        "seed": 42,
        "outputs": {"runs_dir": "outputs/runs", "results_csv": "outputs/results.csv"},
        "dataset": {"name": "synthetic", "raw_dir": "data/raw", "processed_dir": "data/processed"},
        "features": {"include_sensitive": True},
        "model": {"name": "logreg", "params": {}, "calibration": "none"},
        "threshold": {"strategy": "auto", "value": 0.5},
    }


def _parse_entry(entry: Any) -> Tuple[str, Dict[str, Any]]:
    if isinstance(entry, str):
        return entry, {}
    if isinstance(entry, dict):
        name = entry.get("name")
        if not name:
            raise ValueError(f"Entry dict must include 'name': {entry}")
        overrides = entry.get("config", {})
        return str(name), dict(overrides)
    raise ValueError(f"Unsupported matrix entry type: {type(entry)}")


def _infer_value(value: str) -> Any:
    lower = value.lower()
    if lower == "true":
        return True
    if lower == "false":
        return False
    try:
        if value.startswith("0") and value not in {"0", "0.0"}:
            raise ValueError
        return int(value)
    except ValueError:
        try:
            return float(value)
        except ValueError:
            return value


def _parse_bool(value: Optional[str]) -> Optional[bool]:
    if value is None:
        return None
    lower = value.strip().lower()
    if lower in {"true", "1", "yes", "y"}:
        return True
    if lower in {"false", "0", "no", "n"}:
        return False
    raise ValueError(f"Invalid boolean value: {value}")


def _load_benchmark_config(path: str) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("Benchmark config must be a mapping")
    base = data.get("base", {})
    merged_base = _default_base_cfg()
    merged_base.update({k: v for k, v in base.items() if k != "model"})
    if "model" in base:
        merged_base.setdefault("model", {}).update(base["model"])
    if "threshold" in base:
        merged_base.setdefault("threshold", {}).update(base["threshold"])
    if "dataset" in base:
        merged_base.setdefault("dataset", {}).update(base["dataset"])
    if "features" in base:
        merged_base.setdefault("features", {}).update(base["features"])
    matrix = data.get("matrix")
    if not isinstance(matrix, dict):
        raise ValueError("Benchmark config missing 'matrix' mapping")
    return merged_base, matrix


def _deep_update(target: Dict[str, Any], updates: Dict[str, Any]) -> Dict[str, Any]:
    for key, value in updates.items():
        if isinstance(value, dict):
            node = target.get(key)
            if not isinstance(node, dict):
                node = {}
            target[key] = _deep_update(node, value)
        else:
            target[key] = value
    return target


def _parse_method_entry(entry: Any) -> Tuple[str, Dict[str, Any]]:
    if isinstance(entry, str):
        return entry, {}
    if isinstance(entry, dict):
        name = entry.get("name")
        if not name:
            raise ValueError(f"Method entry missing name: {entry}")
        overrides = entry.get("config", {})
        if not isinstance(overrides, dict):
            raise ValueError("Method config must be a mapping")
        return str(name), overrides
    raise ValueError(f"Unsupported method entry type: {type(entry)}")


_tmp_cfg_counter = 0


def _write_tmp_cfg(cfg: Dict[str, Any]) -> str:
    global _tmp_cfg_counter
    tmp = Path("outputs") / "_tmp_cfgs"
    ensure_dir(tmp)
    # Include the embedded method (if any) and a monotonic counter so that
    # methods sharing a base config get distinct files. make_run_id is
    # method-independent for a bare cfg, so without this every method in a
    # base group would overwrite the same tmp file.
    method = cfg.get("method", {})
    method_name = method.get("name") if isinstance(method, dict) else str(method)
    run_id = make_run_id({**cfg, "_method_hint": method_name})
    _tmp_cfg_counter += 1
    path = tmp / f"cfg_{run_id}_{_tmp_cfg_counter:05d}.json"
    path.write_text(json.dumps(cfg, indent=2, sort_keys=True), encoding="utf-8")
    return str(path)


def _build_run_specs(
    base_cfg: Dict[str, Any],
    matrix: Dict[str, Any],
) -> List[Tuple[Dict[str, Any], str]]:
    """Expand the matrix into (cfg, method_name) run specs.

    Runs are ordered so that all methods sharing a base model
    (same dataset, model, seed, feature config) are adjacent -- this makes
    the in-process base-artifact cache effective both serially and when a
    whole base-group is dispatched to one worker.
    """
    datasets = matrix.get("datasets")
    models = matrix.get("models")
    methods = matrix.get("methods")
    seeds = matrix.get("seeds") or [base_cfg.get("seed", 42)]
    if not (datasets and models and methods):
        raise ValueError("Benchmark matrix must define datasets, models, and methods")

    include_sensitive_override = matrix.get("include_sensitive")

    def _apply_model_overrides(target: Dict[str, Any], overrides: Dict[str, Any]) -> None:
        overrides = dict(overrides)
        params = overrides.pop("params", None)
        if params:
            target.setdefault("params", {}).update(params)
        target.update(overrides)

    specs: List[Tuple[Dict[str, Any], str]] = []
    # dataset/model/seed on the outer loops -> base-adjacent method ordering
    for ds_entry in datasets:
        dataset_name, dataset_overrides = _parse_entry(ds_entry)
        for model_entry in models:
            model_name, model_overrides = _parse_entry(model_entry)
            for seed in seeds:
                for method_entry in methods:
                    method_name, method_overrides = _parse_method_entry(method_entry)
                    cfg = json.loads(json.dumps(base_cfg))
                    cfg["seed"] = int(seed)
                    cfg.setdefault("dataset", {})
                    cfg["dataset"]["name"] = dataset_name
                    if dataset_overrides:
                        _deep_update(cfg, dataset_overrides)
                    cfg.setdefault("model", {})
                    cfg["model"]["name"] = model_name
                    _apply_model_overrides(cfg["model"], model_overrides)
                    if include_sensitive_override is not None:
                        cfg.setdefault("features", {})["include_sensitive"] = bool(include_sensitive_override)
                    if method_overrides:
                        _deep_update(cfg, method_overrides)
                    specs.append((cfg, method_name))
    return specs


def _config_fingerprint(cfg: Dict[str, Any], method: str) -> str:
    """Timestamp-free content hash identifying a run by its full config.

    Unlike make_run_id (which prefixes a timestamp for human sortability),
    this is stable across invocations, so --skip-existing can match a
    completed run to a planned one regardless of when it ran.
    """
    import hashlib

    # Canonical minimal key over the fields that define an experiment, so it
    # is invariant to runtime default resolution (split ratios, empty metric
    # lists, sensitive_combo: None, etc. that run.py fills in). Computed
    # identically by the planner and by run.py.
    ds = cfg.get("dataset", {}) if isinstance(cfg.get("dataset"), dict) else {}
    model = cfg.get("model", {}) if isinstance(cfg.get("model"), dict) else {}
    feats = cfg.get("features", {}) if isinstance(cfg.get("features"), dict) else {}
    metrics = cfg.get("metrics", {}) if isinstance(cfg.get("metrics"), dict) else {}
    thr = cfg.get("threshold", {}) if isinstance(cfg.get("threshold"), dict) else {}
    m = cfg.get("method", {})
    explicit_params = m.get("params", {}) if isinstance(m, dict) else {}

    # Only fields that change the experiment (exclude raw_dir/processed_dir,
    # which are I/O paths, and any None-valued conveniences).
    ds_key = {k: v for k, v in ds.items() if k not in {"raw_dir", "processed_dir"} and v is not None}
    feats_key = {k: v for k, v in feats.items() if v is not None}

    key = {
        "seed": cfg.get("seed"),
        "dataset": ds_key,
        "model": {"name": model.get("name"), "params": model.get("params", {}), "calibration": model.get("calibration", "none")},
        "features": feats_key,
        "threshold": {"strategy": thr.get("strategy", "youden"), "value": thr.get("value", 0.5)},
        "metrics": {
            "min_group_n": metrics.get("min_group_n", 0),
            "secondary_sensitive": metrics.get("secondary_sensitive", []) or [],
            "intersectional": metrics.get("intersectional", []) or [],
        },
        "method": method,
        "method_params": explicit_params,
    }
    blob = json.dumps(key, sort_keys=True, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


def _existing_fingerprints(runs_dir: str) -> set:
    """Fingerprints of completed runs, read from their saved metrics.json."""
    found: set = set()
    runs_path = Path(runs_dir)
    if not runs_path.exists():
        return found
    for metrics_file in runs_path.glob("*/metrics.json"):
        try:
            data = json.loads(metrics_file.read_text(encoding="utf-8"))
            fp = data.get("config_fingerprint")
            if fp:
                found.add(fp)
        except Exception:  # noqa: BLE001
            pass
    return found


def _worker_run(args: Tuple[str, str]) -> Optional[Dict[str, Any]]:
    """Top-level worker entry (must be importable for spawn/fork pools)."""
    cfg_path, method_name = args
    # Imported here so the CLI wiring (which owns normalize/family fns) is
    # available inside the worker without pickling closures.
    from ..cli import cmd_run as _cmd_run

    try:
        _cmd_run(cfg_path, method_name)
        return None
    except Exception as exc:  # noqa: BLE001 - reported, not raised, per-run
        return {"cfg_path": cfg_path, "method": method_name, "error": str(exc)}


def _run_benchmark_matrix(
    base_cfg: Dict[str, Any],
    matrix: Dict[str, Any],
    *,
    cmd_run_fn: Callable[[str, str], None],
    write_tmp_cfg_fn: Callable[[Dict[str, Any]], str],
    n_jobs: Optional[int] = None,
    skip_existing: bool = False,
) -> None:
    benchmark_log = Logger(run_id="benchmark")
    specs = _build_run_specs(base_cfg, matrix)

    runs_dir = str(base_cfg.get("outputs", {}).get("runs_dir", "outputs/runs"))
    existing = _existing_fingerprints(runs_dir) if skip_existing else set()

    # Materialize configs to disk once; also lets us skip already-done runs
    # by matching each planned config's timestamp-free fingerprint.
    planned: List[Tuple[str, str]] = []
    skipped = 0
    for cfg, method_name in specs:
        fp = _config_fingerprint(cfg, method_name)
        if skip_existing and fp in existing:
            skipped += 1
            continue
        # Stamp the fingerprint into the cfg so run.py records the identical
        # value (avoids any planner/runtime default-resolution mismatch).
        cfg = json.loads(json.dumps(cfg))
        cfg.setdefault("_benchmark", {})["config_fingerprint"] = fp
        planned.append((write_tmp_cfg_fn(cfg), method_name))

    if n_jobs is None:
        n_jobs = _default_n_jobs()
    n_jobs = max(1, int(n_jobs))

    benchmark_log.info(
        "benchmark_plan",
        total=len(specs),
        planned=len(planned),
        skipped=skipped,
        n_jobs=n_jobs,
    )

    failures: List[Dict[str, Any]] = []

    if n_jobs == 1:
        # Serial path: the in-process base cache amortizes shared base work
        # because specs are ordered base-adjacent.
        for cfg_path, method_name in planned:
            try:
                cmd_run_fn(cfg_path, method_name)
            except Exception as exc:  # noqa: BLE001
                failures.append({"method": method_name, "cfg_path": cfg_path, "error": str(exc)})
                benchmark_log.error("benchmark_run_failed", method=method_name, error=str(exc))
    else:
        # Parallel path: dispatch base-adjacent chunks so each worker sees a
        # whole base-group in sequence and hits its own cache. chunksize>1
        # keeps base-sharing runs together on the same worker.
        import multiprocessing as mp

        chunksize = _chunksize_for(planned, n_jobs)
        ctx = mp.get_context("spawn")
        with ctx.Pool(processes=n_jobs) as pool:
            for result in pool.imap(_worker_run, planned, chunksize=chunksize):
                if result is not None:
                    failures.append(result)
                    benchmark_log.error("benchmark_run_failed", **result)

    if failures:
        benchmark_log.warning("benchmark_completed_with_failures", failures=len(failures))
    else:
        benchmark_log.info("benchmark_completed", runs=len(planned))


def cmd_benchmark(
    config_path: Optional[str],
    datasets: Optional[List[str]],
    models: Optional[List[str]],
    methods: Optional[List[str]],
    seeds: Optional[List[int]],
    method_param_kv: Optional[List[str]] = None,
    include_sensitive_flag: Optional[str] = None,
    *,
    run_benchmark_matrix_fn: Callable[[Dict[str, Any], Dict[str, Any]], None],
) -> None:
    def _parse_method_params(pairs: Optional[List[str]]) -> Dict[str, Any]:
        params: Dict[str, Any] = {}
        if not pairs:
            return params
        for item in pairs:
            if not item or "=" not in item:
                raise ValueError(f"Invalid --method-param '{item}'. Expected key=value.")
            key, value = item.split("=", 1)
            key = key.strip()
            if not key:
                raise ValueError(f"Invalid --method-param '{item}'. Missing key.")
            params[key] = _infer_value(value.strip())
        return params

    method_params = _parse_method_params(method_param_kv)
    include_sensitive_override = _parse_bool(include_sensitive_flag)

    if config_path:
        if method_params:
            print("Warning: --method-param overrides are ignored when --config is provided.")
        if include_sensitive_override is not None:
            print("Warning: --include-sensitive override is ignored when --config is provided.")
        base_cfg, matrix = _load_benchmark_config(config_path)
        run_benchmark_matrix_fn(base_cfg, matrix)
        return

    if not (datasets and models and methods):
        raise ValueError("Provide --config or explicit --datasets/--models/--methods")

    if method_params:
        matrix_methods: List[Any] = [{"name": m, "config": {"method": {"params": method_params}}} for m in methods]
    else:
        matrix_methods = list(methods)

    matrix: Dict[str, Any] = {
        "datasets": datasets,
        "models": models,
        "methods": matrix_methods,
        "seeds": seeds or [42],
    }
    if include_sensitive_override is not None:
        matrix["include_sensitive"] = include_sensitive_override
    run_benchmark_matrix_fn(_default_base_cfg(), matrix)
