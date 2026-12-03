"""Separate task matrices; every dataset/model/seed produces a standard report."""
import copy
import hashlib
import html
import json
from pathlib import Path

import pandas as pd
import yaml

from cft import __version__
from cft.tasks import CORE_DATASETS, model_capability, task_type, validate_methods
from cft.utils.config import _normalize_config
from cft.utils.resources import implementation_sha256
from .benchmark import _deep_update, _parse_entry


def plan_task_benchmark(path):
    source = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    base, matrix = source["base"], source["matrix"]
    task = task_type(base)
    root = Path(source.get("output_dir", f"outputs/tasks/{task}"))
    plans = []
    input_hash_cache = {}
    implementation = implementation_sha256()
    for dataset in matrix["datasets"]:
        dataset_name, dataset_override = _parse_entry(dataset)
        if source.get("core_only", True) and dataset_name not in CORE_DATASETS[task]:
            raise ValueError(f"{dataset_name} is not a core {task} dataset; use core_only: false for an explicit extension suite")
        models = dataset.get("models", matrix["models"]) if isinstance(dataset, dict) else matrix["models"]
        for model_entry in models:
            model_name, model_override = _parse_entry(model_entry)
            for seed in matrix.get("seeds", [base.get("seed", 42)]):
                cfg = copy.deepcopy(base)
                cfg.setdefault("dataset", {})["name"] = dataset_name
                _deep_update(cfg, dataset_override)
                cfg.setdefault("model", {}).update({"name": model_name, "params": {}})
                _deep_update(cfg, model_override)
                cfg["seed"] = int(seed)
                cfg.setdefault("reporting", {})["methods"] = matrix.get("methods", ["baseline"])
                cfg = _normalize_config(cfg)
                cfg.setdefault("provenance", {})["implementation_sha256"] = implementation
                validate_methods(cfg)
                status = model_capability(task, model_name)
                if status["status"] == "incompatible":
                    raise ValueError(status["reason"])
                identifier = f"{dataset_name}__{model_name}__seed{seed}"
                cfg["reporting"].setdefault("report", {})["output_dir"] = str(root / identifier)
                inputs = [cfg["dataset"].get(k) for k in ("csv", "train_csv", "test_csv") if cfg["dataset"].get(k)]
                inputs.extend(settings['curves_npz'] for settings in cfg.get('posthoc',{}).values()
                              if isinstance(settings,dict) and settings.get('curves_npz'))
                raw = Path(cfg["dataset"].get("raw_dir", "data/raw"))
                candidates = {"hcv": raw/"uci_571/hcvdat0.csv", "meps_expenditure": raw/"meps_expenditure/h251.csv",
                              "diabetes_multiclass": raw/"diabetes/diabetic_data.csv", "diabetes_uci": raw/"diabetes/diabetic_data.csv",
                              "heart_failure_clinical": raw/"heart_failure/heart_failure_clinical_records_dataset.csv", "support2": raw/"support2/support2.csv",
                              "meps": raw/"meps"/f"h{ {'19':'181', '20':'181', '21':'192'}[str(cfg['dataset'].get('panel', '19'))] }.csv"}
                if dataset_name in candidates:
                    inputs.append(str(candidates[dataset_name]))
                for p in inputs:
                    if Path(p).exists() and str(p) not in input_hash_cache:
                        input_hash_cache[str(p)] = hashlib.sha256(Path(p).read_bytes()).hexdigest()
                source_hashes = {str(p): input_hash_cache[str(p)] for p in inputs if str(p) in input_hash_cache}
                fingerprint = hashlib.sha256((__version__ + json.dumps(cfg, sort_keys=True) + json.dumps(source_hashes, sort_keys=True)).encode()).hexdigest()
                plans.append({"id": identifier, "task": task, "dataset": dataset_name, "model": model_name,
                              "seed": seed, "fingerprint": fingerprint, **status, "config": cfg})
    return root, plans


def run_task_benchmark(path, *, dry_run=False, skip_existing=False):
    from cft.cli import cmd_report
    root, plans = plan_task_benchmark(path)
    root.mkdir(parents=True, exist_ok=True)
    (root / "plan.json").write_text(json.dumps(plans, indent=2), encoding="utf-8")
    if dry_run:
        print(f"[cft] {len(plans)} task-specific reports planned; {root / 'plan.json'}")
        return plans
    rows = []
    previous_path = root / "results.csv"
    previous = pd.read_csv(previous_path).fillna("").to_dict(orient="records") if skip_existing and previous_path.exists() else []
    for plan in plans:
        row = {k: v for k, v in plan.items() if k != "config"}
        cfg = plan["config"]
        report_dir = Path(cfg["reporting"]["report"]["output_dir"])
        existing = next((r for r in previous if r.get("fingerprint") == row["fingerprint"] and r.get("status") == "executed"), None)
        if existing and all((report_dir/name).is_file() for name in ('evidence.json','report.html','resolved_config.yaml')):
            rows.append(existing)
            continue
        if row["status"] == "missing_dependency":
            rows.append(row)
            continue
        report_dir.mkdir(parents=True, exist_ok=True)
        config_path = report_dir / "input_config.yaml"
        config_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
        try:
            bundle = cmd_report(str(config_path))
            row.update(status="executed", report=str(report_dir / "report.html"))
            baseline=next((s for s in bundle.task_analysis.get('method_status',[]) if s['method']=='baseline'),None)
            if bundle.task_analysis.get('audit_status') and baseline and baseline['status']!='executed':
                row.update(status='partial',reason=baseline.get('reason','Baseline model was not evaluated'))
            row.update({m.metric: m.value for m in bundle.overall_performance})
            states = bundle.task_analysis.get("method_status", [])
            row["posthoc_states"] = json.dumps(states, sort_keys=True)
            if any(s["status"] == "failed" for s in states):
                row.update(status="failed", reason="A postprocessor failed; baseline report and explicit method states were retained")
        except ImportError as exc:
            row.update(status='missing_dependency',reason=f'{type(exc).__name__}: {exc}')
        except Exception as exc:
            row.update(status="failed", reason=f"{type(exc).__name__}: {exc}")
        rows.append(row)
        pd.DataFrame(rows).to_csv(previous_path, index=False)
    pd.DataFrame(rows).to_csv(previous_path, index=False)
    from cft.reporting.evidence import _safe_floats_recursive
    (root / "manifest.json").write_text(json.dumps(_safe_floats_recursive(rows), indent=2, default=str, allow_nan=False), encoding="utf-8")
    table_rows = []
    for row in rows:
        link = Path(row["report"]).parent.name + "/report.html" if row.get("report") else ""
        table_rows.append("<tr>" + "".join(f"<td>{html.escape(str(row.get(k, '')))}</td>" for k in ("dataset", "model", "seed", "status", "reason")) + (f'<td><a href="{html.escape(link)}">Standard report</a></td>' if link else "<td></td>") + "</tr>")
    (root / "index.html").write_text("<!doctype html><meta charset='utf-8'><title>CFT task benchmark</title><h1>" + html.escape(plans[0]["task"] if plans else "") + " clinical benchmark</h1><p>Executed, failed and missing-dependency runs remain distinct. See results.csv for task-specific metrics.</p><table border='1'><tr><th>Dataset</th><th>Model</th><th>Seed</th><th>Status</th><th>Reason</th><th>Report</th></tr>" + "".join(table_rows) + "</table>", encoding="utf-8")
    print(f"[cft] Results: {previous_path}; index: {root / 'index.html'}")
    print("[cft] Run states: " + ", ".join(f"{status}={sum(r['status'] == status for r in rows)}" for status in ("executed", "partial", "missing_dependency", "failed")))
    if any(r["status"] == "failed" for r in rows):
        raise RuntimeError("Task benchmark contains failed runs; inspect results.csv")
    return rows
