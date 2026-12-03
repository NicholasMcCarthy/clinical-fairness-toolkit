from __future__ import annotations

# pyright: reportGeneralTypeIssues=false, reportAttributeAccessIssue=false, reportCallIssue=false, reportArgumentType=false, reportAssignmentType=false

import argparse
from typing import Any, Dict, List, Optional, Tuple

from .datasets.registry import FOLKTABLES_ALIASES, load_dataset
from .methods.catalog import METHODS, method_family, normalize_method_config
from .datasets.processed import write_processed
from .runtime import benchmark as runtime_benchmark
from .runtime import run as runtime_run
from .runtime import summarize as runtime_summarize
from .utils.config import load_config


def _default_base_cfg() -> Dict[str, Any]:
    return runtime_benchmark._default_base_cfg()


def _parse_entry(entry: Any) -> Tuple[str, Dict[str, Any]]:
    return runtime_benchmark._parse_entry(entry)


def _parse_method_entry(entry: Any) -> Tuple[str, Dict[str, Any]]:
    return runtime_benchmark._parse_method_entry(entry)


def _deep_update(target: Dict[str, Any], updates: Dict[str, Any]) -> Dict[str, Any]:
    return runtime_benchmark._deep_update(target, updates)


def _load_benchmark_config(path: str) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    return runtime_benchmark._load_benchmark_config(path)


def _write_tmp_cfg(cfg: Dict[str, Any]) -> str:
    return runtime_benchmark._write_tmp_cfg(cfg)


def _serialize_method_params(params: Dict[str, Any]) -> str:
    return runtime_summarize._serialize_method_params(params)


def _run_one(cfg: Dict[str, Any], method: str):
    return runtime_run._run_one(
        cfg,
        method,
        normalize_method_config_fn=normalize_method_config,
        method_family_fn=method_family,
    )


def cmd_run(config_path: str, method: str) -> None:
    from .tasks import task_type
    cfg = load_config(config_path).raw
    if "task" in cfg:
        from .tasks import validate_methods
        cfg.setdefault("method", {})["name"] = method
        cfg.setdefault("reporting", {})["methods"] = [method]
        validate_methods(cfg)
    if task_type(cfg) != "binary":
        cfg.setdefault("method", {})["name"] = method
        cfg.setdefault("reporting", {})["methods"] = [method]
        from .runtime.task_audit import generate_task_report
        if task_type(cfg) == "survival":
            from .reporting.survival import generate_survival_report
            return generate_survival_report(cfg)
        return generate_task_report(cfg)
    runtime_run.cmd_run(
        config_path,
        method,
        methods_set=METHODS,
        normalize_method_config_fn=normalize_method_config,
        method_family_fn=method_family,
    )


def _make_run_benchmark_matrix(n_jobs: Optional[int], skip_existing: bool):
    def _runner(base_cfg: Dict[str, Any], matrix: Dict[str, Any]) -> None:
        runtime_benchmark._run_benchmark_matrix(
            base_cfg,
            matrix,
            cmd_run_fn=cmd_run,
            write_tmp_cfg_fn=_write_tmp_cfg,
            n_jobs=n_jobs,
            skip_existing=skip_existing,
        )

    return _runner


def cmd_benchmark(
    config_path: Optional[str],
    datasets: Optional[List[str]],
    models: Optional[List[str]],
    methods: Optional[List[str]],
    seeds: Optional[List[int]],
    method_param_kv: Optional[List[str]] = None,
    include_sensitive_flag: Optional[str] = None,
    n_jobs: Optional[int] = None,
    skip_existing: bool = False,
    dry_run: bool = False,
) -> None:
    import yaml
    from pathlib import Path
    if config_path is None and not datasets:
        from .utils.resources import config_path as default_config
        config_path = str(default_config('benchmarks/binary.yaml'))
    if config_path:
        specification = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
        if "task" in specification.get("base", {}):
            from .runtime.task_benchmark import run_task_benchmark
            return run_task_benchmark(config_path, dry_run=dry_run, skip_existing=skip_existing)
    if dry_run:
        raise ValueError("--dry-run requires a task-specific benchmark config")
    runtime_benchmark.cmd_benchmark(
        config_path,
        datasets,
        models,
        methods,
        seeds,
        method_param_kv,
        include_sensitive_flag,
        run_benchmark_matrix_fn=_make_run_benchmark_matrix(n_jobs, skip_existing),
    )


def cmd_summarize(outputs_dir: str, out_csv: str, aggregate_out: Optional[str]) -> None:
    runtime_summarize.cmd_summarize(outputs_dir, out_csv, aggregate_out)


def cmd_report(
    config_path: Optional[str] = None,
    *,
    framework: Optional[List[str]] = None,
    output_dir: Optional[str] = None,
    pdf: bool = False,
    overrides: Optional[Dict[str, Any]] = None,
) -> None:
    """Generate a clinical fairness evidence report.

    Runs baseline and configured mitigation methods, builds an
    EvidenceBundle, maps evidence to requested framework profiles,
    and writes HTML + JSON artefacts.
    """
    from .reporting.evidence import (
        build_evidence_bundle,
        map_evidence_to_framework,
    )
    from .reporting.render import render_html_report, write_report_outputs

    # Apply role overrides before defaults: a context-only config must not acquire
    # a native-training threshold strategy before --model/--predictions is known.
    if config_path:
        from .utils.validation import read_config
        cfg=read_config(config_path)
    else:cfg={}
    if overrides:
        from .utils.validation import merge_config
        cfg=merge_config(cfg,overrides)
    from .utils.config import _normalize_config
    cfg=_normalize_config(cfg)
    if cfg.get('inputs',{}).get('mode')=='descriptive' and not cfg['inputs'].get('evaluation_csv'):
        cfg['inputs']['evaluation_csv']=cfg['dataset'].get('csv') or cfg['dataset'].get('train_csv')
    from .utils.validation import validate_execution
    validate_execution(cfg)
    from .utils.resources import implementation_sha256
    cfg.setdefault('provenance',{})['implementation_sha256']=implementation_sha256()
    reporting_cfg = cfg.get("reporting", {})
    def finish(bundle):
        if bundle.task_analysis.get('audit_status') in ('partial','descriptive'):
            coverage=bundle.task_analysis.get('coverage',{})
            print(f"[cft report] {bundle.task_analysis['audit_status']} audit: {bundle.n_test} records; {coverage.get('paired_rows',0)} usable outcome/prediction pairs. See report for availability and reasons.")
        if pdf:
            from pathlib import Path
            from .reporting.pdf import export_pdf
            folder = output_dir or cfg.get("reporting", {}).get("report", {}).get("output_dir", "outputs/reports")
            export_pdf(Path(folder) / "report.html")
        return bundle

    inputs=cfg.get('inputs')
    if inputs:
        if not isinstance(inputs,dict) or inputs.get('mode') not in ('train','model','predictions','descriptive'):
            raise ValueError('Nonempty inputs require an explicit mode: train, model, predictions or descriptive; no implicit training fallback is allowed')
        if inputs['mode']=='train' and set(inputs)-{'mode'}:
            raise ValueError('Native training input roles belong under dataset; external model/prediction inputs require their own mode')
    if cfg.get('inputs',{}).get('mode') in ('model','predictions','descriptive'):
        from .runtime.external_audit import generate_external_report
        return finish(generate_external_report(cfg,framework=framework,output_dir=output_dir))

    from .tasks import task_type, validate_methods
    task = task_type(cfg)
    # A custom training request with insufficient outcome roles cannot fit a
    # baseline. Preserve the cohort in a clearly marked descriptive partial audit.
    if cfg['dataset'].get('name')=='custom':
        source=cfg['dataset'].get('csv') or cfg['dataset'].get('train_csv')
        if source:
            import pandas as pd
            table=pd.read_csv(source,dtype=cfg['dataset'].get('dtypes'))
            required=['duration','event'] if task=='survival' else ['label']
            required.append('sensitive_attr')
            missing=[k for k in required if not cfg['dataset'].get(k) or cfg['dataset'][k] not in table or table[cfg['dataset'][k]].isna().any()]
            if task=='survival' and not cfg.get('features',{}).get('predictor_columns'):missing.append('explicit survival predictors')
            if table.empty:missing.append('nonempty cohort')
            if missing:
                from .runtime.external_audit import generate_external_report
                import copy
                partial=copy.deepcopy(cfg)
                partial['inputs']={'mode':'descriptive','evaluation_csv':source,'training_unavailable_reason':'Baseline training was not performed: missing/incomplete '+', '.join(missing)+'.'}
                return finish(generate_external_report(partial,framework=framework,output_dir=output_dir))
    if "task" in cfg:
        validate_methods(cfg)
    if task == "survival":
        from .reporting.survival import generate_survival_report
        return finish(generate_survival_report(cfg, framework=framework, output_dir=output_dir))
    if task in ("multiclass", "regression"):
        from .runtime.task_audit import generate_task_report
        return finish(generate_task_report(cfg, framework=framework, output_dir=output_dir))

    # Determine frameworks
    frameworks = framework or [
        f if isinstance(f, str) else f.get("id", f)
        for f in reporting_cfg.get("frameworks", ["tripod_ai"])
    ]

    # Determine output directory
    report_cfg = reporting_cfg.get("report", {})
    out_dir = output_dir or report_cfg.get("output_dir", "outputs/reports")

    # Determine methods to evaluate
    method_names = reporting_cfg.get("methods", ["baseline"])
    if "baseline" not in method_names:
        method_names = ["baseline"] + list(method_names)
    method_configs = reporting_cfg.get("method_configs", {})

    print(f"[cft report] Running {len(method_names)} methods: {method_names}")
    print(f"[cft report] Frameworks: {frameworks}")

    # Run baseline first
    baseline_cfg = dict(cfg)
    baseline_cfg["method"] = {"name": "baseline", "params": {}}
    baseline_metrics, baseline_preds = _run_one(baseline_cfg, "baseline")
    print(f"[cft report] baseline: AUROC={baseline_metrics['test'].get('auroc', 'N/A'):.4f}")

    # Run additional methods and collect results
    methods_results: List[tuple] = [
        ("baseline", baseline_metrics, baseline_preds),
    ]
    method_states = [{"method":"baseline", "status":"executed", "reason":""}]
    for m_name in method_names:
        if m_name == "baseline":
            continue
        m_params = dict(method_configs.get(m_name, {}))
        m_cfg = dict(cfg)
        m_cfg["method"] = {"name": m_name, "params": m_params}
        try:
            m_metrics, m_preds = _run_one(m_cfg, m_name)
            methods_results.append((m_name, m_metrics, m_preds))
            method_states.append({"method":m_name, "status":"executed", "reason":"",
                                  "params":m_metrics.get("method_params", {})})
            if m_metrics.get('test',{}).get('collapse_all_positive') or m_metrics.get('test',{}).get('collapse_all_negative'):
                method_states[-1]['warnings'] = ['Every evaluated/retained patient receives the same decision; zero parity gaps can reflect decision collapse. Inspect sensitivity, specificity and coverage together.']
            auroc = m_metrics['test'].get('auroc')
            auroc_str = f"{auroc:.4f}" if auroc is not None else "N/A"
            print(f"[cft report] {m_name}: AUROC={auroc_str}")
        except Exception as exc:
            if "task" in cfg:
                from .posthoc.common import IncompatiblePostprocessor
                state = "incompatible" if isinstance(exc, IncompatiblePostprocessor) else "missing_dependency" if isinstance(exc, ImportError) else "failed"
                method_states.append({"method":m_name, "status":state, "reason":f"{type(exc).__name__}: {exc}"})
            print(f"[cft report] WARNING: {m_name} {state if 'task' in cfg else 'failed'}: {exc}")

    # Build evidence bundle from baseline run
    bundle = build_evidence_bundle(
        baseline_metrics,
        baseline_preds,
        cfg,
        reporting_cfg=reporting_cfg,
        methods_results=methods_results,
    )
    if "task" in cfg:
        from .reporting.notes import add_note, method_note
        bundle.task_analysis["method_status"] = method_states
        for state in method_states:
            if state["status"] != "executed":
                text = f"{state['method']}: {state['status']}: {state['reason']}"
                bundle.warnings.append(text)
                add_note(bundle,'method_use','status.'+state['method'],'limitations',text,'method_execution',severity='warning')
            for warning in state.get("params", {}).get("upstream_warnings", []):
                text=f"{state['method']}: {warning}"
                bundle.warnings.append(text)
                add_note(bundle,'method_use','upstream.'+state['method']+warning,'limitations',text,'upstream_method',severity='warning')
            for warning in state.get('warnings',[]):
                text=f"{state['method']}: {warning}"
                bundle.warnings.append(text)
                add_note(bundle,'data_warning','decisions.'+state['method'],'limitations',text,'evaluated_decisions',severity='warning')
        if any(m.get('test',{}).get('n_deferred',0)>0 for _,m,_ in methods_results):
            method_note(bundle,'deferral')

    # Map evidence to framework profiles
    for fw_id in frameworks:
        try:
            fw_items = map_evidence_to_framework(bundle, fw_id)
            bundle.framework_evidence_maps[fw_id] = fw_items
        except ValueError as exc:
            print(f"[cft report] WARNING: Framework {fw_id}: {exc}")

    # Render HTML report (using first framework for the inline map)
    primary_framework = frameworks[0] if frameworks else "tripod_ai"
    fw_items_for_render = bundle.framework_evidence_maps.get(primary_framework, [])
    html = render_html_report(
        bundle,
        framework_items=fw_items_for_render,
        framework_id=primary_framework,
    )

    # Write outputs
    artefacts = write_report_outputs(out_dir, bundle, html)
    print(f"[cft report] Report written to {out_dir}/")
    for name, path in artefacts.items():
        print(f"  {name}: {path}")
    return finish(bundle)


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="cft")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_dl = sub.add_parser("download", help="Download and preprocess datasets")
    p_dl.add_argument("--dataset", required=True)
    p_dl.add_argument("--raw-dir", default="data/raw")
    p_dl.add_argument("--processed-dir", default="data/processed")
    p_dl.add_argument("--sensitive-attr", default=None)
    p_dl.add_argument("--label", default=None)
    p_dl.add_argument("--seed", type=int, default=42)
    p_dl.add_argument("--force", action="store_true", help="Rebuild processed parquet files from raw even if they already exist")

    p_run = sub.add_parser("run", help="Run one experiment")
    p_run.add_argument("--config", required=True)
    p_run.add_argument("--method", required=True)

    p_bm = sub.add_parser("benchmark", help="Run benchmark matrix")
    p_bm.add_argument("--config", help="Benchmark YAML config", default=None)
    p_bm.add_argument("--datasets", nargs="+", help="Datasets (if not using --config)")
    p_bm.add_argument("--models", nargs="+", help="Models (if not using --config)")
    p_bm.add_argument("--methods", nargs="+", help="Methods (if not using --config)")
    p_bm.add_argument("--seeds", nargs="+", type=int, default=None, help="Seeds (if not using --config)")
    p_bm.add_argument("--method-param", action="append", default=None, help="Override method params for ad-hoc runs (key=value, repeatable)")
    p_bm.add_argument("--include-sensitive", default=None, help="Set include_sensitive for ad-hoc runs (true/false)")
    p_bm.add_argument("--jobs", "-j", type=int, default=None, help="Parallel worker processes (default: CPU-1, or $CFT_N_JOBS). 1 = serial.")
    p_bm.add_argument("--skip-existing", action="store_true", help="Skip runs whose run_id already has metrics.json (resumable benchmarks)")
    p_bm.add_argument("--dry-run", action="store_true", help="Validate and write a task-specific benchmark plan without fitting models")

    p_sum = sub.add_parser("summarize", help="Aggregate runs to a CSV")
    p_sum.add_argument("--outputs", required=True)
    p_sum.add_argument("--out", required=True)
    p_sum.add_argument("--aggregate-out", default=None, help="Optional aggregated summary CSV")

    p_rpt = sub.add_parser("report", help="Generate a clinical fairness evidence report")
    p_rpt.add_argument("--config", help="Modular analysis/context configuration YAML")
    p_rpt.add_argument('--task',choices=['binary','multiclass','regression','survival'])
    p_rpt.add_argument('--model',dest='model_file',help='Frozen fitted .pkl/.pickle/.joblib model or pipeline')
    p_rpt.add_argument('--model-output',choices=['auto','risk_score'],help='Explicit survival rank-score contract for models without probability curves')
    p_rpt.add_argument('--baseline-model',help='Task-compatible model name when training from a dataset')
    p_rpt.add_argument('--data',help='Prepared evaluation CSV; no automatic split or preprocessing fit')
    p_rpt.add_argument('--describe','--dataset-only',action='store_true',help='Dataset-only descriptive audit, without training/evaluating a model')
    p_rpt.add_argument('--predictions',help='Prepared evaluation CSV containing outcomes, audit columns and predictions')
    p_rpt.add_argument('--trust-model',action='store_true',help='Acknowledge that loading the supplied pickle/joblib can execute code')
    p_rpt.add_argument('--calibration-data',help='Separate CSV for fitting requested postprocessors')
    p_rpt.add_argument('--censoring-reference',help='Separate duration/event CSV for survival IPCW')
    p_rpt.add_argument('--outcome')
    p_rpt.add_argument('--sensitive-attr')
    p_rpt.add_argument('--audit-attributes',nargs='+')
    p_rpt.add_argument('--predictors',nargs='+')
    p_rpt.add_argument('--group-id')
    p_rpt.add_argument('--prediction-column')
    p_rpt.add_argument('--decision-column',help='Class decisions, without claiming they are probabilities')
    p_rpt.add_argument('--risk-score-column',help='Survival ranking, without converting scores to probabilities')
    p_rpt.add_argument('--risk-score-direction',choices=['higher_risk','lower_risk'])
    p_rpt.add_argument('--probability-columns',nargs='+')
    p_rpt.add_argument('--classes',nargs='+',help='Class labels in probability-column order')
    p_rpt.add_argument('--positive-class')
    p_rpt.add_argument('--duration')
    p_rpt.add_argument('--event')
    p_rpt.add_argument('--time-unit')
    p_rpt.add_argument('--horizons',nargs='+',type=float)
    p_rpt.add_argument('--primary-horizon',type=float)
    p_rpt.add_argument('--survival-column',action='append',help='TIME:COLUMN containing S(TIME); repeat per horizon/grid point')
    p_rpt.add_argument('--risk-column',action='append',help='TIME:COLUMN containing event risk 1-S(TIME); repeat per horizon')
    p_rpt.add_argument("--framework", nargs="+", default=None, help="Framework profile(s) to generate (e.g. tripod_ai)")
    p_rpt.add_argument("--output", default=None, help="Output directory for report artefacts")
    p_rpt.add_argument("--pdf", action="store_true", help="Also export matching PDF using optional WeasyPrint")

    p_cc = sub.add_parser("create-config", help="Interactively build a report config YAML")
    p_cc.add_argument("--output", "-o", required=True, help="Path to write the config YAML")
    p_validate=sub.add_parser('validate-config',help='Validate a modular YAML/JSON configuration without fitting or loading models')
    p_validate.add_argument('config')
    p_validate.add_argument('--execution',action='store_true',help='Also check static execution bindings and report missing evidence roles')

    return p.parse_args()


def cmd_download(
    dataset: str,
    *,
    raw_dir: str,
    processed_dir: str,
    sensitive_attr: Optional[str],
    label: Optional[str],
    seed: int,
    force: bool = False,
) -> None:
    dataset_cfg: Dict[str, Any] = {"processed_dir": processed_dir}
    if sensitive_attr is not None:
        dataset_cfg["sensitive_attr"] = sensitive_attr
    if label is not None:
        dataset_cfg["label"] = label
    if force:
        dataset_cfg["force_rebuild"] = True
    ds = load_dataset(dataset, raw_dir=raw_dir, seed=seed, dataset_cfg=dataset_cfg)
    ds_name = dataset.lower()
    canonical = FOLKTABLES_ALIASES.get(ds_name, ds_name)
    write_processed(processed_dir, canonical, ds)


def _main() -> None:
    args = _parse_args()
    if args.cmd=='validate-config':
        import json
        from .utils.validation import read_config,validate_execution
        from .utils.config import _normalize_config
        cfg=read_config(args.config)
        missing=validate_execution(_normalize_config(cfg)) if args.execution else []
        print(json.dumps({'schema_version':cfg['schema_version'],'status':'partial' if missing else 'valid','missing_evidence':missing},indent=2))
        return
    if args.cmd == "download":
        cmd_download(
            args.dataset,
            raw_dir=args.raw_dir,
            processed_dir=args.processed_dir,
            sensitive_attr=args.sensitive_attr,
            label=args.label,
            seed=args.seed,
            force=bool(getattr(args, "force", False)),
        )
        return
    if args.cmd == "run":
        cmd_run(args.config, args.method)
        return
    if args.cmd == "benchmark":
        cmd_benchmark(
            args.config,
            args.datasets,
            args.models,
            args.methods,
            args.seeds,
            args.method_param,
            args.include_sensitive,
            n_jobs=args.jobs,
            skip_existing=args.skip_existing,
            dry_run=args.dry_run,
        )
        return
    if args.cmd == "summarize":
        cmd_summarize(args.outputs, args.out, args.aggregate_out)
        return
    if args.cmd == "report":
        if not args.config and not args.task:raise ValueError('Supply --config or --task and explicit input roles')
        if args.predictions and (args.model_file or args.data):raise ValueError('Use --predictions or --model plus --data')
        if args.baseline_model and (args.model_file or args.predictions):raise ValueError('--baseline-model is for training; do not combine it with frozen model/prediction inputs')
        if args.describe and (args.model_file or args.predictions or args.baseline_model):raise ValueError('--describe uses a dataset only; do not combine it with a model/prediction workflow')
        overrides={}
        if args.task:overrides['task']={'type':args.task}
        inputs={}
        if args.describe:
            if args.data:inputs.update(mode='descriptive',evaluation_csv=args.data)
            else:inputs['mode']='descriptive'
        elif args.predictions:inputs.update(mode='predictions',evaluation_csv=args.predictions)
        elif args.model_file:inputs.update(mode='model',model_file=args.model_file)
        if args.data and args.model_file:inputs['evaluation_csv']=args.data
        if args.trust_model:inputs['trusted_model']=True
        if args.model_output:inputs['model_output']=args.model_output
        for source,target in [('calibration_data','calibration_csv'),('censoring_reference','reference_csv'),('prediction_column','prediction_column'),('probability_columns','probability_columns'),('classes','classes'),('positive_class','positive_class'),('decision_column','decision_column'),('risk_score_column','risk_score_column'),('risk_score_direction','risk_score_direction')]:
            value=getattr(args,source)
            if value is not None:inputs[target]=value
        if args.survival_column:
            inputs['survival_columns']={float(s.split(':',1)[0]):s.split(':',1)[1] for s in args.survival_column}
        if args.risk_column:
            inputs['risk_columns']={float(s.split(':',1)[0]):s.split(':',1)[1] for s in args.risk_column}
        if inputs:overrides['inputs']=inputs
        dataset={}
        if args.data and not args.model_file and not args.describe:
            dataset.update(name='custom',csv=args.data,train_csv=args.data)
            overrides['features']={'include_sensitive':False,'audit_only':args.audit_attributes or []}
            if args.task=='survival':
                if args.predictors:overrides['features']['predictor_columns']=args.predictors
                overrides['threshold']={'strategy':'fixed','value':.5}
        if args.baseline_model:overrides['model']={'name':args.baseline_model,'params':{}}
        for source,target in [('outcome','label'),('sensitive_attr','sensitive_attr'),('audit_attributes','extra_attributes'),('predictors','predictor_columns'),('group_id','group_id'),('duration','duration'),('event','event'),('time_unit','time_unit')]:
            value=getattr(args,source)
            if value is not None:dataset[target]=value
        if dataset:overrides['dataset']=dataset
        metrics={}
        if args.audit_attributes:
            metrics['secondary_sensitive']=args.audit_attributes
            if args.sensitive_attr:metrics['intersectional']=[[args.sensitive_attr,a] for a in args.audit_attributes]
        for source in ['horizons','primary_horizon']:
            if getattr(args,source) is not None:metrics[source]=getattr(args,source)
        if metrics:overrides['metrics']=metrics
        cmd_report(args.config, framework=args.framework, output_dir=args.output, pdf=args.pdf,overrides=overrides)
        return
    if args.cmd == "create-config":
        from .reporting.config_wizard import run_wizard

        run_wizard(args.output)
        return
    raise RuntimeError(f"Unknown cmd: {args.cmd}")


def main() -> None:
    from .utils.validation import ConfigurationError
    try:return _main()
    except ConfigurationError as exc:
        import sys
        print(str(exc),file=sys.stderr)
        raise SystemExit(2)


if __name__ == "__main__":main()
