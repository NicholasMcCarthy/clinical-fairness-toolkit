"""Clinical task UI: same resolved config and report service as the CLI."""
import copy
from pathlib import Path
import uuid
import hashlib

import pandas as pd
import streamlit as st
import yaml

from cft.runtime.benchmark import _deep_update
from cft.runtime.task_benchmark import plan_task_benchmark
from cft.tasks import DEFAULT_MODELS, SUPPORTED_MODELS, model_capability, task_type
from cft.posthoc.catalog import POSTHOC, native_methods
from cft.demo.task_defaults import clinical_example_config
from cft.utils.config import _normalize_config
from cft.utils.resources import config_path
from cft.demo.run_state import analysis_identity
from cft.utils.validation import parse_config,merge_config,validate_execution


def render_task_app():
    st.title("Clinical Fairness Toolkit")
    task = st.selectbox("Prediction task", list(DEFAULT_MODELS), format_func=lambda x: {"binary": "Binary classification", "multiclass": "Multiclass classification", "regression": "Continuous regression", "survival": "Right-censored survival"}[x])
    load_action=st.radio('Configuration loading',['Replace analysis','Merge supplied fields'],horizontal=True,key=f'load_action_{task}')
    config_upload=st.file_uploader('Load an analysis configuration (optional)',type=['yaml','yml','json'],key=f'load_analysis_{task}')
    new_config=False
    if config_upload is not None:
        try:
            loaded=parse_config(config_upload.getvalue())
            if 'task' in loaded and task_type(loaded)!=task:raise ValueError('Configuration must match the selected task')
            token=(config_upload.getvalue(),load_action)
            if st.session_state.get(f'workflow_config_{task}')!=token:
                new_config=True
                if load_action=='Replace analysis' or loaded.get('inputs',{}).get('mode'):
                    st.session_state[f'workflow_{task}']={'model':'Audit a saved model','predictions':'Audit a prediction CSV','descriptive':'Dataset-only descriptive audit'}.get(loaded.get('inputs',{}).get('mode'),'Train a baseline')
                st.session_state[f'workflow_config_{task}']=token
        except Exception as exc:st.error(str(exc));return
    workflow=st.radio('Input workflow',['Train a baseline','Audit a saved model','Audit a prediction CSV','Dataset-only descriptive audit'],key=f'workflow_{task}')
    external=workflow!='Train a baseline'
    _, plans = plan_task_benchmark(config_path(f"benchmarks/{task}.yaml"))
    datasets = list(dict.fromkeys(p["dataset"] for p in plans))
    if new_config and not external and (load_action=='Replace analysis' or loaded.get('dataset',{}).get('name') is not None):
        st.session_state[f'dataset_{task}_{workflow}']=loaded.get('dataset',{}).get('name') if loaded.get('dataset',{}).get('name') in datasets else 'custom'
    dataset = st.selectbox("Clinical / health dataset", ['custom'] if external else datasets + ["custom"],key=f'dataset_{task}_{workflow}')
    choices=list(dict.fromkeys([p['model'] for p in plans if p['dataset']==dataset]+list(SUPPORTED_MODELS[task])))
    if new_config and not external and loaded.get('model',{}).get('name') in choices:st.session_state[f'model_{task}']=loaded['model']['name']
    model = {'Audit a saved model':'external_model','Audit a prediction CSV':'external_predictions','Dataset-only descriptive audit':'descriptive'}.get(workflow) if external else st.selectbox("Model", choices, disabled=all(model_capability(task, m)["status"] != "supported" for m in choices),key=f'model_{task}')
    availability = {'status':'supported'} if external else model_capability(task,model)
    if availability["status"] != "supported":
        st.info(availability["reason"])
    key = f"task_config_{task}_{dataset}_{model}"
    cfg = copy.deepcopy(st.session_state.get(key) or clinical_example_config(task, dataset, model, plans))
    if external and key not in st.session_state:
        cfg['dataset']={'name':'custom'};cfg['metrics']={'min_group_n':30,'secondary_sensitive':[],'intersectional':[]}
        cfg['reporting']['methods']=['baseline'];cfg['features']={'include_sensitive':False};cfg['threshold']={'strategy':'fixed','value':.5}
    if config_upload is not None:
        token = (config_upload.getvalue(),load_action)
        if st.session_state.get(f"loaded_{key}") != token:
            try:
                loaded = parse_config(config_upload.getvalue())
                if 'task' in loaded and task_type(loaded) != task:
                    raise ValueError("Configuration must be a mapping for the selected task")
                cfg=_normalize_config(merge_config(cfg,loaded) if load_action=='Merge supplied fields' else {**loaded,'task':loaded.get('task',{'type':task})})
                for widget in list(st.session_state):
                    if widget.startswith((key+'_',f'context_{key}_',f'attest_{key}_')) or widget in {f'target_{task}',f'attr_{task}',f'duration_{task}',f'group_{task}',f'predictors_{task}',f'additional_{task}',f'unit_{task}',f'horizon_{task}'}:del st.session_state[widget]
                for field, value in cfg.get("reporting", {}).get("project", {}).items():
                    st.session_state[f"context_{key}_{field}"] = '' if value is None else str(value)
                for field, value in cfg.get("reporting", {}).get("attestations", {}).items():
                    st.session_state[f"attest_{key}_{field}"] = '' if value is None else str(value)
                st.session_state[f"loaded_{key}"] = token
            except Exception as exc:
                st.error(str(exc))
                return
    session = st.session_state.setdefault("task_session", uuid.uuid4().hex)
    folder = Path("outputs/demo").resolve() / session / task / hashlib.sha256(key.encode()).hexdigest()[:16]
    if external:
        from cft.demo.external_inputs import external_controls
        try:
            if not external_controls(cfg,task,{'Audit a saved model':'model','Audit a prediction CSV':'predictions','Dataset-only descriptive audit':'descriptive'}[workflow],folder,key):return
        except ValueError as exc:st.error(str(exc));return
    elif dataset == "custom":
        cfg.pop('inputs',None)
        uploaded = st.file_uploader("Dataset CSV", type=["csv"], key=f"csv_{task}")
        existing=(cfg['dataset'].get('csv') or cfg['dataset'].get('train_csv')) if cfg['dataset'].get('name')=='custom' else None
        if uploaded is None and not (existing and Path(existing).is_file()):
            st.caption("Select an outcome and audit columns after supplying the CSV, or choose a clinical example.")
            return
        content=uploaded.getvalue() if uploaded is not None else Path(existing).read_bytes()
        import io
        frame = pd.read_csv(io.BytesIO(content))
        outcome_role='event' if task=='survival' else 'label'
        if new_config:
            if cfg['dataset'].get(outcome_role) in frame:st.session_state[f'target_{task}']=cfg['dataset'][outcome_role]
            if cfg['dataset'].get('sensitive_attr') in frame:st.session_state[f'attr_{task}']=cfg['dataset']['sensitive_attr']
        target_options=[None]+list(frame)
        target = st.selectbox("Observed outcome", target_options, index=target_options.index(cfg['dataset'][outcome_role]) if cfg['dataset'].get(outcome_role) in frame else 0,key=f"target_{task}",format_func=lambda c:c or 'Not supplied')
        audit_options=[None]+[c for c in frame if c!=target]
        sensitive = st.selectbox("Primary sensitive attribute", audit_options,index=audit_options.index(cfg['dataset']['sensitive_attr']) if cfg['dataset'].get('sensitive_attr') in audit_options else 0,key=f"attr_{task}")
        additional = st.multiselect("Additional audit attributes", [c for c in frame if c not in (target, sensitive)],default=[c for c in cfg['dataset'].get('extra_attributes',[]) if c in frame and c not in (target,sensitive)],key=f'additional_{task}')
        duration_options=[None]+[c for c in frame if c not in (target,sensitive)]
        duration = st.selectbox("Observed follow-up duration",duration_options,index=duration_options.index(cfg['dataset']['duration']) if cfg['dataset'].get('duration') in duration_options else 0,key=f'duration_{task}') if task == "survival" else None
        group_options=["None"]+[c for c in frame if c not in (target,sensitive,duration)]
        group=st.selectbox("Patient / household identifier for grouped splits",group_options,index=group_options.index(cfg['dataset']['group_id']) if cfg['dataset'].get('group_id') in group_options else 0,key=f'group_{task}')
        excluded = {target, sensitive, duration, group, cfg['dataset'].get('sample_weight'), *additional}
        predictors = st.multiselect("Model predictors", [c for c in frame if c not in excluded], default=[c for c in cfg['dataset'].get('predictor_columns',cfg.get('features',{}).get('predictor_columns',list(frame))) if c in frame and c not in excluded],key=f'predictors_{task}')
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / ("input_"+hashlib.sha256(content).hexdigest()[:16]+".csv")
        path.write_bytes(content)
        cfg["dataset"].update({"name": "custom", "csv": str(path), "train_csv": str(path), "label": target, "sensitive_attr": sensitive,
                          "extra_attributes": additional, "predictor_columns": predictors})
        retained=set(predictors)|excluded
        cfg["dataset"]["drop_columns"] = [c for c in frame if c not in retained]
        cfg["features"]["audit_only"] = additional
        if group != "None":
            cfg["dataset"]["group_id"] = group
        else:cfg['dataset'].pop('group_id',None)
        cfg["metrics"]["secondary_sensitive"] = additional
        cfg["metrics"]["intersectional"] = [[sensitive, a] for a in additional]
        if task == "survival":
            cfg["dataset"].update(duration=duration, event=target, landmark_days=0)
            units=list(dict.fromkeys([cfg['dataset'].get('time_unit') or 'days','days','weeks','months','years']))
            cfg["dataset"]["time_unit"] = st.selectbox("Duration and horizon units", units,key=f'unit_{task}')
            cfg["features"] = {"include_sensitive": False, "predictor_columns": predictors}
            horizon = st.number_input("Evaluation horizon (same units as duration)", min_value=.001, value=float(cfg['metrics'].get('primary_horizon',365.)),key=f'horizon_{task}')
            old_primary=cfg['metrics'].get('primary_horizon');extras=[h for h in cfg['metrics'].get('horizons',[]) if h!=old_primary]
            extra_text=st.text_input('Additional evaluation horizons (comma separated)',value=','.join(map(str,extras)),key=f'{key}_native_extra_horizons')
            try:extra_horizons=[float(h.strip()) for h in extra_text.split(',') if h.strip()]
            except ValueError:st.error('Evaluation horizons must be numeric');return
            cfg["metrics"].update(horizons=list(dict.fromkeys([horizon]+extra_horizons)), primary_horizon=horizon)
    elif not external:cfg.pop('inputs',None)
    with st.expander("Dataset context and user attestations (optional)", expanded=False):
        project = cfg.setdefault("reporting", {}).setdefault("project", {})
        for field, label in [("name", "Report name"), ("intended_use", "Intended use"), ("target_population", "Target population"), ("clinical_setting", "Clinical setting"), ("prediction_horizon", "Prediction horizon and origin"), ("decision_consequence", "Decision consequences")]:
            original=project.get(field);widget=f'context_{key}_{field}';display='' if original is None else str(original)
            text=st.text_area(label,key=widget,**({} if widget in st.session_state else {'value':display}))
            project[field]=original if text==display else text
        attestations = cfg["reporting"].setdefault("attestations", {})
        for field in ("ethics_approval", "data_availability_statement", "missingness_policy", "prediction_origin", "audit_group_definitions"):
            original=attestations.get(field);widget=f'attest_{key}_{field}';display='' if original is None else str(original)
            text=st.text_area(field.replace('_',' ').capitalize(),key=widget,**({} if widget in st.session_state else {'value':display}))
            attestations[field]=original if text==display else text
    if task != "binary":
        available = ['baseline']+native_methods(task)
        if task == 'survival' and cfg.get('posthoc',{}).get('survival_equisurv',{}).get('curves_npz'):
            available.append('survival_equisurv')
        selected = cfg['reporting'].get('methods', ['baseline'])
        invalid = [m for m in selected if m not in available]
        if invalid:
            st.error('The loaded configuration requests incompatible methods: '+', '.join(invalid))
            return
        cfg['reporting']['methods'] = st.multiselect('Post-processing comparisons', available, default=selected,
            format_func=lambda m: 'Baseline' if m == 'baseline' else POSTHOC[m]['label'],disabled=workflow=='Dataset-only descriptive audit')
        if 'baseline' not in cfg['reporting']['methods']:
            cfg['reporting']['methods'].insert(0, 'baseline')
        st.caption('Optional research comparisons fit validation only. Data support and assumptions determine which methods can execute.')
        if 'survival_csd' in cfg['reporting']['methods']:
            settings = cfg.setdefault('posthoc', {}).setdefault('survival_csd', {})
            settings['allow_linear_tail'] = st.checkbox('Allow modelled linear survival tails for CSD', value=settings.get('allow_linear_tail', False))
            st.caption('Tail extrapolation is a modelling assumption. Without it, unsupported survival quantiles produce an explicit incompatible status.')
    else:
        from cft.tasks import BINARY_POSTHOC
        cfg["reporting"]["methods"] = st.multiselect("Software-validated binary comparison methods", ["baseline"]+list(BINARY_POSTHOC), default=cfg['reporting'].get('methods',['baseline']),disabled=workflow=='Dataset-only descriptive audit')
        st.caption('AIF360 comparisons require an explicit reference_group in reporting.method_configs; load a complete comparison configuration or set that field before running.')
    cfg["reporting"]["report"]["output_dir"] = str(folder)
    availability = availability if external else model_capability(task, cfg["model"]["name"])
    if external and cfg['inputs']['mode']=='model' and cfg['inputs'].get('model_file') and cfg['inputs'].get('trusted_model') is not True:
        availability={'status':'untrusted_model'}
    st.caption('Dataset-only audit: no model is evaluated.' if workflow=='Dataset-only descriptive audit' else f"Configured model: {cfg['model']['name']}")
    st.session_state[key] = cfg
    try:validate_execution(_normalize_config(cfg))
    except ValueError as exc:st.error(str(exc));return
    identity=analysis_identity(cfg)
    ready=st.session_state.get(f'ready_{key}')
    if ready and (not isinstance(ready,dict) or ready.get('identity')!=identity):
        st.session_state.pop(f'ready_{key}',None)
    st.download_button("Save full modular configuration", yaml.safe_dump(cfg, sort_keys=False), file_name=f"cft_{task}.yaml", mime="application/yaml")
    if st.button("Generate standard clinical report", disabled=availability["status"] != "supported"):
        from cft.cli import cmd_report
        run_folder=folder/'runs'/uuid.uuid4().hex
        run_folder.mkdir(parents=True, exist_ok=True)
        run_cfg=copy.deepcopy(cfg)
        run_cfg['reporting']['report']['output_dir']=str(run_folder)
        path = run_folder / "config.yaml"
        path.write_text(yaml.safe_dump(run_cfg, sort_keys=False), encoding="utf-8")
        try:
            with st.spinner("Calculating the clinical fairness audit"):
                result=cmd_report(str(path))
            st.session_state[f"ready_{key}"] = {'directory':str(run_folder),'identity':identity,'audit_status':result.task_analysis.get('audit_status'),'coverage':result.task_analysis.get('coverage',{})}
        except Exception as exc:
            st.error(str(exc))
    if st.session_state.get(f"ready_{key}"):
        state=st.session_state[f'ready_{key}']
        if state.get('audit_status')=='partial':st.warning('Partial audit generated. Unavailable metrics and reasons are included in the report.')
        elif state.get('audit_status')=='descriptive':st.info('Dataset-only descriptive report generated; no model was evaluated.')
        generated = Path(st.session_state[f"ready_{key}"]['directory'])
        st.download_button("Download standard HTML report", (generated / "report.html").read_bytes(), file_name=f"cft_{task}_report.html", mime="text/html")
        if st.button("Prepare matching PDF"):
            try:
                from cft.reporting.pdf import export_pdf
                pdf = export_pdf(generated / "report.html")
            except (ImportError, RuntimeError) as exc:
                st.info(str(exc))
        if (generated/'report.pdf').exists():
            st.download_button("Download PDF", (generated/'report.pdf').read_bytes(), file_name=f"cft_{task}_report.pdf", mime="application/pdf")
