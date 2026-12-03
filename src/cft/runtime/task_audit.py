"""Multiclass and continuous-regression baseline evidence service (CLI and UI)."""
from datetime import datetime, timezone
import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, f1_score, log_loss, mean_absolute_error, mean_squared_error, r2_score, roc_auc_score

from cft.datasets.task_data import load_task_data
from cft.reporting.evidence import EvidenceBundle, MetricEstimate, SubgroupAnalysis, _software_environment, map_evidence_to_framework, _add_descriptive_small_group_gaps
from cft.reporting.render import render_html_report, write_report_outputs
from cft.tasks import model_capability, task_type, validate_methods
from cft.utils.features import build_preprocessor, transform


def _mean(values, weights=None):
    return float(np.average(values, weights=weights))


def regression_metrics(y, prediction, weights=None):
    residual = prediction - y
    return {"mae": float(mean_absolute_error(y, prediction, sample_weight=weights)),
            "rmse": float(mean_squared_error(y, prediction, sample_weight=weights) ** .5),
            "mean_residual": _mean(residual, weights), "mean_prediction": _mean(prediction, weights),
            "mean_outcome": _mean(y, weights),
            "r2": float(r2_score(y, prediction, sample_weight=weights)) if len(y) > 1 and np.ptp(y) > 0 else None}


def class_metrics(y, probability, chosen, label, weights=None):
    positive, selected = y == label, chosen == label
    w = np.ones(len(y)) if weights is None else weights
    def rate(mask, denominator):
        total = w[denominator].sum()
        return float(w[mask].sum() / total) if total else None
    return {"tpr": rate(positive & selected, positive), "fpr": rate(~positive & selected, ~positive),
            "tnr": rate(~positive & ~selected, ~positive), "precision": rate(positive & selected, selected),
            "pos_rate": _mean(selected, w), "accuracy": _mean(chosen == y, w),
            "brier": _mean((positive.astype(float) - probability) ** 2, w)}


def _range(groups, metric):
    values = [g[metric] for g in groups if g.get(metric) is not None and np.isfinite(g[metric])]
    return float(max(values) - min(values)) if len(values) >= 2 else None


def generate_task_report(cfg, *, framework=None, output_dir=None):
    task = task_type(cfg)
    if task not in ("regression", "multiclass"):
        raise ValueError("Native task audit expects regression or multiclass")
    cfg = copy.deepcopy(cfg)
    cfg.setdefault("reporting", {})["methods"] = validate_methods(cfg)
    if cfg.get("features", {}).get("include_sensitive", False):
        raise ValueError("Native baseline audits currently require include_sensitive=false; audit attributes are excluded from predictors")
    name = cfg["model"]["name"]
    capability = model_capability(task, name)
    if capability["status"] != "supported":
        raise ValueError(capability["reason"])
    data = load_task_data(cfg)
    frame = data.frame
    train, val, test = (data.parts[s] for s in ("train", "val", "test"))
    features = frame[data.predictors]
    selection={}
    if cfg.get('tuning',{}).get('enabled'):
        from .model_selection import search_model
        group=data.provenance.get('grouped_by')
        chosen,selection=search_model(cfg,task,features.iloc[train].reset_index(drop=True),frame.iloc[train][data.target].to_numpy(),
            groups=frame.iloc[train][group].to_numpy() if group else None,
            weights=frame.iloc[train][data.weights].to_numpy(float) if data.weights else None)
        cfg['model']['params']=chosen
    preprocessing = build_preprocessor(features.iloc[train])
    train_x = preprocessing.transformer.fit_transform(features.iloc[train])
    test_x = transform(preprocessing, features.iloc[test])
    parameters = dict(cfg["model"].get("params", {}))
    from .model_selection import make_estimator, fitting_weights, validate_regression_estimand
    if task == 'regression':validate_regression_estimand(cfg,parameters)
    model = make_estimator(task,name,parameters,cfg['seed'])
    train_weights = frame.iloc[train][data.weights].to_numpy(float) if data.weights else None
    test_weights = frame.iloc[test][data.weights].to_numpy(float) if data.weights else None
    model.fit(train_x, frame.iloc[train][data.target], sample_weight=fitting_weights(cfg,train_weights))
    y = frame.iloc[test][data.target].to_numpy()
    prediction = model.predict(test_x)
    methods = cfg["reporting"]["methods"]
    has_posthoc = any(m != "baseline" for m in methods)
    metrics_cfg = cfg.get("metrics", {})
    if task == "regression":
        overall = regression_metrics(y.astype(float), prediction, test_weights)
        probabilities, classes = None, []
    else:
        probabilities, classes = model.predict_proba(test_x), list(model.classes_)
        overall = {"accuracy": float(accuracy_score(y, prediction, sample_weight=test_weights)),
                   "macro_f1": float(f1_score(y, prediction, labels=classes, average="macro", sample_weight=test_weights, zero_division=0)),
                   "weighted_f1": float(f1_score(y, prediction, labels=classes, average="weighted", sample_weight=test_weights, zero_division=0)),
                   "log_loss": float(log_loss(y, probabilities, labels=classes, sample_weight=test_weights)),
                   "multiclass_brier": _mean(np.sum((probabilities - (y[:, None] == np.array(classes)[None, :])) ** 2, axis=1), test_weights)}
        overall["macro_ovr_auc"] = float(roc_auc_score(y, probabilities, labels=classes, multi_class="ovr", average="macro", sample_weight=test_weights)) if set(y) == set(classes) else None
    attributes = [(data.sensitive, "primary")] + [(a, "secondary") for a in metrics_cfg.get("secondary_sensitive", [])]
    attributes += [("|".join(a) if isinstance(a, list) else a, "intersectional") for a in metrics_cfg.get("intersectional", [])]
    analyses, warnings, cohort_rows = [], [], []
    if task == 'regression' and np.all(y>=0) and np.any(prediction<0):
        warnings.append(f'{int(np.sum(prediction<0))} predictions are below zero while all evaluation outcomes are nonnegative.')
    size_floor = metrics_cfg.get("min_group_n", 30)
    for attr, kind in attributes:
        columns = attr.split("|")
        labels = frame.iloc[test][columns].astype(str).agg("|".join, axis=1).to_numpy()
        for class_index, label in enumerate(classes if classes else [None]):
            groups = {}
            for group in sorted(set(labels)):
                mask = labels == group
                w = test_weights[mask] if test_weights is not None else None
                values = regression_metrics(y[mask].astype(float), prediction[mask], w) if task == "regression" else class_metrics(y[mask], probabilities[mask, class_index], prediction[mask], label, w)
                groups[group] = {"n": int(mask.sum()), **values}
                if label is not None:
                    groups[group]["events"] = int((y[mask] == label).sum())
                if mask.sum() < size_floor or (label is not None and (y[mask] == label).sum() < 10):
                    warnings.append(f"{attr}, {group}" + (f", class {label}" if label is not None else "") + ": limited group/outcome support")
            eligible = [g for g in groups.values() if g["n"] >= size_floor]
            if task == "regression":
                gaps = {"mae_gap": _range(eligible, "mae"), "rmse_gap": _range(eligible, "rmse"),
                        "residual_gap": _range(eligible, "mean_residual"),
                        "worst_group_mae": max((g["mae"] for g in eligible), default=None)}
            else:
                gaps = {key: _range(eligible, value) for key, value in [("eopp_gap", "tpr"), ("dp_gap", "pos_rate"), ("specificity_gap", "tnr"), ("precision_gap", "precision")]}
                fpr_gap = _range(eligible, "fpr")
                gaps["eodds_gap"] = max(gaps["eopp_gap"], fpr_gap) if gaps["eopp_gap"] is not None and fpr_gap is not None else None
                gaps["worst_group_accuracy"] = min((g["accuracy"] for g in eligible), default=None)
            analysis = SubgroupAnalysis(attribute=attr + (f" [class={label}]" if label is not None else ""), kind=kind, groups=groups, gaps=gaps)
            if any(g["n"] < size_floor for g in groups.values()):
                analysis.small_group_warning = f"Groups with N < {size_floor} are shown but excluded from size-filtered gaps. Class/group estimates can be unstable; undefined denominators remain unavailable."
                if cfg.get("reporting", {}).get("report", {}).get("small_group_gaps") == "include_with_warning":
                    if task == "multiclass":
                        _add_descriptive_small_group_gaps(analysis, size_floor)
                    else:
                        values = list(groups.values())
                        analysis.descriptive_gaps = {"mae_gap": _range(values, "mae"), "rmse_gap": _range(values, "rmse"),
                                                     "residual_gap": _range(values, "mean_residual"), "worst_group_mae": max(g["mae"] for g in values)}
                        analysis.descriptive_gap_warnings = {key: "Small groups included; unstable descriptive estimate." for key in analysis.descriptive_gaps}
                        analysis.small_group_warning = "Small-group gaps include all observed groups as unstable descriptive point estimates. Original size-filtered gaps remain in evidence JSON; these results do not establish a reliable difference or absence of bias."
            analyses.append(analysis)
    if task == "multiclass":
        for label in classes:
            cohort_rows.append({"label": f"Class {label}: train / validation / test", "value": " / ".join(str(int((frame.iloc[ids][data.target] == label).sum())) for ids in (train, val, test))})
    else:
        cohort_rows.append({"label": "Outcome mean: train / validation / test", "value": " / ".join(f"{frame.iloc[ids][data.target].mean():.3f}" for ids in (train, val, test))})
    cohort_rows += [{"label": "Predictors", "value": ", ".join(data.predictors)},
                    {"label": "Partition grouping", "value": data.provenance.get("grouped_by") or "individual rows"},
                    {"label": "Sample weights", "value": data.weights or "unweighted"}]
    for exclusion in data.provenance.get("row_exclusions", []):
        cohort_rows.append({"label": f"Excluded audit categories: {exclusion['column']}",
                           "value": f"{exclusion['excluded_rows']} records removed before splitting; "
                                    f"values: {', '.join(map(str, exclusion['values']))}; "
                                    f"{exclusion['retained_rows']} records retained"})
    reporting = cfg.get("reporting", {})
    interventions, adjusted_predictions, postprocessors = [], {}, {}
    if has_posthoc:
        from cft.posthoc.evaluation import run_native_posthoc
        val_x = transform(preprocessing, features.iloc[val])
        val_prediction = model.predict(val_x) if task == "regression" else model.predict_proba(val_x)
        val_y = frame.iloc[val][data.target].to_numpy()
        test_y = y
        if classes:
            code = {label:i for i, label in enumerate(classes)}
            val_y = np.array([code[v] for v in val_y]); test_y = np.array([code[v] for v in y])
        group_key = data.provenance.get("grouped_by")
        cluster = frame.iloc[val][group_key].to_numpy() if group_key else None
        interventions, adjusted_predictions, postprocessors = run_native_posthoc(
            cfg, task, val_prediction, val_y, frame.iloc[val][data.sensitive].to_numpy(),
            prediction if task == "regression" else probabilities, test_y,
            frame.iloc[test][data.sensitive].to_numpy(),
            frame.iloc[val][data.weights].to_numpy(float) if data.weights else None, test_weights, cluster)
    blob = json.dumps(cfg, sort_keys=True)
    bundle = EvidenceBundle(task_type=task, schema_version="1.2", run_id=hashlib.sha256(blob.encode()).hexdigest()[:16],
                            timestamp=datetime.now(timezone.utc).isoformat(), seed=cfg["seed"],
                            software=_software_environment(), resolved_config=cfg, config_hash=hashlib.sha256(blob.encode()).hexdigest()[:16],
                            dataset_name=cfg["dataset"].get("variant", cfg["dataset"]["name"]), label_name=data.target,
                            sensitive_attribute=data.sensitive, model_type=type(model).__name__, model_params=model.get_params(),
                            include_sensitive_in_model=False, calibration="none", n_train=len(train), n_val=len(val), n_test=len(test),
                            threshold_strategy="not applicable", threshold_value=None, subgroup_analyses=analyses,
                            overall_performance=[MetricEstimate(metric=k, value=v, n=len(test)) for k, v in overall.items() if v is not None],
                            attestations=reporting.get("attestations", {}), warnings=warnings)
    for key in ["name", "intended_use", "target_population", "clinical_setting", "prediction_horizon", "decision_consequence", "intended_users"]:
        setattr(bundle, "project_name" if key == "name" else key, reporting.get("project", {}).get(key, [] if key == "intended_users" else ""))
    bundle.task_analysis = {"cohort_rows": cohort_rows, "classes": classes, "provenance": data.provenance,
                            "utility_note": "No clinical utility or patient benefit is inferred from prediction errors or parity. No post-hoc intervention was requested; baseline audit only.",
                            "prediction_plot": {"observed": y.astype(float).tolist(), "predicted": prediction.tolist(),
                                                "weights":test_weights.tolist() if test_weights is not None else None} if task == "regression" else {},
                            "method_status": [{"method": "baseline", "status": "executed"}],
                            "decision_rule": "argmax over jointly normalized class probabilities" if classes else "numeric prediction in the supplied outcome scale"}
    bundle.task_analysis["outcome_unit"] = cfg["dataset"].get("outcome_unit", "outcome units")
    if task == 'regression':
        from cft.reporting.regression_diagnostics import binned_outcomes
        training_y=frame.iloc[train][data.target].to_numpy(float)
        weights=np.ones(len(train)) if train_weights is None else train_weights
        order=np.argsort(training_y)
        median=training_y[order][np.searchsorted(np.cumsum(weights[order]),weights.sum()/2)]
        references=[]
        for label,value in [('Training mean',float(np.average(training_y,weights=weights))),('Training median',float(median))]:
            references.append({'label':label,'constant':value,'fit_partition':'training',
                               **regression_metrics(y.astype(float),np.full(len(y),value),test_weights)})
        bundle.task_analysis['regression_diagnostics']={'recorded_by':'cft.paired_regression_diagnostics',
            'binning':'prediction quantiles; ties retained','weighted':test_weights is not None,
            'bins':binned_outcomes(bundle.task_analysis['prediction_plot']),
            'references':references,'fit_weight_normalization':cfg['model'].get('fit_weight_normalization','none')}
    if has_posthoc:
        bundle.task_analysis.update(interventions=interventions,
            method_status=[{"method":r["method"], "status":r["status"], "reason":r.get("reason", "")} for r in interventions],
            utility_note="Base model and preprocessing fit training only; postprocessors fit validation only. Comparisons use the same untouched test cohort. Statistical constraints do not establish clinical benefit.")
        bundle.warnings.extend(f"{r['label']}: {r['status']}: {r['reason']}" for r in interventions if r["status"] != "executed")
    bundle.group_counts = {str(group): {"n": int(count)} for group, count in frame.iloc[test][data.sensitive].value_counts().items()}
    bundle.disparity_estimates = [MetricEstimate(metric=metric, value=value, group_attribute=a.attribute, n=len(test))
                                  for a in analyses if a.kind == "primary" for metric, value in a.gaps.items() if value is not None]
    from cft.reporting.notes import record_execution, record_data_warnings, method_note, add_note
    record_execution(bundle, model_fit='training', preprocessing_fit='training', evaluation='test')
    record_data_warnings(bundle, 'cft.native_data_assessment', method_warnings=[f"{r['label']}: {r['status']}: {r['reason']}" for r in interventions if r['status']!='executed'])
    executed = {r['method'] for r in interventions if r['status']=='executed'}
    if any(r.get('metrics',{}).get('expected_accuracy') is not None and r['method']!='baseline' for r in interventions if r['status']=='executed'):
        method_note(bundle,'policy_probabilities')
    if {'multiclass_ot_dp','multiclass_linearpost'} <= executed:
        method_note(bundle,'shared_dp')
    if 'regression_group_conformal' in executed:
        method_note(bundle,'conformal')
    if data.weights:
        add_note(bundle,'method_use','survey_weights','limitations','Survey-weighted point estimates; design-based uncertainty is not estimated.','cft.weighted_metrics')
    if selection:
        from .model_selection import attach_selection
        attach_selection(bundle,selection)
    frameworks = framework or reporting.get("frameworks", ["tripod_ai"])
    for fw in frameworks:
        bundle.framework_evidence_maps[fw] = map_evidence_to_framework(bundle, fw)
    destination = output_dir or reporting.get("report", {}).get("output_dir", "outputs/reports")
    primary_framework=frameworks[0] if frameworks else 'tripod_ai'
    html = render_html_report(bundle, framework_items=bundle.framework_evidence_maps.get(primary_framework,[]), framework_id=primary_framework)
    write_report_outputs(destination, bundle, html)
    out = Path(destination)
    if has_posthoc:
        import joblib
        joblib.dump({"preprocessing":preprocessing, "model":model, "postprocessors":postprocessors,
                     "classes":classes, "predictors":data.predictors}, out / "fitted_native_pipeline.joblib")
        for method, values in adjusted_predictions.items():
            saved = pd.DataFrame({"source_row":frame.iloc[test]["__source_row"].to_numpy(), "y":y,
                                  "prediction":np.asarray(classes)[values["prediction"]] if classes else values["prediction"]})
            if "policy" in values:
                for i, label in enumerate(classes):
                    saved[f"policy_probability_class={label}"] = values["policy"][:, i]
            if "lower" in values:
                saved["lower"], saved["upper"] = values["lower"], values["upper"]
            saved.to_csv(out / f"posthoc_{method}_predictions.csv", index=False)
    predictions = frame.iloc[test][[data.sensitive] + cfg["dataset"].get("extra_attributes", [])].reset_index(drop=True)
    predictions["source_row"], predictions["y"], predictions["prediction"] = frame.iloc[test]["__source_row"].to_numpy(), y, prediction
    if classes:
        for i, label in enumerate(classes):
            predictions[f"p_class={label}"] = probabilities[:, i]
    predictions.to_csv(out / "predictions.csv", index=False)
    pd.concat([pd.DataFrame({"source_row": frame.iloc[ids]["__source_row"].to_numpy(), "split": split}) for split, ids in data.parts.items()]).to_csv(out / "partition_membership.csv", index=False)
    print(f"[cft report] {task}/{name}: {destination}")
    return bundle
