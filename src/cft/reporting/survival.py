"""Experimental CoxPH baseline audit using the standard clinical report renderer.

Right-censored, single-event, baseline-covariate data only. Classification
interventions are deliberately rejected rather than applied to event flags.
"""
from __future__ import annotations

import hashlib
import json
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from .evidence import (EvidenceBundle, MetricEstimate, _add_descriptive_small_group_gaps,
                       _safe_floats_recursive, _software_environment, _subgroup_analysis_from_metrics,
                       map_evidence_to_framework)


def _libraries():
    try:
        from lifelines import CoxPHFitter, KaplanMeierFitter
        from sksurv.metrics import brier_score, concordance_index_censored, concordance_index_ipcw, cumulative_dynamic_auc
        from sksurv.nonparametric import CensoringDistributionEstimator
        from sksurv.util import Surv
    except ImportError as exc:
        raise ImportError("CoxPH reports require the optional survival extra: pip install -e '.[survival,plots]' in a compatible isolated environment") from exc
    return CoxPHFitter, KaplanMeierFitter, brier_score, concordance_index_censored, concordance_index_ipcw, cumulative_dynamic_auc, CensoringDistributionEstimator, Surv


def horizon_weights(reference, time, event, horizon):
    """Train-reference IPCW; early censoring has no case/control contribution."""
    CensoringDistributionEstimator = _libraries()[6]
    estimator = CensoringDistributionEstimator().fit(reference)
    case = event & (time <= horizon)
    control = time > horizon
    weights = np.zeros(len(time), dtype=float)
    if case.any():
        g = estimator.predict_proba(time[case])
        if np.any(g <= 0):
            raise ValueError("Censoring support is zero for observed horizon events")
        weights[case] = 1 / g
    g_horizon = float(estimator.predict_proba(np.array([horizon]))[0])
    if g_horizon <= 0:
        raise ValueError("Decision horizon has no censoring support")
    weights[control] = 1 / g_horizon
    return case, control, weights


def decision_metrics(risk, case, control, weights, threshold):
    positive = risk >= threshold
    tp, fn = weights[case & positive].sum(), weights[case & ~positive].sum()
    fp, tn = weights[control & positive].sum(), weights[control & ~positive].sum()
    def rate(a, b):
        return float(a / b) if b > 0 else None
    known = case | control
    return {
        "tpr": rate(tp, tp + fn), "fpr": rate(fp, fp + tn), "tnr": rate(tn, fp + tn),
        "precision": rate(tp, tp + fp), "accuracy": rate(tp + tn, weights.sum()),
        "pos_rate": float(positive.mean()),
        "brier": float(np.sum(weights * ((risk - case.astype(float)) ** 2)) / len(risk)) if known.any() else None,
        "effective_n": rate(weights.sum() ** 2, np.square(weights).sum()),
        "weighted_tp": float(tp), "weighted_fn": float(fn), "weighted_fp": float(fp), "weighted_tn": float(tn),
        "td_auc": float(roc_auc_score(case[known], risk[known], sample_weight=weights[known]))
            if np.unique(case[known]).size == 2 else None,
    }


def km_risk(time, event, horizon):
    fitter = _libraries()[1]().fit(time, event_observed=event)
    return float(1 - fitter.predict(horizon))


def calibration_bins(time, event, risk, horizon):
    if len(time) < 20:
        return {}, None
    bins = pd.qcut(risk, q=min(5, max(1, len(risk) // 30)), labels=False, duplicates="drop")
    means, observed, sizes = [], [], []
    for label in np.unique(bins):
        mask = bins == label
        if mask.sum() and np.max(time[mask]) > horizon:
            means.append(float(risk[mask].mean()))
            observed.append(km_risk(time[mask], event[mask], horizon))
            sizes.append(int(mask.sum()))
    error = float(np.average(np.abs(np.array(means) - observed), weights=sizes)) if sizes else None
    return {"mean_pred": means, "obs_freq": observed, "count": sizes}, error


def _gap(values):
    values = [float(v) for v in values if v is not None and np.isfinite(v)]
    return max(values) - min(values) if len(values) >= 2 else None


class _SurvivalForest:
    """Small adapter; rank scores are not described as log partial hazards."""
    def __init__(self, seed, parameters):
        from sksurv.ensemble import RandomSurvivalForest
        self.model = RandomSurvivalForest(random_state=seed, n_jobs=1, **parameters)

    def fit(self, frame, duration_col, event_col):
        from sksurv.util import Surv
        self.columns = [c for c in frame if c not in (duration_col, event_col)]
        self.model.fit(frame[self.columns], Surv.from_arrays(frame[event_col], frame[duration_col]))

    def predict_survival_function(self, x, times):
        curves = self.model.predict_survival_function(x)
        return pd.DataFrame(np.array([np.atleast_1d(curve(np.asarray(times))) for curve in curves]).T)

    def predict_log_partial_hazard(self, x):
        # Compatibility with the existing internal rank-metric calculation.
        return pd.Series(self.model.predict(x))


def generate_survival_report(cfg, *, framework=None, output_dir=None):
    import copy
    from cft.tasks import validate_methods
    cfg = copy.deepcopy(cfg)
    cfg.setdefault("task", {"type":"survival"})
    methods = validate_methods(cfg)
    cfg.setdefault("reporting", {})["methods"] = methods
    has_posthoc = any(m != "baseline" for m in methods)
    if cfg.get("threshold", {}).get("strategy") != "fixed":
        raise ValueError("This survival baseline requires a prespecified fixed threshold")
    model_name = cfg.get("model", {}).get("name")
    if model_name not in ("coxph", "survival_forest"):
        raise ValueError("The survival baseline requires model.name=coxph or survival_forest")
    CoxPHFitter, KaplanMeierFitter, brier_score, harrell, uno, dynamic_auc, _, Surv = _libraries()
    from lifelines.statistics import proportional_hazard_test
    from .render import render_html_report, write_report_outputs

    dataset, metrics_cfg = cfg["dataset"], cfg.get("metrics", {})
    unit = dataset.get("time_unit", "days")
    if unit not in ("days", "weeks", "months", "years"):
        raise ValueError("Declare time_unit as days, weeks, months or years; all horizons must use the same unit")
    source = Path(dataset["train_csv"])
    source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    if dataset.get("sha256") and dataset["sha256"] != source_hash:
        raise ValueError("Dataset hash differs from the configuration")
    frame = pd.read_csv(source)
    frame["source_row"] = np.arange(len(frame))
    time = pd.to_numeric(frame[dataset["duration"]], errors="raise")
    mapping = dataset.get("event_mapping")
    event = frame[dataset["event"]].map(mapping) if mapping else pd.to_numeric(frame[dataset["event"]], errors="raise")
    if not np.isfinite(time).all() or (time < 0).any() or event.isna().any() or not event.isin([0, 1]).all():
        raise ValueError("Invalid duration/event data; no missing or unknown event code is imputed")
    landmark = float(dataset.get("landmark_days", 0))
    if not np.isfinite(landmark) or landmark < 0:
        raise ValueError("The supported landmark must be finite and nonnegative")
    keep = time > landmark
    excluded_n, excluded_events = int((~keep).sum()), int(event[~keep].sum())
    frame = frame.loc[keep].copy().reset_index(drop=True)
    group_id = dataset.get("group_id")
    if group_id and (frame[group_id].isna().any() or frame[group_id].duplicated().any()):
        raise ValueError("This survival flow requires one complete record per patient; repeated/time-varying observations need a separate model contract")
    frame["duration"] = time[keep].to_numpy() - landmark
    frame["event"] = event[keep].to_numpy(dtype=bool)
    sensitive = dataset["sensitive_attr"]
    frame[sensitive] = frame[sensitive].replace(dataset.get("sensitive_mapping", {})).fillna("Unknown").astype(str)
    for attr in dataset.get("extra_attributes", []):
        if attr == "AgeBand" and attr not in frame:
            frame[attr] = pd.cut(frame.age, [-np.inf, 65, 80, np.inf], right=False,
                                 labels=["<65", "65-79", "80+"]).astype(str)
        else:
            frame[attr] = frame[attr].fillna("Unknown").astype(str)
    strata = frame.event.astype(str) + "|" + frame[sensitive]
    development, test_ids = train_test_split(np.arange(len(frame)), test_size=.2, random_state=cfg["seed"], stratify=strata)
    train_ids, val_ids = train_test_split(development, test_size=.2, random_state=cfg["seed"], stratify=strata.iloc[development])
    parts = {name: frame.iloc[ix].reset_index(drop=True) for name, ix in [("train", train_ids), ("val", val_ids), ("test", test_ids)]}
    assert not (set(train_ids) & set(test_ids) or set(val_ids) & set(test_ids) or set(train_ids) & set(val_ids))
    predictors = cfg["features"]["predictor_columns"]
    if any(c in predictors for c in [sensitive, dataset["duration"], dataset["event"], "chapter"]):
        raise ValueError("Sensitive/outcome/future-cause fields must not be model predictors in this baseline")
    imputer, scaler = SimpleImputer(strategy="median"), StandardScaler()
    def raw_features(part):
        result = part[predictors].apply(pd.to_numeric, errors="raise").copy()
        for column in cfg["features"].get("log1p_columns", []):
            if (result[column].dropna() < 0).any():
                raise ValueError("Negative feature cannot be log1p transformed")
            result[column] = np.log1p(result[column])
        return result
    selection={}
    if cfg.get('tuning',{}).get('enabled'):
        from cft.runtime.model_selection import search_model
        chosen,selection=search_model(cfg,'survival',raw_features(parts['train']),parts['train'].duration.to_numpy(),event=parts['train'].event.to_numpy())
        cfg['model']['params']=chosen
    train_x = scaler.fit_transform(imputer.fit_transform(raw_features(parts["train"])))
    fit_frame = pd.DataFrame(train_x, columns=predictors)
    fit_frame["duration"], fit_frame["event"] = parts["train"].duration, parts["train"].event
    model = CoxPHFitter(**cfg["model"].get("params", {})) if model_name == "coxph" else _SurvivalForest(cfg["seed"], cfg["model"].get("params", {}))
    with warnings.catch_warnings(record=True) as fit_warnings:
        warnings.simplefilter("always")
        model.fit(fit_frame, duration_col="duration", event_col="event")
    if model_name == "coxph" and not np.isfinite(model.params_.to_numpy()).all():
        raise ValueError("CoxPH fit returned nonfinite coefficients")
    horizons = list(map(float, metrics_cfg["horizons"]))
    primary = float(metrics_cfg["primary_horizon"])
    if primary not in horizons or any(h <= 0 for h in horizons):
        raise ValueError("Invalid positive prespecified horizons")
    if horizons != sorted(set(horizons)) or max(horizons) >= parts["train"].duration.max():
        raise ValueError("Horizons must be unique, increasing, and inside training follow-up support")
    risk_by_split, linear_by_split = {}, {}
    for split, part in parts.items():
        x = pd.DataFrame(scaler.transform(imputer.transform(raw_features(part))), columns=predictors)
        survival = model.predict_survival_function(x, times=horizons).to_numpy().T
        if np.any(survival < 0) or np.any(survival > 1) or np.any(np.diff(survival, axis=1) > 1e-10):
            raise ValueError("Invalid predicted survival curves")
        risk_by_split[split] = 1 - survival
        linear_by_split[split] = model.predict_log_partial_hazard(x).to_numpy()
    target = lambda part: Surv.from_arrays(part.event.to_numpy(), part.duration.to_numpy())
    reference, test_target = target(parts["train"]), target(parts["test"])
    test = parts["test"]
    t, e = test.duration.to_numpy(), test.event.to_numpy()
    risk = risk_by_split["test"][:, horizons.index(primary)]
    case, control, weights = horizon_weights(reference, t, e, primary)
    threshold = float(cfg["threshold"]["value"])
    overall = decision_metrics(risk, case, control, weights, threshold)
    horizon_rows = []
    # Administratively censor only beyond the largest requested horizon. This
    # removes irrelevant out-of-support event times, not horizon cases/controls.
    cap = np.nextafter(max(horizons), np.inf)
    evaluated_target = Surv.from_arrays(e & (t <= cap), np.minimum(t, cap))
    for i, horizon in enumerate(horizons):
        p = risk_by_split["test"][:, i]
        c, z, w = horizon_weights(reference, t, e, horizon)
        direct = decision_metrics(p, c, z, w, threshold)
        auc_value = float(dynamic_auc(reference, evaluated_target, p, np.array([horizon]))[0][0])
        brier_value = float(brier_score(reference, evaluated_target, (1 - p)[:, None], np.array([horizon]))[1][0])
        if not (np.isclose(auc_value, direct["td_auc"], atol=1e-9) and np.isclose(brier_value, direct["brier"], atol=1e-9)):
            raise AssertionError("IPCW implementation disagrees with scikit-survival reference")
        horizon_rows.append({"horizon": int(horizon) if horizon.is_integer() else horizon, "auc": f"{auc_value:.3f}", "brier": f"{brier_value:.3f}",
                             "mean_risk": f"{p.mean():.3f}", "km_risk": f"{km_risk(t, e, horizon):.3f}",
                             "early_censored": int((~c & ~z).sum())})
    overall.update({"harrell_c": float(harrell(e, t, linear_by_split["test"])[0]),
                    "uno_c": float(uno(reference, evaluated_target, linear_by_split["test"], tau=primary)[0]),
                    "td_auc": overall["td_auc"], "ipcw_brier": overall["brier"],
                    "mean_risk": float(risk.mean()), "km_risk": km_risk(t, e, primary),
                    "recall": overall["tpr"], "specificity": overall["tnr"]})
    analyses, group_counts = [], {}
    attributes = [(sensitive, "primary")] + [(a, "secondary") for a in metrics_cfg.get("secondary_sensitive", [])]
    attributes += [("|".join(a) if isinstance(a, list) else a, "intersectional") for a in metrics_cfg.get("intersectional", [])]
    for attr, kind in attributes:
        labels = test[attr] if "|" not in attr else test[attr.split("|")].astype(str).agg("|".join, axis=1)
        groups = {}
        for label in sorted(labels.unique()):
            mask = labels.eq(label).to_numpy()
            group = {"n": int(mask.sum()), "events": int(case[mask].sum()),
                     **decision_metrics(risk[mask], case[mask], control[mask], weights[mask], threshold)}
            group["ece"] = calibration_bins(t[mask], e[mask], risk[mask], primary)[1]
            groups[str(label)] = group
            if kind == "primary":
                group_counts[str(label)] = {"n": group["n"], "events": group["events"], "km_risk": km_risk(t[mask], e[mask], primary)}
        eligible = [g for g in groups.values() if g["n"] >= metrics_cfg.get("min_group_n", 30)]
        gaps = {name: _gap([g.get(key) for g in eligible]) for name, key in
                [("dp_gap", "pos_rate"), ("eopp_gap", "tpr"), ("specificity_gap", "tnr"), ("precision_gap", "precision"), ("group_ece_gap", "ece")]}
        fpr_gap = _gap([g.get("fpr") for g in eligible])
        gaps["eodds_gap"] = max(gaps["eopp_gap"], fpr_gap) if gaps["eopp_gap"] is not None and fpr_gap is not None else None
        gaps["worst_group_accuracy"] = min([g["accuracy"] for g in eligible if g["accuracy"] is not None], default=None)
        analysis = _subgroup_analysis_from_metrics(attr, {"per_group": groups, **gaps}, kind, threshold)
        for label in groups:
            analysis.groups[label]["events"] = groups[label]["events"]
        _add_descriptive_small_group_gaps(analysis, 30)
        analyses.append(analysis)
    boot = {"td_auc": [], "ipcw_brier": []}
    rng = np.random.default_rng(cfg["seed"])
    for _ in range(int(metrics_cfg.get("bootstrap_samples", 200))):
        ix = rng.integers(0, len(test), len(test))
        result = decision_metrics(risk[ix], case[ix], control[ix], weights[ix], threshold)
        if result["td_auc"] is not None:
            boot["td_auc"].append(result["td_auc"])
            boot["ipcw_brier"].append(result["brier"])
    report_cfg = cfg["reporting"]
    bundle = EvidenceBundle(task_type="right_censored_survival", schema_version="1.1",
                            run_id=datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S") + "_coxph", seed=cfg["seed"],
                            timestamp=datetime.now(timezone.utc).isoformat(), resolved_config=cfg,
                            config_hash=hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:16],
                            software={**_software_environment(), "lifelines": __import__("lifelines").__version__, "scikit-survival": __import__("sksurv").__version__},
                            dataset_name=dataset.get("variant", source.stem), sensitive_attribute=sensitive,
                            label_name=f"{dataset['duration']} + {dataset['event']}", model_type="CoxPH (lifelines)" if model_name == "coxph" else "Random Survival Forest (scikit-survival)",
                            model_params=cfg["model"]["params"], include_sensitive_in_model=False,
                            threshold_strategy="fixed", threshold_value=threshold, calibration="none",
                            group_counts=group_counts, subgroup_analyses=analyses, attestations=report_cfg.get("attestations", {}))
    for key in ["name", "intended_use", "target_population", "clinical_setting", "prediction_horizon", "decision_consequence", "intended_users"]:
        setattr(bundle, "project_name" if key == "name" else key, report_cfg.get("project", {}).get(key, [] if key == "intended_users" else ""))
    for split, part in parts.items():
        setattr(bundle, f"n_{split}", len(part))
        setattr(bundle, f"prevalence_{split}", km_risk(part.duration.to_numpy(), part.event.to_numpy(), primary))
    for key in ["harrell_c", "uno_c", "td_auc", "ipcw_brier", "recall", "specificity", "precision", "accuracy", "mean_risk", "km_risk", "effective_n"]:
        interval = tuple(map(float, np.quantile(boot[key], [.025, .975]))) if key in boot and len(boot[key]) >= 100 else None
        bundle.overall_performance.append(MetricEstimate(metric=key, value=overall[key], n=len(test),
                                          confidence_interval=interval, warnings=[f"Horizon={primary:g} {unit}"] if key != "harrell_c" else []))
    bundle.disparity_estimates = [MetricEstimate(metric=k, value=v, n=len(test)) for k, v in analyses[0].gaps.items() if v is not None]
    bins, _ = calibration_bins(t, e, risk, primary)
    bundle.calibration_analysis = {"overall": {"bins": bins}, "per_group": {}, "observed_label": "KM event probability", "title": f"Calibration at {primary:g} {unit}"}
    curves = {}
    for group in sorted(test[sensitive].unique()):
        mask = test[sensitive].eq(group).to_numpy()
        k = KaplanMeierFitter().fit(t[mask], event_observed=e[mask])
        curves[group] = {"time": k.survival_function_.index.tolist(), "survival": k.survival_function_.iloc[:, 0].tolist()}
    ph = proportional_hazard_test(model, fit_frame, time_transform="rank").summary if model_name == "coxph" else pd.DataFrame({"p": []})
    flagged = ph.index[ph.p < .05].tolist()
    diagnostic = "Training-only rank-time Schoenfeld test, unadjusted p<0.05: " + (", ".join(flagged) if flagged else "no predictors flagged") + ". Exploratory diagnostic; no model was selected using test outcomes."
    if model_name != "coxph":
        diagnostic = "Random survival forest: no proportional-hazards assumption. No Cox coefficients or Schoenfeld test apply. Rank scores are cumulative-hazard summaries, not log partial hazards."
    coefficient_rows = [{"name": name, "coef": f"{row['coef']:.3f}", "hr": f"{row['exp(coef)']:.3f}",
                         "interval": f"{row['exp(coef) lower 95%']:.3f} to {row['exp(coef) upper 95%']:.3f}"} for name, row in (model.summary.iterrows() if model_name == "coxph" else [])]
    cohort = {"Source patients": len(frame) + excluded_n, "Excluded at/before analysis origin": f"{excluded_n} ({excluded_events} observed events)",
              "Analysis patients": len(frame), "Analysis events, all follow-up": int(frame.event.sum()),
              "Analysis right-censored, all follow-up": int((~frame.event).sum()),
              "Test events by primary horizon": int(case.sum()), "Test observed beyond horizon": int(control.sum()),
              "Test censored on/before horizon": int((~case & ~control).sum()),
              f"Test observed duration median ({unit})": f"{np.median(t):.1f}",
              "Training censoring survival at horizon": f"{float(_libraries()[6]().fit(reference).predict_proba(np.array([primary]))[0]):.4f}"}
    bundle.survival_analysis = {"primary_horizon": primary, "time_unit": unit, "horizon_rows": horizon_rows,
                              "cohort_rows": [{"label": k, "value": v} for k, v in cohort.items()], "km_curves": curves,
                              "coefficient_rows": coefficient_rows, "ph_diagnostic": diagnostic,
                              "ph_test": ph.reset_index().to_dict(orient="records"), "source_sha256": source_hash,
                              "utility_note": "No interventions were applied. Survival decision-curve analysis is not estimated in this baseline implementation. The fixed risk cutoff is illustrative, not a clinician-approved action rule; sensitivity/specificity do not establish patient benefit."}
    bundle.warnings = [str(w.message) for w in fit_warnings if "converg" in str(w.message).lower()]
    if np.all(risk >= threshold) or np.all(risk < threshold):
        bundle.warnings.append("The prespecified cutoff gives the same decision to every test patient. Zero selection/TPR/FPR gaps at this cutoff are uninformative about equitable clinical decisions; discrimination and calibration remain separately assessable.")
    if flagged:
        bundle.warnings.append("Proportional-hazards diagnostic flags: " + ", ".join(flagged) + "; interpret the simple CoxPH baseline cautiously.")
    for a in analyses:
        small = [g for g, v in a.groups.items() if v["n"] < 30 or v["events"] < 10]
        if small:
            bundle.warnings.append(f"{a.attribute}: limited sample/event support in " + ", ".join(small))
    adjusted_predictions, postprocessors = {}, {}
    if has_posthoc:
        from cft.posthoc.survival_evaluation import run_survival_posthoc
        def curves_for(split, grid):
            part = parts[split]
            x = pd.DataFrame(scaler.transform(imputer.transform(raw_features(part))), columns=predictors)
            positive = np.asarray(grid) > 0
            result = np.ones((len(part), len(grid)))
            result[:, positive] = model.predict_survival_function(x, times=np.asarray(grid)[positive]).to_numpy().T
            return result
        states, adjusted_predictions, postprocessors = run_survival_posthoc(cfg, parts, risk_by_split,
            horizons, primary, reference, threshold, curves_for)
        bundle.task_analysis["interventions"] = states
        bundle.task_analysis["method_status"] = [{"method":r["method"], "status":r["status"], "reason":r.get("reason", ""), "role":r.get('role','baseline' if r['method']=='baseline' else 'intervention')} for r in states]
        bundle.survival_analysis["utility_note"] = "Learned postprocessors fit validation duration/event data only, with stated censoring and tail assumptions. EquiSurv, when supplied, uses fixed reference weights and an external source model declared as training-only. Same-cohort test comparisons do not establish clinical benefit. Baseline survival diagnostics above apply to the original native model."
        bundle.warnings.extend(f"{r['label']}: {r['status']}: {r['reason']}" for r in states if r["status"] != "executed")
    from .notes import record_execution, record_data_warnings, method_note
    record_execution(bundle, model_fit='training', preprocessing_fit='training', threshold_fit='configured', evaluation='test',
        extra={'Censoring reference':'training', **({'Coefficient unit':'one training standard deviation'} if model_name=='coxph' else {})})
    method_warnings=[str(w.message) for w in fit_warnings if 'converg' in str(w.message).lower()]
    if has_posthoc:
        method_warnings.extend(f"{r['label']}: {r['status']}: {r['reason']}" for r in states if r['status']!='executed')
    record_data_warnings(bundle,'cft.survival_data_assessment',method_warnings=method_warnings)
    bundle.calibration_analysis['estimator'] = {'method':'kaplan_meier','binning':'risk-quantile',
        'horizon':primary,'time_unit':unit}
    method_note(bundle,'ipcw',horizon=primary,time_unit=unit,threshold=threshold)
    method_note(bundle,'ipcw_assumption');method_note(bundle,'km_assumption')
    if selection:
        from cft.runtime.model_selection import attach_selection
        attach_selection(bundle,selection)
    for fw in framework or report_cfg.get("frameworks", ["tripod_ai"]):
        bundle.framework_evidence_maps[fw] = map_evidence_to_framework(bundle, fw)
    frameworks=framework or report_cfg.get('frameworks',['tripod_ai'])
    primary_fw=frameworks[0] if frameworks else 'tripod_ai'
    html = render_html_report(bundle, framework_items=bundle.framework_evidence_maps.get(primary_fw,[]), framework_id=primary_fw)
    destination = output_dir or report_cfg["report"]["output_dir"]
    artefacts = write_report_outputs(destination, bundle, html)
    out = Path(destination)
    if has_posthoc:
        import joblib
        joblib.dump({"model":model, "imputer":imputer, "scaler":scaler,
                     "predictors":predictors, "log1p_columns":cfg['features'].get('log1p_columns',[]),
                     "postprocessors":postprocessors}, out / "fitted_survival_pipeline.joblib")
        for method, value in adjusted_predictions.items():
            saved = test[["source_row", "duration", "event", sensitive]].copy()
            for j, h in enumerate(horizons):
                saved[f"risk_{h:g}"] = value[:, j]
            saved.to_csv(out / f"posthoc_{method}_predictions.csv", index=False)
    preds = test[["source_row", "duration", "event", sensitive] + dataset.get("extra_attributes", [])].copy()
    preds["split"] = "test"
    for i, h in enumerate(horizons):
        preds[f"risk_{h:g}d"] = risk_by_split["test"][:, i]
    preds.to_csv(out / "survival_predictions.csv", index=False)
    membership = pd.concat([p[["source_row"]].assign(split=s) for s, p in parts.items()])
    membership.to_csv(out / "partition_membership.csv", index=False)
    (out / "model_summary.json").write_text(json.dumps(_safe_floats_recursive(bundle.survival_analysis), indent=2), encoding="utf-8")
    print(f"[cft report] {model_name} baseline: {bundle.dataset_name}; train={bundle.n_train}, val={bundle.n_val}, test={bundle.n_test}; AUC={overall['td_auc']:.4f}")
    print(f"[cft report] Standard report: {artefacts['report_html']}")
    return bundle
