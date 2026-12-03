"""Test-only evaluation of frozen native postprocessors and fitting provenance."""
import json
from pathlib import Path
import numpy as np
from sklearn.metrics import f1_score, mean_absolute_error, mean_squared_error
from .catalog import POSTHOC
from .common import IncompatiblePostprocessor, weighted_quantile, weights
from .regression import WassersteinRepair, GroupConformal
from .multiclass import MulticlassTransitionLP, FairProjection, LinearPost, sample_policy


def _span(values):
    values = [v for v in values if v is not None and np.isfinite(v)]
    return float(max(values)-min(values)) if len(values) >= 2 else None


def regression_summary(y, p, a, sample_weight=None, min_group_n=30, interval=None):
    y, p, a = np.asarray(y, float), np.asarray(p, float), np.asarray(a).astype(str)
    w = weights(sample_weight, len(y))
    group_results = {}
    for g in sorted(set(a)):
        ix = a == g; wg = w[ix]/w[ix].sum(); residual = p[ix]-y[ix]
        group_results[g] = {"n":int(ix.sum()), "mae":float(wg @ np.abs(residual)),
                            "rmse":float(np.sqrt(wg @ residual**2)), "mean_residual":float(wg @ residual)}
        if interval is not None:
            group_results[g].update(interval_coverage=float(wg @ ((y[ix] >= interval[ix, 0]) & (y[ix] <= interval[ix, 1]))),
                                    interval_width=float(wg @ (interval[ix, 1]-interval[ix, 0])))
    eligible = [g for g in group_results if group_results[g]["n"] >= min_group_n]
    grid = np.linspace(.001, .999, 201)
    q = [weighted_quantile(p[a == g], grid, w[a == g]) for g in eligible]
    w2 = [float(np.sqrt(np.mean((q[i]-q[j])**2))) for i in range(len(q)) for j in range(i)]
    metrics = {"mae":float(mean_absolute_error(y, p, sample_weight=w)),
               "rmse":float(mean_squared_error(y, p, sample_weight=w)**.5),
               "absolute_bias":float(abs(w @ (p-y))),
               "mae_gap":_span([group_results[g]["mae"] for g in eligible]),
               "residual_gap":_span([group_results[g]["mean_residual"] for g in eligible]),
               "prediction_w2_gap":max(w2) if w2 else None}
    if interval is not None:
        metrics.update(interval_coverage=float(w @ ((y >= interval[:, 0]) & (y <= interval[:, 1]))),
                       interval_width=float(w @ (interval[:, 1]-interval[:, 0])))
    return metrics, group_results


def multiclass_summary(y, chosen, policy, a, sample_weight=None, min_group_n=30):
    y, chosen, a = np.asarray(y, int), np.asarray(chosen, int), np.asarray(a).astype(str)
    w = weights(sample_weight, len(y)); k = policy.shape[1]
    eligible = [g for g in sorted(set(a)) if (a == g).sum() >= min_group_n]
    per_group, selection, tpr, fpr, expected_selection = {}, {}, {}, {}, {}
    for g in sorted(set(a)):
        mask = a == g; wg = w[mask]/w[mask].sum()
        per_group[g] = {"n":int(mask.sum()), "accuracy":float(wg @ (chosen[mask] == y[mask]))}
        selection[g], tpr[g], fpr[g], expected_selection[g] = [], [], [], []
        for j in range(k):
            positive, selected = y == j, chosen == j
            def rate(numerator, denominator):
                return float(w[numerator].sum()/w[denominator].sum()) if w[denominator].sum() else None
            selection[g].append(rate(mask & selected, mask))
            expected_selection[g].append(float(wg @ policy[mask, j]))
            tpr[g].append(rate(mask & positive & selected, mask & positive))
            fpr[g].append(rate(mask & ~positive & selected, mask & ~positive))
        per_group[g].update(selection_by_class=selection[g], sensitivity_by_class=tpr[g], fpr_by_class=fpr[g],
                            class_counts=[int(np.sum(mask & (y == j))) for j in range(k)],
                            expected_selection_by_class=expected_selection[g])
    dp = [_span([selection[g][j] for g in eligible]) for j in range(k)]
    tp = [_span([tpr[g][j] for g in eligible]) if all(tpr[g][j] is not None for g in eligible) else None for j in range(k)]
    fp = [_span([fpr[g][j] for g in eligible]) if all(fpr[g][j] is not None for g in eligible) else None for j in range(k)]
    expected = [_span([expected_selection[g][j] for g in eligible]) for j in range(k)]
    complete_max = lambda values: max(values) if values and all(v is not None for v in values) else None
    return {"accuracy":float(w @ (chosen == y)),
            "macro_f1":float(f1_score(y, chosen, labels=np.arange(k), average="macro", sample_weight=w, zero_division=0)),
            "expected_accuracy":float(w @ policy[np.arange(len(y)), y]),
            "dp_gap":complete_max(dp), "expected_dp_gap":complete_max(expected),
            "eopp_gap":complete_max(tp), "eodds_gap":complete_max(tp+fp)}, per_group


def reference_metadata(key):
    refs = json.loads(Path(__file__).with_name("references.json").read_text(encoding="utf-8"))
    return refs[key]


def run_native_posthoc(cfg, task, val_prediction, val_y, val_group, test_prediction, test_y,
                      test_group, val_weight=None, test_weight=None, cluster=None):
    """No model is fitted here and no test observation enters any fit call."""
    methods = cfg.get("reporting", {}).get("methods", ["baseline"])
    if len(methods) == 1 and methods[0] == "baseline":
        return [], {}, {}
    minimum, seed = cfg.get("metrics", {}).get("min_group_n", 30), cfg["seed"]
    states, predictions, objects = [], {}, {}
    for name in methods:
        spec = POSTHOC.get(name, {"label":"Baseline", "objective":"Unadjusted fitted model", "reference":None})
        row = {"method":name, "label":spec["label"], "objective":spec["objective"],
               "status":"executed", "fit_partition":"none" if name == "baseline" else "validation",
               "calibration_n":len(val_y), "needs_group":name != "baseline"}
        params = cfg.get("posthoc", {}).get(name, {})
        row["params"] = params
        if spec["reference"]:
            row["reference"] = reference_metadata(spec["reference"])
        try:
            obj, interval = None, None
            if task == "regression":
                pred = np.asarray(test_prediction).copy()
                if name in ("regression_wasserstein", "regression_partial_transport"):
                    alpha = 0. if name == "regression_wasserstein" else .5
                    obj = WassersteinRepair(**{"alpha":alpha, **params}).fit(val_prediction, val_group, val_weight)
                    pred = obj.transform(test_prediction, test_group)
                elif name == "regression_group_conformal":
                    obj = GroupConformal(**params).fit(val_prediction, val_y, val_group, val_weight, cluster)
                    interval = obj.transform(test_prediction, test_group)
                    row["interval_target"] = "new-cluster simultaneous coverage within group" if obj.clustered else "group-conditional marginal coverage"
                    row["calibration_units"] = obj.counts
                    row["unbounded_intervals"] = int(np.isinf(interval).any(axis=1).sum())
                row["metrics"], row["groups"] = regression_summary(test_y, pred, test_group, test_weight, minimum, interval)
                predictions[name] = {"prediction":pred}
                if interval is not None:
                    predictions[name].update(lower=interval[:, 0], upper=interval[:, 1])
            else:
                p = np.asarray(test_prediction)
                chosen = p.argmax(axis=1)
                policy = np.eye(p.shape[1])[chosen]
                if name == "multiclass_lp":
                    obj = MulticlassTransitionLP(**params).fit(val_prediction, val_y, val_group, val_weight)
                elif name == "multiclass_fairprojection":
                    obj = FairProjection(**params).fit(val_prediction, val_group, val_weight)
                elif name in ("multiclass_linearpost", "multiclass_ot_dp"):
                    if name == "multiclass_ot_dp" and params.get("constraint", "dp") != "dp":
                        raise ValueError("Optimal-transport DP supports only the DP constraint")
                    obj = LinearPost(**{"seed":seed, **params}).fit(val_prediction, val_group, val_weight)
                if obj is not None:
                    policy = obj.transform(test_prediction, test_group)
                    chosen = sample_policy(policy, seed)
                    row["primal_fit_gap"] = obj.calibration_violation
                row["metrics"], row["groups"] = multiclass_summary(test_y, chosen, policy, test_group, test_weight, minimum)
                predictions[name] = {"prediction":chosen, "policy":policy}
            if obj is not None:
                objects[name] = obj
        except IncompatiblePostprocessor as exc:
            row.update(status="incompatible", reason=str(exc))
        except Exception as exc:
            row.update(status="failed", reason=f"{type(exc).__name__}: {exc}")
        states.append(row)
    return states, predictions, objects
