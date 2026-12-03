"""Task contracts and the curated, software-validated default method surface.

Validation here means implemented and tested for this target contract, not
clinical validation. Legacy research methods remain in methods/catalog.py.
"""
from importlib.util import find_spec
from cft.posthoc.catalog import POSTHOC
from cft.posthoc.binary_external import BINARY_COMPARISONS

TASK_ALIASES = {"classification": "binary", "binary_classification": "binary",
                "multiclass_classification": "multiclass", "right_censored_survival": "survival"}
DEFAULT_MODELS = {"binary": ("logreg", "hgb"), "multiclass": ("logreg", "hgb"),
                  "regression": ("ridge", "hgb_regressor"), "survival": ("coxph", "survival_forest")}
CORE_DATASETS = {"binary": ("diabetes_uci", "heart_failure_clinical", "support2", "meps"),
                 "multiclass": ("diabetes_multiclass", "hcv"),
                 "regression": ("diabetes_progression", "meps_expenditure"),
                 "survival": ("support2_survival", "flchain")}
BINARY_POSTHOC = BINARY_COMPARISONS
# Additional models are selectable without changing generic task defaults.
SUPPORTED_MODELS = {**DEFAULT_MODELS, "regression": DEFAULT_MODELS["regression"] + ("tweedie",)}


def task_type(config):
    value = config.get("task", {}).get("type", "binary")
    value = TASK_ALIASES.get(value, value)
    if value not in DEFAULT_MODELS:
        raise ValueError(f"Unknown task {value!r}; choose {list(DEFAULT_MODELS)}")
    return value


def method_capability(task, method):
    task = TASK_ALIASES.get(task, task)
    if task not in DEFAULT_MODELS:
        raise ValueError(f"Unknown task {task!r}")
    native = POSTHOC.get(method, {})
    supported = method == "baseline" or (task == "binary" and method in BINARY_POSTHOC) or (native.get("task") == task and not native.get("native_incompatible"))
    return {"method": method, "task": task, "status": "supported" if supported else "incompatible",
            "validation": "software contract tests; not clinical validation" if supported else "not validated for the default task flow",
            "reason": "" if supported else native.get("native_incompatible", f"{method} is not validated for {task}; no baseline substitution is permitted")}


def validate_methods(config):
    task = task_type(config)
    methods = list(config.get("reporting", {}).get("methods", ["baseline"]))
    selected = config.get("method", {}).get("name", "baseline")
    if selected not in methods:
        methods.append(selected)
    if "baseline" not in methods:
        methods.insert(0, "baseline")
    for method in methods + [config.get("method", {}).get("name", "baseline")]:
        if task == "survival" and method == "survival_equisurv" and config.get("posthoc", {}).get(method, {}).get("curves_npz"):
            continue  # Explicit external-curve contract is checked against actual report partitions.
        status = method_capability(task, method)
        if status["status"] != "supported":
            raise ValueError(status["reason"])
    return methods


def model_capability(task, name):
    task = TASK_ALIASES.get(task, task)
    if name not in SUPPORTED_MODELS.get(task, ()):
        return {"status": "incompatible", "reason": f"Model {name!r} is not supported for {task}"}
    missing = [m for m in ("lifelines", "sksurv") if find_spec(m) is None] if task == "survival" else []
    return {"status": "missing_dependency" if missing else "supported",
            "reason": "Install cft[survival]: missing " + ", ".join(missing) if missing else ""}
