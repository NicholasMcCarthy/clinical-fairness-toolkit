"""Native nonbinary targets; never route through the binary parquet cache."""
from dataclasses import dataclass
from pathlib import Path
import hashlib
import io
import zipfile

import numpy as np
import pandas as pd
import requests
from sklearn.datasets import load_diabetes
from sklearn.model_selection import GroupShuffleSplit, train_test_split


@dataclass
class TaskData:
    frame: pd.DataFrame
    target: str
    sensitive: str
    predictors: list
    parts: dict
    provenance: dict
    weights: str = None


def _uci_csv(identifier, filename, root):
    path = Path(root) / f"uci_{identifier}" / filename
    if not path.exists():
        slug = {571: "hcv+data"}[identifier]
        response = requests.get(f"https://archive.ics.uci.edu/static/public/{identifier}/{slug}.zip", timeout=120)
        response.raise_for_status()
        with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
            matches = [p for p in archive.namelist() if Path(p).name == filename]
            if len(matches) != 1:
                raise ValueError(f"Expected one {filename} in UCI archive")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(archive.read(matches[0]))
    return path


def _meps_csv(root):
    path = Path(root) / "meps_expenditure" / "h251.csv"
    if not path.exists():
        url = "https://meps.ahrq.gov/mepsweb/data_files/pufs/h251/h251dta.zip"
        response = requests.get(url, timeout=180)
        response.raise_for_status()
        with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
            files = [f for f in archive.namelist() if f.lower().endswith(".dta")]
            if len(files) != 1:
                raise ValueError("Expected one HC-251 Stata file")
            frame = pd.read_stata(io.BytesIO(archive.read(files[0])), convert_categoricals=False)
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(path, index=False)
        (path.parent / "source.json").write_text(__import__("json").dumps({"url": url, "archive_sha256": hashlib.sha256(response.content).hexdigest(), "rows": len(frame)}, indent=2), encoding="utf-8")
    return path


def load_task_data(cfg):
    from cft.tasks import task_type
    dataset, task = cfg["dataset"], task_type(cfg)
    name = dataset["name"]
    root = dataset.get("raw_dir", "data/raw")
    target, sensitive = dataset.get("label"), dataset.get("sensitive_attr")
    group, weight = dataset.get("group_id"), dataset.get("sample_weight")
    provenance = {"dataset": name}
    if name == "diabetes_progression":
        frame = load_diabetes(as_frame=True, scaled=False).frame
        target, sensitive = target or "target", sensitive or "sex"
        provenance["source"] = "sklearn.datasets.load_diabetes(scaled=False); recorded sex codes are retained"
    elif name == "hcv":
        path = Path(dataset["csv"]) if dataset.get("csv") else _uci_csv(571, "hcvdat0.csv", root)
        frame = pd.read_csv(path).drop(columns=["Unnamed: 0", "ID", "X"], errors="ignore")
        target, sensitive = target or "Category", sensitive or "Sex"
        provenance.update(source=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    elif name == "diabetes_multiclass":
        from .diabetes import _ensure_diabetic_csv
        path = _ensure_diabetic_csv(root)
        frame = pd.read_csv(path, na_values="?", low_memory=False)
        target, sensitive, group = target or "readmitted", sensitive or "gender", "patient_nbr"
        if not set(frame[target].dropna()).issubset({"<30", ">30", "NO"}):
            raise ValueError("Unknown diabetes readmission code")
        provenance.update(source=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    elif name == "meps_expenditure":
        path = dataset.get("csv") or _meps_csv(root)
        frame = pd.read_csv(path)
        target, sensitive = target or "TOTEXP23", sensitive or "SEX"
        weight = weight or "PERWT23F"
        # FAMIDYR is only a family letter reused across dwellings, not a global ID.
        group = group or "DUID"
        frame = frame.loc[pd.to_numeric(frame[weight], errors="raise") > 0].copy()
        if not dataset.get("predictor_columns"):
            raise ValueError("MEPS requires an explicit timing-reviewed predictor_columns list; expenditure components are not valid predictors")
        provenance.update(source=str(path), sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest(),
                          weighting="Positive full-year person weights; household-grouped partitions. Population uncertainty requires survey design.")
    elif name == "custom":
        path = dataset.get("csv") or dataset.get("train_csv")
        if not path or not target or not sensitive:
            raise ValueError("Custom task input requires csv, label and sensitive_attr")
        frame = pd.read_csv(path)
        provenance.update(source=str(path), sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest())
    else:
        raise ValueError(f"Unsupported nonbinary dataset {name!r}")
    frame["__source_row"] = frame.index.to_numpy()
    frame = frame.reset_index(drop=True)
    if target not in frame or sensitive not in frame or frame[target].isna().any():
        raise ValueError("Missing outcome or sensitive column; outcomes cannot be imputed")
    frame[sensitive] = frame[sensitive].fillna("Unknown").astype(str)
    attrs = dataset.get("extra_attributes", [])
    for attr in attrs:
        if attr == "AgeBand" and attr not in frame:
            age_col = dataset.get("age_column") or next((c for c in ("age", "Age", "AGE23X") if c in frame), None)
            if age_col is None:
                raise ValueError("AgeBand requires an explicit numeric age_column")
            age_values = pd.to_numeric(frame[age_col])
            if name == "meps_expenditure":
                age_values = age_values.where(age_values >= 0)
            frame[attr] = pd.cut(age_values, [-np.inf, 65, 80, np.inf], right=False,
                                 labels=["<65", "65-79", "80+"]).astype(object).fillna("Unknown").astype(str)
        else:
            frame[attr] = frame[attr].fillna("Unknown").astype(str)
    # Explicit audit-category eligibility policy; never reinterpret target classes.
    exclusions = []
    for column, values in dataset.get("exclude_values", {}).items():
        if column not in {sensitive, *attrs} or column not in frame:
            raise ValueError("exclude_values columns must be declared sensitive/audit attributes")
        if not isinstance(values, list) or not values:
            raise ValueError("exclude_values requires a nonempty list of recorded category values")
        before = len(frame)
        frame = frame.loc[~frame[column].astype(str).isin([str(v) for v in values])].copy()
        exclusions.append({"column": column, "values": values, "excluded_rows": before-len(frame),
                           "before_rows": before, "retained_rows": len(frame)})
    if exclusions:
        if frame.empty:
            raise ValueError("Audit-category exclusions removed all observations")
        provenance["row_exclusions"] = exclusions
        frame = frame.reset_index(drop=True)
    if task == "regression":
        frame[target] = pd.to_numeric(frame[target], errors="raise")
        if not np.isfinite(frame[target]).all():
            raise ValueError("Regression outcomes must be finite")
    else:
        frame[target] = frame[target].astype(str)
        if frame[target].nunique() < 3:
            raise ValueError("Multiclass input requires at least three observed classes")
    if weight:
        w = pd.to_numeric(frame[weight], errors="raise")
        if not np.isfinite(w).all() or (w <= 0).any():
            raise ValueError("Analysis weights must be finite and positive; filter excluded/nonresponding rows explicitly")
    forbidden = {target, sensitive, group, weight, "encounter_id", "patient_nbr", "AgeBand", "__source_row", *attrs}
    predictors = dataset.get("predictor_columns") or [c for c in frame if c not in forbidden]
    if set(predictors) & (forbidden - {None}):
        raise ValueError("Outcomes, identifiers, weights and audit attributes cannot be native baseline predictors")
    if not predictors:
        raise ValueError("No model predictors selected")
    if name == "meps_expenditure" and any(c.startswith(("TOTEXP", "TOTSLF", "TOTMCR", "TOTMCD", "TOTPRV", "OBXP", "IPXP", "RXEXP")) for c in predictors):
        raise ValueError("Expenditure components leak the expenditure target")
    if name == "meps_expenditure":
        # Preserve categorical reserved codes, including structural inapplicability,
        # as explicit categories. Negative numeric measurements are missing.
        numeric = [c for c in predictors if c not in dataset.get('categorical_columns', [])]
        frame[numeric] = frame[numeric].mask(frame[numeric] < 0)
    for column in dataset.get("categorical_columns", []):
        if column not in predictors:
            raise ValueError("Categorical model columns must be selected predictors")
        frame[column] = frame[column].astype(object)
    # Pandas missing object values must be ordinary numpy NaN for sklearn 1.4.
    frame[predictors] = frame[predictors].replace({pd.NA: np.nan})
    for column in predictors:
        if not pd.api.types.is_numeric_dtype(frame[column]):
            present = frame[column].notna()
            frame[column] = frame[column].astype(object)
            frame.loc[present, column] = frame.loc[present, column].map(str)
            frame.loc[~present, column] = np.nan
    ix = np.arange(len(frame))
    if group:
        if frame[group].isna().any():
            raise ValueError("Missing group identifiers cannot be split safely")
        dev, test = next(GroupShuffleSplit(n_splits=1, test_size=.2, random_state=cfg["seed"]).split(ix, groups=frame[group]))
        a, b = next(GroupShuffleSplit(n_splits=1, test_size=.2, random_state=cfg["seed"]).split(dev, groups=frame.iloc[dev][group]))
        train, val = dev[a], dev[b]
    else:
        stratify = frame[target] if task == "multiclass" else None
        dev, test = train_test_split(ix, test_size=.2, random_state=cfg["seed"], stratify=stratify)
        train, val = train_test_split(dev, test_size=.2, random_state=cfg["seed"], stratify=frame.iloc[dev][target] if stratify is not None else None)
    parts = {"train": train, "val": val, "test": test}
    if task == "multiclass" and set(frame.iloc[train][target]) != set(frame[target]):
        raise ValueError("Training partition lacks a class; revise the prespecified split rather than using test labels to fit")
    provenance.update(n=len(frame), grouped_by=group, predictors=predictors)
    return TaskData(frame, target, sensitive, list(predictors), parts, provenance, weight)
