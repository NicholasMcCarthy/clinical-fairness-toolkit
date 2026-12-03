"""Download and inspect full public survival sources without training or imputation.

Uses only existing core dependencies. Raw files live under ignored data/;
this does not register a survival model or change the classification loaders.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import zipfile

import pandas as pd
import requests
from scipy.io import arff


SOURCES = {
    "support2": {
        "url": "https://hbiostat.org/data/repo/support2csv.zip",
        "filename": "support2csv.zip", "expected_rows": 9105,
        "duration": "d.time", "event": "death", "groups": ["sex", "race"],
        "horizons": [60, 180, 365],
        "documentation": "https://hbiostat.org/data/repo/supportdesc",
        "terms": "https://hbiostat.org/data/",
        "citation": "Data obtained from https://hbiostat.org/data courtesy of the Vanderbilt University Department of Biostatistics; cite the original SUPPORT prognostic-model paper.",
    },
    "flchain": {
        "url": "https://raw.githubusercontent.com/sebp/scikit-survival/v0.22.2/sksurv/datasets/data/flchain.arff",
        "filename": "flchain.arff", "expected_rows": 7874,
        "duration": "futime", "event": "death", "groups": ["sex"],
        "event_mapping": {"alive": 0, "dead": 1},
        "horizons": [365, 1095, 1825],
        "documentation": "https://scikit-survival.readthedocs.io/en/stable/api/generated/sksurv.datasets.load_flchain.html",
        "terms": "https://github.com/sebp/scikit-survival/tree/v0.22.2",
        "citation": "Dispenzieri et al. (2012), Mayo Clinic Proceedings 87:512-523, doi:10.1016/j.mayocp.2012.03.009. Downloaded from the versioned scikit-survival data distribution; no broader redistribution licence is asserted.",
    },
}


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def fetch(name: str, root: Path, refresh: bool) -> tuple[str, dict]:
    spec = SOURCES[name]
    folder = root / name
    folder.mkdir(parents=True, exist_ok=True)
    raw = folder / spec["filename"]
    info_path = folder / "download.json"
    if raw.exists() and info_path.exists() and not refresh:
        info = json.loads(info_path.read_text(encoding="utf-8"))
        if digest(raw.read_bytes()) != info["raw_sha256"]:
            raise ValueError(f"Cached raw file hash differs from manifest: {raw}")
    else:
        response = requests.get(spec["url"], timeout=(20, 120))
        response.raise_for_status()
        data = response.content
        if not data:
            raise ValueError(f"Empty download: {name}")
        raw.write_bytes(data)
        info = {
            "source_url": spec["url"], "resolved_url": response.url,
            "retrieved_utc": datetime.now(timezone.utc).isoformat(),
            "etag": response.headers.get("ETag"),
            "last_modified": response.headers.get("Last-Modified"),
            "raw_sha256": digest(data), "raw_bytes": len(data),
            "documentation": spec["documentation"], "terms": spec["terms"],
            "citation": spec["citation"],
        }
        info_path.write_text(json.dumps(info, indent=2), encoding="utf-8")
    if name == "support2":
        with zipfile.ZipFile(raw) as archive:
            matches = [p for p in archive.namelist() if Path(p).name.lower() == "support2.csv"]
            if len(matches) != 1:
                raise ValueError(f"Unexpected SUPPORT2 archive members: {archive.namelist()}")
            content = archive.read(matches[0])
        csv_path = folder / "support2.csv"
        csv_path.write_bytes(content)
        frame = pd.read_csv(io.BytesIO(content))
    else:
        records, _ = arff.loadarff(raw)
        frame = pd.DataFrame(records)
        for column in frame.select_dtypes(include=["object", "str"]).columns:
            frame[column] = frame[column].map(lambda v: v.decode("utf-8") if isinstance(v, bytes) else v)
            frame[column] = frame[column].replace("?", pd.NA)
        csv_path = folder / "flchain.csv"
        frame.to_csv(csv_path, index=False, lineterminator="\n")
    if len(frame) != spec["expected_rows"]:
        raise ValueError(f"Unexpected {name} row count: {len(frame)}")
    time = pd.to_numeric(frame[spec["duration"]], errors="raise")
    event_mapping = spec.get("event_mapping")
    event = frame[spec["event"]].map(event_mapping) if event_mapping else pd.to_numeric(frame[spec["event"]], errors="raise")
    if time.isna().any() or (time < 0).any() or event.isna().any() or not event.isin([0, 1]).all():
        raise ValueError(f"Invalid survival targets in {name}")
    groups = {}
    for column in spec["groups"]:
        labels = frame[column].astype("string").fillna("<missing>")
        groups[column] = {
            str(label): {"n": int(mask.sum()), "events": int(event[mask].sum()),
                         "censored": int((1 - event[mask]).sum())}
            for label in sorted(labels.unique())
            for mask in [labels.eq(label)]
        }
    horizons = {}
    for horizon in spec["horizons"]:
        case = event.eq(1) & time.le(horizon)
        control = time.gt(horizon)
        unknown = event.eq(0) & time.le(horizon)
        assert (case.astype(int) + control.astype(int) + unknown.astype(int)).eq(1).all()
        horizons[str(horizon)] = {
            "observed_cases_by_horizon": int(case.sum()),
            "observed_beyond_horizon": int(control.sum()),
            "censored_on_or_before_horizon": int(unknown.sum()),
        }
    summary = {
        "rows": len(frame), "columns": list(frame.columns),
        "duration_column": spec["duration"], "event_column": spec["event"],
        "event_mapping_for_summary": event_mapping or {"0": "censored", "1": "event"},
        "time_unit": "days", "events": int(event.sum()),
        "censored": int((1 - event).sum()), "censoring_fraction": float((1 - event).mean()),
        "zero_duration_rows": int(time.eq(0).sum()),
        "observed_duration_quantiles_days": {str(k): float(v) for k, v in time.quantile([0, .25, .5, .75, 1]).items()},
        "missing_by_column": {str(k): int(v) for k, v in frame.isna().sum().items() if v},
        "audit_groups": groups, "horizon_support_counts": horizons,
        "csv_sha256": digest(csv_path.read_bytes()),
        "csv_path": str(csv_path.resolve()), "source": info,
        "preparation": "No imputation, outcome recoding, row exclusion, model training or train/test splitting. FLCHAIN ARFF nominal bytes decoded and '?' converted to CSV missing cells.",
        "limitations": "Observed duration quantiles are not reverse-KM median follow-up. Horizon counts are descriptive, not IPCW estimates. Zero-duration rows are retained for an explicit future analysis policy.",
    }
    (folder / "assessment.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return name, summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=Path("data/raw/survival_public"))
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(fetch, name, args.out_dir, args.refresh) for name in SOURCES]
        results = dict(future.result() for future in futures)
    (args.out_dir / "manifest.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    for name, summary in results.items():
        print(f"{name}: n={summary['rows']}, events={summary['events']}, censored={summary['censored']}, zero durations={summary['zero_duration_rows']}")
        print(summary["csv_path"])


if __name__ == "__main__":
    main()
