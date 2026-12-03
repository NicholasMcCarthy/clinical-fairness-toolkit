"""Build a post-hoc run manifest from existing outputs/runs/* artefacts.

Scans each run directory for metrics.json and preds.parquet, classifying
each run into a structured status. Writes run_manifest.csv.

Usage:
  python scripts/build_run_manifest.py --runs outputs/runs --out outputs/run_manifest.csv
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


STATUS_EVALUABLE = "SUCCESS_EVALUABLE"
STATUS_FAIRNESS_UNDEFINED = "SUCCESS_FAIRNESS_UNDEFINED"
STATUS_COLLAPSED = "SUCCESS_COLLAPSED"
STATUS_DEPRECATED = "SKIPPED_DEPRECATED"
STATUS_FAILED = "FAILED_IMPLEMENTATION"

# Methods deprecated from canonical analyses.
DEPRECATED = {"cf_dro_kl", "cf_dro_kl_constrained"}


def _is_fairness_undefined(metrics: dict) -> bool:
    """True when fairness gaps are NaN / missing for the test split."""
    test = metrics.get("test", {})
    for key in ("dp_gap", "eopp_gap", "eodds_gap"):
        v = test.get(key)
        if v is not None and not (isinstance(v, float) and np.isnan(v)):
            return False
    return True  # all gaps are NaN or absent


def _is_collapsed(metrics: dict) -> bool:
    test = metrics.get("test", {})
    return bool(test.get("collapsed", False))


def classify_run(run_dir: Path) -> dict:
    """Classify a single run directory into a manifest record."""
    metrics_path = run_dir / "metrics.json"
    preds_path = run_dir / "preds.parquet"
    record = {
        "run_id": run_dir.name,
        "artefact_path": str(run_dir),
        "has_metrics": metrics_path.exists(),
        "has_preds": preds_path.exists(),
    }

    if not metrics_path.exists():
        record["status"] = STATUS_FAILED
        record["error_reason"] = "missing metrics.json"
        return record

    try:
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    except Exception as e:
        record["status"] = STATUS_FAILED
        record["error_reason"] = f"metrics.json parse error: {e}"
        return record

    record["dataset"] = metrics.get("dataset", "")
    record["model"] = metrics.get("model", "")
    record["method"] = metrics.get("method", "")
    record["seed"] = metrics.get("seed", "")
    record["config_fingerprint"] = metrics.get("config_fingerprint", "")
    record["method_family"] = metrics.get("method_family", "")
    record["include_sensitive"] = metrics.get("include_sensitive", "")
    record["deploy_requires_A"] = metrics.get("deploy_requires_A", "")
    record["mitigation_requires_A"] = metrics.get("mitigation_requires_A", "")
    record["method_params"] = json.dumps(metrics.get("method_params", {}))

    method = record["method"]
    if method in DEPRECATED:
        record["status"] = STATUS_DEPRECATED
        return record
    if _is_collapsed(metrics):
        record["status"] = STATUS_COLLAPSED
        return record
    if _is_fairness_undefined(metrics):
        record["status"] = STATUS_FAIRNESS_UNDEFINED
        return record
    record["status"] = STATUS_EVALUABLE
    return record


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="outputs/runs")
    ap.add_argument("--out", default="outputs/run_manifest.csv")
    args = ap.parse_args()

    runs_dir = Path(args.runs)
    if not runs_dir.exists():
        print(f"No runs directory at {runs_dir}; creating empty manifest.")
        pd.DataFrame().to_csv(args.out, index=False)
        return

    records = []
    for d in sorted(runs_dir.iterdir()):
        if d.is_dir():
            records.append(classify_run(d))

    df = pd.DataFrame(records)
    df.to_csv(args.out, index=False)
    print(f"Manifest: {len(df)} runs -> {args.out}")
    if len(df):
        print(df["status"].value_counts().to_string())


if __name__ == "__main__":
    main()
