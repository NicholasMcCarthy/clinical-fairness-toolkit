from __future__ import annotations

import argparse
import json
from collections import defaultdict
from dataclasses import dataclass
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import pandas as pd

from cft.cli import _deep_update, _load_benchmark_config, _parse_entry, _parse_method_entry


EXPECTED_COLS = [
    "config",
    "dataset",
    "model",
    "method",
    "method_params",
    "seed",
    "include_sensitive",
]

OUTPUT_COLS = EXPECTED_COLS + [
    "status",
    "status_reason",
    "run_id",
    "metrics_path",
    "timestamp",
    "extra_flags",
]


@dataclass(frozen=True)
class ExpectedKey:
    config: str
    dataset: str
    model: str
    method: str
    method_params: str
    seed: int
    include_sensitive: bool


def _copy_cfg(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Deep copy via json round-trip (cfg only contains JSON-safe types)."""

    return json.loads(json.dumps(cfg))


def _apply_model_overrides(target: Dict[str, Any], overrides: Dict[str, Any]) -> None:
    overrides = dict(overrides)
    params = overrides.pop("params", None)
    if params:
        target.setdefault("params", {}).update(params)
    target.update(overrides)


def _build_expected_from_config(cfg_path: str) -> List[ExpectedKey]:
    base_cfg, matrix = _load_benchmark_config(cfg_path)
    datasets = matrix.get("datasets") or []
    models = matrix.get("models") or []
    methods = matrix.get("methods") or []
    seeds = matrix.get("seeds") or [base_cfg.get("seed", 42)]
    include_sensitive_override = matrix.get("include_sensitive")

    expected: List[ExpectedKey] = []

    for seed in seeds:
        for ds_entry in datasets:
            dataset_name, dataset_overrides = _parse_entry(ds_entry)
            for model_entry in models:
                model_name, model_overrides = _parse_entry(model_entry)
                for method_entry in methods:
                    method_name, method_overrides = _parse_method_entry(method_entry)

                    cfg = _copy_cfg(base_cfg)
                    cfg["seed"] = int(seed)
                    cfg.setdefault("dataset", {})["name"] = dataset_name
                    if dataset_overrides:
                        _deep_update(cfg, dataset_overrides)
                    cfg.setdefault("model", {})["name"] = model_name
                    _apply_model_overrides(cfg["model"], model_overrides)
                    if include_sensitive_override is not None:
                        cfg.setdefault("features", {})["include_sensitive"] = bool(include_sensitive_override)
                    if method_overrides:
                        _deep_update(cfg, method_overrides)

                    cfg.setdefault("method", {})
                    cfg["method"].setdefault("params", {})
                    method_params = cfg["method"].get("params", {})
                    method_params_json = json.dumps(method_params, sort_keys=True)

                    include_sensitive = bool(cfg.get("features", {}).get("include_sensitive", True))
                    expected.append(
                        ExpectedKey(
                            config=cfg_path,
                            dataset=dataset_name,
                            model=model_name,
                            method=method_name,
                            seed=int(seed),
                            include_sensitive=include_sensitive,
                            method_params=method_params_json,
                        )
                    )

    return expected


def _collect_expected(config_paths: Iterable[str]) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for cfg_path in config_paths:
        for key in _build_expected_from_config(cfg_path):
            rows.append({
                "config": key.config,
                "dataset": key.dataset,
                "model": key.model,
                "method": key.method,
                "method_params": key.method_params,
                "seed": key.seed,
                "include_sensitive": key.include_sensitive,
            })
    if not rows:
        return pd.DataFrame(columns=EXPECTED_COLS)
    return pd.DataFrame(rows, columns=EXPECTED_COLS)


def _scan_metrics_files(outputs_dir: str) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    metrics_paths = list(Path(outputs_dir).glob("**/metrics.json"))
    total = len(metrics_paths)
    if total == 0:
        print(f"[verify] No metrics.json files found under {outputs_dir}")
        return pd.DataFrame(columns=[
            "dataset",
            "model",
            "method",
            "method_params",
            "seed",
            "include_sensitive",
            "run_id",
            "metrics_path",
            "timestamp",
            "status",
            "status_reason",
            "extra_flags",
        ])

    print(f"[verify] Scanning {total} metrics.json files in {outputs_dir}...")
    start = time.perf_counter()

    for idx, metrics_path in enumerate(metrics_paths, 1):
        try:
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        except Exception:
            continue

        dataset = metrics.get("dataset")
        model = metrics.get("model")
        method = metrics.get("method")
        seed = metrics.get("seed")
        include_sensitive = metrics.get("include_sensitive")
        if dataset is None or model is None or method is None or seed is None:
            continue

        ts = metrics.get("ts") or metrics.get("timestamp")
        if not ts:
            ts = datetime.fromtimestamp(metrics_path.stat().st_mtime).isoformat()

        status = "ok"
        status_reason = ""
        extra_flags: List[str] = []
        method_params: Dict[str, Any] = {}
        test_metrics: Dict[str, Any] = metrics.get("test", {})
        for key in test_metrics:
            if key.startswith("method_") and test_metrics.get(key) is True:
                flag = key.replace("method_", "")
                if flag == "skipped_missing_aif360":
                    status = "skipped"
                    status_reason = "missing_dependency_aif360"
                elif flag == "skipped_missing_fairlearn":
                    status = "skipped"
                    status_reason = "missing_dependency_fairlearn"
                elif flag == "skipped_degenerate":
                    status = "skipped"
                    status_reason = "degenerate_labels_group"
                extra_flags.append(flag)
            elif key.startswith("method_"):
                param_name = key.replace("method_", "")
                method_params[param_name] = test_metrics.get(key)

        rows.append({
            "dataset": dataset,
            "model": model,
            "method": method,
            "method_params": json.dumps(method_params, sort_keys=True) if method_params else "{}",
            "seed": int(seed),
            "include_sensitive": bool(include_sensitive) if include_sensitive is not None else True,
            "run_id": metrics.get("run_id"),
            "metrics_path": str(metrics_path),
            "timestamp": ts,
            "status": status,
            "status_reason": status_reason,
            "extra_flags": ";".join(extra_flags) if extra_flags else "",
        })

        if idx % max(1, total // 20 or 1) == 0 or idx == total:
            elapsed = time.perf_counter() - start
            rate = idx / elapsed if elapsed > 0 else 0.0
            remaining = (total - idx) / rate if rate > 0 else 0.0
            print(
                f"[verify] Processed {idx}/{total} ({idx/total:.0%}) metrics files; "
                f"elapsed {elapsed:.1f}s, est. remaining {remaining:.1f}s",
                end="\r" if idx != total else "\n",
            )

    if not rows:
        return pd.DataFrame(columns=["dataset", "model", "method", "seed", "include_sensitive", "run_id", "metrics_path", "timestamp", "status", "status_reason", "extra_flags"])

    df = pd.DataFrame(rows)

    df.sort_values("timestamp", inplace=True)
    df = df.drop_duplicates(
        subset=["dataset", "model", "method", "method_params", "seed", "include_sensitive"],
        keep="last",
    )
    return df


def _merge_expected_observed(expected_df: pd.DataFrame, observed_df: pd.DataFrame) -> pd.DataFrame:
    merged = expected_df.merge(
        observed_df,
        on=["dataset", "model", "method", "method_params", "seed", "include_sensitive"],
        how="left",
    )

    def _classify(row: pd.Series) -> Tuple[str, str]:
        if pd.isna(row.get("metrics_path")):
            return "missing", "no_metrics_found"
        status = row.get("status") or "ok"
        reason = row.get("status_reason") or ""
        return status, reason

    status_info = merged.apply(_classify, axis=1, result_type="expand")
    merged["status"] = status_info[0]
    merged["status_reason"] = status_info[1]
    merged.fillna({"run_id": "", "metrics_path": "", "timestamp": "", "extra_flags": ""}, inplace=True)
    return merged[OUTPUT_COLS]


def _write_summary(verify_df: pd.DataFrame, summary_path: str) -> None:
    group_cols = ["dataset", "model", "method", "include_sensitive"]
    rows = []
    for key, sub in verify_df.groupby(group_cols):
        dataset, model, method, include_sensitive = key
        counts = sub["status"].value_counts().to_dict()
        rows.append({
            "dataset": dataset,
            "model": model,
            "method": method,
            "include_sensitive": include_sensitive,
            "n_seeds_expected": len(sub),
            "n_seeds_ok": counts.get("ok", 0),
            "n_seeds_skipped": counts.get("skipped", 0),
            "n_seeds_failed": counts.get("failed", 0),
            "n_seeds_missing": counts.get("missing", 0),
        })

    summary_df = pd.DataFrame(rows)
    Path(summary_path).parent.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(summary_path, index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate benchmark outputs and list missing runs.")
    parser.add_argument("--outputs", default="outputs/runs", help="Directory containing run artifacts (metrics.json).")
    parser.add_argument("--config", nargs="+", required=True, help="Benchmark config(s) to validate against.")
    parser.add_argument("--out", required=True, help="Path to write verify_results.csv")
    parser.add_argument("--summary", help="Optional path to write aggregation summary CSV")
    args = parser.parse_args()

    print("[verify] Loading benchmark configs...")
    expected_df = _collect_expected(args.config)
    if expected_df.empty:
        print("[verify] No expected runs found; check config paths.")
        return
    print(f"[verify] Expected runs: {len(expected_df)}")

    observed_df = _scan_metrics_files(args.outputs)
    print(f"[verify] Observed runs (unique combos): {len(observed_df)}")

    verify_df = _merge_expected_observed(expected_df, observed_df)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    verify_df.to_csv(out_path, index=False)
    print(f"[verify] Wrote verify results for {len(verify_df)} expected runs to {out_path}")
    status_counts = verify_df["status"].value_counts().to_dict()
    print("[verify] Status counts:", status_counts)

    if args.summary:
        _write_summary(verify_df, args.summary)
        print(f"[verify] Summary written to {args.summary}")


if __name__ == "__main__":
    main()
