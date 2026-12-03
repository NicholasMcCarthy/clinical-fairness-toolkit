"""Generate CLI commands for rerunning missing experiments.

This script inspects outputs/results.csv, identifies (dataset, model, method,
method_params, include_sensitive) combinations that are missing one or more
seeds, and prints/returns aggregated CLI commands that can be used to rerun the
missing experiments. Experiments are grouped so that the minimal number of CLI
invocations (one per unique combination) are produced, with all missing seeds
listed in a single command.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Iterable, List

import pandas as pd

# Canonical seed set used across benchmarks.
EXPECTED_SEEDS = {42, 1337, 9001, 1988, 2001}


def _classify_status(row: pd.Series) -> str:
    if row.get("test_method_skipped_missing_aif360") is True:
        return "skipped_aif360"
    if row.get("test_method_skipped_missing_fairlearn") is True:
        return "skipped_fairlearn"
    if row.get("test_method_skipped_degenerate") is True:
        return "skipped_degenerate"
    if pd.isna(row.get("duration_seconds")):
        return "failed"
    return "ok"


def _dedupe_runs(df: pd.DataFrame) -> pd.DataFrame:
    """Keep only one row per dataset/model/method/params/seed (prefer OK)."""

    df = df.copy()
    df["status"] = df.apply(_classify_status, axis=1)
    status_order: Dict[str, int] = {
        "ok": 0,
        "skipped_aif360": 1,
        "skipped_fairlearn": 2,
        "skipped_degenerate": 3,
        "failed": 4,
    }
    df["status_rank"] = df["status"].map(status_order).fillna(5)

    key_cols = [
        "dataset",
        "model",
        "method",
        "method_params",
        "include_sensitive",
        "seed",
    ]
    df = (
        df.sort_values(key_cols + ["status_rank", "run_id"])
        .drop_duplicates(subset=key_cols, keep="first")
        .drop(columns="status_rank")
    )
    return df


def _summarize_missing(df: pd.DataFrame) -> pd.DataFrame:
    group_cols = [
        "dataset",
        "model",
        "method",
        "method_params",
        "include_sensitive",
    ]
    rows = []
    for key, sub in df.groupby(group_cols, dropna=False):
        dataset, model, method, method_params, include_sensitive = key
        seeds = sorted(int(s) for s in sub["seed"])
        missing = sorted(EXPECTED_SEEDS - set(seeds))
        rows.append(
            {
                "dataset": dataset,
                "model": model,
                "method": method,
                "method_params": method_params if isinstance(method_params, str) else "",
                "include_sensitive": include_sensitive,
                "missing_seeds": missing,
            }
        )
    summary = pd.DataFrame(rows)
    return summary[summary["missing_seeds"].apply(bool)].reset_index(drop=True)


def _build_cli_command(row: pd.Series) -> str:
    parts: List[str] = ["python -m cft.cli benchmark"]
    parts.append(f"--datasets {row['dataset']}")
    parts.append(f"--models {row['model']}")
    parts.append(f"--methods {row['method']}")
    seeds = " ".join(str(int(s)) for s in row["missing_seeds"])
    parts.append(f"--seeds {seeds}")

    include_sensitive = row.get("include_sensitive")
    if pd.notna(include_sensitive):
        if bool(include_sensitive):
            parts.append("--include-sensitive true")
        else:
            parts.append("--include-sensitive false")

    method_params = row.get("method_params")
    if isinstance(method_params, str) and method_params:
        for pair in method_params.split(";"):
            pair = pair.strip()
            if not pair:
                continue
            parts.append(f"--method-param {pair}")

    return " ".join(parts)


def generate_missing_commands(results_csv: str) -> List[str]:
    df = pd.read_csv(results_csv)
    df = _dedupe_runs(df)
    summary = _summarize_missing(df)
    commands = [_build_cli_command(row) for _, row in summary.iterrows()]
    return commands


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate CLI commands for missing experiments")
    parser.add_argument("--results", default="outputs/results.csv", help="Path to results.csv")
    parser.add_argument("--out", default=None, help="Optional output file to write commands")
    args = parser.parse_args()

    commands = generate_missing_commands(args.results)
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text("\n".join(commands) + "\n", encoding="utf-8")
        print(f"Wrote {len(commands)} commands to {out_path}")
    else:
        for cmd in commands:
            print(cmd)


if __name__ == "__main__":
    main()
