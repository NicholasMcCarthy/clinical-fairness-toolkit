"""Aggregate outputs/results.csv across seeds -> outputs/results_agg.csv."""
from __future__ import annotations

import json
import numpy as np
import pandas as pd
from pathlib import Path


METRIC_COLS_PATTERN = "test_"
GROUP_COLS = ["dataset", "model", "method", "method_family", "include_sensitive", "method_params"]


def aggregate(df: pd.DataFrame) -> pd.DataFrame:
    numeric_metrics = [
        c for c in df.columns
        if c.startswith(METRIC_COLS_PATTERN) and c not in {
            "test_method_skipped_degenerate",
            "test_method_skipped_missing_fairlearn",
            "test_method_skipped_missing_aif360",
        }
    ]

    rows = []
    for key, grp in df.groupby(GROUP_COLS, dropna=False):
        row = dict(zip(GROUP_COLS, key if isinstance(key, tuple) else (key,)))
        row["n_seeds"] = int(len(grp))
        row["seeds"] = json.dumps(sorted(grp["seed"].dropna().astype(int).unique().tolist()))
        row["sources"] = json.dumps(sorted(grp["_source"].dropna().unique().tolist()))

        for col in numeric_metrics:
            vals = pd.to_numeric(grp[col], errors="coerce").dropna()
            if vals.empty:
                continue
            row[f"{col}_mean"] = float(vals.mean())
            row[f"{col}_std"]  = float(vals.std(ddof=0))
            row[f"{col}_ci95"] = float(1.96 * vals.std(ddof=0) / np.sqrt(len(vals))) if len(vals) > 1 else 0.0
            row[f"{col}_min"]  = float(vals.min())
            row[f"{col}_max"]  = float(vals.max())

        rows.append(row)

    return pd.DataFrame(rows)


def main() -> None:
    src = Path("outputs/results.csv")
    if not src.exists():
        raise FileNotFoundError(f"{src} not found. Run _consolidate_results.py first.")

    df = pd.read_csv(src, low_memory=False)
    print(f"Input: {len(df):,} rows, {len(df.columns)} cols")

    agg = aggregate(df)
    out = Path("outputs/results_agg.csv")
    agg.to_csv(out, index=False)
    print(f"Wrote {out}  ({len(agg):,} rows, {len(agg.columns)} cols)")

    # Summary by method family
    print("\nAggregated rows by method:")
    print(agg.groupby("method")["test_auroc_mean"].agg(["count", "mean"])
          .rename(columns={"count": "n_combos", "mean": "avg_auroc"})
          .round(4).sort_values("avg_auroc", ascending=False).to_string())


if __name__ == "__main__":
    main()
