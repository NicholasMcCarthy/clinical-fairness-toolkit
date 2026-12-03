from __future__ import annotations

import csv
import datetime as dt
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Union

import pandas as pd


def make_run_id(cfg: Dict[str, Any]) -> str:
    """Create a run id from a UTC timestamp prefix and a config hash.

    The hash covers the entire config (including method, when present via
    ``{**cfg, "method": m}``), so distinct runs get distinct ids. A short
    timestamp prefix keeps ids human-sortable. The hash -- not the timestamp --
    guarantees uniqueness, so many runs created within the same second (serial
    fast runs, or parallel workers) never collide.

    Note: the id is NOT deterministic across invocations because it includes a
    live UTC timestamp. Skip-existing logic relies on a separate timestamp-free
    ``config_fingerprint`` stored in each run's ``metrics.json``.
    """

    ts = dt.datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    blob = json.dumps(cfg, sort_keys=True).encode("utf-8")
    h = hashlib.sha256(blob).hexdigest()[:12]
    return f"{ts}_{h}"


def ensure_dir(p: Union[str, Path]) -> Path:
    path = Path(p)
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_json(path: Union[str, Path], payload: Dict[str, Any]) -> None:
    p = Path(path)
    ensure_dir(p.parent)
    p.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def write_text(path: Union[str, Path], text: str) -> None:
    p = Path(path)
    ensure_dir(p.parent)
    p.write_text(text, encoding="utf-8")


def write_parquet(path: Union[str, Path], df: pd.DataFrame) -> None:
    p = Path(path)
    ensure_dir(p.parent)
    df.to_parquet(p, index=False)


def append_results_csv(path: Union[str, Path], row: Dict[str, Any]) -> None:
    """Append a result row to a CSV file using csv.DictWriter.

    Using csv.DictWriter (rather than pd.DataFrame.to_csv) ensures that fields
    containing commas, semicolons, or newlines are properly quoted, preventing
    ragged-row parse errors on re-read.  When the file does not yet exist the
    header is written first.  When the file already exists the new row's keys
    are written in the order they appear, with any keys not present in the
    existing header appended at the end so the file stays self-consistent.
    """
    p = Path(path)
    ensure_dir(p.parent)

    fieldnames = list(row.keys())

    if not p.exists():
        with p.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader()
            writer.writerow(row)
    else:
        # Read existing header to preserve column order and detect new columns.
        with p.open("r", newline="", encoding="utf-8") as fh:
            existing_fields = next(csv.reader(fh))
        # Merge: keep existing order, append any genuinely new columns.
        new_fields = [f for f in fieldnames if f not in existing_fields]
        merged = existing_fields + new_fields
        with p.open("a", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=merged, extrasaction="ignore")
            writer.writerow(row)
