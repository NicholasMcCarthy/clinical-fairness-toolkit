"""SUPPORT2 loader (UCI id=880).

Study to Understand Prognoses and Preferences for Outcomes and Risks of
Treatments: ~9,100 seriously-ill hospitalized adults, a genuine clinical
*prognostic* task. Default target is in-hospital / short-term death
(``hospdead``); sex is the default sensitive attribute, with race available
for intersectional analysis.

Fetched via the ``ucimlrepo`` package when available (a light dependency),
with a direct-CSV fallback. Columns with heavy missingness that are really
downstream of the outcome (e.g. cost, follow-up aggregates) are dropped by
default; the remaining physiologic and demographic features are kept and
imputed downstream by the existing preprocessing pipeline.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Union

import numpy as np
import pandas as pd

from cft.datasets._frame_split import split_frame
from cft.datasets.base import DatasetSplit

_UCI_ID = 880

# Leakage-prone / post-outcome or near-duplicate-of-target columns.
_DEFAULT_DROP = [
    "death",        # long-term death indicator (target variant)
    "d.time",       # days of follow-up (post-outcome)
    "hospdead",     # kept only if it is the target; dropped otherwise below
    "slos", "charges", "totcst", "totmcst",  # length-of-stay / cost (post-hoc)
    "sfdm2",        # functional disability measured at follow-up
    "prg2m", "prg6m", "dnr", "dnrday",       # physician prognoses / DNR timing
    "adlp", "adls", "adlsc",                  # ADL follow-up aggregates
    # Source documentation advises against reusing findings from earlier models.
    "aps", "sps", "surv2m", "surv6m",
    "avtisst",      # average intervention intensity over days 3–25
]


def _fetch_support2(raw_dir: Union[str, Path]) -> pd.DataFrame:
    raw_dir = Path(raw_dir) / "support2"
    csv_path = raw_dir / "support2.csv"
    if csv_path.exists():
        return pd.read_csv(csv_path)

    try:
        from ucimlrepo import fetch_ucirepo
    except Exception as exc:  # noqa: BLE001
        raise ImportError(
            "SUPPORT2 needs `ucimlrepo` (pip install -e '.[ucimlrepo]', or "
            "pip install ucimlrepo), or place a "
            "support2.csv under data/raw/support2/ (UCI dataset id=880), or "
            "use the `custom` loader with your own CSV."
        ) from exc

    repo = fetch_ucirepo(id=_UCI_ID)
    df = pd.concat([repo.data.features, repo.data.targets], axis=1)
    raw_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(csv_path, index=False)
    return df


def load_support2(
    *,
    raw_dir: Union[str, Path] = "data/raw",
    sensitive_name: str = "sex",
    label_name: str = "hospdead",
    seed: int = 42,
    extra_attrs: Optional[List[str]] = None,
    drop_cols: Optional[List[str]] = None,
) -> DatasetSplit:
    df = _fetch_support2(raw_dir)
    df.columns = [str(c) for c in df.columns]

    if label_name not in df.columns:
        raise ValueError(
            f"SUPPORT2 label '{label_name}' not found. Available death-related "
            f"columns: {[c for c in df.columns if 'dead' in c or 'death' in c]}"
        )
    if sensitive_name not in df.columns:
        raise ValueError(f"SUPPORT2 sensitive column '{sensitive_name}' not found")

    # Drop leakage-prone columns, but never drop the chosen target or the
    # requested extra attributes.
    keep_safe = {label_name, sensitive_name, *(extra_attrs or [])}
    drops = [c for c in (_DEFAULT_DROP + list(drop_cols or [])) if c in df.columns and c not in keep_safe]
    df = df.drop(columns=drops)

    df[label_name] = (pd.to_numeric(df[label_name], errors="coerce").fillna(0) > 0.5).astype(int)
    df[sensitive_name] = df[sensitive_name].astype(str)

    # Coerce extra-attribute columns to str (filling NaN) so downstream
    # sensitive_combo sorting never mixes float-NaN with strings.
    for attr in (extra_attrs or []):
        if attr in df.columns and attr != label_name:
            df[attr] = df[attr].fillna("Unknown").astype(str)

    return split_frame(
        df,
        sensitive_name=sensitive_name,
        label_name=label_name,
        seed=seed,
        extra_attrs=extra_attrs or [],
    )
