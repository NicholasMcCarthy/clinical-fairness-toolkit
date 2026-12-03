from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Iterable, List, Tuple

import pandas as pd


@dataclass(frozen=True)
class AnonymizeConfig:
    remove_columns: List[str]
    tokenize_columns: List[str]
    tokenize_prefix: str = "tok"
    token_length: int = 12


def apply_anonymization(df: pd.DataFrame, cfg: AnonymizeConfig) -> Tuple[pd.DataFrame, List[str]]:
    out = df.copy()
    logs: List[str] = []

    remove_cols = [c for c in cfg.remove_columns if c in out.columns]
    if remove_cols:
        out = out.drop(columns=remove_cols)
        logs.append(f"Removed columns: {remove_cols}")

    tokenize_cols = [c for c in cfg.tokenize_columns if c in out.columns and c not in remove_cols]
    if tokenize_cols:
        for col in tokenize_cols:
            out[col] = out[col].astype(str).map(
                lambda value: f"{cfg.tokenize_prefix}_{_stable_token(value, length=cfg.token_length)}"
            )
        logs.append(f"Tokenized columns: {tokenize_cols}")

    if not logs:
        logs.append("No anonymization applied")
    return out, logs


def _stable_token(value: str, *, length: int) -> str:
    digest = hashlib.sha256(value.encode("utf-8")).hexdigest()
    return digest[: max(4, int(length))]


def common_columns(*frames: Iterable[str]) -> List[str]:
    sets = [set(cols) for cols in frames if cols]
    if not sets:
        return []
    shared = set.intersection(*sets)
    return sorted(shared)
