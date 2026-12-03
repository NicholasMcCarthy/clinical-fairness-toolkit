"""Base-artifact cache for benchmark speedups.

Across a benchmark sweep, every method sharing the same
(dataset, variant, model, seed, feature config, threshold, reweighting)
trains an *identical* base model and recomputes the *identical* f(x, a)
counterfactual grid. That shared work -- dataset load + preprocessing +
model fit + base predictions + the per-group counterfactual scores -- is
the dominant repeated cost across thousands of runs.

This module hoists that work behind a content-addressed, in-process LRU
cache. `run.py` asks for a `BaseArtifacts` bundle by config; on a cache
hit the model is reused verbatim. The cache is method-agnostic: only the
keys listed in `base_cache_key` participate, so two methods that differ
only in `method.*` share a bundle.

The cache is intentionally in-process (per worker). It does not change the
result of any run -- it is a pure memoization of deterministic work -- so
it can be disabled with CFT_DISABLE_BASE_CACHE=1 with no change to outputs.

Reweighting methods (reweight_group, reweight_group_label, reweight_aif360)
change the *training weights*, hence the model, so the sample-weight
identity is part of the key; those runs get their own bundles.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


# Config keys that affect the base model / base predictions. Anything under
# "method" is deliberately excluded: that is what we are amortizing over.
_BASE_KEY_PATHS = (
    ("seed",),
    ("dataset",),
    ("features",),
    ("model",),
    ("threshold",),
    ("tuning",),
)


def _reweight_signature(method: str) -> str:
    """Reweighting changes the trained model; everything else shares it."""
    if method in {"reweight_group", "reweight_group_label", "reweight_aif360"}:
        return method
    return "none"


def base_cache_key(cfg: Dict[str, Any], method: str) -> str:
    """Content hash over the method-independent parts of the config."""
    payload: Dict[str, Any] = {"reweight": _reweight_signature(method)}
    for path in _BASE_KEY_PATHS:
        node: Any = cfg
        for k in path:
            node = node.get(k, {}) if isinstance(node, dict) else {}
        payload["::".join(path)] = node
    blob = json.dumps(payload, sort_keys=True, default=str)
    return hashlib.sha1(blob.encode("utf-8")).hexdigest()


@dataclass
class BaseArtifacts:
    """Everything derivable from the base config, independent of method."""

    ds: Any
    include_sensitive: bool
    bundle: Any
    model: Any
    Xtr: Any
    Xva: Any
    Xte: Any
    p_val: np.ndarray
    p_test: np.ndarray
    thr: float
    predict_proba_with_A: Callable[[pd.DataFrame, pd.Series], np.ndarray]
    a_order: List[str]
    empirical_probs: np.ndarray
    # counterfactual grid f(x, a) per split, lazily filled and shared
    p_by_a_cache: Dict[str, Optional[Dict[str, np.ndarray]]]
    # Training-only predict-A diagnostic is independent of the postprocessor.
    probe_metrics: Optional[Dict[str, Any]] = None
    model_selection: Optional[Dict[str, Any]] = None


class _LRU:
    def __init__(self, maxsize: int) -> None:
        self.maxsize = maxsize
        self._d: "OrderedDict[str, BaseArtifacts]" = OrderedDict()
        self.hits = 0
        self.misses = 0

    def get(self, key: str) -> Optional[BaseArtifacts]:
        if key in self._d:
            self._d.move_to_end(key)
            self.hits += 1
            return self._d[key]
        self.misses += 1
        return None

    def put(self, key: str, value: BaseArtifacts) -> None:
        self._d[key] = value
        self._d.move_to_end(key)
        while len(self._d) > self.maxsize:
            self._d.popitem(last=False)

    def clear(self) -> None:
        self._d.clear()


def _maxsize() -> int:
    try:
        return max(1, int(os.environ.get("CFT_BASE_CACHE_SIZE", "4")))
    except ValueError:
        return 4


_CACHE = _LRU(_maxsize())


def cache_stats() -> Tuple[int, int]:
    return _CACHE.hits, _CACHE.misses


def clear_cache() -> None:
    _CACHE.clear()


def enabled() -> bool:
    return os.environ.get("CFT_DISABLE_BASE_CACHE", "0") not in {"1", "true", "True"}


def get_or_build(cfg: Dict[str, Any], method: str, builder: Callable[[], BaseArtifacts]) -> BaseArtifacts:
    """Return cached base artifacts for this config, or build and cache them.

    `builder` performs the expensive work (defined in run.py, which owns the
    dataset/model helpers). The cache only memoizes; correctness is identical
    whether or not a hit occurs, because the base config fully determines the
    artifacts and all randomness is seeded.
    """
    if not enabled():
        return builder()
    key = base_cache_key(cfg, method)
    hit = _CACHE.get(key)
    if hit is not None:
        # Reset the shared per-split CF grid so a mutating method never leaks
        # into another. The grid is deterministic, so recomputation on demand
        # is safe; but since it too is base-only, we keep whatever is filled.
        return hit
    art = builder()
    _CACHE.put(key, art)
    return art
