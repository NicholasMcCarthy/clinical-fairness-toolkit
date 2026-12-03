from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Optional

import numpy as np


@dataclass
class Candidate:
    """Container for hyperparameter search candidates.

    The ``utility`` field holds the value of the target utility metric
    (which may be AUROC, balanced accuracy, sensitivity, or any other
    metric specified via ``target_metric`` in the calling code).
    """

    param: Any
    utility: float       # was 'auroc'; now generalised to any target metric
    fairness: float

    # Backward compat: allow access via the old name.
    @property
    def auroc(self) -> float:  # pragma: no cover — compat shim
        return self.utility


def select_best_candidate(
    candidates: Iterable[Candidate],
    baseline_utility: float,
    epsilon: float,
    *,
    # Legacy alias for callers that still pass baseline_auroc=...
    baseline_auroc: float | None = None,
) -> Optional[Candidate]:
    """Select the candidate with best fairness subject to a utility constraint.

    Parameters
    ----------
    candidates:
        Iterable of Candidate objects.
    baseline_utility:
        Baseline value of the target utility metric.
    epsilon:
        Maximum absolute utility drop allowed (i.e., require
        utility >= baseline_utility - epsilon).
    baseline_auroc:
        Deprecated alias for ``baseline_utility``.

    Returns
    -------
    Candidate or None
        The best candidate satisfying the utility tolerance, or ``None``.
    """
    if baseline_auroc is not None and baseline_utility == 0.0:
        baseline_utility = baseline_auroc

    best: Optional[Candidate] = None
    threshold = baseline_utility - float(epsilon)

    for cand in candidates:
        if cand is None:
            continue
        if not np.isfinite(cand.utility):
            continue
        if cand.utility < threshold:
            continue
        if best is None or cand.fairness < best.fairness:
            best = cand

    return best
