"""Shared validation for post-processing contracts."""
import numpy as np


class IncompatiblePostprocessor(ValueError):
    """Valid method, but the supplied data cannot support its contract."""


def vector(values, name="values"):
    result = np.asarray(values, dtype=float)
    if result.ndim != 1 or not len(result) or not np.isfinite(result).all():
        raise ValueError(f"{name} must be a nonempty finite vector")
    return result


def groups(values, n=None):
    result = np.asarray(values).astype(str)
    if result.ndim != 1 or not len(result) or (n is not None and len(result) != n):
        raise ValueError("Group labels must match the observations")
    return result


def weights(values, n):
    if n < 1:
        raise ValueError("At least one weighted observation is required")
    result = np.ones(n) if values is None else vector(values, "weights")
    if len(result) != n or np.any(result <= 0):
        raise ValueError("Weights must be positive and match observations")
    result = result / result.max()
    return result / result.sum()


def probabilities(values):
    p = np.asarray(values, dtype=float)
    if p.ndim != 2 or not len(p) or p.shape[1] < 2 or not np.isfinite(p).all():
        raise ValueError("Complete finite class-probability vectors are required")
    if np.any(p < 0) or not np.allclose(p.sum(axis=1), 1, atol=1e-6):
        raise ValueError("Class probabilities must be nonnegative and sum to one")
    return p


def check_groups(labels, known):
    unseen = set(np.asarray(labels).astype(str)) - set(known)
    if unseen:
        raise IncompatiblePostprocessor("No calibration support for groups: " + ", ".join(sorted(unseen)))


def weighted_quantile(values, quantiles, sample_weight=None):
    """Inverse weighted empirical CDF (no interpolation across point masses)."""
    values = vector(values)
    quantiles = np.asarray(quantiles, dtype=float)
    if not np.isfinite(quantiles).all() or np.any((quantiles < 0) | (quantiles > 1)):
        raise ValueError("Quantiles must be finite and lie in [0,1]")
    w = weights(sample_weight, len(values))
    order = np.argsort(values, kind="stable")
    return values[order][np.minimum(np.searchsorted(np.cumsum(w[order]), quantiles, side="left"), len(values)-1)]
