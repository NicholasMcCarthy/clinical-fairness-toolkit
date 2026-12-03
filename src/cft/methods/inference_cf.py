from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class CfOutputs:
    p: np.ndarray
    p_by_a: Dict[str, np.ndarray]
    delta: Optional[np.ndarray]


def _majority_value(A_train: pd.Series) -> str:
    return str(A_train.value_counts().idxmax())


def cf_predict_all_a(
    predict_proba_with_A: Callable[[pd.DataFrame, pd.Series], np.ndarray],
    X_base: pd.DataFrame,
    A_values: List,
    *,
    sensitive_name: str,
) -> Dict[str, np.ndarray]:
    out: Dict[str, np.ndarray] = {}
    for a in A_values:
        A_cf = pd.Series([a] * len(X_base), name=sensitive_name)
        out[str(a)] = predict_proba_with_A(X_base, A_cf)
    return out


def cf_swap_majority(
    predict_proba_with_A: Callable[[pd.DataFrame, pd.Series], np.ndarray],
    X_base: pd.DataFrame,
    *,
    A_train: pd.Series,
    sensitive_name: str,
) -> CfOutputs:
    maj = _majority_value(A_train)
    A_cf = pd.Series([maj] * len(X_base), name=sensitive_name)
    p = predict_proba_with_A(X_base, A_cf)
    return CfOutputs(p=p, p_by_a={maj: p}, delta=None)


def cf_avg_uniform(p_by_a: Dict[str, np.ndarray]) -> np.ndarray:
    m = np.stack(list(p_by_a.values()), axis=0)
    return m.mean(axis=0)


def cf_avg_empirical(p_by_a: Dict[str, np.ndarray], P_a: Dict[str, float]) -> np.ndarray:
    keys = list(p_by_a.keys())
    w = np.array([P_a.get(k, 0.0) for k in keys], dtype=float)
    if w.sum() <= 0:
        w = np.ones_like(w) / len(w)
    else:
        w = w / w.sum()
    m = np.stack([p_by_a[k] for k in keys], axis=0)
    return (w[:, None] * m).sum(axis=0)


def cf_worstcase_min(p_by_a: Dict[str, np.ndarray]) -> np.ndarray:
    m = np.stack(list(p_by_a.values()), axis=0)
    return m.min(axis=0)


def cf_sensitivity_delta(p_by_a: Dict[str, np.ndarray]) -> np.ndarray:
    m = np.stack(list(p_by_a.values()), axis=0)
    return m.max(axis=0) - m.min(axis=0)


def stack_scores(p_by_a: Dict[str, np.ndarray], order: List[str]) -> np.ndarray:
    return np.stack([p_by_a[key] for key in order], axis=1)


def mix_with_weights(scores: np.ndarray, weights: np.ndarray) -> np.ndarray:
    if weights.shape != scores.shape:
        raise ValueError("Weights and scores must have the same shape for mixing")
    w_sum = weights.sum(axis=1, keepdims=True)
    w_sum[w_sum == 0] = 1.0
    return np.sum(weights * scores / w_sum, axis=1)


def softmin_with_weights(scores: np.ndarray, weights: np.ndarray, tau: float) -> np.ndarray:
    tau = max(float(tau), 1e-6)
    adj = scores / tau
    m = np.min(adj, axis=1, keepdims=True)
    exp_terms = weights * np.exp(-(adj - m))
    exp_sum = np.sum(exp_terms, axis=1)
    exp_sum[exp_sum == 0] = 1e-12
    values = -tau * (np.log(exp_sum) + m.squeeze(axis=1))
    return np.clip(values, 0.0, 1.0)


def _probs_to_logits(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Convert probabilities in [0,1] to logits with clipping.

    This helper avoids infinities when p is exactly 0 or 1.
    """
    p_clipped = np.clip(p, eps, 1.0 - eps)
    return np.log(p_clipped / (1.0 - p_clipped))


def _logits_to_probs(z: np.ndarray) -> np.ndarray:
    """Convert logits to probabilities via sigmoid in a numerically stable way."""
    # For large |z| use a stable sigmoid formulation.
    # Here we rely on numpy's exp; clipping z is sufficient for our purposes.
    z_clipped = np.clip(z, -20.0, 20.0)
    return 1.0 / (1.0 + np.exp(-z_clipped))


def mix_logits_with_weights(scores: np.ndarray, weights: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Mix counterfactual scores in logit space.

    Parameters
    ----------
    scores: array of shape (n_samples, n_groups)
        Counterfactual probabilities f(x, a) for each group value.
    weights: array of shape (n_samples, n_groups)
        Non-negative weights for each group per sample.

    Returns
    -------
    probs: array of shape (n_samples,)
        Mixed probabilities obtained by averaging logits with the given
        weights and then mapping back through a sigmoid.
    """
    if weights.shape != scores.shape:
        raise ValueError("Weights and scores must have the same shape for logit mixing")
    # Normalize weights per row.
    w_sum = weights.sum(axis=1, keepdims=True)
    w_sum[w_sum == 0] = 1.0
    w_norm = weights / w_sum
    # Convert probabilities to logits, then mix.
    logits = _probs_to_logits(scores, eps=eps)
    mixed_logits = np.sum(w_norm * logits, axis=1)
    return _logits_to_probs(mixed_logits)
