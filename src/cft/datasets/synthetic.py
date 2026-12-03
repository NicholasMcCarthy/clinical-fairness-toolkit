from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Tuple

import numpy as np
import pandas as pd

from cft.datasets.base import DatasetSplit


Scenario = Literal[
    "spurious",
    "causal",
    "proxy",
    "interaction",
    "balanced",
    "imbalanced",
    "structural_bias",
    "multiclass",
    "proxy_sweep",
    "clinical_rule_in",
    "clinical_rule_out",
    "clinical_screening",
    "clinical_confirmatory",
    "clinical_triage",
]


# Threshold objectives are teaching defaults. Predictive values depend on
# prevalence, so they must be re-evaluated in each target population.
CLINICAL_SCENARIO_OBJECTIVES = {
    "clinical_rule_in": ("precision", "recall", 0.50),
    "clinical_rule_out": ("npv", "recall", 0.90),
    "clinical_screening": ("recall", "specificity", 0.50),
    "clinical_confirmatory": ("specificity", "recall", 0.50),
    "clinical_triage": ("balanced_accuracy", None, 0.0),
}


@dataclass(frozen=True)
class SyntheticConfig:
    n: int = 5000
    scenario: Scenario = "spurious"
    seed: int = 42
    noise: float = 1.0


def load_synthetic(
    *,
    sensitive_name: str = "A",
    label_name: str = "y",
    seed: int = 42,
    n: int = 5000,
    scenario: Scenario = "spurious",
    proxy_strength: float = 0.5,
) -> DatasetSplit:
    rng = np.random.default_rng(seed)

    # Sensitive attribute; default binary, but some scenarios override.
    if scenario == "multiclass":
        A = rng.integers(0, 3, size=n)
    else:
        A = rng.integers(0, 2, size=n)

    # Base features
    x0 = rng.normal(size=n)
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)

    if scenario.startswith("clinical_"):
        # Illustrative patient-level signals, not a model of any real disease or assay.
        # A shifts prevalence and one observed measurement slightly, making group
        # comparisons possible without encoding a deterministic label shortcut.
        x0 = x0 + 0.25 * (A - 0.5)
        if scenario == "clinical_rule_in":
            # Confirming disease before a consequential treatment decision.
            logit = -1.5 + 1.8 * x0 + 0.8 * x1 + 0.35 * x2 + 0.25 * (A - 0.5)
        elif scenario == "clinical_rule_out":
            # Excluding a serious condition before discharge or stopping workup.
            logit = -2.0 + 1.6 * x0 + 0.9 * x1 + 0.25 * x2 + 0.2 * (A - 0.5)
        elif scenario == "clinical_screening":
            # Broad first-pass referral for a condition with low prevalence.
            logit = -2.8 + 1.2 * x0 + 0.8 * x1 + 0.5 * x2 + 0.2 * (A - 0.5)
        elif scenario == "clinical_confirmatory":
            # A second-stage positive result that would trigger an invasive workup.
            logit = -0.8 + 1.7 * x0 + 0.9 * x1 + 0.3 * x2 + 0.2 * (A - 0.5)
        elif scenario == "clinical_triage":
            # General deterioration risk ranking when both error types matter.
            logit = -0.3 + 1.0 * x0 + 0.9 * x1 + 0.7 * x2 + 0.25 * (A - 0.5)
        else:
            raise ValueError(f"Unknown scenario: {scenario}")
    elif scenario == "proxy_sweep":
        # Visibility-diagnostic generator. A influences the label with a total
        # effect held constant, but the *routing* of that effect is controlled
        # by proxy_strength s in [0, 1]:
        #   - direct component  (1 - s): A enters the logit directly, so a
        #     model using A has a nonzero flip-Delta.
        #   - proxy component        s: A's effect is instead carried by the
        #     observable feature x0 (a proxy), so flip-Delta is blind to it
        #     while Delta_OT (transport) still sees it.
        # As s -> 1: A-probe AUC rises, flip-Delta -> 0, Delta_OT stays high.
        s = float(np.clip(proxy_strength, 0.0, 1.0))
        total_effect = 2.0
        centered_A = (A - 0.5)
        # x0 encodes A in proportion to s (the proxy channel).
        x0 = x0 + (1.5 * s) * centered_A
        # Direct channel shrinks as s grows; label effect via x0 grows.
        direct = total_effect * (1.0 - s) * centered_A
        proxy_via_x0 = total_effect * s * (x0 - x0.mean()) / (x0.std() + 1e-8) * 0.5
        logit = 1.0 * x1 + direct + proxy_via_x0
    elif scenario == "spurious":
        # A influences label; x0 partially proxies A; CF methods should help.
        x0 = x0 + 0.8 * (A - 0.5)
        logit = 1.2 * x1 + 1.0 * (A - 0.5)
    elif scenario == "causal":
        # A is genuinely causal; forcing invariance should harm utility.
        logit = 1.2 * x1 + 1.4 * (A - 0.5)
    elif scenario == "proxy":
        # A not in label directly, but x0 is a strong proxy for A.
        x0 = x0 + 1.5 * (A - 0.5)
        logit = 1.4 * x1
    elif scenario == "interaction":
        # Effect of x2 depends on A.
        logit = 1.0 * x1 + (0.6 + 0.8 * A) * x2
    elif scenario == "balanced":
        # Label is roughly balanced and independent of A.
        logit = 0.8 * x0 + 0.8 * x1
    elif scenario == "imbalanced":
        # Class imbalance with moderate A effect.
        logit = -2.0 + 0.5 * x0 + 0.4 * (A - 0.5)
    elif scenario == "structural_bias":
        # Strong structural bias: label heavily depends on A plus correlated features.
        x0 = x0 + 1.2 * (A - 0.5)
        logit = 0.8 * x1 + 2.5 * (A - 0.5)
    elif scenario == "multiclass":
        # Multi-category sensitive attribute with asymmetric effects.
        effect = np.zeros_like(A, dtype=float)
        effect = np.where(A == 1, 1.0, effect)
        effect = np.where(A == 2, effect - 1.0, effect)
        logit = 0.7 * x1 + 0.4 * x2 + 0.8 * effect
    else:
        raise ValueError(f"Unknown scenario: {scenario}")

    p = 1.0 / (1.0 + np.exp(-logit))
    y = rng.binomial(1, p)

    df = pd.DataFrame({"x0": x0, "x1": x1, "x2": x2, sensitive_name: A, label_name: y})

    # Deterministic split via shuffled indices.
    idx = np.arange(n)
    rng.shuffle(idx)
    n_train = int(0.64 * n)
    n_val = int(0.16 * n)
    i_train = idx[:n_train]
    i_val = idx[n_train : n_train + n_val]
    i_test = idx[n_train + n_val :]

    def split(i: np.ndarray) -> Tuple[pd.DataFrame, pd.Series, pd.Series]:
        sub = df.iloc[i].reset_index(drop=True)
        A_s = sub[sensitive_name].astype(int)
        y_s = sub[label_name].astype(int)
        X_s = sub.drop(columns=[sensitive_name, label_name])
        return X_s, y_s, A_s

    X_train, y_train, A_train = split(i_train)
    X_val, y_val, A_val = split(i_val)
    X_test, y_test, A_test = split(i_test)

    feature_names = list(X_train.columns)
    A_values = sorted(pd.unique(A_train).tolist())

    return DatasetSplit(
        X_train=X_train,
        y_train=y_train,
        A_train=A_train,
        X_val=X_val,
        y_val=y_val,
        A_val=A_val,
        X_test=X_test,
        y_test=y_test,
        A_test=A_test,
        feature_names=feature_names,
        sensitive_name=sensitive_name,
        label_name=label_name,
        A_values=A_values,
    )
