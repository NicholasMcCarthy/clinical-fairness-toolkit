from __future__ import annotations

from typing import Any, Dict

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split


def predict_A_from_X_probe(X: np.ndarray, A: pd.Series, *, seed: int = 42) -> Dict[str, Any]:
    """Proxy leakage indicator: how predictable is A from X (excluding A)."""

    A_s = A.astype(str)
    classes = sorted(A_s.unique().tolist())
    if len(classes) != 2:
        # Keep it simple for MVP; multi-class could be added later.
        return {"a_probe": {"supported": False, "reason": "A is not binary"}}

    y = (A_s == classes[1]).astype(int).to_numpy()
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, random_state=seed, stratify=y)
    clf = LogisticRegression(max_iter=500, solver="lbfgs", random_state=seed)
    clf.fit(X_tr, y_tr)
    p = clf.predict_proba(X_te)[:, 1]
    yhat = (p >= 0.5).astype(int)
    return {
        "a_probe": {
            "supported": True,
            "auroc": float(roc_auc_score(y_te, p)),
            "accuracy": float(accuracy_score(y_te, yhat)),
            "classes": classes,
        }
    }
