from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_curve


@dataclass(frozen=True)
class TrainedModel:
    model: Any
    threshold: float


def train_model(
    model_cfg: Dict[str, Any],
    X_train: np.ndarray,
    y_train: np.ndarray,
    *,
    sample_weight: Optional[np.ndarray] = None,
    seed: int = 42,
):
    name = str(model_cfg.get("name", "logreg")).lower()
    params = dict(model_cfg.get("params", {}))

    if name == "logreg":
        params.setdefault("max_iter", 1000)
        params.setdefault("solver", "lbfgs")
        params.setdefault("n_jobs", None)
        params.setdefault("random_state", seed)
        clf = LogisticRegression(**params)
    elif name == "hgb":
        params.setdefault("random_state", seed)
        clf = HistGradientBoostingClassifier(**params)
    else:
        raise ValueError(f"Unknown model: {name}")

    clf.fit(X_train, y_train, sample_weight=sample_weight)
    return clf


def maybe_calibrate(model, calibration: str, X_val: np.ndarray, y_val: np.ndarray, *, seed: int = 42):
    calibration = str(calibration).lower()
    if calibration in ("none", "null", "no"):
        return model
    if calibration in ("sigmoid", "isotonic"):
        cal = CalibratedClassifierCV(model, method=calibration, cv="prefit")
        cal.fit(X_val, y_val)
        return cal
    raise ValueError(f"Unknown calibration: {calibration}")


def predict_proba(model, X: np.ndarray) -> np.ndarray:
    p = model.predict_proba(X)[:, 1]
    return np.asarray(p)


def select_threshold(
    strategy: str,
    p_val: np.ndarray,
    y_val: np.ndarray,
    *,
    fixed: float = 0.5,
    objective: Optional[str] = None,
    floor_metric: Optional[str] = None,
    floor_value: float = 0.0,
) -> float:
    strategy = str(strategy).lower()
    if strategy == "fixed":
        return float(fixed)
    if strategy == "youden":
        fpr, tpr, thr = roc_curve(y_val, p_val)
        j = tpr - fpr
        return float(thr[int(np.argmax(j))])
    if strategy == "f1":
        # Coarse grid; fast and deterministic.
        grid = np.linspace(0.01, 0.99, 99)
        scores = [f1_score(y_val, (p_val >= t).astype(int)) for t in grid]
        return float(grid[int(np.argmax(scores))])
    if strategy == "clinical":
        if objective not in {"precision", "npv", "recall", "specificity", "balanced_accuracy"}:
            raise ValueError(f"Unsupported clinical threshold objective: {objective}")
        if floor_metric not in {None, "recall", "specificity"}:
            raise ValueError(f"Unsupported clinical threshold floor: {floor_metric}")
        y = np.asarray(y_val, dtype=int)
        p = np.asarray(p_val, dtype=float)
        if len(y) == 0 or len(np.unique(y)) < 2:
            raise ValueError("Clinical threshold selection requires both validation classes")
        # Every distinct validation score is a possible decision boundary.
        # Require at least 5% in each decision arm so PPV/NPV cannot win by
        # classifying just one patient (or no patients).
        best = None
        for threshold in np.unique(p):
            predicted = p >= threshold
            positive_rate = float(predicted.mean())
            if not 0.05 <= positive_rate <= 0.95:
                continue
            tp = int(np.sum(predicted & (y == 1)))
            fp = int(np.sum(predicted & (y == 0)))
            fn = int(np.sum(~predicted & (y == 1)))
            tn = int(np.sum(~predicted & (y == 0)))
            recall = tp / (tp + fn)
            specificity = tn / (tn + fp)
            if floor_metric == "recall" and recall < floor_value:
                continue
            if floor_metric == "specificity" and specificity < floor_value:
                continue
            scores = {
                "precision": tp / (tp + fp),
                "npv": tn / (tn + fn),
                "recall": recall,
                "specificity": specificity,
                "balanced_accuracy": (recall + specificity) / 2,
            }
            # Secondary balanced accuracy and deterministic threshold break ties.
            candidate = (scores[objective], scores["balanced_accuracy"], float(threshold))
            if best is None or candidate > best:
                best = candidate
        if best is None:
            raise ValueError("No validation threshold satisfies the clinical decision-arm and floor constraints")
        return best[2]
    raise ValueError(f"Unknown threshold strategy: {strategy}")
