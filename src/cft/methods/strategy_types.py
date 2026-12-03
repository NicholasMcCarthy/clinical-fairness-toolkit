from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional
import pandas as pd

from ..datasets.base import DatasetSplit


@dataclass
class MethodContext:
    method: str
    method_params: Dict[str, Any]
    include_sensitive: bool
    ds: DatasetSplit
    dataset_name: str
    thr: float
    seed: int
    p_val: Any
    p_test: Any
    yhat_val: Any
    yhat_test: Any
    model: Any
    X_val_transformed: Any
    X_test_transformed: Any
    predict_proba_with_A: Callable[[pd.DataFrame, pd.Series], Any]
    ensure_p_by_a: Callable[[str], Dict[str, Any]]
    build_weight_matrix: Callable[..., Any]
    weight_order: List[str]
    cfg_model: Dict[str, Any]
    cfg_threshold: Dict[str, Any]
    fairlearn_optimizer_cls: Any
    logger: Any


@dataclass
class MethodResult:
    p_val: Any
    p_test: Any
    yhat_val: Any
    yhat_test: Any
    delta_val: Optional[Any]
    delta_test: Optional[Any]
    p_by_a_val: Optional[Dict[str, Any]]
    p_by_a_test: Optional[Dict[str, Any]]
    deferred_masks: dict[str, Optional[Any]]
    method_params: Dict[str, Any]
