from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional


@dataclass(frozen=True)
class UploadedModel:
    model: Any
    filename: str
    metadata: Dict[str, Any]
    warnings: List[str]


def load_uploaded_model_bytes(content: bytes, filename: str, *, trusted: bool = False) -> UploadedModel:
    from cft.utils.model_io import load_model_bytes
    model = load_model_bytes(content,filename,trusted=trusted)
    warnings: List[str] = []

    metadata = _extract_model_metadata(model)
    if not metadata.get("has_predict_proba", False):
        raise ValueError("Uploaded model does not implement predict_proba")
    return UploadedModel(model=model, filename=filename, metadata=metadata, warnings=warnings)


def _extract_model_metadata(model: Any) -> Dict[str, Any]:
    cls = type(model)
    info: Dict[str, Any] = {
        "type": f"{cls.__module__}.{cls.__name__}",
        "has_predict_proba": bool(hasattr(model, "predict_proba")),
        "is_pipeline": bool(hasattr(model, "steps")),
        "n_features_in": None,
        "feature_names_in": None,
    }
    if hasattr(model, "n_features_in_"):
        try:
            info["n_features_in"] = int(getattr(model, "n_features_in_"))
        except Exception:
            info["n_features_in"] = None
    if hasattr(model, "feature_names_in_"):
        try:
            names = list(getattr(model, "feature_names_in_"))
            info["feature_names_in"] = [str(n) for n in names]
        except Exception:
            info["feature_names_in"] = None
    return info


def describe_model(uploaded: UploadedModel) -> str:
    m = uploaded.metadata
    pieces = [f"{uploaded.filename}", m.get("type", "unknown")]
    n_features = m.get("n_features_in")
    if isinstance(n_features, int):
        pieces.append(f"n_features_in={n_features}")
    if m.get("is_pipeline"):
        pieces.append("pipeline")
    return " | ".join(pieces)
