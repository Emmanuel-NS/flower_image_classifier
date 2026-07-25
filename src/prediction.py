"""Single-image prediction helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import numpy as np
from PIL import Image

from preprocessing import CLASS_NAMES, preprocess_for_model
from model import DEFAULT_MODEL_PATH, load_metadata, load_model

_MODEL_CACHE = {"model": None, "path": None}


def get_model(model_path: Optional[str | Path] = None, force_reload: bool = False):
    """Load (and cache) the Keras model."""
    path = Path(model_path) if model_path else DEFAULT_MODEL_PATH
    if (
        force_reload
        or _MODEL_CACHE["model"] is None
        or _MODEL_CACHE["path"] != str(path)
    ):
        _MODEL_CACHE["model"] = load_model(path)
        _MODEL_CACHE["path"] = str(path)
    return _MODEL_CACHE["model"]


def invalidate_model_cache() -> None:
    _MODEL_CACHE["model"] = None
    _MODEL_CACHE["path"] = None


def predict_image(
    image: Union[str, Path, Image.Image, bytes, np.ndarray],
    model_path: Optional[str | Path] = None,
    top_k: int = 5,
) -> Dict[str, Any]:
    """
    Run classification on one image.

    Returns predicted label, confidence, and top-k class probabilities.
    """
    if isinstance(image, bytes):
        from io import BytesIO

        image = Image.open(BytesIO(image))

    batch = preprocess_for_model(image)
    model = get_model(model_path)
    probs = model.predict(batch, verbose=0)[0]

    meta = load_metadata()
    class_names: List[str] = meta.get("class_names", CLASS_NAMES)

    order = np.argsort(probs)[::-1][:top_k]
    top = [
        {"class": class_names[i], "confidence": float(probs[i])}
        for i in order
        if i < len(class_names)
    ]

    best_idx = int(order[0])
    return {
        "predicted_class": class_names[best_idx],
        "confidence": float(probs[best_idx]),
        "probabilities": {
            class_names[i]: float(probs[i]) for i in range(len(class_names))
        },
        "top_k": top,
    }
