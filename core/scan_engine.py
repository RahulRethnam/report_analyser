"""
BioInsight — Scan Engine
========================
Provides inference for liver ultrasound/histopathology images using the
trained VGG16 fibrosis staging model.

Classes: F0 (Normal) | F1 | F2 | F3 | F4 (Cirrhosis)

The model is lazy-loaded on first call to avoid cold-start on every page reload.

Usage:
    from core.scan_engine import predict_scan

    result = predict_scan("path/to/image.jpg")
    # result = {
    #     "label": "F2",
    #     "confidence": 0.943,
    #     "description": "Periportal fibrosis / few septa",
    #     "probabilities": {"F0": 0.01, "F1": 0.02, "F2": 0.94, "F3": 0.02, "F4": 0.01},
    #     "error": None
    # }
"""

import os
import json
import numpy as np
from typing import Optional, Union

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
_DIR            = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH      = os.path.join(_DIR, "models", "liver_fibrosis_vgg16.keras")
CLASS_JSON_PATH = os.path.join(_DIR, "models", "class_names.json")
IMG_SIZE        = (224, 224)

# ---------------------------------------------------------------------------
# Default fibrosis descriptions (fallback if not in class_names.json)
# ---------------------------------------------------------------------------
FIBROSIS_DESCRIPTIONS = {
    "F0": "No fibrosis — Normal liver tissue",
    "F1": "Portal fibrosis without septa",
    "F2": "Periportal fibrosis / few septa",
    "F3": "Bridging fibrosis — many septa present",
    "F4": "Cirrhosis — advanced liver disease",
}

FIBROSIS_SEVERITY = {
    "F0": "normal",
    "F1": "mild",
    "F2": "moderate",
    "F3": "significant",
    "F4": "severe",
}

# ---------------------------------------------------------------------------
# Lazy-loaded globals
# ---------------------------------------------------------------------------
_model       = None
_class_names = None
_descriptions = None
_model_ready  = False


def _load_model():
    """Load the Keras model and class metadata once, on first call."""
    global _model, _class_names, _descriptions, _model_ready

    if _model_ready:
        return True

    if not os.path.exists(MODEL_PATH):
        return False

    try:
        import tensorflow as tf
        _model = tf.keras.models.load_model(MODEL_PATH)

        if os.path.exists(CLASS_JSON_PATH):
            with open(CLASS_JSON_PATH, "r") as f:
                data = json.load(f)
            _class_names  = data.get("class_names", ["F0", "F1", "F2", "F3", "F4"])
            _descriptions = data.get("descriptions", FIBROSIS_DESCRIPTIONS)
        else:
            _class_names  = ["F0", "F1", "F2", "F3", "F4"]
            _descriptions = FIBROSIS_DESCRIPTIONS

        _model_ready = True
        return True

    except Exception as e:
        print(f"[scan_engine] Failed to load model: {e}")
        return False


def is_model_available() -> bool:
    """Return True if the trained model file exists."""
    return os.path.exists(MODEL_PATH)


def _preprocess(image_source):
    """Load, resize and apply VGG16 preprocessing to an image."""
    import tensorflow as tf

    if isinstance(image_source, (str, os.PathLike)):
        raw = tf.io.read_file(str(image_source))
    else:
        raw = tf.constant(image_source)

    img = tf.image.decode_image(raw, channels=3, expand_animations=False)
    img = tf.image.resize(img, IMG_SIZE)
    img = tf.cast(img, tf.float32)
    img = tf.keras.applications.vgg16.preprocess_input(img)
    img = tf.expand_dims(img, axis=0)  # add batch dim
    return img


def predict_scan(image_source: Union[str, bytes]) -> dict:
    """
    Run fibrosis staging inference on a liver image.

    Parameters
    ----------
    image_source : str or bytes
        Either a file path (str) or raw image bytes.

    Returns
    -------
    dict with keys:
        label        : str   — predicted fibrosis stage (F0–F4)
        confidence   : float — probability of predicted class (0–1)
        description  : str   — clinical meaning of the stage
        severity     : str   — normal / mild / moderate / significant / severe
        probabilities: dict  — {class_name: prob} for all classes
        error        : str or None
    """
    if not _load_model():
        return {
            "label": None,
            "confidence": None,
            "description": None,
            "severity": None,
            "probabilities": {},
            "error": "Model not found. Please run scripts/train_fibrosis_model.py first.",
        }

    try:
        img   = _preprocess(image_source)
        preds = _model.predict(img, verbose=0)[0]

        label_idx   = int(np.argmax(preds))
        label       = _class_names[label_idx]
        confidence  = float(preds[label_idx])
        probs       = {_class_names[i]: float(preds[i]) for i in range(len(_class_names))}
        description = (_descriptions or FIBROSIS_DESCRIPTIONS).get(label, "")
        severity    = FIBROSIS_SEVERITY.get(label, "unknown")

        return {
            "label":         label,
            "confidence":    confidence,
            "description":   description,
            "severity":      severity,
            "probabilities": probs,
            "error":         None,
        }

    except Exception as e:
        return {
            "label": None,
            "confidence": None,
            "description": None,
            "severity": None,
            "probabilities": {},
            "error": str(e),
        }


def predict_scan_from_bytes(data: bytes) -> dict:
    """Convenience wrapper for raw bytes (e.g. from st.file_uploader)."""
    return predict_scan(data)
