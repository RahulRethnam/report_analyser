"""
BioInsight — Ultrasound Engine
==============================
Provides:
  • segment_lesion(img_bytes)       → mask + lesion % + red-overlay image
  • classify_ultrasound(img_bytes)  → Benign / Malignant / Normal + confidence

Both models are lazy-loaded on first call.

Models:
  models/liver_unet_seg.keras          — U-Net segmentation
  models/unet_meta.json
  models/liver_ultrasound_vgg16.keras  — VGG16 classifier
  models/ultrasound_class_names.json
"""

from __future__ import annotations
import os
import json
import numpy as np
from typing import Optional

# ── paths ───────────────────────────────────────────────────────────────────
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_MODELS = os.path.join(_ROOT, "models")

UNET_MODEL_PATH  = os.path.join(_MODELS, "liver_unet_seg.keras")
UNET_META_PATH   = os.path.join(_MODELS, "unet_meta.json")
VGG_MODEL_PATH   = os.path.join(_MODELS, "liver_ultrasound_vgg16.keras")
VGG_META_PATH    = os.path.join(_MODELS, "ultrasound_class_names.json")

# ── lazy-loaded state ────────────────────────────────────────────────────────
_unet_model   = None
_unet_meta    = None
_vgg_model    = None
_vgg_meta     = None


def is_unet_available() -> bool:
    return os.path.exists(UNET_MODEL_PATH)


def is_vgg_available() -> bool:
    return os.path.exists(VGG_MODEL_PATH)


def is_ultrasound_ready() -> bool:
    return is_unet_available() and is_vgg_available()


# ── private loaders ─────────────────────────────────────────────────────────
def _load_unet():
    global _unet_model, _unet_meta
    if _unet_model is not None:
        return True
    if not os.path.exists(UNET_MODEL_PATH):
        return False
    try:
        import tensorflow as tf

        # Custom objects needed for loading
        def dice_coeff(y_true, y_pred, smooth=1e-6):
            y_true_f = tf.reshape(y_true, [-1])
            y_pred_f = tf.reshape(y_pred, [-1])
            intersection = tf.reduce_sum(y_true_f * y_pred_f)
            return (2.0 * intersection + smooth) / (
                tf.reduce_sum(y_true_f) + tf.reduce_sum(y_pred_f) + smooth
            )

        def bce_dice_loss(y_true, y_pred):
            bce = tf.keras.losses.binary_crossentropy(y_true, y_pred)
            y_true_f = tf.reshape(y_true, [-1])
            y_pred_f = tf.reshape(y_pred, [-1])
            intersection = tf.reduce_sum(y_true_f * y_pred_f)
            dl = 1.0 - (2.0 * intersection + 1e-6) / (
                tf.reduce_sum(y_true_f) + tf.reduce_sum(y_pred_f) + 1e-6
            )
            return bce + dl

        _unet_model = tf.keras.models.load_model(
            UNET_MODEL_PATH,
            custom_objects={"bce_dice_loss": bce_dice_loss, "dice_coeff": dice_coeff},
        )
        if os.path.exists(UNET_META_PATH):
            with open(UNET_META_PATH) as f:
                _unet_meta = json.load(f)
        else:
            _unet_meta = {"img_size": 128, "threshold": 0.5}
        return True
    except Exception as e:
        print(f"[ultrasound_engine] U-Net load failed: {e}")
        return False


def _load_vgg():
    global _vgg_model, _vgg_meta
    if _vgg_model is not None:
        return True
    if not os.path.exists(VGG_MODEL_PATH):
        return False
    try:
        import tensorflow as tf
        _vgg_model = tf.keras.models.load_model(VGG_MODEL_PATH)
        if os.path.exists(VGG_META_PATH):
            with open(VGG_META_PATH) as f:
                _vgg_meta = json.load(f)
        else:
            _vgg_meta = {
                "class_names": ["Benign", "Malignant", "Normal"],
                "descriptions": {
                    "Benign":    "Benign liver growth — non-cancerous lesion",
                    "Malignant": "Malignant tumour — possible liver cancer",
                    "Normal":    "No significant lesion detected",
                },
                "risk_level": {
                    "Benign":    "LOW RISK",
                    "Malignant": "SIGNIFICANT RISK",
                    "Normal":    "NO LESION DETECTED",
                },
            }
        return True
    except Exception as e:
        print(f"[ultrasound_engine] VGG load failed: {e}")
        return False


# ── image helpers ────────────────────────────────────────────────────────────
def _decode_image(img_source) -> Optional[np.ndarray]:
    """Decode bytes or file path → RGB uint8 numpy array."""
    import cv2
    if isinstance(img_source, (str, os.PathLike)):
        arr = cv2.imread(str(img_source))
    else:
        arr = cv2.imdecode(np.frombuffer(img_source, np.uint8), cv2.IMREAD_COLOR)
    if arr is None:
        return None
    return cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)


def _draw_lesion_overlay(rgb_img: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """
    Draw a semi-transparent red fill + bold red contour on the RGB image
    where the mask is positive.
    """
    import cv2
    overlay = rgb_img.copy()
    # Red fill (alpha blend)
    red = np.zeros_like(rgb_img)
    red[:, :] = [220, 30, 30]
    lesion = mask > 0
    overlay[lesion] = (
        overlay[lesion].astype(np.float32) * 0.55
        + red[lesion].astype(np.float32) * 0.45
    ).astype(np.uint8)

    # Contour
    mask_u8 = (mask * 255).astype(np.uint8)
    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(overlay, contours, -1, (255, 40, 40), 2)
    return overlay


def _draw_heatmap_overlay(rgb_img: np.ndarray, prob_map: np.ndarray) -> np.ndarray:
    """
    Blend a jet-colormap heatmap of raw U-Net probabilities onto the image.
    This always produces a visible overlay regardless of threshold.
    """
    import cv2
    # Normalise prob map to 0-255
    p = prob_map.astype(np.float32)
    p = (p - p.min()) / (p.max() - p.min() + 1e-8)  # 0..1
    p_u8 = (p * 255).astype(np.uint8)
    # Resize to original
    heat_small = cv2.applyColorMap(p_u8, cv2.COLORMAP_JET)   # BGR
    heat_rgb   = cv2.cvtColor(heat_small, cv2.COLOR_BGR2RGB)
    heat_full  = cv2.resize(heat_rgb, (rgb_img.shape[1], rgb_img.shape[0]))
    # Blend: 60% original + 40% heatmap
    blended = cv2.addWeighted(rgb_img, 0.60, heat_full, 0.40, 0)
    return blended


# ── public API ───────────────────────────────────────────────────────────────
def segment_lesion(img_source) -> dict:
    """
    Run U-Net segmentation on a liver ultrasound image.

    Parameters
    ----------
    img_source : str | bytes
        File path or raw bytes.

    Returns
    -------
    dict:
        mask        : np.ndarray (H×W, bool)  — lesion mask at original resolution
        lesion_pct  : float                   — % of image covered by lesion
        overlay_img : np.ndarray (H×W×3)      — RGB image with red overlay (adaptive threshold)
        heatmap_img : np.ndarray (H×W×3)      — RGB image with jet heatmap of raw predictions
        threshold_used : float                — actual threshold used (Otsu or adaptive)
        error       : str | None
    """
    if not _load_unet():
        return {"mask": None, "lesion_pct": 0.0, "overlay_img": None,
                "heatmap_img": None, "threshold_used": 0.5,
                "error": "U-Net model not found. Run scripts/train_ultrasound_unet.py"}

    try:
        import cv2, tensorflow as tf

        rgb = _decode_image(img_source)
        if rgb is None:
            return {"mask": None, "lesion_pct": 0.0, "overlay_img": None,
                    "heatmap_img": None, "threshold_used": 0.5,
                    "error": "Could not decode image."}

        orig_h, orig_w = rgb.shape[:2]
        sz = _unet_meta.get("img_size", 128)

        # Preprocess for U-Net
        img_resized = cv2.resize(rgb, (sz, sz)).astype(np.float32) / 255.0
        inp = img_resized[np.newaxis]  # (1, H, W, 3)

        pred = _unet_model.predict(inp, verbose=0)[0, :, :, 0]  # (H, W) raw probs

        # ── Adaptive threshold: Otsu on scaled 0-255 pred map ──
        pred_u8 = (pred * 255).astype(np.uint8)
        otsu_val, mask_otsu = cv2.threshold(
            pred_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )
        adaptive_threshold = float(otsu_val) / 255.0

        # Use Otsu threshold, but clamp minimum at 0.05 to avoid all-white mask
        effective_threshold = max(adaptive_threshold, 0.05)
        mask_small = (pred > effective_threshold).astype(np.uint8)

        # If Otsu gives >90% of image as lesion (over-segmentation), fall back
        if mask_small.mean() > 0.90:
            effective_threshold = float(np.percentile(pred, 85))
            mask_small = (pred > effective_threshold).astype(np.uint8)

        # Resize mask back to original resolution
        mask_full = cv2.resize(mask_small, (orig_w, orig_h),
                               interpolation=cv2.INTER_NEAREST)

        lesion_pct = float(mask_full.sum()) / float(mask_full.size) * 100.0
        overlay    = _draw_lesion_overlay(rgb, mask_full)
        heatmap    = _draw_heatmap_overlay(rgb, pred)   # always visible

        return {
            "mask":           mask_full.astype(bool),
            "lesion_pct":     lesion_pct,
            "overlay_img":    overlay,
            "heatmap_img":    heatmap,
            "threshold_used": effective_threshold,
            "error":          None,
        }
    except Exception as e:
        return {"mask": None, "lesion_pct": 0.0, "overlay_img": None,
                "heatmap_img": None, "threshold_used": 0.5, "error": str(e)}


def classify_ultrasound(img_source) -> dict:
    """
    Classify a liver ultrasound image as Benign / Malignant / Normal.

    Returns
    -------
    dict:
        label        : str
        confidence   : float
        risk_level   : str
        description  : str
        probabilities: dict {class_name: prob}
        error        : str | None
    """
    if not _load_vgg():
        return {"label": None, "confidence": None, "risk_level": None,
                "description": None, "probabilities": {},
                "error": "VGG model not found. Run scripts/train_ultrasound_classifier.py"}

    try:
        import cv2, tensorflow as tf
        from tensorflow import keras

        rgb = _decode_image(img_source)
        if rgb is None:
            return {"label": None, "confidence": None, "risk_level": None,
                    "description": None, "probabilities": {},
                    "error": "Could not decode image."}

        img = cv2.resize(rgb, (224, 224)).astype(np.float32)
        img = keras.applications.vgg16.preprocess_input(img)
        inp = img[np.newaxis]

        preds = _vgg_model.predict(inp, verbose=0)[0]
        class_names = _vgg_meta.get("class_names", ["Benign", "Malignant", "Normal"])
        idx         = int(np.argmax(preds))
        label       = class_names[idx]
        confidence  = float(preds[idx])
        probs       = {class_names[i]: float(preds[i]) for i in range(len(class_names))}

        descriptions = _vgg_meta.get("descriptions", {})
        risk_levels  = _vgg_meta.get("risk_level", {})

        return {
            "label":         label,
            "confidence":    confidence,
            "risk_level":    risk_levels.get(label, ""),
            "description":   descriptions.get(label, ""),
            "probabilities": probs,
            "error":         None,
        }
    except Exception as e:
        return {"label": None, "confidence": None, "risk_level": None,
                "description": None, "probabilities": {}, "error": str(e)}


def analyse_ultrasound(img_source) -> dict:
    """
    Convenience: run both segmentation and classification in one call.
    Returns merged dict.
    """
    seg = segment_lesion(img_source)
    clf = classify_ultrasound(img_source)
    return {**seg, **clf}
