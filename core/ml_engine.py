"""
BioInsight — ML Engine
======================
XGBoost-based risk scoring for liver and kidney function tests.
Provides risk_label, risk_score (0-1), and SHAP feature importances.

Models are lazy-loaded from models/liver_xgboost_v1.json and
models/kidney_xgboost_v1.json (created by scripts/train_xgboost.py).

Usage:
    from core.ml_engine import predict_risk, is_model_available

    result = predict_risk(
        biomarkers={"Total Bilirubin": 2.1, "SGPT (ALT)": 120.0, ...},
        report_type="LFT"
    )
    # result = {
    #     "risk_label": "High Risk",
    #     "risk_score": 0.82,
    #     "risk_class": 2,
    #     "shap_values": {"SGPT (ALT)": 0.34, "Total Bilirubin": 0.28, ...},
    #     "top_features": [("SGPT (ALT)", 0.34), ...],
    #     "error": None
    # }
"""

import os
import json
import numpy as np
from typing import Optional

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LIVER_MODEL_PATH  = os.path.join(_DIR, "models", "liver_xgboost_v1.json")
KIDNEY_MODEL_PATH = os.path.join(_DIR, "models", "kidney_xgboost_v1.json")

# Feature orderings must match training
LFT_FEATURES = [
    "Total Bilirubin", "Direct Bilirubin", "Total Protein",
    "Albumin", "A:G Ratio", "SGPT (ALT)", "SGOT (AST)",
    "Alkaline Phosphatase",
]
KFT_FEATURES = [
    "Creatinine", "Blood Urea", "Uric Acid", "Sodium", "Potassium",
]

RISK_LABELS = {0: "Low Risk", 1: "Moderate Risk", 2: "High Risk"}
RISK_COLORS = {0: "low", 1: "moderate", 2: "high"}

# ---------------------------------------------------------------------------
# Lazy-loaded globals
# ---------------------------------------------------------------------------
_liver_model  = None
_kidney_model = None
_liver_ready  = False
_kidney_ready = False


def _load_liver_model():
    global _liver_model, _liver_ready
    if _liver_ready:
        return True
    if not os.path.exists(LIVER_MODEL_PATH):
        return False
    try:
        import xgboost as xgb
        _liver_model = xgb.XGBClassifier()
        _liver_model.load_model(LIVER_MODEL_PATH)
        _liver_ready = True
        return True
    except Exception as e:
        print(f"[ml_engine] Failed to load liver model: {e}")
        return False


def _load_kidney_model():
    global _kidney_model, _kidney_ready
    if _kidney_ready:
        return True
    if not os.path.exists(KIDNEY_MODEL_PATH):
        return False
    try:
        import xgboost as xgb
        _kidney_model = xgb.XGBClassifier()
        _kidney_model.load_model(KIDNEY_MODEL_PATH)
        _kidney_ready = True
        return True
    except Exception as e:
        print(f"[ml_engine] Failed to load kidney model: {e}")
        return False


def is_model_available(report_type: str = "LFT") -> bool:
    path = LIVER_MODEL_PATH if report_type == "LFT" else KIDNEY_MODEL_PATH
    return os.path.exists(path)


# ---------------------------------------------------------------------------
# Heuristic fallback risk (when model not trained yet)
# ---------------------------------------------------------------------------
def _heuristic_risk(biomarkers: dict, report_type: str) -> dict:
    """Simple rule-based fallback risk when XGBoost model is not available."""
    from core.trend_engine import check_status
    abnormal = sum(1 for n, v in biomarkers.items() if check_status(n, v) != "Normal")
    total = max(len(biomarkers), 1)
    pct = abnormal / total

    if pct < 0.25:
        cls, label = 0, "Low Risk"
    elif pct < 0.6:
        cls, label = 1, "Moderate Risk"
    else:
        cls, label = 2, "High Risk"

    return {
        "risk_label": label,
        "risk_score": round(pct, 3),
        "risk_class": cls,
        "shap_values": {},
        "top_features": [],
        "model_used": "heuristic (XGBoost not trained yet)",
        "error": None,
    }


# ---------------------------------------------------------------------------
# Main prediction function
# ---------------------------------------------------------------------------
def predict_risk(biomarkers: dict, report_type: str = "LFT") -> dict:
    """
    Predict liver/kidney risk level from biomarker values.

    Parameters
    ----------
    biomarkers  : dict  — {param_name: float_value}
    report_type : str   — 'LFT' or 'KFT'

    Returns
    -------
    dict with keys:
        risk_label   : str   — 'Low Risk' | 'Moderate Risk' | 'High Risk'
        risk_score   : float — probability of highest predicted class
        risk_class   : int   — 0 | 1 | 2
        shap_values  : dict  — {feature: shap_value}
        top_features : list  — [(feature, importance), ...] sorted desc
        model_used   : str
        error        : str | None
    """
    features = LFT_FEATURES if report_type == "LFT" else KFT_FEATURES
    is_lft = report_type == "LFT"

    # Load model
    loaded = _load_liver_model() if is_lft else _load_kidney_model()
    if not loaded:
        return _heuristic_risk(biomarkers, report_type)

    model = _liver_model if is_lft else _kidney_model

    try:
        import xgboost as xgb
        import shap

        # Build feature vector (fill missing with 0)
        x = np.array([[biomarkers.get(f, 0.0) for f in features]], dtype=np.float32)

        # Predict
        proba = model.predict_proba(x)[0]
        cls   = int(np.argmax(proba))
        score = float(proba[cls])

        # SHAP values — TreeExplainer for XGBClassifier with multi:softprob
        try:
            explainer = shap.TreeExplainer(model)
            shap_vals = explainer.shap_values(x)  # ndarray (n_samples, n_features, n_classes) or list
            # Normalise to (n_features,) for the predicted class
            if isinstance(shap_vals, list):
                # Legacy list-of-arrays: one per class
                sv = np.array(shap_vals[cls])[0]
            elif isinstance(shap_vals, np.ndarray):
                if shap_vals.ndim == 3:
                    # (n_samples, n_features, n_classes)
                    sv = shap_vals[0, :, cls]
                elif shap_vals.ndim == 2:
                    sv = shap_vals[0]
                else:
                    sv = shap_vals
            else:
                sv = np.zeros(len(features))

            shap_dict    = {features[i]: float(sv[i]) for i in range(len(features))}
            top_features = sorted(shap_dict.items(), key=lambda kv: abs(kv[1]), reverse=True)[:5]
        except Exception as shap_err:
            print(f"[ml_engine] SHAP failed: {shap_err}")
            shap_dict    = {}
            top_features = []

        return {
            "risk_label":   RISK_LABELS[cls],
            "risk_score":   score,
            "risk_class":   cls,
            "shap_values":  shap_dict,
            "top_features": top_features,
            "model_used":   f"xgboost_v1_{report_type.lower()}",
            "error":        None,
        }

    except Exception as e:
        return {
            "risk_label":   "Unknown",
            "risk_score":   0.0,
            "risk_class":   0,
            "shap_values":  {},
            "top_features": [],
            "model_used":   "error",
            "error":        str(e),
        }
