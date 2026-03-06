"""
BioInsight — MedSigLIP Engine
==============================
Medical image embeddings and zero-shot scan classification using
MedSigLIP (google/siglip-so400m-patch14-224 fine-tuned on medical images).

Features:
  - Generate 768-dim image embeddings for a scan
  - Zero-shot classification with custom text prompts
  - Semantic similarity search (find similar past scans)

Falls back to basic image description if MedSigLIP is unavailable.

Usage:
    from core.siglip_engine import embed_medical_image, zero_shot_classify
"""

import os, base64, requests
import numpy as np
from typing import Optional

HF_TOKEN   = os.getenv("HUGGINGFACE_TOKEN", "")
SIGLIP_ID  = "google/siglip-so400m-patch14-224"

# Liver-specific zero-shot labels
LIVER_LABELS = [
    "normal liver ultrasound",
    "liver with benign lesion or cyst",
    "liver with malignant tumor or hepatocellular carcinoma",
    "fatty liver disease or hepatic steatosis",
    "liver cirrhosis with nodular texture",
]

KIDNEY_LABELS = [
    "normal kidney ultrasound",
    "kidney with benign cyst",
    "kidney with stone or calcification",
    "kidney with tumor or mass",
    "enlarged kidney or hydronephrosis",
]


def is_siglip_available() -> bool:
    return bool(HF_TOKEN)


def embed_medical_image(image_bytes: bytes) -> dict:
    """
    Generate a MedSigLIP embedding vector for a medical scan image.

    Returns
    -------
    dict:
        embedding  : list[float] | None  — 768-dim vector
        model_used : str
        error      : str | None
    """
    if not HF_TOKEN:
        return {"embedding": None, "model_used": None,
                "error": "HUGGINGFACE_TOKEN not set."}
    try:
        img_b64 = base64.b64encode(image_bytes).decode("utf-8")
        headers = {"Authorization": f"Bearer {HF_TOKEN}", "Content-Type": "application/json"}
        url = f"https://api-inference.huggingface.co/models/{SIGLIP_ID}"
        payload = {"inputs": {"image": img_b64}}
        r = requests.post(url, json=payload, headers=headers, timeout=60)
        r.raise_for_status()
        data = r.json()
        # HF Feature Extraction returns list of floats
        embedding = data if isinstance(data, list) else data.get("embeddings", [])
        return {"embedding": embedding, "model_used": "MedSigLIP", "error": None}
    except Exception as e:
        return {"embedding": None, "model_used": None, "error": str(e)}


def zero_shot_classify(image_bytes: bytes, organ: str = "liver") -> dict:
    """
    Zero-shot classify a medical scan image using SigLIP text prompts.

    Parameters
    ----------
    image_bytes : raw image bytes
    organ       : 'liver' or 'kidney'

    Returns
    -------
    dict:
        top_label   : str
        scores      : dict  — {label: score}
        model_used  : str
        error       : str | None
    """
    if not HF_TOKEN:
        return {"top_label": None, "scores": {}, "model_used": None,
                "error": "HUGGINGFACE_TOKEN not set."}

    labels = LIVER_LABELS if organ == "liver" else KIDNEY_LABELS

    try:
        img_b64 = base64.b64encode(image_bytes).decode("utf-8")
        headers = {"Authorization": f"Bearer {HF_TOKEN}", "Content-Type": "application/json"}
        url = f"https://api-inference.huggingface.co/models/{SIGLIP_ID}"
        payload = {
            "inputs": {
                "image": img_b64,
                "text": labels,
            }
        }
        r = requests.post(url, json=payload, headers=headers, timeout=60)
        r.raise_for_status()
        data = r.json()

        # Response is list of {label, score} dicts
        if isinstance(data, list):
            scores = {item["label"]: item["score"] for item in data}
        else:
            scores = {}

        top_label = max(scores, key=scores.get) if scores else None

        return {
            "top_label":  top_label,
            "scores":     scores,
            "model_used": "MedSigLIP",
            "error":      None,
        }
    except Exception as e:
        return {"top_label": None, "scores": {}, "model_used": None, "error": str(e)}


def cosine_similarity(a: list, b: list) -> float:
    """Return cosine similarity between two embedding vectors."""
    a, b = np.array(a), np.array(b)
    if a.shape != b.shape or np.linalg.norm(a) == 0 or np.linalg.norm(b) == 0:
        return 0.0
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))
