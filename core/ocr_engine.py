"""
BioInsight — OCR Engine
=======================
Extracts LFT/KFT biomarker values from scanned blood report images
using MedGemma multimodal model (google/medgemma-4b-it via HuggingFace).

Falls back gracefully if the HF token is missing or model unavailable.

Usage:
    from core.ocr_engine import extract_biomarkers_from_image

    result = extract_biomarkers_from_image(image_bytes, report_type="LFT")
    # result = {
    #     "values": {"Total Bilirubin": 1.2, "SGPT (ALT)": 45.0, ...},
    #     "raw_text": "...",
    #     "model_used": "medgemma-4b-it",
    #     "error": None
    # }
"""

import os
import json
import base64
import re
from typing import Optional

# ---------------------------------------------------------------------------
# HuggingFace config
# ---------------------------------------------------------------------------
HF_TOKEN = os.getenv("HUGGINGFACE_TOKEN", "")
MEDGEMMA_MODEL = "google/medgemma-4b-it"

# LFT / KFT parameter lists matching trend_engine reference ranges
LFT_PARAMS = [
    "Total Bilirubin", "Direct Bilirubin", "Total Protein",
    "Albumin", "A:G Ratio", "SGPT (ALT)", "SGOT (AST)",
    "Alkaline Phosphatase",
]
KFT_PARAMS = [
    "Creatinine", "Blood Urea", "Uric Acid", "Sodium", "Potassium",
]

# ---------------------------------------------------------------------------
# Prompt templates
# ---------------------------------------------------------------------------
def _build_ocr_prompt(report_type: str) -> str:
    params = LFT_PARAMS if report_type == "LFT" else KFT_PARAMS
    param_list = "\n".join(f"- {p}" for p in params)
    return f"""You are a medical OCR assistant. Extract the following biomarker values from the blood report image.
Return ONLY a valid JSON object with parameter names as keys and numeric values as values.
If a parameter is not found or unreadable, omit it from the JSON.
Do NOT include units, ranges, or any text outside the JSON.

Parameters to extract:
{param_list}

Example output format:
{{"Total Bilirubin": 1.2, "SGPT (ALT)": 45.0}}

Now extract values from the provided report image:"""


def _parse_json_from_response(text: str) -> dict:
    """Extract JSON dict from model response text."""
    # Try to find a JSON block 
    json_match = re.search(r'\{[^{}]+\}', text, re.DOTALL)
    if json_match:
        try:
            return json.loads(json_match.group())
        except json.JSONDecodeError:
            pass
    # Try the whole text
    try:
        return json.loads(text.strip())
    except json.JSONDecodeError:
        return {}


# ---------------------------------------------------------------------------
# MedGemma multimodal extraction (HuggingFace Inference API)
# ---------------------------------------------------------------------------
def _extract_via_medgemma_api(image_bytes: bytes, report_type: str) -> dict:
    """
    Call MedGemma via HuggingFace Inference API (serverless, no GPU required).
    Requires HUGGINGFACE_TOKEN with access to google/medgemma-4b-it.
    """
    import requests

    img_b64 = base64.b64encode(image_bytes).decode("utf-8")
    prompt = _build_ocr_prompt(report_type)

    payload = {
        "inputs": {
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"}},
                        {"type": "text", "text": prompt},
                    ],
                }
            ]
        },
        "parameters": {"max_new_tokens": 256, "temperature": 0.1},
    }

    headers = {"Authorization": f"Bearer {HF_TOKEN}", "Content-Type": "application/json"}
    url = f"https://api-inference.huggingface.co/models/{MEDGEMMA_MODEL}/v1/chat/completions"

    response = requests.post(url, json=payload, headers=headers, timeout=60)
    response.raise_for_status()
    data = response.json()

    raw_text = data["choices"][0]["message"]["content"]
    return raw_text


# ---------------------------------------------------------------------------
# Fallback: Gemini API (if MedGemma unavailable)
# ---------------------------------------------------------------------------
def _extract_via_gemini(image_bytes: bytes, report_type: str) -> str:
    """Fallback to Gemini 1.5 Flash via requests if MedGemma is unavailable."""
    import requests

    GEMINI_KEY = os.getenv("GEMINI_API_KEY", "")
    if not GEMINI_KEY:
        raise RuntimeError("No GEMINI_API_KEY found in environment.")

    img_b64 = base64.b64encode(image_bytes).decode("utf-8")
    prompt = _build_ocr_prompt(report_type)

    payload = {
        "contents": [
            {
                "parts": [
                    {"inline_data": {"mime_type": "image/jpeg", "data": img_b64}},
                    {"text": prompt},
                ]
            }
        ],
        "generationConfig": {"maxOutputTokens": 256, "temperature": 0.1},
    }

    url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-1.5-flash:generateContent?key={GEMINI_KEY}"
    response = requests.post(url, json=payload, timeout=60)
    response.raise_for_status()

    data = response.json()
    return data["candidates"][0]["content"]["parts"][0]["text"]


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def is_ocr_available() -> bool:
    """Return True if at least one OCR backend is configured."""
    return bool(HF_TOKEN) or bool(os.getenv("GEMINI_API_KEY", ""))


def extract_biomarkers_from_image(
    image_bytes: bytes,
    report_type: str = "LFT",
) -> dict:
    """
    Extract biomarker values from a blood report image.

    Parameters
    ----------
    image_bytes : bytes  — raw image bytes
    report_type : str   — 'LFT' or 'KFT'

    Returns
    -------
    dict with keys:
        values     : dict   — {param_name: float_value}
        raw_text   : str    — raw model response
        model_used : str    — model identifier
        error      : str | None
    """
    if not is_ocr_available():
        return {
            "values": {},
            "raw_text": "",
            "model_used": None,
            "error": "No API key configured. Set HUGGINGFACE_TOKEN or GEMINI_API_KEY in .env",
        }

    raw_text = ""
    model_used = ""

    try:
        # Try MedGemma first
        if HF_TOKEN:
            try:
                raw_text = _extract_via_medgemma_api(image_bytes, report_type)
                model_used = "medgemma-4b-it"
            except Exception as medgemma_err:
                print(f"[ocr_engine] MedGemma failed: {medgemma_err}. Trying Gemini fallback.")
                raw_text = _extract_via_gemini(image_bytes, report_type)
                model_used = "gemini-1.5-flash (fallback)"
        else:
            raw_text = _extract_via_gemini(image_bytes, report_type)
            model_used = "gemini-1.5-flash"

        # Parse the JSON values
        parsed = _parse_json_from_response(raw_text)

        # Validate — only keep numeric values matching known params
        params = LFT_PARAMS if report_type == "LFT" else KFT_PARAMS
        valid_values = {}
        for key, val in parsed.items():
            # Fuzzy match key to known param
            matched = next((p for p in params if p.lower() in key.lower() or key.lower() in p.lower()), None)
            if matched:
                try:
                    valid_values[matched] = float(val)
                except (ValueError, TypeError):
                    pass

        return {
            "values": valid_values,
            "raw_text": raw_text,
            "model_used": model_used,
            "error": None if valid_values else "No values extracted — check image quality.",
        }

    except Exception as e:
        return {
            "values": {},
            "raw_text": raw_text,
            "model_used": model_used,
            "error": str(e),
        }
