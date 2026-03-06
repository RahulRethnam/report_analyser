"""
BioInsight — TxGemma Therapeutic Insights Engine
=================================================
Given a patient's abnormal biomarkers and scan result, uses TxGemma
(or Gemini fallback) to generate:
  - Differential diagnoses ranked by likelihood
  - Therapeutic/management recommendations
  - Urgency level

Usage:
    from core.tx_engine import get_therapeutic_insights, is_tx_available
"""

import os, json, requests
from typing import Optional

HF_TOKEN   = os.getenv("HUGGINGFACE_TOKEN", "")
GEMINI_KEY = os.getenv("GEMINI_API_KEY", "")
TXGEMMA_ID = "google/txgemma-2b-it"

URGENCY_LEVELS = ["Routine", "Monitor", "Urgent", "Critical"]


def is_tx_available() -> bool:
    return bool(HF_TOKEN) or bool(GEMINI_KEY)


def _call_txgemma(prompt: str) -> str:
    headers = {"Authorization": f"Bearer {HF_TOKEN}", "Content-Type": "application/json"}
    url = f"https://api-inference.huggingface.co/models/{TXGEMMA_ID}/v1/chat/completions"
    payload = {
        "inputs": {
            "messages": [
                {"role": "system", "content": "You are TxGemma, an expert in clinical therapeutics and pharmacology."},
                {"role": "user", "content": prompt},
            ]
        },
        "parameters": {"max_new_tokens": 600, "temperature": 0.4},
    }
    r = requests.post(url, json=payload, headers=headers, timeout=90)
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"].strip()


def _call_gemini_tx(prompt: str) -> str:
    url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-1.5-flash:generateContent?key={GEMINI_KEY}"
    payload = {
        "system_instruction": {"parts": [{"text": "You are a clinical AI assistant specializing in therapeutic insights for liver and kidney conditions."}]},
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"maxOutputTokens": 600, "temperature": 0.4},
    }
    r = requests.post(url, json=payload, timeout=90)
    r.raise_for_status()
    return r.json()["candidates"][0]["content"]["parts"][0]["text"].strip()


def get_therapeutic_insights(
    patient: dict,
    biomarkers: dict,
    report_type: str = "LFT",
    risk_result: Optional[dict] = None,
    scan_result: Optional[dict] = None,
) -> dict:
    """
    Get therapeutic insights for a patient from TxGemma / Gemini.

    Returns
    -------
    dict:
        diagnoses        : list[str]  — differential diagnoses
        recommendations  : list[str]  — management recommendations
        urgency          : str        — urgency level
        raw_response     : str
        model_used       : str
        error            : str | None
    """
    if not is_tx_available():
        return {
            "diagnoses": [], "recommendations": [],
            "urgency": "Unknown", "raw_response": "",
            "model_used": None,
            "error": "No API key configured. Set HUGGINGFACE_TOKEN or GEMINI_API_KEY.",
        }

    organ = "liver" if report_type == "LFT" else "kidney"
    bm_text = "\n".join(f"  - {k}: {v}" for k, v in biomarkers.items())

    scan_text = ""
    if scan_result and scan_result.get("label"):
        scan_text = f"\nUltrasound classification: {scan_result['label']} ({scan_result.get('confidence', 0)*100:.1f}% confidence)"

    risk_text = ""
    if risk_result:
        risk_text = f"\nAI Risk Score: {risk_result.get('risk_label', 'Unknown')} ({risk_result.get('risk_score', 0):.2f})"

    prompt = f"""Patient: {patient.get('name', 'Unknown')}, {patient.get('age', '?')} years, {patient.get('gender', '?')}
Organ Focus: {organ.upper()}
{risk_text}
{scan_text}

Biomarker values:
{bm_text}

Based on the above clinical data, provide a structured response with:
1. TOP 3 DIFFERENTIAL DIAGNOSES (as a numbered list, most likely first)
2. MANAGEMENT RECOMMENDATIONS (as a bulleted list — lifestyle, monitoring frequency, medications to consider, specialist referral)
3. URGENCY LEVEL: one of [Routine / Monitor / Urgent / Critical]

Format your response EXACTLY as:
DIAGNOSES:
1. ...
2. ...
3. ...

RECOMMENDATIONS:
- ...
- ...

URGENCY: [level]

DISCLAIMER: This is AI-generated clinical decision support, not a prescription."""

    raw = ""
    model_used = ""
    try:
        if HF_TOKEN:
            try:
                raw = _call_txgemma(prompt)
                model_used = "TxGemma-2B"
            except Exception:
                raw = _call_gemini_tx(prompt)
                model_used = "Gemini-1.5-Flash (fallback)"
        else:
            raw = _call_gemini_tx(prompt)
            model_used = "Gemini-1.5-Flash"

        # Parse structured output
        diagnoses, recommendations, urgency = [], [], "Routine"

        lines = raw.split("\n")
        mode  = None
        for line in lines:
            ln = line.strip()
            if ln.startswith("DIAGNOSES:"):
                mode = "dx"
            elif ln.startswith("RECOMMENDATIONS:"):
                mode = "rec"
            elif ln.startswith("URGENCY:"):
                for u in URGENCY_LEVELS:
                    if u.lower() in ln.lower():
                        urgency = u
                        break
                mode = None
            elif mode == "dx" and ln and ln[0].isdigit():
                diagnoses.append(ln.lstrip("0123456789. ").strip())
            elif mode == "rec" and ln.startswith("-"):
                recommendations.append(ln.lstrip("- ").strip())

        return {
            "diagnoses": diagnoses,
            "recommendations": recommendations,
            "urgency": urgency,
            "raw_response": raw,
            "model_used": model_used,
            "error": None,
        }

    except Exception as e:
        return {
            "diagnoses": [], "recommendations": [],
            "urgency": "Unknown", "raw_response": raw,
            "model_used": model_used,
            "error": str(e),
        }
