"""
BioInsight — LLM Engine
=======================
Added:
  - generate_health_story  : longitudinal narrative across patient history
  - explain_biomarker      : plain-English explanation of a single value
  - narrate_alert          : clinical + patient-friendly dual-voice alert
MedGemma-powered text reasoning for:
 - Patient health summaries
 - Clinical interpretation of biomarker trends
 - Scan interpretation narrative
 - Medical Q&A (chatbot)

Falls back to Gemini 1.5 Flash if MedGemma is unavailable.

Usage:
    from core.llm_engine import generate_patient_summary, is_llm_available
"""

import os
import json
import re
import requests
from typing import Optional

HF_TOKEN    = os.getenv("HUGGINGFACE_TOKEN", "")
GEMINI_KEY  = os.getenv("GEMINI_API_KEY", "")
MEDGEMMA_ID = "google/medgemma-4b-it"


def is_llm_available() -> bool:
    return bool(HF_TOKEN) or bool(GEMINI_KEY)


def _call_medgemma(system_prompt: str, user_prompt: str, max_tokens: int = 512) -> str:
    headers = {"Authorization": f"Bearer {HF_TOKEN}", "Content-Type": "application/json"}
    url = f"https://api-inference.huggingface.co/models/{MEDGEMMA_ID}/v1/chat/completions"
    payload = {
        "inputs": {
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user",   "content": user_prompt},
            ]
        },
        "parameters": {"max_new_tokens": max_tokens, "temperature": 0.3},
    }
    r = requests.post(url, json=payload, headers=headers, timeout=90)
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"].strip()


def _call_gemini(system_prompt: str, user_prompt: str, max_tokens: int = 512) -> str:
    url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-1.5-flash:generateContent?key={GEMINI_KEY}"
    payload = {
        "system_instruction": {"parts": [{"text": system_prompt}]},
        "contents": [{"parts": [{"text": user_prompt}]}],
        "generationConfig": {"maxOutputTokens": max_tokens, "temperature": 0.3},
    }
    r = requests.post(url, json=payload, timeout=90)
    r.raise_for_status()
    return r.json()["candidates"][0]["content"]["parts"][0]["text"].strip()


def _call_llm(system_prompt: str, user_prompt: str, max_tokens: int = 512) -> tuple:
    """Try MedGemma, fallback to Gemini. Returns (text, model_used)."""
    if HF_TOKEN:
        try:
            text = _call_medgemma(system_prompt, user_prompt, max_tokens)
            return text, "MedGemma-4B"
        except Exception as e:
            print(f"[llm_engine] MedGemma failed: {e}. Trying Gemini...")
    if GEMINI_KEY:
        text = _call_gemini(system_prompt, user_prompt, max_tokens)
        return text, "Gemini-1.5-Flash"
    raise RuntimeError("No LLM backend configured.")


# ---------------------------------------------------------------------------
# Public functions
# ---------------------------------------------------------------------------

def generate_patient_summary(
    patient: dict,
    latest_biomarkers: dict,
    risk_result: dict,
    scan_result: Optional[dict] = None,
    report_type: str = "LFT",
) -> dict:
    """
    Generate a clinical summary paragraph for a patient.

    Parameters
    ----------
    patient           : {"name", "age", "gender"}
    latest_biomarkers : {param: value}
    risk_result       : output of ml_engine.predict_risk()
    scan_result       : output of scan_engine.predict_scan() or None
    report_type       : 'LFT' or 'KFT'

    Returns
    -------
    dict: {"summary": str, "model_used": str, "error": str|None}
    """
    if not is_llm_available():
        return {"summary": "", "model_used": None,
                "error": "No LLM API key configured."}

    organ = "liver" if report_type == "LFT" else "kidney"
    bm_text = "\n".join(f"  - {k}: {v}" for k, v in latest_biomarkers.items())
    scan_text = ""
    if scan_result and scan_result.get("label"):
        scan_text = (
            f"\nUltrasound scan classification: {scan_result['label']} "
            f"(confidence: {scan_result['confidence']*100:.1f}%)"
        )
    shap_text = ""
    if risk_result.get("top_features"):
        shap_text = "\nKey driving biomarkers: " + ", ".join(
            f"{f} ({v:+.2f})" for f, v in risk_result["top_features"][:3]
        )

    system_prompt = (
        "You are MedGemma, an expert clinical AI assistant. "
        "Write clear, accurate, and compassionate medical summaries. "
        "Use plain English, avoid jargon. Never make definitive diagnoses — "
        "always recommend consulting a physician."
    )
    user_prompt = f"""Generate a concise clinical summary (3-5 sentences) for this patient:

Patient: {patient.get('name', 'Unknown')}, {patient.get('age', '?')} years, {patient.get('gender', '?')}
Organ focus: {organ.upper()} function

Latest biomarkers:
{bm_text}
{scan_text}

AI Risk Assessment: {risk_result.get('risk_label', 'Unknown')} (score: {risk_result.get('risk_score', 0):.2f})
{shap_text}

Write a professional clinical summary highlighting key findings and recommended next steps."""

    try:
        summary, model_used = _call_llm(system_prompt, user_prompt, max_tokens=400)
        return {"summary": summary, "model_used": model_used, "error": None}
    except Exception as e:
        return {"summary": "", "model_used": None, "error": str(e)}


def interpret_scan(
    scan_label: str,
    confidence: float,
    patient: dict,
) -> dict:
    """
    Generate a clinical paragraph interpreting a CNN scan result.

    Returns
    -------
    dict: {"interpretation": str, "model_used": str, "error": str|None}
    """
    if not is_llm_available():
        return {"interpretation": "", "model_used": None,
                "error": "No LLM API key configured."}

    system_prompt = (
        "You are MedGemma, a radiologist AI assistant. "
        "Interpret liver ultrasound findings and explain them clearly to both "
        "clinicians and patients. Never replace a physician's diagnosis."
    )
    user_prompt = f"""A liver ultrasound scan for {patient.get('name', 'this patient')} 
({patient.get('age', '?')} years, {patient.get('gender', '?')}) has been classified as:

Result: {scan_label} (confidence: {confidence*100:.1f}%)

Write 2-3 sentences interpreting this finding:
1. What this classification typically indicates
2. Clinical implications and recommended next steps
3. Any caveats about AI-based screening"""

    try:
        text, model_used = _call_llm(system_prompt, user_prompt, max_tokens=300)
        return {"interpretation": text, "model_used": model_used, "error": None}
    except Exception as e:
        return {"interpretation": "", "model_used": None, "error": str(e)}


def answer_medical_question(question: str, context: str = "") -> dict:
    """
    Answer a medical question in the context of the patient's data.
    Used for the chatbot interface.
    """
    if not is_llm_available():
        return {"answer": "", "model_used": None, "error": "No LLM key configured."}

    system_prompt = (
        "You are MedGemma, a knowledgeable medical AI assistant. "
        "Answer questions about liver and kidney health clearly and accurately. "
        "Always recommend consulting a qualified physician for personal medical decisions."
    )
    user_prompt = f"{f'Context: {context}' if context else ''}\n\nQuestion: {question}"

    try:
        answer, model_used = _call_llm(system_prompt, user_prompt, max_tokens=512)
        return {"answer": answer, "model_used": model_used, "error": None}
    except Exception as e:
        return {"answer": "", "model_used": None, "error": str(e)}


# ---------------------------------------------------------------------------
# NEW: Health Story — longitudinal narrative
# ---------------------------------------------------------------------------
def generate_health_story(
    patient: dict,
    biomarker_history: dict,
    risk_result: dict,
) -> dict:
    """
    Generate a longitudinal health narrative that tells the patient's story
    across time, connecting past data to the present.

    Parameters
    ----------
    patient          : {"name", "age", "gender"}
    biomarker_history: {name: [(datetime, value), ...]}  — sorted oldest first
    risk_result      : output of ml_engine.predict_risk()

    Returns
    -------
    dict: {"story": str, "model_used": str, "error": str|None}
    """
    if not is_llm_available():
        return {"story": "", "model_used": None, "error": "No LLM key configured."}

    # Build a compact trend summary string
    trend_lines = []
    for name, history in biomarker_history.items():
        if len(history) < 1:
            continue
        latest_date, latest_val = history[-1]
        if len(history) >= 2:
            first_date, first_val = history[0]
            delta = latest_val - first_val
            pct = (delta / first_val * 100) if first_val != 0 else 0
            direction = "rose" if delta > 0 else ("fell" if delta < 0 else "stayed stable")
            latest_date_str = latest_date.strftime("%d %b %Y") if hasattr(latest_date, 'strftime') else str(latest_date)
            first_date_str = first_date.strftime("%d %b %Y") if hasattr(first_date, 'strftime') else str(first_date)
            trend_lines.append(
                f"  - {name}: {first_val:.1f} ({first_date_str}) → {latest_val:.1f} ({latest_date_str}) "
                f"[{direction} by {abs(pct):.0f}%]"
            )
        else:
            latest_date_str = latest_date.strftime("%d %b %Y") if hasattr(latest_date, 'strftime') else str(latest_date)
            trend_lines.append(f"  - {name}: {latest_val:.1f} ({latest_date_str}) [single reading]")

    trend_text = "\n".join(trend_lines) if trend_lines else "No historical data."
    risk_label = risk_result.get("risk_label", "Unknown")

    system_prompt = (
        "You are a compassionate, expert medical AI. "
        "Write health summaries that feel like a knowledgeable doctor talking warmly "
        "to a patient. Use plain English. Be honest but calm. "
        "Never diagnose — always recommend physician consultation. "
        "Do NOT use bullet points. Write as flowing, natural paragraphs."
    )
    user_prompt = f"""Write a 3-4 sentence health story for this patient that describes 
how their health has changed over time and what it means right now.

Patient: {patient.get('name', 'the patient')}, {patient.get('age', '?')} years, {patient.get('gender', '?')}
Current risk level: {risk_label}

Biomarker history (oldest → latest):
{trend_text}

Write the story directly to the patient in second person ("your liver...", "your values...").
Make it easy to understand, warm, and actionable — end with one concrete next step."""

    try:
        story, model_used = _call_llm(system_prompt, user_prompt, max_tokens=350)
        return {"story": story, "model_used": model_used, "error": None}
    except Exception as e:
        return {"story": "", "model_used": None, "error": str(e)}


# ---------------------------------------------------------------------------
# NEW: Per-biomarker plain-English explanation
# ---------------------------------------------------------------------------
def explain_biomarker(
    name: str,
    value: float,
    status: str,
    unit: str = "",
    ref_min: float = None,
    ref_max: float = None,
    patient_age: int = None,
) -> dict:
    """
    Generate a 2-sentence plain-English explanation of a single biomarker.

    Returns
    -------
    dict: {"explanation": str, "model_used": str, "error": str|None}
    """
    if not is_llm_available():
        return {"explanation": "", "model_used": None, "error": "No LLM key configured."}

    ref_str = (
        f"Normal range: {ref_min}–{ref_max} {unit}" if ref_min is not None
        else "Reference range not available"
    )
    age_str = f"Patient age: {patient_age} years" if patient_age else ""

    system_prompt = (
        "You are a friendly health educator. Explain laboratory test results "
        "in simple language a non-medical person can understand. "
        "Be calm, clear, and never alarming unless the value is critically dangerous."
    )
    user_prompt = f"""Explain this lab result in exactly 2 short sentences:

Test: {name}
Value: {value} {unit} — Status: {status}
{ref_str}
{age_str}

Sentence 1: What this test measures and what the current value means.
Sentence 2: What the patient should know or do (keep it practical, not alarmist)."""

    try:
        explanation, model_used = _call_llm(system_prompt, user_prompt, max_tokens=120)
        return {"explanation": explanation, "model_used": model_used, "error": None}
    except Exception as e:
        return {"explanation": "", "model_used": None, "error": str(e)}


# ---------------------------------------------------------------------------
# NEW: Dual-voice alert narration (clinical + patient-friendly)
# ---------------------------------------------------------------------------
def narrate_alert(
    alert_text: str,
    patient_name: str = "the patient",
) -> dict:
    """
    Rewrite a clinical alert string in two voices.

    Returns
    -------
    dict: {
        "clinical"      : str — concise clinical note,
        "patient"       : str — warm, plain-English version,
        "model_used"    : str,
        "error"         : str|None
    }
    """
    if not is_llm_available():
        return {"clinical": alert_text, "patient": alert_text, "model_used": None,
                "error": "No LLM key configured."}

    system_prompt = (
        "You are a medical communication expert. "
        "Rewrite clinical alerts in two styles — one for clinicians, one for patients. "
        "The patient version must be warm, plain, non-alarming, and end with a clear action."
    )
    user_prompt = f"""Rewrite this clinical alert in two styles. 
Respond ONLY with a JSON object and absolutely nothing else.

Alert: {alert_text}
Patient name: {patient_name}

Respond in this exact JSON format:
{{
  "clinical": "<concise clinical restatement, 1 sentence>",
  "patient": "<warm, plain-English version for {patient_name}, 1-2 sentences, end with action>"
}}"""

    try:
        raw, model_used = _call_llm(system_prompt, user_prompt, max_tokens=200)
        import json, re
        # Extract JSON from response
        match = re.search(r'\{[^{}]+\}', raw, re.DOTALL)
        if match:
            parsed = json.loads(match.group())
            return {
                "clinical": parsed.get("clinical", alert_text),
                "patient": parsed.get("patient", alert_text),
                "model_used": model_used,
                "error": None,
            }
        return {"clinical": alert_text, "patient": raw, "model_used": model_used, "error": None}
    except Exception as e:
        return {"clinical": alert_text, "patient": alert_text, "model_used": None, "error": str(e)}
