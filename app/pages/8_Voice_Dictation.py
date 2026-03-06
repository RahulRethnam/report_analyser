"""
BioInsight — Voice Dictation (Page 7)
MedASR / Whisper voice-to-text for entering biomarker values by speaking.
"""

import streamlit as st
import sys, os, json, io

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from core.database import init_db, get_session, Patient, Report, Biomarker
from core.trend_engine import REFERENCE_RANGES
from datetime import datetime, date, timezone

init_db()
st.set_page_config(page_title="Voice Dictation — BioInsight", page_icon="🎙️", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

.voice-header { font-size: 1.5rem; font-weight: 600; color: #c7d2fe; margin-bottom: 0.5rem; }
.transcript-box {
    background: rgba(15,23,42,0.8); border: 1px solid rgba(99,102,241,0.3);
    border-radius: 12px; padding: 1.2rem; font-size: 0.95rem;
    color: #e0e7ff; line-height: 1.7; min-height: 80px;
    font-family: monospace; white-space: pre-wrap; margin: 1rem 0;
}
.parsed-card {
    background: linear-gradient(135deg, #064e3b, #065f46);
    border: 1px solid #10b981; border-radius: 12px;
    padding: 1.2rem; margin-bottom: 1rem;
}
.asr-note {
    background: rgba(99,102,241,0.1); border: 1px solid rgba(99,102,241,0.3);
    border-radius: 8px; padding: 1rem; color: #a5b4fc; font-size: 0.85rem;
}
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="voice-header">🎙️ Voice Dictation</div>', unsafe_allow_html=True)
st.markdown('<div style="color:#64748b;margin-bottom:1.5rem;">Dictate biomarker values verbally — AI transcribes and extracts structured data automatically</div>', unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# ASR Helper — Whisper via HF or OpenAI
# ---------------------------------------------------------------------------
HF_TOKEN   = os.getenv("HUGGINGFACE_TOKEN", "")
OPENAI_KEY = os.getenv("OPENAI_API_KEY", "")
WHISPER_ID = "openai/whisper-large-v3"   # free on HF Inference API


def transcribe_audio(audio_bytes: bytes) -> dict:
    """Transcribe medical audio using Whisper via HuggingFace Inference API."""
    import requests
    if HF_TOKEN:
        try:
            headers = {"Authorization": f"Bearer {HF_TOKEN}"}
            url = f"https://api-inference.huggingface.co/models/{WHISPER_ID}"
            r = requests.post(url, headers=headers, data=audio_bytes, timeout=120)
            r.raise_for_status()
            data = r.json()
            text = data.get("text", "")
            return {"transcript": text, "model": "Whisper-Large-V3 (HF)", "error": None}
        except Exception as e:
            return {"transcript": "", "model": None, "error": str(e)}
    return {"transcript": "", "model": None,
            "error": "Set HUGGINGFACE_TOKEN in .env to enable voice transcription."}


def _parse_values_from_text(text: str, params: list) -> dict:
    """Heuristic extraction of numeric values from transcript."""
    import re
    text_lower = text.lower()
    values = {}
    for param in params:
        # Look for patterns like "albumin 3.5" or "albumin is 3.5" or "albumin: 3.5"
        keywords = [param.lower(),
                    param.lower().replace(" ", ""),
                    param.split("(")[0].strip().lower()]
        for kw in keywords:
            pattern = rf"{re.escape(kw)}[^0-9]*([0-9]+\.?[0-9]*)"
            m = re.search(pattern, text_lower)
            if m:
                try:
                    values[param] = float(m.group(1))
                    break
                except ValueError:
                    pass
    return values


LFT_PARAMS = [
    "Total Bilirubin", "Direct Bilirubin", "Total Protein",
    "Albumin", "A:G Ratio", "SGPT (ALT)", "SGOT (AST)", "Alkaline Phosphatase",
]
KFT_PARAMS = ["Creatinine", "Blood Urea", "Uric Acid", "Sodium", "Potassium"]

# ---------------------------------------------------------------------------
# Patient selection
# ---------------------------------------------------------------------------
session = get_session()
try:
    patients = session.query(Patient).order_by(Patient.name).all()
finally:
    session.close()

if not patients:
    st.warning("No patients found. Please create a patient first.")
    st.stop()

col1, col2 = st.columns([2, 1])
with col1:
    patient_options = {f"{p.name} (ID: {p.id})": p.id for p in patients}
    sel_label  = st.selectbox("Patient", list(patient_options.keys()))
    patient_id = patient_options[sel_label]
with col2:
    report_type = st.radio("Report Type", ["LFT", "KFT"], horizontal=True)
    report_date = st.date_input("Report Date", value=date.today())

st.markdown("---")

# ---------------------------------------------------------------------------
# ASR availability notice
# ---------------------------------------------------------------------------
if not HF_TOKEN:
    st.markdown("""
    <div class="asr-note">
      <strong>🎙️ Voice Transcription Setup Required</strong><br>
      Add <code>HUGGINGFACE_TOKEN=your_token</code> to your <code>.env</code> file to
      enable Whisper Large V3 transcription via HuggingFace Inference API (free tier).
      You can still manually type a transcript below.
    </div>
    """, unsafe_allow_html=True)
else:
    st.success("✅ Voice transcription ready (Whisper via HuggingFace)")

st.markdown("### Step 1 — Provide Audio or Transcript")
tab_upload, tab_type = st.tabs(["Upload Audio File", "Type Transcript Manually"])

transcript = ""

with tab_upload:
    audio_file = st.file_uploader(
        "Upload a WAV/MP3/M4A recording of your dictation",
        type=["wav", "mp3", "m4a", "ogg", "flac"],
    )
    if audio_file:
        st.audio(audio_file)
        if st.button("Transcribe Audio", type="primary"):
            with st.spinner("Transcribing with Whisper..."):
                audio_bytes = audio_file.read()
                result = transcribe_audio(audio_bytes)
            if result["error"]:
                st.error(f"Transcription failed: {result['error']}")
            else:
                st.session_state["transcript"] = result["transcript"]
                st.success(f"Transcribed using {result['model']}")

with tab_type:
    typed = st.text_area(
        "Type or paste the transcript here",
        placeholder='Example: "Total bilirubin is 1.8, SGPT 72, albumin 3.2, alkaline phosphatase 180"',
        height=120,
    )
    if typed:
        st.session_state["transcript"] = typed

# Show transcript
if "transcript" in st.session_state and st.session_state["transcript"]:
    transcript = st.session_state["transcript"]
    st.markdown("**Transcript:**")
    st.markdown(f'<div class="transcript-box">{transcript}</div>', unsafe_allow_html=True)

    # ---------------------------------------------------------------------------
    # Step 2 — Extract values
    # ---------------------------------------------------------------------------
    st.markdown("### Step 2 — Extracted Biomarker Values")
    params = LFT_PARAMS if report_type == "LFT" else KFT_PARAMS
    auto_values = _parse_values_from_text(transcript, params)

    if auto_values:
        st.success(f"Auto-extracted {len(auto_values)} biomarker(s) from transcript")
    else:
        st.info("No values detected automatically. Please fill in the fields below.")

    # Editable fields
    st.markdown("**Edit / confirm values before saving:**")
    with st.form("voice_entry_form"):
        final_values = {}
        cols_per_row = 4
        for i in range(0, len(params), cols_per_row):
            row_params = params[i:i + cols_per_row]
            cols = st.columns(cols_per_row)
            for j, param in enumerate(row_params):
                ref = REFERENCE_RANGES.get(param, {})
                ref_str = f"Ref: {ref.get('min','?')} – {ref.get('max','?')} {ref.get('unit','')}"
                with cols[j]:
                    default_val = auto_values.get(param, 0.0)
                    val = st.number_input(
                        param, min_value=0.0, max_value=9999.0,
                        value=float(default_val), step=0.1, format="%.2f",
                        key=f"voice_{param}",
                    )
                    st.caption(ref_str)
                    final_values[param] = val

        st.markdown("<br>", unsafe_allow_html=True)
        save_btn = st.form_submit_button("Save as Report", type="primary", use_container_width=True)

        if save_btn:
            non_zero = {k: v for k, v in final_values.items() if v > 0}
            if not non_zero:
                st.error("Please enter at least one biomarker value.")
            else:
                session = get_session()
                try:
                    rpt = Report(
                        patient_id=patient_id, report_type=report_type,
                        report_date=datetime.combine(report_date, datetime.min.time()),
                        source="voice",
                        asr_transcript=transcript,
                    )
                    session.add(rpt)
                    session.flush()
                    for name, val in non_zero.items():
                        ref = REFERENCE_RANGES.get(name, {})
                        session.add(Biomarker(
                            report_id=rpt.id, name=name, value=val,
                            unit=ref.get("unit",""),
                            ref_min=ref.get("min"), ref_max=ref.get("max"),
                        ))
                    session.commit()
                    st.success(f"Report saved! {len(non_zero)} biomarker(s) recorded from voice dictation.")
                    del st.session_state["transcript"]
                except Exception as e:
                    session.rollback()
                    st.error(f"Error saving: {e}")
                finally:
                    session.close()

with st.sidebar:
    st.markdown("---")
    st.caption("BioInsight v0.3.0 — Voice Dictation")
