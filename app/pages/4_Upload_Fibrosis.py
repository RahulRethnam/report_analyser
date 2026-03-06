"""
BioInsight — Upload Fibrosis Scan (Page 4)
==========================================
Histopathology / liver biopsy image pipeline:
  • VGG16 Fibrosis Staging → F0 (Normal) to F4 (Cirrhosis)
  • Visual fibrosis progression bar
  • Class probability breakdown

Accepts: H&E stained histopathology biopsy images (pink/blue colouring).
"""

import streamlit as st
import sys, os
from datetime import datetime, date

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from core.database import init_db, get_session, Patient, Report, ScanAnalysis
from core.scan_engine import predict_scan_from_bytes, is_model_available

init_db()

st.set_page_config(page_title="Fibrosis Staging — BioInsight", page_icon="🧫", layout="wide")

# ── CSS ──────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

.section-header {
    font-size: 1.5rem; font-weight: 600; color: #c7d2fe;
    margin-bottom: 1rem; padding-bottom: 0.5rem;
    border-bottom: 2px solid rgba(99, 102, 241, 0.3);
}
.success-box {
    background: linear-gradient(135deg, #064e3b, #065f46);
    border: 1px solid #10b981; border-radius: 10px;
    padding: 1rem 1.5rem; color: #a7f3d0; margin: 1rem 0;
}
.info-banner {
    background: linear-gradient(135deg, #1a1040, #2d1f6e);
    border: 1px solid #a78bfa; border-radius: 10px;
    padding: 0.75rem 1.25rem; color: #ddd6fe;
    font-size: 0.9rem; margin-bottom: 1rem;
}
/* Stage cards */
.cnn-card { border-radius: 14px; padding: 1.5rem 2rem; text-align: center;
    border: 2px solid; margin-top: 1rem; animation: fadeIn 0.4s ease; }
@keyframes fadeIn { from { opacity:0; transform:translateY(8px); } to { opacity:1; transform:none; } }
.stage-f0 { background: linear-gradient(135deg,#064e3b,#065f46); border-color:#10b981; color:#a7f3d0; }
.stage-f1 { background: linear-gradient(135deg,#0c4a6e,#075985); border-color:#0ea5e9; color:#bae6fd; }
.stage-f2 { background: linear-gradient(135deg,#78350f,#92400e); border-color:#f59e0b; color:#fde68a; }
.stage-f3 { background: linear-gradient(135deg,#7c2d12,#9a3412); border-color:#f97316; color:#fed7aa; }
.stage-f4 { background: linear-gradient(135deg,#7f1d1d,#991b1b); border-color:#ef4444; color:#fca5a5; }
.cnn-label { font-size: 2rem; font-weight: 700; letter-spacing: 0.03em; }
.cnn-stage { font-size: 1.1rem; font-weight: 600; margin-top: 0.3rem; opacity: 0.9; }
.cnn-desc  { font-size: 0.9rem; margin-top: 0.5rem; opacity: 0.75; }
.cnn-conf  { font-size: 0.95rem; margin-top: 0.6rem; opacity: 0.85; }
.fibrosis-bar { display:flex; gap:4px; margin:1rem 0 0.5rem; border-radius:8px; overflow:hidden; }
.fb-seg { flex:1; height:12px; border-radius:4px; opacity:0.25; transition:opacity 0.3s; }
.fb-seg.active { opacity:1; }
.fb-f0{background:#10b981} .fb-f1{background:#0ea5e9}
.fb-f2{background:#f59e0b} .fb-f3{background:#f97316} .fb-f4{background:#ef4444}
</style>
""", unsafe_allow_html=True)

# ── Header ────────────────────────────────────────────────────────────────────
st.markdown('<div class="section-header">🧫 Liver Fibrosis Staging — Histopathology</div>',
            unsafe_allow_html=True)

st.markdown("""
<div class="info-banner">
    <strong>Fibrosis Pipeline:</strong> VGG16 trained on liver biopsy (H&amp;E stained) images &nbsp;|&nbsp;
    Stages: F0 (Normal) → F1 → F2 → F3 → F4 (Cirrhosis)
</div>
""", unsafe_allow_html=True)

# ── Patient & date ────────────────────────────────────────────────────────────
session = get_session()
try:
    patients = session.query(Patient).order_by(Patient.name).all()
finally:
    session.close()

if not patients:
    st.warning("No patients registered. Please create a patient first in **Patient Profile**.")
    st.stop()

col_pat, col_date = st.columns([2, 1])
with col_pat:
    patient_options     = {f"{p.name} (ID: {p.id})": p.id for p in patients}
    selected_label      = st.selectbox("Select Patient", list(patient_options.keys()))
    selected_patient_id = patient_options[selected_label]
with col_date:
    scan_date = st.date_input("Scan Date", value=date.today())

st.markdown("---")

# ── Model status ──────────────────────────────────────────────────────────────
st.metric("Fibrosis Model (VGG16)", "✅ Ready" if is_model_available() else "❌ Not trained — run scripts/train_fibrosis_model.py")

# ── File uploader ─────────────────────────────────────────────────────────────
uploaded = st.file_uploader(
    "Upload liver **biopsy / histopathology** image — H&E stained (JPEG / PNG)",
    type=["jpg", "jpeg", "png"],
)

if not uploaded:
    st.info("Upload a liver biopsy (H&E stained histopathology) image to begin fibrosis staging.")
    st.stop()

# ── Preview & analysis ────────────────────────────────────────────────────────
col1, col2 = st.columns([1, 1])
with col1:
    st.markdown("**Preview:**")
    st.image(uploaded, use_container_width=True, caption=uploaded.name)

with col2:
    st.markdown("**Image Details:**")
    st.write(f"- **Filename:** `{uploaded.name}`")
    st.write(f"- **Size:** `{uploaded.size / 1024:.1f} KB`")
    st.write(f"- **Type:** `{uploaded.type}`")
    st.write(f"- **Patient:** `{selected_label}`")
    st.write(f"- **Scan Date:** `{scan_date}`")

    if st.button("🧫 Run Fibrosis Staging", type="primary", use_container_width=True):

        # ── save to disk ──────────────────────────────────────────────────────
        scans_dir = os.path.join(PROJECT_ROOT, "db", "scans")
        os.makedirs(scans_dir, exist_ok=True)
        ts       = datetime.now().strftime("%Y%m%d_%H%M%S")
        ext      = os.path.splitext(uploaded.name)[1]
        filename = f"fib_{selected_patient_id}_{ts}{ext}"
        filepath = os.path.join(scans_dir, filename)
        uploaded.seek(0)
        img_bytes = uploaded.read()
        with open(filepath, "wb") as f:
            f.write(img_bytes)

        # ── run model ─────────────────────────────────────────────────────────
        prediction = None
        if is_model_available():
            with st.spinner("Running VGG16 fibrosis staging model…"):
                prediction = predict_scan_from_bytes(img_bytes)

        pred_label = prediction["label"]      if prediction and not prediction.get("error") else None
        pred_conf  = prediction["confidence"] if prediction and not prediction.get("error") else None
        pred_desc  = prediction.get("description", "") if prediction else ""
        pred_sev   = prediction.get("severity", "")    if prediction else ""

        # ── persist to database ───────────────────────────────────────────────
        session = get_session()
        try:
            report = Report(
                patient_id=selected_patient_id,
                report_type="SCAN",
                report_date=datetime.combine(scan_date, datetime.min.time()),
                source="upload",
                raw_image_path=filepath,
            )
            session.add(report)
            session.flush()
            scan = ScanAnalysis(
                report_id=report.id,
                scan_image_path=filepath,
                reference_condition=pred_label,
                scan_prediction=pred_label,
                scan_confidence=pred_conf,
            )
            session.add(scan)
            session.commit()
            st.markdown(f"""
            <div class="success-box">
                ✅ Scan saved! &nbsp;|&nbsp;
                <strong>Patient ID:</strong> {selected_patient_id} &nbsp;|&nbsp;
                <strong>File:</strong> {filename}
            </div>""", unsafe_allow_html=True)
        except Exception as e:
            session.rollback()
            st.error(f"Database error: {e}")
        finally:
            session.close()

        # ── results display ───────────────────────────────────────────────────
        if prediction and not prediction.get("error") and pred_label:
            _STAGE_IDX = {"F0": 0, "F1": 1, "F2": 2, "F3": 3, "F4": 4}
            stage_idx  = _STAGE_IDX.get(pred_label, 0)
            css_class  = f"stage-f{stage_idx}"

            bar_segs = "".join(
                f'<div class="fb-seg fb-f{i}{" active" if i <= stage_idx else ""}"></div>'
                for i in range(5)
            )
            stage_labels = "".join(
                f'<span style="flex:1;text-align:center;font-size:0.7rem;'
                f'color:{"#e0e7ff" if i == stage_idx else "#64748b"}">'
                f'F{i}</span>'
                for i in range(5)
            )

            st.markdown(f"""
            <div class="cnn-card {css_class}">
                <div class="cnn-label">{pred_label}</div>
                <div class="cnn-stage">{pred_sev.upper()} FIBROSIS</div>
                <div class="cnn-desc">{pred_desc}</div>
                <div class="cnn-conf">Confidence: {(pred_conf or 0)*100:.1f}%</div>
            </div>
            <br>
            <div style="font-size:0.85rem;color:#94a3b8;margin-bottom:6px;">Fibrosis Progression</div>
            <div class="fibrosis-bar">{bar_segs}</div>
            <div style="display:flex;">{stage_labels}</div>
            """, unsafe_allow_html=True)

            # Probability bars
            if prediction.get("probabilities"):
                st.markdown("<br>**Class Probabilities:**", unsafe_allow_html=True)
                for cls, prob in sorted(prediction["probabilities"].items(), key=lambda x: x[0]):
                    st.progress(prob, text=f"{cls}: {prob*100:.1f}%")

            st.markdown("<br>", unsafe_allow_html=True)
            if pred_label == "F0":
                st.success("✅ **No significant fibrosis.** Liver appears histologically normal. Routine monitoring advised.")
            elif pred_label in ("F1", "F2"):
                st.warning(f"⚠️ **{pred_desc}** — Early-stage fibrosis detected. Lifestyle modifications and follow-up recommended.")
            else:
                st.error(f"🚨 **{pred_desc}** — Advanced fibrosis/cirrhosis. Refer to a hepatologist immediately.")

        elif not is_model_available():
            st.warning("Model file not found. Run `python scripts/train_fibrosis_model.py` first.")
        elif prediction and prediction.get("error"):
            st.warning(f"Prediction failed: {prediction['error']}")

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("---")
    st.caption("BioInsight v0.4.0")
    st.caption("🧫 Fibrosis: VGG16 (F0–F4)")
    st.markdown("---")
    st.markdown("**Patient Data Storage**")
    st.caption("📂 db/bioinsight.db (SQLite)")
    st.caption("📂 db/scans/ (image files)")
    st.markdown("---")
    st.markdown("**Training Script**")
    st.code("python scripts/train_fibrosis_model.py", language="bash")
