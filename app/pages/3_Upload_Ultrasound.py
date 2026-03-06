"""
BioInsight — Upload Ultrasound Scan (Page 3)
============================================
Ultrasound-only pipeline:
  • U-Net lesion segmentation → red overlay + jet heatmap
  • VGG16 classification → Benign / Malignant / Normal + confidence

Auto-detects: only accepts grayscale/low-saturation ultrasound images.
"""

import streamlit as st
import sys, os, io
import numpy as np
from PIL import Image
from datetime import datetime, date

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from core.database import init_db, get_session, Patient, Report, ScanAnalysis
from core.ultrasound_engine import (
    segment_lesion, classify_ultrasound,
    is_unet_available, is_vgg_available,
)

init_db()

st.set_page_config(page_title="Ultrasound Scan — BioInsight", page_icon="🔊", layout="wide")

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
    background: linear-gradient(135deg, #0c1a40, #1e3a6e);
    border: 1px solid #60a5fa; border-radius: 10px;
    padding: 0.75rem 1.25rem; color: #bfdbfe;
    font-size: 0.9rem; margin-bottom: 1rem;
}
.us-card {
    border-radius: 16px; padding: 2rem 2.2rem;
    text-align: center; border: 2px solid; margin-top: 0.5rem;
    animation: fadeIn 0.4s ease;
}
@keyframes fadeIn { from { opacity:0; transform:translateY(8px); } to { opacity:1; transform:none; } }
.us-malignant { background: linear-gradient(145deg, #3b0a0a 0%, #7f1d1d 100%);
    border-color: #ef4444; color: #fca5a5; }
.us-benign    { background: linear-gradient(145deg, #052e16 0%, #065f46 100%);
    border-color: #10b981; color: #a7f3d0; }
.us-normal    { background: linear-gradient(145deg, #0c1a40 0%, #1e3a6e 100%);
    border-color: #60a5fa; color: #bfdbfe; }
.us-main-label { font-size: 2.5rem; font-weight: 800; letter-spacing: 0.04em; }
.us-risk       { font-size: 1rem; font-weight: 600; margin-top: 0.2rem; opacity: 0.85; letter-spacing:0.1em; }
.us-desc       { font-size: 0.88rem; margin-top: 0.6rem; opacity: 0.7; }
.metric-row    { display: flex; gap: 1rem; margin-top: 0.8rem; justify-content: center; }
.metric-pill   { background: rgba(255,255,255,0.08); border-radius: 8px; padding: 0.4rem 1rem; font-size: 0.85rem; }
.advisory-red    { background: linear-gradient(135deg,#450a0a,#7f1d1d); border:1px solid #ef4444;
    border-radius:8px; padding:0.7rem 1.2rem; color:#fca5a5; font-size:0.92rem; font-weight:600;
    margin-top:1rem; text-align:center; }
.advisory-yellow { background: linear-gradient(135deg,#451a03,#78350f); border:1px solid #f59e0b;
    border-radius:8px; padding:0.7rem 1.2rem; color:#fde68a; font-size:0.92rem; font-weight:600;
    margin-top:1rem; text-align:center; }
.advisory-green  { background: linear-gradient(135deg,#052e16,#065f46); border:1px solid #10b981;
    border-radius:8px; padding:0.7rem 1.2rem; color:#a7f3d0; font-size:0.92rem; font-weight:600;
    margin-top:1rem; text-align:center; }
</style>
""", unsafe_allow_html=True)

# ── Header ────────────────────────────────────────────────────────────────────
st.markdown('<div class="section-header">🔊 Ultrasound Liver Scan — Lesion Detection</div>',
            unsafe_allow_html=True)

st.markdown("""
<div class="info-banner">
    <strong>Ultrasound Pipeline:</strong> U-Net segmentation → lesion boundary + attention heatmap &nbsp;|&nbsp;
    VGG16 classification → Benign / Malignant / Normal
</div>
""", unsafe_allow_html=True)

# ── Patient & date ─────────────────────────────────────────────────────────────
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
    patient_options  = {f"{p.name} (ID: {p.id})": p.id for p in patients}
    selected_label   = st.selectbox("Select Patient", list(patient_options.keys()))
    selected_patient_id = patient_options[selected_label]
with col_date:
    scan_date = st.date_input("Scan Date", value=date.today())

st.markdown("---")

# ── Model status ──────────────────────────────────────────────────────────────
c1, c2 = st.columns(2)
c1.metric("U-Net Segmentation", "✅ Ready" if is_unet_available() else "❌ Not trained")
c2.metric("VGG16 Classifier",   "✅ Ready" if is_vgg_available()  else "❌ Not trained")

# ── File uploader ──────────────────────────────────────────────────────────────
uploaded = st.file_uploader(
    "Upload liver **ultrasound** image (JPEG / PNG)",
    type=["jpg", "jpeg", "png"],
)

if not uploaded:
    st.info("Upload a grayscale liver ultrasound image to begin lesion detection analysis.")
    st.stop()

# ── Main layout ───────────────────────────────────────────────────────────────
col_img, col_res = st.columns([1.1, 1], gap="large")

with col_img:
    st.markdown("**Uploaded Scan**")
    st.image(uploaded, use_container_width=True, caption=uploaded.name)

with col_res:
    st.markdown(f"**File:** `{uploaded.name}` &nbsp;|&nbsp; **Size:** `{uploaded.size/1024:.1f} KB`",
                unsafe_allow_html=True)

    if st.button("🔍 Analyse Ultrasound", type="primary", use_container_width=True):

        # ── save to disk ──────────────────────────────────────────────────────
        scans_dir = os.path.join(PROJECT_ROOT, "db", "scans")
        os.makedirs(scans_dir, exist_ok=True)
        ts    = datetime.now().strftime("%Y%m%d_%H%M%S")
        ext   = os.path.splitext(uploaded.name)[1]
        fname = f"us_{selected_patient_id}_{ts}{ext}"
        fpath = os.path.join(scans_dir, fname)
        uploaded.seek(0)
        img_bytes = uploaded.read()
        with open(fpath, "wb") as f:
            f.write(img_bytes)

        # ── segmentation ──────────────────────────────────────────────────────
        seg_result = {"mask": None, "lesion_pct": 0.0, "overlay_img": None,
                      "heatmap_img": None, "threshold_used": 0.05, "error": None}
        if is_unet_available():
            with st.spinner("Segmenting lesion region (U-Net)…"):
                seg_result = segment_lesion(img_bytes)

        # ── classification ────────────────────────────────────────────────────
        clf_result = {"label": None, "confidence": None, "error": None}
        if is_vgg_available():
            with st.spinner("Classifying scan (VGG16)…"):
                clf_result = classify_ultrasound(img_bytes)

        # ── persist to database ───────────────────────────────────────────────
        session = get_session()
        try:
            report = Report(
                patient_id=selected_patient_id,
                report_type="SCAN",
                report_date=datetime.combine(scan_date, datetime.min.time()),
                source="upload",
                raw_image_path=fpath,
            )
            session.add(report)
            session.flush()
            scan = ScanAnalysis(
                report_id=report.id,
                scan_image_path=fpath,
                reference_condition=clf_result.get("label"),
                scan_prediction=clf_result.get("label"),
                scan_confidence=clf_result.get("confidence"),
            )
            session.add(scan)
            session.commit()
            st.markdown(f"""
            <div class="success-box">
                ✅ Scan saved! &nbsp;|&nbsp;
                <strong>Patient:</strong> {selected_patient_id} &nbsp;|&nbsp;
                <strong>File:</strong> {fname}
            </div>""", unsafe_allow_html=True)
        except Exception as e:
            session.rollback()
            st.error(f"Database error: {e}")
        finally:
            session.close()

        # ── classification result card ────────────────────────────────────────
        label      = clf_result.get("label")
        confidence = clf_result.get("confidence")
        risk       = clf_result.get("risk_level", "")
        desc       = clf_result.get("description", "")
        lesion_pct = seg_result.get("lesion_pct", 0.0)

        if label and not clf_result.get("error"):
            css = {"Malignant": "us-malignant", "Benign": "us-benign", "Normal": "us-normal"}.get(label, "us-normal")
            advisory = {
                "Malignant": '<div class="advisory-red">⚠️ Refer to hepatologist immediately</div>',
                "Benign":    '<div class="advisory-yellow">📋 Follow-up scan recommended in 3–6 months</div>',
                "Normal":    '<div class="advisory-green">✅ No lesion detected — routine monitoring advised</div>',
            }.get(label, "")

            overlay_pct_html = (
                f'<div class="metric-pill">📐 Lesion Area: {lesion_pct:.1f}% of scan</div>'
                if seg_result.get("mask") is not None else ""
            )

            st.markdown(f"""
            <div class="us-card {css}">
                <div class="us-main-label">{label.upper()}</div>
                <div class="us-risk">{risk}</div>
                <div class="us-desc">{desc}</div>
                <div class="metric-row">
                    <div class="metric-pill">🎯 Confidence: {(confidence or 0)*100:.1f}%</div>
                    {overlay_pct_html}
                </div>
            </div>
            {advisory}
            """, unsafe_allow_html=True)

            # Probability bars
            if clf_result.get("probabilities"):
                st.markdown("<br>**Class Probabilities:**", unsafe_allow_html=True)
                for cls, prob in sorted(clf_result["probabilities"].items(), key=lambda x: -x[1]):
                    st.progress(prob, text=f"{cls}: {prob*100:.1f}%")
        elif clf_result.get("error"):
            st.warning(f"Classification failed: {clf_result['error']}")

        # ── overlay images (red mask + heatmap) ──────────────────────────────
        overlay_img = seg_result.get("overlay_img")
        heatmap_img = seg_result.get("heatmap_img")
        thr_used    = seg_result.get("threshold_used", 0.05)

        if overlay_img is not None or heatmap_img is not None:
            ov_col1, ov_col2 = col_img.columns(2)
            if overlay_img is not None:
                ov_col1.markdown("**🔴 Lesion Mask**")
                ov_col1.image(overlay_img, use_container_width=True,
                              caption=f"Red = lesion (threshold={thr_used:.2f})")
            if heatmap_img is not None:
                ov_col2.markdown("**🌡️ Attention Map**")
                ov_col2.image(heatmap_img, use_container_width=True,
                              caption="Jet heatmap — warm = high suspicion")
        elif seg_result.get("error"):
            col_img.warning(f"Segmentation: {seg_result['error']}")

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("---")
    st.caption("BioInsight v0.4.0")
    st.caption("🔊 Ultrasound: U-Net + VGG16")
    st.markdown("---")
    st.markdown("**Patient Data Storage**")
    st.caption("📂 db/bioinsight.db (SQLite)")
    st.caption("📂 db/scans/ (image files)")
