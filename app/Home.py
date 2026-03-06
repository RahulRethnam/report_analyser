"""
BioInsight — Home Page
Landing page with project overview and patient quick-access.
"""

import streamlit as st
import sys, os

# --- Path Setup ---
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from core.database import init_db, get_session, Patient

# Initialize database on first run
init_db()

# ---------------------------------------------------------------------------
# Page Config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="BioInsight",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Custom CSS
# ---------------------------------------------------------------------------
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    /* Global */
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    /* Hero Section */
    .hero-container {
        background: linear-gradient(135deg, #0f0c29 0%, #302b63 50%, #24243e 100%);
        border-radius: 16px;
        padding: 3rem 2.5rem;
        margin-bottom: 2rem;
        color: white;
        position: relative;
        overflow: hidden;
    }
    .hero-container::before {
        content: '';
        position: absolute;
        top: -50%;
        right: -20%;
        width: 400px;
        height: 400px;
        background: radial-gradient(circle, rgba(99, 102, 241, 0.3) 0%, transparent 70%);
        border-radius: 50%;
    }
    .hero-title {
        font-size: 2.8rem;
        font-weight: 700;
        margin: 0;
        background: linear-gradient(90deg, #a5b4fc, #818cf8, #6366f1);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .hero-tagline {
        font-size: 1.15rem;
        color: #c7d2fe;
        margin-top: 0.5rem;
        font-weight: 300;
    }

    /* Stat Cards */
    .stat-card {
        background: linear-gradient(135deg, #1e1b4b, #312e81);
        border: 1px solid rgba(99, 102, 241, 0.3);
        border-radius: 12px;
        padding: 1.5rem;
        text-align: center;
        transition: transform 0.2s ease, box-shadow 0.2s ease;
    }
    .stat-card:hover {
        transform: translateY(-4px);
        box-shadow: 0 8px 25px rgba(99, 102, 241, 0.25);
    }
    .stat-number {
        font-size: 2.5rem;
        font-weight: 700;
        color: #a5b4fc;
    }
    .stat-label {
        font-size: 0.9rem;
        color: #94a3b8;
        margin-top: 0.25rem;
    }

    /* Patient List */
    .patient-row {
        background: rgba(30, 27, 75, 0.5);
        border: 1px solid rgba(99, 102, 241, 0.15);
        border-radius: 10px;
        padding: 1rem 1.5rem;
        margin-bottom: 0.75rem;
        display: flex;
        justify-content: space-between;
        align-items: center;
        transition: border-color 0.2s ease;
    }
    .patient-row:hover {
        border-color: rgba(99, 102, 241, 0.5);
    }
    .patient-name {
        font-size: 1.1rem;
        font-weight: 600;
        color: #e0e7ff;
    }
    .patient-meta {
        font-size: 0.85rem;
        color: #94a3b8;
    }

    /* Module Cards */
    .module-card {
        background: linear-gradient(135deg, #1e1b4b, #312e81);
        border: 1px solid rgba(99, 102, 241, 0.2);
        border-radius: 12px;
        padding: 1.5rem;
        height: 100%;
    }
    .module-icon {
        font-size: 1.8rem;
        margin-bottom: 0.5rem;
    }
    .module-title {
        font-size: 1rem;
        font-weight: 600;
        color: #c7d2fe;
        margin-bottom: 0.4rem;
    }
    .module-desc {
        font-size: 0.85rem;
        color: #94a3b8;
        line-height: 1.5;
    }
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Hero Section
# ---------------------------------------------------------------------------
st.markdown("""
<div class="hero-container">
    <p class="hero-title">BioInsight</p>
    <p class="hero-tagline">Longitudinal Medical Intelligence for Liver & Kidney Health</p>
</div>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Stats Row
# ---------------------------------------------------------------------------
session = get_session()
try:
    patient_count = session.query(Patient).count()
    from core.database import Report, Biomarker
    report_count = session.query(Report).count()
    biomarker_count = session.query(Biomarker).count()
finally:
    session.close()

cols = st.columns(3)
stats = [
    (patient_count, "Patients"),
    (report_count, "Reports"),
    (biomarker_count, "Biomarkers Tracked"),
]
for col, (num, label) in zip(cols, stats):
    with col:
        st.markdown(f"""
        <div class="stat-card">
            <div class="stat-number">{num}</div>
            <div class="stat-label">{label}</div>
        </div>
        """, unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Architecture Modules
# ---------------------------------------------------------------------------
st.markdown("### System Modules")
row1 = st.columns(4)
row2 = st.columns(4)
modules = [
    ("📷", "MedGemma OCR",    "Extract LFT/KFT values from report images using MedGemma multimodal"),
    ("🔬", "Scan CNN",         "MobileNetV2 liver ultrasound classifier: Normal / Benign / Malignant"),
    ("🧬", "MedSigLIP",       "Medical image embeddings + zero-shot scan classification"),
    ("🎙️", "MedASR Voice",    "Whisper-powered voice dictation for biomarker entry"),
    ("🧠", "XGBoost Risk",    "Liver & kidney risk scoring with SHAP explainability"),
    ("💬", "MedGemma LLM",    "Patient summary narration & scan interpretation"),
    ("💊", "TxGemma",         "Therapeutic insights, differential diagnoses & management"),
    ("📊", "AI Report",       "Illustrated report with anatomical SVG + trend charts"),
]
for i, (icon, title, desc) in enumerate(modules):
    cols = row1 if i < 4 else row2
    with cols[i % 4]:
        st.markdown(f"""
        <div class="module-card">
            <div class="module-icon">{icon}</div>
            <div class="module-title">{title}</div>
            <div class="module-desc">{desc}</div>
        </div>
        """, unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Recent Patients
# ---------------------------------------------------------------------------
st.markdown("### Recent Patients")

session = get_session()
try:
    patients = session.query(Patient).order_by(Patient.created_at.desc()).limit(10).all()
    if not patients:
        st.info("No patients registered yet. Go to **Patient Profile** to create one.")
    else:
        for p in patients:
            report_cnt = session.query(Report).filter_by(patient_id=p.id).count()
            st.markdown(f"""
            <div class="patient-row">
                <div>
                    <span class="patient-name">{p.name}</span>
                    <span class="patient-meta"> — {p.age}y / {p.gender} — ID: {p.id}</span>
                </div>
                <div class="patient-meta">{report_cnt} report{'s' if report_cnt != 1 else ''}</div>
            </div>
            """, unsafe_allow_html=True)
finally:
    session.close()

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("---")
    st.caption("BioInsight v0.3.0")
    st.caption("Streamlit + SQLAlchemy + TensorFlow + MedGemma + TxGemma")
