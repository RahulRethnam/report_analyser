"""
BioInsight — Therapeutic Insights (Page 8)
TxGemma-powered differential diagnoses and management recommendations
based on patient biomarkers and scan results.
"""

import streamlit as st
import sys, os

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from core.database import init_db, get_session, Patient, Report, Biomarker, ScanAnalysis
from core.tx_engine import get_therapeutic_insights, is_tx_available
from core.ml_engine import predict_risk

init_db()
st.set_page_config(page_title="Therapeutic Insights — BioInsight", page_icon="💊", layout="wide")

# ---------------------------------------------------------------------------
# CSS
# ---------------------------------------------------------------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

.tx-header { font-size: 1.5rem; font-weight: 600; color: #c7d2fe;
             margin-bottom: 0.5rem; }
.urgency-badge { display: inline-block; padding: 0.35rem 1rem;
                 border-radius: 50px; font-weight: 700; font-size: 0.85rem; }
.urgency-routine  { background: rgba(16,185,129,0.2); color: #34d399; border: 1px solid #34d399; }
.urgency-monitor  { background: rgba(99,102,241,0.2); color: #a5b4fc; border: 1px solid #a5b4fc; }
.urgency-urgent   { background: rgba(245,158,11,0.2); color: #fbbf24; border: 1px solid #fbbf24; }
.urgency-critical { background: rgba(239,68,68,0.2);  color: #f87171; border: 1px solid #f87171; }

.dx-card {
    background: linear-gradient(135deg, #1e1b4b, #312e81);
    border: 1px solid rgba(99,102,241,0.3); border-radius: 12px;
    padding: 1.2rem 1.5rem; margin-bottom: 0.75rem;
}
.dx-num  { color: #6366f1; font-weight: 700; font-size: 1rem; margin-right: 0.5rem; }
.dx-text { color: #e0e7ff; font-size: 0.95rem; }

.rec-item { display: flex; gap: 0.75rem; align-items: flex-start;
            background: rgba(15,23,42,0.5); border-radius: 8px;
            padding: 0.75rem 1rem; margin-bottom: 0.5rem; }
.rec-icon { color: #34d399; font-size: 1rem; flex-shrink: 0; }
.rec-text { color: #cbd5e1; font-size: 0.9rem; line-height: 1.5; }

.disclaimer {
    background: rgba(239,68,68,0.06); border: 1px solid rgba(239,68,68,0.2);
    border-radius: 8px; padding: 1rem 1.2rem; color: #f87171;
    font-size: 0.8rem; margin-top: 2rem;
}
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="tx-header">💊 Therapeutic Insights</div>', unsafe_allow_html=True)
st.markdown('<div style="color:#64748b;margin-bottom:1.5rem;">AI-powered differential diagnoses and management recommendations powered by TxGemma / MedGemma</div>', unsafe_allow_html=True)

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

patient_options = {f"{p.name} (ID: {p.id})": p for p in patients}
col_sel, col_rt = st.columns([2, 1])
with col_sel:
    sel_label  = st.selectbox("Select Patient", list(patient_options.keys()))
    patient_obj = patient_options[sel_label]
with col_rt:
    report_type = st.radio("Report Type", ["LFT", "KFT"], horizontal=True)

# ---------------------------------------------------------------------------
# Load latest biomarkers
# ---------------------------------------------------------------------------
session = get_session()
try:
    latest_rpt = (session.query(Report)
                  .filter_by(patient_id=patient_obj.id, report_type=report_type)
                  .order_by(Report.report_date.desc())
                  .first())
    biomarkers = {}
    if latest_rpt:
        bms = session.query(Biomarker).filter_by(report_id=latest_rpt.id).all()
        biomarkers = {b.name: b.value for b in bms}

    # Latest scan
    scan_rpt = (session.query(Report)
                .filter_by(patient_id=patient_obj.id, report_type="SCAN")
                .order_by(Report.report_date.desc()).first())
    scan_obj = None
    if scan_rpt:
        scan_obj = session.query(ScanAnalysis).filter_by(report_id=scan_rpt.id).first()
finally:
    session.close()

scan_result = None
if scan_obj and scan_obj.scan_prediction:
    scan_result = {"label": scan_obj.scan_prediction,
                   "confidence": scan_obj.scan_confidence or 0.0}

if not biomarkers:
    st.warning(f"No {report_type} report found for this patient. Upload a blood report first.")
    st.stop()

# Display current biomarkers summary
with st.expander("Current biomarker values", expanded=False):
    cols = st.columns(4)
    for i, (name, val) in enumerate(biomarkers.items()):
        cols[i % 4].metric(name, f"{val:.2f}")

# ---------------------------------------------------------------------------
# Generate insights
# ---------------------------------------------------------------------------
if not is_tx_available():
    st.warning("Add `GEMINI_API_KEY` or `HUGGINGFACE_TOKEN` to `.env` to enable therapeutic insights.")
    st.stop()

if st.button("Get AI Therapeutic Insights", type="primary", use_container_width=True):
    with st.spinner("TxGemma / MedGemma analysing patient data..."):
        risk = predict_risk(biomarkers, report_type)
        patient_dict = {"name": patient_obj.name,
                        "age": patient_obj.age, "gender": patient_obj.gender}
        result = get_therapeutic_insights(
            patient_dict, biomarkers, report_type,
            risk_result=risk, scan_result=scan_result,
        )

    if result["error"]:
        st.error(f"Error: {result['error']}")
    else:
        st.markdown("---")
        col_u, col_m = st.columns([2, 1])
        with col_u:
            urgency_css = f"urgency-{result['urgency'].lower()}"
            st.markdown(f"""
            <div style="margin-bottom:1.5rem;">
              <div style="color:#94a3b8;font-size:0.8rem;margin-bottom:0.4rem;">URGENCY LEVEL</div>
              <span class="urgency-badge {urgency_css}">{result['urgency']}</span>
            </div>
            """, unsafe_allow_html=True)
        with col_m:
            st.markdown(f"<div style='color:#64748b;font-size:0.8rem;'>Model: {result.get('model_used','AI')}</div>",
                        unsafe_allow_html=True)

        # Diagnoses
        if result["diagnoses"]:
            st.markdown("### Differential Diagnoses")
            for i, dx in enumerate(result["diagnoses"], 1):
                st.markdown(f"""
                <div class="dx-card">
                  <span class="dx-num">#{i}</span>
                  <span class="dx-text">{dx}</span>
                </div>
                """, unsafe_allow_html=True)

        # Recommendations
        if result["recommendations"]:
            st.markdown("### Management Recommendations")
            recs_html = ""
            for rec in result["recommendations"]:
                recs_html += f'<div class="rec-item"><span class="rec-icon">✓</span><span class="rec-text">{rec}</span></div>'
            st.markdown(recs_html, unsafe_allow_html=True)

        # Raw response expander
        with st.expander("View full AI response"):
            st.text(result["raw_response"])

        st.markdown("""
        <div class="disclaimer">
          ⚕️ <strong>Disclaimer:</strong> These insights are generated by an AI model for
          clinical decision support only. They do not constitute a medical diagnosis or
          prescription. Always consult a qualified physician.
        </div>
        """, unsafe_allow_html=True)

with st.sidebar:
    st.markdown("---")
    st.caption("BioInsight v0.3.0 — Therapeutic Insights")
