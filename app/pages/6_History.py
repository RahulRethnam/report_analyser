"""
BioInsight — History Page
View all past reports, predictions, and scan uploads for a patient.
"""

import streamlit as st
import sys, os
from datetime import datetime

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from core.database import init_db, get_session, Patient, Report, Biomarker, ScanAnalysis
from core.trend_engine import REFERENCE_RANGES, check_status

init_db()

st.set_page_config(page_title="History — BioInsight", page_icon="🕐", layout="wide")

# ---------------------------------------------------------------------------
# CSS
# ---------------------------------------------------------------------------
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

    .section-header {
        font-size: 1.5rem; font-weight: 600; color: #c7d2fe;
        margin-bottom: 1rem; padding-bottom: 0.5rem;
        border-bottom: 2px solid rgba(99, 102, 241, 0.3);
    }
    .timeline-item {
        background: linear-gradient(135deg, #1e1b4b, #312e81);
        border-left: 4px solid #6366f1;
        border-radius: 0 12px 12px 0;
        padding: 1.25rem 1.5rem;
        margin-bottom: 1rem;
        position: relative;
    }
    .timeline-date {
        font-size: 0.85rem;
        color: #a5b4fc;
        font-weight: 600;
    }
    .timeline-type {
        display: inline-block;
        padding: 0.15rem 0.6rem;
        border-radius: 6px;
        font-size: 0.75rem;
        font-weight: 600;
        margin-left: 0.5rem;
    }
    .type-lft {
        background: rgba(99, 102, 241, 0.2);
        color: #a5b4fc;
    }
    .type-kft {
        background: rgba(16, 185, 129, 0.2);
        color: #6ee7b7;
    }
    .type-scan {
        background: rgba(245, 158, 11, 0.2);
        color: #fcd34d;
    }
    .bm-list {
        margin-top: 0.75rem;
        display: flex;
        flex-wrap: wrap;
        gap: 0.5rem;
    }
    .bm-chip {
        display: inline-block;
        padding: 0.25rem 0.75rem;
        border-radius: 8px;
        font-size: 0.8rem;
        font-weight: 500;
    }
    .chip-normal {
        background: rgba(16, 185, 129, 0.15);
        color: #6ee7b7;
        border: 1px solid rgba(16, 185, 129, 0.3);
    }
    .chip-high {
        background: rgba(239, 68, 68, 0.15);
        color: #fca5a5;
        border: 1px solid rgba(239, 68, 68, 0.3);
    }
    .chip-low {
        background: rgba(245, 158, 11, 0.15);
        color: #fcd34d;
        border: 1px solid rgba(245, 158, 11, 0.3);
    }
    .source-tag {
        font-size: 0.75rem;
        color: #64748b;
        margin-top: 0.5rem;
    }
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Patient selection
# ---------------------------------------------------------------------------
st.markdown('<div class="section-header">Patient History</div>', unsafe_allow_html=True)

session = get_session()
try:
    patients = session.query(Patient).order_by(Patient.name).all()
finally:
    session.close()

if not patients:
    st.warning("No patients registered yet.")
    st.stop()

patient_options = {f"{p.name} (ID: {p.id})": p.id for p in patients}
selected_label = st.selectbox("Select Patient", list(patient_options.keys()))
selected_patient_id = patient_options[selected_label]

# Filter by type
type_filter = st.multiselect("Filter by report type", ["LFT", "KFT", "SCAN"], default=["LFT", "KFT", "SCAN"])

# ---------------------------------------------------------------------------
# Timeline
# ---------------------------------------------------------------------------
session = get_session()
try:
    query = (
        session.query(Report)
        .filter_by(patient_id=selected_patient_id)
    )
    if type_filter:
        query = query.filter(Report.report_type.in_(type_filter))
    reports = query.order_by(Report.report_date.desc()).all()

    if not reports:
        st.info("No reports found for this patient.")
    else:
        st.markdown(f"**{len(reports)} report{'s' if len(reports) != 1 else ''}** found")
        st.markdown("<br>", unsafe_allow_html=True)

        for r in reports:
            date_str = r.report_date.strftime("%d %B %Y") if r.report_date else "Unknown"
            type_class = f"type-{r.report_type.lower()}"

            # Get biomarkers for this report
            bms = session.query(Biomarker).filter_by(report_id=r.id).all()

            # Build biomarker chips
            chips_html = ""
            if bms:
                chips_html = '<div class="bm-list">'
                for bm in bms:
                    status = check_status(bm.name, bm.value)
                    chip_class = f"chip-{status.lower()}"
                    chips_html += f'<span class="bm-chip {chip_class}">{bm.name}: {bm.value}</span>'
                chips_html += '</div>'

            # Check for scan image
            scan_html = ""
            if r.report_type == "SCAN":
                scans = session.query(ScanAnalysis).filter_by(report_id=r.id).all()
                if scans:
                    scan_html = '<div style="font-size:0.85rem;color:#94a3b8;margin-top:0.5rem;">Scan image stored</div>'
                    if scans[0].llm_response:
                        scan_html += f'<div style="font-size:0.85rem;color:#c7d2fe;margin-top:0.5rem;">{scans[0].llm_response[:200]}...</div>'

            st.markdown(f"""
            <div class="timeline-item">
                <span class="timeline-date">{date_str}</span>
                <span class="timeline-type {type_class}">{r.report_type}</span>
                {chips_html}
                {scan_html}
                <div class="source-tag">Source: {r.source} &nbsp;|&nbsp; Report ID: {r.id}</div>
            </div>
            """, unsafe_allow_html=True)

            # Show scan image inline if available
            if r.report_type == "SCAN" and r.raw_image_path and os.path.exists(r.raw_image_path):
                with st.expander("View Scan Image"):
                    st.image(r.raw_image_path, use_container_width=True)

finally:
    session.close()

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("---")
    st.caption("BioInsight v0.1.0")
