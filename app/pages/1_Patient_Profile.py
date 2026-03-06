"""
BioInsight — Patient Profile Page
Create and manage patient profiles.
"""

import streamlit as st
import sys, os
from datetime import datetime, timezone

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from core.database import init_db, get_session, Patient, Report

init_db()

st.set_page_config(page_title="Patient Profile — BioInsight", page_icon="👤", layout="wide")

# ---------------------------------------------------------------------------
# CSS
# ---------------------------------------------------------------------------
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

    .section-header {
        font-size: 1.5rem;
        font-weight: 600;
        color: #c7d2fe;
        margin-bottom: 1rem;
        padding-bottom: 0.5rem;
        border-bottom: 2px solid rgba(99, 102, 241, 0.3);
    }
    .success-box {
        background: linear-gradient(135deg, #064e3b, #065f46);
        border: 1px solid #10b981;
        border-radius: 10px;
        padding: 1rem 1.5rem;
        color: #a7f3d0;
        margin: 1rem 0;
    }
    .patient-card {
        background: linear-gradient(135deg, #1e1b4b, #312e81);
        border: 1px solid rgba(99, 102, 241, 0.25);
        border-radius: 12px;
        padding: 1.25rem 1.5rem;
        margin-bottom: 0.75rem;
    }
    .patient-card-name {
        font-size: 1.15rem;
        font-weight: 600;
        color: #e0e7ff;
    }
    .patient-card-info {
        font-size: 0.9rem;
        color: #94a3b8;
        margin-top: 0.25rem;
    }
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Create Patient
# ---------------------------------------------------------------------------
st.markdown('<div class="section-header">Create New Patient</div>', unsafe_allow_html=True)

with st.form("create_patient", clear_on_submit=True):
    col1, col2, col3 = st.columns([3, 1, 1])
    with col1:
        name = st.text_input("Full Name", placeholder="e.g. Rahul Sharma")
    with col2:
        age = st.number_input("Age", min_value=1, max_value=120, value=30, step=1)
    with col3:
        gender = st.selectbox("Gender", ["Male", "Female", "Other"])

    submitted = st.form_submit_button("Register Patient", use_container_width=True)
    if submitted:
        if not name.strip():
            st.error("Please enter the patient's name.")
        else:
            session = get_session()
            try:
                patient = Patient(
                    name=name.strip(),
                    age=age,
                    gender=gender,
                )
                session.add(patient)
                session.commit()
                session.refresh(patient)
                st.markdown(f"""
                <div class="success-box">
                    Patient registered successfully!<br>
                    <strong>{patient.name}</strong> — ID: <strong>{patient.id}</strong>
                </div>
                """, unsafe_allow_html=True)
            except Exception as e:
                session.rollback()
                st.error(f"Error: {e}")
            finally:
                session.close()

st.markdown("<br>", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Patient Directory
# ---------------------------------------------------------------------------
st.markdown('<div class="section-header">Patient Directory</div>', unsafe_allow_html=True)

search = st.text_input("Search by name or ID", placeholder="Type to filter...")

session = get_session()
try:
    query = session.query(Patient).order_by(Patient.created_at.desc())
    if search.strip():
        if search.strip().isdigit():
            query = query.filter(Patient.id == int(search.strip()))
        else:
            query = query.filter(Patient.name.ilike(f"%{search.strip()}%"))
    patients = query.all()

    if not patients:
        st.info("No patients found.")
    else:
        for p in patients:
            report_count = session.query(Report).filter_by(patient_id=p.id).count()
            created = p.created_at.strftime("%d %b %Y") if p.created_at else "N/A"
            st.markdown(f"""
            <div class="patient-card">
                <div class="patient-card-name">{p.name}</div>
                <div class="patient-card-info">
                    ID: {p.id} &nbsp;|&nbsp; {p.age}y / {p.gender} &nbsp;|&nbsp;
                    {report_count} report{'s' if report_count != 1 else ''}  &nbsp;|&nbsp;
                    Registered: {created}
                </div>
            </div>
            """, unsafe_allow_html=True)
finally:
    session.close()

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("---")
    st.caption("BioInsight v0.1.0")
