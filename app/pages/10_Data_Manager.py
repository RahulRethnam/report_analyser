"""
BioInsight — Data Manager (Page 10)
=====================================
Full CRUD interface:
  • Edit patient details (name, age, gender) via editable table
  • Delete patients (cascades to all linked reports + biomarkers)
  • View all reports per patient
  • Edit individual biomarker values
  • Delete individual reports
"""

import streamlit as st
import sys, os, json
from datetime import datetime

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from core.database import init_db, get_session, Patient, Report, Biomarker, ScanAnalysis
from core.trend_engine import REFERENCE_RANGES, check_status
import pandas as pd

init_db()

st.set_page_config(page_title="Data Manager — BioInsight", page_icon="🗃️", layout="wide")

# ── CSS ──────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

.section-header {
    font-size: 1.5rem; font-weight: 600; color: #c7d2fe;
    margin-bottom: 0.5rem; padding-bottom: 0.5rem;
    border-bottom: 2px solid rgba(99, 102, 241, 0.3);
}
.sub-header {
    font-size: 1.1rem; font-weight: 600; color: #a5b4fc;
    margin: 1.2rem 0 0.5rem;
}
.danger-zone {
    background: rgba(127,29,29,0.2); border: 1px solid rgba(239,68,68,0.35);
    border-radius: 10px; padding: 0.9rem 1.2rem; margin-top: 0.5rem;
}
.save-zone {
    background: rgba(6,78,59,0.2); border: 1px solid rgba(16,185,129,0.35);
    border-radius: 10px; padding: 0.9rem 1.2rem; margin-top: 0.5rem;
}
.report-card {
    background: linear-gradient(135deg, #1e1b4b, #312e81);
    border: 1px solid rgba(99,102,241,0.25); border-radius: 10px;
    padding: 0.9rem 1.2rem; margin-bottom: 0.6rem;
}
.tag {
    display:inline-block; padding: 0.1rem 0.6rem; border-radius: 6px;
    font-size: 0.75rem; font-weight: 600; margin-right: 0.4rem;
}
.tag-lft  { background:rgba(99,102,241,0.2); color:#a5b4fc; }
.tag-kft  { background:rgba(16,185,129,0.2); color:#6ee7b7; }
.tag-scan { background:rgba(245,158,11,0.2); color:#fcd34d; }
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="section-header">🗃️ Data Manager — Edit · View · Delete</div>',
            unsafe_allow_html=True)
st.caption("All changes are saved immediately to the database.")
st.markdown("---")

# ── Tabs ──────────────────────────────────────────────────────────────────────
tab_patients, tab_reports, tab_biomarkers = st.tabs([
    "👤 Patients",
    "📋 Reports",
    "🔬 Biomarkers",
])


# =============================================================================
# TAB 1 — PATIENTS
# =============================================================================
with tab_patients:
    st.markdown('<div class="sub-header">All Registered Patients</div>', unsafe_allow_html=True)

    session = get_session()
    try:
        patients = session.query(Patient).order_by(Patient.id).all()
    finally:
        session.close()

    if not patients:
        st.info("No patients registered yet. Go to **Patient Profile** to add one.")
    else:
        # Build dataframe for editable table
        df_patients = pd.DataFrame([
            {
                "ID":          p.id,
                "Name":        p.name,
                "Age":         p.age,
                "Gender":      p.gender,
                "Registered":  p.created_at.strftime("%d %b %Y") if p.created_at else "—",
            }
            for p in patients
        ])

        st.markdown("**Edit name, age, or gender directly in the table below, then click Save:**")
        edited_df = st.data_editor(
            df_patients,
            use_container_width=True,
            hide_index=True,
            disabled=["ID", "Registered"],
            column_config={
                "Gender": st.column_config.SelectboxColumn(
                    "Gender", options=["Male", "Female", "Other"], required=True
                ),
                "Age": st.column_config.NumberColumn("Age", min_value=0, max_value=120, step=1),
            },
            key="patient_editor",
        )

        col_save, col_gap = st.columns([1, 3])
        with col_save:
            if st.button("💾 Save Patient Changes", type="primary", use_container_width=True):
                session = get_session()
                updated = 0
                try:
                    for _, row in edited_df.iterrows():
                        p = session.query(Patient).filter_by(id=int(row["ID"])).first()
                        if p:
                            p.name   = str(row["Name"]).strip()
                            p.age    = int(row["Age"])
                            p.gender = str(row["Gender"])
                            updated += 1
                    session.commit()
                    st.success(f"✅ {updated} patient record(s) updated.")
                except Exception as e:
                    session.rollback()
                    st.error(f"Error saving: {e}")
                finally:
                    session.close()

        # ── Delete a patient ──────────────────────────────────────────────────
        st.markdown("---")
        st.markdown('<div class="sub-header">🗑️ Delete a Patient</div>', unsafe_allow_html=True)
        st.warning("⚠️ Deleting a patient **permanently removes** all their reports, biomarkers, and scan analyses.")

        patient_opts = {f"{p.name} (ID: {p.id})": p.id for p in patients}
        del_label    = st.selectbox("Select patient to delete", list(patient_opts.keys()), key="del_patient")
        del_id       = patient_opts[del_label]

        confirm_del = st.checkbox(f"I confirm I want to permanently delete **{del_label}** and all their data", key="confirm_del_patient")

        if st.button("🗑️ Delete Patient", type="primary", disabled=not confirm_del, key="btn_del_patient"):
            session = get_session()
            try:
                p = session.query(Patient).filter_by(id=del_id).first()
                if p:
                    session.delete(p)
                    session.commit()
                    st.success(f"✅ Patient '{p.name}' and all linked data deleted.")
                    st.rerun()
            except Exception as e:
                session.rollback()
                st.error(f"Delete failed: {e}")
            finally:
                session.close()


# =============================================================================
# TAB 2 — REPORTS
# =============================================================================
with tab_reports:
    st.markdown('<div class="sub-header">Reports per Patient</div>', unsafe_allow_html=True)

    session = get_session()
    try:
        patients = session.query(Patient).order_by(Patient.name).all()
    finally:
        session.close()

    if not patients:
        st.info("No patients registered.")
    else:
        patient_opts = {f"{p.name} (ID: {p.id})": p.id for p in patients}
        sel_label    = st.selectbox("Select Patient", list(patient_opts.keys()), key="rpt_patient")
        sel_id       = patient_opts[sel_label]

        session = get_session()
        try:
            reports = (
                session.query(Report)
                .filter_by(patient_id=sel_id)
                .order_by(Report.report_date.desc())
                .all()
            )
            report_list = [
                {
                    "id":          r.id,
                    "type":        r.report_type,
                    "date":        r.report_date.strftime("%d %b %Y") if r.report_date else "—",
                    "source":      r.source,
                }
                for r in reports
            ]
        finally:
            session.close()

        if not report_list:
            st.info("No reports found for this patient.")
        else:
            st.markdown(f"**{len(report_list)} report(s) for {sel_label}:**")

            for rpt in report_list:
                tag_cls = {"LFT": "tag-lft", "KFT": "tag-kft", "SCAN": "tag-scan"}.get(rpt["type"], "tag-lft")
                with st.container():
                    c1, c2 = st.columns([5, 1])
                    with c1:
                        st.markdown(f"""
                        <div class="report-card">
                            <span class="tag {tag_cls}">{rpt['type']}</span>
                            <strong style="color:#e0e7ff;">{rpt['date']}</strong>
                            <span style="color:#64748b;font-size:0.8rem;margin-left:1rem;">
                                Source: {rpt['source']} &nbsp;|&nbsp; Report ID: {rpt['id']}
                            </span>
                        </div>
                        """, unsafe_allow_html=True)
                    with c2:
                        if st.button("🗑️ Delete", key=f"del_rpt_{rpt['id']}", use_container_width=True):
                            session = get_session()
                            try:
                                r = session.query(Report).filter_by(id=rpt["id"]).first()
                                if r:
                                    session.delete(r)
                                    session.commit()
                                    st.success(f"Report ID {rpt['id']} deleted.")
                                    st.rerun()
                            except Exception as e:
                                session.rollback()
                                st.error(f"Error: {e}")
                            finally:
                                session.close()


# =============================================================================
# TAB 3 — BIOMARKERS
# =============================================================================
with tab_biomarkers:
    st.markdown('<div class="sub-header">Edit Biomarker Values</div>', unsafe_allow_html=True)
    st.caption("Select a patient and report, then edit values directly in the table.")

    session = get_session()
    try:
        patients = session.query(Patient).order_by(Patient.name).all()
    finally:
        session.close()

    if not patients:
        st.info("No patients registered.")
    else:
        patient_opts = {f"{p.name} (ID: {p.id})": p.id for p in patients}
        sel_label    = st.selectbox("Select Patient", list(patient_opts.keys()), key="bm_patient")
        sel_id       = patient_opts[sel_label]

        # Load reports for this patient (LFT + KFT only)
        session = get_session()
        try:
            rpts = (
                session.query(Report)
                .filter_by(patient_id=sel_id)
                .filter(Report.report_type.in_(["LFT", "KFT"]))
                .order_by(Report.report_date.desc())
                .all()
            )
            rpt_opts = {
                f"{r.report_type} — {r.report_date.strftime('%d %b %Y') if r.report_date else '?'} (ID:{r.id})": r.id
                for r in rpts
            }
        finally:
            session.close()

        if not rpt_opts:
            st.info("No LFT/KFT reports found for this patient.")
        else:
            sel_rpt_label = st.selectbox("Select Report", list(rpt_opts.keys()), key="bm_report")
            sel_rpt_id    = rpt_opts[sel_rpt_label]

            # Load biomarkers
            session = get_session()
            try:
                bms = session.query(Biomarker).filter_by(report_id=sel_rpt_id).all()
                bm_data = [
                    {
                        "ID":     bm.id,
                        "Name":   bm.name,
                        "Value":  bm.value,
                        "Unit":   REFERENCE_RANGES.get(bm.name, {}).get("unit", ""),
                        "Ref Min": REFERENCE_RANGES.get(bm.name, {}).get("min", "—"),
                        "Ref Max": REFERENCE_RANGES.get(bm.name, {}).get("max", "—"),
                        "Status": check_status(bm.name, bm.value),
                    }
                    for bm in bms
                ]
            finally:
                session.close()

            if not bm_data:
                st.info("No biomarkers found for this report.")
            else:
                df_bm = pd.DataFrame(bm_data)

                edited_bm = st.data_editor(
                    df_bm,
                    use_container_width=True,
                    hide_index=True,
                    disabled=["ID", "Name", "Unit", "Ref Min", "Ref Max", "Status"],
                    column_config={
                        "Value": st.column_config.NumberColumn(
                            "Value", min_value=0.0, max_value=9999.0,
                            step=0.01, format="%.2f"
                        ),
                    },
                    key="bm_editor",
                )

                if st.button("💾 Save Biomarker Values", type="primary", key="save_bm"):
                    session = get_session()
                    updated = 0
                    try:
                        for _, row in edited_bm.iterrows():
                            bm = session.query(Biomarker).filter_by(id=int(row["ID"])).first()
                            if bm:
                                bm.value = float(row["Value"])
                                updated += 1
                        session.commit()
                        st.success(f"✅ {updated} biomarker value(s) updated.")
                    except Exception as e:
                        session.rollback()
                        st.error(f"Error: {e}")
                    finally:
                        session.close()

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("---")
    st.caption("BioInsight v0.4.0")
    st.caption("🗃️ Data Manager")
    st.markdown("---")
    st.markdown("**Database**")
    st.caption("📂 db/bioinsight.db")
    st.caption("Tables: patients, reports, biomarkers, scan_analyses")
