"""
BioInsight — Upload Report Page
Manual entry + OCR extraction of LFT/KFT biomarkers.
"""

import streamlit as st
import sys, os
from datetime import datetime, date, timezone

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from core.database import init_db, get_session, Patient, Report, Biomarker
from core.trend_engine import REFERENCE_RANGES
from core.ocr_engine import extract_biomarkers_from_image, is_ocr_available

init_db()

st.set_page_config(page_title="Upload Report — BioInsight", page_icon="📄", layout="wide")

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
    .info-banner {
        background: linear-gradient(135deg, #1e1b4b, #312e81);
        border: 1px solid rgba(99, 102, 241, 0.3);
        border-radius: 10px; padding: 1rem 1.5rem;
        color: #c7d2fe; margin-bottom: 1.5rem;
        font-size: 0.9rem;
    }
    .success-box {
        background: linear-gradient(135deg, #064e3b, #065f46);
        border: 1px solid #10b981; border-radius: 10px;
        padding: 1rem 1.5rem; color: #a7f3d0; margin: 1rem 0;
    }
    .ref-hint {
        font-size: 0.75rem; color: #64748b; margin-top: -0.5rem;
    }
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Biomarker Definitions
# ---------------------------------------------------------------------------
LFT_PARAMS = [
    "Total Bilirubin", "Direct Bilirubin", "Total Protein",
    "Albumin", "A:G Ratio", "SGPT (ALT)", "SGOT (AST)",
    "Alkaline Phosphatase",
]

KFT_PARAMS = [
    "Creatinine", "Blood Urea", "Uric Acid",
    "Sodium", "Potassium",
]

# ---------------------------------------------------------------------------
# Patient Selection
# ---------------------------------------------------------------------------
st.markdown('<div class="section-header">Upload Blood Report</div>', unsafe_allow_html=True)

session = get_session()
try:
    patients = session.query(Patient).order_by(Patient.name).all()
finally:
    session.close()

if not patients:
    st.warning("No patients registered. Please create a patient first in **Patient Profile**.")
    st.stop()

patient_options = {f"{p.name} (ID: {p.id})": p.id for p in patients}
selected_label = st.selectbox("Select Patient", list(patient_options.keys()))
selected_patient_id = patient_options[selected_label]

# ---------------------------------------------------------------------------
# Report Metadata
# ---------------------------------------------------------------------------
col1, col2 = st.columns(2)
with col1:
    report_type = st.radio("Report Type", ["LFT", "KFT"], horizontal=True)
with col2:
    report_date = st.date_input("Report Date", value=date.today())

st.markdown("<br>", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Input Method
# ---------------------------------------------------------------------------
tab_manual, tab_ocr = st.tabs(["Manual Entry", "OCR Upload (Coming Soon)"])

with tab_manual:
    st.markdown("""
    <div class="info-banner">
        Enter the biomarker values exactly as printed on the report.
        Reference ranges are shown below each field.
    </div>
    """, unsafe_allow_html=True)

    params = LFT_PARAMS if report_type == "LFT" else KFT_PARAMS

    # Build form
    with st.form("manual_entry", clear_on_submit=False):
        values = {}
        cols_per_row = 4
        for i in range(0, len(params), cols_per_row):
            row_params = params[i:i + cols_per_row]
            cols = st.columns(cols_per_row)
            for j, param in enumerate(row_params):
                ref = REFERENCE_RANGES.get(param, {})
                ref_str = f"Ref: {ref.get('min', '?')} – {ref.get('max', '?')} {ref.get('unit', '')}"
                with cols[j]:
                    val = st.number_input(
                        param,
                        min_value=0.0,
                        max_value=9999.0,
                        value=0.0,
                        step=0.1,
                        format="%.2f",
                        key=f"manual_{param}",
                    )
                    st.markdown(f'<div class="ref-hint">{ref_str}</div>', unsafe_allow_html=True)
                    values[param] = val

        st.markdown("<br>", unsafe_allow_html=True)
        submit = st.form_submit_button("Save Report", use_container_width=True, type="primary")

        if submit:
            # Validation — at least one non-zero value
            non_zero = {k: v for k, v in values.items() if v > 0}
            if not non_zero:
                st.error("Please enter at least one biomarker value.")
            else:
                session = get_session()
                try:
                    report = Report(
                        patient_id=selected_patient_id,
                        report_type=report_type,
                        report_date=datetime.combine(report_date, datetime.min.time()),
                        source="manual",
                    )
                    session.add(report)
                    session.flush()  # get report.id

                    for param_name, val in non_zero.items():
                        ref = REFERENCE_RANGES.get(param_name, {})
                        bm = Biomarker(
                            report_id=report.id,
                            name=param_name,
                            value=val,
                            unit=ref.get("unit", ""),
                            ref_min=ref.get("min"),
                            ref_max=ref.get("max"),
                        )
                        session.add(bm)

                    session.commit()
                    st.markdown(f"""
                    <div class="success-box">
                        Report saved successfully!<br>
                        <strong>{report_type}</strong> report for patient ID {selected_patient_id}
                        — {len(non_zero)} biomarker{'s' if len(non_zero) != 1 else ''} recorded.
                    </div>
                    """, unsafe_allow_html=True)
                except Exception as e:
                    session.rollback()
                    st.error(f"Error saving report: {e}")
                finally:
                    session.close()

with tab_ocr:
    if not is_ocr_available():
        st.warning(
            "OCR requires an API key. Set `GEMINI_API_KEY` or `HUGGINGFACE_TOKEN` in your `.env` file."
        )
    else:
        st.markdown("""
        <div class="info-banner">
            Upload a blood report image and AI (MedGemma / Gemini) will extract the values automatically.
            Review and edit the extracted values before saving.
        </div>
        """, unsafe_allow_html=True)

    uploaded_report_img = st.file_uploader(
        "Upload blood report image (JPG/PNG/PDF)",
        type=["jpg", "jpeg", "png"],
    )

    if uploaded_report_img and is_ocr_available():
        if st.button("Extract Values with AI", type="primary"):
            with st.spinner("Running AI extraction (MedGemma)..."):
                img_bytes = uploaded_report_img.read()
                ocr_result = extract_biomarkers_from_image(
                    img_bytes, report_type=report_type
                )
            if ocr_result["error"]:
                st.error(f"Extraction failed: {ocr_result['error']}")
            else:
                st.session_state["ocr_values"] = ocr_result["values"]
                st.session_state["ocr_raw"]    = ocr_result["raw_text"]
                st.success(
                    f"Extracted {len(ocr_result['values'])} value(s) using {ocr_result['model_used']}"
                )

    if "ocr_values" in st.session_state and st.session_state["ocr_values"]:
        st.markdown("**Review extracted values (edit if needed):**")
        params = LFT_PARAMS if report_type == "LFT" else KFT_PARAMS
        with st.form("ocr_entry", clear_on_submit=False):
            ocr_vals = {}
            cols_per_row = 4
            for i in range(0, len(params), cols_per_row):
                row_params = params[i:i + cols_per_row]
                cols = st.columns(cols_per_row)
                for j, param in enumerate(row_params):
                    ref = REFERENCE_RANGES.get(param, {})
                    ref_str = f"Ref: {ref.get('min','?')} - {ref.get('max','?')} {ref.get('unit','')}"
                    with cols[j]:
                        default = float(st.session_state["ocr_values"].get(param, 0.0))
                        val = st.number_input(
                            param, min_value=0.0, max_value=9999.0,
                            value=default, step=0.1, format="%.2f",
                            key=f"ocr_{param}",
                        )
                        st.markdown(f'<div class="ref-hint">{ref_str}</div>', unsafe_allow_html=True)
                        ocr_vals[param] = val

            st.markdown("<br>", unsafe_allow_html=True)
            ocr_submit = st.form_submit_button("Save OCR Report", type="primary", use_container_width=True)

            if ocr_submit:
                non_zero = {k: v for k, v in ocr_vals.items() if v > 0}
                if not non_zero:
                    st.error("Please enter at least one value.")
                else:
                    session = get_session()
                    try:
                        report = Report(
                            patient_id=selected_patient_id,
                            report_type=report_type,
                            report_date=datetime.combine(report_date, datetime.min.time()),
                            source="ocr",
                            ocr_raw_text=st.session_state.get("ocr_raw", ""),
                        )
                        session.add(report)
                        session.flush()
                        for param_name, val in non_zero.items():
                            ref = REFERENCE_RANGES.get(param_name, {})
                            session.add(Biomarker(
                                report_id=report.id, name=param_name, value=val,
                                unit=ref.get("unit", ""),
                                ref_min=ref.get("min"), ref_max=ref.get("max"),
                            ))
                        session.commit()
                        st.success(f"OCR report saved! {len(non_zero)} biomarkers recorded.")
                        del st.session_state["ocr_values"]
                    except Exception as e:
                        session.rollback()
                        st.error(f"Error saving: {e}")
                    finally:
                        session.close()

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("---")
    st.caption("BioInsight v0.1.0")
