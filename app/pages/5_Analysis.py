"""
BioInsight — Analysis Page
ML risk prediction, trend analysis, alerts, and trend charts.

Upgraded with:
  - Traffic Light Dashboard (one-glance health status panel)
  - Per-biomarker plain-English expanders (AI-powered)
  - Dual-voice alerts: Clinical / Patient-friendly toggle
  - Trend charts with future prediction dotted line
"""

import streamlit as st
import sys, os, json
from datetime import datetime, timedelta
import plotly.graph_objects as go
import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from core.database import init_db, get_session, Patient, Report, Biomarker, MLPrediction, ScanAnalysis
from core.trend_engine import REFERENCE_RANGES, check_status, compute_trend, generate_alerts
from core.llm_engine import explain_biomarker, narrate_alert, is_llm_available

init_db()

st.set_page_config(page_title="Analysis — BioInsight", page_icon="📊", layout="wide")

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

    /* ── Traffic Light Panel ── */
    .tl-panel {
        background: linear-gradient(135deg, #0f172a, #1e1b4b);
        border: 1px solid rgba(99, 102, 241, 0.35);
        border-radius: 16px; padding: 1.5rem 2rem;
        margin-bottom: 2rem;
    }
    .tl-title {
        font-size: 1.1rem; font-weight: 700; color: #e0e7ff;
        margin-bottom: 1rem; letter-spacing: 0.03em;
    }
    .tl-row {
        display: flex; align-items: center; gap: 0.75rem;
        padding: 0.45rem 0.75rem; border-radius: 8px;
        margin-bottom: 0.35rem; font-size: 0.9rem;
    }
    .tl-normal  { background: rgba(16, 185, 129, 0.08); }
    .tl-high    { background: rgba(239, 68, 68, 0.1); }
    .tl-low     { background: rgba(245, 158, 11, 0.1); }
    .tl-dot     { width: 12px; height: 12px; border-radius: 50%; flex-shrink: 0; }
    .dot-normal { background: #10b981; box-shadow: 0 0 6px #10b981; }
    .dot-high   { background: #ef4444; box-shadow: 0 0 6px #ef4444; }
    .dot-low    { background: #f59e0b; box-shadow: 0 0 6px #f59e0b; }
    .tl-name    { color: #c7d2fe; font-weight: 500; min-width: 180px; }
    .tl-val     { color: #e0e7ff; font-weight: 700; }
    .tl-badge-normal  { color: #10b981; font-size: 0.75rem; margin-left: auto; }
    .tl-badge-high    { color: #ef4444; font-size: 0.75rem; margin-left: auto; }
    .tl-badge-low     { color: #f59e0b; font-size: 0.75rem; margin-left: auto; }
    .tl-arrow-up   { color: #ef4444; }
    .tl-arrow-down { color: #f59e0b; }
    .tl-arrow-flat { color: #64748b; }

    /* ── Overall Status Banner ── */
    .status-banner-low {
        background: linear-gradient(135deg, #064e3b, #065f46);
        border: 1px solid #10b981; border-radius: 12px;
        padding: 1rem 1.5rem; color: #a7f3d0;
        font-weight: 600; font-size: 1.1rem;
        margin-bottom: 1.5rem; display: flex; align-items: center; gap: 0.75rem;
    }
    .status-banner-moderate {
        background: linear-gradient(135deg, #78350f, #92400e);
        border: 1px solid #f59e0b; border-radius: 12px;
        padding: 1rem 1.5rem; color: #fde68a;
        font-weight: 600; font-size: 1.1rem;
        margin-bottom: 1.5rem; display: flex; align-items: center; gap: 0.75rem;
    }
    .status-banner-high {
        background: linear-gradient(135deg, #7f1d1d, #991b1b);
        border: 1px solid #ef4444; border-radius: 12px;
        padding: 1rem 1.5rem; color: #fca5a5;
        font-weight: 600; font-size: 1.1rem;
        margin-bottom: 1.5rem; display: flex; align-items: center; gap: 0.75rem;
    }

    /* ── Biomarker Cards ── */
    .biomarker-card {
        background: linear-gradient(135deg, #1e1b4b, #312e81);
        border: 1px solid rgba(99, 102, 241, 0.25);
        border-radius: 10px; padding: 1rem 1.25rem; margin-bottom: 0.5rem;
    }
    .bm-name { font-weight: 600; color: #c7d2fe; }
    .bm-value { font-size: 1.3rem; font-weight: 700; }
    .bm-status-normal { color: #10b981; }
    .bm-status-high   { color: #ef4444; }
    .bm-status-low    { color: #f59e0b; }

    /* ── Alerts ── */
    .alert-box {
        background: rgba(127, 29, 29, 0.25);
        border: 1px solid rgba(239, 68, 68, 0.4);
        border-radius: 10px; padding: 0.75rem 1.25rem;
        margin-bottom: 0.5rem; color: #fca5a5; font-size: 0.9rem;
    }
    .alert-patient-box {
        background: rgba(120, 53, 15, 0.2);
        border: 1px solid rgba(245, 158, 11, 0.4);
        border-radius: 10px; padding: 0.75rem 1.25rem;
        margin-bottom: 0.5rem; color: #fde68a; font-size: 0.9rem;
    }

    /* ── Risk Cards ── */
    .risk-card { border-radius: 12px; padding: 1.5rem; text-align: center; margin-bottom: 1rem; }
    .risk-low      { background: linear-gradient(135deg, #064e3b, #065f46); border: 1px solid #10b981; color: #a7f3d0; }
    .risk-moderate { background: linear-gradient(135deg, #78350f, #92400e); border: 1px solid #f59e0b; color: #fde68a; }
    .risk-high     { background: linear-gradient(135deg, #7f1d1d, #991b1b); border: 1px solid #ef4444; color: #fca5a5; }
    .risk-score  { font-size: 2.5rem; font-weight: 700; }
    .risk-label  { font-size: 1rem; margin-top: 0.25rem; }

    /* ── Scan cards ── */
    .scan-cnn-card { border-radius: 12px; padding: 1.25rem 1.5rem; margin-bottom: 0.75rem;
        display: flex; justify-content: space-between; align-items: center; border: 1px solid; }
    .scan-cnn-normal    { background: rgba(6,78,59,0.3);  border-color: #10b981; }
    .scan-cnn-benign    { background: rgba(120,53,15,0.3); border-color: #f59e0b; }
    .scan-cnn-malignant { background: rgba(127,29,29,0.3); border-color: #ef4444; }
    .scan-cnn-unknown   { background: rgba(30,27,75,0.5);  border-color: rgba(99,102,241,0.3); }
    .scan-cnn-label { font-weight: 700; font-size: 1.1rem; }
    .scan-cnn-meta  { font-size: 0.8rem; color: #94a3b8; margin-top: 0.2rem; }

    .ai-info-pill {
        display: inline-flex; align-items: center; gap: 0.3rem;
        background: rgba(99,102,241,0.15); border: 1px solid rgba(99,102,241,0.3);
        color: #a5b4fc; border-radius: 20px; font-size: 0.72rem;
        padding: 0.15rem 0.6rem; margin-left: 0.5rem; vertical-align: middle;
    }
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Patient Selection
# ---------------------------------------------------------------------------
st.markdown('<div class="section-header">Patient Analysis</div>', unsafe_allow_html=True)

session = get_session()
try:
    patients = session.query(Patient).order_by(Patient.name).all()
finally:
    session.close()

if not patients:
    st.warning("No patients registered yet.")
    st.stop()

patient_options = {f"{p.name} (ID: {p.id})": p for p in patients}
selected_label = st.selectbox("Select Patient", list(patient_options.keys()))
patient_obj    = patient_options[selected_label]

# ---------------------------------------------------------------------------
# Fetch all reports and biomarkers
# ---------------------------------------------------------------------------
session = get_session()
try:
    reports = (
        session.query(Report)
        .filter_by(patient_id=patient_obj.id)
        .filter(Report.report_type.in_(["LFT", "KFT"]))
        .order_by(Report.report_date.asc())
        .all()
    )

    if not reports:
        st.info("No blood reports found for this patient. Upload a report first.")
        st.stop()

    biomarker_history = {}
    latest_values     = {}
    for r in reports:
        bms = session.query(Biomarker).filter_by(report_id=r.id).all()
        for bm in bms:
            if bm.name not in biomarker_history:
                biomarker_history[bm.name] = []
            biomarker_history[bm.name].append((r.report_date, bm.value))
            latest_values[bm.name] = bm.value

finally:
    session.close()

# ---------------------------------------------------------------------------
# A4 — Traffic Light Dashboard (THE CENTREPIECE)
# ---------------------------------------------------------------------------
abnormal_names = [n for n, v in latest_values.items() if check_status(n, v) != "Normal"]
normal_count   = len(latest_values) - len(abnormal_names)
abnormal_count = len(abnormal_names)
total_count    = len(latest_values)
risk_pct       = (abnormal_count / total_count * 100) if total_count > 0 else 0

# Compute overall status
if risk_pct < 25:
    overall_cls   = "low"
    overall_icon  = "🟢"
    overall_label = "All Clear — Most values look healthy"
elif risk_pct < 60:
    overall_cls   = "moderate"
    overall_icon  = "🟡"
    overall_label = "Moderate Concern — Some values need attention"
else:
    overall_cls   = "high"
    overall_icon  = "🔴"
    overall_label = "High Concern — Several values are out of range"

# Status banner
st.markdown(
    f'<div class="status-banner-{overall_cls}">'
    f'{overall_icon}&nbsp;&nbsp;{patient_obj.name}\'s Health Status: <em>{overall_label}</em>'
    f'</div>',
    unsafe_allow_html=True,
)

# Traffic light panel rows
rows_html = ""
for name, val in latest_values.items():
    status = check_status(name, val)
    ref    = REFERENCE_RANGES.get(name, {})
    unit   = ref.get("unit", "")

    dot_cls   = f"dot-{status.lower()}"
    row_cls   = f"tl-{status.lower()}"
    badge_cls = f"tl-badge-{status.lower()}"

    # Trend arrow
    history = biomarker_history.get(name, [])
    if len(history) >= 2:
        trend = compute_trend([h[0] for h in history], [h[1] for h in history])
        if trend["direction"] == "Rising":
            arrow = '<span class="tl-arrow-up"> ▲</span>'
        elif trend["direction"] == "Falling":
            arrow = '<span class="tl-arrow-down"> ▼</span>'
        else:
            arrow = '<span class="tl-arrow-flat"> ─</span>'
    else:
        arrow = ""

    rows_html += f"""
    <div class="tl-row {row_cls}">
        <div class="tl-dot {dot_cls}"></div>
        <span class="tl-name">{name}</span>
        <span class="tl-val">{val:.2f} <span style="font-weight:400;font-size:0.8rem;color:#64748b;">{unit}</span>{arrow}</span>
        <span class="{badge_cls}">● {status}</span>
    </div>"""

col_tl, col_info = st.columns([3, 1])
with col_tl:
    st.markdown(f"""
    <div class="tl-panel">
        <div class="tl-title">📊 Biomarker Traffic Light — Latest Values</div>
        {rows_html}
    </div>
    """, unsafe_allow_html=True)

with col_info:
    st.markdown("<br>", unsafe_allow_html=True)
    st.metric("Total Biomarkers", total_count)
    st.metric("In Normal Range", normal_count,
              delta=None if normal_count == total_count else f"{abnormal_count} abnormal",
              delta_color="inverse")
    st.markdown("<br>", unsafe_allow_html=True)
    if overall_cls == "low":
        st.success("Keep up the healthy routine! Regular monitoring is recommended.")
    elif overall_cls == "moderate":
        st.warning("Some values need attention. Consult a physician.")
    else:
        st.error("Multiple values are out of range. Please see a physician soon.")

st.markdown("<br>", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# A1 — Biomarker Cards with "What does this mean?" expanders
# ---------------------------------------------------------------------------
st.markdown("### Latest Biomarker Values")

llm_on = is_llm_available()
ai_note = '<span class="ai-info-pill">🤖 AI explain</span>' if llm_on else ""

cols_per_row = 4
names_list = list(latest_values.keys())
for i in range(0, len(names_list), cols_per_row):
    row_params = names_list[i:i + cols_per_row]
    cols = st.columns(cols_per_row)
    for j, name in enumerate(row_params):
        val    = latest_values[name]
        status = check_status(name, val)
        s_cls  = f"bm-status-{status.lower()}"
        ref    = REFERENCE_RANGES.get(name, {})
        ref_str = f"{ref.get('min', '?')} – {ref.get('max', '?')} {ref.get('unit', '')}"
        with cols[j]:
            st.markdown(f"""
            <div class="biomarker-card">
                <div class="bm-name">{name}{ai_note}</div>
                <div class="bm-value {s_cls}">{val:.2f}</div>
                <div style="font-size:0.75rem;color:#64748b;">
                    Ref: {ref_str} — <span class="{s_cls}">{status}</span>
                </div>
            </div>
            """, unsafe_allow_html=True)

            # AI Explanation expander
            if llm_on:
                with st.expander("What does this mean? 🤖"):
                    with st.spinner("Asking AI..."):
                        result = explain_biomarker(
                            name=name, value=val, status=status,
                            unit=ref.get("unit", ""),
                            ref_min=ref.get("min"), ref_max=ref.get("max"),
                            patient_age=patient_obj.age,
                        )
                    if result.get("explanation"):
                        st.markdown(f"<div style='color:#e0e7ff;font-size:0.85rem;line-height:1.6;'>{result['explanation']}</div>",
                                    unsafe_allow_html=True)
                        st.caption(f"Powered by {result.get('model_used', 'AI')}")
                    else:
                        st.caption("Could not generate explanation.")

st.markdown("<br>", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# A3 — Dual-Voice Alerts
# ---------------------------------------------------------------------------
all_alerts = []
for name, history in biomarker_history.items():
    dates  = [h[0] for h in history]
    values = [h[1] for h in history]
    alerts = generate_alerts(name, dates, values)
    all_alerts.extend(alerts)

if all_alerts:
    st.markdown("### Clinical Alerts")

    # Mode toggle
    view_cols = st.columns([1, 3])
    with view_cols[0]:
        alert_mode = st.radio(
            "Alert view",
            ["🏥 Clinical", "🧑 Patient-friendly"],
            label_visibility="collapsed",
        )
    use_patient_mode = alert_mode == "🧑 Patient-friendly"

    if use_patient_mode and llm_on:
        st.caption("🤖 AI is rewriting these alerts in plain language for the patient...")

    for alert in all_alerts:
        if use_patient_mode and llm_on:
            narrated = narrate_alert(alert, patient_name=patient_obj.name)
            text = narrated.get("patient", alert)
            st.markdown(f'<div class="alert-patient-box">💬 {text}</div>', unsafe_allow_html=True)
        elif use_patient_mode:
            # No LLM — still show a slightly softened version
            st.markdown(f'<div class="alert-patient-box">{alert}</div>', unsafe_allow_html=True)
        else:
            st.markdown(f'<div class="alert-box">{alert}</div>', unsafe_allow_html=True)

    if use_patient_mode and not llm_on:
        st.caption("💡 Add a GEMINI_API_KEY to .env for AI-powered patient-friendly rewrites.")

    st.markdown("<br>", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Risk Score
# ---------------------------------------------------------------------------
st.markdown("### Risk Assessment")

if risk_pct < 25:
    risk_class = "risk-low"
    risk_label = "Low Risk"
elif risk_pct < 60:
    risk_class = "risk-moderate"
    risk_label = "Moderate Risk"
else:
    risk_class = "risk-high"
    risk_label = "High Risk"

col1, col2 = st.columns([1, 2])
with col1:
    st.markdown(f"""
    <div class="risk-card {risk_class}">
        <div class="risk-score">{risk_pct:.0f}%</div>
        <div class="risk-label">{risk_label}</div>
        <div style="font-size:0.8rem;margin-top:0.5rem;">
            {abnormal_count} of {total_count} values abnormal
        </div>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.info(
        "The XGBoost ML risk prediction with SHAP explainability will be available in Phase 2. "
        "Currently showing a heuristic based on the count of out-of-range values. "
        "Head to **AI Report** for the full narrative summary."
    )

st.markdown("<br>", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Trend Charts with D5 — Future Projection (dotted line)
# ---------------------------------------------------------------------------
st.markdown("### Biomarker Trends Over Time")

if not biomarker_history:
    st.info("Need at least one report to display trends.")
else:
    available      = [k for k, v in biomarker_history.items() if len(v) >= 1]
    selected_bms   = st.multiselect("Select biomarkers to chart", available, default=available[:4])
    show_prediction = st.checkbox("Show 4-week prediction (dotted line)", value=True)

    for bm_name in selected_bms:
        history = biomarker_history[bm_name]
        dates   = [h[0] for h in history]
        values  = [h[1] for h in history]
        ref     = REFERENCE_RANGES.get(bm_name, {})
        trend   = compute_trend(dates, values)

        fig = go.Figure()

        # Main biomarker line
        fig.add_trace(go.Scatter(
            x=dates, y=values,
            mode="lines+markers", name=bm_name,
            line=dict(color="#818cf8", width=3),
            marker=dict(size=8, color="#a5b4fc"),
        ))

        # D5 — 4-week future prediction
        if show_prediction and len(values) >= 2:
            slope_per_day  = trend["slope"]
            last_date      = dates[-1]
            future_dates   = [last_date + timedelta(days=d) for d in range(0, 29, 7)]
            future_values  = [values[-1] + slope_per_day * d for d in range(0, 29, 7)]
            fig.add_trace(go.Scatter(
                x=future_dates, y=future_values,
                mode="lines+markers", name="Predicted (4 wk)",
                line=dict(color="#f472b6", width=2, dash="dot"),
                marker=dict(size=6, color="#f472b6", symbol="circle-open"),
                opacity=0.75,
            ))

        # Normal range band
        if ref.get("min") is not None and ref.get("max") is not None:
            fig.add_hrect(
                y0=ref["min"], y1=ref["max"],
                fillcolor="rgba(16, 185, 129, 0.1)", line_width=0,
                annotation_text="Normal Range", annotation_position="top left",
            )
            fig.add_hline(y=ref["min"], line_dash="dot", line_color="rgba(16,185,129,0.4)")
            fig.add_hline(y=ref["max"], line_dash="dot", line_color="rgba(16,185,129,0.4)")

        fig.update_layout(
            title=dict(
                text=f"{bm_name}  —  {trend['direction']} ({trend['rate_label']})",
                font=dict(size=14, color="#c7d2fe"),
            ),
            xaxis_title="Date",
            yaxis_title=ref.get("unit", "Value"),
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(30,27,75,0.5)",
            height=350,
            margin=dict(l=40, r=20, t=50, b=40),
            font=dict(family="Inter"),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        st.plotly_chart(fig, use_container_width=True)

        if len(values) >= 2:
            st.caption(
                f"Slope: {trend['slope_per_month']:+.3f}/month  |  "
                f"Delta: {trend['delta']:+.2f}  |  "
                f"Direction: {trend['direction']} ({trend['rate_label']})"
            )

# ---------------------------------------------------------------------------
# Scan CNN Analysis
# ---------------------------------------------------------------------------
st.markdown("### Scan CNN Analysis")

session = get_session()
try:
    scan_reports = (
        session.query(Report)
        .filter_by(patient_id=patient_obj.id, report_type="SCAN")
        .order_by(Report.report_date.desc())
        .all()
    )
    scan_records = []
    for sr in scan_reports:
        scans = session.query(ScanAnalysis).filter_by(report_id=sr.id).all()
        for s in scans:
            scan_records.append((sr.report_date, s))
finally:
    session.close()

if not scan_records:
    st.info("No scan images uploaded for this patient yet. Go to **Upload Scan** to add one.")
else:
    for scan_date, scan in scan_records:
        label    = scan.scan_prediction or "Not analysed"
        conf     = scan.scan_confidence
        date_str = scan_date.strftime("%d %b %Y") if scan_date else "—"
        img_name = os.path.basename(scan.scan_image_path) if scan.scan_image_path else "unknown"

        if label in ("Normal", "Benign", "Malignant"):
            css        = f"scan-cnn-{label.lower()}"
            label_icon = {"Normal": "✅", "Benign": "⚠️", "Malignant": "🚨"}.get(label, "")
            conf_str   = f"{conf * 100:.1f}% confidence" if conf else ""
        else:
            css        = "scan-cnn-unknown"
            label_icon = "🔬"
            conf_str   = "Model not yet trained"

        st.markdown(f"""
        <div class="scan-cnn-card {css}">
            <div>
                <div class="scan-cnn-label">{label_icon} {label}</div>
                <div class="scan-cnn-meta">{date_str} &nbsp;|&nbsp; {img_name}</div>
            </div>
            <div style="font-size:1.1rem;font-weight:600;">{conf_str}</div>
        </div>
        """, unsafe_allow_html=True)

        if scan.scan_image_path and os.path.exists(scan.scan_image_path):
            with st.expander(f"View scan image — {date_str}"):
                st.image(scan.scan_image_path, width=400)

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("---")
    st.caption("BioInsight v0.4.0")
    st.caption("Phase A: Explainability Active ✓")
