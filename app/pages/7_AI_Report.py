"""
BioInsight — AI Illustrated Report (Page 6)
AI-generated patient report with anatomical illustration, biomarker analysis,
MedGemma narrative summary, and scan CNN findings.
"""

import streamlit as st
import sys, os, json
from datetime import datetime

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from core.database import init_db, get_session, Patient, Report, Biomarker, ScanAnalysis
from core.trend_engine import check_status, REFERENCE_RANGES
from core.ml_engine import predict_risk, is_model_available as xgb_available
from core.llm_engine import generate_patient_summary, generate_health_story, interpret_scan, is_llm_available

init_db()
st.set_page_config(page_title="AI Report — BioInsight", page_icon="🧠", layout="wide")

# ---------------------------------------------------------------------------
# CSS
# ---------------------------------------------------------------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

.report-header {
    background: linear-gradient(135deg, #0f172a, #1e1b4b);
    border: 1px solid rgba(99,102,241,0.4);
    border-radius: 16px; padding: 2rem;
    margin-bottom: 2rem; text-align: center;
}
.report-header h1 { color: #e0e7ff; font-size: 1.8rem; margin: 0; }
.report-header p  { color: #94a3b8; margin: 0.5rem 0 0; }

.summary-card {
    background: linear-gradient(135deg, #1e1b4b, #312e81);
    border: 1px solid rgba(99,102,241,0.3);
    border-radius: 12px; padding: 1.5rem; margin-bottom: 1.5rem;
}
.summary-card h3 { color: #a5b4fc; margin-top: 0; font-size: 1rem; }
.summary-card p  { color: #e0e7ff; line-height: 1.7; margin: 0; }

.bm-table { width: 100%; border-collapse: collapse; margin: 1rem 0; }
.bm-table th { background: rgba(99,102,241,0.15); color: #a5b4fc;
               padding: 0.6rem 1rem; text-align: left; font-size: 0.85rem; }
.bm-table td { padding: 0.5rem 1rem; border-bottom: 1px solid rgba(255,255,255,0.05);
               color: #e0e7ff; font-size: 0.9rem; }
.status-normal   { color: #34d399; font-weight: 600; }
.status-high     { color: #f87171; font-weight: 600; }
.status-low      { color: #fbbf24; font-weight: 600; }
.status-critical { color: #ef4444; font-weight: 700; }

.risk-badge { display: inline-block; padding: 0.4rem 1.2rem;
              border-radius: 50px; font-weight: 600; font-size: 0.9rem; }
.risk-low      { background: rgba(16,185,129,0.2); color: #34d399; border: 1px solid #34d399; }
.risk-moderate { background: rgba(245,158,11,0.2); color: #fbbf24; border: 1px solid #fbbf24; }
.risk-high     { background: rgba(239,68,68,0.2);  color: #f87171; border: 1px solid #f87171; }

.scan-result-card {
    background: rgba(99,102,241,0.1); border: 1px solid rgba(99,102,241,0.3);
    border-radius: 12px; padding: 1.2rem; margin-top: 1rem;
}
.ai-badge {
    display: inline-flex; align-items: center; gap: 0.4rem;
    background: linear-gradient(90deg, #7c3aed, #2563eb);
    color: white; padding: 0.2rem 0.8rem; border-radius: 20px;
    font-size: 0.75rem; font-weight: 600; margin-bottom: 1rem;
}
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Anatomy SVG
# ---------------------------------------------------------------------------
def _organ_svg(liver_color: str = "#4ade80", kidney_color: str = "#4ade80") -> str:
    """Simple schematic SVG of liver + kidneys with color-coded status."""
    return f"""
<svg viewBox="0 0 340 280" xmlns="http://www.w3.org/2000/svg" style="width:100%;max-width:340px;margin:0 auto;display:block;">
  <rect width="340" height="280" rx="16" fill="#0f172a"/>
  <!-- Body outline -->
  <ellipse cx="170" cy="170" rx="100" ry="130" fill="none" stroke="#334155" stroke-width="1.5"/>
  <!-- Ribcage suggestion -->
  <path d="M110 100 Q170 80 230 100" fill="none" stroke="#334155" stroke-width="1" stroke-dasharray="4 3"/>
  <path d="M105 115 Q170 95 235 115" fill="none" stroke="#334155" stroke-width="1" stroke-dasharray="4 3"/>

  <!-- Liver (right lobe, large) -->
  <path d="M135 120 Q180 110 215 125 Q225 145 215 165 Q195 185 160 180 Q135 170 128 150 Q122 133 135 120Z"
        fill="{liver_color}" fill-opacity="0.7" stroke="{liver_color}" stroke-width="1.5"/>
  <text x="172" y="155" text-anchor="middle" fill="white" font-size="10" font-weight="600">LIVER</text>

  <!-- Left kidney -->
  <ellipse cx="118" cy="195" rx="20" ry="30" fill="{kidney_color}" fill-opacity="0.7" stroke="{kidney_color}" stroke-width="1.5" transform="rotate(-10 118 195)"/>
  <text x="118" y="198" text-anchor="middle" fill="white" font-size="7" font-weight="600">L.K</text>

  <!-- Right kidney -->
  <ellipse cx="222" cy="195" rx="20" ry="30" fill="{kidney_color}" fill-opacity="0.7" stroke="{kidney_color}" stroke-width="1.5" transform="rotate(10 222 195)"/>
  <text x="222" y="198" text-anchor="middle" fill="white" font-size="7" font-weight="600">R.K</text>

  <!-- Labels -->
  <text x="170" y="30" text-anchor="middle" fill="#94a3b8" font-size="11">Anatomical Overview</text>
  <circle cx="25" cy="255" r="7" fill="{liver_color}" fill-opacity="0.7"/>
  <text x="37" y="259" fill="#94a3b8" font-size="9">Liver</text>
  <circle cx="90" cy="255" r="7" fill="{kidney_color}" fill-opacity="0.7"/>
  <text x="102" y="259" fill="#94a3b8" font-size="9">Kidneys</text>
</svg>"""


def _risk_color_hex(risk_class: int) -> str:
    return {0: "#4ade80", 1: "#fbbf24", 2: "#f87171"}.get(risk_class, "#94a3b8")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
st.markdown('<div class="section-header" style="font-size:1.5rem;font-weight:600;color:#c7d2fe;margin-bottom:1rem;">AI Illustrated Report</div>', unsafe_allow_html=True)

session = get_session()
try:
    patients = session.query(Patient).order_by(Patient.name).all()
finally:
    session.close()

if not patients:
    st.warning("No patients registered. Please create a patient first.")
    st.stop()

patient_options = {f"{p.name} (ID: {p.id})": p for p in patients}
selected_label  = st.selectbox("Select Patient", list(patient_options.keys()))
patient_obj     = patient_options[selected_label]

col_gen, col_rt = st.columns([3, 1])
with col_rt:
    report_type = st.radio("Report Focus", ["LFT", "KFT", "Both"], horizontal=True)

generate_btn = col_gen.button("Generate AI Report", type="primary", use_container_width=True)

if not generate_btn:
    st.info("Select a patient and click **Generate AI Report** to produce a full AI-illustrated clinical summary.")
    st.stop()

# ---------------------------------------------------------------------------
# Gather data
# ---------------------------------------------------------------------------
with st.spinner("Gathering patient data..."):
    session = get_session()
    try:
        types = (["LFT", "KFT"] if report_type == "Both"
                 else [report_type])

        all_bm: dict = {}
        for rt in types:
            rpt = (session.query(Report)
                   .filter_by(patient_id=patient_obj.id, report_type=rt)
                   .order_by(Report.report_date.desc())
                   .first())
            if rpt:
                bms = session.query(Biomarker).filter_by(report_id=rpt.id).all()
                for b in bms:
                    all_bm[b.name] = b.value

        # Latest scan
        scan_rpt = (session.query(Report)
                    .filter_by(patient_id=patient_obj.id, report_type="SCAN")
                    .order_by(Report.report_date.desc())
                    .first())
        scan_obj = None
        if scan_rpt:
            scan_obj = (session.query(ScanAnalysis)
                        .filter_by(report_id=scan_rpt.id)
                        .first())
    finally:
        session.close()

if not all_bm:
    st.warning("No blood report data found for this patient. Please upload a report first.")
    st.stop()

# Build full history for Health Story
with st.spinner("Gathering trend history..."):
    session = get_session()
    try:
        hist_reports = (
            session.query(Report)
            .filter_by(patient_id=patient_obj.id)
            .filter(Report.report_type.in_(["LFT", "KFT"]))
            .order_by(Report.report_date.asc())
            .all()
        )
        biomarker_history = {}
        for r in hist_reports:
            bms = session.query(Biomarker).filter_by(report_id=r.id).all()
            for bm in bms:
                if bm.name not in biomarker_history:
                    biomarker_history[bm.name] = []
                biomarker_history[bm.name].append((r.report_date, bm.value))
    finally:
        session.close()

# ---------------------------------------------------------------------------
# ML Risk
# ---------------------------------------------------------------------------
with st.spinner("Computing risk score..."):
    lft_bm = {k: v for k, v in all_bm.items() if k in [
        "Total Bilirubin","Direct Bilirubin","Total Protein",
        "Albumin","A:G Ratio","SGPT (ALT)","SGOT (AST)","Alkaline Phosphatase"]}
    kft_bm = {k: v for k, v in all_bm.items() if k in [
        "Creatinine","Blood Urea","Uric Acid","Sodium","Potassium"]}

    risk_rt = "LFT" if lft_bm else "KFT"
    risk_bm = lft_bm if lft_bm else kft_bm
    risk    = predict_risk(risk_bm, risk_rt)

scan_result_dict = None
if scan_obj and scan_obj.scan_prediction:
    scan_result_dict = {
        "label": scan_obj.scan_prediction,
        "confidence": scan_obj.scan_confidence or 0.0,
    }

# ---------------------------------------------------------------------------
# A2 — Health Story (longitudinal narrative) — PRIMARY AI SECTION
# ---------------------------------------------------------------------------
health_story = None
if is_llm_available():
    with st.spinner("Generating your Health Story (AI)..."):
        patient_dict = {
            "name": patient_obj.name,
            "age": patient_obj.age,
            "gender": patient_obj.gender,
        }
        health_story = generate_health_story(
            patient=patient_dict,
            biomarker_history=biomarker_history,
            risk_result=risk,
        )

# ---------------------------------------------------------------------------
# Classic Summary (3-5 sentence static fallback)
# ---------------------------------------------------------------------------
ai_summary = None
if is_llm_available() and not (health_story and health_story.get("story")):
    with st.spinner("Generating AI clinical summary (MedGemma)..."):
        patient_dict = {
            "name": patient_obj.name,
            "age": patient_obj.age,
            "gender": patient_obj.gender,
        }
        ai_summary = generate_patient_summary(
            patient_dict, all_bm, risk,
            scan_result=scan_result_dict,
            report_type=risk_rt,
        )

# ---------------------------------------------------------------------------
# Render Report
# ---------------------------------------------------------------------------
organ_color = _risk_color_hex(risk["risk_class"])
kidney_color = "#4ade80"  # default green unless KFT data available
if kft_bm:
    kft_risk = predict_risk(kft_bm, "KFT")
    kidney_color = _risk_color_hex(kft_risk["risk_class"])

# Header
st.markdown(f"""
<div class="report-header">
  <h1>Clinical Summary Report</h1>
  <p>{patient_obj.name} &nbsp;·&nbsp; {patient_obj.age or '?'} years &nbsp;·&nbsp;
     {patient_obj.gender or '?'} &nbsp;·&nbsp; Generated {datetime.now().strftime('%d %b %Y, %H:%M')}</p>
</div>
""", unsafe_allow_html=True)

col_svg, col_risk_info = st.columns([1, 2])

with col_svg:
    st.markdown(_organ_svg(liver_color=organ_color, kidney_color=kidney_color),
                unsafe_allow_html=True)

with col_risk_info:
    risk_cls_name = {0:"low", 1:"moderate", 2:"high"}[risk["risk_class"]]
    st.markdown(f"""
    <div style="margin-top:1rem;">
      <div style="color:#94a3b8;font-size:0.85rem;margin-bottom:0.5rem;">AI RISK ASSESSMENT</div>
      <div class="risk-badge risk-{risk_cls_name}">{risk["risk_label"]}</div>
      <div style="color:#64748b;font-size:0.8rem;margin-top:0.5rem;">
        Confidence: {risk["risk_score"]*100:.1f}% &nbsp;|&nbsp; Model: {risk.get("model_used","heuristic")}
      </div>
    </div>
    """, unsafe_allow_html=True)

    if risk["top_features"]:
        st.markdown("<div style='color:#94a3b8;font-size:0.8rem;margin-top:1.5rem;'>KEY BIOMARKERS DRIVING RISK</div>", unsafe_allow_html=True)
        for feat, val in risk["top_features"][:4]:
            direction = "▲" if val > 0 else "▼"
            color = "#f87171" if val > 0 else "#fbbf24"
            st.markdown(f"<div style='color:{color};font-size:0.85rem;'>{direction} {feat} ({val:+.3f})</div>",
                        unsafe_allow_html=True)

    if scan_result_dict:
        label = scan_result_dict["label"]
        conf  = scan_result_dict["confidence"]
        icon  = {"Normal": "✅", "Benign": "⚠️", "Malignant": "🚨"}.get(label, "🔬")
        st.markdown(f"""
        <div class="scan-result-card" style="margin-top:1.5rem;">
          <div style="color:#94a3b8;font-size:0.8rem;">ULTRASOUND CNN RESULT</div>
          <div style="font-size:1.2rem;font-weight:700;color:#e0e7ff;margin-top:0.3rem;">
            {icon} {label}
          </div>
          <div style="color:#64748b;font-size:0.8rem;">Confidence: {conf*100:.1f}%</div>
        </div>
        """, unsafe_allow_html=True)

# AI Summary — Health Story first, classic summary as fallback
st.markdown("---")

# A2: Health Story (preferred, richer)
if health_story and not health_story.get("error") and health_story.get("story"):
    st.markdown(f"""
    <div class="summary-card">
      <div class="ai-badge">📖 {health_story.get("model_used", "AI")} — Your Health Story</div>
      <p style="font-size:1.05rem;line-height:1.8;">{health_story["story"]}</p>
    </div>
    """, unsafe_allow_html=True)
# Fallback: classic summary
elif ai_summary and not ai_summary.get("error") and ai_summary.get("summary"):
    st.markdown(f"""
    <div class="summary-card">
      <div class="ai-badge">🤖 {ai_summary.get("model_used","AI")} Clinical Summary</div>
      <p>{ai_summary["summary"]}</p>
    </div>
    """, unsafe_allow_html=True)
elif not is_llm_available():
    st.info("💡 Add `GEMINI_API_KEY` or `HUGGINGFACE_TOKEN` to your `.env` to enable AI narrative summaries.")

# Biomarker Table
st.markdown("### Biomarker Results")
if all_bm:
    rows = ""
    for name, val in all_bm.items():
        ref   = REFERENCE_RANGES.get(name, {})
        unit  = ref.get("unit", "")
        lo, hi = ref.get("min"), ref.get("max")
        ref_str = f"{lo} – {hi} {unit}".strip() if lo is not None else "—"
        status  = check_status(name, val)
        css_cls = f"status-{status.lower()}"
        rows += f"""<tr>
          <td>{name}</td>
          <td><strong>{val:.2f}</strong></td>
          <td>{unit}</td>
          <td>{ref_str}</td>
          <td class="{css_cls}">{status}</td>
        </tr>"""

    st.markdown(f"""
    <table class="bm-table">
      <thead><tr><th>Parameter</th><th>Value</th><th>Unit</th><th>Reference</th><th>Status</th></tr></thead>
      <tbody>{rows}</tbody>
    </table>
    """, unsafe_allow_html=True)

st.markdown("---")

# A5 — Scan Plain-English Interpretation
if scan_result_dict and is_llm_available():
    with st.expander("🔬 What does this scan result mean? (AI Explanation)", expanded=True):
        with st.spinner("Interpreting scan..."):
            patient_dict_scan = {"name": patient_obj.name, "age": patient_obj.age, "gender": patient_obj.gender}
            interp = interpret_scan(
                scan_label=scan_result_dict["label"],
                confidence=scan_result_dict["confidence"],
                patient=patient_dict_scan,
            )
        if interp.get("interpretation"):
            st.markdown(
                f"<div style='color:#e0e7ff;line-height:1.7;'>{interp['interpretation']}</div>",
                unsafe_allow_html=True,
            )
            st.caption(f"Powered by {interp.get('model_used', 'AI')}")

st.caption("⚕️ This AI-generated report is for clinical decision support only. Always consult a qualified physician.")

with st.sidebar:
    st.markdown("---")
    st.caption("BioInsight v0.4.0 — AI Report")
