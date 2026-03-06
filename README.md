# BioInsight

> Longitudinal Medical Intelligence for Liver & Kidney Health.

## Quick Start

```bash
# 1. Create virtual environment
python -m venv venv
venv\Scripts\activate     # Windows

# 2. Install dependencies
pip install -r requirements.txt

# 3. Set up environment variables
# Edit .env and add your HuggingFace token

# 4. Run the app
streamlit run app/Home.py
```

## Project Structure

```
report_analyzer/
├── app/                    # Streamlit UI
│   ├── Home.py             # Landing page
│   └── pages/              # Multi-page app
│       ├── 1_Patient_Profile.py
│       ├── 2_Upload_Report.py
│       ├── 3_Upload_Scan.py
│       ├── 4_Analysis.py
│       └── 5_History.py
├── core/                   # Business logic
│   ├── database.py         # SQLAlchemy models
│   ├── trend_engine.py     # Trends & alerts
│   ├── ml_engine.py        # XGBoost (Phase 2)
│   ├── ocr_engine.py       # Vision LLM (Phase 3)
│   └── llm_engine.py       # MedGemma (Phase 5)
├── ml/                     # ML training scripts
├── data/                   # Training datasets
├── static/references/      # Medical reference images
├── db/                     # SQLite DB + uploaded scans
└── requirements.txt
```

## Tech Stack

| Component | Technology |
|-----------|-----------|
| Frontend | Streamlit |
| Database | SQLite + SQLAlchemy |
| ML | XGBoost + SHAP |
| OCR | Vision LLM (Kimi-K2.5) |
| LLM | MedGemma via HF API |
| Charts | Plotly |
