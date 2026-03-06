"""
BioInsight — Database Models & Session Management
Uses SQLAlchemy ORM with SQLite (swappable to PostgreSQL via connection string).
"""

import os
from datetime import datetime, timezone
from sqlalchemy import (
    create_engine, Column, Integer, String, Float, Text,
    DateTime, ForeignKey, Enum as SAEnum
)
from sqlalchemy.orm import declarative_base, relationship, sessionmaker

# ---------------------------------------------------------------------------
# Engine & Session
# ---------------------------------------------------------------------------
DB_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "db")
os.makedirs(DB_DIR, exist_ok=True)
os.makedirs(os.path.join(DB_DIR, "scans"), exist_ok=True)

DB_PATH = os.path.join(DB_DIR, "bioinsight.db")
DATABASE_URL = f"sqlite:///{DB_PATH}"

engine = create_engine(DATABASE_URL, echo=False)
SessionLocal = sessionmaker(bind=engine)
Base = declarative_base()


def get_session():
    """Return a new database session."""
    return SessionLocal()


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------

class Patient(Base):
    __tablename__ = "patients"

    id = Column(Integer, primary_key=True, autoincrement=True)
    name = Column(String(120), nullable=False)
    age = Column(Integer, nullable=False)
    gender = Column(String(10), nullable=False)          # Male / Female / Other
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))

    reports = relationship("Report", back_populates="patient", cascade="all, delete-orphan")

    def __repr__(self):
        return f"<Patient(id={self.id}, name='{self.name}')>"


class Report(Base):
    __tablename__ = "reports"

    id = Column(Integer, primary_key=True, autoincrement=True)
    patient_id = Column(Integer, ForeignKey("patients.id"), nullable=False)
    report_type = Column(String(10), nullable=False)     # 'LFT' | 'KFT' | 'SCAN'
    report_date = Column(DateTime, nullable=False)
    source = Column(String(20), default="manual")        # manual / ocr / voice / upload
    raw_image_path = Column(Text, nullable=True)          # path to uploaded image
    ocr_raw_text = Column(Text, nullable=True)            # raw OCR model response
    asr_transcript = Column(Text, nullable=True)          # voice dictation transcript
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))

    patient = relationship("Patient", back_populates="reports")
    biomarkers = relationship("Biomarker", back_populates="report", cascade="all, delete-orphan")
    ml_predictions = relationship("MLPrediction", back_populates="report", cascade="all, delete-orphan")
    scan_analyses = relationship("ScanAnalysis", back_populates="report", cascade="all, delete-orphan")

    def __repr__(self):
        return f"<Report(id={self.id}, type='{self.report_type}', date='{self.report_date}')>"


class Biomarker(Base):
    __tablename__ = "biomarkers"

    id = Column(Integer, primary_key=True, autoincrement=True)
    report_id = Column(Integer, ForeignKey("reports.id"), nullable=False)
    name = Column(String(60), nullable=False)             # e.g. 'Bilirubin', 'SGPT'
    value = Column(Float, nullable=False)
    unit = Column(String(20), nullable=True)              # e.g. 'mg/dL', 'U/L'
    ref_min = Column(Float, nullable=True)
    ref_max = Column(Float, nullable=True)

    report = relationship("Report", back_populates="biomarkers")

    def __repr__(self):
        return f"<Biomarker(name='{self.name}', value={self.value})>"


class MLPrediction(Base):
    __tablename__ = "ml_predictions"

    id = Column(Integer, primary_key=True, autoincrement=True)
    report_id = Column(Integer, ForeignKey("reports.id"), nullable=False)
    model_name = Column(String(60), nullable=False)       # e.g. 'liver_xgboost_v1'
    risk_label = Column(String(60), nullable=False)       # e.g. 'Potential Liver Disease'
    risk_probability = Column(Float, nullable=False)      # 0.0 – 1.0
    shap_summary = Column(Text, nullable=True)            # JSON string of SHAP values
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))

    report = relationship("Report", back_populates="ml_predictions")


class ScanAnalysis(Base):
    __tablename__ = "scan_analyses"

    id = Column(Integer, primary_key=True, autoincrement=True)
    report_id = Column(Integer, ForeignKey("reports.id"), nullable=False)
    scan_image_path = Column(Text, nullable=False)
    llm_response = Column(Text, nullable=True)
    reference_condition = Column(String(60), nullable=True)  # e.g. 'Fatty Liver'
    # CNN prediction fields
    scan_prediction = Column(String(30), nullable=True)       # e.g. 'Malignant'
    scan_confidence = Column(Float, nullable=True)            # 0.0 – 1.0
    # MedSigLIP + MedGemma fields
    siglip_zero_shot_tags = Column(Text, nullable=True)       # JSON string
    medgemma_interpretation = Column(Text, nullable=True)     # narrative text
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))

    report = relationship("Report", back_populates="scan_analyses")


class TherapeuticInsight(Base):
    __tablename__ = "therapeutic_insights"

    id = Column(Integer, primary_key=True, autoincrement=True)
    patient_id = Column(Integer, ForeignKey("patients.id"), nullable=False)
    model_name = Column(String(60), nullable=True)        # 'TxGemma-2B' etc.
    report_type = Column(String(10), nullable=True)       # 'LFT' | 'KFT'
    diagnoses = Column(Text, nullable=True)               # JSON list
    recommendations = Column(Text, nullable=True)         # JSON list
    urgency_level = Column(String(20), nullable=True)     # Routine/Monitor/Urgent/Critical
    raw_response = Column(Text, nullable=True)
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))


class GeneratedReport(Base):
    __tablename__ = "generated_reports"

    id = Column(Integer, primary_key=True, autoincrement=True)
    patient_id = Column(Integer, ForeignKey("patients.id"), nullable=False)
    medgemma_summary = Column(Text, nullable=True)
    risk_label = Column(String(30), nullable=True)
    html_path = Column(Text, nullable=True)
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))


# ---------------------------------------------------------------------------
# Create tables
# ---------------------------------------------------------------------------

def init_db():
    """Create all tables if they don't exist."""
    Base.metadata.create_all(engine)


if __name__ == "__main__":
    init_db()
    print(f"Database created at {DB_PATH}")
