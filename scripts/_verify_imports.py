"""Quick import + inference check for all Phase B modules."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.ocr_engine   import is_ocr_available
from core.ml_engine    import predict_risk, is_model_available
from core.llm_engine   import is_llm_available
from core.tx_engine    import is_tx_available
from core.siglip_engine import is_siglip_available

print("[OK] All engine imports successful")

# Test XGBoost prediction
r = predict_risk(
    {"Total Bilirubin": 2.1, "SGPT (ALT)": 120.0, "SGOT (AST)": 90.0,
     "Albumin": 3.0, "Alkaline Phosphatase": 200.0},
    "LFT"
)
print(f"[OK] LFT risk: {r['risk_label']} | score: {r['risk_score']:.2f} | model: {r['model_used']}")
print(f"[OK] SHAP top features: {r['top_features'][:3]}")

r2 = predict_risk({"Creatinine": 2.5, "Blood Urea": 35.0, "Uric Acid": 8.5}, "KFT")
print(f"[OK] KFT risk: {r2['risk_label']} | score: {r2['risk_score']:.2f} | model: {r2['model_used']}")

print(f"\n[INFO] OCR available: {is_ocr_available()}")
print(f"[INFO] LLM available: {is_llm_available()}")
print(f"[INFO] TxGemma available: {is_tx_available()}")
print(f"[INFO] SigLIP available: {is_siglip_available()}")
print(f"[INFO] Models ready: LFT={is_model_available('LFT')} / KFT={is_model_available('KFT')}")
print("\n=== Phase B verification complete ===")
