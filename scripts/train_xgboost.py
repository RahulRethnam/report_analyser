"""
BioInsight — XGBoost Training Script
=====================================
Trains liver (LFT) and kidney (KFT) risk classification models.

Since no labelled LFT/KFT risk dataset is bundled, we:
  1. Generate a clinically realistic synthetic dataset using reference-range
     rules + random noise.
  2. Train a 3-class XGBoost model (Low / Moderate / High risk).
  3. Evaluate and save to models/liver_xgboost_v1.json and
     models/kidney_xgboost_v1.json.

Usage:
    python scripts/train_xgboost.py
"""

import os, sys, json, warnings
import numpy as np

warnings.filterwarnings("ignore")
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score

MODEL_DIR = os.path.join(PROJECT_ROOT, "models")
os.makedirs(MODEL_DIR, exist_ok=True)

SEED = 42
rng  = np.random.default_rng(SEED)

# ---------------------------------------------------------------------------
# Reference ranges (mirrors trend_engine.py)
# ---------------------------------------------------------------------------
LFT_REFS = {
    "Total Bilirubin":    (0.2, 1.2),
    "Direct Bilirubin":   (0.0, 0.4),
    "Total Protein":      (6.3, 8.2),
    "Albumin":            (3.5, 5.0),
    "A:G Ratio":          (1.1, 2.5),
    "SGPT (ALT)":         (7.0, 56.0),
    "SGOT (AST)":         (10.0, 40.0),
    "Alkaline Phosphatase":(44.0, 147.0),
}
KFT_REFS = {
    "Creatinine": (0.7, 1.3),
    "Blood Urea": (7.0, 25.0),
    "Uric Acid":  (3.5, 7.2),
    "Sodium":     (136.0, 145.0),
    "Potassium":  (3.5, 5.0),
}


def _make_dataset(refs: dict, n: int = 5000):
    """
    Synthesise a dataset with 3 risk classes.
    Class 0 = Low (all biomarkers normal)
    Class 1 = Moderate (1-3 values mildly abnormal)
    Class 2 = High (3+ values markedly abnormal)
    """
    features = list(refs.keys())
    X, y = [], []

    for _ in range(n):
        cls = rng.integers(0, 3)
        row = []
        for feat, (lo, hi) in refs.items():
            mid  = (lo + hi) / 2
            span = (hi - lo)

            if cls == 0:              # normal — stay inside range
                val = rng.uniform(lo + 0.05 * span, hi - 0.05 * span)
            elif cls == 1:            # mild — some values 10-50 % outside
                if rng.random() < 0.4:
                    side = rng.choice([-1, 1])
                    val  = (hi if side == 1 else lo) + side * rng.uniform(0.05, 0.5) * span
                else:
                    val  = rng.uniform(lo, hi)
            else:                     # high — many values 50-200 % outside
                if rng.random() < 0.7:
                    side = rng.choice([-1, 1])
                    val  = (hi if side == 1 else lo) + side * rng.uniform(0.5, 2.0) * span
                else:
                    val  = rng.uniform(lo, hi)

            val = max(0.0, val)       # clamp to non-negative
            row.append(val)

        X.append(row)
        y.append(cls)

    return np.array(X, dtype=np.float32), np.array(y, dtype=np.int32), features


def train_and_save(refs: dict, model_path: str, organ: str, n: int = 6000):
    print(f"\n--- Training {organ.upper()} risk model ---")
    X, y, features = _make_dataset(refs, n=n)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=SEED, stratify=y
    )

    model = xgb.XGBClassifier(
        n_estimators=200,
        max_depth=5,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        use_label_encoder=False,
        eval_metric="mlogloss",
        random_state=SEED,
        n_jobs=-1,
    )
    model.fit(
        X_train, y_train,
        eval_set=[(X_test, y_test)],
        verbose=False,
    )

    preds = model.predict(X_test)
    acc   = accuracy_score(y_test, preds)
    print(f"Test accuracy: {acc*100:.1f}%")
    print(classification_report(y_test, preds,
          target_names=["Low Risk", "Moderate Risk", "High Risk"]))

    model.save_model(model_path)
    print(f"[OK] Model saved to: {model_path}")

    # Save feature names alongside model
    meta_path = model_path.replace(".json", "_meta.json")
    with open(meta_path, "w") as f:
        json.dump({"features": features, "classes": ["Low Risk", "Moderate Risk", "High Risk"]}, f, indent=2)
    print(f"[OK] Metadata saved to: {meta_path}")


if __name__ == "__main__":
    train_and_save(LFT_REFS, os.path.join(MODEL_DIR, "liver_xgboost_v1.json"),  "liver")
    train_and_save(KFT_REFS, os.path.join(MODEL_DIR, "kidney_xgboost_v1.json"), "kidney")
    print("\n=== XGBoost training complete ===")
