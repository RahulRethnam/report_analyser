"""
BioInsight — Trend Engine
Calculates slopes, deltas, and threshold alerts from longitudinal biomarker data.
"""

from typing import Dict, List, Optional, Tuple
from datetime import datetime
import numpy as np


# ---------------------------------------------------------------------------
# Normal Reference Ranges
# ---------------------------------------------------------------------------
REFERENCE_RANGES = {
    # LFT
    "Total Bilirubin":       {"unit": "mg/dL",   "min": 0.1, "max": 1.2},
    "Direct Bilirubin":      {"unit": "mg/dL",   "min": 0.0, "max": 0.3},
    "Total Protein":         {"unit": "g/dL",    "min": 6.0, "max": 8.3},
    "Albumin":               {"unit": "g/dL",    "min": 3.5, "max": 5.5},
    "A:G Ratio":             {"unit": "",        "min": 1.0, "max": 2.5},
    "SGPT (ALT)":            {"unit": "U/L",     "min": 7,   "max": 56},
    "SGOT (AST)":            {"unit": "U/L",     "min": 10,  "max": 40},
    "Alkaline Phosphatase":  {"unit": "U/L",     "min": 44,  "max": 147},
    # KFT
    "Creatinine":            {"unit": "mg/dL",   "min": 0.6, "max": 1.2},
    "Blood Urea":            {"unit": "mg/dL",   "min": 7,   "max": 20},
    "Uric Acid":             {"unit": "mg/dL",   "min": 3.5, "max": 7.2},
    "Sodium":                {"unit": "mEq/L",   "min": 136, "max": 145},
    "Potassium":             {"unit": "mEq/L",   "min": 3.5, "max": 5.0},
}


def check_status(name: str, value: float) -> str:
    """Return 'Normal', 'High', or 'Low' for a given biomarker value."""
    ref = REFERENCE_RANGES.get(name)
    if ref is None:
        return "Unknown"
    if value < ref["min"]:
        return "Low"
    elif value > ref["max"]:
        return "High"
    return "Normal"


def compute_trend(
    dates: List[datetime],
    values: List[float],
) -> Dict:
    """
    Given a time-series of biomarker values, compute trend metrics.

    Returns dict with:
      - slope: change per day
      - slope_per_month: change per 30 days
      - delta: total change (last - first)
      - direction: 'Rising', 'Falling', or 'Stable'
      - rate_label: 'Fast', 'Moderate', or 'Slow'
    """
    if len(values) < 2:
        return {
            "slope": 0.0,
            "slope_per_month": 0.0,
            "delta": 0.0,
            "direction": "Stable",
            "rate_label": "N/A",
        }

    # Convert dates to days since first report
    day_offsets = np.array([(d - dates[0]).total_seconds() / 86400 for d in dates])
    vals = np.array(values, dtype=float)

    # Linear regression (slope)
    if day_offsets[-1] == 0:
        slope = 0.0
    else:
        coeffs = np.polyfit(day_offsets, vals, 1)
        slope = float(coeffs[0])

    slope_per_month = slope * 30.0
    delta = float(vals[-1] - vals[0])

    # Direction
    if abs(delta) < 0.05:
        direction = "Stable"
    elif delta > 0:
        direction = "Rising"
    else:
        direction = "Falling"

    # Rate classification (based on % change per month relative to range midpoint)
    mean_val = float(np.mean(vals))
    if mean_val != 0:
        pct_change_month = abs(slope_per_month / mean_val) * 100
    else:
        pct_change_month = 0.0

    if pct_change_month > 15:
        rate_label = "Fast"
    elif pct_change_month > 5:
        rate_label = "Moderate"
    else:
        rate_label = "Slow"

    return {
        "slope": round(slope, 6),
        "slope_per_month": round(slope_per_month, 4),
        "delta": round(delta, 4),
        "direction": direction,
        "rate_label": rate_label,
    }


def generate_alerts(
    name: str,
    dates: List[datetime],
    values: List[float],
) -> List[str]:
    """
    Rule-based alerts that complement the ML model (safety net).
    Returns a list of alert strings (may be empty).
    """
    alerts = []
    if not values:
        return alerts

    latest = values[-1]
    status = check_status(name, latest)
    ref = REFERENCE_RANGES.get(name, {})

    # Alert 1: Current value out of range
    if status == "High":
        alerts.append(f"⚠️ {name} is HIGH at {latest} {ref.get('unit','')} (normal max: {ref.get('max','')})")
    elif status == "Low":
        alerts.append(f"⚠️ {name} is LOW at {latest} {ref.get('unit','')} (normal min: {ref.get('min','')})")

    # Alert 2: Rising out-of-range value
    if len(values) >= 2:
        trend = compute_trend(dates, values)
        if status == "High" and trend["direction"] == "Rising":
            alerts.append(f"🔴 {name} is HIGH and still RISING ({trend['rate_label']} rate: {trend['slope_per_month']:+.2f}/month)")
        if status == "Low" and trend["direction"] == "Falling":
            alerts.append(f"🔴 {name} is LOW and still FALLING ({trend['rate_label']} rate: {trend['slope_per_month']:+.2f}/month)")

    # Alert 3: Critical thresholds (hard-coded clinical rules)
    critical_rules = {
        "Creatinine":      lambda v: v > 1.5,
        "Total Bilirubin": lambda v: v > 3.0,
        "SGPT (ALT)":      lambda v: v > 150,
        "SGOT (AST)":      lambda v: v > 150,
        "Potassium":       lambda v: v > 5.5 or v < 3.0,
    }
    rule = critical_rules.get(name)
    if rule and rule(latest):
        alerts.append(f"🚨 CRITICAL: {name} at {latest} — consult a physician immediately.")

    return alerts
