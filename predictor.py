"""Model loading, input validation and prediction (no training code here)."""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from features import RAW_FEATURES  # also needed to unpickle the pipeline

BASE = Path(__file__).parent
MODEL = joblib.load(BASE / "model.pkl")
META = json.loads((BASE / "metadata.json").read_text())
THRESHOLD = META["threshold"]
SENSORS = [c for c in RAW_FEATURES if c != "Type"]

# Physically sensible limits; anything outside is rejected
LIMITS = {
    "Air temperature [K]": (250, 350),
    "Process temperature [K]": (250, 400),
    "Rotational speed [rpm]": (0, 5000),
    "Torque [Nm]": (0, 150),
    "Tool wear [min]": (0, 500),
}


def validate(data):
    """Return (clean rows, list of error messages) for a DataFrame of inputs."""
    missing = [c for c in RAW_FEATURES if c not in data.columns]
    if missing:
        raise ValueError("Missing columns: " + ", ".join(missing))

    clean = data[RAW_FEATURES].copy()
    clean["Type"] = clean["Type"].astype(str).str.strip().str.upper()
    problems = {i: [] for i in clean.index}

    for i in clean.index[~clean["Type"].isin(["L", "M", "H"])]:
        problems[i].append("Type must be L, M or H")
    for col in SENSORS:
        clean[col] = pd.to_numeric(clean[col], errors="coerce")
        low, high = LIMITS[col]
        for i in clean.index[~clean[col].between(low, high)]:
            problems[i].append(f"{col} must be a number from {low} to {high}")

    errors = [f"Row {i + 2}: {'; '.join(p)}" for i, p in problems.items() if p]
    valid = clean.loc[[i for i, p in problems.items() if not p]]
    return valid, errors


def risk_category(probability):
    if probability >= THRESHOLD:
        return "High"
    return "Medium" if probability >= THRESHOLD / 2 else "Low"


def predict(valid):
    """Add probability, class and risk category to validated rows."""
    result = valid.copy()
    proba = MODEL.predict_proba(valid[RAW_FEATURES])[:, 1]
    result["Probability"] = proba
    result["Prediction"] = np.where(proba >= THRESHOLD, "Failure", "No failure")
    result["Risk"] = [risk_category(p) for p in proba]
    return result


def range_warnings(row):
    """Warn when a value lies outside what the model saw in training."""
    return [f"{c} is outside the training range ({low:g} to {high:g}), so treat the result with caution."
            for c, (low, high) in META["input_ranges"].items()
            if not low <= row[c] <= high]
