import numpy as np

RAW_FEATURES = ["Type", "Air temperature [K]", "Process temperature [K]",
                "Rotational speed [rpm]", "Torque [Nm]", "Tool wear [min]"]

def add_features(data):
    """Create derived features from the raw sensor readings."""
    out = data[RAW_FEATURES].copy()
    out["Temp difference [K]"] = out["Process temperature [K]"] - out["Air temperature [K]"]
    out["Power [W]"] = out["Torque [Nm]"] * out["Rotational speed [rpm]"] * 2 * np.pi / 60
    out["Wear x Torque"] = out["Tool wear [min]"] * out["Torque [Nm]"]
    return out
