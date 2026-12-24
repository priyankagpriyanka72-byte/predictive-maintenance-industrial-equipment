"""Single-equipment inference and engineering diagnostic rules."""

from __future__ import annotations

from typing import Any

import joblib
import pandas as pd

from src.config import (
    BEST_MODEL_PATH,
    GB_MODEL_PATH,
    MODEL_FEATURE_COLUMNS,
    OVERSTRAIN_THRESHOLDS,
    RF_MODEL_PATH,
    TYPE_ENCODING_MAP,
)
from src.feature_engineering import create_features


def load_model(model_name: str | None = None):
    """Load the saved best model or a specific named model."""
    if model_name == "Random Forest":
        path = RF_MODEL_PATH
    elif model_name == "Gradient Boosting":
        path = GB_MODEL_PATH
    else:
        path = BEST_MODEL_PATH

    if not path.exists():
        raise FileNotFoundError(
            f"Trained model not found at {path}. Run `python run_pipeline.py` first."
        )
    return joblib.load(path)


def _classify_risk(probability: float) -> tuple[str, str]:
    """Map predicted failure probability to an actionable maintenance risk tier."""
    if probability >= 0.75:
        return "Critical", "Immediate shutdown and inspection recommended."
    if probability >= 0.50:
        return "High", "High likelihood of failure; schedule urgent maintenance."
    if probability >= 0.25:
        return "Moderate", "Elevated risk indicators; monitor sensors closely."
    return "Low", "Operating within normal parameters; continue routine monitoring."


def _evaluate_physics_alerts(
    product_type: str,
    temp_diff: float,
    rpm: float,
    power_w: float,
    overstrain_idx: float,
    tool_wear: float,
) -> list[dict[str, str]]:
    """Flag threshold breaches aligned with AI4I 2020 physical failure modes."""
    alerts: list[dict[str, str]] = []

    if temp_diff < 8.6 and rpm < 1380:
        alerts.append(
            {
                "code": "HDF",
                "title": "Heat Dissipation Warning",
                "detail": (
                    f"Temp difference ({temp_diff:.2f} K) < 8.6 K and RPM ({rpm:.0f}) < 1,380 rpm."
                ),
            }
        )

    if power_w < 3500 or power_w > 9000:
        alerts.append(
            {
                "code": "PWF",
                "title": "Power Envelope Warning",
                "detail": (
                    f"Calculated mechanical power ({power_w:,.0f} W) is outside the 3,500–9,000 W range."
                ),
            }
        )

    limit = OVERSTRAIN_THRESHOLDS.get(product_type, 11000)
    if overstrain_idx > limit:
        alerts.append(
            {
                "code": "OSF",
                "title": "Overstrain Warning",
                "detail": (
                    f"Tool wear × torque ({overstrain_idx:,.0f} min·Nm) exceeds the {limit:,} min·Nm "
                    f"threshold for Type {product_type}."
                ),
            }
        )

    if tool_wear >= 200:
        alerts.append(
            {
                "code": "TWF",
                "title": "High Tool Wear Warning",
                "detail": (
                    f"Tool wear ({tool_wear:.0f} min) has entered the 200–240 min wear-failure zone."
                ),
            }
        )

    return alerts


def predict_failure(
    product_type: str,
    air_temp: float,
    process_temp: float,
    rotational_speed: float,
    torque: float,
    tool_wear: float,
    model_name: str | None = None,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Run feature engineering and failure prediction for one sensor snapshot."""
    ptype = product_type.strip().upper()
    if ptype not in TYPE_ENCODING_MAP:
        raise ValueError(f"Unsupported product type '{product_type}'. Choose L, M, or H.")

    raw_row = pd.DataFrame(
        [
            {
                "Type": ptype,
                "Type_encoded": TYPE_ENCODING_MAP[ptype],
                "Air temperature [K]": float(air_temp),
                "Process temperature [K]": float(process_temp),
                "Rotational speed [rpm]": float(rotational_speed),
                "Torque [Nm]": float(torque),
                "Tool wear [min]": float(tool_wear),
            }
        ]
    )

    engineered_row = create_features(raw_row)
    X_input = engineered_row[MODEL_FEATURE_COLUMNS]

    model = load_model(model_name)
    failure_probability = float(model.predict_proba(X_input)[0, 1])
    predicted_failure = int(failure_probability >= threshold)
    risk_tier, recommendation = _classify_risk(failure_probability)

    temp_diff = float(engineered_row["Temperature difference [K]"].iloc[0])
    power_w = float(engineered_row["Mechanical power [W]"].iloc[0])
    overstrain_idx = float(engineered_row["Tool wear x Torque [min*Nm]"].iloc[0])
    torque_speed_ratio = float(engineered_row["Torque to speed ratio [Nm/rpm]"].iloc[0])
    temp_ratio = float(engineered_row["Process to air temp ratio"].iloc[0])

    alerts = _evaluate_physics_alerts(
        product_type=ptype,
        temp_diff=temp_diff,
        rpm=float(rotational_speed),
        power_w=power_w,
        overstrain_idx=overstrain_idx,
        tool_wear=float(tool_wear),
    )

    return {
        "predicted_failure": predicted_failure,
        "prediction_label": "Failure Likely" if predicted_failure == 1 else "Normal Operation",
        "failure_probability": round(failure_probability, 4),
        "failure_probability_pct": round(failure_probability * 100.0, 2),
        "normal_probability_pct": round((1.0 - failure_probability) * 100.0, 2),
        "threshold": round(float(threshold), 2),
        "risk_tier": risk_tier,
        "recommendation": recommendation,
        "engineered_metrics": {
            "Temperature difference [K]": round(temp_diff, 2),
            "Mechanical power [W]": round(power_w, 1),
            "Tool wear x Torque [min*Nm]": round(overstrain_idx, 1),
            "Torque to speed ratio [Nm/rpm]": round(torque_speed_ratio, 5),
            "Process to air temp ratio": round(temp_ratio, 4),
        },
        "diagnostic_alerts": alerts,
    }
