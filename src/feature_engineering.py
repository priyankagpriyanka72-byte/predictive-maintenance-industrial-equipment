"""Feature engineering utilities for industrial sensor data."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import ENGINEERED_FEATURES, RAW_SENSOR_COLUMNS


def create_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create domain-specific predictive maintenance features from raw sensor readings.

    Engineered features capture physical failure mechanisms documented in the
    AI4I 2020 dataset (heat dissipation, power envelope, and mechanical overstrain):
    - Temperature difference [K]: Process temperature minus Air temperature.
    - Mechanical power [W]: Torque * angular velocity (2 * pi * rpm / 60).
    - Tool wear x Torque [min*Nm]: Proxy for cumulative mechanical overstrain.
    - Torque to speed ratio [Nm/rpm]: Load intensity per unit rotational speed.
    - Process to air temp ratio: Relative thermal load ratio.
    """
    engineered = df.copy()

    missing_cols = [col for col in RAW_SENSOR_COLUMNS if col not in engineered.columns]
    if missing_cols:
        raise ValueError(f"Missing required sensor columns: {missing_cols}")

    air_temp = engineered["Air temperature [K]"].astype(float)
    proc_temp = engineered["Process temperature [K]"].astype(float)
    rpm = engineered["Rotational speed [rpm]"].astype(float)
    torque = engineered["Torque [Nm]"].astype(float)
    tool_wear = engineered["Tool wear [min]"].astype(float)

    # Guard against division by zero if invalid sensor readings are entered
    safe_rpm = rpm.replace(0, np.nan)
    safe_air_temp = air_temp.replace(0, np.nan)

    engineered["Temperature difference [K]"] = proc_temp - air_temp
    engineered["Mechanical power [W]"] = torque * (rpm * 2.0 * np.pi / 60.0)
    engineered["Tool wear x Torque [min*Nm]"] = tool_wear * torque
    engineered["Torque to speed ratio [Nm/rpm]"] = (torque / safe_rpm).fillna(0.0)
    engineered["Process to air temp ratio"] = (proc_temp / safe_air_temp).fillna(0.0)

    return engineered


def get_engineered_feature_names() -> list[str]:
    """Return the ordered list of engineered feature column names."""
    return list(ENGINEERED_FEATURES)


def get_feature_descriptions() -> dict[str, str]:
    """Return plain-English descriptions of each engineered feature."""
    return {
        "Temperature difference [K]": (
            "Process temperature minus air temperature; low differences combined "
            "with low speed indicate poor heat dissipation (HDF risk)."
        ),
        "Mechanical power [W]": (
            "Shaft power computed as Torque × (2π × RPM / 60); operating outside "
            "3,500–9,000 W raises power failure risk (PWF)."
        ),
        "Tool wear x Torque [min*Nm]": (
            "Cumulative overstrain index multiplying tool wear duration by torque; "
            "high values strongly correlate with overstrain failures (OSF)."
        ),
        "Torque to speed ratio [Nm/rpm]": (
            "Mechanical load intensity relative to rotational speed; highlights "
            "heavy-load, low-RPM operating regimes."
        ),
        "Process to air temp ratio": (
            "Normalized thermal ratio measuring relative heating of the process "
            "above ambient air conditions."
        ),
    }
