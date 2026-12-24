"""Data loading, cleaning, encoding, splitting, and imbalance handling utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.config import (
    CATEGORICAL_COLUMNS,
    DATASET_PATH,
    FAILURE_MODE_COLUMNS,
    ID_COLUMNS,
    MODEL_FEATURE_COLUMNS,
    RANDOM_STATE,
    RAW_SENSOR_COLUMNS,
    TARGET_COLUMN,
    TEST_SIZE,
    TYPE_ENCODING_MAP,
)
from src.feature_engineering import create_features


def load_raw_data(path: Path | str = DATASET_PATH) -> pd.DataFrame:
    """Load the AI4I 2020 dataset, stripping any UTF-8 BOM from column headers."""
    df = pd.read_csv(path, encoding="utf-8-sig")
    df.columns = [col.strip() for col in df.columns]
    return df


def inspect_dataset(df: pd.DataFrame) -> dict[str, Any]:
    """Compute a factual summary of the raw dataset."""
    failure_counts = df[TARGET_COLUMN].value_counts().sort_index()
    failure_mode_counts = {
        col: int(df[col].sum()) for col in FAILURE_MODE_COLUMNS if col in df.columns
    }
    type_counts = {str(k): int(v) for k, v in df["Type"].value_counts().items()}

    return {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "column_names": list(df.columns),
        "missing_values_total": int(df.isna().sum().sum()),
        "missing_values_by_column": {k: int(v) for k, v in df.isna().sum().items()},
        "duplicate_rows": int(df.duplicated().sum()),
        "target_distribution": {int(k): int(v) for k, v in failure_counts.items()},
        "failure_rate_pct": round(float(df[TARGET_COLUMN].mean() * 100.0), 4),
        "failure_mode_counts": failure_mode_counts,
        "product_type_counts": type_counts,
    }


def clean_data(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Remove duplicate rows and handle missing values in a reproducible way.

    Returns the cleaned DataFrame and a report dictionary documenting changes.
    """
    cleaned = df.copy()
    initial_rows = len(cleaned)

    # Remove exact duplicate records
    duplicates_removed = int(cleaned.duplicated().sum())
    if duplicates_removed > 0:
        cleaned = cleaned.drop_duplicates().reset_index(drop=True)

    # Handle missing values explicitly: median for numeric, mode for categorical
    missing_before = int(cleaned.isna().sum().sum())
    imputed_columns: dict[str, str] = {}

    for col in cleaned.columns:
        if cleaned[col].isna().any():
            if pd.api.types.is_numeric_dtype(cleaned[col]):
                fill_val = cleaned[col].median()
                cleaned[col] = cleaned[col].fillna(fill_val)
                imputed_columns[col] = f"median ({fill_val:.4f})"
            else:
                mode_series = cleaned[col].mode()
                fill_val = mode_series.iloc[0] if not mode_series.empty else "Unknown"
                cleaned[col] = cleaned[col].fillna(fill_val)
                imputed_columns[col] = f"mode ({fill_val})"

    missing_after = int(cleaned.isna().sum().sum())

    # Strip whitespace in categorical columns
    for col in CATEGORICAL_COLUMNS:
        if col in cleaned.columns:
            cleaned[col] = cleaned[col].astype(str).str.strip().str.upper()

    report = {
        "initial_rows": initial_rows,
        "duplicates_removed": duplicates_removed,
        "final_rows": len(cleaned),
        "missing_before": missing_before,
        "missing_after": missing_after,
        "imputed_columns": imputed_columns,
    }
    return cleaned, report


def encode_categorical(df: pd.DataFrame) -> pd.DataFrame:
    """Encode the ordinal product quality column `Type` (L=0, M=1, H=2)."""
    encoded = df.copy()
    if "Type" not in encoded.columns:
        raise ValueError("Expected column 'Type' not found in DataFrame.")

    mapped = encoded["Type"].astype(str).str.strip().str.upper().map(TYPE_ENCODING_MAP)
    if mapped.isna().any():
        unknown_vals = sorted(encoded.loc[mapped.isna(), "Type"].unique().tolist())
        raise ValueError(f"Unknown values found in 'Type' column: {unknown_vals}")

    encoded["Type_encoded"] = mapped.astype(int)
    return encoded


def prepare_modeling_data(
    df: pd.DataFrame,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> dict[str, Any]:
    """Run cleaning, feature engineering, encoding, leakage removal, and stratified split.

    Drops identifier columns (`UDI`, `Product ID`) and failure-mode indicator flags
    (`TWF`, `HDF`, `PWF`, `OSF`, `RNF`) from X because they directly leak the target.
    """
    cleaned_df, cleaning_report = clean_data(df)
    featured_df = create_features(cleaned_df)
    encoded_df = encode_categorical(featured_df)

    dropped_columns = [
        col for col in [*ID_COLUMNS, *FAILURE_MODE_COLUMNS, "Type"] if col in encoded_df.columns
    ]

    X = encoded_df[MODEL_FEATURE_COLUMNS].copy()
    y = encoded_df[TARGET_COLUMN].astype(int).copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    # Compute an illustrative SMOTE-resampled summary on the training split only
    # (Actual model training applies StandardScaler + SMOTE inside imblearn Pipelines
    # to guarantee zero data leakage during cross-validation and holdout evaluation.)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    smote = SMOTE(random_state=random_state)
    _, y_train_resampled = smote.fit_resample(X_train_scaled, y_train)

    smote_summary = {
        "train_before": {int(k): int(v) for k, v in y_train.value_counts().sort_index().items()},
        "train_after_smote": {
            int(k): int(v) for k, v in pd.Series(y_train_resampled).value_counts().sort_index().items()
        },
        "test_untouched": {int(k): int(v) for k, v in y_test.value_counts().sort_index().items()},
    }

    return {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "cleaned_df": cleaned_df,
        "featured_df": encoded_df,
        "cleaning_report": cleaning_report,
        "dropped_columns": dropped_columns,
        "feature_columns": list(MODEL_FEATURE_COLUMNS),
        "raw_sensor_columns": list(RAW_SENSOR_COLUMNS),
        "smote_summary": smote_summary,
    }
