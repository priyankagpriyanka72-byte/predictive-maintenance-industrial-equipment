"""Central configuration constants and file paths for the project."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"

DATASET_PATH = DATA_DIR / "ai4i2020.csv"
BEST_MODEL_PATH = MODELS_DIR / "best_model.joblib"
RF_MODEL_PATH = MODELS_DIR / "random_forest.joblib"
GB_MODEL_PATH = MODELS_DIR / "gradient_boosting.joblib"
METADATA_PATH = MODELS_DIR / "model_metadata.json"
EVAL_RESULTS_PATH = MODELS_DIR / "evaluation_results.json"

RANDOM_STATE = 42
TEST_SIZE = 0.2

ID_COLUMNS = ["UDI", "Product ID"]
TARGET_COLUMN = "Machine failure"
FAILURE_MODE_COLUMNS = ["TWF", "HDF", "PWF", "OSF", "RNF"]

RAW_SENSOR_COLUMNS = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]

CATEGORICAL_COLUMNS = ["Type"]
TYPE_ENCODING_MAP = {"L": 0, "M": 1, "H": 2}
TYPE_LABELS = {
    "L": "L — Low Quality Variant (50% of products)",
    "M": "M — Medium Quality Variant (30% of products)",
    "H": "H — High Quality Variant (20% of products)",
}

# Overstrain failure product thresholds (min * Nm) per AI4I 2020 dataset docs
OVERSTRAIN_THRESHOLDS = {"L": 11000, "M": 12000, "H": 13000}

ENGINEERED_FEATURES = [
    "Temperature difference [K]",
    "Mechanical power [W]",
    "Tool wear x Torque [min*Nm]",
    "Torque to speed ratio [Nm/rpm]",
    "Process to air temp ratio",
]

MODEL_FEATURE_COLUMNS = [
    "Type_encoded",
    *RAW_SENSOR_COLUMNS,
    *ENGINEERED_FEATURES,
]
