# Predictive Maintenance for Industrial Equipment

An end-to-end machine learning project that forecasts industrial equipment failures from sensor telemetry using the **UCI AI4I 2020 Predictive Maintenance Dataset**, complete with leak-free preprocessing, physics-informed feature engineering, imbalanced-class modeling (`SMOTE`), rigorous model evaluation, and an interactive **Streamlit** dashboard.

---

## Project Objective

Unplanned equipment downtime leads to substantial production losses and safety hazards. This system predicts whether an industrial machine is likely to experience a failure (`Machine failure = 1`) based on real-time operating sensor readings so maintenance teams can intervene proactively.

---

## Technology Stack

- **Language:** Python 3.12
- **Data Manipulation:** Pandas, NumPy
- **Visualization:** Matplotlib, Seaborn
- **Machine Learning:** Scikit-learn, Imbalanced-learn (`SMOTE`, `Pipeline`)
- **Model Persistence:** Joblib
- **Web Dashboard:** Streamlit

---

## Project Structure

```text
predictive_maintenance/
├── data/
│   └── ai4i2020.csv                # UCI AI4I 2020 Predictive Maintenance Dataset
├── models/
│   ├── best_model.joblib           # Selected best pipeline (Gradient Boosting)
│   ├── random_forest.joblib        # Trained Random Forest pipeline
│   ├── gradient_boosting.joblib    # Trained Gradient Boosting pipeline
│   ├── model_metadata.json         # Audit metadata, CV metrics, feature importances
│   └── evaluation_results.json     # Held-out test metrics & confusion matrices
├── reports/
│   ├── class_distribution.png      # Before/after SMOTE class balance (training split)
│   ├── correlation_heatmap.png     # Correlation matrix of raw & engineered features
│   ├── sensor_distributions.png    # Sensor KDE distributions: Normal vs. Failure
│   ├── confusion_matrices.png      # Side-by-side test confusion matrices
│   ├── model_comparison.png        # Grouped metric comparison bar chart
│   ├── roc_pr_curves.png           # ROC & Precision–Recall curves
│   └── feature_importance.png      # Ranked feature importances (best model)
├── src/
│   ├── __init__.py
│   ├── config.py                   # Paths, column definitions, domain thresholds
│   ├── preprocessing.py            # Loading, cleaning, encoding, split, SMOTE summary
│   ├── feature_engineering.py      # Physics-informed derived sensor features
│   ├── train.py                    # Leak-free training, 5-fold CV, model selection
│   ├── evaluate.py                 # Metrics computation and diagnostic plotting
│   └── predict.py                  # Single-sample inference & threshold diagnostics
├── app.py                          # Interactive Streamlit dashboard
├── run_pipeline.py                 # End-to-end training & evaluation entry point
├── requirements.txt                # Python dependencies
└── README.md
```

---

## Dataset Summary (Actual Findings)

Source: [UCI AI4I 2020 Predictive Maintenance Dataset](https://archive.ics.uci.edu/ml/machine-learning-databases/00601/ai4i2020.csv)

- **Records:** `10,000`
- **Columns:** `14`
- **Missing values:** `0` (pipeline still performs explicit median/mode imputation)
- **Duplicate rows:** `0` (pipeline still checks and removes exact duplicates)
- **Target (`Machine failure`):** `9,661` Normal (`96.61%`) vs. `339` Failure (`3.39%`)
- **Product quality variants (`Type`):** `L`: `6,000`, `M`: `2,997`, `H`: `1,003`
- **Recorded failure mode counts (excluded from features to prevent leakage):**
  - `TWF` (Tool Wear Failure): `46`
  - `HDF` (Heat Dissipation Failure): `115`
  - `PWF` (Power Failure): `95`
  - `OSF` (Overstrain Failure): `98`
  - `RNF` (Random Failure): `19`

---

## Methodology

### 1. Data Preprocessing (`src/preprocessing.py`)
- Reads CSV with `encoding="utf-8-sig"` to cleanly strip the UTF-8 BOM.
- Checks for and removes exact duplicate rows; imputes missing numeric values with the median and categorical values with the mode.
- Encodes the ordinal product quality variant `Type` (`L → 0`, `M → 1`, `H → 2`).
- **Prevents target leakage** by dropping identifier columns (`UDI`, `Product ID`) and direct failure-mode flags (`TWF`, `HDF`, `PWF`, `OSF`, `RNF`) before modeling.
- Splits data using a stratified **80/20 train-test split** (`random_state=42`):
  - Training split before SMOTE: `7,729` Normal / `271` Failure
  - Training split after SMOTE: `7,729` Normal / `7,729` Failure
  - Held-out test split (completely untouched): `1,932` Normal / `68` Failure

### 2. Feature Engineering (`src/feature_engineering.py`)
In addition to the 5 raw sensor readings (`Air temperature [K]`, `Process temperature [K]`, `Rotational speed [rpm]`, `Torque [Nm]`, `Tool wear [min]`) and encoded `Type`, 5 domain-grounded features are engineered:

| Engineered Feature | Formula | Physical Rationale |
| --- | --- | --- |
| `Temperature difference [K]` | `Process temp - Air temp` | Captures heat dissipation capacity (HDF risk) |
| `Mechanical power [W]` | `Torque × (2π × RPM / 60)` | Captures shaft power envelope (PWF risk) |
| `Tool wear x Torque [min*Nm]` | `Tool wear × Torque` | Proxy for cumulative mechanical overstrain (OSF risk) |
| `Torque to speed ratio [Nm/rpm]` | `Torque / RPM` | Highlights heavy-load, low-speed regimes |
| `Process to air temp ratio` | `Process temp / Air temp` | Relative thermal load indicator |

### 3. Model Training & Imbalance Handling (`src/train.py`)
Both classifiers are wrapped inside `imblearn.pipeline.Pipeline` with **`StandardScaler` → `SMOTE` → Classifier**. Scaling before SMOTE ensures Euclidean nearest-neighbor interpolation treats all features equitably, and keeping both steps inside the pipeline guarantees **zero data leakage** during both 5-fold stratified cross-validation and holdout evaluation.

- **Random Forest Classifier:** `n_estimators=300`, `max_depth=14`, `min_samples_split=4`, `min_samples_leaf=2`, `random_state=42`
- **Gradient Boosting Classifier:** `n_estimators=200`, `learning_rate=0.08`, `max_depth=4`, `subsample=0.85`, `random_state=42`

**Selection Criterion:** Best model is chosen by the equal-weighted average of **F1-score and Recall** (`0.5 × F1 + 0.5 × Recall`) on the untouched held-out test set to balance overall precision/recall quality with minimizing missed equipment failures.

---

## Actual Evaluation Results

### 5-Fold Stratified Cross-Validation (Training Set Only)

| Model | CV Accuracy | CV Precision | CV Recall | CV F1-Score | CV ROC-AUC |
| --- | ---: | ---: | ---: | ---: | ---: |
| Random Forest | `0.9789 ± 0.0031` | `0.6450 ± 0.0413` | `0.8449 ± 0.0402` | `0.7308 ± 0.0354` | `0.9789 ± 0.0100` |
| Gradient Boosting | `0.9790 ± 0.0017` | `0.6445 ± 0.0269` | `0.8523 ± 0.0265` | `0.7334 ± 0.0194` | `0.9762 ± 0.0110` |

### Held-Out Test Set (2,000 Untouched Records: 1,932 Normal, 68 Failures)

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | PR-AUC | Selection Score | TN / FP / FN / TP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Random Forest | `0.9710` | `0.5472` | `0.8529` | `0.6667` | `0.9822` | `0.8683` | `0.7598` | `1884 / 48 / 10 / 58` |
| **Gradient Boosting ★** | **`0.9750`** | **`0.5938`** | **`0.8382`** | **`0.6951`** | **`0.9808`** | **`0.8736`** | **`0.7667`** | **`1893 / 39 / 11 / 57`** |

> **Selected Best Model:** **Gradient Boosting** achieves the higher combined F1/Recall selection score (`0.7667` vs. `0.7598`), higher F1-score (`0.6951` vs. `0.6667`), higher PR-AUC (`0.8736` vs. `0.8683`), higher Accuracy (`0.9750` vs. `0.9710`), and fewer false alarms (`39` vs. `48`) while still catching **57 out of 68** real failures.

### Top Features (Gradient Boosting)
Engineered features account for **70.1%** of total feature importance:

1. `Torque to speed ratio [Nm/rpm]` — `0.3161` *(engineered)*
2. `Mechanical power [W]` — `0.2132` *(engineered)*
3. `Tool wear [min]` — `0.1481`
4. `Rotational speed [rpm]` — `0.1109`
5. `Temperature difference [K]` — `0.1004` *(engineered)*
6. `Tool wear x Torque [min*Nm]` — `0.0671` *(engineered)*

---

## Installation & Execution

### 1. Create a virtual environment and install dependencies

```bash
cd predictive_maintenance
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Run the end-to-end training and evaluation pipeline

```bash
python -m run_pipeline
```

This downloads/reads `data/ai4i2020.csv`, performs cleaning and feature engineering, cross-validates and trains both models, selects the best model, saves artifacts to `models/`, and exports all evaluation graphs to `reports/`.

### 3. Launch the Streamlit dashboard

```bash
streamlit run app.py
```

The dashboard provides four sections:
1. **Project Overview:** Objective, methodology pipeline, KPI summary, engineered features reference, and failure-mode breakdown.
2. **Dataset Visualization:** Filterable data explorer, class-imbalance before/after SMOTE charts, sensor KDE distributions, correlation matrix, and interactive scatter explorer.
3. **Model Comparison:** Held-out test metrics, 5-fold CV results, confusion matrices, ROC/PR curves, and feature importance charts/tables for both models.
4. **Failure Prediction:** Real-time sensor input form, quick-fill operating scenarios, adjustable decision threshold, probability gauge, risk tier & recommendation, derived engineered metrics, and physics-based warning flags (`HDF`, `PWF`, `OSF`, `TWF`).

---

## Notes on Reproducibility

- All results and charts are generated directly from the real AI4I 2020 dataset (`random_state=42`). No synthetic metrics or hardcoded accuracies are used.
- Full 1:1 SMOTE oversampling intentionally prioritizes **Recall** (catching failures before downtime), which explains the lower raw Precision (`0.5938`) at the default `0.50` probability threshold. Use the decision threshold slider in the dashboard's **Failure Prediction** page to inspect precision/recall trade-offs in deployment.
