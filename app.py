"""Interactive Streamlit dashboard for Predictive Maintenance of Industrial Equipment."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

from src.config import (
    DATASET_PATH,
    EVAL_RESULTS_PATH,
    FAILURE_MODE_COLUMNS,
    METADATA_PATH,
    REPORTS_DIR,
    TARGET_COLUMN,
    TYPE_LABELS,
)
from src.feature_engineering import create_features, get_feature_descriptions
from src.predict import predict_failure
from src.preprocessing import load_raw_data

# Page configuration
st.set_page_config(
    page_title="Predictive Maintenance | Industrial Equipment",
    page_icon="⚙️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS for clean industrial analytics styling
st.markdown(
    """
    <style>
        .main-header {
            background: linear-gradient(135deg, #0F2744 0%, #1E3A5F 60%, #0D9488 100%);
            padding: 1.75rem 2rem;
            border-radius: 14px;
            color: #FFFFFF;
            margin-bottom: 1.5rem;
        }
        .main-header h1 {
            margin: 0 0 0.35rem 0;
            font-size: 1.9rem;
            font-weight: 700;
            color: #FFFFFF;
        }
        .main-header p {
            margin: 0;
            font-size: 1rem;
            color: #E2E8F0;
        }
        .kpi-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 12px;
            padding: 1.05rem 1.2rem;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05);
            margin-bottom: 0.75rem;
        }
        .kpi-label {
            font-size: 0.78rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: #64748B;
            margin-bottom: 0.25rem;
        }
        .kpi-value {
            font-size: 1.55rem;
            font-weight: 700;
            color: #0F2744;
            line-height: 1.2;
        }
        .kpi-sub {
            font-size: 0.8rem;
            color: #475569;
            margin-top: 0.2rem;
        }
        .step-card {
            background: #F8FAFC;
            border-left: 4px solid #0D9488;
            border-top: 1px solid #E2E8F0;
            border-right: 1px solid #E2E8F0;
            border-bottom: 1px solid #E2E8F0;
            border-radius: 8px;
            padding: 0.9rem 1rem;
            height: 100%;
            margin-bottom: 0.75rem;
        }
        .step-card h4 {
            margin: 0 0 0.35rem 0;
            color: #0F2744;
            font-size: 0.95rem;
        }
        .step-card p {
            margin: 0;
            font-size: 0.84rem;
            color: #475569;
            line-height: 1.45;
        }
        .result-banner-ok {
            background: #ECFDF5;
            border: 1.5px solid #10B981;
            border-radius: 12px;
            padding: 1.25rem 1.4rem;
            color: #065F46;
        }
        .result-banner-fail {
            background: #FEF2F2;
            border: 1.5px solid #DC2626;
            border-radius: 12px;
            padding: 1.25rem 1.4rem;
            color: #991B1B;
        }
        .result-banner-warn {
            background: #FFFBEB;
            border: 1.5px solid #D97706;
            border-radius: 12px;
            padding: 1.25rem 1.4rem;
            color: #92400E;
        }
        .section-title {
            font-size: 1.25rem;
            font-weight: 700;
            color: #0F2744;
            margin: 1rem 0 0.6rem 0;
            border-bottom: 2px solid #E2E8F0;
            padding-bottom: 0.35rem;
        }
        .winner-pill {
            display: inline-block;
            background: #0D9488;
            color: #FFFFFF;
            padding: 0.22rem 0.65rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
            margin-left: 0.4rem;
        }
        .stButton > button[kind="primary"] {
            background-color: #1E3A5F;
            border-color: #1E3A5F;
            color: #FFFFFF;
            font-weight: 600;
        }
        .stButton > button[kind="primary"]:hover {
            background-color: #0D9488;
            border-color: #0D9488;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def load_dataset() -> pd.DataFrame:
    df = load_raw_data(DATASET_PATH)
    return create_features(df)


@st.cache_data
def load_artifacts() -> tuple[dict, dict]:
    with open(METADATA_PATH, "r", encoding="utf-8") as f:
        metadata = json.load(f)
    with open(EVAL_RESULTS_PATH, "r", encoding="utf-8") as f:
        eval_results = json.load(f)
    return metadata, eval_results


def render_kpi(label: str, value: str, sub: str = "") -> None:
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-sub">{sub}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_hero() -> None:
    st.markdown(
        """
        <div class="main-header">
            <h1>Predictive Maintenance for Industrial Equipment</h1>
            <p>End-to-end machine learning system for forecasting machine failures from real-time sensor telemetry — trained on the AI4I 2020 Predictive Maintenance Dataset.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_image_if_exists(filename: str, caption: str) -> None:
    img_path = REPORTS_DIR / filename
    if img_path.exists():
        st.image(str(img_path), caption=caption, use_container_width=True)
    else:
        st.warning(f"Chart `{filename}` not found. Run `python run_pipeline.py` to generate it.")


def page_overview(df: pd.DataFrame, metadata: dict, eval_results: dict) -> None:
    render_hero()

    ds = metadata["dataset_summary"]
    sel = metadata["selection_info"]
    best_name = sel["best_model_name"]
    best_metrics = eval_results[best_name]

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi("Total Records", f"{ds['rows']:,}", f"{ds['columns']} original columns")
    with c2:
        render_kpi(
            "Failure Rate",
            f"{ds['failure_rate_pct']:.2f}%",
            f"{ds['target_distribution']['1']:,} failure / {ds['target_distribution']['0']:,} normal",
        )
    with c3:
        render_kpi("Selected Model", best_name, "Chosen by F1-score & Recall")
    with c4:
        render_kpi(
            "Test F1 / Recall",
            f"{best_metrics['f1_score']:.3f} / {best_metrics['recall']:.3f}",
            f"ROC-AUC: {best_metrics['roc_auc']:.3f}",
        )

    st.markdown('<div class="section-title">Project Objective & Methodology</div>', unsafe_allow_html=True)
    st.write(
        "Unplanned industrial downtime is costly and hazardous. This system uses historical "
        "machine sensor measurements from the **UCI AI4I 2020 Predictive Maintenance Dataset** "
        "(10,000 operating snapshots) to predict whether a piece of equipment is likely to fail "
        "before a breakdown occurs. Identifier columns (`UDI`, `Product ID`) and direct failure-mode "
        "flags (`TWF`, `HDF`, `PWF`, `OSF`, `RNF`) are strictly excluded from model features to avoid "
        "target leakage."
    )

    p1, p2, p3, p4 = st.columns(4)
    with p1:
        st.markdown(
            """
            <div class="step-card">
                <h4>1. Data Preprocessing</h4>
                <p>Duplicate removal, median/mode missing-value handling, ordinal encoding of product quality (L/M/H), and stratified 80/20 train-test split.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with p2:
        st.markdown(
            """
            <div class="step-card">
                <h4>2. Feature Engineering</h4>
                <p>Derived 5 physical features: temperature difference, mechanical power (W), wear × torque overstrain index, torque/speed ratio, and thermal ratio.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with p3:
        st.markdown(
            """
            <div class="step-card">
                <h4>3. Leak-Free SMOTE & Training</h4>
                <p>Encapsulated StandardScaler + SMOTE inside imbalanced-learn Pipelines so balancing occurs only inside training folds for Random Forest & Gradient Boosting.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with p4:
        st.markdown(
            """
            <div class="step-card">
                <h4>4. Evaluation & Deployment</h4>
                <p>Evaluated on the untouched 20% imbalanced test set using Accuracy, Precision, Recall, F1-score, ROC-AUC, and confusion matrices; served via Streamlit.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    col_left, col_right = st.columns([1.15, 1])
    with col_left:
        st.markdown('<div class="section-title">Engineered Features</div>', unsafe_allow_html=True)
        feat_desc = [
            {"Feature": k, "Engineering Rationale": v}
            for k, v in get_feature_descriptions().items()
        ]
        st.dataframe(pd.DataFrame(feat_desc), use_container_width=True, hide_index=True)

    with col_right:
        st.markdown('<div class="section-title">Failure Mode Breakdown (Reference Only)</div>', unsafe_allow_html=True)
        mode_labels = {
            "TWF": "Tool Wear Failure (TWF)",
            "HDF": "Heat Dissipation Failure (HDF)",
            "PWF": "Power Failure (PWF)",
            "OSF": "Overstrain Failure (OSF)",
            "RNF": "Random Failure (RNF)",
        }
        mode_df = pd.DataFrame(
            [
                {"Failure Mode": mode_labels[k], "Occurrences": v}
                for k, v in ds["failure_mode_counts"].items()
            ]
        ).sort_values("Occurrences", ascending=True)

        fig, ax = plt.subplots(figsize=(6.2, 3.3))
        bars = ax.barh(mode_df["Failure Mode"], mode_df["Occurrences"], color="#1E3A5F")
        for bar, val in zip(bars, mode_df["Occurrences"]):
            ax.text(val + 2, bar.get_y() + bar.get_height() / 2, str(val), va="center", fontweight="bold", fontsize=9)
        ax.set_xlim(0, max(mode_df["Occurrences"]) * 1.18)
        ax.set_xlabel("Count in Dataset")
        ax.set_title("Recorded Failure Mode Occurrences", fontsize=11, fontweight="bold")
        sns.despine(ax=ax)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    st.info(
        f"**Data Quality Audit:** {metadata['cleaning_report']['initial_rows']:,} rows loaded • "
        f"{metadata['cleaning_report']['missing_before']} missing values • "
        f"{metadata['cleaning_report']['duplicates_removed']} duplicate rows removed • "
        f"Training split: {sum(metadata['smote_summary']['train_before'].values()):,} rows "
        f"(balanced to {sum(metadata['smote_summary']['train_after_smote'].values()):,} via SMOTE) • "
        f"Held-out test split: {sum(metadata['smote_summary']['test_untouched'].values()):,} untouched rows."
    )


def page_dataset(df: pd.DataFrame, metadata: dict) -> None:
    st.markdown("## Dataset Exploration & Visualization")
    st.caption("Explore raw sensor telemetry, engineered features, correlations, and class-imbalance handling.")

    with st.expander("Filter & Inspect Dataset Records", expanded=True):
        f1, f2, f3 = st.columns([1, 1, 1.5])
        with f1:
            selected_types = st.multiselect(
                "Product Quality Type",
                options=["L", "M", "H"],
                default=["L", "M", "H"],
            )
        with f2:
            status_filter = st.selectbox(
                "Machine Failure Status",
                options=["All", "Normal (0)", "Failure (1)"],
            )
        with f3:
            sample_rows = st.slider("Number of preview rows", 5, 50, 12)

        filtered = df[df["Type"].isin(selected_types)].copy()
        if status_filter == "Normal (0)":
            filtered = filtered[filtered[TARGET_COLUMN] == 0]
        elif status_filter == "Failure (1)":
            filtered = filtered[filtered[TARGET_COLUMN] == 1]

        st.write(f"Showing **{len(filtered):,}** matching records (previewing first **{min(sample_rows, len(filtered))}** rows).")
        st.dataframe(filtered.head(sample_rows), use_container_width=True, hide_index=True)

    tab1, tab2, tab3, tab4 = st.tabs(
        ["Class Imbalance", "Sensor Distributions", "Correlation Matrix", "Interactive Scatter Explorer"]
    )
    with tab1:
        render_image_if_exists(
            "class_distribution.png",
            "Class distribution before and after SMOTE resampling (applied strictly to training data).",
        )
        col_a, col_b = st.columns(2)
        with col_a:
            type_counts = df["Type"].value_counts().reindex(["L", "M", "H"])
            fig, ax = plt.subplots(figsize=(5.5, 3.6))
            bars = ax.bar(type_counts.index, type_counts.values, color=["#1E3A5F", "#0D9488", "#3B82F6"], width=0.55)
            for bar, val in zip(bars, type_counts.values):
                ax.text(bar.get_x() + bar.get_width() / 2, val + 80, f"{val:,}", ha="center", fontweight="bold")
            ax.set_title("Product Quality Variant Distribution")
            ax.set_ylabel("Count")
            ax.set_ylim(0, type_counts.max() * 1.18)
            sns.despine(ax=ax)
            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)
        with col_b:
            fail_by_type = df.groupby("Type")[TARGET_COLUMN].mean().reindex(["L", "M", "H"]) * 100
            fig, ax = plt.subplots(figsize=(5.5, 3.6))
            bars = ax.bar(fail_by_type.index, fail_by_type.values, color="#DC2626", width=0.55)
            for bar, val in zip(bars, fail_by_type.values):
                ax.text(bar.get_x() + bar.get_width() / 2, val + 0.12, f"{val:.2f}%", ha="center", fontweight="bold")
            ax.set_title("Failure Rate by Product Quality Variant")
            ax.set_ylabel("Failure Rate (%)")
            ax.set_ylim(0, fail_by_type.max() * 1.25)
            sns.despine(ax=ax)
            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

    with tab2:
        render_image_if_exists(
            "sensor_distributions.png",
            "Kernel density distributions comparing normal operation vs. equipment failures across sensors.",
        )

    with tab3:
        render_image_if_exists(
            "correlation_heatmap.png",
            "Pearson correlation matrix across encoded type, raw sensors, engineered features, and failure target.",
        )

    with tab4:
        numeric_options = [
            "Temperature difference [K]",
            "Mechanical power [W]",
            "Tool wear x Torque [min*Nm]",
            "Torque to speed ratio [Nm/rpm]",
            "Rotational speed [rpm]",
            "Torque [Nm]",
            "Tool wear [min]",
            "Air temperature [K]",
            "Process temperature [K]",
        ]
        sc1, sc2 = st.columns(2)
        with sc1:
            x_col = st.selectbox("X-axis feature", numeric_options, index=4)
        with sc2:
            y_col = st.selectbox("Y-axis feature", numeric_options, index=5)

        fig, ax = plt.subplots(figsize=(10, 5.2))
        normal_df = df[df[TARGET_COLUMN] == 0]
        fail_df = df[df[TARGET_COLUMN] == 1]
        ax.scatter(
            normal_df[x_col],
            normal_df[y_col],
            alpha=0.28,
            s=14,
            color="#1E3A5F",
            label="No Failure (0)",
        )
        ax.scatter(
            fail_df[x_col],
            fail_df[y_col],
            alpha=0.85,
            s=28,
            color="#DC2626",
            edgecolors="white",
            linewidth=0.3,
            label="Failure (1)",
        )
        ax.set_xlabel(x_col, fontsize=10.5)
        ax.set_ylabel(y_col, fontsize=10.5)
        ax.set_title(f"{y_col} vs. {x_col} (Colored by Failure Outcome)", fontweight="bold")
        ax.legend(frameon=True)
        sns.despine(ax=ax)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with st.expander("Descriptive Statistics (Raw + Engineered Features)"):
        st.dataframe(df.drop(columns=["UDI", *FAILURE_MODE_COLUMNS], errors="ignore").describe().T.round(3), use_container_width=True)


def page_models(metadata: dict, eval_results: dict) -> None:
    st.markdown("## Model Performance Comparison & Feature Importance")
    sel = metadata["selection_info"]
    best_name = sel["best_model_name"]
    cv_results = metadata["cv_results"]

    st.success(
        f"**Selected Best Model: {best_name}** — "
        f"Selection Criterion: *{sel['criterion']}* | "
        f"Selection Scores: "
        + " • ".join(f"{name}: **{score:.4f}**" for name, score in sel["selection_scores"].items())
    )

    # Summary comparison table (Held-out Test Set)
    st.markdown('<div class="section-title">Held-Out Test Set Metrics (Untouched 20% Stratified Split)</div>', unsafe_allow_html=True)
    test_rows = []
    for name, m in eval_results.items():
        test_rows.append(
            {
                "Model": f"{name} ★ (Selected)" if name == best_name else name,
                "Accuracy": f"{m['accuracy']:.4f}",
                "Precision": f"{m['precision']:.4f}",
                "Recall": f"{m['recall']:.4f}",
                "F1-Score": f"{m['f1_score']:.4f}",
                "ROC-AUC": f"{m['roc_auc']:.4f}",
                "PR-AUC": f"{m['pr_auc']:.4f}",
                "TN / FP / FN / TP": f"{m['tn']} / {m['fp']} / {m['fn']} / {m['tp']}",
            }
        )
    st.dataframe(pd.DataFrame(test_rows), use_container_width=True, hide_index=True)

    # Cross-validation table
    with st.expander("5-Fold Stratified Cross-Validation Results (Training Set Only)"):
        cv_rows = []
        for name, cv in cv_results.items():
            cv_rows.append(
                {
                    "Model": name,
                    "CV Accuracy": f"{cv['accuracy_mean']:.4f} ± {cv['accuracy_std']:.4f}",
                    "CV Precision": f"{cv['precision_mean']:.4f} ± {cv['precision_std']:.4f}",
                    "CV Recall": f"{cv['recall_mean']:.4f} ± {cv['recall_std']:.4f}",
                    "CV F1-Score": f"{cv['f1_mean']:.4f} ± {cv['f1_std']:.4f}",
                    "CV ROC-AUC": f"{cv['roc_auc_mean']:.4f} ± {cv['roc_auc_std']:.4f}",
                }
            )
        st.dataframe(pd.DataFrame(cv_rows), use_container_width=True, hide_index=True)

    tab1, tab2, tab3, tab4 = st.tabs(
        ["Metrics Comparison", "Confusion Matrices", "ROC & Precision-Recall", "Feature Importance"]
    )
    with tab1:
        render_image_if_exists(
            "model_comparison.png",
            "Comparison of Accuracy, Precision, Recall, F1-Score, and ROC-AUC on the held-out test set.",
        )

    with tab2:
        render_image_if_exists(
            "confusion_matrices.png",
            "Side-by-side confusion matrices showing True Negatives, False Positives, False Negatives, and True Positives.",
        )
        m1, m2 = st.columns(2)
        for col, name in zip([m1, m2], eval_results.keys()):
            m = eval_results[name]
            with col:
                st.markdown(f"**{name}**")
                st.write(
                    f"- True Negatives (correctly cleared): **{m['tn']:,}**\n"
                    f"- False Positives (unnecessary alerts): **{m['fp']:,}**\n"
                    f"- False Negatives (missed failures): **{m['fn']:,}**\n"
                    f"- True Positives (caught failures): **{m['tp']:,}**"
                )

    with tab3:
        render_image_if_exists(
            "roc_pr_curves.png",
            "Threshold-independent ROC and Precision-Recall curves evaluated on the imbalanced test set.",
        )

    with tab4:
        col_chart, col_tbl = st.columns([1.3, 1])
        with col_chart:
            render_image_if_exists(
                "feature_importance.png",
                f"Ranked feature importances for {best_name}. Teal bars represent engineered features.",
            )
        with col_tbl:
            chosen_imp_model = st.selectbox(
                "Inspect feature importance table for:",
                options=list(metadata["feature_importances"].keys()),
                index=list(metadata["feature_importances"].keys()).index(best_name),
            )
            imp_df = pd.DataFrame(metadata["feature_importances"][chosen_imp_model])
            imp_df["Share (%)"] = (imp_df["importance"] * 100).round(2)
            imp_df = imp_df.rename(columns={"feature": "Feature", "importance": "Importance"})
            st.dataframe(imp_df, use_container_width=True, hide_index=True)


def _apply_preset(preset: dict) -> None:
    for key, val in preset.items():
        st.session_state[key] = val


def page_prediction(metadata: dict, eval_results: dict) -> None:
    st.markdown("## Live Equipment Failure Prediction")
    st.caption(
        "Enter current sensor telemetry below to predict failure likelihood, review engineered "
        "physical indices, and inspect threshold-based engineering diagnostics."
    )

    best_name = metadata["selection_info"]["best_model_name"]

    # Initialize default session state values
    defaults = {
        "inp_type": "M",
        "inp_air": 300.0,
        "inp_proc": 310.0,
        "inp_rpm": 1500,
        "inp_torque": 40.0,
        "inp_wear": 100,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

    st.markdown("**Quick-Fill Test Scenarios:**")
    b1, b2, b3, b4 = st.columns(4)
    with b1:
        if st.button("Normal Operation", use_container_width=True):
            _apply_preset(
                {"inp_type": "M", "inp_air": 298.8, "inp_proc": 309.4, "inp_rpm": 1560, "inp_torque": 38.5, "inp_wear": 55}
            )
    with b2:
        if st.button("Heat Dissipation Risk", use_container_width=True):
            _apply_preset(
                {"inp_type": "L", "inp_air": 302.6, "inp_proc": 310.6, "inp_rpm": 1330, "inp_torque": 48.0, "inp_wear": 115}
            )
    with b3:
        if st.button("Overstrain Risk", use_container_width=True):
            _apply_preset(
                {"inp_type": "L", "inp_air": 300.2, "inp_proc": 310.4, "inp_rpm": 1350, "inp_torque": 62.0, "inp_wear": 215}
            )
    with b4:
        if st.button("Power Overload Risk", use_container_width=True):
            _apply_preset(
                {"inp_type": "H", "inp_air": 299.5, "inp_proc": 309.5, "inp_rpm": 1320, "inp_torque": 71.0, "inp_wear": 90}
            )

    st.markdown("---")
    input_col, result_col = st.columns([1.05, 1.15])

    with input_col:
        st.markdown('<div class="section-title">Equipment Sensor Inputs</div>', unsafe_allow_html=True)

        product_type = st.selectbox(
            "Product Quality Variant",
            options=["L", "M", "H"],
            format_func=lambda x: TYPE_LABELS[x],
            key="inp_type",
        )
        r1, r2 = st.columns(2)
        with r1:
            air_temp = st.number_input(
                "Air temperature [K]", min_value=290.0, max_value=315.0, step=0.1, key="inp_air"
            )
            rotational_speed = st.number_input(
                "Rotational speed [rpm]", min_value=500, max_value=3500, step=10, key="inp_rpm"
            )
            tool_wear = st.number_input(
                "Tool wear [min]", min_value=0, max_value=300, step=1, key="inp_wear"
            )
        with r2:
            process_temp = st.number_input(
                "Process temperature [K]", min_value=295.0, max_value=325.0, step=0.1, key="inp_proc"
            )
            torque = st.number_input(
                "Torque [Nm]", min_value=0.0, max_value=100.0, step=0.5, key="inp_torque"
            )
            model_choice = st.selectbox(
                "Model to use",
                options=[f"Best Model ({best_name})", "Random Forest", "Gradient Boosting"],
            )

        threshold = st.slider(
            "Classification Decision Threshold",
            min_value=0.10,
            max_value=0.90,
            value=0.50,
            step=0.05,
            help="Lower thresholds increase Recall (catch more failures) at the expense of more false alarms.",
        )

        selected_model_arg = None if model_choice.startswith("Best Model") else model_choice
        run_pred = st.button("Predict Failure Risk", type="primary", use_container_width=True)

    # Always show prediction reactively so scenario buttons update immediately
    if run_pred or True:
        result = predict_failure(
            product_type=product_type,
            air_temp=float(air_temp),
            process_temp=float(process_temp),
            rotational_speed=float(rotational_speed),
            torque=float(torque),
            tool_wear=float(tool_wear),
            model_name=selected_model_arg,
            threshold=float(threshold),
        )

    with result_col:
        st.markdown('<div class="section-title">Failure Prediction Result</div>', unsafe_allow_html=True)

        if result["predicted_failure"] == 1:
            banner_cls = "result-banner-fail"
            headline = "Equipment Likely to Fail"
        elif result["risk_tier"] == "Moderate":
            banner_cls = "result-banner-warn"
            headline = "Elevated Risk — Monitor Closely"
        else:
            banner_cls = "result-banner-ok"
            headline = "Normal Operation Expected"

        st.markdown(
            f"""
            <div class="{banner_cls}">
                <div style="font-size:0.8rem;font-weight:700;text-transform:uppercase;letter-spacing:0.05em;">
                    Model Output ({model_choice}) • Threshold {result['threshold']:.2f}
                </div>
                <div style="font-size:1.55rem;font-weight:700;margin:0.25rem 0;">{headline}</div>
                <div style="font-size:0.95rem;">
                    Failure Probability: <strong>{result['failure_probability_pct']:.2f}%</strong> &nbsp;|&nbsp;
                    Risk Tier: <strong>{result['risk_tier']}</strong>
                </div>
                <div style="font-size:0.88rem;margin-top:0.35rem;">{result['recommendation']}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("**Failure Probability Gauge**")
        st.progress(min(max(result["failure_probability"], 0.0), 1.0))

        m_left, m_right = st.columns(2)
        with m_left:
            render_kpi("Failure Probability", f"{result['failure_probability_pct']:.2f}%", f"Risk Tier: {result['risk_tier']}")
        with m_right:
            render_kpi("Normal Probability", f"{result['normal_probability_pct']:.2f}%", "Complement probability")

        st.markdown("**Derived Engineered Features**")
        eng_df = pd.DataFrame(
            [{"Feature": k, "Computed Value": v} for k, v in result["engineered_metrics"].items()]
        )
        st.dataframe(eng_df, use_container_width=True, hide_index=True)

        if result["diagnostic_alerts"]:
            st.markdown("**Physics-Based Threshold Alerts**")
            for alert in result["diagnostic_alerts"]:
                st.warning(f"**[{alert['code']}] {alert['title']}:** {alert['detail']}")
        else:
            st.success("No physical failure-mode threshold breaches detected for these sensor readings.")

    st.markdown('<div class="section-title">Key Feature Drivers (Best Model)</div>', unsafe_allow_html=True)
    render_image_if_exists(
        "feature_importance.png",
        f"Global feature importance ranking for {best_name} — shows which sensor readings most strongly influence failure predictions.",
    )


def main() -> None:
    if not METADATA_PATH.exists() or not EVAL_RESULTS_PATH.exists():
        st.error(
            "Model artifacts not found. Please run `python run_pipeline.py` from the project root first "
            "to preprocess the dataset, train the models, and compute evaluation metrics."
        )
        st.stop()

    df = load_dataset()
    metadata, eval_results = load_artifacts()
    best_name = metadata["selection_info"]["best_model_name"]
    best_metrics = eval_results[best_name]

    with st.sidebar:
        st.markdown("### Predictive Maintenance")
        st.caption("AI4I 2020 Sensor Analytics")
        page = st.radio(
            "Navigation",
            options=[
                "Project Overview",
                "Dataset Visualization",
                "Model Comparison",
                "Failure Prediction",
            ],
            label_visibility="collapsed",
        )
        st.markdown("---")
        st.markdown("**Active Production Model**")
        st.write(f"**{best_name}**")
        st.metric("Test F1-Score", f"{best_metrics['f1_score']:.4f}")
        st.metric("Test Recall", f"{best_metrics['recall']:.4f}")
        st.metric("Test Precision", f"{best_metrics['precision']:.4f}")
        st.metric("Test Accuracy", f"{best_metrics['accuracy']:.4f}")
        st.markdown("---")
        st.caption(
            "Dataset: UCI AI4I 2020 (10,000 rows)\n\n"
            "Leak-free pipeline with StandardScaler + SMOTE inside training folds."
        )

    if page == "Project Overview":
        page_overview(df, metadata, eval_results)
    elif page == "Dataset Visualization":
        page_dataset(df, metadata)
    elif page == "Model Comparison":
        page_models(metadata, eval_results)
    else:
        page_prediction(metadata, eval_results)


if __name__ == "__main__":
    main()
