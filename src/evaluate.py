"""Model evaluation metrics and publication-quality diagnostic plots."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from src.config import RAW_SENSOR_COLUMNS, REPORTS_DIR, TARGET_COLUMN

# Consistent, high-contrast industrial palette
PALETTE_PRIMARY = "#1E3A5F"
PALETTE_SECONDARY = "#0D9488"
PALETTE_ACCENT = "#DC2626"
PALETTE_WARN = "#D97706"
PALETTE_MUTED = "#64748B"

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams.update(
    {
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.9,
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    }
)


def evaluate_models(
    trained_models: dict[str, ImbPipeline],
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> dict[str, dict[str, Any]]:
    """Compute held-out test metrics and curves for each trained model."""
    results: dict[str, dict[str, Any]] = {}

    for name, pipeline in trained_models.items():
        y_pred = pipeline.predict(X_test)
        y_proba = pipeline.predict_proba(X_test)[:, 1]
        cm = confusion_matrix(y_test, y_pred)
        tn, fp, fn, tp = cm.ravel()

        fpr, tpr, _ = roc_curve(y_test, y_proba)
        prec_curve, rec_curve, _ = precision_recall_curve(y_test, y_proba)

        results[name] = {
            "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
            "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
            "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
            "f1_score": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
            "roc_auc": round(float(roc_auc_score(y_test, y_proba)), 4),
            "pr_auc": round(float(average_precision_score(y_test, y_proba)), 4),
            "confusion_matrix": cm.tolist(),
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
            "classification_report": classification_report(
                y_test,
                y_pred,
                target_names=["No Failure", "Failure"],
                output_dict=True,
                zero_division=0,
            ),
            "_curves": {
                "fpr": fpr,
                "tpr": tpr,
                "prec_curve": prec_curve,
                "rec_curve": rec_curve,
            },
        }

    return results


def strip_private_curves(evaluation_results: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Remove numpy curve arrays before JSON serialization."""
    return {
        name: {k: v for k, v in metrics.items() if not k.startswith("_")}
        for name, metrics in evaluation_results.items()
    }


def generate_eda_plots(
    featured_df: pd.DataFrame,
    smote_summary: dict[str, dict[int, int]],
    output_dir: Path = REPORTS_DIR,
) -> None:
    """Create exploratory and class-imbalance charts."""
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Class distribution before & after SMOTE on training split
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
    labels = ["No Failure (0)", "Failure (1)"]
    before_vals = [smote_summary["train_before"].get(0, 0), smote_summary["train_before"].get(1, 0)]
    after_vals = [
        smote_summary["train_after_smote"].get(0, 0),
        smote_summary["train_after_smote"].get(1, 0),
    ]

    for ax, vals, title in [
        (axes[0], before_vals, "Training Set Before SMOTE (Imbalanced)"),
        (axes[1], after_vals, "Training Set After SMOTE (Balanced)"),
    ]:
        bars = ax.bar(labels, vals, color=[PALETTE_PRIMARY, PALETTE_ACCENT], width=0.58)
        ax.set_title(title, pad=12)
        ax.set_ylabel("Number of Samples")
        ax.set_ylim(0, max(vals) * 1.18)
        total = sum(vals)
        for bar, val in zip(bars, vals):
            pct = val / total * 100
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                val + max(vals) * 0.025,
                f"{val:,}\n({pct:.1f}%)",
                ha="center",
                va="bottom",
                fontsize=9.5,
                fontweight="bold",
            )

    fig.suptitle("Class Imbalance Handling on Training Split Only", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(output_dir / "class_distribution.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # 2. Correlation heatmap of sensor + engineered features + target
    corr_cols = [
        "Type_encoded",
        *RAW_SENSOR_COLUMNS,
        "Temperature difference [K]",
        "Mechanical power [W]",
        "Tool wear x Torque [min*Nm]",
        "Torque to speed ratio [Nm/rpm]",
        TARGET_COLUMN,
    ]
    available_corr_cols = [c for c in corr_cols if c in featured_df.columns]
    corr_matrix = featured_df[available_corr_cols].corr()

    short_names = {
        "Type_encoded": "Type (L/M/H)",
        "Air temperature [K]": "Air Temp [K]",
        "Process temperature [K]": "Process Temp [K]",
        "Rotational speed [rpm]": "RPM",
        "Torque [Nm]": "Torque [Nm]",
        "Tool wear [min]": "Tool Wear [min]",
        "Temperature difference [K]": "Temp Diff [K]",
        "Mechanical power [W]": "Mech Power [W]",
        "Tool wear x Torque [min*Nm]": "Wear × Torque",
        "Torque to speed ratio [Nm/rpm]": "Torque / RPM",
        "Machine failure": "Machine Failure",
    }
    corr_matrix = corr_matrix.rename(index=short_names, columns=short_names)

    fig, ax = plt.subplots(figsize=(10.5, 8.2))
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
    sns.heatmap(
        corr_matrix,
        mask=mask,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        center=0,
        vmin=-1,
        vmax=1,
        square=True,
        linewidths=0.6,
        cbar_kws={"shrink": 0.8},
        ax=ax,
    )
    ax.set_title("Feature Correlation Matrix (Raw & Engineered Features)", pad=14)
    plt.xticks(rotation=35, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    fig.savefig(output_dir / "correlation_heatmap.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # 3. Sensor distributions split by Machine failure
    fig, axes = plt.subplots(2, 3, figsize=(14, 7.8))
    plot_features = [
        "Air temperature [K]",
        "Process temperature [K]",
        "Temperature difference [K]",
        "Rotational speed [rpm]",
        "Torque [Nm]",
        "Tool wear [min]",
    ]
    for ax, col in zip(axes.ravel(), plot_features):
        sns.kdeplot(
            data=featured_df,
            x=col,
            hue=TARGET_COLUMN,
            fill=True,
            common_norm=False,
            alpha=0.35,
            palette={0: PALETTE_PRIMARY, 1: PALETTE_ACCENT},
            ax=ax,
            legend=False,
        )
        ax.set_title(col, fontsize=11, fontweight="bold")
        ax.set_ylabel("Density")

    fig.legend(
        handles=[
            plt.Line2D([0], [0], color=PALETTE_PRIMARY, lw=4, alpha=0.7, label="No Failure (0)"),
            plt.Line2D([0], [0], color=PALETTE_ACCENT, lw=4, alpha=0.7, label="Failure (1)"),
        ],
        loc="upper center",
        ncol=2,
        frameon=False,
        bbox_to_anchor=(0.5, 1.03),
        fontsize=11,
    )
    fig.suptitle("Sensor Feature Distributions: Normal vs. Failure", fontsize=14, fontweight="bold", y=1.08)
    plt.tight_layout()
    fig.savefig(output_dir / "sensor_distributions.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def generate_evaluation_plots(
    evaluation_results: dict[str, dict[str, Any]],
    feature_importances: dict[str, list[dict[str, Any]]],
    best_model_name: str,
    output_dir: Path = REPORTS_DIR,
) -> None:
    """Create confusion matrices, model comparison, ROC/PR curves, and feature importance charts."""
    output_dir.mkdir(parents=True, exist_ok=True)
    model_names = list(evaluation_results.keys())

    # 1. Confusion matrices side by side
    fig, axes = plt.subplots(1, len(model_names), figsize=(11.5, 4.7))
    if len(model_names) == 1:
        axes = [axes]

    for ax, name in zip(axes, model_names):
        cm = np.array(evaluation_results[name]["confusion_matrix"])
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            square=True,
            linewidths=1.2,
            linecolor="white",
            annot_kws={"size": 14, "weight": "bold"},
            xticklabels=["Pred: No Failure", "Pred: Failure"],
            yticklabels=["Actual: No Failure", "Actual: Failure"],
            ax=ax,
        )
        suffix = " (Selected Best)" if name == best_model_name else ""
        ax.set_title(f"{name}{suffix}", pad=10)
        ax.tick_params(axis="x", rotation=10)
        ax.tick_params(axis="y", rotation=0)

    fig.suptitle("Confusion Matrices on Held-Out Test Set (20% Stratified Split)", fontsize=13.5, fontweight="bold", y=1.03)
    plt.tight_layout()
    fig.savefig(output_dir / "confusion_matrices.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # 2. Grouped bar chart comparing models
    metric_keys = ["accuracy", "precision", "recall", "f1_score", "roc_auc"]
    metric_labels = ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]
    x = np.arange(len(metric_labels))
    width = 0.34
    colors = [PALETTE_PRIMARY, PALETTE_SECONDARY]

    fig, ax = plt.subplots(figsize=(10.5, 5.4))
    for i, name in enumerate(model_names):
        vals = [evaluation_results[name][k] for k in metric_keys]
        offset = (i - (len(model_names) - 1) / 2) * width
        bars = ax.bar(x + offset, vals, width, label=name, color=colors[i % len(colors)])
        for bar, val in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                val + 0.015,
                f"{val:.3f}",
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
            )

    ax.set_xticks(x)
    ax.set_xticklabels(metric_labels, fontsize=10.5)
    ax.set_ylim(0, 1.14)
    ax.set_ylabel("Score")
    ax.set_title("Model Performance Comparison (Held-Out Test Set)", pad=28)
    ax.legend(
        frameon=True,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.08),
        ncol=len(model_names),
    )
    plt.tight_layout()
    fig.savefig(output_dir / "model_comparison.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # 3. ROC and Precision-Recall Curves
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.9))
    for i, name in enumerate(model_names):
        curves = evaluation_results[name]["_curves"]
        color = colors[i % len(colors)]
        roc_auc = evaluation_results[name]["roc_auc"]
        pr_auc = evaluation_results[name]["pr_auc"]

        axes[0].plot(curves["fpr"], curves["tpr"], lw=2.2, color=color, label=f"{name} (AUC = {roc_auc:.3f})")
        axes[1].plot(curves["rec_curve"], curves["prec_curve"], lw=2.2, color=color, label=f"{name} (AP = {pr_auc:.3f})")

    axes[0].plot([0, 1], [0, 1], linestyle="--", color=PALETTE_MUTED, lw=1.2, label="Random Baseline")
    axes[0].set_title("ROC Curves")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate (Recall)")
    axes[0].legend(loc="lower right")

    axes[1].set_title("Precision–Recall Curves")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].legend(loc="lower left")

    fig.suptitle("Discrimination Performance Across Decision Thresholds", fontsize=13.5, fontweight="bold", y=1.03)
    plt.tight_layout()
    fig.savefig(output_dir / "roc_pr_curves.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # 4. Feature Importance Chart (Best Model)
    best_imp = feature_importances[best_model_name]
    imp_df = pd.DataFrame(best_imp).sort_values("importance", ascending=True)

    fig, ax = plt.subplots(figsize=(9.8, 5.8))
    bar_colors = [
        PALETTE_SECONDARY if any(k in feat for k in ["difference", "power", "x Torque", "ratio"]) else PALETTE_PRIMARY
        for feat in imp_df["feature"]
    ]
    bars = ax.barh(imp_df["feature"], imp_df["importance"], color=bar_colors)
    for bar, val in zip(bars, imp_df["importance"]):
        ax.text(
            val + 0.004,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.3f}",
            va="center",
            fontsize=9,
            fontweight="bold",
        )
    ax.set_xlim(0, imp_df["importance"].max() * 1.18)
    ax.set_xlabel("Feature Importance (Gini / Impurity Decrease)")
    ax.set_title(f"Feature Importances — {best_model_name} (Best Model)", pad=12)
    ax.legend(
        handles=[
            plt.Rectangle((0, 0), 1, 1, color=PALETTE_PRIMARY, label="Raw / Encoded Feature"),
            plt.Rectangle((0, 0), 1, 1, color=PALETTE_SECONDARY, label="Engineered Feature"),
        ],
        loc="lower right",
        frameon=True,
    )
    plt.tight_layout()
    fig.savefig(output_dir / "feature_importance.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
