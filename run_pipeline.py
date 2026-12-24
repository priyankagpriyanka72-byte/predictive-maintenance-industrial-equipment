"""End-to-end training, evaluation, and artifact generation pipeline."""

from __future__ import annotations

import json

from src.config import (
    DATASET_PATH,
    EVAL_RESULTS_PATH,
    METADATA_PATH,
    MODELS_DIR,
    RANDOM_STATE,
    REPORTS_DIR,
    TEST_SIZE,
)
from src.evaluate import (
    evaluate_models,
    generate_eda_plots,
    generate_evaluation_plots,
    strip_private_curves,
)
from src.preprocessing import inspect_dataset, load_raw_data, prepare_modeling_data
from src.train import extract_feature_importances, select_best_model, train_models


def main() -> None:
    print("=" * 72)
    print("PREDICTIVE MAINTENANCE FOR INDUSTRIAL EQUIPMENT — TRAINING PIPELINE")
    print("=" * 72)

    print(f"\n[1/6] Loading dataset from {DATASET_PATH}...")
    raw_df = load_raw_data(DATASET_PATH)
    dataset_summary = inspect_dataset(raw_df)
    print(f"      Rows: {dataset_summary['rows']:,} | Columns: {dataset_summary['columns']}")
    print(
        f"      Missing values: {dataset_summary['missing_values_total']} | "
        f"Duplicates: {dataset_summary['duplicate_rows']}"
    )
    print(
        f"      Target distribution: {dataset_summary['target_distribution']} "
        f"(Failure rate: {dataset_summary['failure_rate_pct']:.2f}%)"
    )

    print("\n[2/6] Cleaning, engineering features, encoding, and splitting data...")
    data = prepare_modeling_data(raw_df, test_size=TEST_SIZE, random_state=RANDOM_STATE)
    print(f"      Dropped leakage/ID columns: {data['dropped_columns']}")
    print(f"      Model features ({len(data['feature_columns'])}): {data['feature_columns']}")
    print(f"      Train before SMOTE: {data['smote_summary']['train_before']}")
    print(f"      Train after SMOTE : {data['smote_summary']['train_after_smote']}")
    print(f"      Test (untouched)  : {data['smote_summary']['test_untouched']}")

    print("\n[3/6] Generating exploratory and class-balance plots...")
    generate_eda_plots(data["featured_df"], data["smote_summary"], output_dir=REPORTS_DIR)
    print(f"      Saved EDA charts to {REPORTS_DIR}")

    print("\n[4/6] Training Random Forest & Gradient Boosting (with 5-fold CV)...")
    trained_models, cv_results = train_models(data["X_train"], data["y_train"], random_state=RANDOM_STATE)
    for name, cv in cv_results.items():
        print(
            f"      {name:<18} CV -> "
            f"Acc: {cv['accuracy_mean']:.4f} | "
            f"Prec: {cv['precision_mean']:.4f} | "
            f"Rec: {cv['recall_mean']:.4f} | "
            f"F1: {cv['f1_mean']:.4f} | "
            f"AUC: {cv['roc_auc_mean']:.4f}"
        )

    print("\n[5/6] Evaluating models on untouched held-out test set...")
    eval_results_full = evaluate_models(trained_models, data["X_test"], data["y_test"])
    best_model_name, selection_info = select_best_model(trained_models, eval_results_full)

    feature_importances = {
        name: extract_feature_importances(pipeline, data["feature_columns"])
        for name, pipeline in trained_models.items()
    }

    generate_evaluation_plots(
        eval_results_full,
        feature_importances,
        best_model_name=best_model_name,
        output_dir=REPORTS_DIR,
    )

    eval_results_clean = strip_private_curves(eval_results_full)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    with open(EVAL_RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(eval_results_clean, f, indent=2)

    metadata = {
        "dataset_summary": dataset_summary,
        "cleaning_report": data["cleaning_report"],
        "dropped_columns": data["dropped_columns"],
        "feature_columns": data["feature_columns"],
        "test_size": TEST_SIZE,
        "random_state": RANDOM_STATE,
        "smote_summary": data["smote_summary"],
        "cv_results": cv_results,
        "selection_info": selection_info,
        "feature_importances": feature_importances,
    }
    with open(METADATA_PATH, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print("\n[6/6] Final Held-Out Test Results")
    print("-" * 72)
    header = f"{'Model':<20} {'Accuracy':>9} {'Precision':>10} {'Recall':>8} {'F1-Score':>9} {'ROC-AUC':>9}"
    print(header)
    print("-" * 72)
    for name, m in eval_results_clean.items():
        marker = " *" if name == best_model_name else ""
        print(
            f"{name + marker:<20} "
            f"{m['accuracy']:>9.4f} "
            f"{m['precision']:>10.4f} "
            f"{m['recall']:>8.4f} "
            f"{m['f1_score']:>9.4f} "
            f"{m['roc_auc']:>9.4f}"
        )
    print("-" * 72)
    print(f"Selected Best Model (*): {best_model_name}")
    print(f"Criterion: {selection_info['criterion']}")
    print(f"Selection Scores: {selection_info['selection_scores']}")
    print(f"\nArtifacts saved to {MODELS_DIR} and {REPORTS_DIR}")


if __name__ == "__main__":
    main()
