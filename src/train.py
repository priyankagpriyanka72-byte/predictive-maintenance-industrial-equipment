"""Model training and selection for industrial equipment failure prediction."""

from __future__ import annotations

from typing import Any

import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.preprocessing import StandardScaler

from src.config import (
    BEST_MODEL_PATH,
    GB_MODEL_PATH,
    MODELS_DIR,
    RANDOM_STATE,
    RF_MODEL_PATH,
)


def build_models(random_state: int = RANDOM_STATE) -> dict[str, ImbPipeline]:
    """Build leak-free imbalanced-learn pipelines for Random Forest and Gradient Boosting.

    StandardScaler runs before SMOTE so distance-based synthetic minority generation
    treats every sensor and engineered feature on an equal footing. Both scaling and
    SMOTE are encapsulated inside the pipeline so they only fit on training folds.
    """
    random_forest = ImbPipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("smote", SMOTE(random_state=random_state)),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=300,
                    max_depth=14,
                    min_samples_split=4,
                    min_samples_leaf=2,
                    random_state=random_state,
                    n_jobs=-1,
                ),
            ),
        ]
    )

    gradient_boosting = ImbPipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("smote", SMOTE(random_state=random_state)),
            (
                "classifier",
                GradientBoostingClassifier(
                    n_estimators=200,
                    learning_rate=0.08,
                    max_depth=4,
                    subsample=0.85,
                    random_state=random_state,
                ),
            ),
        ]
    )

    return {
        "Random Forest": random_forest,
        "Gradient Boosting": gradient_boosting,
    }


def cross_validate_models(
    models: dict[str, ImbPipeline],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cv_splits: int = 5,
    random_state: int = RANDOM_STATE,
) -> dict[str, dict[str, float]]:
    """Run stratified k-fold cross-validation strictly inside each training fold."""
    cv = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=random_state)
    scoring = {
        "accuracy": "accuracy",
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
        "roc_auc": "roc_auc",
    }

    cv_results: dict[str, dict[str, float]] = {}
    for name, pipeline in models.items():
        scores = cross_validate(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring=scoring,
            n_jobs=-1,
            return_train_score=False,
        )
        cv_results[name] = {
            f"{metric}_mean": round(float(np.mean(scores[f"test_{metric}"])), 4)
            for metric in scoring
        }
        cv_results[name].update(
            {
                f"{metric}_std": round(float(np.std(scores[f"test_{metric}"])), 4)
                for metric in scoring
            }
        )

    return cv_results


def train_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    random_state: int = RANDOM_STATE,
) -> tuple[dict[str, ImbPipeline], dict[str, dict[str, float]]]:
    """Cross-validate and fit both classifiers on the training data."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    models = build_models(random_state=random_state)

    cv_results = cross_validate_models(models, X_train, y_train, random_state=random_state)

    trained_models: dict[str, ImbPipeline] = {}
    for name, pipeline in models.items():
        pipeline.fit(X_train, y_train)
        trained_models[name] = pipeline

    joblib.dump(trained_models["Random Forest"], RF_MODEL_PATH)
    joblib.dump(trained_models["Gradient Boosting"], GB_MODEL_PATH)

    return trained_models, cv_results


def select_best_model(
    trained_models: dict[str, ImbPipeline],
    evaluation_results: dict[str, dict[str, Any]],
) -> tuple[str, dict[str, Any]]:
    """Select the best model based on F1-score and Recall on the held-out test set.

    Selection score is the equal-weighted average of F1-score and Recall:
        selection_score = 0.5 * F1 + 0.5 * Recall
    This rewards both strong overall failure detection balance (F1) and minimizing
    missed equipment failures (Recall).
    """
    scores: dict[str, float] = {}
    for name, metrics in evaluation_results.items():
        f1 = float(metrics["f1_score"])
        recall = float(metrics["recall"])
        scores[name] = round(0.5 * f1 + 0.5 * recall, 4)

    best_name = max(scores, key=lambda model_name: (scores[model_name], evaluation_results[model_name]["f1_score"]))
    joblib.dump(trained_models[best_name], BEST_MODEL_PATH)

    selection_info = {
        "best_model_name": best_name,
        "criterion": "Equal-weighted average of F1-score and Recall (0.5 * F1 + 0.5 * Recall)",
        "selection_scores": scores,
        "best_f1_score": evaluation_results[best_name]["f1_score"],
        "best_recall": evaluation_results[best_name]["recall"],
        "best_selection_score": scores[best_name],
    }
    return best_name, selection_info


def extract_feature_importances(
    pipeline: ImbPipeline,
    feature_names: list[str],
) -> list[dict[str, Any]]:
    """Extract sorted feature importances from a fitted tree-based pipeline."""
    classifier = pipeline.named_steps["classifier"]
    importances = classifier.feature_importances_
    rows = [
        {"feature": feat, "importance": round(float(imp), 6)}
        for feat, imp in zip(feature_names, importances)
    ]
    rows.sort(key=lambda item: item["importance"], reverse=True)
    return rows
