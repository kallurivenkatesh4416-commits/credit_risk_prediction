from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


RANDOM_STATE = 42


@dataclass
class TrainedModel:
    name: str
    estimator: Any
    validation_proba: np.ndarray
    metrics: dict[str, float | int | str]


def choose_threshold(y_true: pd.Series | np.ndarray, proba: np.ndarray) -> float:
    precision, recall, thresholds = precision_recall_curve(y_true, proba)
    if len(thresholds) == 0:
        return 0.5

    f1_scores = (2 * precision[:-1] * recall[:-1]) / (
        precision[:-1] + recall[:-1] + 1e-12
    )
    best_index = int(np.nanargmax(f1_scores))
    return float(thresholds[best_index])


def evaluate_predictions(
    y_true: pd.Series | np.ndarray,
    proba: np.ndarray,
    threshold: float | None = None,
) -> dict[str, float | int]:
    if threshold is None:
        threshold = choose_threshold(y_true, proba)

    prediction = (proba >= threshold).astype(np.uint8)
    tn, fp, fn, tp = confusion_matrix(y_true, prediction).ravel()

    return {
        "roc_auc": float(roc_auc_score(y_true, proba)),
        "average_precision": float(average_precision_score(y_true, proba)),
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, prediction)),
        "precision": float(precision_score(y_true, prediction, zero_division=0)),
        "recall": float(recall_score(y_true, prediction, zero_division=0)),
        "f1": float(f1_score(y_true, prediction, zero_division=0)),
        "true_negative": int(tn),
        "false_positive": int(fp),
        "false_negative": int(fn),
        "true_positive": int(tp),
    }


def build_model_candidates(random_state: int = RANDOM_STATE) -> dict[str, Any]:
    candidates: dict[str, Any] = {
        "logistic_regression": Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler(with_mean=False)),
                (
                    "model",
                    LogisticRegression(
                        class_weight="balanced",
                        max_iter=600,
                        n_jobs=-1,
                        random_state=random_state,
                        solver="saga",
                    ),
                ),
            ]
        ),
        "hist_gradient_boosting": HistGradientBoostingClassifier(
            learning_rate=0.055,
            max_iter=220,
            max_leaf_nodes=31,
            l2_regularization=0.05,
            early_stopping=True,
            scoring="roc_auc",
            validation_fraction=0.12,
            random_state=random_state,
        ),
    }

    try:
        from xgboost import XGBClassifier

        candidates["xgboost"] = XGBClassifier(
            objective="binary:logistic",
            eval_metric="auc",
            n_estimators=420,
            learning_rate=0.05,
            max_depth=4,
            min_child_weight=8,
            subsample=0.82,
            colsample_bytree=0.82,
            reg_alpha=0.15,
            reg_lambda=1.2,
            tree_method="hist",
            n_jobs=-1,
            random_state=random_state,
            early_stopping_rounds=40,
        )
    except Exception:
        pass

    return candidates


def train_candidates(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_valid: pd.DataFrame,
    y_valid: pd.Series,
    models: list[str] | None = None,
    random_state: int = RANDOM_STATE,
) -> list[TrainedModel]:
    candidates = build_model_candidates(random_state)
    if models:
        candidates = {name: estimator for name, estimator in candidates.items() if name in models}

    trained: list[TrainedModel] = []
    for name, estimator in candidates.items():
        print(f"Fitting model: {name}", flush=True)
        if name == "xgboost":
            estimator.fit(
                X_train,
                y_train,
                eval_set=[(X_valid, y_valid)],
                verbose=False,
            )
        else:
            estimator.fit(X_train, y_train)

        proba = estimator.predict_proba(X_valid)[:, 1]
        metrics = evaluate_predictions(y_valid, proba)
        metrics["model"] = name
        print(f"Finished {name}: ROC AUC={metrics['roc_auc']:.5f}", flush=True)
        trained.append(TrainedModel(name=name, estimator=estimator, validation_proba=proba, metrics=metrics))

    return trained


def select_best_model(trained: list[TrainedModel]) -> TrainedModel:
    if not trained:
        raise ValueError("No models were trained.")
    return max(trained, key=lambda item: item.metrics["roc_auc"])


def model_comparison_frame(trained: list[TrainedModel]) -> pd.DataFrame:
    columns = [
        "model",
        "roc_auc",
        "average_precision",
        "threshold",
        "accuracy",
        "precision",
        "recall",
        "f1",
        "true_negative",
        "false_positive",
        "false_negative",
        "true_positive",
    ]
    return pd.DataFrame([model.metrics for model in trained])[columns].sort_values(
        "roc_auc", ascending=False
    )


def get_feature_importance(estimator: Any, feature_names: list[str]) -> pd.DataFrame:
    model = estimator
    if isinstance(estimator, Pipeline):
        model = estimator.named_steps["model"]

    if hasattr(model, "get_booster"):
        scores = model.get_booster().get_score(importance_type="gain")
        rows = [{"feature": feature, "importance": float(scores.get(feature, 0.0))} for feature in feature_names]
    elif hasattr(model, "feature_importances_"):
        rows = [
            {"feature": feature, "importance": float(importance)}
            for feature, importance in zip(feature_names, model.feature_importances_, strict=False)
        ]
    elif hasattr(model, "coef_"):
        coefficients = np.abs(model.coef_).ravel()
        rows = [
            {"feature": feature, "importance": float(importance)}
            for feature, importance in zip(feature_names, coefficients, strict=False)
        ]
    else:
        rows = [{"feature": feature, "importance": 0.0} for feature in feature_names]

    frame = pd.DataFrame(rows)
    total = frame["importance"].sum()
    if total > 0:
        frame["importance_pct"] = frame["importance"] / total
    else:
        frame["importance_pct"] = 0.0
    return frame.sort_values("importance", ascending=False).reset_index(drop=True)


def infer_risk_band(probability: float, threshold: float) -> str:
    if probability >= max(0.45, threshold * 1.8):
        return "Very high"
    if probability >= max(0.25, threshold * 1.25):
        return "High"
    if probability >= threshold:
        return "Elevated"
    if probability >= max(0.08, threshold * 0.6):
        return "Moderate"
    return "Low"
