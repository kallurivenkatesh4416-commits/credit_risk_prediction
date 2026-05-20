from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from credit_risk_prediction.features import (  # noqa: E402
    build_application_dataset,
    build_model_matrix,
    build_single_applicant_features,
    read_raw_csv,
)
from credit_risk_prediction.modeling import (  # noqa: E402
    RANDOM_STATE,
    get_feature_importance,
    infer_risk_band,
    model_comparison_frame,
    select_best_model,
    train_candidates,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the credit risk model.")
    parser.add_argument("--raw-data-dir", type=Path, default=PROJECT_ROOT / "data" / "raw")
    parser.add_argument("--models-dir", type=Path, default=PROJECT_ROOT / "models")
    parser.add_argument("--reports-dir", type=Path, default=PROJECT_ROOT / "reports")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=RANDOM_STATE)
    parser.add_argument(
        "--models",
        type=str,
        default="xgboost,hist_gradient_boosting",
        help="Comma-separated model names. Options: xgboost,hist_gradient_boosting,logistic_regression",
    )
    parser.add_argument(
        "--application-only",
        action="store_true",
        help="Train without bureau/previous/POS/installment/credit-card aggregate features.",
    )
    return parser.parse_args()


def json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [json_safe(item) for item in value]
    if isinstance(value, tuple):
        return [json_safe(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return None if np.isnan(value) else float(value)
    if isinstance(value, float) and np.isnan(value):
        return None
    return value


def application_defaults(raw_data_dir: Path) -> tuple[dict[str, Any], dict[str, list[str]]]:
    train = read_raw_csv("application_train.csv", raw_data_dir)
    test = read_raw_csv("application_test.csv", raw_data_dir)
    test["TARGET"] = np.nan
    combined = pd.concat([train, test], ignore_index=True, sort=False)

    defaults: dict[str, Any] = {}
    options: dict[str, list[str]] = {}
    for column in combined.columns:
        if column == "TARGET":
            continue

        series = combined[column]
        if pd.api.types.is_numeric_dtype(series):
            value = series.median()
            defaults[column] = None if pd.isna(value) else float(value)
        else:
            mode = series.dropna().mode()
            defaults[column] = None if mode.empty else str(mode.iloc[0])
            values = series.dropna().astype(str).value_counts().head(80).index.tolist()
            options[column] = values

    defaults["SK_ID_CURR"] = int(defaults.get("SK_ID_CURR") or 0)
    return defaults, options


def binary_feature_columns(X: pd.DataFrame) -> list[str]:
    unique_counts = X.nunique(dropna=True)
    minimums = X.min(numeric_only=True)
    maximums = X.max(numeric_only=True)
    binary_mask = (unique_counts <= 2) & (minimums >= 0) & (maximums <= 1)
    return binary_mask[binary_mask].index.tolist()


def refit_best_model(best, X: pd.DataFrame, y: pd.Series):
    estimator = clone(best.estimator)

    if best.name == "xgboost":
        best_iteration = getattr(best.estimator, "best_iteration", None)
        if best_iteration is not None:
            estimator.set_params(n_estimators=int(best_iteration) + 1, early_stopping_rounds=None)
        else:
            estimator.set_params(early_stopping_rounds=None)
        estimator.fit(X, y, verbose=False)
    else:
        estimator.fit(X, y)

    return estimator


def main() -> None:
    args = parse_args()
    args.models_dir.mkdir(parents=True, exist_ok=True)
    args.reports_dir.mkdir(parents=True, exist_ok=True)

    selected_models = [model.strip() for model in args.models.split(",") if model.strip()]
    include_side_tables = not args.application_only

    print("Building feature matrix...")
    X, y, X_test, train_ids, test_ids, combined = build_model_matrix(
        raw_data_dir=args.raw_data_dir,
        include_side_tables=include_side_tables,
    )
    print(f"Training rows: {X.shape[0]:,}; features: {X.shape[1]:,}; test rows: {X_test.shape[0]:,}")

    X_train, X_valid, y_train, y_valid = train_test_split(
        X,
        y,
        test_size=args.test_size,
        random_state=args.random_state,
        stratify=y,
    )

    print(f"Training candidate models: {', '.join(selected_models)}")
    trained = train_candidates(
        X_train,
        y_train,
        X_valid,
        y_valid,
        models=selected_models,
        random_state=args.random_state,
    )
    comparison = model_comparison_frame(trained)
    comparison_path = args.reports_dir / "model_comparison.csv"
    comparison.to_csv(comparison_path, index=False)
    print(comparison.to_string(index=False))

    best = select_best_model(trained)
    threshold = float(best.metrics["threshold"])
    print(f"Best validation model: {best.name} (ROC AUC={best.metrics['roc_auc']:.5f})")

    print("Refitting the best model on the full training data...")
    final_model = refit_best_model(best, X, y)
    test_predictions = final_model.predict_proba(X_test)[:, 1]
    submission = pd.DataFrame({"SK_ID_CURR": test_ids, "TARGET": test_predictions})
    submission_path = args.reports_dir / "test_predictions.csv"
    submission.to_csv(submission_path, index=False)

    importance = get_feature_importance(final_model, X.columns.tolist())
    importance_path = args.reports_dir / "top_features.csv"
    importance.to_csv(importance_path, index=False)

    defaults, category_options = application_defaults(args.raw_data_dir)
    binary_columns = binary_feature_columns(X)

    sample_row = pd.DataFrame([defaults])
    sample_features = build_single_applicant_features(
        sample_row,
        X.columns.tolist(),
        binary_columns=binary_columns,
    )
    sample_probability = float(final_model.predict_proba(sample_features)[:, 1][0])

    metadata = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "raw_data_dir": str(args.raw_data_dir),
        "include_side_tables": include_side_tables,
        "best_model": best.name,
        "validation_metrics": json_safe(best.metrics),
        "threshold": threshold,
        "risk_band_example": infer_risk_band(sample_probability, threshold),
        "feature_count": int(X.shape[1]),
        "training_rows": int(X.shape[0]),
        "test_rows": int(X_test.shape[0]),
        "positive_rate": float(y.mean()),
        "comparison_report": str(comparison_path),
        "feature_importance_report": str(importance_path),
        "test_prediction_report": str(submission_path),
    }

    artifact = {
        "model": final_model,
        "feature_columns": X.columns.tolist(),
        "binary_columns": binary_columns,
        "threshold": threshold,
        "metadata": metadata,
        "comparison": comparison,
        "feature_importance": importance.head(80),
        "application_defaults": defaults,
        "category_options": category_options,
    }
    model_path = args.models_dir / "best_model.joblib"
    joblib.dump(artifact, model_path, compress=3)

    metadata_path = args.models_dir / "model_metadata.json"
    metadata_path.write_text(json.dumps(json_safe(metadata), indent=2), encoding="utf-8")

    print(f"Saved model artifact: {model_path}")
    print(f"Saved metadata: {metadata_path}")
    print(f"Saved test predictions: {submission_path}")


if __name__ == "__main__":
    main()
