# Credit Risk Prediction

Machine learning project for estimating borrower default probability on the Home Credit Default Risk dataset.

## Project Flow

1. Download or place the Kaggle CSV files in `data/raw`.
2. Train and compare models:

   ```powershell
   python scripts/train_model.py
   ```

   Use an application-only model when you want the fastest local run:

   ```powershell
   python scripts/train_model.py --application-only
   ```

3. Launch the prediction app:

   ```powershell
   streamlit run app/streamlit_app.py
   ```

## Outputs

- `models/best_model.joblib` - best trained model plus schema, thresholds, defaults, and app assets.
- `models/model_metadata.json` - model metadata and validation metrics.
- `reports/model_comparison.csv` - validation comparison for the trained candidates.
- `reports/top_features.csv` - global feature importance.
- `reports/test_predictions.csv` - probabilities for `application_test.csv`.

## Current Best Model

The full run uses application, bureau, previous-application, POS cash, installment, and credit-card history features.

| Model | Validation ROC AUC | Average Precision | F1 Threshold | Recall | Precision |
| --- | ---: | ---: | ---: | ---: | ---: |
| XGBoost | 0.78798 | 0.28611 | 0.15940 | 0.45317 | 0.27651 |
| HistGradientBoosting | 0.78443 | 0.28063 | 0.17248 | 0.41349 | 0.29116 |

XGBoost is saved as the production model.

## Web App

The Streamlit app supports manual borrower scoring, applicant lookup from the raw Home Credit files, batch CSV scoring, and model-performance review.
