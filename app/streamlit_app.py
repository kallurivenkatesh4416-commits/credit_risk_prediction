from __future__ import annotations

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from credit_risk_prediction.features import build_single_applicant_features, read_raw_csv  # noqa: E402
from credit_risk_prediction.modeling import infer_risk_band  # noqa: E402


MODEL_PATH = PROJECT_ROOT / "models" / "best_model.joblib"
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"


st.set_page_config(
    page_title="Credit Risk Prediction",
    page_icon=":material/credit_card:",
    layout="wide",
)


st.markdown(
    """
    <style>
    .block-container {padding-top: 1.4rem; padding-bottom: 2rem;}
    [data-testid="stMetricValue"] {font-size: 1.8rem;}
    [data-testid="stMetricLabel"] {font-size: .82rem;}
    .risk-low {color: #116149;}
    .risk-mid {color: #8a5a00;}
    .risk-high {color: #9f1d1d;}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_artifact() -> dict:
    if not MODEL_PATH.exists():
        st.error("Model artifact is missing. Run `python scripts/train_model.py` first.")
        st.stop()
    return joblib.load(MODEL_PATH)


@st.cache_data(show_spinner=False)
def load_application_frame(file_name: str) -> pd.DataFrame:
    return read_raw_csv(file_name, RAW_DATA_DIR)


def option_for(column: str, artifact: dict) -> list[str]:
    options = artifact["category_options"].get(column, [])
    default = artifact["application_defaults"].get(column)
    if default is not None and str(default) not in options:
        options = [str(default), *options]
    return options


def default_row(artifact: dict) -> dict:
    return {
        column: (np.nan if value is None else value)
        for column, value in artifact["application_defaults"].items()
    }


def predict_frame(frame: pd.DataFrame, artifact: dict) -> tuple[np.ndarray, pd.DataFrame]:
    features = build_single_applicant_features(
        frame,
        artifact["feature_columns"],
        binary_columns=artifact.get("binary_columns", []),
    )
    probability = artifact["model"].predict_proba(features)[:, 1]
    return probability, features


def xgb_contributions(artifact: dict, features: pd.DataFrame) -> pd.DataFrame:
    model = artifact["model"]
    if not hasattr(model, "get_booster"):
        return pd.DataFrame()

    try:
        import xgboost as xgb

        matrix = xgb.DMatrix(features, feature_names=features.columns.tolist())
        contributions = model.get_booster().predict(matrix, pred_contribs=True)[0][:-1]
    except Exception:
        return pd.DataFrame()

    frame = pd.DataFrame(
        {
            "feature": features.columns,
            "contribution": contributions,
            "value": features.iloc[0].values,
        }
    )
    frame["absolute_contribution"] = frame["contribution"].abs()
    return frame.sort_values("absolute_contribution", ascending=False).head(12)


def risk_class(probability: float, threshold: float) -> str:
    band = infer_risk_band(probability, threshold)
    if band in {"High", "Very high"}:
        return "risk-high"
    if band in {"Elevated", "Moderate"}:
        return "risk-mid"
    return "risk-low"


def render_prediction(probability: float, features: pd.DataFrame, artifact: dict) -> None:
    threshold = artifact["threshold"]
    band = infer_risk_band(probability, threshold)
    css_class = risk_class(probability, threshold)

    metric_cols = st.columns([1, 1, 1, 1])
    metric_cols[0].metric("Default Probability", f"{probability:.2%}")
    metric_cols[1].markdown(f"**Risk Band**  \n<span class='{css_class}'>{band}</span>", unsafe_allow_html=True)
    metric_cols[2].metric("Decision Threshold", f"{threshold:.2%}")
    metric_cols[3].metric("Model", artifact["metadata"]["best_model"].replace("_", " ").title())

    st.progress(float(min(probability / max(threshold * 2.2, 0.01), 1.0)))

    contributions = xgb_contributions(artifact, features)
    if not contributions.empty:
        st.subheader("Applicant Drivers")
        st.dataframe(
            contributions[["feature", "value", "contribution"]],
            hide_index=True,
            use_container_width=True,
        )


def render_manual_form(artifact: dict) -> None:
    row = default_row(artifact)

    with st.form("manual_prediction_form"):
        top = st.columns(4)
        age = top[0].number_input("Age", min_value=18, max_value=80, value=43, step=1)
        income = top[1].number_input(
            "Annual Income", min_value=0.0, value=float(row.get("AMT_INCOME_TOTAL", 150000.0)), step=10000.0
        )
        credit = top[2].number_input(
            "Credit Amount", min_value=0.0, value=float(row.get("AMT_CREDIT", 500000.0)), step=10000.0
        )
        annuity = top[3].number_input(
            "Loan Annuity", min_value=0.0, value=float(row.get("AMT_ANNUITY", 25000.0)), step=1000.0
        )

        profile = st.columns(4)
        row["CODE_GENDER"] = profile[0].selectbox("Gender", option_for("CODE_GENDER", artifact))
        row["NAME_INCOME_TYPE"] = profile[1].selectbox(
            "Income Type", option_for("NAME_INCOME_TYPE", artifact)
        )
        row["NAME_EDUCATION_TYPE"] = profile[2].selectbox(
            "Education", option_for("NAME_EDUCATION_TYPE", artifact)
        )
        row["NAME_FAMILY_STATUS"] = profile[3].selectbox(
            "Family Status", option_for("NAME_FAMILY_STATUS", artifact)
        )

        household = st.columns(4)
        row["CNT_CHILDREN"] = household[0].number_input(
            "Children", min_value=0, max_value=12, value=int(row.get("CNT_CHILDREN", 0)), step=1
        )
        row["CNT_FAM_MEMBERS"] = household[1].number_input(
            "Family Members", min_value=1.0, max_value=20.0, value=float(row.get("CNT_FAM_MEMBERS", 2.0)), step=1.0
        )
        row["FLAG_OWN_CAR"] = household[2].selectbox("Owns Car", option_for("FLAG_OWN_CAR", artifact))
        row["FLAG_OWN_REALTY"] = household[3].selectbox(
            "Owns Realty", option_for("FLAG_OWN_REALTY", artifact)
        )

        loan = st.columns(4)
        row["NAME_CONTRACT_TYPE"] = loan[0].selectbox(
            "Contract Type", option_for("NAME_CONTRACT_TYPE", artifact)
        )
        row["AMT_GOODS_PRICE"] = loan[1].number_input(
            "Goods Price", min_value=0.0, value=float(row.get("AMT_GOODS_PRICE", credit)), step=10000.0
        )
        employed_years = loan[2].number_input("Years Employed", min_value=0.0, max_value=55.0, value=6.0, step=0.5)
        row["REGION_RATING_CLIENT_W_CITY"] = loan[3].number_input(
            "Region Rating", min_value=1, max_value=3, value=int(row.get("REGION_RATING_CLIENT_W_CITY", 2)), step=1
        )

        advanced = st.expander("Advanced Signals", expanded=False)
        with advanced:
            signal_cols = st.columns(4)
            row["EXT_SOURCE_1"] = signal_cols[0].number_input(
                "External Source 1", min_value=0.0, max_value=1.0, value=float(row.get("EXT_SOURCE_1", 0.5) or 0.5), step=0.01
            )
            row["EXT_SOURCE_2"] = signal_cols[1].number_input(
                "External Source 2", min_value=0.0, max_value=1.0, value=float(row.get("EXT_SOURCE_2", 0.5) or 0.5), step=0.01
            )
            row["EXT_SOURCE_3"] = signal_cols[2].number_input(
                "External Source 3", min_value=0.0, max_value=1.0, value=float(row.get("EXT_SOURCE_3", 0.5) or 0.5), step=0.01
            )
            row["OWN_CAR_AGE"] = signal_cols[3].number_input(
                "Car Age", min_value=0.0, max_value=80.0, value=float(row.get("OWN_CAR_AGE", 0.0) or 0.0), step=1.0
            )

            org_cols = st.columns(3)
            row["OCCUPATION_TYPE"] = org_cols[0].selectbox(
                "Occupation", option_for("OCCUPATION_TYPE", artifact)
            )
            row["ORGANIZATION_TYPE"] = org_cols[1].selectbox(
                "Organization", option_for("ORGANIZATION_TYPE", artifact)
            )
            row["NAME_HOUSING_TYPE"] = org_cols[2].selectbox(
                "Housing Type", option_for("NAME_HOUSING_TYPE", artifact)
            )

        submitted = st.form_submit_button("Predict Risk", type="primary", use_container_width=True)

    row["DAYS_BIRTH"] = -float(age) * 365.25
    row["AMT_INCOME_TOTAL"] = income
    row["AMT_CREDIT"] = credit
    row["AMT_ANNUITY"] = annuity
    row["DAYS_EMPLOYED"] = (
        365243 if str(row.get("NAME_INCOME_TYPE")) == "Pensioner" else -float(employed_years) * 365.25
    )
    row["SK_ID_CURR"] = int(row.get("SK_ID_CURR", 0) or 0)

    if submitted:
        frame = pd.DataFrame([row])
        probability, features = predict_frame(frame, artifact)
        render_prediction(float(probability[0]), features, artifact)


def render_lookup(artifact: dict) -> None:
    source = st.segmented_control("Source", ["application_test.csv", "application_train.csv"], default="application_test.csv")
    frame = load_application_frame(source)
    id_value = st.number_input(
        "Applicant ID",
        min_value=int(frame["SK_ID_CURR"].min()),
        max_value=int(frame["SK_ID_CURR"].max()),
        value=int(frame["SK_ID_CURR"].iloc[0]),
        step=1,
    )

    applicant = frame.loc[frame["SK_ID_CURR"] == id_value].head(1)
    if applicant.empty:
        st.warning("Applicant ID not found in the selected file.")
        return

    probability, features = predict_frame(applicant, artifact)
    render_prediction(float(probability[0]), features, artifact)

    visible_columns = [
        "SK_ID_CURR",
        "NAME_CONTRACT_TYPE",
        "CODE_GENDER",
        "AMT_INCOME_TOTAL",
        "AMT_CREDIT",
        "AMT_ANNUITY",
        "NAME_INCOME_TYPE",
        "NAME_EDUCATION_TYPE",
        "TARGET",
    ]
    st.dataframe(
        applicant[[column for column in visible_columns if column in applicant.columns]],
        hide_index=True,
        use_container_width=True,
    )


def render_batch(artifact: dict) -> None:
    uploaded = st.file_uploader("Application CSV", type=["csv"])
    if uploaded is None:
        return

    frame = pd.read_csv(uploaded)
    row_defaults = default_row(artifact)
    for column, value in row_defaults.items():
        if column not in frame.columns:
            frame[column] = value

    probability, _ = predict_frame(frame, artifact)
    result = frame[[column for column in ["SK_ID_CURR"] if column in frame.columns]].copy()
    result["DEFAULT_PROBABILITY"] = probability
    result["RISK_BAND"] = [
        infer_risk_band(float(value), artifact["threshold"]) for value in probability
    ]
    st.dataframe(result.head(200), hide_index=True, use_container_width=True)
    st.download_button(
        "Download Predictions",
        data=result.to_csv(index=False).encode("utf-8"),
        file_name="credit_risk_predictions.csv",
        mime="text/csv",
        use_container_width=True,
    )


def render_model(artifact: dict) -> None:
    metadata = artifact["metadata"]
    cols = st.columns(4)
    cols[0].metric("Validation ROC AUC", f"{metadata['validation_metrics']['roc_auc']:.4f}")
    cols[1].metric("Average Precision", f"{metadata['validation_metrics']['average_precision']:.4f}")
    cols[2].metric("Training Rows", f"{metadata['training_rows']:,}")
    cols[3].metric("Features", f"{metadata['feature_count']:,}")

    st.subheader("Model Comparison")
    st.dataframe(artifact["comparison"], hide_index=True, use_container_width=True)

    st.subheader("Top Global Features")
    importance = artifact["feature_importance"].head(25).set_index("feature")["importance"]
    st.bar_chart(importance)


def main() -> None:
    artifact = load_artifact()

    st.title("Credit Risk Prediction")
    st.caption("Home Credit default risk model")

    predict_tab, lookup_tab, batch_tab, model_tab = st.tabs(
        ["Predict", "Applicant Lookup", "Batch Scoring", "Model"]
    )

    with predict_tab:
        render_manual_form(artifact)
    with lookup_tab:
        render_lookup(artifact)
    with batch_tab:
        render_batch(artifact)
    with model_tab:
        render_model(artifact)


if __name__ == "__main__":
    main()
