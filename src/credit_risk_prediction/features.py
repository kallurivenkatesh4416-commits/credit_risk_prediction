from __future__ import annotations

import re
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"

ANOMALOUS_DAYS_EMPLOYED = 365243


def safe_divide(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    """Divide two columns while treating zero denominators as missing."""
    clean_denominator = denominator.replace(0, np.nan)
    result = numerator / clean_denominator
    return result.replace([np.inf, -np.inf], np.nan)


def clean_feature_names(columns: Iterable[object]) -> list[str]:
    """Return XGBoost-safe, unique feature names."""
    seen: dict[str, int] = {}
    cleaned: list[str] = []

    for column in columns:
        name = re.sub(r"[^0-9A-Za-z_]+", "_", str(column)).strip("_")
        name = re.sub(r"_+", "_", name)
        if not name:
            name = "feature"

        count = seen.get(name, 0)
        if count:
            unique_name = f"{name}_{count}"
        else:
            unique_name = name
        seen[name] = count + 1
        cleaned.append(unique_name)

    return cleaned


def reduce_memory_usage(df: pd.DataFrame) -> pd.DataFrame:
    """Downcast numeric columns to keep the Kaggle data manageable locally."""
    for column in df.columns:
        dtype = df[column].dtype
        if pd.api.types.is_bool_dtype(dtype):
            df[column] = df[column].astype(np.uint8)
        elif pd.api.types.is_integer_dtype(dtype):
            df[column] = pd.to_numeric(df[column], downcast="integer")
        elif pd.api.types.is_float_dtype(dtype):
            df[column] = pd.to_numeric(df[column], downcast="float")
    return df


def normalize_current_id(df: pd.DataFrame) -> pd.DataFrame:
    if "SK_ID_CURR" in df.columns:
        df["SK_ID_CURR"] = df["SK_ID_CURR"].astype(np.int64)
    return df


def read_raw_csv(file_name: str, raw_data_dir: Path = RAW_DATA_DIR, **kwargs) -> pd.DataFrame:
    return pd.read_csv(raw_data_dir / file_name, low_memory=False, **kwargs)


def add_application_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    if "CODE_GENDER" in df.columns:
        df["CODE_GENDER"] = df["CODE_GENDER"].replace("XNA", np.nan)

    if "ORGANIZATION_TYPE" in df.columns:
        df["ORGANIZATION_TYPE"] = df["ORGANIZATION_TYPE"].replace("XNA", np.nan)

    if "DAYS_EMPLOYED" in df.columns:
        df["DAYS_EMPLOYED_ANOM"] = (df["DAYS_EMPLOYED"] == ANOMALOUS_DAYS_EMPLOYED).astype(
            np.uint8
        )
        df.loc[df["DAYS_EMPLOYED"] == ANOMALOUS_DAYS_EMPLOYED, "DAYS_EMPLOYED"] = np.nan

    df["AGE_YEARS"] = -df["DAYS_BIRTH"] / 365.25
    df["EMPLOYED_YEARS"] = -df["DAYS_EMPLOYED"] / 365.25
    df["REGISTRATION_YEARS"] = -df["DAYS_REGISTRATION"] / 365.25
    df["ID_PUBLISH_YEARS"] = -df["DAYS_ID_PUBLISH"] / 365.25

    df["CREDIT_INCOME_RATIO"] = safe_divide(df["AMT_CREDIT"], df["AMT_INCOME_TOTAL"])
    df["ANNUITY_INCOME_RATIO"] = safe_divide(df["AMT_ANNUITY"], df["AMT_INCOME_TOTAL"])
    df["ANNUITY_CREDIT_RATIO"] = safe_divide(df["AMT_ANNUITY"], df["AMT_CREDIT"])
    df["GOODS_CREDIT_RATIO"] = safe_divide(df["AMT_GOODS_PRICE"], df["AMT_CREDIT"])
    df["CREDIT_GOODS_DIFF"] = df["AMT_CREDIT"] - df["AMT_GOODS_PRICE"]
    df["INCOME_PER_CHILD"] = safe_divide(df["AMT_INCOME_TOTAL"], df["CNT_CHILDREN"] + 1)
    df["INCOME_PER_FAMILY_MEMBER"] = safe_divide(df["AMT_INCOME_TOTAL"], df["CNT_FAM_MEMBERS"])
    df["CHILDREN_RATIO"] = safe_divide(df["CNT_CHILDREN"], df["CNT_FAM_MEMBERS"])
    df["DAYS_EMPLOYED_PERC"] = safe_divide(df["DAYS_EMPLOYED"], df["DAYS_BIRTH"])
    df["PHONE_CHANGE_YEARS"] = -df["DAYS_LAST_PHONE_CHANGE"] / 365.25

    ext_sources = [column for column in ["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"] if column in df]
    if ext_sources:
        df["EXT_SOURCE_MEAN"] = df[ext_sources].mean(axis=1)
        df["EXT_SOURCE_STD"] = df[ext_sources].std(axis=1)
        df["EXT_SOURCE_MIN"] = df[ext_sources].min(axis=1)
        df["EXT_SOURCE_MAX"] = df[ext_sources].max(axis=1)

    document_flags = [column for column in df.columns if column.startswith("FLAG_DOCUMENT_")]
    if document_flags:
        df["DOCUMENT_COUNT"] = df[document_flags].sum(axis=1)

    contact_flags = [
        column
        for column in [
            "FLAG_MOBIL",
            "FLAG_EMP_PHONE",
            "FLAG_WORK_PHONE",
            "FLAG_CONT_MOBILE",
            "FLAG_PHONE",
            "FLAG_EMAIL",
        ]
        if column in df.columns
    ]
    if contact_flags:
        df["CONTACT_SCORE"] = df[contact_flags].sum(axis=1)

    return df


def aggregate_numeric(
    df: pd.DataFrame,
    group_key: str,
    prefix: str,
    columns: list[str] | None = None,
    aggregations: tuple[str, ...] = ("mean", "min", "max", "sum", "var"),
) -> pd.DataFrame:
    if columns is None:
        columns = [
            column
            for column in df.select_dtypes(include=[np.number]).columns
            if column not in {group_key, "SK_ID_PREV", "SK_ID_BUREAU", "TARGET"}
        ]
    else:
        columns = [column for column in columns if column in df.columns]

    if not columns:
        return df[[group_key]].drop_duplicates().copy()

    aggregated = df.groupby(group_key, sort=False)[columns].agg(list(aggregations))
    aggregated.columns = [
        f"{prefix}_{column}_{aggregation}".upper() for column, aggregation in aggregated.columns
    ]
    return aggregated.reset_index()


def aggregate_categorical(
    df: pd.DataFrame,
    group_key: str,
    prefix: str,
    columns: list[str],
    min_frequency: float = 0.005,
) -> pd.DataFrame:
    columns = [column for column in columns if column in df.columns]
    if not columns:
        return df[[group_key]].drop_duplicates().copy()

    frames = [df[[group_key]].drop_duplicates().set_index(group_key)]
    for column in columns:
        counts = df[column].value_counts(normalize=True, dropna=False)
        keep_values = counts[counts >= min_frequency].index
        series = df[column].where(df[column].isin(keep_values), "Other").fillna("Missing")
        dummies = pd.get_dummies(series, prefix=f"{prefix}_{column}", dummy_na=False)
        dummies[group_key] = df[group_key].values
        grouped = dummies.groupby(group_key, sort=False).mean()
        frames.append(grouped)

    aggregated = pd.concat(frames, axis=1).reset_index()
    aggregated.columns = clean_feature_names(aggregated.columns)
    return aggregated


def merge_feature_blocks(base: pd.DataFrame, blocks: list[pd.DataFrame]) -> pd.DataFrame:
    result = normalize_current_id(base)
    for block in blocks:
        if block is not None and not block.empty:
            block = normalize_current_id(block)
            result = result.merge(block, on="SK_ID_CURR", how="left")
    return result


def build_bureau_features(raw_data_dir: Path = RAW_DATA_DIR) -> pd.DataFrame:
    bureau = read_raw_csv("bureau.csv", raw_data_dir)

    amount_columns = [
        "AMT_CREDIT_SUM",
        "AMT_CREDIT_SUM_DEBT",
        "AMT_CREDIT_SUM_LIMIT",
        "AMT_CREDIT_SUM_OVERDUE",
        "AMT_CREDIT_MAX_OVERDUE",
        "AMT_ANNUITY",
    ]
    for column in amount_columns:
        if column in bureau:
            bureau[column] = pd.to_numeric(bureau[column], errors="coerce")

    bureau["BUREAU_DEBT_CREDIT_RATIO"] = safe_divide(
        bureau["AMT_CREDIT_SUM_DEBT"], bureau["AMT_CREDIT_SUM"]
    )
    bureau["BUREAU_OVERDUE_DEBT_RATIO"] = safe_divide(
        bureau["AMT_CREDIT_SUM_OVERDUE"], bureau["AMT_CREDIT_SUM_DEBT"]
    )

    bureau_balance_path = raw_data_dir / "bureau_balance.csv"
    if bureau_balance_path.exists():
        bureau_balance = read_raw_csv("bureau_balance.csv", raw_data_dir)
        status_counts = (
            bureau_balance.groupby(["SK_ID_BUREAU", "STATUS"], sort=False)
            .size()
            .unstack(fill_value=0)
        )
        status_share = status_counts.div(status_counts.sum(axis=1), axis=0)
        status_share.columns = [f"BB_STATUS_{column}_SHARE" for column in status_share.columns]
        months = bureau_balance.groupby("SK_ID_BUREAU", sort=False)["MONTHS_BALANCE"].agg(
            ["min", "max", "count"]
        )
        months.columns = ["BB_MONTHS_MIN", "BB_MONTHS_MAX", "BB_MONTHS_COUNT"]
        bureau_balance_agg = pd.concat([months, status_share], axis=1).reset_index()
        bureau = bureau.merge(bureau_balance_agg, on="SK_ID_BUREAU", how="left")
        del bureau_balance, status_counts, status_share, months, bureau_balance_agg

    numeric = aggregate_numeric(bureau, "SK_ID_CURR", "BURO")
    categorical = aggregate_categorical(
        bureau,
        "SK_ID_CURR",
        "BURO",
        ["CREDIT_ACTIVE", "CREDIT_CURRENCY", "CREDIT_TYPE"],
    )
    count = bureau.groupby("SK_ID_CURR", sort=False)["SK_ID_BUREAU"].count().reset_index()
    count.columns = ["SK_ID_CURR", "BURO_RECORD_COUNT"]

    active = aggregate_numeric(
        bureau[bureau["CREDIT_ACTIVE"] == "Active"], "SK_ID_CURR", "BURO_ACTIVE"
    )
    closed = aggregate_numeric(
        bureau[bureau["CREDIT_ACTIVE"] == "Closed"], "SK_ID_CURR", "BURO_CLOSED"
    )

    return reduce_memory_usage(merge_feature_blocks(count, [numeric, categorical, active, closed]))


def build_previous_application_features(raw_data_dir: Path = RAW_DATA_DIR) -> pd.DataFrame:
    previous = read_raw_csv("previous_application.csv", raw_data_dir)

    day_columns = [column for column in previous.columns if column.startswith("DAYS_")]
    for column in day_columns:
        previous.loc[previous[column] == ANOMALOUS_DAYS_EMPLOYED, column] = np.nan

    previous["PREV_CREDIT_APPLICATION_RATIO"] = safe_divide(
        previous["AMT_CREDIT"], previous["AMT_APPLICATION"]
    )
    previous["PREV_DOWN_PAYMENT_RATIO"] = safe_divide(
        previous["AMT_DOWN_PAYMENT"], previous["AMT_CREDIT"]
    )
    previous["PREV_GOODS_CREDIT_RATIO"] = safe_divide(
        previous["AMT_GOODS_PRICE"], previous["AMT_CREDIT"]
    )

    numeric = aggregate_numeric(previous, "SK_ID_CURR", "PREV")
    categorical = aggregate_categorical(
        previous,
        "SK_ID_CURR",
        "PREV",
        [
            "NAME_CONTRACT_TYPE",
            "NAME_CONTRACT_STATUS",
            "NAME_PAYMENT_TYPE",
            "CODE_REJECT_REASON",
            "NAME_CLIENT_TYPE",
            "NAME_PORTFOLIO",
            "NAME_PRODUCT_TYPE",
            "CHANNEL_TYPE",
            "NAME_YIELD_GROUP",
            "PRODUCT_COMBINATION",
        ],
    )
    count = previous.groupby("SK_ID_CURR", sort=False)["SK_ID_PREV"].count().reset_index()
    count.columns = ["SK_ID_CURR", "PREV_RECORD_COUNT"]

    approved = aggregate_numeric(
        previous[previous["NAME_CONTRACT_STATUS"] == "Approved"], "SK_ID_CURR", "PREV_APPROVED"
    )
    refused = aggregate_numeric(
        previous[previous["NAME_CONTRACT_STATUS"] == "Refused"], "SK_ID_CURR", "PREV_REFUSED"
    )

    return reduce_memory_usage(merge_feature_blocks(count, [numeric, categorical, approved, refused]))


def build_pos_cash_features(raw_data_dir: Path = RAW_DATA_DIR) -> pd.DataFrame:
    pos = read_raw_csv("POS_CASH_balance.csv", raw_data_dir)
    numeric = aggregate_numeric(pos, "SK_ID_CURR", "POS")
    categorical = aggregate_categorical(pos, "SK_ID_CURR", "POS", ["NAME_CONTRACT_STATUS"])
    count = pos.groupby("SK_ID_CURR", sort=False)["SK_ID_PREV"].count().reset_index()
    count.columns = ["SK_ID_CURR", "POS_RECORD_COUNT"]
    return reduce_memory_usage(merge_feature_blocks(count, [numeric, categorical]))


def build_installments_features(raw_data_dir: Path = RAW_DATA_DIR) -> pd.DataFrame:
    installments = read_raw_csv("installments_payments.csv", raw_data_dir)
    installments["INST_PAYMENT_RATIO"] = safe_divide(
        installments["AMT_PAYMENT"], installments["AMT_INSTALMENT"]
    )
    installments["INST_PAYMENT_DIFF"] = installments["AMT_INSTALMENT"] - installments["AMT_PAYMENT"]
    installments["INST_DPD"] = (
        installments["DAYS_ENTRY_PAYMENT"] - installments["DAYS_INSTALMENT"]
    ).clip(lower=0)
    installments["INST_DBD"] = (
        installments["DAYS_INSTALMENT"] - installments["DAYS_ENTRY_PAYMENT"]
    ).clip(lower=0)
    numeric = aggregate_numeric(installments, "SK_ID_CURR", "INST")
    count = installments.groupby("SK_ID_CURR", sort=False)["SK_ID_PREV"].count().reset_index()
    count.columns = ["SK_ID_CURR", "INST_RECORD_COUNT"]
    return reduce_memory_usage(merge_feature_blocks(count, [numeric]))


def build_credit_card_features(raw_data_dir: Path = RAW_DATA_DIR) -> pd.DataFrame:
    card = read_raw_csv("credit_card_balance.csv", raw_data_dir)
    card["CC_BALANCE_LIMIT_RATIO"] = safe_divide(
        card["AMT_BALANCE"], card["AMT_CREDIT_LIMIT_ACTUAL"]
    )
    card["CC_DRAWING_LIMIT_RATIO"] = safe_divide(
        card["AMT_DRAWINGS_CURRENT"], card["AMT_CREDIT_LIMIT_ACTUAL"]
    )
    card["CC_PAYMENT_MIN_RATIO"] = safe_divide(
        card["AMT_PAYMENT_CURRENT"], card["AMT_INST_MIN_REGULARITY"]
    )
    numeric = aggregate_numeric(card, "SK_ID_CURR", "CC")
    categorical = aggregate_categorical(card, "SK_ID_CURR", "CC", ["NAME_CONTRACT_STATUS"])
    count = card.groupby("SK_ID_CURR", sort=False)["SK_ID_PREV"].count().reset_index()
    count.columns = ["SK_ID_CURR", "CC_RECORD_COUNT"]
    return reduce_memory_usage(merge_feature_blocks(count, [numeric, categorical]))


def build_all_side_features(raw_data_dir: Path = RAW_DATA_DIR) -> pd.DataFrame:
    blocks = [
        build_bureau_features(raw_data_dir),
        build_previous_application_features(raw_data_dir),
        build_pos_cash_features(raw_data_dir),
        build_installments_features(raw_data_dir),
        build_credit_card_features(raw_data_dir),
    ]

    side_features = normalize_current_id(blocks[0])
    for block in blocks[1:]:
        block = normalize_current_id(block)
        side_features = side_features.merge(block, on="SK_ID_CURR", how="outer")

    return reduce_memory_usage(side_features)


def build_application_dataset(raw_data_dir: Path = RAW_DATA_DIR) -> pd.DataFrame:
    train = read_raw_csv("application_train.csv", raw_data_dir)
    test = read_raw_csv("application_test.csv", raw_data_dir)
    test["TARGET"] = np.nan
    combined = pd.concat([train, test], ignore_index=True, sort=False)
    return reduce_memory_usage(add_application_features(combined))


def encode_and_split(
    combined: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series, pd.Series]:
    ids = combined["SK_ID_CURR"].copy()
    target = combined["TARGET"].copy()
    feature_frame = combined.drop(columns=["TARGET", "SK_ID_CURR"])
    feature_frame = pd.get_dummies(feature_frame, dummy_na=True)
    feature_frame.columns = clean_feature_names(feature_frame.columns)
    feature_frame = reduce_memory_usage(feature_frame)

    train_mask = target.notna()
    X_train = feature_frame.loc[train_mask].reset_index(drop=True)
    y_train = target.loc[train_mask].astype(np.uint8).reset_index(drop=True)
    X_test = feature_frame.loc[~train_mask].reset_index(drop=True)
    train_ids = ids.loc[train_mask].reset_index(drop=True)
    test_ids = ids.loc[~train_mask].reset_index(drop=True)
    return X_train, y_train, X_test, train_ids, test_ids


def build_model_matrix(
    raw_data_dir: Path = RAW_DATA_DIR,
    include_side_tables: bool = True,
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series, pd.Series, pd.DataFrame]:
    combined = normalize_current_id(build_application_dataset(raw_data_dir))

    if include_side_tables:
        side_features = build_all_side_features(raw_data_dir)
        side_features = normalize_current_id(side_features)
        combined = combined.merge(side_features, on="SK_ID_CURR", how="left")

    combined = reduce_memory_usage(combined)
    X_train, y_train, X_test, train_ids, test_ids = encode_and_split(combined)
    return X_train, y_train, X_test, train_ids, test_ids, combined


def build_single_applicant_features(
    row: pd.DataFrame,
    feature_columns: list[str],
    binary_columns: list[str] | None = None,
    side_features: pd.DataFrame | None = None,
) -> pd.DataFrame:
    frame = add_application_features(row.copy())
    if side_features is not None and "SK_ID_CURR" in frame.columns:
        frame = frame.merge(side_features, on="SK_ID_CURR", how="left")

    frame = frame.drop(columns=[column for column in ["TARGET", "SK_ID_CURR"] if column in frame])
    frame = pd.get_dummies(frame, dummy_na=True)
    frame.columns = clean_feature_names(frame.columns)
    frame = frame.reindex(columns=feature_columns)
    if binary_columns:
        present_binary_columns = [column for column in binary_columns if column in frame.columns]
        frame[present_binary_columns] = frame[present_binary_columns].fillna(0)
    return reduce_memory_usage(frame)
