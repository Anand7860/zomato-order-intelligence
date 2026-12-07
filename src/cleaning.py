
import numpy as np
import pandas as pd
from pathlib import Path

AUDIT_PATH = Path("reports/partA_data_audit.md")

MISSING_COLUMNS = [
    "distance_km",
    "prep_time_min",
    "rider_load",
    "weather"
]


def missing_count(df):
    return int(df[MISSING_COLUMNS].isna().sum().sum())


def parse_timestamps(series):

    series = series.str.strip()

    year_first = series.str.contains("-", na=False)
    day_first = series.str.contains("/", na=False)

    parsed = pd.Series(
        pd.NaT,
        index=series.index,
        dtype="datetime64[ns]"
    )

    parsed.loc[year_first] = pd.to_datetime(
        series.loc[year_first],
        format="%Y-%m-%d %H:%M",
        errors="raise"
    )

    parsed.loc[day_first] = pd.to_datetime(
        series.loc[day_first],
        format="%d/%m/%Y %H:%M",
        errors="raise"
    )

    return parsed


def clean_orders(df):

    df = df.copy()
    audit = []

    def log_step(step):
        audit.append({
            "Step": step,
            "Rows": len(df),
            "Missing cells": missing_count(df)
        })

    log_step("Raw data")

    # 1. Remove exact duplicates
    df = df.drop_duplicates(keep="first").copy()

    log_step("Remove duplicates")

    # 2. Standardise strings
    string_columns = df.select_dtypes(
        include=["object", "string"]
    ).columns

    for col in string_columns:
        df[col] = df[col].str.strip()

    df["city"] = df["city"].str.title()

    df["city"] = df["city"].replace(
        {"Bangalore": "Bengaluru"}
    )

    df["weather"] = df["weather"].replace(
        {"NA": np.nan}
    )

    log_step("Standardise strings")

    # 3. Correct data types
    df["order_value_inr"] = (
        df["order_value_inr"]
        .astype(str)
        .str.replace("INR", "", regex=False)
        .str.replace(",", "", regex=False)
        .str.strip()
        .astype(float)
    )

    df["order_ts"] = parse_timestamps(
        df["order_ts"]
    )

    log_step("Correct data types")

    # 4. Remove impossible values
    valid_items = df["items"] != 0

    valid_distance = (
        df["distance_km"].isna()
        | (df["distance_km"] >= 0)
    )

    df = df.loc[
        valid_items & valid_distance
    ].copy()

    log_step("Remove impossible values")

    # Write the cleaning audit report
    AUDIT_PATH.parent.mkdir(
        parents=True, exist_ok=True
    )

    report = "# Part A - Data Foundation and Statistical Audit\n\n"

    report += "## 1. Data Cleaning Audit\n\n"

    report += "| Step | Rows | Missing cells |\n"
    report += "|---|---:|---:|\n"

    for row in audit:
        report += (
            f"| {row['Step']} | {row['Rows']} | "
            f"{row['Missing cells']} |\n"
        )

    AUDIT_PATH.write_text(
        report, encoding="utf-8"
    )

    print(pd.DataFrame(audit).to_string(index=False))

    return df.reset_index(drop=True)


def validate_orders(df):

    expected_cities = {
        "Bengaluru",
        "Mumbai",
        "Delhi",
        "Hyderabad",
        "Pune"
    }

    assert df.duplicated().sum() == 0, \
        "Duplicate records found"

    assert set(df["city"].unique()) == expected_cities, \
        "Invalid city values"

    assert (df["items"] >= 1).all(), \
        "Invalid item quantities"

    assert (df["distance_km"].dropna() > 0).all(), \
        "Invalid distance"

    assert df["order_ts"].notna().all(), \
        "Unparsed timestamps"

    assert df["order_ts"].between(
        "2026-01-01 00:00",
        "2026-04-30 23:59"
    ).all(), "Timestamp outside valid range"

    assert pd.api.types.is_numeric_dtype(
        df["order_value_inr"]
    ), "Order value is not numeric"

    print("\nAll cleaning assertions passed!")


def flag_outliers(train, test):

    train = train.copy()
    test = test.copy()

    # Learn IQR fences from training data only
    q1 = train["order_value_inr"].quantile(0.25)
    q3 = train["order_value_inr"].quantile(0.75)

    iqr = q3 - q1

    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr

    for dataset in [train, test]:

        dataset["is_value_outlier"] = (
            (dataset["order_value_inr"] < lower)
            | (dataset["order_value_inr"] > upper)
        ).astype(int)

    print("\nIQR outlier detection")
    print("Q1:", q1)
    print("Q3:", q3)
    print("IQR:", iqr)
    print("Lower fence:", lower)
    print("Upper fence:", upper)

    print("Training outliers:",
          train["is_value_outlier"].sum())

    print("Testing outliers:",
          test["is_value_outlier"].sum())

    return train, test


def impute_train_test(train, test):

    train = train.copy()
    test = test.copy()

    numeric_columns = [
        "distance_km",
        "prep_time_min",
        "rider_load"
    ]

    # Learn medians from training data only
    for col in numeric_columns:

        median = train[col].median()

        train[col] = train[col].fillna(median)
        test[col] = test[col].fillna(median)

        print(f"{col} median: {median}")

    # Learn weather mode from training data only
    weather_mode = train["weather"].mode().iloc[0]

    train["weather"] = train["weather"].fillna(
        weather_mode
    )

    test["weather"] = test["weather"].fillna(
        weather_mode
    )

    print("Weather mode:", weather_mode)

    assert train.isna().sum().sum() == 0
    assert test.isna().sum().sum() == 0

    print("Imputation completed successfully!")

    return train, test
