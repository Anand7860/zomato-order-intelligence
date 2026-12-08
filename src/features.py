
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    OneHotEncoder,
    StandardScaler
)


# Project root directory
ROOT = Path(__file__).resolve().parents[1]

RESTAURANT_PATH = ROOT / "data" / "restaurants.csv"


# Numerical features
NUMERIC_FEATURES = [
    "items",
    "order_value_inr",
    "distance_km",
    "prep_time_min",
    "rider_load",
    "promo_used",
    "hour",
    "is_peak_hour",
    "hour_sin",
    "hour_cos",
    "restaurant_frequency",
    "distance_rain_interaction",
    "avg_prep_min",
    "price_tier"
]


# Categorical features
CATEGORICAL_FEATURES = [
    "city",
    "weather",
    "payment_mode",
    "distance_band"
]


# Approved raw input columns
RAW_FEATURES = [
    "restaurant_id",
    "order_ts",
    "city",
    "items",
    "order_value_inr",
    "distance_km",
    "prep_time_min",
    "rider_load",
    "weather",
    "payment_mode",
    "promo_used"
]


def build_features(df, freq_counts):

    df = df[RAW_FEATURES].copy()

    # 1. Join restaurant information
    restaurants = pd.read_csv(RESTAURANT_PATH)

    restaurant_columns = [
        "restaurant_id",
        "avg_prep_min",
        "price_tier"
    ]

    df = df.merge(
        restaurants[restaurant_columns],
        on="restaurant_id",
        how="left",
        validate="many_to_one",
        sort=False
    )

    # 2. Extract hour from timestamp
    timestamp = pd.to_datetime(
        df["order_ts"],
        errors="raise"
    )

    df["hour"] = timestamp.dt.hour

    # 3. Identify peak hours
    df["is_peak_hour"] = (
        df["hour"].between(19, 21)
    ).astype(int)

    # 4. Cyclical hour encoding
    df["hour_sin"] = np.sin(
        2 * np.pi * df["hour"] / 24
    )

    df["hour_cos"] = np.cos(
        2 * np.pi * df["hour"] / 24
    )

    # 5. Restaurant frequency encoding
    df["restaurant_frequency"] = (
        df["restaurant_id"]
        .map(freq_counts)
        .fillna(0)
    )

    # 6. Distance and rain interaction
    rain_indicator = df["weather"].isin(
        ["rain", "heavy_rain"]
    ).astype(float)

    rain_indicator = rain_indicator.where(
        df["weather"].notna(),
        np.nan
    )

    df["distance_rain_interaction"] = (
        df["distance_km"] * rain_indicator
    )

    # 7. Distance binning
    df["distance_band"] = pd.cut(
        df["distance_km"],
        bins=[-np.inf, 3, 7, np.inf],
        labels=["short", "medium", "long"]
    ).astype(object)

    # 8. Standardise categorical missing values
    for col in CATEGORICAL_FEATURES:

        df[col] = df[col].astype(object)

        df[col] = df[col].where(
            pd.notna(df[col]),
            np.nan
        )

    # Return only approved model features
    return df[
        NUMERIC_FEATURES + CATEGORICAL_FEATURES
    ]


def make_preprocessor(linear_family=False):

    # Numerical preprocessing
    numeric_pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="median")
        ),
        (
            "scaler",
            StandardScaler()
        )
    ])

    # Categorical preprocessing
    categorical_pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(
                strategy="most_frequent"
            )
        ),
        (
            "encoder",
            OneHotEncoder(
                drop="first" if linear_family else None,
                handle_unknown="ignore",
                sparse_output=False
            )
        )
    ])

    # Combine numerical and categorical pipelines
    preprocessor = ColumnTransformer([
        (
            "num",
            numeric_pipeline,
            NUMERIC_FEATURES
        ),
        (
            "cat",
            categorical_pipeline,
            CATEGORICAL_FEATURES
        )
    ])

    return preprocessor


def make_pipeline(
    model,
    freq_counts,
    linear_family=False
):

    return Pipeline([
        (
            "features",
            FunctionTransformer(
                build_features,
                kw_args={
                    "freq_counts": freq_counts
                },
                validate=False
            )
        ),
        (
            "preprocessor",
            make_preprocessor(
                linear_family=linear_family
            )
        ),
        (
            "model",
            model
        )
    ])
