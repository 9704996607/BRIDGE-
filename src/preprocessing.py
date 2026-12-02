
"""Preprocessing, validation and feature engineering."""

from __future__ import annotations

from typing import Iterable
import numpy as np
import pandas as pd

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


FEATURE_COLUMNS = [
    "Age_of_Bridge",
    "Traffic_Volume",
    "Material_Type",
    "Maintenance_Level",
]

TARGET_COLUMN = "Bridge_Condition"

VALID_MATERIALS = ("Concrete", "Steel")

VALID_MAINTENANCE_LEVELS = (
    "No-Maintenance",
    "Annual",
    "Bi-Annual",
)

_MATERIAL_ALIASES = {
    "concrete": "Concrete",
    "steel": "Steel",
}

_MAINTENANCE_ALIASES = {
    "no-maintainance": "No-Maintenance",
    "no-maintenance": "No-Maintenance",
    "no maintenance": "No-Maintenance",
    "none": "No-Maintenance",
    "annual": "Annual",
    "bi-annual": "Bi-Annual",
    "biannual": "Bi-Annual",
    "bi annual": "Bi-Annual",
}


def normalize_bridge_dataframe(
    df: pd.DataFrame,
    require_target: bool = False
) -> pd.DataFrame:
    """Validate and normalize bridge data."""

    required = FEATURE_COLUMNS.copy()

    if require_target:
        required.append(TARGET_COLUMN)

    missing = [
        col for col in required
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing columns: {', '.join(missing)}"
        )

    if df.empty:
        raise ValueError("Input data is empty.")

    cleaned = df.copy()

    # Numerical validation
    for col in ["Age_of_Bridge", "Traffic_Volume"]:

        cleaned[col] = pd.to_numeric(
            cleaned[col], errors="coerce"
        )

        if cleaned[col].isna().any():
            raise ValueError(
                f"{col} contains missing or invalid values."
            )

        if not np.isfinite(cleaned[col]).all():
            raise ValueError(
                f"{col} contains infinite values."
            )

        if (cleaned[col] < 0).any():
            raise ValueError(
                f"{col} cannot be negative."
            )

    # Material validation
    cleaned["Material_Type"] = (
        cleaned["Material_Type"]
        .astype(str)
        .str.strip()
        .str.lower()
        .map(_MATERIAL_ALIASES)
    )

    if cleaned["Material_Type"].isna().any():
        raise ValueError(
            "Material must be Concrete or Steel."
        )

    # Maintenance validation
    cleaned["Maintenance_Level"] = (
        cleaned["Maintenance_Level"]
        .astype(str)
        .str.strip()
        .str.lower()
        .map(_MAINTENANCE_ALIASES)
    )

    if cleaned["Maintenance_Level"].isna().any():
        raise ValueError(
            "Invalid maintenance level."
        )

    # Target validation
    if require_target:

        target = pd.to_numeric(
            cleaned[TARGET_COLUMN],
            errors="coerce"
        )

        if not target.isin([0, 1]).all():
            raise ValueError(
                "Bridge condition must be 0 or 1."
            )

        cleaned[TARGET_COLUMN] = target.astype(int)

    return cleaned


class BridgeFeatureEngineer(
    BaseEstimator, TransformerMixin
):
    """Generate additional features for prediction."""

    def fit(
        self,
        X: pd.DataFrame,
        y: Iterable[int] | None = None
    ):
        return self

    def transform(
        self,
        X: pd.DataFrame
    ) -> pd.DataFrame:

        df = normalize_bridge_dataframe(
            pd.DataFrame(X),
            require_target=False
        )

        age = df["Age_of_Bridge"]
        traffic = df["Traffic_Volume"]

        df["Age_Traffic_Log"] = np.log1p(
            age * traffic
        )

        df["Traffic_Per_Year"] = (
            traffic / (age + 1.0)
        )

        df["Is_Mature_Bridge"] = (
            age >= 50
        ).astype(int)

        df["Is_High_Traffic"] = (
            traffic >= 2000
        ).astype(int)

        return df


NUMERIC_ENGINEERED_FEATURES = [
    "Age_of_Bridge",
    "Traffic_Volume",
    "Age_Traffic_Log",
    "Traffic_Per_Year",
    "Is_Mature_Bridge",
    "Is_High_Traffic",
]

CATEGORICAL_FEATURES = [
    "Material_Type",
    "Maintenance_Level",
]


def build_preprocessor() -> Pipeline:
    """Create the preprocessing pipeline."""

    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="most_frequent")
            ),
            (
                "encoder",
                OneHotEncoder(
                    categories=[
                        list(VALID_MATERIALS),
                        list(VALID_MAINTENANCE_LEVELS),
                    ],
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
            ),
        ]
    )

    column_transformer = ColumnTransformer(
        transformers=[
            (
                "num",
                numeric_transformer,
                NUMERIC_ENGINEERED_FEATURES,
            ),
            (
                "cat",
                categorical_transformer,
                CATEGORICAL_FEATURES,
            ),
        ],
        remainder="drop",
    )

    return Pipeline(
        steps=[
            (
                "feature_engineer",
                BridgeFeatureEngineer()
            ),
            (
                "column_transformer",
                column_transformer
            ),
        ]
    )