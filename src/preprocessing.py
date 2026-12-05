"""Baseline preprocessing pipeline (Phase 02)."""
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

NUMERIC_COLS = ["Age", "SibSp", "Parch", "Pclass"]
FARE_COLS = ["Fare"]
CATEGORICAL_COLS = ["Sex", "Embarked"]
FEATURE_COLS = NUMERIC_COLS + FARE_COLS + CATEGORICAL_COLS


def make_numeric_pipe() -> Pipeline:
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])


def make_fare_pipe() -> Pipeline:
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
        ("scaler", StandardScaler()),
    ])


def make_categorical_pipe() -> Pipeline:
    return Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])


def build_preprocessor() -> ColumnTransformer:
    """Return an unfitted ColumnTransformer. Fit it on training data only."""
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", make_numeric_pipe(), NUMERIC_COLS),
            ("fare", make_fare_pipe(), FARE_COLS),
            ("cat", make_categorical_pipe(), CATEGORICAL_COLS),
        ],
        remainder="drop",
    )
    return preprocessor.set_output(transform="pandas")