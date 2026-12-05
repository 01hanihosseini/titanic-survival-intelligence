"""Row-wise (stateless) feature engineering for Phase 03."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from src.preprocessing import make_categorical_pipe, make_fare_pipe, make_numeric_pipe

COMMON_TITLES = ["Mr", "Mrs", "Miss", "Master"]
TITLE_ALIASES = {"Mlle": "Miss", "Ms": "Miss", "Mme": "Mrs"}

RAW_FEATURE_COLS = [
    "Pclass", "Name", "Sex", "Age", "SibSp", "Parch", "Fare", "Cabin", "Embarked",
]


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Add Title, FamilySize, IsAlone, FamilyGroup and HasCabin.

    Every feature is computed row by row, so nothing is learned from the
    data and there is no leakage risk.
    """

    def fit(self, X: pd.DataFrame, y=None):
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        title = X["Name"].str.extract(r",\s*([^\.]+)\.", expand=False).str.strip()
        title = title.replace(TITLE_ALIASES)
        X["Title"] = title.where(title.isin(COMMON_TITLES), "Rare")
        X["FamilySize"] = X["SibSp"] + X["Parch"] + 1
        X["IsAlone"] = (X["FamilySize"] == 1).astype(int)
        X["FamilyGroup"] = pd.cut(
            X["FamilySize"], bins=[0, 1, 4, np.inf], labels=["alone", "small", "large"]
        ).astype(str)
        X["HasCabin"] = X["Cabin"].notna().astype(int)
        return X


class TitleAgeImputer(BaseEstimator, TransformerMixin):
    """Fill missing Age with the median Age of the passenger's Title.

    Medians are learned in fit(), so fit this on training data only.
    Requires the Title column created by FeatureEngineer.
    """

    def fit(self, X: pd.DataFrame, y=None):
        self.global_median_ = X["Age"].median()
        self.title_medians_ = X.groupby("Title")["Age"].median().to_dict()
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        fill = X["Title"].map(self.title_medians_).fillna(self.global_median_)
        X["Age"] = X["Age"].fillna(fill)
        return X



class DerivedFeatures(BaseEstimator, TransformerMixin):
    """Add IsChild and SexPclass. Must run after Age has been imputed."""

    child_max_age = 12

    def fit(self, X: pd.DataFrame, y=None):
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        X["IsChild"] = (X["Age"] <= self.child_max_age).astype(int)
        X["SexPclass"] = X["Sex"] + "_" + X["Pclass"].astype(str)
        return X



def build_feature_pipeline() -> Pipeline:
    """Feature engineering followed by preprocessing. Unfitted."""
    column_transformer = ColumnTransformer(
        transformers=[
            ("num", make_numeric_pipe(), ["Age", "SibSp", "Parch", "Pclass", "FamilySize"]),
            ("fare", make_fare_pipe(), ["Fare"]),
            ("bin", "passthrough", ["IsAlone", "HasCabin", "IsChild"]),
            ("cat", make_categorical_pipe(), ["Sex", "Embarked", "Title", "FamilyGroup", "SexPclass"]),
        ],
        remainder="drop",
    ).set_output(transform="pandas")
    return Pipeline([
        ("features", FeatureEngineer()),
        ("age_imputer", TitleAgeImputer()),
        ("derived", DerivedFeatures()),
        ("preprocess", column_transformer),
    ])