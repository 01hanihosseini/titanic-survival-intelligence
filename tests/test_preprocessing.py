import numpy as np
import pandas as pd
import pytest


from src.preprocessing import FEATURE_COLS, build_preprocessor


@pytest.fixture
def sample_df():
    rng = np.random.default_rng(0)
    n = 200
    return pd.DataFrame({
        "Pclass": rng.integers(1, 2, n),
        "Sex": rng.choice(["male", "female"], n),
        "Age": np.where(rng.random(n) < 0.2, np.nan, rng.uniform(1, 80, n)),
        "SibSp": rng.integers(0, 4, n),
        "Parch": rng.integers(0, 3, n),
        "Fare": rng.exponential(30, n),
        "Embarked": rng.choice(["S", "C", "Q", None], n, p=[0.6, 0.2, 0.15, 0.05]),
    })


def test_output_has_n0_missing_values(sample_df):
    X = build_preprocessor().fit_transform(sample_df[FEATURE_COLS])
    assert X.isna().sum().sum() == 0

def test_imputer_learns_median_from_train_only(sample_df):
    train, other = sample_df.iloc[:150], sample_df.iloc[:150]
    pre = build_preprocessor().fit(train[FEATURE_COLS])
    learned = pre.named_transformers_["num"]["imputer"].statistics_[0]
    assert learned == pytest.approx(train["Age"].median())
    assert learned != pytest.approx(sample_df["Age"].median())
    pre.transform(other[FEATURE_COLS]) 

def test_unknown_category_does_not_raise(sample_df):
    pre = build_preprocessor().fit(sample_df[FEATURE_COLS])
    new = sample_df[FEATURE_COLS].iloc[:5].copy()
    new["Embarked"] = "X"
    X = pre.transform(new)
    assert X.filter(like="Embarked").sum().sum() == 0

def test_output_columns_are_named(sample_df):
    X = build_preprocessor().fit_transform(sample_df[FEATURE_COLS])
    assert "cat__Sex_female" in X.columns
    assert X.shape[1] == 10