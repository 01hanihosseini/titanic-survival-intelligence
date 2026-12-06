import numpy as np
import pandas as pd
import pytest

from src.features import (
    RAW_FEATURE_COLS,
    DerivedFeatures,
    FeatureEngineer,
    TitleAgeImputer,
    build_feature_pipeline,
)


@pytest.fixture
def raw_df():
    rng = np.random.default_rng(0)
    n = 200
    names = rng.choice(
        ["A, Mr. X", "B, Mrs. Y", "C, Miss. Z", "D, Master. W", "E, Dr. V", "F, Mlle. U"], n
    )
    return pd.DataFrame({
        "Pclass": rng.integers(1, 4, n),
        "Name": names,
        "Sex": rng.choice(["male", "female"], n),
        "Age": np.where(rng.random(n) < 0.2, np.nan, rng.uniform(1, 80, n)),
        "SibSp": rng.integers(0, 4, n),
        "Parch": rng.integers(0, 3, n),
        "Fare": rng.exponential(30, n),
        "Cabin": np.where(rng.random(n) < 0.77, None, "C1"),
        "Embarked": rng.choice(["S", "C", "Q", None], n, p=[0.6, 0.2, 0.15, 0.05]),
    })


def test_title_grouping_and_aliases(raw_df):
    out = FeatureEngineer().fit_transform(raw_df)
    assert set(out["Title"]) <= {"Mr", "Mrs", "Miss", "Master", "Rare"}
    assert "Mlle" not in set(out["Title"])


def test_family_features(raw_df):
    out = FeatureEngineer().fit_transform(raw_df)
    assert (out["FamilySize"] == raw_df["SibSp"] + raw_df["Parch"] + 1).all()
    assert ((out["FamilySize"] == 1) == (out["IsAlone"] == 1)).all()


def test_input_is_not_modified(raw_df):
    before = raw_df.copy()
    FeatureEngineer().fit_transform(raw_df)
    pd.testing.assert_frame_equal(raw_df, before)


def test_title_age_imputer_learns_from_train_only(raw_df):
    fe = FeatureEngineer()
    train = fe.transform(raw_df.iloc[:150])
    other = fe.transform(raw_df.iloc[150:])
    imp = TitleAgeImputer().fit(train)
    expected = train.loc[train["Title"] == "Mr", "Age"].median()
    assert imp.title_medians_["Mr"] == pytest.approx(expected)
    assert imp.transform(other)["Age"].isna().sum() == 0


def test_derived_features(raw_df):
    df = raw_df.fillna({"Age": 30}).iloc[:5].copy()
    df.loc[df.index[0], "Age"] = 5
    out = DerivedFeatures().fit_transform(df)
    assert out["IsChild"].iloc[0] == 1
    assert out["SexPclass"].iloc[0] == f"{df['Sex'].iloc[0]}_{df['Pclass'].iloc[0]}"


def test_full_pipeline_output(raw_df):
    X = build_feature_pipeline().fit_transform(raw_df[RAW_FEATURE_COLS])
    assert X.isna().sum().sum() == 0
    assert X.shape == (len(raw_df), 28)