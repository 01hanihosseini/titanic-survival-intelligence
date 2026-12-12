import numpy as np
import pandas as pd
import pytest

import joblib

from src.config import PROJECT_ROOT
from src.features import RAW_FEATURE_COLS
from src.inference import TITLES, build_passenger_frame, title_sex_warning

MODEL_PATH = PROJECT_ROOT / "models" / "final_pipeline.joblib"


def _frame(**overrides):
    args = dict(pclass=2, sex="female", title="Miss", age=30.0, sibsp=0,
                parch=0, fare=20.0, embarked="S", has_cabin=False)
    args.update(overrides)
    return build_passenger_frame(**args)


def test_frame_has_raw_columns_and_one_row():
    frame = _frame()
    assert list(frame.columns) == RAW_FEATURE_COLS
    assert len(frame) == 1


def test_unknown_age_becomes_nan():
    assert np.isnan(_frame(age=None).loc[0, "Age"])
    assert _frame(age=30.0).loc[0, "Age"] == 30.0


def test_cabin_flag():
    assert pd.isna(_frame(has_cabin=False).loc[0, "Cabin"])
    assert not pd.isna(_frame(has_cabin=True).loc[0, "Cabin"])


@pytest.mark.parametrize("label,name_title", list(TITLES.items()))
def test_title_is_embedded_in_name(label, name_title):
    name = _frame(title=label).loc[0, "Name"]
    assert f", {name_title}." in name


def test_unknown_title_raises():
    with pytest.raises(ValueError):
        _frame(title="Duke")


@pytest.mark.parametrize("sex,title,expect_warning", [
    ("male", "Mrs", True),
    ("male", "Miss", True),
    ("female", "Mr", True),
    ("female", "Master", True),
    ("male", "Mr", False),
    ("female", "Miss", False),
])
def test_title_sex_warning(sex, title, expect_warning):
    assert (title_sex_warning(sex, title) is not None) == expect_warning


@pytest.mark.skipif(not MODEL_PATH.exists(), reason="final pipeline not available")
def test_pipeline_ranks_obvious_cases():
    pipe = joblib.load(MODEL_PATH)
    likely = _frame(pclass=1, sex="female", title="Miss", age=25.0, fare=80.0,
                    embarked="C", has_cabin=True)
    unlikely = _frame(pclass=3, sex="male", title="Mr", age=40.0, fare=8.0,
                      embarked="S", has_cabin=False)
    p_likely = pipe.predict_proba(likely)[0, 1]
    p_unlikely = pipe.predict_proba(unlikely)[0, 1]
    assert 0.0 <= p_unlikely < p_likely <= 1.0