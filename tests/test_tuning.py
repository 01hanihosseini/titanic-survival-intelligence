import numpy as np
import optuna
import pandas as pd
import pytest

from src.features import RAW_FEATURE_COLS
from src.tuning import(
    TUNABLE_MODELS, build_model, load_best_params, make_cv, save_best_params, suggest_params, tune_model,
)


optuna.logging.set_verbosity(optuna.logging.WARNING)


def _params_from_trial(name):
    """Run Optuna trial capture the sampled parameters."""
    captured = {}

    def objective(trial):
        captured.update(suggest_params(name, trial))
        return 0.0

    optuna.create_study().optimize(objective, n_trials=1)
    return captured

@pytest.fixture
def raw_data():
    rng = np.random.default_rng(0)
    n = 80
    titles = rng.choice(["Mr", "Mrs", "Miss", "Master"], n)
    X = pd.DataFrame({
        "Pclass": rng.integers(1, 4, n),
        "Name":[f"Doe, {t}. John" for t in titles],
        "Sex":rng.choice(["male","female"], n),
        "Age": rng.normal(30, 10, n).clip(1, 80),
        "SibSp": rng.integers(0, 4, n),
        "Parch":rng.integers(0, 3, n),
        "Fare": rng.uniform(5, 100, n),
        "Cabin": rng.choice([None, "C85"], n),
        "Embarked": rng.choice(["S", "C", "Q"], n),
    })[RAW_FEATURE_COLS]
    y = pd.Series(rng.integers(0,2, n))
    return X, y


@pytest.mark.parametrize("name", TUNABLE_MODELS)
def test_search_space_builds_a_model(name):
    params = _params_from_trial(name)
    assert params
    model = build_model(name, params)
    assert hasattr(model, "fit")

def test_unknown_model_raises():
    with pytest.raises(ValueError):
        build_model("Nope", {})

def test_save_and_load_roundtrip(tmp_path):
    study = optuna.create_study(direction="maximize")
    study.optimize(lambda t: t.suggest_float("C", 0.1, 1.0), n_trials=2)
    path = tmp_path / "params.json"
    save_best_params({"Logistic Regression":study}, path)

    loaded = load_best_params(path)
    assert loaded["Logistic Regression"]["params"] == study.best_params
    assert loaded["Logistic Regression"]["cv_roc_auc"] == pytest.approx(study.best_value)


def test_tune_model_smoke(raw_data):
    X, y = raw_data
    study = tune_model("Logistic Regression", X, y, n_trials=2, cv=make_cv(2, 1))
    assert len(study.trials) == 2
    assert 0.0 <= study.best_value <= 1.0