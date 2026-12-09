import matplotlib

matplotlib.use("Agg")  # no GUI needed in tests

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from src.evaluation import (
    bootstrap_ci, compute_metrics, evaluate_models, fit_final_models,
    plot_confusion, plot_roc_curves, save_pipeline,
)
from src.features import RAW_FEATURE_COLS


@pytest.fixture
def raw_data():
    rng = np.random.default_rng(0)
    n = 80
    titles = rng.choice(["Mr", "Mrs", "Miss", "Master"], n)
    X = pd.DataFrame({
        "Pclass": rng.integers(1, 4, n),
        "Name": [f"Doe, {t}. John" for t in titles],
        "Sex": rng.choice(["male", "female"], n),
        "Age": rng.normal(30, 10, n).clip(1, 80),
        "SibSp": rng.integers(0, 4, n),
        "Parch": rng.integers(0, 3, n),
        "Fare": rng.uniform(5, 100, n),
        "Cabin": rng.choice([None, "C85"], n),
        "Embarked": rng.choice(["S", "C", "Q"], n),
    })[RAW_FEATURE_COLS]
    y = pd.Series(rng.integers(0, 2, n))
    return X, y


@pytest.fixture
def fitted_pipes(raw_data):
    X, y = raw_data
    best_params = {"Logistic Regression": {"params": {"C": 1.0}}}
    return fit_final_models(X, y, best_params)


def test_compute_metrics_perfect_prediction():
    y = np.array([0, 0, 1, 1])
    m = compute_metrics(y, y, np.array([0.1, 0.2, 0.8, 0.9]))
    assert all(v == pytest.approx(1.0) for v in m.values())


def test_compute_metrics_known_values():
    y = np.array([0, 0, 1, 1])
    pred = np.array([0, 1, 1, 1])
    proba = np.array([0.1, 0.6, 0.7, 0.9])
    m = compute_metrics(y, pred, proba)
    assert m["accuracy"] == pytest.approx(0.75)
    assert m["precision"] == pytest.approx(2 / 3)
    assert m["recall"] == pytest.approx(1.0)
    assert m["f1"] == pytest.approx(0.8)
    assert m["roc_auc"] == pytest.approx(1.0)


def test_bootstrap_ci_bounds_are_valid():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 100)
    proba = np.clip(y * 0.4 + rng.uniform(0, 0.6, 100), 0, 1)
    low, high = bootstrap_ci(y, proba, "roc_auc", n_boot=200)
    assert 0.0 <= low <= high <= 1.0


def test_bootstrap_ci_is_reproducible():
    rng = np.random.default_rng(2)
    y = rng.integers(0, 2, 100)
    proba = rng.uniform(0, 1, 100)
    first = bootstrap_ci(y, proba, "accuracy", n_boot=200)
    second = bootstrap_ci(y, proba, "accuracy", n_boot=200)
    assert first == second


def test_bootstrap_ci_rejects_unknown_metric():
    with pytest.raises(ValueError):
        bootstrap_ci([0, 1, 0, 1], [0.1, 0.9, 0.2, 0.8], "nope")


def test_evaluate_models_structure(fitted_pipes, raw_data):
    X, y = raw_data
    results = evaluate_models(fitted_pipes, X, y)
    assert set(results.index) == {"Dummy (baseline)", "Logistic Regression"}
    assert list(results.columns) == ["accuracy", "precision", "recall", "f1", "roc_auc"]
    assert results.to_numpy().min() >= 0.0 and results.to_numpy().max() <= 1.0
    assert results.loc["Dummy (baseline)", "roc_auc"] == pytest.approx(0.5)


def test_threshold_zero_predicts_everyone_survived(fitted_pipes, raw_data):
    X, y = raw_data
    results = evaluate_models(fitted_pipes, X, y, threshold=0.0)
    assert results.loc["Logistic Regression", "recall"] == pytest.approx(1.0)


def test_save_pipeline_roundtrip(fitted_pipes, raw_data, tmp_path):
    import joblib

    X, _ = raw_data
    path = tmp_path / "nested" / "pipe.joblib"
    save_pipeline(fitted_pipes["Logistic Regression"], path)
    loaded = joblib.load(path)
    np.testing.assert_allclose(
        loaded.predict_proba(X),
        fitted_pipes["Logistic Regression"].predict_proba(X),
    )


def test_plots_return_figures(fitted_pipes, raw_data):
    X, y = raw_data
    fig_cm = plot_confusion(fitted_pipes["Logistic Regression"], X, y)
    fig_roc = plot_roc_curves(fitted_pipes, X, y)
    assert isinstance(fig_cm, plt.Figure)
    assert isinstance(fig_roc, plt.Figure)
    plt.close("all")