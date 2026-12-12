"""SHAP explanations of the final pipeline (Phase 07)."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.pipeline import Pipeline

# Numeric columns the model sees scaled; we show them in original units in plots.
ORIGINAL_UNIT_COLS = ["Age", "SibSp", "Parch", "Pclass", "FamilySize", "Fare"]


def split_pipeline(pipe: Pipeline):
    """Return (feature pipeline, fitted model) of the final pipeline."""
    return pipe.named_steps["prep"], pipe.named_steps["model"]


def clean_feature_names(names) -> list:
    """'cat__Sex_male' -> 'Sex_male'."""
    return [n.split("__", 1)[-1] for n in names]


def compute_shap(pipe: Pipeline, X: pd.DataFrame) -> shap.Explanation:
    """SHAP values (log-odds of survival) of every row of raw data X."""
    prep, model = split_pipeline(pipe)
    X_t = prep.transform(X)  # model input: scaled/encoded DataFrame
    raw = shap.TreeExplainer(model)(X_t)

    values = raw.values
    if values.ndim == 3:  # some versions return one slice per class
        values = values[:, :, 1]

    names = clean_feature_names(X_t.columns)
    data = X_t.to_numpy(dtype=float).copy()

    # Replace scaled numeric values by original units, for readable plots only.
    original = X
    for _, step in prep.steps[:-1]:
        original = step.transform(original)
    for col in ORIGINAL_UNIT_COLS:
        if col in names and col in original.columns:
            data[:, names.index(col)] = original[col].to_numpy(dtype=float)

    return shap.Explanation(
        values=values,
        base_values=np.broadcast_to(raw.base_values, (len(X_t),)).copy(),
        data=data,
        feature_names=names,
    )


def probability_from_shap(exp: shap.Explanation) -> np.ndarray:
    """base value + sum of SHAP values, converted from log-odds to probability."""
    margin = exp.base_values + exp.values.sum(axis=1)
    return 1.0 / (1.0 + np.exp(-margin))


def global_importance(exp: shap.Explanation) -> pd.DataFrame:
    """Mean absolute SHAP value per feature, largest first."""
    importance = np.abs(exp.values).mean(axis=0)
    return (
        pd.Series(importance, index=exp.feature_names, name="mean_abs_shap")
        .sort_values(ascending=False)
        .to_frame()
    )


def plot_bar(exp: shap.Explanation, max_display: int = 15):
    plt.figure()
    shap.plots.bar(exp, max_display=max_display, show=False)
    return plt.gcf()


def plot_beeswarm(exp: shap.Explanation, max_display: int = 15):
    plt.figure()
    shap.plots.beeswarm(exp, max_display=max_display, show=False)
    return plt.gcf()


def plot_waterfall(exp: shap.Explanation, row: int, max_display: int = 12):
    plt.figure()
    shap.plots.waterfall(exp[row], max_display=max_display, show=False)
    return plt.gcf()


def plot_dependence(exp: shap.Explanation, feature: str):
    plt.figure()
    shap.plots.scatter(exp[:, feature], show=False)
    return plt.gcf()