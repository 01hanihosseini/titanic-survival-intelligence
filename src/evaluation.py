"""Final evaluation on the holdout set (Phase 06)."""
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (
    ConfusionMatrixDisplay, accuracy_score, f1_score, precision_score,
    recall_score, roc_auc_score, roc_curve,
)
from sklearn.pipeline import Pipeline

from src.config import RANDOM_STATE
from src.tuning import build_model, make_pipeline


def fit_final_models(X_train, y_train, best_params: dict) -> dict:
    """Fit every tuned model (plus a dummy baseline) on the full train set."""
    pipes = {"Dummy (baseline)": make_pipeline(DummyClassifier(strategy="most_frequent"))}
    for name, info in best_params.items():
        pipes[name] = make_pipeline(build_model(name, info["params"]))
    for pipe in pipes.values():
        pipe.fit(X_train, y_train)
    return pipes


def compute_metrics(y_true, y_pred, y_proba) -> dict:
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, y_proba),
    }


def evaluate_models(pipes: dict, X, y, threshold: float = 0.5) -> pd.DataFrame:
    """Score every fitted pipeline on (X, y). Call this on the holdout ONCE."""
    rows = []
    for name, pipe in pipes.items():
        proba = pipe.predict_proba(X)[:, 1]
        pred = (proba >= threshold).astype(int)
        rows.append({"model": name, **compute_metrics(y, pred, proba)})
    return pd.DataFrame(rows).set_index("model")


def bootstrap_ci(y, proba, metric: str = "roc_auc", threshold: float = 0.5,
                 n_boot: int = 1000, alpha: float = 0.05) -> tuple:
    """Percentile bootstrap confidence interval of one metric."""
    metric_fns = {
        "roc_auc": lambda yt, pr: roc_auc_score(yt, pr),
        "accuracy": lambda yt, pr: accuracy_score(yt, (pr >= threshold).astype(int)),
        "f1": lambda yt, pr: f1_score(yt, (pr >= threshold).astype(int), zero_division=0),
    }
    if metric not in metric_fns:
        raise ValueError(f"Unsupported metric: {metric}")

    rng = np.random.default_rng(RANDOM_STATE)
    y = np.asarray(y)
    proba = np.asarray(proba)

    scores = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        if len(np.unique(y[idx])) < 2:
            continue
        scores.append(metric_fns[metric](y[idx], proba[idx]))

    scores = np.asarray(scores, dtype=float)
    if scores.size == 0:
        raise ValueError("No valid bootstrap samples.")
    low, high = np.quantile(scores, [alpha / 2, 1 - alpha / 2])
    return float(low), float(high)

    

def plot_confusion(pipe: Pipeline, X, y, threshold: float = 0.5, title: str = ""):
    proba = pipe.predict_proba(X)[:, 1]
    pred = (proba >= threshold).astype(int)
    fig, ax = plt.subplots(figsize=(4, 4))
    ConfusionMatrixDisplay.from_predictions(
        y, pred, display_labels=["Died", "Survived"], cmap="Blues", ax=ax
    )
    ax.set_title(title or f"Confusion matrix (threshold={threshold})")
    return fig


def plot_roc_curves(pipes: dict, X, y):
    fig, ax = plt.subplots(figsize=(6, 5))
    for name, pipe in pipes.items():
        proba = pipe.predict_proba(X)[:, 1]
        fpr, tpr, _ = roc_curve(y, proba)
        ax.plot(fpr, tpr, label=f"{name} (AUC={roc_auc_score(y, proba):.3f})")
    ax.plot([0, 1], [0, 1], "k--", label="Chance")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("ROC curves (holdout)")
    ax.legend(loc="lower right", fontsize=8)
    return fig


def save_pipeline(pipe: Pipeline, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, path)