"""Hyperparameter optimisation with Potuna (Phase 05)."""
import json
from pathlib import Path

import optuna
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier
from src.config import RANDOM_STATE
from src.features import build_feature_pipeline


TUNABLE_MODELS = [
    "Logistic Regression", "KNN", "Decision Tree", "Random Forest", "SVM", "XGBoost",
]


def make_cv(n_splits: int=5, n_repeats:int=3) ->RepeatedStratifiedKFold:
    """Repeated the search  space of each model."""
    return RepeatedStratifiedKFold(
        n_splits=n_splits, n_repeats=n_splits, random_state=RANDOM_STATE
    )


def suggest_params(name: str, trial: optuna.Trial) -> dict:
    """Define the search space of each model."""
    if name == "Logistic Regression":
        return {"C": trial.suggest_float("C", 1e-3, 1e2, log=True)}
    if name == "KNN":
        return {
            "n_neighbors": trial.suggest_int("n_neighbors", 3, 31),
            "weights": trial.suggest_categorical("weights", ["uniform", "distance"]),
            "p": trial.suggest_int("p", 1, 2),
        }
    if name == "Decision Tree":
        return {
            "criterion": trial.suggest_categorical("criterion", ["gini", "entropy"]),
            "max_depth": trial.suggest_int("max_depth", 2, 10),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 20),
            "min_samples_split": trial.suggest_int("min_samples_split", 2, 20),
        }
    if name == "Random Forest":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 100, 500, step=50),
            "max_depth": trial.suggest_int("max_depth", 3, 12),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 10),
            "max_features": trial.suggest_categorical("max_features", ["sqrt", "log2"]),
        }
    if name == "SVM":
        return {
            "C": trial.suggest_float("C", 0.1, 100.0, log=True),
            "gamma": trial.suggest_float("gamma", 1e-3, 1.0, log=True),
        }
    if name == "XGBoost":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 100, 600, step=50),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "max_depth": trial.suggest_int("max_depth", 2, 6),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-2, 10.0, log=True),
        }
    raise ValueError(f"Unknown model: {name}")


def build_model(name: str, params: dict) -> BaseEstimator:
    """Create a model from a parameter dict (from a trial or a saved file)."""
    if name == "Logistic Regression":
        return LogisticRegression(max_iter=2000, random_state=RANDOM_STATE, **params)
    if name == "KNN":
        return KNeighborsClassifier(**params)
    if name == "Decision Tree":
        return DecisionTreeClassifier(random_state=RANDOM_STATE, **params)
    if name == "Random Forest":
        return RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1, **params)
    if name == "SVM":
        return SVC(probability=True, random_state=RANDOM_STATE, **params)
    if name == "XGBoost":
        return XGBClassifier(
            eval_metric="logloss", random_state=RANDOM_STATE, **params
        )
    raise ValueError(f"Unknown model: {name}")


def make_pipeline(model: BaseEstimator) -> Pipeline:
    """Full pipeline: feature engineering + preprocessing + model."""
    return Pipeline([("prep", build_feature_pipeline()), ("model", model)])


def cv_roc_auc(model: BaseEstimator, X: pd.DataFrame, y: pd.Series, cv) -> tuple:
    """Return (mean, std) of ROC-AUC. Preprocessing is refit in every fold."""
    scores = cross_val_score(make_pipeline(model), X, y, cv=cv, scoring="roc_auc")
    return scores.mean(), scores.std()


def tune_model(
    name: str, X: pd.DataFrame, y: pd.Series, n_trials: int = 30, cv=None
) -> optuna.Study:
    """Search the best hyperparameters of one model by mean CV ROC-AUC."""
    cv = cv or make_cv()

    def objective(trial: optuna.Trial) -> float:
        params = suggest_params(name, trial)
        return cv_roc_auc(build_model(name, params), X, y, cv)[0]

    study = optuna.create_study(
        direction="maximize", sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE)
    )
    study.optimize(objective, n_trials=n_trials)
    return study


def save_best_params(studies: dict, path: Path) -> None:
    """Save the best parameters and CV score of every model as JSON."""
    payload = {
        name: {"params": s.best_params, "cv_roc_auc": s.best_value}
        for name, s in studies.items()
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2))


def load_best_params(path: Path) -> dict:
    return json.loads(path.read_text())