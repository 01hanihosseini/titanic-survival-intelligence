"""Model zoo and cross-validated cpmparsion (Phase 04)"""

import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from src.config import RANDOM_STATE
from src.features import build_feature_pipeline
from src.preprocessing import build_preprocessor

SCORING = ["accuracy", "precision", "recall", "f1", "roc_auc"]



def get_models() -> dict[str, BaseEstimator]:
    """Return the six candidate models(plus a majority-class baseline)."""
    return {
        "Dummy (majority)": DummyClassifier(strategy="most_frequent"),
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        "KNN": KNeighborsClassifier(n_neighbors=5),
        "Decision Tree": DecisionTreeClassifier(max_depth=5, random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, random_state=RANDOM_STATE, n_jobs=-1
        ),
        "SVM": SVC(probability=True, random_state=RANDOM_STATE),
        "XGBoost": XGBClassifier(
            n_estimators = 300, learning_rate=0.05, max_depth=3, 
            eval_metric = "logloss", random_state=RANDOM_STATE, 
        ),
    }

def get_preprocessors() -> dict:
    """Return factories so every model gets a fresh, unfitted preprocessor."""
    return {"baseline": build_preprocessor, "engineered":build_feature_pipeline}


def compare_models(X: pd.DataFrame, y: pd.Series, n_splits: int=5) -> pd.DataFrame:
    """Cross-validate every model with every preprocessing  variant
    All models share the same folds, so the comparison is fair . Preprocessing
    is refit inside each training fold, so there is no leakage"""

    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
    rows = []
    for prep_name, make_prep in get_preprocessors().items():
        for model_name , model in get_models().items():
            pipe= Pipeline([("prep", make_prep()),("model", model)])
            scores = cross_validate(pipe, X , y, cv=cv, scoring=SCORING, n_jobs=-1)
            row = {"preprocessing": prep_name, "model":model_name}
            for metric in SCORING:
                values = scores[f"test_{metric}"]
                row[f"{metric}_mean"] = values.mean()
                row[f"{metric}_std"] = values.std()
            rows.append(row)
    return pd.DataFrame(rows)