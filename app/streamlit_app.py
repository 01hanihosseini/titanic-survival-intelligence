"""Titanic Survival Intelligence - Streamlit dashboard (Phase 08)."""
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from src.explain import compute_shap, plot_waterfall
from src.inference import TITLES, build_passenger_frame, title_sex_warning

warnings.filterwarnings("ignore", category=FutureWarning)

MODEL_PATH = ROOT / "models" / "final_pipeline.joblib"
REPORTS = ROOT / "reports"
THRESHOLD = 0.5
PORTS = {"S": "Southampton", "C": "Cherbourg", "Q": "Queenstown"}


@st.cache_resource(show_spinner=False)
def load_pipeline():
    return joblib.load(MODEL_PATH)


def show_image(name: str, caption: str) -> None:
    path = REPORTS / name
    if path.exists():
        st.image(str(path), caption=caption)
    else:
        st.warning(f"Missing file: reports/{name}")


def predict_tab(pipe) -> None:
    st.subheader("Describe a passenger")
    with st.form("passenger"):
        c1, c2, c3 = st.columns(3)
        with c1:
            pclass = st.selectbox("Ticket class", [1, 2, 3], index=2)
            sex = st.radio("Sex", ["female", "male"], horizontal=True)
            title = st.selectbox("Title", list(TITLES))
        with c2:
            age_unknown = st.checkbox("Age unknown")
            age = st.number_input("Age (ignored if unknown)", min_value=0.5,
                                  max_value=80.0, value=30.0, step=1.0)
            fare = st.number_input("Fare (pounds)", min_value=0.0,
                                   max_value=520.0, value=15.0, step=1.0)
        with c3:
            embarked = st.selectbox("Port of embarkation", list(PORTS),
                                    format_func=lambda p: f"{p} - {PORTS[p]}")
            sibsp = st.number_input("Siblings / spouses aboard", min_value=0,
                                    max_value=8, value=0, step=1)
            parch = st.number_input("Parents / children aboard", min_value=0,
                                    max_value=6, value=0, step=1)
            has_cabin = st.checkbox("Cabin recorded")
        submitted = st.form_submit_button("Predict")

    if not submitted:
        st.info("Fill in the form and press Predict.")
        return

    warning = title_sex_warning(sex, title)
    if warning:
        st.warning(warning + " The model may behave unpredictably.")

    X = build_passenger_frame(
        pclass, sex, title, None if age_unknown else age,
        sibsp, parch, fare, embarked, has_cabin,
    )
    proba = float(pipe.predict_proba(X)[0, 1])
    survived = proba >= THRESHOLD

    left, right = st.columns([1, 2])
    with left:
        st.metric("Survival probability", f"{proba:.1%}")
        st.progress(proba)
        message = f"Predicted: {'survived' if survived else 'did not survive'} (threshold {THRESHOLD})"
        (st.success if survived else st.error)(message)

    exp = compute_shap(pipe, X)
    with right:
        fig = plot_waterfall(exp, 0)
        st.pyplot(fig)
        plt.close(fig)

    baseline = 1 / (1 + np.exp(-float(exp.base_values[0])))
    st.caption(
        f"An average passenger has a baseline survival probability of {baseline:.0%}. "
        "SHAP values are in log-odds: positive values push towards survival, "
        "negative values push against it."
    )
    contrib = pd.DataFrame({
        "feature": exp.feature_names,
        "value": exp.data[0],
        "shap (log-odds)": exp.values[0],
    })
    order = contrib["shap (log-odds)"].abs().sort_values(ascending=False).index
    st.dataframe(contrib.loc[order].head(8).round(3), hide_index=True)


def performance_tab() -> None:
    st.subheader("Holdout evaluation")
    st.write(
        "The final model (XGBoost) was chosen from cross-validation before "
        "the holdout set was evaluated. The holdout has only 179 passengers, so "
        "differences between models are within the noise."
    )
    results = REPORTS / "holdout_results.csv"
    intervals = REPORTS / "holdout_confidence_intervals.csv"
    if results.exists():
        st.dataframe(pd.read_csv(results, index_col=0).round(3)
                     .sort_values("roc_auc", ascending=False))
    if intervals.exists():
        st.caption("95% bootstrap confidence intervals")
        st.dataframe(pd.read_csv(intervals, index_col=0))
    c1, c2 = st.columns(2)
    with c1:
        show_image("roc_curves_holdout.png", "ROC curves (holdout)")
    with c2:
        show_image("confusion_matrix_holdout.png", "Confusion matrix (final model)")


def global_tab() -> None:
    st.subheader("What drives the model?")
    st.write(
        "Mean absolute SHAP value per feature. The beeswarm plot shows direction: "
        "each dot is a passenger, red means a high feature value."
    )
    c1, c2 = st.columns(2)
    with c1:
        show_image("shap_bar.png", "Global feature importance")
    with c2:
        show_image("shap_beeswarm.png", "SHAP beeswarm")
    table = REPORTS / "shap_global_importance.csv"
    if table.exists():
        st.dataframe(pd.read_csv(table, index_col=0).head(15).round(3))


def about_tab() -> None:
    st.subheader("About")
    st.markdown(
        """
Titanic Survival Intelligence is an end-to-end machine learning project on the
Kaggle Titanic data: EDA, leakage-safe preprocessing and feature engineering,
six compared models, Optuna tuning, a one-time holdout evaluation and SHAP explanations.

Limitations
- Historical data (1912) with only 891 passengers; this is an educational model, not a tool for real decisions.
- Sex, title and ticket class are among the strongest drivers of the predictions, reflecting the historical evacuation priorities.
- SHAP describes what the model uses, not what caused survival; correlated features share credit.
- The holdout set is small, so metrics have wide confidence intervals.
        """
    )

def main() -> None:
    st.set_page_config(page_title="Titanic Survival Intelligence", layout="wide")
    st.title("Titanic Survival Intelligence")
    st.caption("An explainable machine learning system for Titanic survival prediction.")

    if not MODEL_PATH.exists():
        st.error("models/final_pipeline.joblib not found. Run notebook 06 first.")
        st.stop()
    pipe = load_pipeline()

    tab_predict, tab_perf, tab_global, tab_about = st.tabs(
        ["Predict", "Model performance", "Global explanations", "About"]
    )
    with tab_predict:
        predict_tab(pipe)
    with tab_perf:
        performance_tab()
    with tab_global:
        global_tab()
    with tab_about:
        about_tab()


main()