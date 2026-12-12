Titanic Survival Intelligence

An explainable, interactive machine learning system on the Kaggle Titanic dataset.

Live demo

Pipeline: EDA, leakage-safe preprocessing, feature engineering, 6-model comparison, Optuna tuning, holdout evaluation with bootstrap confidence intervals, SHAP explanations, Streamlit app and 44 pytest tests.

Results (holdout, 179 passengers)

Model	Accuracy	F1	ROC-AUC	AUC 95% CI
Dummy (baseline)	0.615	0.000	0.500	[0.500, 0.500]
Logistic Regression	0.832	0.766	0.871	[0.806, 0.930]
KNN	0.788	0.683	0.844	[0.774, 0.903]
Decision Tree	0.832	0.779	0.851	[0.782, 0.913]
Random Forest	0.799	0.719	0.853	[0.786, 0.915]
SVM	0.810	0.730	0.853	[0.787, 0.915]
XGBoost (final)	0.799	0.719	0.852	[0.791, 0.908]

XGBoost was chosen from cross-validation before the holdout was opened. The confidence intervals of the real models overlap heavily, so their differences are within noise.

Explainability

SHAP (TreeExplainer) shows that title, sex, fare, family size and age drive the predictions most. These describe model behavior, not causal effects.

Run

pip install -r requirements-dev.txt
streamlit run app/streamlit_app.py
pytest

Limitations

Educational project on 891 passengers from 1912. Not for real-world decisions. The holdout is small, so estimates are noisy.

Author

Hani Hosseini - GitHub