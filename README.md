# Hotel Booking Cancellation: Explainable ML App

Predicts whether a hotel booking will be cancelled and explains each prediction with **LIME** and **SHAP**.
Dataset: Hotel Booking Demand (Kaggle, 119,390 raw rows, 87,223 after cleaning). Target: `is_canceled`.

**Deployed app:** _add your Streamlit Community Cloud link here_

## Repository structure
```
app.py                 Streamlit app (loads saved artifacts, never retrains)
explain.py             LIME (zone-based, lecture 19) and SHAP (TreeSHAP, lecture 20) functions used by the app
artifacts/             model_pipeline.joblib, baseline_logreg.joblib, metadata.json, explainer_config.joblib
experiments/           CSV records: tuning searches, model comparison, test metrics, explanation evaluation, LIME stability
notebooks/             01_step1_model_development.ipynb (EDA, models, tuning, evaluation, explanations, saves artifacts)
reports/figures/       figures produced by the notebook
requirements.txt       pinned dependencies
packages.txt           system package for LightGBM on Streamlit Cloud
```

## Run locally
```
pip install -r requirements.txt
streamlit run app.py
```

## Reproduce the notebook
Download `hotel_bookings.csv` from Kaggle (Hotel Booking Demand), place it next to the notebook (or upload it when
the notebook asks in Colab), and run all cells. It rewrites `artifacts/` and `experiments/`.
The saved model only loads under the library versions pinned in `requirements.txt`; if you regenerate artifacts in
another environment, pin that environment's versions instead.

## Deploy on Streamlit Community Cloud
1. Push this folder to a public GitHub repository.
2. At share.streamlit.io choose **Create app**, select the repo, branch and `app.py`.
3. Under **Advanced settings** select **Python 3.13** (the version the artifacts were created with).
4. Deploy, then paste the link above.

## Model and results
Models: logistic regression (interpretable baseline), random forest, XGBoost, LightGBM; tuned with randomized search,
3-fold stratified CV (ROC-AUC). Selected: LightGBM.

| Model | Test ROC-AUC | Test PR-AUC | Test F1 |
|---|---|---|---|
| Logistic regression | 0.834 | 0.668 | 0.624 |
| Random forest | 0.891 | 0.767 | 0.698 |
| XGBoost | 0.896 | 0.776 | 0.703 |
| **LightGBM** | **0.897** | **0.776** | **0.704** |

## Explanations
- Both methods explain the **log-odds** of cancellation; probability = 1 / (1 + e^-log-odds).
- **LIME:** uniform samples within 0.5 standard deviations of the booking, a linear model fitted by least squares,
  local R² reported (all samples equally weighted).
- **SHAP:** `TreeExplainer` with 100 training bookings as background; baseline + SHAP values reconstruct the output.
- On 50 held-out test bookings: mean LIME local R² 0.875, mean top-3 agreement 0.17, SHAP reconstruction error about 1e-8.
  LIME and SHAP often rank different features first because they answer different questions
  (local sensitivity vs. contribution relative to the baseline).

## Limitations
Explanations describe the model, not causes. LIME is random and approximate. SHAP depends on the background data.
The data covers two Portuguese hotels (2015-2017).

## Team contributions
_Add names and contributions._

## AI-use declaration
_Add declaration._
