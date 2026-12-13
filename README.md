# Hotel Booking Cancellation: Explainable ML App

Predicts whether a hotel booking will be cancelled and explains each prediction with **LIME** and **SHAP**.
Dataset: Hotel Booking Demand (Kaggle, 119,390 raw rows, 87,223 after cleaning). Target: `is_canceled`.

**Deployed app:** https://hotel-cancellation-explainer-bfghwbxnxbipxtb7ewndzt.streamlit.app/

## Repository structure
```
app.py                 Streamlit app (loads saved artifacts, never retrains)
explain.py             LIME (zone-based) and SHAP (TreeSHAP) functions and the booking input checks used by the app
tests/                 test_explain.py: automated checks of the saved results, explain.py and the input checks
artifacts/             model_pipeline.joblib, baseline_logreg.joblib, metadata.json, explainer_config.joblib
experiments/           CSV records: tuning searches, model comparison, test metrics, explanation evaluation, LIME stability
notebooks/             01_step1_model_development.ipynb (EDA, models, tuning, evaluation, explanations, saves artifacts)
reports/figures/       figures produced by the notebook
requirements.txt       pinned packages needed to run the app
packages.txt           system package for LightGBM on Streamlit Cloud
```

## How the code fits together

The project has two halves. The **notebook** does all the heavy work once: it cleans the data, trains and
compares the models, and saves the winner to `artifacts/`. The **app** never trains anything. It loads those saved
files and uses them to predict and explain one booking at a time.

```
hotel_bookings.csv --> notebook --> artifacts/ --> explain.py --> app.py --> what you see in the browser
                          |
                          +--> experiments/ (CSV results) and reports/figures/ (plots)
```

If you want to read the code, this is the order I'd suggest.

### 1. Start with the notebook: where the model comes from

`notebooks/01_step1_model_development.ipynb` is numbered, so you can jump straight to a section:

| If you want to see... | Go to section |
|---|---|
| How the raw data was checked, and which columns were dropped to avoid leakage | 2. Data Audit (Leakage Check) |
| How rows were cleaned (119,390 down to 87,223) | 3. Data Cleaning |
| The train/test split | 4. Train / Test Split |
| Charts of the data | 5. Data Visualization |
| How numbers and categories are prepared for each model | 6. Preprocessing Pipelines |
| The search over model settings | 7. Hyperparameter Tuning |
| Why LightGBM won, and how the cancel threshold was picked | 8. Model Comparison |
| Final scores on the test set | 9. Final Evaluation |
| SHAP and LIME, explained and tested | 11 to 18 |
| What gets saved for the app | 19. Save Artifacts |

### 2. Then `explain.py`: the explanation logic

This file holds the functions behind both explanation methods. It has no user interface code, so it's the
best place to understand *how* an explanation is calculated.

| Function | What it does |
|---|---|
| `load_context()` | Loads the saved model and settings from `artifacts/`. Nothing is trained here. |
| `to_frame()` | Turns one booking into a table row in exactly the shape the model expects. |
| `model_output()` / `predict_proba()` | Asks the model for its score (log-odds) and for the cancel / stay probabilities. |
| `sample_zone()` | Creates fake bookings close to the real one, which is the first step of LIME. |
| `validate()` | Checks a booking typed into the app. Impossible bookings (no guests, 31 April, 5 weekend nights with no week nights, more days on the waiting list than days booked ahead) are rejected; unusual ones get a warning. |
| `is_valid()` | Throws away impossible fake bookings, such as zero guests or 31 February. |
| `explain_lime()` | The full LIME method: sample nearby bookings, ask the model about each, fit a straight-line model, and report how well it fits (local R²). |
| `explain_shap()` | The SHAP method: how much each detail pushed the score up or down from the average booking. It also checks that the pieces add back up to the model's score. |
| `top_k()` / `agreement()` | Compares the two methods: do they pick the same top 3 details, and do they push in the same direction? |
| `lime_proba()` / `class_conflict()` | Turns LIME's local prediction into a probability and flags bookings where LIME and the model fall on different sides of the decision threshold. |

### 3. Finally `app.py`: the screen you interact with

`app.py` runs from top to bottom every time you click something. Each part is marked with a short comment, so
you can search for it:

| Comment in the file | What that part does |
|---|---|
| `# labels and help` | Friendly names and help text for each input, and how the inputs are grouped into tabs |
| `# example bookings` | The three example buttons (typical, likely to cancel, likely to stay) |
| `validate()` | Checks the form before predicting (rules in `explain.validate()`). Errors stop the prediction; warnings only inform. |
| `# header + about` | Title and the "About the model" popover with the model scores (no sidebar) |
| `# header + input` | The booking form and the **Predict** button |
| `# compute` | Where the app calls `explain.py`: prediction, LIME, SHAP, the comparison and the LIME/model conflict check |
| `# result card` | The headline result and the main reasons |
| `# detail tabs` | The Summary, SHAP, LIME and Compare methods tabs |

### Quick lookup

- **The decision threshold** (when a booking counts as "cancel"): picked in notebook section 8, saved in
  `artifacts/metadata.json`, used in `app.py` under `# compute`.
- **The LIME settings** (zone radius, number of samples): tested in notebook section 14, saved in
  `artifacts/explainer_config.joblib`, read in `explain_lime()`.
- **Experiment results as tables:** `experiments/`. For example, `final_test_metrics.csv` holds the test scores
  and `explanation_evaluation.csv` holds the LIME vs. SHAP results on 50 test bookings.
- **Plots used in the report:** `reports/figures/`.

## Before you start

You need **Python 3.13**. The saved model was created with Python 3.13 and the exact library versions in
`requirements.txt`, so other versions may fail to load it. Check your version with:

```
python --version
```

You do **not** need to run the notebook to use the app. The notebook has already been run, and its results
(the trained model, experiment tables and figures) are saved in `artifacts/`, `experiments/` and `reports/`.
The app only reads those files.

## Run the app

1. Open a terminal in this project folder.

2. Create a virtual environment, so these packages don't mix with others on your computer:

   ```
   python -m venv .venv
   ```

3. Activate it.

   Windows (PowerShell):
   ```
   .venv\Scripts\Activate.ps1
   ```
   macOS / Linux:
   ```
   source .venv/bin/activate
   ```

4. Install the required packages:

   ```
   pip install -r requirements.txt
   ```

5. Start the app:

   ```
   streamlit run app.py
   ```

6. Your browser should open at http://localhost:8501. If it doesn't, open that address yourself.
   Press `Ctrl+C` in the terminal to stop the app.

Next time you only need steps 3 and 5.

## Run the tests

With the virtual environment active:

```
pip install pytest
python -m pytest -q
```

The tests check that the saved results agree with each other (metadata, experiment tables, chosen LIME settings),
that SHAP values add up to the model output, that LIME is reproducible for a fixed seed, and that the input checks
reject impossible bookings. Two further tests recompute the test-set scores and the LIME/SHAP comparison from
scratch; they need `data/processed/test.csv`, which the notebook writes (Section 19), and are skipped without it.
You can also point to the file with the `HOTEL_TEST_CSV` environment variable.

## Re-run the notebook (optional)

Run `notebooks/01_step1_model_development.ipynb` only if you want to reproduce the experiments: data cleaning,
model training and tuning, test results, figures and the explanation evaluation. Running it retrains every
model, which takes a while, and overwrites the saved results.

You need the dataset first. Download `hotel_bookings.csv` from Kaggle ("Hotel Booking Demand"). The file is
not in this repository.

**Option A: Google Colab (easiest)**

1. Upload the notebook to Colab and choose **Runtime > Run all**.
2. When the notebook asks, upload `hotel_bookings.csv`.
3. At the end it downloads `step1_outputs.zip`. Unzip it into this project folder so that it replaces
   `artifacts/`, `experiments/` and `reports/`. It also adds `data/processed/` with the train/test split.

**Option B: on your own computer**

1. With the virtual environment active, install the two extra packages the notebook needs
   (they are not in `requirements.txt` because the app doesn't use them):

   ```
   pip install xgboost jupyter
   ```

2. Put `hotel_bookings.csv` inside the `notebooks/` folder, next to the notebook.
3. Start Jupyter with `jupyter notebook`, open the notebook and run all cells.
4. The notebook saves its results relative to its own folder, so they appear in `notebooks/artifacts/`,
   `notebooks/experiments/` and `notebooks/reports/`. Copy those three folders over the ones in the project
   folder if you want the app to use the new model.

If you retrain with different library versions, update `requirements.txt` to match, otherwise the app may not be
able to load the new model.

## Deploy on Streamlit Community Cloud
1. Push this folder to a public GitHub repository.
2. At share.streamlit.io choose **Create app**, select the repo, branch and `app.py`.
3. Under **Advanced settings** select **Python 3.13** (the version the artifacts were created with).
4. Click **Deploy**. Streamlit gives the app its own web address.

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
- **LIME:** 5,000 uniform samples within **1.0 standard deviation** of the booking (whole numbers stay whole,
  impossible bookings are removed); each categorical detail switches to another category with probability 0.3.
  A linear model is fitted by least squares and its local R² reported (all samples equally weighted). The radius
  and switch rate were chosen in notebook Section 14 on 20 separate test bookings: keep settings with mean R² > 0.7,
  then pick the most stable across 5 seeds.
- **SHAP:** `TreeExplainer` with 100 training bookings as background; baseline + SHAP values reconstruct the output.
- On 50 held-out test bookings: mean LIME local R² 0.683 (0.682 on the first 30), mean top-3 agreement 0.227
  (0.244 on the first 30), directional agreement 1.0 where comparable, SHAP reconstruction error about 1e-8.
- In 4 of the first 30 bookings (6 of 50) LIME's local prediction falls on the other side of the decision threshold
  (33%) from the model's. The app shows a warning when this happens, and also when LIME's R² is below 0.7.
  LIME and SHAP often rank different features first because they answer different questions
  (local sensitivity vs. contribution relative to the baseline).

## Limitations
Explanations describe the model, not causes. LIME is random and approximate. SHAP depends on the background data.
The data covers two Portuguese hotels (2015-2017).

## Team contributions

| Member | Contribution |
|---|---|
| Mussafara Riaz | 50% |
| Arsalan Sami Khan | 50% |

Both members contributed equally. We didn't split the project into separate halves. We worked through each stage
together, so that each of us understands the whole pipeline and not just one part of it:

- **Data:** auditing the raw dataset, removing columns that would leak the answer, and cleaning the rows.
- **Modelling:** building the preprocessing pipelines, tuning and comparing the four models, choosing LightGBM and
  setting the decision threshold.
- **Explanations:** implementing zone-based LIME and TreeSHAP, choosing the LIME settings, and testing both
  methods on held-out bookings.
- **App:** designing the Streamlit interface, the input checks, and the way results and explanations are shown to
  a non-technical user.
- **Review:** each of us checked the other's code and results before they were added, and we wrote this report
  together.

