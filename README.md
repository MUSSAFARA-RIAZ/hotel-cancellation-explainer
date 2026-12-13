# Hotel Booking Cancellation: Explainable ML App

Predicts whether a hotel booking will be cancelled and explains each prediction with **LIME** and **SHAP**.
Dataset: Hotel Booking Demand (Kaggle, 119,390 raw rows, 87,223 after cleaning). Target: `is_canceled`.

**Deployed app:** https://hotel-cancellation-explainer-bfghwbxnxbipxtb7ewndzt.streamlit.app/

## Repository structure
```
app.py                 Streamlit app (loads saved artifacts, never retrains)
explain.py             LIME (zone-based) and SHAP (TreeSHAP) functions and the booking input checks used by the app
tests/test_explain.py  model metrics, input checks and explanation tests
test_explanations.py   zone, threshold, form and explanation checks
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
| `violations()` | The form and simulator share the same checks for dates, guests, waiting time and continuous stays. |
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
| `# step 1: input` | The booking form and the **Predict** button |
| `# compute` | Where the app calls `explain.py`: prediction, LIME, SHAP, the comparison and the LIME/model conflict check |
| `# result card` | The headline result and the main reasons |
| `# detail tabs` | The Summary, SHAP, LIME and Compare methods tabs |

### Quick lookup

- **The decision threshold** (when a booking counts as "cancel"): fixed at 50% in notebook section 8, saved in
  `artifacts/metadata.json`, used in `app.py` under `# compute`.
- **The LIME settings** (zone radius, number of samples): described in notebook sections 13–14, saved in
  `artifacts/explainer_config.joblib`, read in `explain_lime()`.
- **Experiment results as tables:** `experiments/`. For example, `final_test_metrics.csv` holds the test scores
  and `explanation_evaluation.csv` holds the LIME vs. SHAP results on 50 test bookings.
- **Notebook figures:** `reports/figures/`.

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
python -m pip install pytest==9.2.0
python -m pytest -q
```

The tests check that the saved results agree with each other (metadata, experiment tables, chosen LIME settings),
that SHAP values add up to the model output, that LIME is reproducible for a fixed seed, and that the input checks
reject impossible bookings. Three further tests cover test-set scores, the LIME/SHAP comparison and the warning shown in the form.
They need `data/processed/test.csv`, which the notebook writes (Section 19), and are skipped without it.
You can also point to the file with the `HOTEL_TEST_CSV` environment variable.

## Re-run the notebook (optional)

Run `notebooks/01_step1_model_development.ipynb` only if you want to reproduce the experiments: data cleaning,
model training and tuning, test results, figures and the explanation evaluation. Running it retrains every
model, which takes a while, and overwrites the saved results.

You need the dataset first. Download [hotel_bookings.csv from Kaggle](https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand). The file is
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
   pip install xgboost==3.4.1 jupyter
   ```

2. Put `hotel_bookings.csv` inside the `notebooks/` folder, next to the notebook.
3. Start Jupyter with `jupyter notebook`, open the notebook and run all cells.
4. The notebook saves its results relative to its own folder, so they appear in `notebooks/artifacts/`,
   `notebooks/experiments/` and `notebooks/reports/`. Copy those three folders over the ones in the project
   folder if you want the app to use the new model. For the full tests, also copy the generated
   `notebooks/data/processed/` folder to `data/processed/` at the project root.

If you retrain with different library versions, update `requirements.txt` to match, otherwise the app may not be
able to load the new model.

## Deploy on Streamlit Community Cloud
1. Push this folder to a public GitHub repository.
2. At share.streamlit.io choose **Create app**, select the repo, branch and `app.py`.
3. Under **Advanced settings** select **Python 3.13** (the version the artifacts were created with).
4. Click **Deploy**. Streamlit gives the app its own web address.

## Model and results

We tried 12 parameter settings per model with three stratified folds on the training set.
We kept each observed category as a separate value. LightGBM had the best mean cross-validation
ROC-AUC (0.8904), so it was selected before test evaluation. Each classifier predicts cancellation
at or above 50%. The decision uses the unrounded probability.

| Model | Test ROC-AUC | Average precision | F1 | Accuracy |
|---|---:|---:|---:|---:|
| Logistic regression | 0.8351 | 0.6713 | 0.5479 | 79.19% |
| Random forest | 0.8920 | 0.7690 | 0.6735 | 83.56% |
| XGBoost | 0.8967 | 0.7749 | 0.6751 | 83.55% |
| **LightGBM** | **0.8988** | **0.7783** | **0.6823** | **83.80%** |

The CSV column `pr_auc` stores average precision. At the 50% cutoff LightGBM detected
3,034 of 4,801 cancellations and flagged 1,059 stays incorrectly. Logistic regression detected
2,200 cancellations and flagged 1,030 stays incorrectly. The gain of 834 detected cancellations
for 29 more false alarms supports the more complex model for this use case. Logistic regression
remains easier to inspect directly.

## Explanations

Both explanations use the model’s cancellation log-odds. The app converts the output to
probabilities for users. The local surrogate never decides the class.

- **LIME** uses the [Chapter 19](https://sajjadhaider.iba.edu.pk/ml/IML%20Ch19%20-%20Explainable%20Machine%20Learning.html)
  worked example’s fixed radius of one training standard deviation. It fits a linear regression
  on 5,000 equally weighted samples. Numeric draws are uniform within feasible bounds.
  Integer fields stay integral. Fixed fields have no estimated coefficient. The app warns
  when local R² is below 0.70 or undefined.
- **TreeSHAP** uses 100 training bookings as background, following the method in
  [Chapter 20](https://sajjadhaider.iba.edu.pk/ml/IML_Ch20_-_SHAP_and_Counterfactual_Explanations.html).
  The baseline plus all feature contributions reconstructs the log-odds.

### Hotel-specific choices

For each simulated booking we select one categorical field uniformly and draw uniformly from
its observed values. It may stay the same. Limiting each draw to one such field keeps changes
local. This is a project choice for unordered categories. Uniform sampling can give rare options
more weight than they have in the data. Numerical checks cover dates, guest counts, night counts
and waiting times. We also prevent new combinations of hotel and room type or sales segment and
channel that were absent from training. If the original booking contains an unfamiliar pairing,
the app warns the user and that pairing may stay unchanged.

### Test results

The required 30 are the first 30 of 50 randomly selected test bookings. The notebook reports both groups.

| Sample | Mean local R² | Below 0.70 | Mean top-three overlap | Mean absolute SHAP error in log-odds |
|---|---:|---:|---:|---:|
| Required 30 | 0.8305 | 3 | 22.22% | 2.91 × 10⁻⁸ |
| All 50 | 0.8267 | 5 | 20.00% | 2.73 × 10⁻⁸ |

For the required 30, the signs agreed in 15 of the 16 cases with shared categorical features.
The other 14 had no comparable categorical feature in both top-three lists. A numeric LIME
coefficient describes a local slope. A SHAP value describes a contribution relative to a baseline.
The two rankings can differ even when the local fit is good. In three of the first 30 cases
(test rows 2202, 13783 and 7772), the two estimates were on opposite sides of 50%. The app
warns about this independently of the local fit and always takes its class from LightGBM.

### What changed from the preceding model

The [previous version](https://github.com/MUSSAFARA-RIAZ/hotel-cancellation-explainer/tree/df784aaccac50b004cfb1f766d99ca8a5fa0bcd5)
grouped rare categories and used a 33.04% cutoff for LightGBM. Its F1 was 0.7041.
At the fixed 50% cutoff used for the current comparison, the new model produces fewer false
alarms (1,059 versus 2,018) but also catches fewer cancellations (3,034 versus 3,705).
The new notebook fixes the LIME settings independently of the held-out test set.

## Limitations
Explanations describe the model, not causes. LIME is random and approximate. SHAP depends on the background data.
The data covers two Portuguese hotels (2015-2017). Training and test indices are disjoint.
After feature selection, 717 of the 17,445 test records match a training record on all 23 inputs.
Different bookings may share those inputs. The scores describe the original random split.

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
