"""Automated checks for the saved artifacts, explain.py and the app's input rules.

Run from the project folder:   python -m pytest -q

The quick tests need only the files in this repository. The tests marked "needs test data" recompute
results on the held-out test set; they run when data/processed/test.csv exists (the notebook writes it
in Section 19) or when the HOTEL_TEST_CSV environment variable points to that file, and are skipped otherwise.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score, precision_score,
                             recall_score, roc_auc_score)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import explain as ex  # noqa: E402

EXP = ROOT / "experiments"
TEST_CSV = Path(os.environ.get("HOTEL_TEST_CSV", ROOT / "data" / "processed" / "test.csv"))
needs_data = pytest.mark.skipif(not TEST_CSV.exists(), reason=f"needs test data ({TEST_CSV})")


@pytest.fixture(scope="module")
def ctx():
    return ex.load_context()


@pytest.fixture(scope="module")
def typical(ctx):
    """Same 'Typical booking' as the app: most common category, median number."""
    meta, cfg = ctx["meta"], ctx["cfg"]
    ints = set(cfg["int_features"])
    return {c: (cfg["modes"][c] if c in meta["categorical_features"]
                else int(meta["numeric_ranges"][c]["median"]) if c in ints
                else float(meta["numeric_ranges"][c]["median"])) for c in meta["features"]}


# ---------- saved results agree with each other ----------

def test_metadata_matches_final_test_metrics(ctx):
    csv = pd.read_csv(EXP / "final_test_metrics.csv").set_index("model")
    meta = ctx["meta"]
    for name, key in [(meta["final_model"], "test_metrics"), (meta["baseline_model"], "baseline_test_metrics")]:
        for metric, value in meta[key].items():
            assert csv.loc[name, metric] == pytest.approx(value), f"{name} {metric}"
    assert meta["threshold"] == pytest.approx(meta["test_metrics"]["threshold"])


def test_selected_model_has_best_cv_score(ctx):
    cv = pd.read_csv(EXP / "model_comparison_cv.csv").set_index("model")
    assert cv["cv_roc_auc"].idxmax() == ctx["meta"]["final_model"]
    assert cv.loc[ctx["meta"]["final_model"], "cv_roc_auc"] == pytest.approx(ctx["meta"]["cv_roc_auc"])


def test_saved_lime_settings_match_notebook(ctx):
    cfg = ctx["cfg"]
    assert float(cfg["lime_radius"]) == 1.0
    assert int(cfg["lime_n_samples"]) == 5000
    assert len(cfg["shap_background"]) == 100


def test_explanation_summary_matches_evaluation_rows():
    ev = pd.read_csv(EXP / "explanation_evaluation.csv")
    summary = pd.read_csv(EXP / "explanation_summary.csv", index_col=[0, 1])
    for label, rows in [("50 observations", ev), ("first 30 observations", ev.head(30))]:
        for col in ["lime_r2", "lime_gap", "shap_abs_error", "top3_agreement", "directional_agreement"]:
            for stat in ("mean", "median", "min", "max"):
                assert summary.loc[(label, col), stat] == pytest.approx(rows[col].agg(stat), abs=1e-13)
    assert len(ev) == 50


# ---------- explain.py ----------

def test_shap_values_add_up_to_model_output(ctx, typical):
    res = ex.explain_shap(ctx, ex.to_frame(ctx, typical))
    assert res["abs_error"] < 1e-6


def test_lime_is_reproducible_with_same_seed(ctx, typical):
    x = ex.to_frame(ctx, typical).iloc[0]
    a, b = ex.explain_lime(ctx, x, seed=7), ex.explain_lime(ctx, x, seed=7)
    pd.testing.assert_series_equal(a["coef"], b["coef"])
    assert a["r2"] == b["r2"]
    assert 0.0 <= a["r2"] <= 1.0
    assert a["radius"] == float(ctx["cfg"]["lime_radius"])
    assert a["coef"][a["fixed"]].isna().all()


def test_lime_and_shap_explain_the_same_output(ctx, typical):
    row = ex.to_frame(ctx, typical)
    lime = ex.explain_lime(ctx, row.iloc[0])
    shap_res = ex.explain_shap(ctx, row)
    assert lime["black_box_pred"] == pytest.approx(shap_res["output"])


def test_class_conflict(ctx):
    t = ctx["meta"]["threshold"]
    logit = lambda p: np.log(p / (1 - p))  # noqa: E731
    above, below = {"local_pred": logit(t + 0.1)}, {"local_pred": logit(t - 0.1)}
    assert ex.class_conflict(ctx, above, t - 0.1)
    assert ex.class_conflict(ctx, below, t + 0.1)
    assert not ex.class_conflict(ctx, above, t + 0.2)
    assert not ex.class_conflict(ctx, below, t - 0.2)


# ---------- input checks used by the app ----------

def errors_for(ctx, typical, **changes):
    return ex.validate(ctx, dict(typical, **changes))[0]


def test_typical_booking_is_valid(ctx, typical):
    assert errors_for(ctx, typical) == []


@pytest.mark.parametrize("changes", [
    {"adults": 0, "children": 0, "babies": 0},                          # nobody staying
    {"arrival_date_month": "February", "arrival_date_day_of_month": 30},
    {"arrival_date_month": "April", "arrival_date_day_of_month": 31},
    {"stays_in_weekend_nights": 5, "stays_in_week_nights": 0},           # 5 weekend nights need week nights
    {"stays_in_weekend_nights": 3, "stays_in_week_nights": 4},
    {"stays_in_weekend_nights": 0, "stays_in_week_nights": 6},
    {"stays_in_weekend_nights": 1, "stays_in_week_nights": 6},
    {"lead_time": 2, "days_in_waiting_list": 10},                        # waited longer than booked ahead
])
def test_impossible_bookings_are_rejected(ctx, typical, changes):
    assert len(errors_for(ctx, typical, **changes)) == 1


@pytest.mark.parametrize("changes", [
    {"stays_in_weekend_nights": 2, "stays_in_week_nights": 0},           # a weekend break
    {"stays_in_weekend_nights": 4, "stays_in_week_nights": 5},           # two weekends and the week between
    {"stays_in_weekend_nights": 6, "stays_in_week_nights": 10},
    {"stays_in_weekend_nights": 0, "stays_in_week_nights": 5},
    {"lead_time": 10, "days_in_waiting_list": 10},
    {"arrival_date_month": "February", "arrival_date_day_of_month": 29},
])
def test_possible_bookings_are_accepted(ctx, typical, changes):
    assert errors_for(ctx, typical, **changes) == []


# ---------- recompute on the held-out test set ----------

@pytest.fixture(scope="module")
def test_data(ctx):
    df = pd.read_csv(TEST_CSV, keep_default_na=False)
    meta = ctx["meta"]
    df[meta["categorical_features"]] = df[meta["categorical_features"]].astype(object)
    return df[meta["features"]], df[meta["target"]]


@needs_data
def test_test_set_metrics_reproduce(ctx, test_data):
    X, y = test_data
    meta = ctx["meta"]
    assert len(X) == meta["test_rows"]
    p = ctx["pipe"].predict_proba(X)[:, 1]
    pred = (p >= meta["threshold"]).astype(int)
    got = {"roc_auc": roc_auc_score(y, p), "pr_auc": average_precision_score(y, p),
           "precision": precision_score(y, pred), "recall": recall_score(y, pred),
           "f1": f1_score(y, pred), "accuracy": accuracy_score(y, pred)}
    for k, v in got.items():
        assert v == pytest.approx(meta["test_metrics"][k], abs=1e-9), k


@needs_data
def test_explanation_evaluation_reproduces(ctx, test_data):
    """Re-run LIME and SHAP through explain.py on the first 30 evaluation rows (the app's code path)."""
    X, _ = test_data
    ev = pd.read_csv(EXP / "explanation_evaluation.csv").head(30)
    conflicts = 0
    for _, r in ev.iterrows():
        row = X.iloc[[int(r.test_row)]]
        lime = ex.explain_lime(ctx, row.iloc[0], seed=42)
        shap_res = ex.explain_shap(ctx, row)
        agree = ex.agreement(ctx, lime["coef"], shap_res["values"])
        p = float(ex.predict_proba(ctx, row)[1])
        assert p == pytest.approx(r.proba)
        assert lime["r2"] == pytest.approx(r.lime_r2)
        assert agree["top_k"] == pytest.approx(r.top3_agreement)
        assert ", ".join(ex.top_k(lime["coef"])) == r.lime_top3
        assert ", ".join(ex.top_k(shap_res["values"])) == r.shap_top3
        conflicts += ex.class_conflict(ctx, lime, p)
    assert conflicts == 3      # the cases the app now warns about


@needs_data
def test_conflict_warning_and_seed_in_form(ctx, test_data):
    """A good local fit can still put LIME on the opposite side of 50%."""
    from streamlit.testing.v1 import AppTest

    X, _ = test_data
    booking = X.iloc[2202]
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    for name, value in booking.items():
        key = "in_" + name
        if name in ctx["meta"]["categorical_features"] or name == "is_repeated_guest":
            app.selectbox(key=key).set_value(value)
        else:
            app.number_input(key=key).set_value(value)
    next(b for b in app.button if b.label == "Predict").click().run()
    assert not app.exception and not app.error
    assert any("65.04%" in w.value and "17.78%" in w.value for w in app.warning)
    assert any("Predicted class: Cancelled" in item.value for item in app.markdown)
    before = {m.label: m.value for m in app.metric}
    app.number_input(key="lime_seed").set_value(7).run()
    assert not app.exception and not app.error
    after = {m.label: m.value for m in app.metric}
    assert before["Chance of cancellation"] == after["Chance of cancellation"] == "65.04%"
    assert before["Surrogate prediction"] != after["Surrogate prediction"]
