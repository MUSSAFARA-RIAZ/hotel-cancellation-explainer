"""LIME and SHAP for the hotel cancellation model.

This is the same logic as the notebook (notebooks/01_step1_model_development.ipynb, sections 11-16):
  * SHAP: TreeSHAP with background data (lecture 20)
  * LIME: zone-based local linear surrogate fitted with ordinary least squares (lecture 19)
Both explain the same output: the log-odds of cancellation.
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.linear_model import LinearRegression

ROOT = Path(__file__).parent
TOP_K = 3


def load_context():
    """Load the saved model and explainer artifacts. Nothing is trained here."""
    meta = json.loads((ROOT / "artifacts" / "metadata.json").read_text())
    pipe = joblib.load(ROOT / "artifacts" / "model_pipeline.joblib")
    cfg = joblib.load(ROOT / "artifacts" / "explainer_config.joblib")
    pre, model = pipe.named_steps["pre"], pipe.named_steps["model"]
    shap_explainer = shap.TreeExplainer(model, data=cfg["shap_background"])
    return {"meta": meta, "pipe": pipe, "cfg": cfg, "pre": pre, "model": model,
            "shap_explainer": shap_explainer}


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def to_frame(ctx, record):
    """One booking (dict) -> one-row DataFrame in the training column order and dtypes."""
    meta = ctx["meta"]
    df = pd.DataFrame([record])[meta["features"]]
    df[meta["categorical_features"]] = df[meta["categorical_features"]].astype(object)
    return df


def model_output(ctx, df):
    """Model output on the explained scale (log-odds for LightGBM)."""
    p = ctx["pipe"].predict_proba(df[ctx["meta"]["features"]])[:, 1]
    if ctx["cfg"]["scale"] == "probability":
        return p
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return np.log(p / (1 - p))


def predict_proba(ctx, df):
    """Probabilities [P(not cancelled), P(cancelled)] for the first row."""
    return ctx["pipe"].predict_proba(df[ctx["meta"]["features"]])[0]


DAYS_IN_MONTH = {"January": 31, "February": 29, "March": 31, "April": 30, "May": 31,
                 "June": 30, "July": 31, "August": 31, "September": 30, "October": 31,
                 "November": 30, "December": 31}


def fidelity_band(r2):
    """Chapter 19 §2.6 guidelines for the surrogate, never classifier confidence."""
    if not np.isfinite(r2):
        return "undefined"
    if r2 > .9:
        return "excellent"
    if r2 > .7:
        return "good"
    if r2 > .5:
        return "moderate"
    return "poor"


def weekend_bounds(total):
    """Possible weekend-night counts for a continuous stay of this length."""
    weeks, extra = divmod(total, 7)
    return 2 * weeks + np.maximum(0, extra - 5), 2 * weeks + np.minimum(2, extra)


def violations(b):
    """Hard constraints for one booking or a batch. February can have a leap day."""
    month = b["arrival_date_month"]
    last = month.map(DAYS_IN_MONTH) if isinstance(month, pd.Series) else DAYS_IN_MONTH[month]
    weekend = b["stays_in_weekend_nights"]
    low, high = weekend_bounds(weekend + b["stays_in_week_nights"])
    # Every full week has two weekend nights. A partial week can have at most two.
    return {
        "guests": b["adults"] + b["children"] + b["babies"] < 1,
        "date": (b["arrival_date_day_of_month"] < 1) | (b["arrival_date_day_of_month"] > last),
        "nights": (weekend < low) | (weekend > high),
        "wait": b["days_in_waiting_list"] > b["lead_time"],
    }


def validate(ctx, b):
    """Return (errors, warnings). Errors block the prediction."""
    errors, warns = [], []
    invalid = violations(b)
    if invalid["guests"]:
        errors.append("Guests — Add at least one guest (adult, child or baby).")
    if invalid["date"]:
        month = b["arrival_date_month"]
        errors.append(f"Stay — Choose day 1 to {DAYS_IN_MONTH[month]} for {month}."
                      + (" Day 29 applies only in leap years." if month == "February" else ""))
    if invalid["nights"]:
        total = b["stays_in_weekend_nights"] + b["stays_in_week_nights"]
        low, high = weekend_bounds(total)
        needed = str(low) if low == high else f"{low} to {high}"
        errors.append(f"Stay — A continuous stay of {total} nights needs {needed} weekend "
                      "night(s). Adjust the weekend and week night counts.")
    if invalid["wait"]:
        errors.append("Booking & price — Waiting time is part of the time between booking "
                      "and arrival. Reduce the waiting days or increase the days booked ahead.")
    if b["stays_in_weekend_nights"] + b["stays_in_week_nights"] == 0:
        warns.append("The stay has 0 nights. This is rare in the training data, so the prediction is less reliable.")
    if b["babies"] > b["adults"]:
        warns.append("More babies than adults is unusual.")
    if b["is_repeated_guest"] == 0 and b["previous_bookings_not_canceled"] > 0:
        warns.append("Past bookings are listed, but the guest is marked as new. Check whether the guest has stayed here before.")
    for partner, c, pairs in ctx["cfg"]["valid_pairs"]:
        if (b[partner], b[c]) not in pairs:
            warns.append(f"The training data has no example of {c.replace('_', ' ')} {b[c]} "
                         f"with {partner.replace('_', ' ')} {b[partner]}. Check this combination. "
                         "The estimate may be less reliable.")
    return errors, warns


def sample_zone(x, cfg, r, n, seed):
    """Uniform numeric zone (Ch. 19). Draw uniformly within one categorical step."""
    rng = np.random.default_rng(seed)
    sd, lo, hi = cfg["feat_sd"], cfg["feat_min"], cfg["feat_max"]
    if r <= 0 or n <= 0 or any(violations(x).values()):
        raise ValueError("Check the booking, sample size and radius before explaining.")
    parts = []
    remaining = n
    for _ in range(100):  # bounded retries, never silently use invalid rows
        size = max(remaining, 256)
        data = {}
        for c in sd.index:
            # A held-out observation can exceed the training range. Keep its
            # own value inside the zone without extending farther beyond it.
            left = max(min(lo[c], x[c]), x[c] - r * sd[c])
            right = min(max(hi[c], x[c]), x[c] + r * sd[c])
            if c in cfg["int_features"]:
                # Sample only feasible integers. A narrow interval can fix the field.
                data[c] = rng.integers(int(np.ceil(left)), int(np.floor(right)) + 1, size)
            else:
                data[c] = rng.uniform(left, right, size)
        # A single categorical step keeps nominal changes local. Pick a field
        # uniformly and draw uniformly from its observed values, including x's
        # value when present. Resample invalid combinations below.
        fields = cfg["categories"]
        selected = rng.choice(list(fields), size)
        for c, values in fields.items():
            data[c] = np.full(size, x[c], dtype=object)
            mask = selected == c
            data[c][mask] = rng.choice(values, mask.sum())
        z = pd.DataFrame(data)
        valid = ~np.logical_or.reduce(list(violations(z).values()))
        for a, b, pairs in cfg["valid_pairs"]:
            # Do not introduce an unseen pair. If a user supplied one,
            # it can remain unchanged and is flagged in the app.
            unchanged = (z[a] == x[a]) & (z[b] == x[b])
            valid &= unchanged.to_numpy() | pd.MultiIndex.from_frame(z[[a, b]]).isin(pairs)
        accepted = z.loc[valid].head(remaining)
        parts.append(accepted)
        remaining -= len(accepted)
        if not remaining:
            return pd.concat(parts, ignore_index=True)
    raise ValueError("Insufficient valid nearby bookings. Check dates and stay length.")


def local_fit(x, cfg, output, seed=42, r=None, n=None):
    r = float(cfg["lime_radius"]) if r is None else r
    n = int(cfg["lime_n_samples"]) if n is None else n
    z = sample_zone(x, cfg, r, n, seed)
    sd = cfg["feat_sd"]
    cats = list(cfg["categories"])
    design = (z[sd.index] - x[sd.index].astype(float)) / sd
    for c in cats:
        design[c] = (z[c] == x[c]).astype(float)
    # A constant column has no estimable slope, even if the model uses it globally.
    varying = design.nunique() > 1
    fixed = list(design.columns[~varying])
    design = design.loc[:, varying]
    at_x = pd.DataFrame([{c: float(c in cats) for c in design}])
    y = output(z)
    model = LinearRegression().fit(design, y)
    coef = pd.Series(model.coef_, index=design.columns).reindex(z.columns)
    r2 = float(model.score(design, y)) if np.ptp(y) > 0 else np.nan
    return {"coef": coef, "r2": r2, "fixed": fixed,
            "local_pred": float(model.predict(at_x)[0]),
            "black_box_pred": float(output(x.to_frame().T)[0]),
            "radius": r, "n_samples": n, "seed": seed}


def lime_proba(ctx, lime_res):
    """Probability of cancellation implied by the LIME surrogate's prediction at x."""
    v = lime_res["local_pred"]
    return float(v) if ctx["cfg"]["scale"] == "probability" else float(sigmoid(v))


def class_conflict(ctx, lime_res, p_model):
    """True when the LIME surrogate and the model fall on different sides of the decision threshold."""
    t = ctx["meta"]["threshold"]
    return (lime_proba(ctx, lime_res) >= t) != (p_model >= t)


def top_k(scores, k=3):
    return list(scores.dropna().abs().sort_values(ascending=False).index[:k])


def explain_lime(ctx, x, seed=42, r=None, n=None):
    return local_fit(x, ctx["cfg"], lambda df: model_output(ctx, df), seed, r, n)


def explain_shap(ctx, df_row):
    """Lecture 20: TreeSHAP with background data. Returns values, baseline and reconstruction check."""
    FEATURES = ctx["meta"]["features"]
    sv = ctx["shap_explainer"](ctx["pre"].transform(df_row[FEATURES]))
    sv.feature_names = FEATURES
    sv.data = df_row[FEATURES].to_numpy(dtype=object)          # show original values in plots
    values = pd.Series(sv.values[0], index=FEATURES)
    base = float(sv.base_values[0])
    output = float(model_output(ctx, df_row)[0])
    recon = base + float(values.sum())
    return {"values": values, "base": base, "output": output, "recon": recon,
            "abs_error": abs(recon - output), "explanation": sv[0]}


def agreement(ctx, lime_coef, shap_values, k=TOP_K):
    """Top-k agreement = shared features in both top-k lists / k.
    Directional agreement only for shared categorical features, where the LIME coefficient and the
    SHAP value both mean 'effect of having this booking's category'. Otherwise None (N/A)."""
    CAT = ctx["meta"]["categorical_features"]
    shared = [f for f in top_k(lime_coef, k) if f in top_k(shap_values, k)]
    comparable = [f for f in shared if f in CAT]
    same = [np.sign(lime_coef[f]) == np.sign(shap_values[f]) for f in comparable]
    directional = float(np.mean(same)) if comparable else None
    return {"top_k": len(shared) / k, "n_shared": len(shared), "shared": shared,
            "directional": directional, "comparable": comparable}
