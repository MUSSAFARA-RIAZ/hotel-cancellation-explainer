"""LIME and SHAP for the hotel cancellation model.

This is the same logic as the notebook (notebooks/01_step1_model_development.ipynb, sections 11-16):
  * SHAP: TreeSHAP with background data
  * LIME: zone-based local linear surrogate fitted with ordinary least squares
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


def validate(ctx, b):
    """Check one booking (dict) before predicting. Returns (errors, warnings); errors block the prediction.
    None of the error cases occurs in the cleaned training data."""
    dim = ctx["cfg"]["days_in_month"]
    errors, warns = [], []
    we, wk = b["stays_in_weekend_nights"], b["stays_in_week_nights"]
    if b["adults"] + b["children"] + b["babies"] < 1:
        errors.append("Add at least one guest (adults, children or babies).")
    if b["arrival_date_day_of_month"] > dim[b["arrival_date_month"]]:
        errors.append(f"{b['arrival_date_month']} has only {dim[b['arrival_date_month']]} days.")
    # A stay alternates 2 weekend nights (Sat, Sun) with 5 week nights, so it can hold at most
    # 2 weekend nights per started block of 5 week nights.
    max_we = 2 * (wk // 5 + 1)
    if we > max_we:
        errors.append(f"{we} weekend nights need more week nights in between: with {wk} week night(s) "
                      f"a stay can include at most {max_we} weekend nights.")
    if b["days_in_waiting_list"] > b["lead_time"]:
        errors.append(f"The booking cannot wait {b['days_in_waiting_list']} days on the waiting list if it was "
                      f"made only {b['lead_time']} days before arrival.")
    if we + wk == 0:
        warns.append("The stay has 0 nights. This is rare in the training data, so the prediction is less reliable.")
    if b["babies"] > b["adults"]:
        warns.append("More babies than adults is unusual.")
    if b["is_repeated_guest"] == 0 and b["previous_bookings_not_canceled"] > 0:
        warns.append("Past bookings are listed, but the guest is marked as new. The model treats this as an unusual combination.")
    return errors, warns


def is_valid(ctx, Z):
    """Rules for LIME's synthetic samples (as in the notebook, where the LIME settings were chosen):
    at least one guest, arrival day exists in the month."""
    dim = ctx["cfg"]["days_in_month"]
    guests = (Z["adults"] + Z["children"] + Z["babies"]) >= 1
    day_ok = Z["arrival_date_day_of_month"] <= Z["arrival_date_month"].map(dim)
    return (guests & day_ok).to_numpy()


def sample_zone(ctx, x, r, p_switch, rng, n):
    """Zone Z_r(x) = {z : |z_j - x_j| <= r * s_j}, sampled uniformly.
    Whole-number features take only whole numbers inside the zone."""
    meta, cfg = ctx["meta"], ctx["cfg"]
    sd, fmin, fmax, ints, cat_freq = cfg["feat_sd"], cfg["feat_min"], cfg["feat_max"], cfg["int_features"], cfg["cat_freq"]
    Z = pd.DataFrame({c: np.repeat(x[c], n) for c in meta["features"]})
    for c in meta["numeric_features"]:
        lo = max(x[c] - r * sd[c], fmin[c])                    # zone edge, kept inside the observed range
        hi = min(x[c] + r * sd[c], fmax[c])
        if c in ints:
            Z[c] = rng.choice(np.arange(np.ceil(lo), np.floor(hi) + 1), n)
        else:
            Z[c] = rng.uniform(lo, hi, n)
    for c in meta["categorical_features"]:
        # categorical features: keep x's category, or with probability p_switch draw one from training frequencies
        switch = rng.random(n) < p_switch
        Z.loc[switch, c] = rng.choice(cat_freq[c].index, switch.sum(), p=cat_freq[c].values)
    return Z


def explain_lime(ctx, x, seed=42, r=None, n=None, p_switch=None):
    """LIME: valid samples in the zone around x, query the model, fit least squares, report local R2.
    `x` is a Series with the 23 original features."""
    meta, cfg = ctx["meta"], ctx["cfg"]
    FEATURES, NUM, CAT = meta["features"], meta["numeric_features"], meta["categorical_features"]
    r = float(cfg["lime_radius"]) if r is None else r
    n = int(cfg["lime_n_samples"]) if n is None else n
    p_switch = float(cfg["lime_p_switch"]) if p_switch is None else p_switch
    sd = cfg["feat_sd"]

    rng = np.random.default_rng(seed)
    parts, have, drawn = [], 0, 0
    while have < n:                                            # keep only valid synthetic bookings
        Z = sample_zone(ctx, x, r, p_switch, rng, n)
        Z = Z[is_valid(ctx, Z)]
        parts.append(Z); have += len(Z); drawn += n
    Z = pd.concat(parts, ignore_index=True).iloc[:n]
    D = pd.DataFrame(index=Z.index)
    for c in NUM:
        D[c] = (Z[c] - x[c]) / sd[c]                           # change in standard deviations
    for c in CAT:
        D[c] = (Z[c] == x[c]).astype(float)                    # 1 = same category as x
    fixed = [c for c in FEATURES if D[c].nunique() == 1]       # cannot vary inside the zone: no LIME weight
    varied = [c for c in FEATURES if c not in fixed]
    y = model_output(ctx, Z)
    g = LinearRegression().fit(D[varied], y)                   # ordinary least squares
    at_x = pd.DataFrame([{c: (1.0 if c in CAT else 0.0) for c in varied}])
    coef = pd.Series(0.0, index=FEATURES)
    coef[varied] = g.coef_
    return {"coef": coef, "fixed": fixed, "r2": float(g.score(D[varied], y)),
            "local_pred": float(g.predict(at_x)[0]),
            "black_box_pred": float(model_output(ctx, pd.DataFrame([x]))[0]),
            "rejected_share": 1 - have / drawn, "radius": r, "n_samples": n, "p_switch": p_switch, "seed": seed}


def explain_shap(ctx, df_row):
    """TreeSHAP with background data. Returns values, baseline and reconstruction check."""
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


def lime_proba(ctx, lime_res):
    """Probability of cancellation implied by the LIME surrogate's prediction at x."""
    v = lime_res["local_pred"]
    return float(v) if ctx["cfg"]["scale"] == "probability" else float(sigmoid(v))


def class_conflict(ctx, lime_res, p_model):
    """True when the LIME surrogate and the model fall on different sides of the decision threshold."""
    t = ctx["meta"]["threshold"]
    return (lime_proba(ctx, lime_res) >= t) != (p_model >= t)


def top_k(scores, k=TOP_K):
    return list(scores.abs().sort_values(ascending=False).index[:k])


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
