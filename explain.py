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
INT_MIN_HALF_WIDTH = 1.0   # count features move in whole units, so their zone reaches at least +/- 1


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


def explain_lime(ctx, x, seed=42, r=None, n=None):
    """Lecture 19: draw samples in a zone of r standard deviations around x, query the model,
    fit a linear model, report local R2. `x` is a Series with the 23 original features."""
    meta, cfg = ctx["meta"], ctx["cfg"]
    FEATURES, NUM, CAT = meta["features"], meta["numeric_features"], meta["categorical_features"]
    r = float(cfg["lime_radius"]) if r is None else r
    n = int(cfg["lime_n_samples"]) if n is None else n
    sd, lo, hi = cfg["feat_sd"], cfg["feat_min"], cfg["feat_max"]
    ints, cat_freq, p_switch = cfg["int_features"], cfg["cat_freq"], cfg["lime_p_switch"]

    rng = np.random.default_rng(seed)
    Z = pd.DataFrame({c: np.repeat(x[c], n) for c in FEATURES})
    D = pd.DataFrame(index=range(n))                          # surrogate inputs
    for c in NUM:
        half = r * sd[c]                                       # zone: r standard deviations either side
        if c in ints:
            half = max(half, INT_MIN_HALF_WIDTH)
        z = x[c] + rng.uniform(-half, half, n)                 # uniform inside the zone
        z = np.clip(z, lo[c], hi[c])                           # stay inside the observed range
        if c in ints:
            z = np.round(z)                                    # counts stay whole numbers
        Z[c] = z
        D[c] = (z - x[c]) / sd[c]                              # change in standard deviations
    for c in CAT:
        switch = rng.random(n) < p_switch
        Z.loc[switch, c] = rng.choice(cat_freq[c].index, switch.sum(), p=cat_freq[c].values)
        D[c] = (Z[c] == x[c]).astype(float)                    # 1 = same category as x
    y = model_output(ctx, Z)
    g = LinearRegression().fit(D, y)                           # ordinary least squares
    at_x = pd.DataFrame([{**{c: 0.0 for c in NUM}, **{c: 1.0 for c in CAT}}])[D.columns]
    coef = pd.Series(g.coef_, index=D.columns)[FEATURES]
    black_box = float(model_output(ctx, pd.DataFrame([x]))[0])
    return {"coef": coef, "r2": float(g.score(D, y)),          # local R2 = 1 - SSE/SST on zone samples
            "local_pred": float(g.predict(at_x)[0]), "black_box_pred": black_box,
            "radius": r, "n_samples": n, "seed": seed}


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
