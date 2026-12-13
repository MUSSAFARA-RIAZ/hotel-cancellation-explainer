"""Hotel booking cancellation: prediction with LIME and SHAP explanations.

The app only LOADS the saved model and explainer artifacts (artifacts/). It never trains.
"""
from hashlib import sha256
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import shap
import streamlit as st

import explain as ex

st.set_page_config(page_title="Booking Cancellation Explainer", layout="wide")

UP, DOWN = "#FF0051", "#008BFB"   # same red / blue as SHAP's own plots, used everywhere


def inference_version(root):
    """A code-only rerun can otherwise reuse a model from a previous deployment."""
    version = sha256()
    for name in ("explain.py", "artifacts/metadata.json", "artifacts/model_pipeline.joblib",
                 "artifacts/explainer_config.joblib"):
        version.update((root / name).read_bytes())
    return version.hexdigest()


@st.cache_resource(show_spinner="Loading the saved model...", max_entries=1)
def get_ctx(version):
    # Streamlit includes this argument in the cache key.
    return ex.load_context()


VERSION = inference_version(Path(__file__).resolve().parent)
ctx = get_ctx(VERSION)
meta, cfg = ctx["meta"], ctx["cfg"]
FEATURES, CAT = meta["features"], meta["categorical_features"]
SCALE, THRESHOLD = cfg["scale"], meta["threshold"]
INTS = set(cfg["int_features"])

# labels and help
LABEL = {
    "hotel": "Hotel", "arrival_date_month": "Arrival month", "arrival_date_day_of_month": "Arrival day",
    "stays_in_weekend_nights": "Weekend nights", "stays_in_week_nights": "Week nights",
    "reserved_room_type": "Room type", "meal": "Meal plan", "lead_time": "Booked how many days ahead",
    "deposit_type": "Deposit", "adr": "Price per night (€)", "market_segment": "Sold through",
    "distribution_channel": "Distribution channel", "customer_type": "Customer type",
    "days_in_waiting_list": "Days on waiting list", "adults": "Adults", "children": "Children",
    "babies": "Babies", "country": "Guest country", "required_car_parking_spaces": "Parking spaces",
    "total_of_special_requests": "Special requests", "is_repeated_guest": "Stayed here before?",
    "previous_cancellations": "Past cancellations", "previous_bookings_not_canceled": "Past bookings kept",
}
HELP = {
    "meal": "BB = bed & breakfast, HB = half board, FB = full board, SC = no meals.",
    "reserved_room_type": "Room codes are anonymised in the dataset.",
    "lead_time": "Days between making the booking and arriving.",
    "deposit_type": "Non Refund = guest paid in full and gets nothing back if they cancel.",
    "adr": "Average daily rate.",
    "market_segment": "TA = travel agent, TO = tour operator.",
    "customer_type": "Transient = individual booking; Group / Contract = part of a larger deal.",
    "days_in_waiting_list": "Time on the waiting list counts towards the days booked ahead.",
    "country": "ISO code, e.g. PRT = Portugal, GBR = United Kingdom. Type to search.",
    "total_of_special_requests": "e.g. high floor, extra bed, late check-in.",
    "previous_cancellations": "Earlier bookings by this guest that were cancelled.",
    "previous_bookings_not_canceled": "Earlier bookings by this guest that went ahead.",
}
SECTIONS = {
    "Stay": ["hotel", "arrival_date_month", "arrival_date_day_of_month", "stays_in_weekend_nights",
                "stays_in_week_nights", "reserved_room_type", "meal"],
    "Booking & price": ["lead_time", "deposit_type", "adr", "market_segment", "distribution_channel",
                           "customer_type", "days_in_waiting_list"],
    "Guests": ["adults", "children", "babies", "country", "required_car_parking_spaces",
                 "total_of_special_requests"],
    "Guest history": ["is_repeated_guest", "previous_cancellations", "previous_bookings_not_canceled"],
}
assert sorted(sum(SECTIONS.values(), [])) == sorted(FEATURES), "the form must cover every feature"

# example bookings
TYPICAL = {c: (cfg["modes"][c] if c in CAT
               else int(meta["numeric_ranges"][c]["median"]) if c in INTS
               else float(meta["numeric_ranges"][c]["median"])) for c in FEATURES}
PRESETS = {
    "Typical booking": TYPICAL,
    "Likely to cancel": dict(TYPICAL, lead_time=250, deposit_type="Non Refund", market_segment="Groups",
                             previous_cancellations=1),
    "Likely to stay": dict(TYPICAL, hotel="Resort Hotel", lead_time=7, market_segment="Direct",
                           distribution_channel="Direct", required_car_parking_spaces=1,
                           total_of_special_requests=2, is_repeated_guest=1,
                           previous_bookings_not_canceled=3, country="GBR"),
}

for c in FEATURES:                                   # widgets read their values from session state
    st.session_state.setdefault(f"in_{c}", TYPICAL[c])


def validate(b):
    """Return (errors, warnings). Errors block the prediction. The rules live in explain.validate()."""
    return ex.validate(ctx, b)


def load_preset(name):
    """Fill the form with an example booking and show its result straight away."""
    for c, v in PRESETS[name].items():
        st.session_state[f"in_{c}"] = v
    st.session_state["saved_booking"] = dict(PRESETS[name])
    st.session_state["saved_warns"] = validate(PRESETS[name])[1]


def widget(c):
    key, lab, hlp = f"in_{c}", LABEL[c], HELP.get(c)
    if c == "is_repeated_guest":
        return st.selectbox(lab, [0, 1], format_func=lambda v: "Yes" if v else "No", help=hlp, key=key)
    if c in CAT:
        return st.selectbox(lab, meta["categories"][c], help=hlp, key=key)
    r = meta["numeric_ranges"][c]
    if c in INTS:
        return int(st.number_input(lab, min_value=int(r["min"]), max_value=int(r["max"]), step=1, help=hlp, key=key))
    return float(st.number_input(lab, min_value=float(r["min"]), max_value=float(r["max"]), step=5.0,
                                 format="%.2f", help=hlp, key=key))


@st.cache_data(show_spinner="Running LIME...", max_entries=128)
def run_lime(items, seed, version):
    return ex.explain_lime(ctx, ex.to_frame(ctx, dict(items)).iloc[0], seed=seed)


def show(f, x):
    v = x[f]
    if f == "is_repeated_guest":
        v = "Yes" if v else "No"
    elif isinstance(v, float):
        v = f"{v:.2f}".rstrip("0").rstrip(".")
    return f"{LABEL[f]}: {v}"


def pct(v):
    # Increase precision if rounding could make opposite decisions look identical.
    if 0 < v < 0.00005:
        return "<0.01%"
    if 0.99995 < v < 1:
        return ">99.99%"
    for digits in range(2, 16):
        shown = f"{v:.{digits}%}"
        if v == THRESHOLD or shown != f"{THRESHOLD:.{digits}%}":
            return shown
    return f"{v:.16%}"


def low(f, x):
    """Lower-case label, original value (for use inside a sentence)."""
    lab, val = show(f, x).split(": ", 1)
    return f"{lab.lower()} ({val})"


def driver_list(values, x, sign, n=3):
    s = values[values * sign > 0]
    return list(s.abs().sort_values(ascending=False).index[:n])


def fidelity_label(value):
    if pd.isna(value):
        return "N/A"
    for digits in range(3, 16):
        displayed = f"{value:.{digits}f}"
        rounded = float(displayed)
        if ex.fidelity_band(rounded) == ex.fidelity_band(value) and (rounded < .7) == (value < .7):
            return displayed
    return str(value)


def lime_chart(coef, x):
    top = coef.reindex(ex.top_k(coef, 10))[::-1]
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    ax.barh([show(f, x) for f in top.index], top.values, color=[UP if v > 0 else DOWN for v in top.values])
    ax.axvline(0, color="#444", linewidth=0.8)
    ax.set_xlabel(f"LIME coefficient ({SCALE})")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(axis="x", alpha=0.25)
    plt.tight_layout()
    return fig


# header + about
tm = meta["test_metrics"]
head, about = st.columns([5, 1], vertical_alignment="bottom")
head.title("Will this booking be cancelled?")
with about.popover("About the model", icon=":material/info:", width="stretch"):
    st.markdown(f"**{meta['final_model']}** predicts whether a booking will be cancelled. "
                "**SHAP** and **LIME** explain *why*.")
    m1, m2 = st.columns(2)
    m1.metric("ROC-AUC", f"{tm['roc_auc']:.3f}")
    m2.metric("F1", f"{tm['f1']:.3f}")
    st.caption(f"Scores on {meta['test_rows']:,} held-out test bookings. Trained on {meta['train_rows']:,} "
               "bookings from two Portuguese hotels (2015-2017). The app only loads the saved model; it never retrains.")

# step 1: input
st.markdown("Every field already holds a typical value, so **change only what you know**, or start from an example.")
st.markdown("##### 1 · Start from an example")
pc = st.columns(len(PRESETS) + 2)
for col, name in zip(pc, PRESETS):
    col.button(name, on_click=load_preset, args=(name,), width="stretch")

st.markdown("##### 2 · Adjust the booking and predict")

with st.form("booking_form", border=True):
    inputs = {}
    for tab, (title, feats) in zip(st.tabs(list(SECTIONS)), SECTIONS.items()):
        with tab:
            cols = st.columns(3)
            for i, c in enumerate(feats):
                with cols[i % 3]:
                    inputs[c] = widget(c)
    submitted = st.form_submit_button("Predict", type="primary", width="stretch")

if submitted:
    errors, warns = validate(inputs)
    if errors:
        st.session_state.pop("saved_booking", None)
        st.session_state.pop("saved_warns", None)
        for e in errors:
            st.error(e)
    else:
        st.session_state["saved_booking"] = inputs
        st.session_state["saved_warns"] = warns

if "saved_booking" not in st.session_state:
    if not submitted:
        st.info("Fill in the booking above and press **Predict**, or click one of the examples.")
    st.stop()

# compute
booking = st.session_state["saved_booking"]
row = ex.to_frame(ctx, booking)
x = row.iloc[0]
proba = ex.predict_proba(ctx, row)
p = float(proba[1])
cancel = p >= THRESHOLD
seed = int(st.session_state.get("lime_seed", 42))   # widget lives in the LIME tab
lime = run_lime(tuple(booking.items()), seed, VERSION)
shp = ex.explain_shap(ctx, row)
agree = ex.agreement(ctx, lime["coef"], shp["values"])
conflict = ex.class_conflict(ctx, lime, p)
conflict_msg = (f"LightGBM gives {pct(p)} and LIME gives {pct(ex.lime_proba(ctx, lime))} for cancellation. "
                f"They fall on different sides of the {THRESHOLD:.0%} cutoff. "
                "The displayed class comes from LightGBM. Use the SHAP tab to inspect its score.")
ups, downs = driver_list(shp["values"], x, +1), driver_list(shp["values"], x, -1)

st.divider()
for w in st.session_state.get("saved_warns", []):
    st.warning(w)

# result card
with st.container(border=True):
    left, right = st.columns([1, 1.4], gap="large")
    with left:
        st.markdown("#### Last submitted booking")
        st.markdown("### Predicted class: " + ("Cancelled" if cancel else "Not cancelled"))
        st.metric("Chance of cancellation", pct(p))
        st.metric("Chance of staying", pct(float(proba[0])))
        st.progress(p)
        st.caption(f"The model predicts cancellation at {THRESHOLD:.0%} or higher. "
                   f"The unrounded estimate is {'at or above' if cancel else 'below'} that cutoff. "
                   "Press Predict again after edits.")
    with right:
        st.markdown("#### Main reasons (SHAP)")
        r1, r2 = st.columns(2)
        with r1:
            st.markdown(f":red[**▲ Raise the risk**]")
            for f in ups:
                st.markdown(f"- {show(f, x)}")
            if not ups:
                st.markdown("- nothing notable")
        with r2:
            st.markdown(f":blue[**▼ Lower the risk**]")
            for f in downs:
                st.markdown(f"- {show(f, x)}")
            if not downs:
                st.markdown("- nothing notable")
        st.caption("Compared with an average booking. Open the tabs below for details.")

# detail tabs
scale_note = (f"Both methods explain the **{SCALE}** of cancellation, not the probability. "
              "Positive values push towards *cancel*, negative values towards *stay*. "
              "Probability = 1 / (1 + e^−log-odds).")
t_sum, t_shap, t_lime, t_cmp = st.tabs(["Summary", "SHAP", "LIME", "Compare methods"])

with t_sum:
    st.markdown(f"The model gives this booking a **{pct(p)} chance of cancellation**, so it predicts "
                f"**{'cancelled' if cancel else 'not cancelled'}**.")
    st.markdown("**Why, according to SHAP:** compared with a typical booking, the risk went **up** mainly because of "
                f"{', '.join(low(f, x) for f in ups) or 'nothing notable'}, and went **down** mainly because of "
                f"{', '.join(low(f, x) for f in downs) or 'nothing notable'}.")
    st.markdown("**Local approximation from LIME:** the largest coefficients among similar bookings are for "
                f"{', '.join(LABEL[f].lower() for f in ex.top_k(lime['coef']))}. "
                f"The two methods share **{agree['n_shared']} of their top 3** details.")
    if pd.isna(lime["r2"]) or lime["r2"] < .7:
        st.warning("LIME’s local fit is below 0.70 or undefined. Treat its ranking with caution.")
    if conflict:
        st.warning(conflict_msg)
    if agree["n_shared"] < 2:
        st.warning("The two methods disagree on the most important details for this booking, so read the ranking "
                   "with care. They answer different questions: SHAP compares this booking with an average one, "
                   "LIME shows what changes the prediction nearby.")
    with st.expander("Limits of these explanations", expanded=True):
        st.markdown(
            "- They show how the **model** behaves, not what **causes** a guest to cancel.\n"
            "- LIME uses random samples, so its answer can shift slightly between runs.\n"
            "- SHAP is measured against an average training booking; a different average gives different numbers.\n"
            "- The model learned from two Portuguese hotels (2015-2017) and may not fit other hotels or years.\n"
            "- Use the prediction as a guide, not as the only basis for a decision about a guest.")

with t_shap:
    st.caption(scale_note)
    s = st.columns(4)
    s[0].metric("Baseline E[f(X)]", f"{shp['base']:.3f}", help="Average model output on the background bookings.", border=True)
    s[1].metric("Baseline + SHAP values", f"{shp['recon']:.3f}", help="Reconstructed output.", border=True)
    s[2].metric("Model output", f"{shp['output']:.3f}", border=True)
    s[3].metric("Reconstruction error", f"{shp['abs_error']:.1e}", help="Should be about zero.", border=True)
    st.caption(f"Scale: {SCALE}. The baseline equals a {ex.sigmoid(shp['base']):.1%} chance of cancellation; "
               f"this booking's output equals {pct(p)}.")
    e = shp["explanation"]
    named = shap.Explanation(values=e.values, base_values=e.base_values, data=e.data,
                             feature_names=[LABEL[f] for f in FEATURES])
    fig = plt.figure()
    shap.plots.waterfall(named, max_display=10, show=False)
    st.pyplot(fig, clear_figure=True)
    plt.close(fig)
    st.caption("Read from the bottom (baseline) to the top (this booking). :red[Red] raises the risk, :blue[blue] lowers it.")

with t_lime:
    st.caption("LIME fits a local line to the model’s cancellation log-odds. A numeric bar shows "
               "the direction of an increase near this booking, not the contribution of the current value.")
    l = st.columns(4)
    l[0].metric("Local fidelity (R²)", fidelity_label(lime["r2"]), help="How well the simple model imitates the real one "
                "near this booking. 1 = perfect.", border=True)
    l[1].metric("Black-box prediction", f"{lime['black_box_pred']:.3f}", border=True)
    l[2].metric("Surrogate prediction", f"{lime['local_pred']:.3f}", border=True)
    l[3].metric("Gap", f"{abs(lime['black_box_pred'] - lime['local_pred']):.3f}", border=True)
    fid = ex.fidelity_band(lime["r2"])
    st.caption(f"Local fit is **{fid}** (excellent > 0.90, good > 0.70, moderate > 0.50, poor ≤ 0.50). "
               f"Each of the {lime['n_samples']:,} valid samples has equal weight. "
               f"Numbers vary by up to {lime['radius']:g} training standard deviation. "
               "One category is drawn uniformly from its observed options per sample. It may stay the same. "
               f"Predictions are in {SCALE}. Seed: {lime['seed']}.")
    if pd.isna(lime["r2"]) or lime["r2"] < .7:
        st.warning("Do not rely on the local ranking. The fit falls below 0.70 or is undefined.")
    st.caption(f"At this booking {meta['final_model']} estimates {pct(p)} cancellation and the local line estimates "
               f"{pct(ex.sigmoid(lime['local_pred']))}. R² measures fit across nearby bookings.")
    if conflict:
        st.warning(conflict_msg)
    if lime["fixed"]:
        st.caption("Held fixed in this sample, so LIME cannot estimate their effects here: "
                   + ", ".join(LABEL[f] for f in lime["fixed"]) + ".")
    fig = lime_chart(lime["coef"], x)
    st.pyplot(fig, clear_figure=True)
    plt.close(fig)
    st.caption("Numeric bars show the slope per standard deviation. Category bars compare a match with a change. "
               ":red[Red] means a positive coefficient, :blue[blue] a negative one.")

    with st.expander("Test LIME's stability"):
        st.number_input("LIME random seed", min_value=0, max_value=10_000, value=42, step=1, key="lime_seed",
                        help="LIME uses random samples. Change the seed and see whether the chart above changes.")
        st.caption(f"LIME zone radius: {float(cfg['lime_radius']):g} SD · {int(cfg['lime_n_samples']):,} samples · "
                   f"SHAP background: {len(cfg['shap_background'])} training bookings")

with t_cmp:
    c = st.columns(3)
    c[0].metric("Top-3 agreement", f"{agree['n_shared']}/3", help="Details that appear in both top-3 lists.", border=True)
    c[1].metric("Directional agreement", "N/A" if agree["directional"] is None else f"{agree['directional']:.0%}",
                help="For shared categorical details: do both methods push in the same direction?", border=True)
    c[2].metric("LIME fidelity (R²)", fidelity_label(lime["r2"]), border=True)
    if agree["directional"] is None:
        st.caption("Directional agreement is N/A because no categorical detail is in both top-3 lists. For numeric "
                   "details a LIME coefficient is a slope while a SHAP value is a contribution, so signs are not comparable.")
    lt, stp = ex.top_k(lime["coef"]), ex.top_k(shp["values"])
    rank = pd.DataFrame({"LIME": [LABEL[f] + (" *" if f in stp else "") for f in lt],
                         "SHAP": [LABEL[f] + (" *" if f in lt else "") for f in stp]}, index=["#1", "#2", "#3"])
    st.markdown("**Top 3 by importance** (* = in both lists)")
    st.table(rank)
    feats = FEATURES
    with st.expander("All values side by side"):
        st.caption("A blank LIME value means that field did not vary in this sample.")
        st.dataframe(pd.DataFrame({"Detail": [LABEL[f] for f in feats],
                                   "Value": [show(f, x).split(": ", 1)[1] for f in feats],
                                   "LIME coefficient": lime["coef"][feats].round(3).values,
                                   "SHAP value": shp["values"][feats].round(3).values}),
                     hide_index=True, width="stretch")
