"""
app.py  -  C2 Optimizer (Streamlit)
-----------------------------------
Two tabs:
  1. Optimized Condition  -> the single best input setpoints + predicted C2.
  2. What-If Explorer      -> sliders for every input, live C2 prediction.

Self-healing: if c2_model.pkl is missing or unreadable, it retrains from
cleaned_data.csv (or the raw CSV) automatically on first load.

Run:  streamlit run app.py
"""

import os
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="C2 Optimizer", page_icon="🧪", layout="wide")

INPUTS = ["T", "P1", "P2", "RM1", "RM2", "X", "M2", "M3", "Y_RM12_a", "Y_RM12_b"]
MODEL_PKL = "c2_model.pkl"


# ----------------------------------------------------------------------------
# Load (or rebuild) the model bundle
# ----------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading model…")
def load_bundle():
    import joblib
    if os.path.exists(MODEL_PKL):
        try:
            return joblib.load(MODEL_PKL)
        except Exception:
            pass
    # Fallback: retrain from scratch so the app never hard-fails on deploy.
    import train_optimize as t
    t.main()
    return joblib.load(MODEL_PKL)


bundle = load_bundle()
model = bundle["model"]
bounds = {c: b for c, b in zip(INPUTS, bundle["bounds"])}
opt_inputs = bundle["optimal_inputs"]
opt_c2 = bundle["optimal_c2"]
importances = bundle["importances"]


def predict_c2(values: dict) -> float:
    x = np.array([[values[c] for c in INPUTS]])
    return float(model.predict(x)[0])


# ----------------------------------------------------------------------------
# Header
# ----------------------------------------------------------------------------
st.title("🧪 C2 Optimizer")
st.caption(
    "Objective: **maximize C2** (= Y1 × Y2, the main-product yield). "
    f"Model: Random Forest · LOOCV R² = {bundle['loocv_r2']:.2f} · "
    f"MAE ≈ {bundle['loocv_mae']:.1f} %C2 · n = 38 runs."
)

tab1, tab2 = st.tabs(["① Optimized Condition", "② What-If Explorer"])

# ----------------------------------------------------------------------------
# Tab 1 — Optimized Condition
# ----------------------------------------------------------------------------
with tab1:
    st.subheader("Recommended operating point")
    st.metric("Predicted maximum C2", f"{opt_c2:.1f} %")

    st.write("Set the inputs to these values to maximize C2:")
    rec = pd.DataFrame(
        {"Input": INPUTS, "Recommended value": [round(opt_inputs[c], 2) for c in INPUTS]}
    )
    st.dataframe(rec, hide_index=True, use_container_width=True)

    st.divider()
    st.subheader("What drives C2 (feature importance)")
    imp = (
        pd.Series(importances)
        .reindex(INPUTS)
        .sort_values(ascending=True)
    )
    st.bar_chart(imp, horizontal=True)
    st.caption(
        "Importance = how much each input reduces prediction error in the model. "
        "Higher = stronger lever on C2."
    )

# ----------------------------------------------------------------------------
# Tab 2 — What-If Explorer
# ----------------------------------------------------------------------------
with tab2:
    st.subheader("Adjust inputs → live C2 prediction")
    st.caption("Sliders start at the optimized values. Move them to test robustness.")

    col_a, col_b = st.columns(2)
    vals = {}
    for i, c in enumerate(INPUTS):
        lo, hi = bounds[c]
        target = col_a if i % 2 == 0 else col_b
        step = max((hi - lo) / 100.0, 0.01)
        vals[c] = target.slider(
            c, float(lo), float(hi), float(opt_inputs[c]), step=float(round(step, 3))
        )

    pred = predict_c2(vals)
    delta = pred - opt_c2

    st.divider()
    m1, m2 = st.columns(2)
    m1.metric("Predicted C2 at these settings", f"{pred:.1f} %",
              delta=f"{delta:+.1f} % vs optimum")
    m2.metric("Optimum (reference)", f"{opt_c2:.1f} %")

    if delta < -5:
        st.warning("This setting gives noticeably lower C2 than the optimum.")
    elif delta >= -0.5:
        st.success("You're at (or above) the optimized C2.")

    with st.expander("Reset sliders to the optimum"):
        st.caption("Refresh the page to snap all sliders back to the recommended point.")
