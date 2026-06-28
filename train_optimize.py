"""
train_optimize.py
------------------
Reproducible pipeline to maximize C2.

Steps:
  1. Read the raw CSV exported from the experiment sheet.
  2. Clean it: parse %, 'NA' -> NaN, keep only the 10 chosen inputs + C2.
  3. Train a Random Forest regressor for C2 (validated with Leave-One-Out CV).
  4. Search the input space to find the operating point that maximizes C2.
  5. Save a single bundle (c2_model.pkl) that the Streamlit app consumes.

Run:  python train_optimize.py
"""

import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import LeaveOneOut
from sklearn.metrics import r2_score, mean_absolute_error

RAW_CSV   = "_My_Task_-_Sheet1.csv"   # raw export (multi-row header)
CLEAN_CSV = "cleaned_data.csv"
MODEL_PKL = "c2_model.pkl"

# The 10 inputs you specified as the knobs of the model.
# NOTE: the raw sheet has TWO columns literally named "Y_RM12". They hold
# different data, so here they are disambiguated as Y_RM12_a and Y_RM12_b.
INPUTS = ["T", "P1", "P2", "RM1", "RM2", "X", "M2", "M3", "Y_RM12_a", "Y_RM12_b"]
TARGET = "C2"


def _to_num(s):
    """Strip %, convert 'NA'/'' to NaN, coerce to float."""
    s = s.astype(str).str.strip().replace({"NA": np.nan, "nan": np.nan, "": np.nan})
    return pd.to_numeric(s.str.replace("%", "", regex=False), errors="coerce")


def load_and_clean(path=RAW_CSV):
    """Parse the raw two-row-header sheet into a tidy frame of INPUTS + C2."""
    df = pd.read_csv(path, header=None)
    # Data starts at row index 4 (rows 0-3 are the merged headers / spec row).
    raw = df.iloc[4:].copy().reset_index(drop=True)
    raw.columns = ["_drop", "Trial", "Cond", "V", "T", "P1", "P2", "RM1", "RM2",
                   "Y_RM12_a", "X", "Y_RM12_b", "M1", "M2", "M3", "TARGET",
                   "C1", "C2", "C3", "C4", "C5", "C6", "Y1", "Y2", "Y1Y2"]
    for c in raw.columns:
        raw[c] = _to_num(raw[c])
    tidy = raw[INPUTS + [TARGET]].dropna().reset_index(drop=True)
    tidy.to_csv(CLEAN_CSV, index=False)
    print(f"[clean] {len(tidy)} usable rows -> {CLEAN_CSV}")
    return tidy


def evaluate(X, y):
    """Honest Leave-One-Out CV score (the right validation for tiny datasets)."""
    preds = np.zeros(len(y))
    for tr, te in LeaveOneOut().split(X):
        m = RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=-1)
        m.fit(X[tr], y[tr])
        preds[te] = m.predict(X[te])
    r2 = r2_score(y, preds)
    mae = mean_absolute_error(y, preds)
    print(f"[cv] LOOCV R2={r2:.3f}  MAE={mae:.2f} (%C2)")
    return r2, mae


def optimize(model, bounds, n_samples=300_000, seed=0):
    """Maximize C2 by dense random search inside the observed input ranges.

    Random search (not gradient descent) is used because a Random Forest
    surface is piecewise-constant; sampling + vectorized predict is both fast
    and robust, and it never extrapolates outside the data box.
    """
    bounds = np.asarray(bounds)
    rng = np.random.default_rng(seed)
    samples = rng.uniform(bounds[:, 0], bounds[:, 1], size=(n_samples, len(INPUTS)))
    pred = model.predict(samples)
    i = int(pred.argmax())
    best = {c: float(v) for c, v in zip(INPUTS, samples[i])}
    print(f"[opt] best predicted C2 = {pred[i]:.2f}%")
    return best, float(pred[i])


def main():
    d = load_and_clean()
    X = d[INPUTS].values
    y = d[TARGET].values

    r2, mae = evaluate(X, y)

    model = RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=-1).fit(X, y)
    bounds = [[float(d[c].min()), float(d[c].max())] for c in INPUTS]

    best_inputs, best_c2 = optimize(model, bounds)

    bundle = {
        "model": model,
        "inputs": INPUTS,
        "bounds": bounds,
        "loocv_r2": float(r2),
        "loocv_mae": float(mae),
        "optimal_inputs": best_inputs,
        "optimal_c2": best_c2,
        "importances": {c: float(i) for c, i in zip(INPUTS, model.feature_importances_)},
    }
    joblib.dump(bundle, MODEL_PKL)
    print(f"[save] -> {MODEL_PKL}")


if __name__ == "__main__":
    main()
