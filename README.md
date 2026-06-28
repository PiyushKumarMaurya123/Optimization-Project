# C2 Optimizer

Find the operating conditions that **maximize C2** (the main-product yield) from your
experimental run data, and demonstrate it through an interactive Streamlit app.

---

## The setup

- **Objective:** maximize **C2**. In your data, `Y1 × Y2 = C2` exactly, so "maximize
  Y1·Y2" and "maximize C2" are the same single objective.
- **Inputs (10 knobs):** `T, P1, P2, RM1, RM2, X, M2, M3, Y_RM12_a, Y_RM12_b`
  - The raw sheet has **two columns literally named `Y_RM12`** holding different data.
    They are disambiguated here as `Y_RM12_a` (1st) and `Y_RM12_b` (2nd).
- **Dropped:** `Trial`, `Cond`, `V`, `M1` (constant), and all other output columns
  (`C1, C3–C6, Y1, Y2, Y1Y2`).
- **Usable rows:** 38 (rows with missing values removed).

---

## Files

| File | What it is |
|---|---|
| `train_optimize.py` | Full pipeline: clean raw CSV → train model → optimize → save `c2_model.pkl` |
| `app.py` | Streamlit app (2 tabs: optimized condition + what-if explorer) |
| `cleaned_data.csv` | Tidy 10-input + C2 table used for training |
| `c2_model.pkl` | Saved model bundle the app loads |
| `requirements.txt` | Python dependencies |
| `_My_Task_-_Sheet1.csv` | Your original raw export (kept so the pipeline is reproducible) |

---

## How to run

```bash
pip install -r requirements.txt

# (Optional) re-run the whole pipeline from the raw CSV:
python train_optimize.py

# Launch the app:
streamlit run app.py
```

The app self-heals: if `c2_model.pkl` is missing, it retrains automatically on first load.

---

## What the app shows

**Tab 1 — Optimized Condition**
The single best input combination and the predicted C2 at that point, plus a
feature-importance chart (which inputs move C2 the most).

**Tab 2 — What-If Explorer**
A slider for every input. Move them and C2 updates live, with a delta vs the optimum —
so your mentor can sanity-check how robust the optimum is.

---

## Result (current data)

- **Model:** Random Forest, validated with Leave-One-Out CV.
- **Honesty check:** LOOCV R² ≈ **0.62**, MAE ≈ **13 %C2** on 38 rows.
- **Predicted optimum:** C2 ≈ **69%**, at roughly `T≈75, P2≈0, RM2≈39.6, X≈96, M3≈26…`
  — which lines up with your **best real runs** (all clustered at T = 75), a good
  sign the model learned something physical rather than noise.

---

## Honest caveats (worth telling your mentor up front)

1. **Small data.** 38 rows / 10 inputs is little. The model captures ~60% of the
   variance — useful for guidance, not a precise digital twin. Treat the recommended
   point as **the best next experiment to try**, then feed the real result back in.
2. **Search stays inside observed ranges.** The optimizer never extrapolates beyond
   the min/max seen in your data, so it won't suggest physically untested extremes.
3. **Inputs treated as independent.** Per your instruction, all 10 are free knobs. If
   some are physically linked (e.g. `Y_RM12` is derived from `RM1`/`RM2`), the
   optimizer could in principle suggest an inconsistent combo — easy to add a
   constraint later if needed.

---

## Deploying for the demo (Streamlit Community Cloud)

1. Push these files to a GitHub repo.
2. On share.streamlit.io, point a new app at `app.py`.
3. Pin the Python version if needed (you hit version conflicts before) via a
   `runtime.txt` or `.python-version` file.
