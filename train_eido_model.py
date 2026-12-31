"""
Train and save the EIDO fair-value model.

What the model does: at the New York close, it estimates
  1) the chance Jakarta (EIDO's NAV) goes UP tomorrow  -> logistic regression
  2) how much NAV will move tomorrow                   -> linear regression
and turns that into a "fair value" for EIDO's NAV tomorrow.

Setup:  pip install pandas numpy scikit-learn joblib
Run:    python train_eido_model.py     (needs eido_ml_data.csv in the same folder)
Saves:  eido_model.joblib  -> used by predict_eido.py
"""
import os, sys
import numpy as np
import pandas as pd
import joblib
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

if "ipykernel" not in sys.modules:
    os.chdir(os.path.dirname(os.path.abspath(__file__)))

FEATURES = ["premium", "eido_ret", "spy_ret", "fv_adj"]

def make_features(df):
    df = df.sort_values("Date").reset_index(drop=True).copy()
    df["premium"] = df["EIDO_Close"] / df["NAV"] - 1          # ETF vs. official NAV
    df["eido_ret"] = df["EIDO_Close"].pct_change()            # EIDO's move today
    df["spy_ret"] = df["SPY_Close"].pct_change()              # U.S. market move today
    df["fv_adj"] = df["NAV"] / df["NonFV_NAV"] - 1            # iShares fair-value adjustment
    df["fv_adj"] = df["fv_adj"].fillna(0)
    df["next_nav_ret"] = df["NAV"].shift(-1) / df["NAV"] - 1  # the answer: tomorrow's NAV move
    df["nav_up"] = (df["next_nav_ret"] > 0).astype(int)
    return df

df = make_features(pd.read_csv("eido_ml_data.csv", parse_dates=["Date"]))
data = df.dropna(subset=FEATURES + ["next_nav_ret"]).reset_index(drop=True)

# ---- 1) Honest test first: walk-forward, train on the past, predict the next 20 days ----
START, STEP = 120, 20
hits, n, ups = 0, 0, 0
for i in range(START, len(data), STEP):
    tr, te = data.iloc[: i - 1], data.iloc[i : i + STEP]
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.5))
    clf.fit(tr[FEATURES], tr["nav_up"])
    p = clf.predict(te[FEATURES])
    hits += (p == te["nav_up"]).sum(); n += len(te); ups += te["nav_up"].sum()
print(f"Walk-forward direction accuracy: {hits / n:.1%} on {n} unseen days "
      f"(always guessing the most common answer: {max(ups, n - ups) / n:.1%})")

# ---- 2) Train the final model on ALL data and save it ----
direction = make_pipeline(StandardScaler(), LogisticRegression(C=0.5)).fit(data[FEATURES], data["nav_up"])
size = LinearRegression().fit(data[FEATURES], data["next_nav_ret"])
joblib.dump({"direction": direction, "size": size, "features": FEATURES,
             "trained_through": str(data["Date"].max().date()),
             "test_accuracy": hits / n, "n_test": int(n)}, "eido_model.joblib")
print("Coefficients (size model):", dict(zip(FEATURES, size.coef_.round(3))))
print(f"Saved eido_model.joblib (trained on {len(data)} days through {data['Date'].max().date()})")
