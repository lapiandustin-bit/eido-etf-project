"""
Use the saved EIDO model to get tomorrow's forecast.

Run:  python predict_eido.py
Then type today's and yesterday's closing numbers when asked
(or edit the TODAY / YESTERDAY values below and press Run).
"""
import os, sys
import joblib
import pandas as pd

if "ipykernel" not in sys.modules:
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
m = joblib.load("eido_model.joblib")

# ---- Example: Dec 29 -> Dec 30, 2026 (real numbers). Change these for a new day. ----
YESTERDAY = {"EIDO_Close": 10.08, "SPY_Close": 736.27}
TODAY = {"EIDO_Close": 10.09, "NAV": 10.081149, "NonFV_NAV": 10.081149, "SPY_Close": 729.61}

x = pd.DataFrame([{
    "premium": TODAY["EIDO_Close"] / TODAY["NAV"] - 1,
    "eido_ret": TODAY["EIDO_Close"] / YESTERDAY["EIDO_Close"] - 1,
    "spy_ret": TODAY["SPY_Close"] / YESTERDAY["SPY_Close"] - 1,
    "fv_adj": TODAY["NAV"] / TODAY["NonFV_NAV"] - 1,
}])[m["features"]]

p_up = m["direction"].predict_proba(x)[0, 1]
move = m["size"].predict(x)[0]
fair_nav = TODAY["NAV"] * (1 + move)

print(f"Model trained through {m['trained_through']}; tested accuracy {m['test_accuracy']:.0%} on {m['n_test']} unseen days")
print(f"Today's premium to NAV:          {x['premium'][0]:+.2%}")
print(f"Chance NAV rises tomorrow:       {p_up:.0%}")
print(f"Expected NAV move tomorrow:      {move:+.2%}")
print(f"Model fair value for NAV:        ${fair_nav:.4f}  (official NAV ${TODAY['NAV']:.4f})")
gap = TODAY["EIDO_Close"] / fair_nav - 1
print(f"EIDO vs. model fair value:       {gap:+.2%}")
print("Reading: within about ±0.6% (the estimated cost to arbitrage), there is no trade.")
