"""
EIDO ETF project - Python version (Step 7 of the guide)
Reproduces the Excel Summary numbers and adds a Monte Carlo simulation.

Setup (once):  pip install pandas numpy matplotlib openpyxl
Input: eido_data.csv with columns
    Date, EIDO_Close, NAV, SPY_Close, USDIDR, Jakarta_Closed
(Save the Data tab's columns A-F as CSV and rename the headers to these.)
Run:   python eido_analysis.py
"""
import os, sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CSV = "eido_data.csv"
THRESHOLD = 0.005           # premium threshold (Summary B43)
COSTS = {"etf_spread": 0.001, "creation_fee": 0.0005, "idx_trading": 0.0035, "fx": 0.001}
TRADE_SIZE, FUND_RATE, GAP_DAYS = 1_000_000, 0.05, 1
GAIN, LOSS = 0.008, 0.006   # EV inputs (Summary B55, B56)

if "ipykernel" not in sys.modules:
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
df = pd.read_csv(CSV, parse_dates=["Date"]).sort_values("Date").reset_index(drop=True)
df = df.dropna(subset=["EIDO_Close", "NAV"])
df["Jakarta_Closed"] = df["Jakarta_Closed"].fillna("").astype(str).str.upper().eq("Y")

# ---- Step 3: premium / discount ----
df["premium"] = (df["EIDO_Close"] - df["NAV"]) / df["NAV"]
df["abs_gap"] = df["premium"].abs()
df["spy_ret"] = df["SPY_Close"].pct_change()
df["nav_next"] = df["NAV"].shift(-1) / df["NAV"] - 1
df["prem_yday"] = df["premium"].shift(1)

out = {}
out["Days with price and NAV"] = len(df)
out["Average premium"] = df["premium"].mean()
out["Average absolute gap"] = df["abs_gap"].mean()
out["Biggest premium"] = df["premium"].max()
out["Biggest discount"] = df["premium"].min()
out["Days gap > 0.5%"] = int((df["abs_gap"] > 0.005).sum())
out["Days gap > 1%"] = int((df["abs_gap"] > 0.01).sum())

# ---- Step 4: price discovery ----
pair = df.dropna(subset=["premium", "nav_next"])
out["Corr(premium, next-day NAV)"] = pair["premium"].corr(pair["nav_next"])
out["Slope next-day NAV on premium"] = np.polyfit(pair["premium"], pair["nav_next"], 1)[0]
p2 = df.dropna(subset=["spy_ret", "premium"])
out["Corr(SPY return, premium)"] = p2["spy_ret"].corr(p2["premium"])

# ---- Step 5: costs ----
funding = TRADE_SIZE * FUND_RATE * GAP_DAYS / 360 / TRADE_SIZE
breakeven = sum(COSTS.values()) + funding
out["Funding cost %"] = funding
out["Break-even gap"] = breakeven
out["Days gap > break-even"] = int((df["abs_gap"] > breakeven).sum())

# ---- Step 6b: Jakarta closed ----
out["Avg gap, Jakarta closed"] = df.loc[df["Jakarta_Closed"], "abs_gap"].mean()
out["Avg gap, normal days"] = df.loc[~df["Jakarta_Closed"], "abs_gap"].mean()

# ---- Step 4b: Green Book ----
up = pair["nav_next"] > 0
hi = pair["premium"] > THRESHOLD
out["P(NAV up | premium > threshold)"] = up[hi].mean() if hi.any() else np.nan
out["Base rate P(NAV up)"] = up.mean()
out["R^2"] = out["Corr(premium, next-day NAV)"] ** 2
ar = df.dropna(subset=["premium", "prem_yday"])
phi = np.polyfit(ar["prem_yday"], ar["premium"], 1)[0]
out["AR(1) coefficient"] = phi
out["Half-life (days)"] = -np.log(2) / np.log(phi) if 0 < phi < 1 else np.nan
p = out["P(NAV up | premium > threshold)"]
out["EV per trade"] = p * GAIN - (1 - p) * LOSS - breakeven

for k, v in out.items():
    print(f"{k:38s} {v:.4%}" if isinstance(v, float) and abs(v) < 5 and "Slope" not in k and "Corr" not in k
          and "R^2" not in k and "AR" not in k and "Half" not in k else f"{k:38s} {v:.3f}" if isinstance(v, float) else f"{k:38s} {v}")

# ---- Monte Carlo (Step 4b): how often does a gap beyond break-even close? ----
rng = np.random.default_rng(42)
resid_sd = (ar["premium"] - phi * ar["prem_yday"]).std()
start = breakeven * 1.5                       # a gap 50% beyond break-even
paths = np.zeros((10_000, 6)); paths[:, 0] = start
for t in range(1, 6):
    paths[:, t] = phi * paths[:, t - 1] + rng.normal(0, resid_sd, 10_000)
closed = np.abs(paths) < breakeven / 2        # "closed" = gap shrinks below half of break-even
for days in (1, 3, 5):
    print(f"Monte Carlo: gap closes within {days} day(s): {closed[:, 1:days + 1].any(axis=1).mean():.1%}")

# ---- Chart + monthly table ----
monthly = df.set_index("Date").resample("MS").agg(days=("premium", "count"), avg_premium=("premium", "mean"),
                                                   avg_abs_gap=("abs_gap", "mean"))
monthly.to_csv("eido_monthly.csv")
plt.figure(figsize=(10, 4.5))
plt.plot(df["Date"], df["premium"] * 100, lw=1)
plt.axhline(breakeven * 100, ls="--", c="gray", lw=1); plt.axhline(-breakeven * 100, ls="--", c="gray", lw=1)
plt.ylabel("Premium / discount (%)"); plt.title("EIDO premium / discount vs. NAV (dashed = break-even)")
plt.tight_layout(); plt.savefig("eido_premium.png", dpi=150)
print("Saved eido_premium.png and eido_monthly.csv")
