"""
EIDO ML: can machine learning predict tomorrow's NAV move (where Jakarta "opens")
from information available at the New York close?

This is the fair-value problem an ETF market maker solves: the official NAV is stale,
so the desk needs its own estimate of what Indonesian stocks are worth right now.

Setup:  pip install pandas numpy scikit-learn matplotlib
Input:  eido_ml_data.csv  (Date, EIDO_Close, NAV, NonFV_NAV, SPY_Close)
Run:    python eido_ml.py
"""
import os, sys
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

if "ipykernel" not in sys.modules:
    os.chdir(os.path.dirname(os.path.abspath(__file__)))

# ---- Step 1: load data ----
df = pd.read_csv("eido_ml_data.csv", parse_dates=["Date"]).sort_values("Date").reset_index(drop=True)

# ---- Step 2: features = what a desk knows at 4 pm New York ----
df["premium"] = df["EIDO_Close"] / df["NAV"] - 1                    # ETF vs. official NAV
df["premium_yday"] = df["premium"].shift(1)
df["eido_ret"] = df["EIDO_Close"].pct_change()                      # how EIDO moved today
df["spy_ret"] = df["SPY_Close"].pct_change()                        # how the U.S. market moved
df["fv_adj"] = df["NAV"] / df["NonFV_NAV"] - 1                      # iShares' fair-value adjustment
df["nav_ret"] = df["NAV"].pct_change()                              # yesterday-to-today NAV move
FEATURES = ["premium", "premium_yday", "eido_ret", "spy_ret", "fv_adj", "nav_ret"]

# ---- Step 3: target = tomorrow's NAV return (what Jakarta does next) ----
df["target"] = df["NAV"].shift(-1) / df["NAV"] - 1
df = df.dropna(subset=FEATURES + ["target"]).reset_index(drop=True)
print(f"{len(df)} usable days")

# ---- Step 4: walk-forward test (train on the past, predict the next 20 days) ----
models = {
    "Naive (predict 0)": None,
    "Linear: premium only": (LinearRegression(), ["premium"]),
    "Ridge: all features": (Ridge(alpha=0.001), FEATURES),
    "Random forest": (RandomForestRegressor(n_estimators=300, min_samples_leaf=10,
                                            random_state=42), FEATURES),
}
START, STEP = 120, 20
preds = {name: pd.Series(index=df.index[START:], dtype=float) for name in models}
for i in range(START, len(df), STEP):
    train, test = df.iloc[:i - 1], df.iloc[i:i + STEP]   # 1-day gap: no peeking at the answer
    for name, m in models.items():
        if m is None:
            preds[name].loc[test.index] = 0.0
        else:
            model, cols = m
            model.fit(train[cols], train["target"])
            preds[name].loc[test.index] = model.predict(test[cols])

# ---- Step 5: score on days the models never saw ----
y = df["target"].iloc[START:]
rows = []
for name, p in preds.items():
    rows.append({"model": name,
                 "RMSE (%)": 100 * np.sqrt(mean_squared_error(y, p)),
                 "R2 out-of-sample": r2_score(y, p),
                 "direction accuracy": (np.sign(p) == np.sign(y)).mean() if name != "Naive (predict 0)" else np.nan})
scores = pd.DataFrame(rows).set_index("model")
print(scores.round(3))

# ---- Step 6: which inputs mattered? ----
rf = models["Random forest"][0]
imp = pd.Series(rf.feature_importances_, index=FEATURES).sort_values(ascending=False)
print("\nRandom forest feature importance:\n", imp.round(3))
ridge = models["Ridge: all features"][0]
print("\nRidge coefficients:\n", pd.Series(ridge.coef_, index=FEATURES).round(3))

# ---- Step 7: save ----
scores.to_csv("eido_ml_scores.csv")
fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
dates = df["Date"].iloc[START:]
ax[0].plot(dates, y * 100, lw=1, color="gray", label="Actual next-day NAV return")
ax[0].plot(dates, preds["Linear: premium only"] * 100, lw=1.5, label="Linear (premium) forecast")
ax[0].plot(dates, preds["Random forest"] * 100, lw=1, alpha=.8, label="Random forest forecast")
ax[0].set_ylim(-5, 5); ax[0].set_ylabel("%"); ax[0].legend(fontsize=8, loc="lower left")
ax[0].set_title("Forecast vs. actual, days the models never saw")
acc = scores["direction accuracy"].drop("Naive (predict 0)") * 100
ax[1].barh(acc.index, acc.values); ax[1].axvline(50, ls="--", c="gray", lw=1)
for i, v in enumerate(acc.values): ax[1].text(v + 0.5, i, f"{v:.0f}%", va="center")
ax[1].set_xlim(0, 70); ax[1].set_xlabel("Right direction (%)  — dashed = coin flip")
ax[1].set_title("How often each model got the direction right")
plt.tight_layout(); plt.savefig("eido_ml_forecast.png", dpi=150)
print("\nSaved eido_ml_scores.csv and eido_ml_forecast.png")
