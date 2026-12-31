"""
Download daily EIDO and SPY closing prices for the EIDO project (free, no Yahoo login).

Setup (once, in Command Prompt or a notebook cell):
    pip install yfinance pandas
Run:
    python get_prices.py
Output: eido_spy_prices.csv  (Date, EIDO_Close, SPY_Close)
Then add the NAV column from the iShares EIDO page.
"""
import yfinance as yf
import pandas as pd

START, END = "2026-01-01", "2026-12-31"   # END is not included

# auto_adjust=False keeps the real closing price (NOT dividend-adjusted),
# which is what you compare to NAV.
data = yf.download(["EIDO", "SPY"], start=START, end=END, auto_adjust=False, progress=False)
close = data["Close"][["EIDO", "SPY"]].round(4)
close.columns = ["EIDO_Close", "SPY_Close"]
close.index = pd.to_datetime(close.index).date
close.index.name = "Date"
close = close.dropna()
close.to_csv("eido_spy_prices.csv")
print(close.head(), "\n...\n", close.tail())
print(f"\nSaved {len(close)} trading days to eido_spy_prices.csv")
