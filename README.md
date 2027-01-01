# Pricing Indonesia from New York: EIDO ETF in 2026

How well does the U.S.-traded iShares MSCI Indonesia ETF (EIDO) price Indonesian stocks while the Jakarta market is closed, and when would arbitrage pay after costs?

*Student project using real 2026 data. Educational, not investment advice. Arbitrage results are hypothetical; see [COMPLIANCE.md](COMPLIANCE.md) for assumptions, limitations and data use.*

![Premium/discount](charts/eido_premium.png)

## Key findings (250 trading days, Jan 2 – Dec 30, 2026)
- EIDO's closing price was on average **0.49%** away from NAV; the gap passed 1% on only 25 days.
- Gaps had a half-life of about **0.7 trading days**.
- About **half** of each gap reflected stale Jakarta prices (slope of next-day NAV return on today's premium: 0.53). Against iShares' unadjusted "Non-FV NAV," the slope rises to 0.66, so iShares' fair-value adjustment removes about a fifth of the apparent gap.
- Only **30%** of days showed a gap wider than the estimated 0.61% all-in cost of arbitrage.
- A machine learning fair-value model (logistic + linear regression, walk-forward tested) did **not** beat a simple baseline out of sample, consistent with an efficiently priced ETF.

## Files
| File | What it is |
|---|---|
| `eido_data.csv`, `eido_ml_data.csv` | Daily EIDO close, NAV, Non-FV NAV and SPY close for 2026 |
| `excel/EIDO_Project_2026_RealData.xlsx` | Excel model: premium/discount, price discovery, cost threshold, Green Book statistics, monthly view |
| `eido_analysis.py` | Reproduces the Excel results and runs a Monte Carlo simulation |
| `eido_ml.py` | Compares naive, linear, ridge and random forest forecasts with walk-forward testing |
| `train_eido_model.py`, `predict_eido.py`, `eido_model.joblib` | Trains, saves and uses the fair-value model |
| `get_prices.py` | Downloads EIDO and SPY closing prices with yfinance |
| `charts/eido_premium.png`, `charts/eido_ml_forecast.png` | Charts |

## How to run
```
pip install pandas numpy scipy scikit-learn matplotlib openpyxl joblib
python eido_analysis.py
python eido_ml.py
python train_eido_model.py
python predict_eido.py
```

## Data sources
- EIDO NAV, Non-FV NAV and shares outstanding: iShares fund data download (Dec 30, 2026)
- EIDO and SPY daily closes: Yahoo Finance (unadjusted closes)

## Limitations
Trading-cost inputs are estimates; daily closes hide intraday gaps; the Jakarta holiday list is incomplete; results cover one unusual stress year.

Built with Python, pandas, scikit-learn and Excel. AI tools assisted with code; all analysis choices and results were reviewed by the author.
