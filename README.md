# NIFTY Expiry Risk Lab

A study of how well stochastic models judge the risk of big NIFTY 50 moves.

## What it does
- Simulates possible index paths up to option expiry.
- Compares three models:
  - **GBM:** smooth price movement with constant volatility.
  - **Merton:** adds sudden price jumps.
  - **Bates:** adds jumps and changing volatility.
- Checks predicted chances of big daily moves against past data.
- Shows the results through a web dashboard and charts.

## Built with
Python, NumPy, SciPy, pandas, FastAPI and Matplotlib.

## Limitations
- Some Bates model settings are assumed.
- Results are not compared with real option prices.
- It is a research project, not trading advice.
