# NIFTY Expiry Risk Lab

How well do stochastic models judge the risk of a big NIFTY move before option expiry?

## Models
| Model | Idea | Equation |
|---|---|---|
| GBM | Smooth moves, constant volatility | dS/S = μ dt + σ dW |
| Merton | GBM plus sudden jumps | adds (e^J − 1) dN |
| Bates | Jumps plus changing volatility | dv = κ(θ − v) dt + ξ√v dZ |

W and Z are correlated Brownian motions, N is a Poisson process.

## Run it (Windows PowerShell)
    py -m venv .venv
    .venv\Scripts\python -m pip install -r requirements.txt
    .venv\Scripts\python -m expiry.data
    .venv\Scripts\python -m pytest
    .venv\Scripts\python make_images.py
    .venv\Scripts\python -m uvicorn app:app
Open http://127.0.0.1:8000. On macOS or Linux use `python3` and `.venv/bin/python`.
To try it offline: `python -m expiry.data --sample` (made-up prices).

## How it works
1. `expiry/data.py` downloads daily closes and fits Merton by maximum likelihood.
2. `expiry/models.py` simulates the price paths.
3. The backtest predicts each day using only earlier days, refitting quarterly.
4. `app.py` serves the API and `static/index.html` is the dashboard.
5. `make_images.py` draws the charts and writes `results.csv`.

A lower Brier score in `results.csv` means better probability forecasts.

## Limitations
- Heston settings (κ, ξ, ρ) are assumed, not calibrated.
- Model prices are not compared with market option prices.
- Parameters come from past returns, not from option-implied (risk-neutral) values.
- The backtest's "Bates-style" model is a one-day approximation: jumps with recent volatility.
- It uses daily closes, so it says nothing about intraday risk.
- The risk-free rate is fixed at 6.5%.

Research project only. Not trading advice.
