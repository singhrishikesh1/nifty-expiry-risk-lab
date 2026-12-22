"""Load NIFTY 50 daily closes, fit parameters, run the walk-forward backtest."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from .models import DT, ewma_var, fit_merton, tail_prob

CSV = Path(__file__).resolve().parent.parent / "data" / "nifty.csv"
# Heston terms are assumed, not calibrated (no option chain data yet)
HESTON = dict(kappa=4.0, xi=0.5, rho=-0.6)

def download():
    import yfinance as yf
    df = yf.download("^NSEI", start="2015-01-01", auto_adjust=True, progress=False)
    if df.empty:
        raise SystemExit("Download failed. Check your connection and try again.")
    out = df["Close"].squeeze().dropna().rename("Close").reset_index()
    out["source"] = "yahoo"
    return out

def sample():
    """Made-up prices so the app can be tried offline. Never publish results from these."""
    rng = np.random.default_rng(1)
    r = rng.standard_t(4, 2500) * 0.007 + 0.0003
    return pd.DataFrame({"Date": pd.bdate_range("2016-01-01", periods=2500),
                         "Close": 8000 * np.exp(np.cumsum(r)), "source": "sample"})

def load():
    if not CSV.exists():
        raise SystemExit("No data. Run: python -m expiry.data  (or add --sample)")
    return pd.read_csv(CSV, parse_dates=["Date"])

def params(df):
    r = np.diff(np.log(df.Close.values))
    m = fit_merton(r[-1250:])
    total = m[0]**2 + m[1] * (m[2]**2 + m[3]**2)
    return dict(spot=float(df.Close.iloc[-1]), date=str(df.Date.iloc[-1].date()),
                source=df.source.iloc[0], sigma=float(r[-250:].std() / DT**0.5),
                merton=[float(a) for a in m],
                v0=float(m[0]**2 * ewma_var(r[-500:]) / total), **HESTON)

def backtest(df, thresholds=(0.01, 0.015, 0.02), window=750):
    """Each day is predicted using only earlier days."""
    r = np.diff(np.log(df.Close.values))
    if len(r) <= window + 100:
        raise SystemExit("Need at least 850 days of data.")
    rows = []
    for t in range(window, len(r)):
        past = r[t - window:t]
        if (t - window) % 63 == 0:  # refit every quarter
            s, lam, mj, sj = fit_merton(past)
        scale = ewma_var(past[-250:]) / (s**2 + lam * (mj**2 + sj**2))
        for k in thresholds:
            hit = float(abs(r[t]) > k)
            preds = {"GBM": tail_prob(k, past[-250:].std() / DT**0.5),
                     "Merton": tail_prob(k, s, lam, mj, sj),
                     "Bates-style": tail_prob(k, s * scale**0.5, lam, mj, sj)}
            rows += [(k, name, p, hit, (p - hit)**2) for name, p in preds.items()]
    out = pd.DataFrame(rows, columns=["move", "model", "predicted", "observed", "brier"])
    return out.groupby(["move", "model"], sort=False).mean().reset_index()

if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--sample", action="store_true")
    df = sample() if a.parse_args().sample else download()
    CSV.parent.mkdir(exist_ok=True)
    df.to_csv(CSV, index=False)
    print(f"Saved {len(df)} rows to {CSV}")
