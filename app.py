from typing import Literal
import numpy as np
from fastapi import FastAPI, Query
from fastapi.responses import FileResponse
from expiry.data import load, params
from expiry.models import simulate

app = FastAPI(title="NIFTY Expiry Risk Lab")
P = params(load())
R = 0.065  # assumed risk-free rate

@app.get("/")
def home():
    return FileResponse("static/index.html")

@app.get("/api/info")
def info():
    return P

@app.get("/api/simulate")
def run(strike: float = Query(gt=0), days: int = Query(1, ge=1, le=30),
        kind: Literal["call", "put"] = "call"):
    out = {}
    for m in ("gbm", "merton", "bates"):
        S = simulate(m, P["spot"], days, R, P)
        pay = np.maximum(S[-1] - strike if kind == "call" else strike - S[-1], 0)
        price = pay.mean() * np.exp(-R * days / 252)
        out[m] = dict(price=float(price), prob=float((pay > 0).mean()),
                      loss99=float(max(np.quantile(pay, 0.99) - price, 0)),
                      paths=S[:, :60].T.round(1).tolist())
    return out
