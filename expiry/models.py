"""GBM, Merton and Bates: simulation and one-step tail probabilities."""
import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm, poisson

DT = 1 / 252
N = np.arange(6)  # number of jumps considered per day

def bs_price(S, K, T, r, sigma, kind="call"):
    d1 = (np.log(S / K) + (r + sigma**2 / 2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    s = 1 if kind == "call" else -1
    return s * (S * norm.cdf(s * d1) - K * np.exp(-r * T) * norm.cdf(s * d2))

def _mixture(p, mu):
    sigma, lam, mj, sj = p
    w = poisson.pmf(N, lam * DT)
    return w, mu * DT + N * mj, np.sqrt(sigma**2 * DT + N * sj**2)

def fit_merton(returns):
    """Maximum likelihood fit of (sigma, jumps per year, jump mean, jump sd)."""
    x = np.asarray(returns)
    mu = x.mean() / DT
    def nll(p):
        w, m, s = _mixture(p, mu)
        return -np.log(norm.pdf(x[:, None], m, s) @ w + 1e-300).sum()
    res = minimize(nll, [x.std() * 15, 10, -0.005, 0.02], method="L-BFGS-B",
                   bounds=[(0.02, 1), (0.1, 60), (-0.08, 0.04), (0.005, 0.1)])
    return res.x

def ewma_var(returns, lam=0.94):
    v = np.var(returns[:60])
    for x in returns:
        v = lam * v + (1 - lam) * x * x
    return v / DT

def tail_prob(k, sigma, lam=0.0, mj=0.0, sj=0.01, mu=0.0):
    """P(|one-day log return| > k)."""
    w, m, s = _mixture((sigma, lam, mj, sj), mu)
    return float(w @ (norm.cdf(-k, m, s) + norm.sf(k, m, s)))

def simulate(model, S0, days, r, p, paths=20000, seed=7, steps_per_day=8):
    """Risk-neutral paths, shape (steps+1, paths)."""
    rng = np.random.default_rng(seed)
    n = days * steps_per_day
    dt = DT / steps_per_day
    sigma, lam, mj, sj = p["sigma"], 0.0, 0.0, 0.0
    if model != "gbm":
        sigma, lam, mj, sj = p["merton"]
    comp = lam * (np.exp(mj + sj**2 / 2) - 1)  # keeps the price a martingale
    v = np.full(paths, p["v0"] if model == "bates" else sigma**2)
    theta, kappa, xi, rho = sigma**2, p["kappa"], p["xi"], p["rho"]
    x = np.zeros((n + 1, paths))
    for i in range(n):
        z1, z2 = rng.standard_normal((2, paths))
        vp = np.maximum(v, 0)
        jumps = rng.poisson(lam * dt, paths)
        J = jumps * mj + np.sqrt(jumps) * sj * rng.standard_normal(paths)
        x[i + 1] = x[i] + (r - comp - vp / 2) * dt + np.sqrt(vp * dt) * z1 + J
        if model == "bates":
            v += kappa * (theta - vp) * dt + xi * np.sqrt(vp * dt) * (rho * z1 + np.sqrt(1 - rho**2) * z2)
    return S0 * np.exp(x)
