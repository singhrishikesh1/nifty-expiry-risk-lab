import numpy as np
from expiry.models import bs_price, simulate, tail_prob

P = dict(sigma=0.2, merton=[0.15, 10, -0.01, 0.02], v0=0.0225, kappa=4, xi=0.5, rho=-0.6)

def test_monte_carlo_matches_black_scholes():
    S = simulate("gbm", 100, 21, 0.05, P, paths=100000)
    mc = np.maximum(S[-1] - 100, 0).mean() * np.exp(-0.05 * 21 / 252)
    assert abs(mc - bs_price(100, 100, 21 / 252, 0.05, 0.2)) < 0.05

def test_discounted_price_is_martingale():
    for m in ("merton", "bates"):
        S = simulate(m, 100, 21, 0.05, P, paths=100000)
        assert abs(S[-1].mean() * np.exp(-0.05 * 21 / 252) - 100) < 0.1

def test_jumps_fatten_tails():
    assert tail_prob(0.03, 0.15, 10, -0.01, 0.02) > tail_prob(0.03, 0.15)
