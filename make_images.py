"""Creates three 1600x900 charts in images/ and results.csv."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm
from expiry.data import load, params, backtest
from expiry.models import simulate

df = load(); P = params(df); out = Path("images"); out.mkdir(exist_ok=True)
plt.style.use("dark_background")
plt.rcParams.update({"font.size": 14, "figure.figsize": (16, 9), "figure.dpi": 100})

def save(name, title):
    plt.title(title, fontsize=24, loc="left", pad=16)
    src = "SAMPLE DATA - NOT REAL" if P["source"] == "sample" else f"NIFTY 50, Yahoo Finance, to {P['date']}"
    plt.figtext(0.99, 0.01, src, ha="right", color="#ffb703", fontsize=16)
    plt.tight_layout(rect=(0, 0.03, 1, 1)); plt.savefig(out / name); plt.close()

S = simulate("bates", P["spot"], 5, 0.065, P, paths=400)
plt.plot(np.arange(len(S)) / 8, S, lw=0.6, alpha=0.3, color="#4cc9f0")
plt.xlabel("Trading days"); plt.ylabel("Index level")
save("1_paths.png", "400 simulated ways the next five days could go")

r = np.diff(np.log(df.Close.values))
plt.hist(r, 120, density=True, color="#4cc9f0", label="Observed daily returns")
x = np.linspace(r.min(), r.max(), 500)
plt.plot(x, norm.pdf(x, r.mean(), r.std()), color="#ffb703", lw=3, label="Normal curve")
plt.yscale("log"); plt.ylim(0.05); plt.legend(); plt.xlabel("Daily log return")
save("2_tails.png", "Daily returns against the normal curve")

res = backtest(df); res.to_csv("results.csv", index=False)
t = res.pivot(index="move", columns="model", values="predicted")
t["Observed"] = res.groupby("move")["observed"].first()
ax = plt.gca(); (t * 100).plot.bar(ax=ax, rot=0)
ax.set_xticklabels([f"Move over {m:.1%}" for m in t.index]); ax.set_xlabel(""); ax.set_ylabel("% of days")
save("3_backtest.png", "Predicted against observed frequency of big days")
print(res.to_string(index=False))
