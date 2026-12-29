"""Simulated example: monthly series of a fictitious economy, January 2000 to December 2024."""
import numpy as np
import pandas as pd
R, T = np.random.default_rng(2024), 300
t = np.arange(T)
v = np.ones(T)                                                  # volatility in two regimes with GARCH inside
e = R.standard_normal((T, 6))
h = np.ones(T)
z = np.zeros(T)
for i in range(1, T):
    h[i] = .08 + .12 * z[i - 1] ** 2 + .80 * h[i - 1]
    z[i] = np.sqrt(h[i] * (1.9 if 96 <= i < 114 or 242 <= i < 256 else 1)) * R.standard_t(6) / np.sqrt(1.5)
oil = 3.6 + np.cumsum(.045 * z + .0015)                         # log price of oil, random walk
epu = np.zeros(T)
for i in range(1, T):
    epu[i] = .82 * epu[i - 1] + .28 * e[i, 0] + 2.2 * max(-.045 * z[i], 0)
epu = 4.6 + epu * .5
rate = 3 + 1.6 * np.sin(2 * np.pi * 1.3 * t / T) + np.convolve(e[:, 1], .9 ** np.arange(60))[:T] * .16      # smooth shift, stationary around it
o = oil - oil[0]
dp, dn = np.cumsum(np.maximum(np.diff(oil, prepend=oil[0]), 0)), np.cumsum(np.minimum(np.diff(oil, prepend=oil[0]), 0))
u, x = np.zeros(T), np.full(T, 2.)
for i in range(1, T):                                           # long-run relation with oil, asymmetric, break in 2012
    x[i] = 2 + .42 * dp[i] + .20 * dn[i] + .12 * (i >= 150)
    u[i] = .78 * u[i - 1] + .018 * e[i, 2]
exch = x + u
infl = 2.2 + 16 * np.convolve(np.diff(exch, prepend=exch[0]), .75 ** np.arange(24))[:T] + .35 * e[:, 3]
s = .04 * np.sin(2 * np.pi * t / 12) + .025 * np.cos(4 * np.pi * t / 12)
gdp = 5 + .0022 * t - .05 * (t >= 243) * np.exp(-(t - 243.) * .09 * (t >= 243)) + np.cumsum(.0035 * e[:, 4]) + .10 * (exch - exch.mean()) + s
stock = 6 + np.cumsum(.032 * (.35 * z + .94 * e[:, 5]) * np.sqrt(h) - .10 * np.diff(epu, prepend=epu[0]) + .004)
debt = 100 + np.cumsum(np.cumsum(.05 * R.standard_normal(T) + .001))                         # integrated of order two
d = pd.DataFrame(dict(month=pd.period_range("2000-01", periods=T, freq="M").strftime("%Ym%m"), exchange=np.exp(exch), oil=np.exp(oil), activity=100 * np.exp(gdp - 5), stocks=np.exp(stock), inflation=infl, interest=rate, uncertainty=np.exp(epu), debt=debt))
d.to_csv(__file__.replace("make_demo.py", "demo_series.csv"), index=False, float_format="%.5f")
print(d.describe().T.round(3))
