"""What a series asks of a forecasting model: trend, unit root, season, memory, changing variance, nonlinearity, breaks, outliers, distribution, zeros, length, predictability.

Developed by Dr Merwan Roudane (merwanroudane920@gmail.com, https://github.com/merwanroudane).
"""
import numpy as np
import pandas as pd
from scipy import stats
from . import arima as am, desc, ur
from .fc import guerrero, seastest, strength


def entropy(x):
    """Predictability of Goerg (2013): 100 for a pure cycle, 0 for white noise. One minus the entropy of a smoothed spectrum."""
    x = np.asarray(x, float) - np.mean(x)
    n = len(x)
    if n < 8 or x.std() < 1e-14:
        return np.nan
    f = np.abs(np.fft.rfft(x)[1:]) ** 2
    m = max(1, int(np.sqrt(len(f)) / 2))
    f = np.convolve(np.pad(f, m, mode="reflect"), np.ones(2 * m + 1) / (2 * m + 1), "valid")
    p = f / f.sum()
    return float(100 * (1 + (p * np.log(np.maximum(p, 1e-300))).sum() / np.log(len(p))))


def supf(y, X, trim=.15, B=499, seed=1):
    """Largest break statistic over all dates, with the fixed-regressor bootstrap of Hansen (2000). Returns statistic, p-value, position, path."""
    n, k = X.shape
    a = max(int(trim * n), k + 2)
    if n < 2 * a + 4:
        return np.nan, np.nan, None, (np.array([]), np.array([]))
    pos = np.unique(np.linspace(a, n - a, min(n - 2 * a + 1, 120)).astype(int))
    q0, _ = np.linalg.qr(X)
    e = y - q0 @ (q0.T @ y)
    U = np.random.default_rng(seed).standard_normal((n, B)) * e[:, None]
    U = np.column_stack([e, U - q0 @ (q0.T @ U)])
    s0 = (U ** 2).sum(0)
    W = np.empty((len(pos), B + 1))
    for i, b in enumerate(pos):
        Z = X.copy()
        Z[b:] = 0
        Z = Z - q0 @ (q0.T @ Z)
        q, r = np.linalg.qr(Z)
        q = q[:, np.abs(np.diag(r)) > 1e-9 * np.abs(r).max()]
        g = ((q.T @ U) ** 2).sum(0)
        W[i] = g / ((s0 - g) / (n - 2 * k))
    s = W.max(0)
    return float(s[0]), float((1 + (s[1:] >= s[0]).sum()) / (B + 1)), int(pos[W[:, 0].argmax()]), (pos, W[:, 0])


def stationary(y, s):
    """The series after the logarithm, the seasonal mean and the differences that it needs. Returns the values and what was done."""
    done = []
    z = np.asarray(y, float)
    if (z > 0).all() and guerrero(z, s) < .4:
        z = np.log(z)
        done.append("logarithm")
    D = d = 0
    if s > 1 and len(z) > 3 * s:
        D = am.nsdiffs(z, s)[0]
        if D:
            z = z[s:] - z[:-s]
            done.append("seasonal difference")
    d = am.ndiffs(z)[0]
    for _ in range(d):
        z = np.diff(z)
    if d:
        done.append("first difference" if d == 1 else "second difference")
    return z, done, d, D


def arres(z, p=None):
    """Residuals of an autoregression chosen by AIC."""
    n = len(z)
    best = None
    top = min(8, n // 6)
    Y = z[top:]
    for q in range(0, top + 1):
        X = np.column_stack([np.ones(n - top)] + [z[top - i:n - i] for i in range(1, q + 1)])
        b = np.linalg.lstsq(X, Y, rcond=None)[0]
        e = Y - X @ b
        v = len(e) * np.log(max(e @ e, 1e-300) / len(e)) + 2 * (q + 1)
        if best is None or v < best[0]:
            best = (v, q, e, X, Y)
    return best[1:]


def check(y, s=1, seed=1):
    """Every question with its tests. found: the feature is there; need: which trait of the model answers it."""
    y = np.asarray(y, float)
    n = len(y)
    Q = []

    def add(q, test, null, stat, p, found, need, yes, no):
        Q.append(dict(Question=q, Test=test, null=null, stat=None if stat is None else float(stat), p=None if p is None else float(p), found=bool(found), need=need, text=yes if found else no))
    if np.ptp(y) < 1e-14:
        return dict(Q=Q, flat=True)
    mk = desc.mannkendall(y)
    add("Trend", "Mann-Kendall, corrected for autocorrelation", "No trend", mk["zc"], mk["pc"], mk["pc"] < .05, "trend", f"The series {'rises' if mk['slope'] > 0 else 'falls'} by about {abs(mk['slope']):.4g} each period.", "No lasting direction.")
    kp = am.ndiffs(y, "kpss")[1]
    st = [ur.t_adf(y, "ct" if mk["pc"] < .05 else "c")]
    d = am.ndiffs(y)[0]
    add("Unit root", "ADF", "Unit root", st[0]["stat"], st[0]["p"], (st[0]["p"] or 0) > .05, "trend", "Shocks last: the level wanders. Difference it, or use a model whose level moves.", "Shocks die out.")
    add("Unit root", "KPSS", "Stationary around a level", kp[0][1], kp[0][3], d > 0, "trend", f"{d} difference{'s' if d > 1 else ''} needed.", "No difference needed.")
    if s > 1 and n > 3 * s:
        ft, fs = strength(y, s)
        z = np.diff(y)
        g = [z[(np.arange(len(z)) + 1) % s == j] for j in range(s)]
        kw = stats.kruskal(*[v for v in g if len(v) > 1])
        a = seastest(z, s)
        add("Season", "Kruskal-Wallis on the changes", "All seasons alike", kw[0], kw[1], kw[1] < .05, "season", f"A season of length {s}. Strength {fs:.2f} of 1.", f"No season of length {s}.")
        add("Season", "Autocorrelation at the seasonal lag (M4 rule)", "None", None, None, a, "season", "The season is clear in the changes.", "Not beyond its band.")
        o = am.ocsb(y, s)
        if o is not None and np.isfinite(o[0]):
            add("Season", "Osborn, Chui, Smith and Birchenhall", "Seasonal unit root", o[0], None, o[0] > o[1], "season", "The season itself drifts: seasonal difference, or a model with a moving season.", "The season is stable.")
    z, done, _, _ = stationary(y, s)
    p, e, X, Y = arres(z)
    m = min(max(s, 10), len(z) // 4)
    lb = desc.depend(z, m)[0]
    add("Memory", f"Ljung-Box, {m} lags, after: {', '.join(done) or 'no change'}", "White noise", lb["stat"], lb["p"], lb["p"] < .05, None, "The past of the changes helps to forecast.", "The changes look like noise: a simple method is hard to beat.")
    vr = desc.runs(z)
    add("Memory", "Runs test", "Random order", vr["stat"], vr["p"], vr["p"] < .05, None, "Signs come in runs or alternate.", "The order looks random.")
    ar = desc.depend(e, min(4, len(e) // 10 + 1))[2]
    add("Changing variance", "ARCH LM on the errors of an autoregression", "Constant variance", ar["stat"], ar["p"], ar["p"] < .05, "vol", "Calm and turbulent times follow each other: the width of the intervals should change.", "The variance is steady.")
    if (y > 0).all():
        l = guerrero(y, s)
        add("Variance grows with the level", "Guerrero's λ of Box and Cox", None, l, None, l < .5, "scale", "Swings grow with the level: use logarithms or a multiplicative model.", "Swings do not grow with the level.")
    if len(z) > 40:
        try:
            L = desc.linearity(z, max(1, min(p, 3)))[0]
            for r in L:
                if r["name"].startswith(("Tsay", "Ter", "White", "Ramsey")):
                    add("Nonlinearity", r["name"], "Linear", r["stat"], r["p"], r["p"] < .05, "nonlin", "The past acts in a nonlinear way.", "No sign of nonlinearity.")
        except (np.linalg.LinAlgError, ValueError):
            pass
        if n > 80 and n < 3000:
            try:
                b = [r for r in desc.bds(e, 2, (1.,))][0]
                add("Nonlinearity", "BDS, dimension 2, on the errors of an autoregression", "Independent errors", b[2], b[3], b[3] < .05, "nonlin", "Something is left that a linear model does not see.", "Nothing is left after the linear model.")
            except (ValueError, np.linalg.LinAlgError):
                pass
    F, pf, at, path = supf(Y, X[:, :min(X.shape[1], 3)], seed=seed)
    b0 = n - len(Y)
    if at is not None:
        add("Break", "Largest F over all dates, bootstrap of Hansen", "Stable autoregression", F, pf, pf < .05, "breaks", "The dynamics changed. Give less weight to the old data, or use a model that changes.", "The dynamics are stable.")
    ols, adj = [], None
    try:
        w = np.log(y) if done[:1] == ["logarithm"] else y
        c = desc.chenliu(w - (_smean(w, s) if s > 1 and n > 3 * s else 0), 1 if d else 0)
        ols = [(int(q[0]), q[1], float(q[2]), float(q[3])) for q in c[0]]
    except Exception:
        pass
    sh = [q for q in ols if q[1] == "LS"]
    add("Outliers", "Chen and Liu, |t| > 3.5", None, len(ols) - len(sh), None, len(ols) > len(sh), "outliers", f"{len(ols) - len(sh)} unusual value{'s' if len(ols) - len(sh) != 1 else ''}: treat them, or use a model with heavy tails.", "No outliers.")
    add("Level shifts", "Chen and Liu, |t| > 3.5", None, len(sh), None, len(sh) > 0, "breaks", f"{len(sh)} lasting jump{'s' if len(sh) != 1 else ''} of the level.", "No jumps of the level.")
    jb = stats.jarque_bera(e)
    add("Distribution of the shocks", "Jarque-Bera", "Normal", jb[0], jb[1], jb[1] < .05, "tails", "Not normal: take the intervals from simulations or from past errors.", "Close to normal.")
    zr = float(np.mean(y == 0))
    if zr > .02:
        add("Zeros", "Share of zeros", None, zr, None, zr > .1, "zero", f"{100 * zr:.0f}% of the values are zero: methods for intermittent demand.", "Few zeros.")
    om = entropy(z)
    return dict(Q=Q, n=n, s=s, z=z, done=done, d=d, outs=ols, brk=None if at is None else (b0 + at, pf, b0 + path[0], path[1]), omega=om, omega0=entropy(y - np.polyval(np.polyfit(np.arange(n), y, 1), np.arange(n))), mk=mk, strength=strength(y, s), p=p, lam=guerrero(y, s) if (y > 0).all() else None, zero=zr, flat=False)


def _smean(y, s):
    x = y - np.convolve(np.pad(y, s, mode="edge"), np.ones(s) / s, "same")[s:-s]
    i = np.arange(len(y)) % s
    m = np.array([np.median(x[i == j]) for j in range(s)])
    return (m - m.mean())[i]


NEED = {"trend": "Trend or moving level", "season": "Season", "nonlin": "Nonlinear dynamics", "vol": "Changing variance", "breaks": "Changes of the model through time", "zero": "Zeros"}
# where to go when the model on the page does not contain the feature
GOTO = {"trend": "arima ets theta ucm", "season": "sarima ets tbats ucm", "nonlin": "setar star msar kernel", "vol": "garch gas tvpvar", "breaks": "ucm tvpar msar dma", "zero": "croston ingarch"}
