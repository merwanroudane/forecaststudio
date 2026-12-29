"""Value at risk and expected shortfall: 13 methods, one period ahead on past dates, and their tests.

Developed by Dr Merwan Roudane (merwanroudane920@gmail.com, https://github.com/merwanroudane).
"""
import numpy as np
from numba import njit
from scipy import optimize, stats
from . import garch as gh
from .base import ModelError

NAMES = {"hs": "Historical simulation", "brw": "Historical, recent days count more", "vwhs": "Historical, scaled by volatility", "norm": "Normal, moving window", "cf": "Cornish-Fisher", "rm": "RiskMetrics (EWMA)", "gn": "GARCH, normal", "gt": "GARCH, Student t",
         "gjr": "GJR-GARCH, skewed t", "fhs": "Filtered historical simulation", "evt": "GARCH with extreme value tail", "sav": "CAViaR, symmetric", "as": "CAViaR, asymmetric"}
SPEC = {"gn": ("garch", "norm"), "gt": ("garch", "std"), "gjr": ("gjr", "sstd")}


def fz0(y, v, e, a):
    """Joint loss of Fissler and Ziegel of degree zero (Patton, Ziegel and Chen 2019). v, e: below zero."""
    e = np.minimum(e, -1e-8)
    return -1. * (y <= v) * (v - y) / (a * e) + v / e + np.log(-e) - 1


def gpd(x, u):
    """Maximum likelihood of the exceedances over u: shape and scale."""
    z = x[x > u] - u
    if len(z) < 10:
        raise ModelError("Too few values in the tail.")
    m, s2 = z.mean(), z.var()
    x0 = [np.log(max(.5 * m * (m * m / s2 + 1), 1e-9)), np.clip(.5 * (1 - m * m / s2), -.4, .6)]

    def nl(p):
        b, k = np.exp(p[0]), p[1]
        w = 1 + k * z / b
        if (w <= 0).any() or k >= 1:
            return 1e10
        return len(z) * p[0] + (z.sum() / b if abs(k) < 1e-6 else (1 + 1 / k) * np.log(w).sum())
    r = optimize.minimize(nl, x0, method="Nelder-Mead", options=dict(maxiter=600))
    return float(r.x[1]), float(np.exp(r.x[0])), len(z)


def evtail(x, a, share=.1):
    """Quantile and mean beyond it for losses x at the small probability a."""
    u = np.quantile(x, 1 - max(share, 1.5 * a))
    k, b, m = gpd(x, u)
    n = len(x)
    v = u + (b / k * ((n / m * a) ** -k - 1) if abs(k) > 1e-6 else -b * np.log(n / m * a))
    k = min(k, .95)
    return v, (v + b - k * u) / (1 - k), k


@njit(cache=True)
def _cav(p, y, q0, kind):
    n = len(y)
    v = np.empty(n + 1)
    v[0] = q0
    for t in range(n):
        if kind == 0:
            v[t + 1] = p[0] + p[1] * v[t] + p[2] * abs(y[t])
        else:
            v[t + 1] = p[0] + p[1] * v[t] + p[2] * max(y[t], 0.) + p[3] * min(y[t], 0.)
        if not abs(v[t + 1]) < 1e6:
            v[t + 1] = -1e6
    return v


def caviar(y, a, kind, start=None, seed=1):
    """Engle and Manganelli (2004). Returns parameters and the path, the last value being the forecast."""
    q0 = float(np.quantile(y[:min(300, len(y))], a))
    k = 3 if kind == 0 else 4

    def f(p):
        v = _cav(p, y, q0, kind)[:-1]
        return float(np.mean((a - (y < v)) * (y - v)))
    if start is None:
        g = np.random.default_rng(seed)
        P = np.column_stack([g.uniform(-.3, .05, 1500) * abs(q0), g.uniform(.5, .98, 1500), -g.uniform(0, .8, 1500) if kind == 0 else g.uniform(-.4, .2, 1500)] + ([g.uniform(0, .8, 1500)] if kind else []))
        c = np.array([f(p) for p in P])
        S = P[np.argsort(c)[:4]]
    else:
        S = [start]
    b = min((optimize.minimize(f, s, method="Nelder-Mead", options=dict(maxiter=400 * k, xatol=1e-5, fatol=1e-9)) for s in S), key=lambda r: r.fun)
    v = _cav(b.x, y, q0, kind)
    i = y < v[:-1]
    r = float(np.mean(y[i] / v[:-1][i])) if i.sum() > 3 and (v[:-1][i] < 0).all() else 1.3
    return b.x, v, max(r, 1.001)


def cf(z, a):
    s, k = stats.skew(z), stats.kurtosis(z)
    f = lambda q: q + (q * q - 1) * s / 6 + (q ** 3 - 3 * q) * k / 24 - (2 * q ** 3 - 5 * q) * s * s / 36
    p = np.linspace(a / 200, a, 100)
    return f(stats.norm.ppf(a)), f(stats.norm.ppf(p)).mean()


def forecasts(y, a, keys, first, W=500, every=60, lam=.94, cb=lambda v: None):
    """VaR and ES of the next period at every date from first on; the last row is the forecast after the sample. y: returns, losses below zero."""
    n = len(y)
    T = np.arange(first, n + 1)
    out, info = {}, {}
    todo = [k for k in keys if k in NAMES]
    y1 = np.r_[y, 0.]

    def add(k, v, e):
        out[k] = np.minimum(v, -1e-8), np.minimum(np.minimum(e, v), -1e-8)
    h = np.empty(n + 1)
    h[0] = y[:50].var()
    for t in range(n):
        h[t + 1] = lam * h[t] + (1 - lam) * y[t] ** 2
    sg = np.sqrt(h)
    need = [k for k in todo if k in ("hs", "brw", "vwhs", "norm", "cf")]
    if need:
        R = {k: np.empty((len(T), 2)) for k in need}
        for i, t in enumerate(T):
            z = y[max(0, t - W):t]
            m = len(z)
            if "hs" in R:
                q = np.quantile(z, a)
                R["hs"][i] = q, z[z <= q].mean()
            if "brw" in R:
                w = .99 ** np.arange(m - 1, -1, -1)
                w /= w.sum()
                o = np.argsort(z)
                c = np.cumsum(w[o])
                j = np.searchsorted(c, a)
                R["brw"][i] = z[o[j]], (w[o[:j + 1]] @ z[o[:j + 1]]) / c[j]
            if "vwhs" in R:
                x = z / sg[t - m:t] * sg[t]
                q = np.quantile(x, a)
                R["vwhs"][i] = q, x[x <= q].mean()
            if "norm" in R:
                R["norm"][i] = z.mean() + z.std(ddof=1) * stats.norm.ppf(a), z.mean() - z.std(ddof=1) * stats.norm.pdf(stats.norm.ppf(a)) / a
            if "cf" in R:
                s = z.std(ddof=1)
                q, e = cf((z - z.mean()) / s, a)
                R["cf"][i] = z.mean() + s * q, z.mean() + s * e
        for k, v in R.items():
            add(k, v[:, 0], v[:, 1])
    if "rm" in todo:
        z = stats.norm.ppf(a)
        add("rm", sg[T] * z, -sg[T] * stats.norm.pdf(z) / a)
    cb(.1)
    G = {k for k in todo if k in SPEC} | ({"gjr"} if {"fhs", "evt"} & set(todo) else set())
    N = len(G) + len({"sav", "as"} & set(todo))
    for i, k in enumerate(sorted(G)):
        mod, dist = SPEC[k]
        kw = dict(model=mod, dist=dist, ar=0)
        r = gh.rolling(y1, kw, first, every, False, probs=(a,), cb=lambda v, i=i: cb(.1 + .9 * (i + v) / max(N, 1)))
        v, e = r["pr"][a]
        if k in todo:
            add(k, v[T], e[T])
        info[k] = r
        if k == "gjr" and {"fhs", "evt"} & set(todo):
            mu, sd = r["mu"], np.sqrt(r["h"])
            A, B = {"fhs": np.empty((n + 1, 2)), "evt": np.empty((n + 1, 2))}, r["b"]
            xi = []
            for j, (t0, b) in enumerate(B):
                t1 = B[j + 1][0] if j + 1 < len(B) else n + 1
                g = gh.Garch(y[:t0], **kw)
                l, er, hh, _ = g.run(b)
                z = (er / np.sqrt(hh))[-max(W, 1000):]
                q = np.quantile(z, a)
                A["fhs"][t0:t1] = np.column_stack([mu[t0:t1] + sd[t0:t1] * q, mu[t0:t1] + sd[t0:t1] * z[z <= q].mean()])
                try:
                    q1, e1, x1 = evtail(-z, a)
                    xi.append(x1)
                except ModelError:
                    q1, e1 = -q, -z[z <= q].mean()
                A["evt"][t0:t1] = np.column_stack([mu[t0:t1] - sd[t0:t1] * q1, mu[t0:t1] - sd[t0:t1] * e1])
            for f in ("fhs", "evt"):
                if f in todo:
                    add(f, A[f][T, 0], A[f][T, 1])
            info["xi"] = xi
    for c, k in enumerate([k for k in ("sav", "as") if k in todo]):
        kind = int(k == "as")
        v, e = np.empty(len(T)), np.empty(len(T))
        b = None
        q0 = float(np.quantile(y[:min(300, first)], a))
        st = list(range(first, n + 1, max(every, 100)))
        for j, t0 in enumerate(st):
            b, _, r = caviar(y[:t0], a, kind, b)
            t1 = st[j + 1] if j + 1 < len(st) else n + 1
            p = _cav(b, y[:min(t1, n)], q0, kind)
            v[t0 - first:t1 - first] = p[t0:t1]
            e[t0 - first:t1 - first] = r * p[t0:t1]
            cb(.1 + .9 * (len(G) + c + (j + 1) / len(st)) / max(N, 1))
        add(k, v, e)
        info[k] = b
    if len(out) > 2:
        out["mean"] = np.mean([v[0] for v in out.values()], 0), np.mean([v[1] for v in out.values()], 0)
    return T, out, info


def calib(y, v, e, a):
    """Nolde and Ziegel (2017): both parts of the identification function have mean zero."""
    I = y <= v
    V = np.column_stack([a - I, e - v + I * (v - y) / a])
    m = V.mean(0)
    s = float(len(y) * m @ np.linalg.pinv(V.T @ V / len(y)) @ m)
    return s, float(stats.chi2.sf(s, 2))


def hill(x, k):
    z = np.sort(x)[::-1]
    return 1 / np.mean(np.log(z[:k] / z[k]))


def light(k, n=250, p=.01):
    """Traffic light of the Basel Committee: zone and multiplier."""
    c = stats.binom.cdf(k, n, p)
    add = {5: .4, 6: .5, 7: .65, 8: .75, 9: .85}
    return ("Green", 3.) if c < .95 else ("Yellow", 3 + add.get(k, .85)) if c < .9999 else ("Red", 4.)


def dqsim(I, v, p, L=4, B=499, seed=1):
    """Dynamic quantile test with a p-value from simulated hits: the asymptotic law is poor when few cases are expected."""
    s = gh.dq(I, v, p, L)[0]
    if not np.isfinite(s):
        return s, np.nan
    g = np.random.default_rng(seed)
    d = [gh.dq(g.random(len(I)) < p, v, p, L)[0] for _ in range(B)]
    d = np.nan_to_num(np.array(d), nan=0.)
    return s, float((1 + (d >= s).sum()) / (B + 1))
