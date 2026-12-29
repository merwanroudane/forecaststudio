"""Criteria and tests of forecasts, combinations, exponential smoothing as a rival."""
import numpy as np
from numba import njit
from scipy import optimize, special, stats

CRIT = ("Mean error", "RMSE", "MAE", "Median absolute error", "Mean % error", "MAPE, %", "Symmetric MAPE, %", "MASE", "RMSSE", "Theil U1", "Theil U2", "Bias share", "Variance share", "Covariance share", "Correlation", "Right direction, %")


def criteria(y, f, last, sa=np.nan, ss=np.nan):
    """y: actual, f: forecast, last: last value known when the forecast was made. sa, ss: scales of MASE and RMSSE (mean absolute and mean squared error of the naive forecast in the sample)."""
    i = np.isfinite(y) & np.isfinite(f) & np.isfinite(last)
    y, f, l = y[i], f[i], last[i]
    n = len(y)
    if n < 1:
        return {k: np.nan for k in CRIT}
    e = y - f
    m = np.mean(e ** 2)
    pc = 100 * e / y if (np.abs(y) > 1e-12).all() else np.full(n, np.nan)
    q = np.abs(y) + np.abs(f)
    sy, sf = y.std(), f.std()
    r = float(np.corrcoef(y, f)[0, 1]) if sy > 1e-14 and sf > 1e-14 and n > 2 else np.nan
    with np.errstate(all="ignore"):
        u2 = np.sqrt(np.sum((e / l) ** 2) / np.sum(((y - l) / l) ** 2)) if (np.abs(l) > 1e-12).all() else np.nan
    rr = 0. if np.isnan(r) else r
    d = np.sign(y - l) == np.sign(f - l)
    return {"Mean error": e.mean(), "RMSE": np.sqrt(m), "MAE": np.abs(e).mean(), "Median absolute error": np.median(np.abs(e)), "Mean % error": pc.mean(), "MAPE, %": np.abs(pc).mean(), "Symmetric MAPE, %": 200 * np.mean(np.abs(e) / np.where(q > 0, q, np.nan)),
            "MASE": np.abs(e).mean() / sa, "RMSSE": np.sqrt(m / ss), "Theil U1": np.sqrt(m) / (np.sqrt(np.mean(y ** 2)) + np.sqrt(np.mean(f ** 2))), "Theil U2": u2,
            "Bias share": (f.mean() - y.mean()) ** 2 / m if m > 0 else np.nan, "Variance share": (sf - sy) ** 2 / m if m > 0 else np.nan, "Covariance share": 2 * (1 - rr) * sf * sy / m if m > 0 else np.nan,
            "Correlation": r, "Right direction, %": 100 * d.mean()}


def crps(y, m, s):
    """Continuous ranked probability score of a normal forecast."""
    z = (y - m) / s
    return s * (z * (2 * stats.norm.cdf(z) - 1) + 2 * stats.norm.pdf(z) - 1 / np.sqrt(np.pi))


def winkler(y, lo, hi, a):
    """Interval score: width plus a penalty for values outside."""
    return (hi - lo) + 2 / a * (np.maximum(lo - y, 0) + np.maximum(y - hi, 0))


def _lrv(d, h):
    n = len(d)
    m = d - d.mean()
    v = m @ m / n
    for l in range(1, min(h, n)):
        v += 2 * (1 - l / h) * (m[l:] @ m[:-l]) / n
    return v


# ================================================================ two forecasts
def clarkwest(y, f1, f2, h=1):
    """Clark and West (2007): model 1 is nested in model 2. One-sided."""
    a = (y - f1) ** 2 - ((y - f2) ** 2 - (f1 - f2) ** 2)
    v = _lrv(a, max(h, 1))
    if len(a) < 8 or v <= 0:
        return np.nan, np.nan
    s = a.mean() / np.sqrt(v / len(a))
    return float(s), float(stats.norm.sf(s))


def giacomini(d, h=1):
    """Giacomini and White (2006): can the last loss difference tell which forecast will be better?"""
    x = d[h:]
    Z = np.column_stack([np.ones(len(x)), d[:-h]])
    n = len(x)
    if n < 10:
        return np.nan, np.nan
    G = Z * x[:, None]
    g = G.mean(0)
    S = G.T @ G / n
    for l in range(1, h):
        A = G[l:].T @ G[:-l] / n * (1 - l / h)
        S += A + A.T
    try:
        s = float(n * g @ np.linalg.solve(S, g))
    except np.linalg.LinAlgError:
        return np.nan, np.nan
    return s, float(stats.chi2.sf(s, 2))


def encompass(e1, e2, h=1):
    """Harvey, Leybourne and Newbold (1998): forecast 1 contains all the information of forecast 2."""
    d = (e1 - e2) * e1
    n = len(d)
    v = _lrv(d, h)
    if n < 5 or v <= 0:
        return np.nan, np.nan
    s = d.mean() / np.sqrt(v / n) * np.sqrt(max(n + 1 - 2 * h + h * (h - 1) / n, .1) / n)
    return float(s), float(stats.t.sf(s, n - 1))


def direction(y, f, l):
    """Pesaran and Timmermann (1992): the forecasts tell the direction better than chance."""
    a, b = y > l, f > l
    n = len(y)
    p, py, pf = np.mean(a == b), a.mean(), b.mean()
    q = py * pf + (1 - py) * (1 - pf)
    v = q * (1 - q) / n
    w = ((2 * py - 1) ** 2 * pf * (1 - pf) + (2 * pf - 1) ** 2 * py * (1 - py)) / n + 4 * py * pf * (1 - py) * (1 - pf) / n ** 2
    if v - w <= 1e-14:
        return p, np.nan, np.nan
    s = (p - q) / np.sqrt(v - w)
    return float(p), float(s), float(stats.norm.sf(s))


def unbiased(y, f, h=1):
    """Mean error zero, and Mincer and Zarnowitz (1969): intercept 0 and slope 1, with standard errors for overlapping horizons."""
    e = y - f
    n = len(e)
    v = _lrv(e, h)
    t = e.mean() / np.sqrt(v / n) if v > 0 else np.nan
    o = [("Mean error of zero", float(t), float(2 * stats.t.sf(abs(t), n - 1)))]
    if np.ptp(f) > 1e-12 and n > 5:
        c = f.mean()
        X = np.column_stack([np.ones(n), f - c])
        G = np.linalg.inv(X.T @ X)
        b = G @ X.T @ y
        U = X * (y - X @ b)[:, None]
        S = U.T @ U
        for l in range(1, h):
            A = U[l:].T @ U[:-l] * (1 - l / h)
            S += A + A.T
        V = G @ S @ G * n / (n - 2)
        q = b - np.array([c, 1.])
        w = float(q @ np.linalg.pinv(V) @ q) / 2
        o.append((f"Mincer and Zarnowitz, slope {b[1]:.3f}", w, float(stats.f.sf(w, 2, n - 2))))
    return o


# ================================================================ many forecasts
def mcs(L, B=1999, block=0, seed=1):
    """Model confidence set of Hansen, Lunde and Nason (2011), range statistic replaced by the largest t. L: losses, periods x models. Returns the p-value of each model."""
    n, k = L.shape
    rng = np.random.default_rng(seed)
    b = block or max(2, int(np.ceil(n ** (1 / 3))))
    p = np.zeros(k)
    I = np.empty((B, n), int)
    for i in range(B):                                       # stationary bootstrap
        s = rng.random(n) < 1 / b
        s[0] = True
        u = rng.integers(0, n, n)
        j = np.flatnonzero(s)
        a = j[np.cumsum(s) - 1]
        I[i] = (u[a] + np.arange(n) - a) % n
    M = L.mean(0)
    BM = np.array([L[i].mean(0) for i in I])
    live, top = list(range(k)), 0.
    while len(live) > 1:
        m, bm = M[live], BM[:, live]
        d = m - m.mean()
        bd = bm - bm.mean(1)[:, None] - d
        s = np.sqrt(np.maximum((bd ** 2).mean(0), 1e-300))
        t = d / s
        T = (bd / s).max(1)
        j = int(np.argmax(t))
        top = max(top, float((T >= t[j]).mean()))
        p[live[j]] = top
        live.pop(j)
    p[live[0]] = 1.
    return p


def combine(A, F, h=1, first=8, trim=.2):
    """Combinations built only with the errors known when each forecast was made. F: periods x models. Returns name -> forecasts."""
    n, k = F.shape
    o = {"Mean of the forecasts": F.mean(1), "Median of the forecasts": np.median(F, 1)}
    if k >= 4:
        o["Trimmed mean"] = stats.trim_mean(F, trim, axis=1)
    iv, gr = o["Mean of the forecasts"].copy(), o["Mean of the forecasts"].copy()
    W = np.full((n, k), 1 / k)
    for t in range(n):
        j = t - h + 1                                        # targets already observed
        if j < first:
            continue
        m = ((A[:j, None] - F[:j]) ** 2).mean(0)
        w = 1 / np.maximum(m, 1e-300)
        W[t] = w / w.sum()
        iv[t] = F[t] @ W[t]
        if j >= max(first, 3 * k):                           # weights that are not negative and sum to one
            w, _ = optimize.nnls(np.vstack([F[:j], 1e4 * np.abs(F).mean() * np.ones(k)]), np.r_[A[:j], 1e4 * np.abs(F).mean()])
            gr[t] = F[t] @ (w / w.sum()) if w.sum() > 0 else iv[t]
    o["Weights from past errors (Bates and Granger)"] = iv
    o["Regression weights (Granger and Ramanathan)"] = gr
    return o, W


def berkowitz(z):
    """Berkowitz (2001): transformed forecasts are independent standard normal. Likelihood ratio with 3 restrictions."""
    x, y = z[:-1], z[1:]
    X = np.column_stack([np.ones(len(x)), x])
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    u = y - X @ b
    s = u @ u / len(u)
    a = -.5 * len(u) * (np.log(s) + 1)
    c = -.5 * (y @ y)
    r = 2 * (a - c)
    return float(r), float(stats.chi2.sf(max(r, 0), 3))


def coverage(I, a):
    """Kupiec (1995) and Christoffersen (1998): share outside an interval and independence of the misses."""
    from .garch import kupiec
    return kupiec(I, a)


# ================================================================ exponential smoothing
@njit(cache=True)
def _hw(y, s, a, b, g, ph, l0, b0, S0):
    n = len(y)
    f = np.empty(n)
    l, t = l0, b0
    S = S0.copy()
    for i in range(n):
        k = i % s
        f[i] = l + ph * t + S[k]
        e = y[i] - f[i]
        l = l + ph * t + a * e
        t = ph * t + a * b * e
        S[k] += g * (1 - a) * e
    return f, l, t, S


class Smooth:
    """Additive exponential smoothing: level, trend (none, linear, damped), season. Chosen by the corrected Akaike criterion."""

    def __init__(self, y, s=1):
        y = np.asarray(y, float)
        self.s = s = s if s > 1 and len(y) >= 2 * s + 3 else 1
        n = len(y)
        best = None
        if s > 1:
            m = np.array([y[i * s:(i + 1) * s].mean() for i in range(min(3, n // s))])
            S1 = np.mean([y[i * s:(i + 1) * s] - m[i] for i in range(len(m))], 0)
            S1 -= S1.mean()
            T1 = (m[-1] - m[0]) / max(len(m) - 1, 1) / s if len(m) > 1 else 0.
            L1 = m[0] - T1 * (s + 1) / 2
        else:
            S1, T1, L1 = np.zeros(1), (y[min(9, n - 1)] - y[0]) / min(9, n - 1), y[0]
        lg = special.expit
        sc = y.std() + 1e-12
        for tr in ("N", "A", "D"):
            def par(z):
                a = .999 * lg(z[0])
                i = 1
                b = ph = t = g = 0.
                if tr != "N":
                    b, i = .999 * lg(z[1]), 2
                    ph = 1.
                    if tr == "D":
                        ph, i = .8 + .18 * lg(z[2]), 3
                    t = T1 + sc * z[i]
                    i += 1
                l = L1 + sc * z[i]
                if s > 1:
                    g = .999 * lg(z[i + 1])
                return a, b, g, ph, l, t
            k = {"N": 2, "A": 4, "D": 5}[tr] + (s > 1)
            z0 = np.zeros(k)
            z0[0] = -.5
            if tr != "N":
                z0[1] = -2.
            if s > 1:
                z0[-1] = -2.
            f = lambda z: np.log(np.mean((y - _hw(y, s, *par(z), S1)[0]) ** 2) + 1e-300)
            r = optimize.minimize(f, z0, method="BFGS", options=dict(maxiter=80, gtol=1e-4))
            q = k + 1 + (s - 1 if s > 1 else 0)
            v = n * r.fun + 2 * q + (2 * q * (q + 1) / (n - q - 1) if n > q + 1 else np.inf)
            if best is None or v < best[0]:
                best = v, tr, par(r.x), q
        self.tr, self.par, self.S1 = best[1], best[2], S1
        fit = _hw(y, s, *self.par, S1)[0]
        self.sigma2 = float(((y - fit) ** 2).sum() / max(n - best[3], 1))
        self.y = y

    def renew(self, y, X=None, shift=0):
        import copy
        m = copy.copy(self)
        m.y = np.asarray(y, float)
        if shift:                                            # another start: keep the weights, find the state again
            n = Smooth.__new__(Smooth)
            return Smooth(y, self.s)
        return m

    def forecast(self, H, Xf=None):
        a, b, g, ph, *_ = self.par
        _, l, t, S = _hw(self.y, self.s, *self.par, self.S1)
        n = len(self.y)
        h = np.arange(1, H + 1)
        c = np.cumsum(ph ** h) if self.tr != "N" else np.zeros(H)
        f = l + c * t + S[(n + h - 1) % self.s]
        w = a + a * b * c + (g * (1 - a) * (h % self.s == 0) if self.s > 1 else 0)
        return f, np.sqrt(self.sigma2 * np.r_[1., 1 + np.cumsum(w ** 2)[:-1]])

    def label(self):
        return "Exponential smoothing, " + {"N": "level", "A": "trend", "D": "damped trend"}[self.tr] + (" and season" if self.s > 1 else "")


def theta(y, s, H):
    """Theta method (Assimakopoulos and Nikolopoulos 2000), with a seasonal adjustment by means when there is a season."""
    n = len(y)
    x, S = y, np.zeros(max(s, 1))
    if s > 1 and n >= 2 * s:
        c = np.convolve(y, np.r_[.5, np.ones(s - 1), .5] / s if s % 2 == 0 else np.ones(s) / s, "valid")
        o = (n - len(c)) // 2
        d = y[o:o + len(c)] - c
        S = np.array([d[(np.arange(len(c)) + o) % s == j].mean() for j in range(s)])
        S -= S.mean()
        x = y - S[np.arange(n) % s]
    b = np.polyfit(np.arange(n), x, 1)[0] / 2
    f = lambda a: np.mean((x[1:] - _ses(x, a)[0][:-1]) ** 2)
    a = optimize.minimize_scalar(f, bounds=(.01, .999), method="bounded").x
    l = _ses(x, a)[0][-1]
    h = np.arange(1, H + 1)
    return l + b * (h - 1 + (1 - (1 - a) ** n) / a) + S[(n + h - 1) % max(s, 1)]


@njit(cache=True)
def _ses(x, a):
    l = np.empty(len(x))
    l[0] = x[0]
    for i in range(1, len(x)):
        l[i] = a * x[i] + (1 - a) * l[i - 1]
    return l, a
