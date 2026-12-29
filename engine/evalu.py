"""Evaluation of any set of forecasts: tests of superior accuracy, stability of the ranking, rationality, densities, events, economic value.

Hansen (2005), White (2000), Romano and Wolf (2005), Giacomini and Rossi (2010), Elliott, Komunjer and Timmermann (2005), Patton and Timmermann (2012), Ehm, Gneiting, Jordan and Krüger (2016), Dimitriadis, Gneiting and Jordan (2021), Knüppel (2015), Amisano and Giacomini (2007), Anatolyev and Gerko (2005), Henriksson and Merton (1981), Fair and Shiller (1990), Richardson (2000), Ledoit and Wolf (2008), Campbell and Thompson (2008).

Developed by Dr Merwan Roudane (merwanroudane920@gmail.com, https://github.com/merwanroudane).
"""
import numpy as np
from scipy import optimize, stats
from .fceval import _lrv

LOSS = {"sq": "Squared error", "abs": "Absolute error", "pct": "Absolute percentage error", "lin": "Lin-lin (asymmetric absolute)", "quad": "Quad-quad (asymmetric squared)", "linex": "Linex", "qlike": "QLIKE (volatility)", "hub": "Huber"}


def loss(y, f, how="sq", a=.5, s=None):
    """a: weight of errors above zero (the forecast was too low) in the asymmetric losses."""
    e = y - f
    if how == "sq":
        return e ** 2
    if how == "abs":
        return np.abs(e)
    if how == "pct":
        return 100 * np.abs(e / y)
    if how == "lin":
        return 2 * np.where(e > 0, a, 1 - a) * np.abs(e)
    if how == "quad":
        return 2 * np.where(e > 0, a, 1 - a) * e ** 2
    if how == "qlike":
        r = y / f
        return r - np.log(r) - 1
    s = s or np.nanstd(y) or 1.
    if how == "linex":
        c = np.log(a / (1 - a)) or 1e-6
        u = np.clip(c * e / s, -50, 50)
        return 2 * (np.exp(u) - u - 1) / c ** 2 * s ** 2
    k = 1.345 * s / 2
    return np.where(np.abs(e) <= k, e ** 2, 2 * k * np.abs(e) - k ** 2)


def boot(n, B, b, rng):
    """Rows of the stationary bootstrap of Politis and Romano (1994), mean block b."""
    I = np.empty((B, n), int)
    I[:, 0] = rng.integers(0, n, B)
    N = rng.random((B, n)) < 1 / b
    U = rng.integers(0, n, (B, n))
    for t in range(1, n):
        I[:, t] = np.where(N[:, t], U[:, t], (I[:, t - 1] + 1) % n)
    return I


def blk(D):
    """Mean block length by the rule of Politis and White (2004), largest over the columns."""
    n = len(D)
    r = 1.
    for d in np.atleast_2d(D.T):
        x = d - d.mean()
        v = x @ x / n
        if v <= 0:
            continue
        K = max(5, int(np.sqrt(np.log10(n))))
        M = min(int(np.ceil(np.sqrt(n))) + K, n // 3)
        g = np.array([x[k:] @ x[:n - k] / n for k in range(M + 1)])
        small = np.abs(g[1:] / v) < 2 * np.sqrt(np.log10(n) / n)
        m = next((i for i in range(len(small)) if small[i:i + K].all()), len(small))
        m = min(2 * max(m, 1), M)
        k = np.arange(-m, m + 1)
        w = np.minimum(1, 2 * (1 - np.abs(k) / m))
        G = (w * np.abs(k) * g[np.abs(k)]).sum()
        S = 2 * (w * g[np.abs(k)]).sum() ** 2
        if S > 0:
            r = max(r, (2 * G ** 2 / S * n) ** (1 / 3))
    return float(min(r, np.ceil(min(3 * np.sqrt(n), n / 3))))


def spa(L0, L, B=2000, b=None, seed=1):
    """Is any rival better than the benchmark? White's reality check, Hansen's SPA with its three p-values, and the stepwise set of Romano and Wolf."""
    D = L0[:, None] - L
    n, k = D.shape
    b = b or blk(D)
    I = boot(n, B, b, np.random.default_rng(seed))
    m = D.mean(0)
    Z = np.array([D[i].mean(0) for i in I]) - m
    w = np.sqrt(np.maximum(n * (Z ** 2).mean(0), 1e-300))
    t = np.sqrt(n) * m / w
    R = np.sqrt(n) * Z
    rc = float((R.max(1) >= np.sqrt(n) * m.max()).mean())
    T = max(t.max(), 0.)
    c = -np.sqrt(2 * np.log(np.log(max(n, 16))))
    p = {}
    for q, g in (("lower", np.maximum(m, 0)), ("consistent", np.where(t >= c, m, 0)), ("upper", m)):
        z = np.maximum(((R + np.sqrt(n) * (m - g)) / w).max(1), 0)
        p[q] = float((z >= T).mean()) if T > 0 else 1.
    live, better = list(range(k)), []
    while live:
        cv = np.quantile((R[:, live] / w[live]).max(1), .95)
        r = [j for j in live if t[j] > cv]
        if not r:
            break
        better += r
        live = [j for j in live if j not in r]
    return dict(rc=rc, rcs=float(np.sqrt(n) * m.max()), p=p, t=t, T=T, best=int(np.argmax(t)), better=better, b=b, single=np.array([(R[:, j] / w[j] >= t[j]).mean() for j in range(k)]))


# ==================================================================== does the ranking change over time?
_SIM = {}


def _sim(n, w, what, B=6000, seed=3):
    """5% and 10% limits and draws of the largest statistic when the two forecasts are always equally good, for this number of dates."""
    k = (n, w, what)
    if k not in _SIM:
        g = np.random.default_rng(seed)
        C = np.concatenate([np.zeros((B, 1)), np.cumsum(g.standard_normal((B, n)), 1)], 1)
        if what == "fluct":
            v = np.abs(C[:, w:] - C[:, :-w]).max(1) / np.sqrt(w)
        elif what == "fluct1":
            v = (C[:, w:] - C[:, :-w]).max(1) / np.sqrt(w)
        elif what == "once":
            t = np.arange(int(np.ceil(.15 * n)), int(.85 * n) + 1)
            s = t / n
            v = (C[:, -1:] ** 2 / n + (C[:, t] - s * C[:, -1:]) ** 2 / n / (s * (1 - s))).max(1)
        else:                                                                 # cusum of the differences around their mean
            v = np.abs(C - np.arange(n + 1) / n * C[:, -1:]).max(1) / np.sqrt(n)
        _SIM[k] = np.sort(v)
    return _SIM[k]


def fluct(d, w):
    """Giacomini and Rossi (2010): local difference of the losses in a moving window."""
    n = len(d)
    s = np.sqrt(_lrv(d, max(1, int(round(n ** (1 / 3)))))) or np.nan
    C = np.r_[0, np.cumsum(d)]
    F = (C[w:] - C[:-w]) / (s * np.sqrt(w))
    v = _sim(n, w, "fluct")
    return F, float(np.quantile(v, .95)), float((v >= np.nanmax(np.abs(F))).mean())


def once(d):
    """Giacomini and Rossi (2010): did the better forecast change once? Joint statistic, its two parts and the date."""
    n = len(d)
    v2 = max(_lrv(d, max(1, int(round(n ** (1 / 3))))), 1e-300)
    C = np.r_[0, np.cumsum(d)]
    t = np.arange(int(np.ceil(.15 * n)), int(.85 * n) + 1)
    s = t / n
    l1 = C[-1] ** 2 / n / v2
    l2 = (C[t] - s * C[-1]) ** 2 / n / v2 / (s * (1 - s))
    S = l1 + l2
    j = int(np.argmax(S))
    v = _sim(n, 0, "once")
    return dict(stat=float(S[j]), p=float((v >= S[j]).mean()), lm1=float(l1), p1=float(stats.chi2.sf(l1, 1)), lm2=float(l2.max()), at=int(t[j]), path=(t, S), before=float(d[:t[j]].mean()), after=float(d[t[j]:].mean()), limit=float(np.quantile(v, .95)))


def cusum(d):
    n = len(d)
    v2 = max(_lrv(d, max(1, int(round(n ** (1 / 3))))), 1e-300)
    C = np.r_[0, np.cumsum(d - d.mean())] / np.sqrt(n * v2)
    v = _sim(n, 0, "cusum")
    s = np.abs(C).max()
    return C, float(np.quantile(v, .95)), float(s), float((v >= s).mean()), int(np.argmax(np.abs(C)))


# ==================================================================== scoring functions and calibration
def murphy(y, f, th, how="mean", a=.5):
    """Elementary scores of Ehm, Gneiting, Jordan and Krüger (2016), mean over the dates. The area is the MSE (mean) or twice the pinball loss (quantile)."""
    lo, hi = np.minimum(y, f)[:, None], np.maximum(y, f)[:, None]
    I = (lo <= th) & (th < hi)
    if how == "mean":
        return 2 * np.abs(y[:, None] - th) * I
    return 2 * np.where(y[:, None] > f[:, None], a, 1 - a) * I


def iso(x, y):
    """Isotonic regression with ties in x put together. Returns fitted values at x."""
    from sklearn.isotonic import IsotonicRegression
    return IsotonicRegression(out_of_bounds="clip").fit(x, y).predict(x)


def corp(x, y):
    """Miscalibration, discrimination and uncertainty of a mean or probability forecast (squared error)."""
    r = iso(x, y)
    m = y.mean()
    s, sc, su = np.mean((x - y) ** 2), np.mean((r - y) ** 2), np.mean((m - y) ** 2)
    return dict(score=s, mcb=s - sc, dsc=su - sc, unc=su, fit=r)


def corpband(x, y, event, B=300, seed=1, level=.9):
    """Where the calibration curve lies when the forecast is calibrated."""
    g = np.random.default_rng(seed)
    o = np.argsort(x, kind="stable")
    x, y = x[o], y[o]
    e = y - x
    e = e - e.mean()
    R = np.array([iso(x, (g.random(len(x)) < x).astype(float) if event else x + g.choice(e, len(x))) for _ in range(B)])
    return x, np.quantile(R, .5 - level / 2, 0), np.quantile(R, .5 + level / 2, 0)


# ==================================================================== rationality
def reg(y, X, L=0):
    """Least squares with HAC (Bartlett) variance."""
    n, k = X.shape
    G = np.linalg.pinv(X.T @ X)
    b = G @ X.T @ y
    e = y - X @ b
    U = X * e[:, None]
    S = U.T @ U
    for l in range(1, L + 1):
        A = U[l:].T @ U[:-l] * (1 - l / (L + 1))
        S += A + A.T
    V = G @ S @ G * n / max(n - k, 1)
    r2 = 1 - e @ e / max(((y - y.mean()) ** 2).sum(), 1e-300)
    return b, V, e, r2


def wald(b, V, R, r, df):
    q = R @ b - r
    w = float(q @ np.linalg.pinv(R @ V @ R.T) @ q) / len(q)
    return w, float(stats.f.sf(w, len(q), df))


def ekt(e, Z, p=1):
    """Elliott, Komunjer and Timmermann (2005): the asymmetry of the loss that makes the forecasts rational. Share alpha of errors above zero in the weight of losses: .5 is symmetric."""
    n = len(e)
    if min((e < 0).sum(), (e > 0).sum()) < 3:                                  # all forecasts on one side
        return dict(alpha=float((e < 0).mean()), se=np.nan, J=np.nan, df=0, pJ=np.nan, psym=np.nan, jsym=np.nan)
    a = np.abs(e) ** (p - 1)
    h = (Z * a[:, None]).mean(0)
    g = (Z * ((e < 0) * a)[:, None]).mean(0)
    al = .5
    for _ in range(100):
        U = Z * (((e < 0) - al) * a)[:, None]
        Si = np.linalg.pinv(U.T @ U / n)
        w = h @ Si @ h
        new = float(h @ Si @ g / w)
        if abs(new - al) < 1e-10:
            break
        al = new
    se = float(1 / np.sqrt(n * w))
    q = g - al * h
    J = float(n * q @ Si @ q)
    k = Z.shape[1] - 1
    return dict(alpha=al, se=se, J=J, df=k, pJ=float(stats.chi2.sf(J, k)) if k else np.nan, psym=float(2 * stats.norm.sf(abs(al - .5) / se)), jsym=float(n * (g - .5 * h) @ np.linalg.pinv((Z * (((e < 0) - .5) * a)[:, None]).T @ (Z * (((e < 0) - .5) * a)[:, None]) / n) @ (g - .5 * h)))


def gerko(r, f):
    """Anatolyev and Gerko (2005): excess profitability of a sign strategy."""
    n = len(r)
    s = np.where(f >= 0, 1., -1.)
    A, B = np.mean(s * r), s.mean() * r.mean()
    p = (1 + s.mean()) / 2
    V = 4 / n ** 2 * p * (1 - p) * np.sum((r - r.mean()) ** 2)
    if V <= 0:
        return np.nan, np.nan
    t = (A - B) / np.sqrt(V)
    return float(t), float(stats.norm.sf(t))


def merton(u, f):
    """Henriksson and Merton (1981): exact test of independence of forecast and outcome direction, one-sided."""
    n, k, m, q = len(u), int(u.sum()), int(f.sum()), int((u & f).sum())
    return q, float(stats.hypergeom.sf(q - 1, n, k, m))


# ==================================================================== forecasts of one date at several horizons
def horizons(y, F, B=1000, seed=1):
    """F: dates x horizons, the shortest first. Bounds of Patton and Timmermann (2012) and what is optimal in the revisions."""
    n, K = F.shape
    E = y[:, None] - F
    I = boot(n, B, max(2., K), np.random.default_rng(seed))
    o = {}

    def mono(S, sign, name, h0):
        """S: dates x k of terms whose means must rise (sign 1) with the horizon."""
        D = sign * np.diff(S, axis=1)
        m = D.mean(0)
        Z = np.array([D[i].mean(0) for i in I]) - m
        sd = np.maximum(Z.std(0), 1e-300)
        t = (m / sd).min()
        o[name] = (h0, float(t), float(((Z / sd).min(1) <= t).mean()))
    mono(E ** 2, 1, "Squared errors", "The mean squared error does not fall with the horizon")
    mono((F - F.mean(0)) ** 2, -1, "Variance of the forecasts", "Forecasts for longer horizons vary less")
    if K > 2:
        R = F[:, :1] - F                                                       # revision from horizon h to the shortest
        mono(R[:, 1:] ** 2, 1, "Squared revisions", "The mean squared revision grows with its length")
        C = y[:, None] * (F - F.mean(0))
        mono(C, -1, "Covariance with the outcome", "The covariance with the outcome falls with the horizon")
    return E, o


# ==================================================================== densities
def _raw(z, L):
    """Statistic for each row of z."""
    n = z.shape[1]
    x = np.sqrt(12) * (z - .5)
    o = 0.
    for u, v in ((x, x ** 3), (x ** 2 - 1, x ** 4 - 1.8)):                      # odd and even moments are independent under the null
        m = np.array([u.mean(1), v.mean(1)])
        C = np.array([u - m[0][:, None], v - m[1][:, None]])
        S = np.einsum("irt,jrt->rij", C, C) / n
        for l in range(1, L + 1):
            A = np.einsum("irt,jrt->rij", C[:, :, l:], C[:, :, :-l]) / n * (1 - l / (L + 1))
            S = S + A + A.transpose(0, 2, 1)
        o = o + n * np.einsum("ir,rij,jr->r", m, np.linalg.pinv(S), m)
    return o


def raw(z, L=None, B=2000, seed=5):
    """Knüppel (2015): the first four raw moments of the standardised PIT, HAC variance, odd and even moments apart. p-value from the same statistic on uniform numbers."""
    n = len(z)
    L = int(round(n ** (1 / 3))) if L is None else L
    k = (n, L, "raw")
    if k not in _SIM:
        _SIM[k] = _raw(np.random.default_rng(seed).random((B, n)), L)
    s = float(_raw(np.asarray(z)[None], L)[0])
    return s, float((_SIM[k] >= s).mean())


def twcrps(Q, T, y, where, lo, hi, m=400):
    """Threshold-weighted CRPS (Gneiting and Ranjan 2011) from quantile forecasts. where: left, right, centre, tails; lo, hi: the thresholds."""
    g = np.linspace(min(np.nanmin(Q), y.min()), max(np.nanmax(Q), y.max()), m)
    w = {"left": g <= lo, "right": g >= hi, "centre": (g > lo) & (g < hi), "tails": (g <= lo) | (g >= hi)}[where].astype(float)
    d = g[1] - g[0]
    o = np.empty(len(y))
    for i in range(len(y)):
        F = np.interp(g, Q[i] + np.arange(len(T)) * 1e-12, T, left=0, right=1)
        o[i] = ((F - (y[i] <= g)) ** 2 * w).sum() * d
    return o


# ==================================================================== economic value
def costloss(p, t, r):
    """Richardson (2000): relative value of probability forecasts for users with cost-loss ratios r. 1: perfect, 0: no better than the climate frequency."""
    s = t.mean()
    v, own = [], []
    for c in r:
        def ex(u):
            a = p >= u
            return np.mean(a * c + (~a) * t)
        cl, pf = min(c, s), c * s
        d = cl - pf
        v.append((cl - ex(c)) / d if d > 0 else np.nan)
        own.append(max((cl - ex(u)) / d for u in np.r_[np.unique(p), 1.1]) if d > 0 else np.nan)
    return np.array(v), np.array(own)


def sharpe(a, b, L=None):
    """Difference of two Sharpe ratios with a HAC standard error (Ledoit and Wolf 2008)."""
    n = len(a)
    L = int(4 * (n / 100) ** (2 / 9)) if L is None else L
    m = np.array([a.mean(), b.mean(), (a ** 2).mean(), (b ** 2).mean()])
    U = np.column_stack([a, b, a ** 2, b ** 2]) - m
    S = U.T @ U / n
    for l in range(1, L + 1):
        A = U[l:].T @ U[:-l] / n * (1 - l / (L + 1))
        S += A + A.T
    va, vb = m[2] - m[0] ** 2, m[3] - m[1] ** 2
    g = np.array([m[2] / va ** 1.5, -m[3] / vb ** 1.5, -.5 * m[0] / va ** 1.5, .5 * m[1] / vb ** 1.5])
    d = m[0] / np.sqrt(va) - m[1] / np.sqrt(vb)
    s = d / np.sqrt(g @ S @ g / n)
    return float(d), float(s), float(2 * stats.norm.sf(abs(s)))


def stock(y, f, cu, co, first=12, h=1):
    """How much to hold when too little costs cu and too much costs co for each unit. The order adds a quantile of the past errors to the forecast."""
    q = cu / (cu + co)
    n = len(y)
    o = np.full(n, np.nan)
    e = y - f
    for t in range(first + h - 1, n):
        o[t] = f[t] + np.quantile(e[:t - h + 1], q)
    return o, cu * np.maximum(y - o, 0) + co * np.maximum(o - y, 0)
