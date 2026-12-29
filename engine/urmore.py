"""Unit roots under changing volatility, bounds, bootstrap unions, order two, explosive episodes, seasonality, long memory, levels or logs.

Developed by Dr Merwan Roudane (merwanroudane920@gmail.com, https://github.com/merwanroudane).
"""
import numpy as np
from scipy import optimize, stats
from .base import ModelError
from .nbx import jit
from . import ur
from .ur import IC, POOL, CBAR, _chol, adf, arfit, dem, det, gls, lrv, mi, ols, out, pv, regress


def _draws(fn, gen, B, cb=None):
    """Runs fn on B generated series in small batches; rows with failures are dropped."""
    R, k = [], 0
    while k < B:
        L = [next(gen) for _ in range(min(16, B - k))]
        R += list(POOL.map(lambda z: _try(fn, z), L))
        k += len(L)
        if cb:
            cb(k / B)
    R = [r for r in R if r is not None and np.all(np.isfinite(r))]
    if len(R) < .8 * B:
        raise ModelError("Too many bootstrap samples failed. Use fewer lags.")
    return np.array(R)


def _try(fn, z):
    try:
        return np.atleast_1d(fn(z)).astype(float)
    except Exception:
        return None


# ================================================================ volatility
def wildrw(e, seed=1):
    """Random walks built from the observed increments times random signs or normal weights."""
    R = np.random.default_rng(seed)
    while True:
        yield np.r_[0, np.cumsum(e * R.standard_normal(len(e)))]


def t_wild(y, d="c", pmax=8, ic="maic", B=499, seed=1, cb=None):
    """Cavaliere and Taylor (2008, 2009): ADF, DF-GLS and M tests with wild bootstrap p-values."""
    T = len(y)

    def f(v):
        u, _ = gls(v, Z, CBAR[d])
        p = adf(dem(v, d), "n", pmax, ic)["p"]
        m = ur.mstats(u, ur.s2ar(u, p), d, CBAR[d], T)
        return np.array([adf(v, d, p, "fixed")["t"], adf(u, "n", p, "fixed")["t"], *m]), p
    Z = det(T, d)
    s, p = f(y)
    e = np.diff(y)
    S = _draws(lambda v: f(v)[0], wildrw(e - e.mean(), seed), B, cb)
    return [out(n, s[i], p, np.quantile(S[:, i], [.01, .05, .1]), (S[:, i] <= s[i]).mean(), src="Wild bootstrap", draws=S[:, i]) for i, n in enumerate(("ADF, wild bootstrap", "DF-GLS, wild bootstrap", "MZα, wild bootstrap", "MZt, wild bootstrap", "MSB, wild bootstrap", "MPT, wild bootstrap"))]


def volpath(e2, h):
    t = np.arange(len(e2))
    W = np.exp(-.5 * ((t[:, None] - t) / (len(e2) * h)) ** 2)
    return np.sqrt(W @ e2 / W.sum(1))


def _beare(x, d, h, M):
    dx = np.diff(x)
    u = dx - dx.mean() if d != "n" else dx
    s = volpath(u ** 2, h)
    z = np.r_[0, np.cumsum((u if d == "ct" else dx) / s)]
    Y, X = z[1:], z[:-1]
    if d != "n":
        Y, X = Y - Y.mean(), X - X.mean()
    m = len(Y)
    sx = X @ X
    f = X @ Y / sx
    e = Y - f * X
    s2 = e @ e / m
    l = lrv(e, "bartlett", M)
    za = m * (f - 1) - (l - s2) / 2 / (sx / m ** 2)
    return np.array([za, np.sqrt(s2 / l) * (f - 1) / np.sqrt(s2 / sx) - (l - s2) / 2 / (np.sqrt(l) * np.sqrt(sx) / m)]), s, z


def t_beare(y, d="c", h=.1, M=None, B=499, seed=1, cb=None):
    """Beare (2018): Phillips-Perron tests on increments divided by a kernel estimate of their volatility."""
    M = ur.bw(len(y)) if M is None else M
    s, sig, z = _beare(y, d, h, M)
    e = np.diff(y)
    S = _draws(lambda v: _beare(v, d, h, M)[0], wildrw(e - e.mean() if d != "n" else e, seed), B, cb)
    return [out(f"Beare {n}, volatility-rescaled", s[i], None, np.quantile(S[:, i], [.01, .05, .1]), (S[:, i] <= s[i]).mean(), src="Wild bootstrap", draws=S[:, i], sigma=sig, rescaled=z) for i, n in enumerate(("Zα", "Zt"))]


@jit
def _expvol(e2, N):
    n = len(e2)
    s = np.zeros(n)
    c = 0.
    for t in range(n):
        a = b = 0.
        for j in range(n):
            w = np.exp(-5. * abs(j - t) / N)
            a += w * e2[j]
            b += w
        s[t] = a / b
        c += ((e2[t] - s[t]) / (1 - 1 / b)) ** 2
    return s, c


def _bz(x, s2, d, p):
    """Weighted likelihood-ratio t statistic at given variances (one for each period)."""
    T = len(x)
    c = 1 + {"n": -7., "c": -7., "ct": -13.5}[d] / T
    w = 1 / np.sqrt(s2)
    v = x
    if d != "n":
        D = det(T, d)
        Q, q = np.vstack([D[:1], D[1:] - c * D[:-1]]), np.r_[x[0], x[1:] - c * x[:-1]]
        v = x - D @ np.linalg.lstsq(Q * w[:, None], q * w, rcond=None)[0]
    dv = np.diff(v)
    X = np.column_stack([v[:-1]] + [np.r_[np.zeros(j), dv[:-j]] for j in range(1, p + 1)])[p:]
    W = w[p + 1:]
    b = np.linalg.lstsq(X * W[:, None], dv[p:] * W, rcond=None)[0]
    e = (dv[p:] - X @ b) * W
    k = X.shape[1]
    return b[0] / np.sqrt(e @ e / (len(e) - k) * np.linalg.pinv((X * W[:, None]).T @ (X * W[:, None]))[0, 0])


def t_bz(y, d="c", pmax=8, ic="maic", B=499, seed=1, cb=None):
    """Boswijk and Zu (2018): efficient test that weights each period by its estimated volatility."""
    T = len(y)
    p = adf(dem(y, d), "n", pmax, ic)["p"]

    def vol(v, N=None):
        e = regress(v, "n", p)["e"] if d == "n" else regress(v, d, p)["e"]
        e2 = np.r_[np.full(T - len(e), e[0] ** 2), e ** 2]
        if N is None:
            G = range(max(5, int(.05 * T)), max(int(.5 * T), 8), max(1, T // 60))
            N = min(G, key=lambda n: _expvol(e2, float(n))[1])
        return _expvol(e2, float(N))[0], N
    s2, N = vol(y)
    s = _bz(y, s2, d, p)
    e = np.diff(y)
    S = _draws(lambda v: _bz(v, vol(v, N)[0], d, p), wildrw(e - e.mean(), seed), B, cb)[:, 0]
    return out("Boswijk-Zu, volatility-weighted", s, p, np.quantile(S, [.01, .05, .1]), (S <= s).mean(), src="Wild bootstrap", draws=S, sigma=np.sqrt(s2), window=N)


@jit
def _cus(e, kind, l):
    """Inclan-Tiao (0) and the versions of Sanso, Arago and Carrion robust to kurtosis (1) and to conditional variance (2)."""
    T = len(e)
    e2 = e * e
    s = e2.mean()
    c = np.cumsum(e2) - s * np.arange(1, T + 1)
    if kind == 0:
        c = c / (s * np.sqrt(2.))
    elif kind == 1:
        c = c / np.sqrt(max((e2 * e2).mean() - s * s, 1e-300))
    else:
        u = e2 - s
        v = (u * u).mean()
        for j in range(1, l + 1):
            v += 2 * (1 - j / (l + 1)) * (u[j:] * u[:-j]).sum() / T
        c = c / np.sqrt(max(v, 1e-300))
    k = int(np.argmax(np.abs(c)))
    return abs(c[k]) / np.sqrt(T), k + 1


def _icv(T, kind, a=.05):
    if a == .05:
        if kind == 0:
            return 1.35916702161 - .691555872065 / T - .737020411768 / np.sqrt(T)
        if kind == 1:
            return 1.36393394011 + .500405392256 / T - .942936124935 / np.sqrt(T)
    return {.1: 1.224, .05: 1.358, .01: 1.628}[a]


def icss(e, kind=2, l=None, minseg=10):
    """Iterated cumulative sums of squares: dates at which the unconditional variance changes."""
    e = np.asarray(e, float)
    f = lambda a, b: _cus(e[a:b], kind, ur.bw(b - a) if l is None else l)

    def find(a, b):
        if b - a < 2 * minseg:
            return []
        s, k = f(a, b)
        if s <= _icv(b - a, kind) or min(k, b - a - k) < 2:
            return []
        return find(a, a + k) + [a + k] + find(a + k, b)
    cp = sorted(set(find(0, len(e))))
    for _ in range(20):
        g = [0] + cp + [len(e)]
        new = []
        for i in range(1, len(g) - 1):
            s, k = f(g[i - 1], g[i + 1])
            if s > _icv(g[i + 1] - g[i - 1], kind):
                new.append(g[i - 1] + k)
        new = sorted(set(new))
        if len(new) == len(cp) and all(abs(a - b) <= 2 for a, b in zip(new, cp)):
            cp = new
            break
        cp = new
    g = [0] + cp + [len(e)]
    return cp, [float(np.std(e[a:b])) for a, b in zip(g[:-1], g[1:])], f(0, len(e))[0]


@jit
def _gll(e, w, a, b):
    h = w / max(1 - a - b, 1e-4)
    s = 0.
    H = np.zeros(len(e))
    for t in range(len(e)):
        if t:
            h = w + a * e[t - 1] ** 2 + b * h
        H[t] = h
        s += .5 * (np.log(h) + e[t] ** 2 / h)
    return s, H


def garch11(e, start=None):
    v = e.var()

    def f(q):
        a, b = np.exp(q[0]) / (1 + np.exp(q[0]) + np.exp(q[1])), np.exp(q[1]) / (1 + np.exp(q[0]) + np.exp(q[1]))
        return _gll(e, v * np.exp(q[2]) * max(1 - a - b, 1e-4), a, b)[0]
    q = min([start] if start is not None else [np.array([-1., 2., 0.]), np.array([-2., -1., 0.]), np.array([0., 1., 0.])], key=f)
    r = optimize.minimize(f, q, method="Nelder-Mead", options=dict(maxiter=300, xatol=1e-3, fatol=1e-4))
    q = r.x
    c = 1 + np.exp(q[0]) + np.exp(q[1])
    a, b = np.exp(q[0]) / c, np.exp(q[1]) / c
    w = v * np.exp(q[2]) * max(1 - a - b, 1e-4)
    return dict(w=w, a=a, b=b, h=_gll(e, w, a, b)[1], ll=-r.fun, q=q)


def _garchur(y, d, tb, q=None):
    T = len(y)
    X = np.column_stack([y[:-1], det(T, d)[1:]] + [(np.arange(1, T) >= b) * 1. for b in tb])
    Y = y[1:]
    w = np.ones(T - 1)
    for _ in range(4):                                          # weighted least squares and GARCH(1,1) by turns
        b = np.linalg.lstsq(X * w[:, None], Y * w, rcond=None)[0]
        e = Y - X @ b
        g = garch11(e, q)
        q = g["q"]
        w = 1 / np.sqrt(g["h"])
    s = np.sqrt(np.linalg.pinv((X * w[:, None]).T @ (X * w[:, None]))[0, 0])
    return (b[0] - 1) / s, g, b


def t_garch(y, d="ct", nb=2, trim=.1, B=199, seed=1, cb=None):
    """Narayan and Liu (2015) and Narayan, Liu and Westerlund (2016): unit root with GARCH(1,1) errors and breaks in level; bootstrap p-values."""
    T = len(y)
    tb = []
    for _ in range(nb):                                         # sequential dating by the t of the level dummy
        best = None
        for b in range(int(trim * T), int((1 - trim) * T)):
            if any(abs(b - c) < max(5, int(.05 * T)) for c in tb):
                continue
            r = regress(y, d, 0, np.column_stack([det(T, d)] + [(np.arange(T) >= c) * 1. for c in tb + [b]]))
            t = abs(r["b"][-1] / r["se"][-1])
            if best is None or t > best[0]:
                best = t, b
        tb.append(best[1])
    tb = sorted(tb)
    s, g, b = _garchur(y, d, tb)
    m = np.diff(y).mean() if d == "ct" else 0.
    z = (np.diff(y) - np.diff(y).mean()) / np.sqrt(g["h"])
    z = (z - z.mean()) / z.std()

    def gen():
        R = np.random.default_rng(seed)
        while True:
            u, e, h = z[R.integers(0, len(z), T + 50)], np.zeros(T + 50), g["w"] / max(1 - g["a"] - g["b"], .01)
            for t in range(T + 50):
                e[t] = np.sqrt(h) * u[t]
                h = g["w"] + g["a"] * e[t] ** 2 + g["b"] * h
            yield y[0] + np.cumsum(e[50:] + m)
    S = _draws(lambda v: _garchur(v, d, tb, g["q"])[0], gen(), B, cb)[:, 0]
    return out(f"Trend-GARCH, {nb} breaks in level", s, None, np.quantile(S, [.01, .05, .1]), (1 + (S <= s).sum()) / (len(S) + 1), src="GARCH bootstrap", breaks=tb, flags=(int(d == "ct"), 1, 0), garch=(g["w"], g["a"], g["b"]), sigma=np.sqrt(g["h"]), draws=S)


# ================================================================ bootstrap union
def t_union(y, pmax=8, ic="maic", B=499, seed=1, wild=False, cb=None):
    """Harvey, Leybourne and Taylor (2009, 2012), Smeekes and Taylor (2012): union of OLS and GLS tests, with and without trend."""
    T = len(y)

    def f(v):
        r = []
        for d in ("c", "ct"):
            u = dem(v, d)
            p = adf(u, "n", pmax, ic)["p"]
            r += [adf(v, d, p, "fixed")["t"], adf(gls(v, det(T, d), CBAR[d])[0], "n", p, "fixed")["t"]]
        return np.array(r)
    s = f(y)
    S = _draws(f, ur.sieve(y, B, seed, wild), B, cb)
    N = ("ADF, constant", "DF-GLS, constant", "ADF, trend", "DF-GLS, trend")
    R = [out(n, s[i], None, np.quantile(S[:, i], [.01, .05, .1]), (1 + (S[:, i] <= s[i]).sum()) / (len(S) + 1), src="Bootstrap", draws=S[:, i]) for i, n in enumerate(N)]
    c = np.quantile(S, .05, axis=0)
    u, U = (s / -c).min(), (S / -c).min(1)
    return R + [out("Union of the four tests", u, None, np.quantile(U, [.01, .05, .1]), (1 + (U <= u).sum()) / (len(U) + 1), src="Bootstrap", draws=U)]


# ================================================================ bounded series
@jit
def _brw(e, lo, hi, x0):
    x = np.zeros(len(e) + 1)
    x[0] = x0
    for t in range(len(e)):
        v = x[t] + e[t]
        x[t + 1] = min(max(v, lo), hi)
    return x


def t_bounded(y, lo=None, hi=None, d="c", pmax=8, ic="maic", B=1999, seed=1, cb=None):
    """Cavaliere and Xu (2014): ADF and M tests against the distribution of a random walk kept inside the bounds."""
    T = len(y)
    a, b = -np.inf if lo is None else lo, np.inf if hi is None else hi
    if y.min() < a - 1e-9 or y.max() > b + 1e-9:
        raise ModelError("The series leaves the bounds you typed. Check them.")
    p = adf(dem(y, d), "n", pmax, ic)["p"]
    s = np.sqrt(ur.s2ar(dem(y, d), p))
    c0, c1 = (a - y[0]) / (s * np.sqrt(T)), (b - y[0]) / (s * np.sqrt(T))

    def f(v, q):
        u = dem(v, d)
        return np.array([adf(u, "n", q, "fixed")["t"], *ur.mstats(u, ur.s2ar(u, q), d, CBAR[d], T)[:3]])
    st = f(y, p)

    def gen():
        R = np.random.default_rng(seed)
        while True:
            yield _brw(R.standard_normal(T - 1), c0 * np.sqrt(T), c1 * np.sqrt(T), 0.)
    S = _draws(lambda v: f(v, 0), gen(), B, cb)
    return [out(f"{n}, bounds taken into account", st[i], p, np.quantile(S[:, i], [.01, .05, .1]), (S[:, i] <= st[i]).mean(), src="Simulated for these bounds", c=(float(c0), float(c1)), draws=S[:, i]) for i, n in enumerate(("ADF", "MZα", "MZt", "MSB"))]


# ================================================================ order of integration two
def t_dp(y, r=3, d="c", pmax=4, ic="tsig"):
    """Dickey and Pantula (1987): from r unit roots down, one at a time."""
    D = [np.asarray(y, float)]
    for _ in range(r):
        D.append(np.r_[np.nan, np.diff(D[-1])])
    T, R = len(y), []
    lag = lambda v, j=1: np.r_[np.full(j, np.nan), v[:-j]]
    from statsmodels.tsa.adfvalues import mackinnoncrit, mackinnonp
    for k in range(r, 0, -1):                                   # null: k unit roots, alternative: k-1
        best = None
        for p in range(pmax, -1, -1):
            X = np.column_stack([lag(D[k - 1])] + [lag(D[j]) for j in range(r - 1, k - 1, -1)] + [det(T, d)] + [lag(D[r], j) for j in range(1, p + 1)])
            Y = D[r]
            ok = np.isfinite(X).all(1) & np.isfinite(Y)
            if ic != "tsig" or ic == "fixed":
                ok[:pmax + r + 1] = False
            A, b = X[ok], Y[ok]
            c = np.linalg.lstsq(A, b, rcond=None)[0]
            e = b - A @ c
            s2 = e @ e / (len(b) - A.shape[1])
            se = np.sqrt(s2 * np.diag(np.linalg.pinv(A.T @ A)))
            if ic in ("tsig", "fixed"):
                best = c[0] / se[0], p, len(b)
                if ic == "fixed" or p == 0 or abs(c[-1] / se[-1]) > 1.645:
                    break
            else:
                v = np.log(e @ e / len(b)) + (2 if ic in ("aic", "maic") else np.log(len(b)) if ic == "bic" else 2 * np.log(np.log(len(b)))) * A.shape[1] / len(b)
                if best is None or v < best[3]:
                    best = c[0] / se[0], p, len(b), v
        R.append(out(f"Dickey-Pantula: {k} unit root{'s' if k > 1 else ''} against {k - 1}", best[0], best[1], mackinnoncrit(1, d, best[2]), mackinnonp(best[0], d, 1), null=f"{k} unit root{'s' if k > 1 else ''}", src="MacKinnon (2010)"))
    return R


def _i2x(y, d, p):
    T = len(y)
    y = (y - y[0]) / np.std(np.diff(y))
    d1 = np.r_[0, np.diff(y)]
    d2 = np.r_[0, 0, np.diff(y, 2)]
    X = np.column_stack([np.r_[0, y[:-1]] / T, np.r_[0, d1[:-1]], det(T, d)] + [np.r_[np.zeros(j), d2[:-j]] for j in range(1, p + 1)])[p + 2:]
    return X, d2[p + 2:]


def hfstat(y, d="c", p=0):
    X, Y = _i2x(y, d, p)
    e = Y - X @ np.linalg.lstsq(X, Y, rcond=None)[0]
    e0 = Y - (X[:, 2:] @ np.linalg.lstsq(X[:, 2:], Y, rcond=None)[0] if X.shape[1] > 2 else 0)
    return (e0 @ e0 - e @ e) / 2 / (e @ e / (len(Y) - X.shape[1]))


def sdstat(y, d="c", p=0):
    """Symmetric version: the regression is also run on the reversed series and the two are pooled."""
    v = dem(y, d)
    X, Y = zip(*(_i2x(a, "n", p) for a in (v, v[::-1])))
    X, Y = np.vstack(X), np.concatenate(Y)
    e = Y - X @ np.linalg.lstsq(X, Y, rcond=None)[0]
    Z = X[:, 2:]
    e0 = Y - (Z @ np.linalg.lstsq(Z, Y, rcond=None)[0] if Z.shape[1] else 0)
    return (e0 @ e0 - e @ e) / 2 / (e @ e / (len(Y) - X.shape[1]))


def t_i2(y, d="c", pmax=8, ic="aic"):
    """Tests whose null hypothesis is two unit roots: Hasza-Fuller (1979) and its symmetric version (Sen and Dickey 1987)."""
    z = np.diff(y)
    p = adf(z, d, pmax, ic)["p"]
    R = []
    for n, k, f in (("Hasza-Fuller F, two unit roots", "hf", hfstat), ("Sen-Dickey symmetric F, two unit roots", "sd", sdstat)):
        s = f(y, d, p)
        q, c = pv(f"{k}_{d}", len(y), s, "right")
        R.append(out(n, s, p, c, q, "right", "two unit roots", "Simulated for this sample size"))
    return R


# ================================================================ explosive episodes
@jit
def _bsadf(y, p, r0, r1min, r2only):
    """Backward sup ADF for every end point: t of the lagged level in windows [r1, r2], constant and p lags."""
    T = len(y)
    K = p + 3                                                   # constant, lags, level, dep
    M = np.zeros((T, K))
    for t in range(p + 1, T):
        M[t, 0] = 1
        for j in range(1, p + 1):
            M[t, j] = y[t - j] - y[t - j - 1]
        M[t, p + 1] = y[t - 1]
        M[t, p + 2] = y[t] - y[t - 1]
    C = np.zeros((T + 1, K, K))
    for t in range(T):
        for a in range(K):
            for b in range(a, K):
                C[t + 1, a, b] = C[t, a, b] + M[t, a] * M[t, b]
    o = np.full(T, np.nan)
    s0 = np.full(T, np.nan)
    st = np.zeros(T, np.int64)
    R = np.zeros((K, K))
    A = np.zeros((K, K))
    for e in range(r0 + p, T):
        if r2only and e < T - 1:
            continue
        best = -np.inf
        for s in range(0, e - r0 - p + 1):
            lo = s + p + 1
            n = e + 1 - lo
            for a in range(K):
                for b in range(a, K):
                    A[a, b] = C[e + 1, a, b] - C[lo, a, b]
            bad = False
            for a in range(K):
                v = A[a, a]
                for i in range(a):
                    v -= R[i, a] ** 2
                if v <= 1e-12 * A[a, a]:
                    if a < K - 1:
                        bad = True
                        break
                    v = 1e-300
                R[a, a] = np.sqrt(v)
                for b in range(a + 1, K):
                    v = A[a, b]
                    for i in range(a):
                        v -= R[i, a] * R[i, b]
                    R[a, b] = v / R[a, a]
            if bad:
                continue
            t = R[p + 1, p + 2] / (R[p + 2, p + 2] / np.sqrt(max(n - K + 1, 1)))
            if s == 0:
                s0[e] = t
            if t > best:
                best = t
                st[e] = s
            if r1min:
                break
        o[e] = best
    return o, s0, st


def rmin(T):
    return max(int(np.floor(T * (.01 + 1.8 / np.sqrt(T)))), 8)


# ================================================================ seasonal unit roots
def hegyx(y, s):
    """Regressors of Hylleberg, Engle, Granger and Yoo (1990), Smith and Taylor (1998): zero frequency, pairs of harmonics, Nyquist."""
    T = len(y)
    L = [np.r_[np.full(j, np.nan), y[:T - j]] for j in range(s + 1)]
    X, nm = [sum(L[1:s + 1])], ["0"]
    for k in range(1, (s - 1) // 2 + 1):
        w = 2 * np.pi * k / s
        X += [sum(np.cos(j * w) * L[j] for j in range(1, s + 1)), -sum(np.sin(j * w) * L[j] for j in range(1, s + 1))]
        nm.append(f"{2 * k}π/{s}")
    if s % 2 == 0:
        X.append(sum((-1) ** j * L[j] for j in range(1, s + 1)))
        nm.append("π")
    return np.column_stack(X), L[0] - L[s], nm


def hegystat(y, s, det_=3, p=0):
    """det_: 1 constant, 2 constant and trend, 3 seasonal dummies, 4 seasonal dummies and trend. Returns t(0), t(pi), F of each pair, F seasonal, F all."""
    T = len(y)
    X, dy, nm = hegyx(y, s)
    D = [np.ones(T)] if det_ <= 2 else [(np.arange(T) % s == j) * 1. for j in range(s)]
    if det_ in (2, 4):
        D.append(np.arange(T) / T)
    A = np.column_stack([X] + D + [np.r_[np.full(j, np.nan), dy[:-j]] for j in range(1, p + 1)])
    ok = np.isfinite(A).all(1) & np.isfinite(dy)
    A, Y = A[ok], dy[ok]
    Ai = np.linalg.pinv(A.T @ A)
    b = Ai @ A.T @ Y
    e = Y - A @ b
    s2 = e @ e / (len(Y) - A.shape[1])
    Wf = lambda ix: b[ix] @ np.linalg.solve(Ai[np.ix_(ix, ix)], b[ix]) / len(ix) / s2
    m = X.shape[1]
    o = [b[0] / np.sqrt(s2 * Ai[0, 0])]
    if s % 2 == 0:
        o.append(b[m - 1] / np.sqrt(s2 * Ai[m - 1, m - 1]))
    np_ = (s - 1) // 2
    o += [Wf([1 + 2 * k, 2 + 2 * k]) for k in range(np_)]
    return np.array(o + [Wf(list(range(1, m))), Wf(list(range(m)))]), len(Y), e, len(Y) * np.log(e @ e / len(Y)) , A.shape[1]


def t_hegy(y, s=12, det_=3, pmax=4, ic="aic", B=499, seed=1, cb=None):
    T = len(y)
    if T < 5 * s:
        raise ModelError("Seasonal unit-root tests need at least five full years of data.")
    best = None
    for p in range(pmax + 1) if ic != "fixed" else [pmax]:
        r = hegystat(y[pmax - p:], s, det_, p)
        v = r[3] + (np.log(r[1]) if ic == "bic" else 2) * r[4]
        if best is None or v < best[0]:
            best = v, p
    p = best[1]
    S0 = hegystat(y, s, det_, p)[0]
    dy = y[s:] - y[:-s]
    a = arfit(dy - dy.mean(), max(p, 1), 1, p) if p else dict(phi=np.zeros(0), e=dy - dy.mean())
    e = a["e"] - a["e"].mean()

    def gen():
        R = np.random.default_rng(seed)
        while True:
            u = e[R.integers(0, len(e), T + 4 * s)]
            for t in range(p, len(u)):
                u[t] += sum(a["phi"][j] * u[t - 1 - j] for j in range(p))
            for t in range(s, len(u)):
                u[t] += u[t - s]
            yield u[-T:]
    D = _draws(lambda v: hegystat(v, s, det_, p)[0], gen(), B, cb)
    nm = hegyx(y, s)[2]
    ev = s % 2 == 0
    N = ["Zero frequency, t"] + (["Frequency π, t"] if ev else []) + [f"Frequency {k}, F" for k in nm[1:len(nm) - ev]] + ["All seasonal frequencies, F", "All frequencies, F"]
    R = []
    for i, n in enumerate(N):
        left = i < 1 + ev
        c = np.quantile(D[:, i], [.01, .05, .1] if left else [.99, .95, .9])
        R.append(out("HEGY: " + n, S0[i], p, c, (1 + ((D[:, i] <= S0[i]) if left else (D[:, i] >= S0[i])).sum()) / (len(D) + 1), "left" if left else "right", "unit root at this frequency", "Seasonal bootstrap"))
    return R


def t_ch(y, s=12, trend=True, l=None):
    """Canova and Hansen (1995): stable seasonal pattern, by frequency and jointly."""
    T = len(y)
    t = np.arange(1, T + 1)
    C, ix, nm = [], [], []
    for k in range(1, s // 2 + 1):
        w = 2 * np.pi * k / s
        a = len(C)
        C += [np.cos(w * t)] + ([np.sin(w * t)] if 2 * k < s else [])
        ix.append(list(range(a, len(C))))
        nm.append(f"{2 * k}π/{s}" if 2 * k < s else "π")
    Fm = np.column_stack(C)
    e = ols(y, np.column_stack([det(T, "ct" if trend else "c"), Fm]))[0]
    G = Fm * e[:, None]
    l = ur.bw(T) if l is None else l
    O = G.T @ G / T
    for j in range(1, l + 1):
        A = G[j:].T @ G[:-j] / T
        O += (1 - j / (l + 1)) * (A + A.T)
    S = np.cumsum(G, 0)
    cvm = {1: [.748, .470, .353], 2: [1.07, .749, .610], 3: [1.35, 1.01, .846], 4: [1.60, 1.24, 1.07], 5: [1.88, 1.47, 1.28], 6: [2.12, 1.68, 1.49], 7: [2.35, 1.90, 1.69], 8: [2.59, 2.11, 1.89], 9: [2.82, 2.32, 2.10], 10: [3.05, 2.54, 2.29], 11: [3.27, 2.75, 2.49]}
    f = lambda i: float(np.trace(np.linalg.solve(O[np.ix_(i, i)], S[:, i].T @ S[:, i])) / T ** 2)
    R = [out(f"Canova-Hansen: frequency {n}", f(i), None, cvm.get(len(i)), None, "right", "stable seasonality", "Canova and Hansen (1995)", bw=l) for n, i in zip(nm, ix)]
    a = list(range(len(C)))
    return R + [out("Canova-Hansen: all frequencies", f(a), None, cvm.get(len(a)), None, "right", "stable seasonality", "Canova and Hansen (1995)", bw=l)]


# ================================================================ long memory
def _fdiff(x, d):
    n = len(x)
    w = np.r_[1, np.cumprod((np.arange(1, n) - 1 - d) / np.arange(1, n))]
    m = int(2 ** np.ceil(np.log2(2 * n)))
    return np.fft.irfft(np.fft.rfft(w, m) * np.fft.rfft(x, m), m)[:n]


def longmem(y, bwd=.65, d="c"):
    """Order of fractional integration: log-periodogram, local Whittle, exact local Whittle."""
    x = dem(y, d)
    T = len(x)
    m = max(int(T ** bwd), 4)
    lam = 2 * np.pi * np.arange(1, m + 1) / T
    I = np.abs(np.fft.fft(x)[1:m + 1]) ** 2 / (2 * np.pi * T)
    X = -2 * np.log(2 * np.sin(lam / 2))
    X = X - X.mean()
    g = X @ np.log(I) / (X @ X)
    R = [("Log-periodogram (GPH)", g, np.pi / np.sqrt(6 * (X @ X)))]
    f = lambda a: np.log(np.mean(lam ** (2 * a) * I)) - 2 * a * np.log(lam).mean()
    w = optimize.minimize_scalar(f, bounds=(-1, 2), method="bounded").x
    R.append(("Local Whittle", w, .5 / np.sqrt(m)))

    def h(a):
        v = _fdiff(x - (x[0] if a > .5 else 0) * 1., a)
        J = np.abs(np.fft.fft(v)[1:m + 1]) ** 2 / (2 * np.pi * T)
        return np.log(J.mean()) - 2 * a * np.log(lam).mean()
    G = np.linspace(-1, 2.5, 71)
    a = G[np.argmin([h(v) for v in G])]
    w2 = optimize.minimize_scalar(h, bounds=(a - .06, a + .06), method="bounded").x
    R.append(("Exact local Whittle", w2, .5 / np.sqrt(m)))
    return R, m


def rescaled(y, l=None):
    """Hurst's rescaled range, Lo (1991) and the V/S statistic (Giraitis et al. 2003) of a series presumed stationary."""
    x = y - y.mean()
    T = len(x)
    S = np.cumsum(x)
    l = ur.bw(T) if l is None else l
    s = np.sqrt(lrv(x, "bartlett", l))
    q = (S.max() - S.min()) / s / np.sqrt(T)
    k = np.arange(1, 200)
    P = lambda v: 1 - (1 + 2 * ((1 - 4 * k * k * v * v) * np.exp(-2 * k * k * v * v)).sum())
    vs = ((S ** 2).sum() - S.sum() ** 2 / T) / (s * s * T * T)
    pvs = 2 * ((-1.) ** (k + 1) * np.exp(-2 * k * k * np.pi ** 2 * vs)).sum()
    return [out("Rescaled range, Lo", q, l, [2.098, 1.747, 1.620], P(q), "right", "short memory", "Lo (1991)"), out("Rescaled variance, V/S", vs, l, [.2685, .1869, .1518], pvs, "right", "short memory", "Giraitis et al. (2003)")]


def qu(y, bwd=.7, eps=.05):
    """Qu (2011): true long memory against level shifts or a smooth trend."""
    x = y - y.mean()
    T = len(x)
    m = int(T ** bwd)
    lam = 2 * np.pi * np.arange(1, m + 1) / T
    I = np.abs(np.fft.fft(x)[1:m + 1]) ** 2 / (2 * np.pi * T)
    f = lambda a: np.log(np.mean(lam ** (2 * a) * I)) - 2 * a * np.log(lam).mean()
    d = optimize.minimize_scalar(f, bounds=(-.5, 1), method="bounded").x
    G = np.mean(lam ** (2 * d) * I)
    v = np.log(lam) - np.log(lam).mean()
    c = np.abs(np.cumsum(v * (I * lam ** (2 * d) / G - 1))) / np.sqrt((v * v).sum())
    s = c[max(int(eps * m) - 1, 0):].max()
    cv = [1.374, 1.155, 1.022] if eps == .05 else [1.517, 1.252, 1.118]
    return out("Qu, W statistic", s, None, cv, None, "right", "true long memory", "Qu (2011)", d=float(d))


# ================================================================ levels or logs
_KM = None


def t_km(y, p=1):
    """Kobayashi and McAleer (1999): integrated in levels or in logarithms. V: with drift (normal). U: without drift."""
    if (y <= 0).any():
        raise ModelError("The Kobayashi-McAleer tests need a series that is positive in every period.")
    global _KM
    if _KM is None:                                             # limit of U: stochastic integral with an independent bridge
        R = np.random.default_rng(3)
        n = 1000
        z, w = R.standard_normal((20000, n)).astype("f4"), R.standard_normal((20000, n)).astype("f4")
        W = np.cumsum(z, 1) - z
        w -= w.mean(1, keepdims=True)
        _KM = np.sort((W * w).sum(1) / n)
    R = []
    for log in (False, True):
        x = np.log(y) if log else y
        dx = np.diff(x)
        for drift in (True, False):
            Y = dx[p:]
            A = np.column_stack(([np.ones(len(Y))] if drift else []) + [dx[p - j:len(dx) - j] for j in range(1, p + 1)]) if p or drift else np.zeros((len(Y), 0))
            b = np.linalg.lstsq(A, Y, rcond=None)[0] if A.shape[1] else np.zeros(0)
            z = Y - A @ b if A.shape[1] else Y
            g = 1 - b[int(drift):].sum()
            s2, n = np.mean(z * z), len(z)
            l = x[p:-1] * (-1 if log else 1)
            S = (l * (z * z - s2)).sum()
            if drift:
                m = b[0] / g
                v = S / n ** 1.5 / np.sqrt(s2 ** 2 * m * m / 6)
                q, c = stats.norm.sf(v), stats.norm.ppf([.99, .95, .9])
            else:
                v = S / n / (np.sqrt(2) / g * s2 ** 1.5)
                q, c = (_KM >= v).mean(), np.quantile(_KM, [.99, .95, .9])
            R.append(out(f"{'V' if drift else 'U'}{2 if log else 1}: random walk in {'logarithms' if log else 'levels'}, {'drift' if drift else 'no drift'}", v, p, c, q, "right", f"unit root in {'logarithms' if log else 'levels'}", "Kobayashi and McAleer (1999)" if drift else "Simulated limit"))
    V = R[0], R[2]
    U = R[1], R[3]
    say = lambda a, b: "levels" if a["p"] >= .05 > b["p"] else "logarithms" if b["p"] >= .05 > a["p"] else "neither" if max(a["p"], b["p"]) < .05 else "no clear answer"
    return R, dict(drift=say(*V), nodrift=say(*U))
