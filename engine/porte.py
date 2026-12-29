"""Portmanteau tests of a series or of the innovations of an ARMA model, classical and recent."""
import numpy as np
from numba import njit
from scipy import stats
from scipy.linalg import toeplitz
from .acorr import acf, durbin, hetero
from .arima import Arima, _css, expand

NAME = {"bp": "Box and Pierce (1970)", "lb": "Ljung and Box (1978)", "lm": "Li and McLeod (1981)", "mo": "Monti (1994), partial autocorrelations", "pr2": "Peña and Rodríguez (2002), determinant", "pr6": "Peña and Rodríguez (2006), log determinant",
        "mm": "Mahdi and McLeod (2012), generalized variance", "wlb": "Fisher and Gallagher (2012), weighted Ljung-Box", "wmo": "Fisher and Gallagher (2012), weighted Monti", "hong": "Hong (1996), kernel weights", "kat": "Katayama (2008), estimation effect removed",
        "lns": "Lobato, Nankervis and Savin (2001), robust", "dgp": "Dalla, Giraitis and Phillips (2022), robust", "ml": "McLeod and Li (1983), squares", "wml": "Fisher and Gallagher (2012), weighted squares", "mah": "Mahdi (2024), residuals, squares and both"}
GROUP = {"Autocorrelation": ("bp", "lb", "lm", "mo", "pr2", "pr6", "mm", "wlb", "wmo", "hong", "kat"), "Valid when the variance changes": ("lns", "dgp"), "Autocorrelation of the variance": ("ml", "wml", "mah")}


def _gam(m, k):
    """Shape and scale of the gamma approximation for linearly declining weights."""
    v = 2 * m * m + 3 * m + 1 - 6 * m * k
    return np.where(v > 0, .75 * m * (m + 1) ** 2 / np.where(v > 0, v, 1), np.nan), np.where(v > 0, 2 / 3 * v / (m * (m + 1)), np.nan)


def _sfg(x, a, s):
    ok = np.isfinite(a) & np.isfinite(x)
    return np.where(ok, stats.gamma.sf(np.where(ok, x, 1), np.where(ok, a, 1), scale=np.where(ok, s, 1)), np.nan)


def _sfc(x, d):
    d = np.asarray(d, float)
    return np.where(d > 0, stats.chi2.sf(x, np.maximum(d, .1)), np.nan)


def battery(e, M, k=0, X=None):
    """Every test with 1 to M lags. k: ARMA coefficients estimated; X: effect of estimation on the autocorrelations (M rows). Returns key -> (statistic, p-value)."""
    n = len(e)
    z = e - e.mean()
    j = np.arange(1, M + 1)
    r = acf(e, M)
    p = durbin(r)
    q = z ** 2
    r2 = acf(q, M)
    v = z / z.std()
    u = (v ** 2 - 1) / (v ** 2).std()
    c1 = np.array([v[a:] @ u[:n - a] for a in j]) / n        # innovations and earlier squares
    c2 = np.array([u[a:] @ v[:n - a] for a in j]) / n        # squares and earlier innovations
    w = n * (n + 2) / (n - j)
    S = lambda x: np.cumsum(w * x ** 2)
    df = j - k
    O = {}
    x = n * np.cumsum(r ** 2)
    O["bp"] = x, _sfc(x, df)
    O["lb"] = S(r), _sfc(S(r), df)
    y = x + j * (j + 1) / (2 * n)
    O["lm"] = y, _sfc(y, df)
    O["mo"] = S(p), _sfc(S(p), df)
    rt = r * np.sqrt((n + 2) / (n - j))
    ld = np.empty((2, M))
    for i in j:
        for a, s in enumerate((r, rt)):
            g, l = np.linalg.slogdet(toeplitz(np.r_[1, s[:i]]))
            ld[a, i - 1] = l if g > 0 else np.nan
    y = n * (1 - np.exp(ld[1] / j))
    a, b = 2 * (2 * (j + 1) * (2 * j + 1) - 12 * j * k), 3 * j * (j + 1 - 2 * k)
    ok = (a > 0) & (b > 0)
    O["pr2"] = y, _sfg(y, np.where(ok, 3 * j * (j + 1. - 2 * k) ** 2 / np.where(ok, a, 1), np.nan), np.where(ok, a / 2 / np.where(ok, b, 1), np.nan))
    y = -n / (j + 1) * ld[1]
    a, b = 2 * j * (2 * j + 1) - 12 * (j + 1) * k, 3 * (j + 1) * (j - 2 * k)
    ok = (a > 0) & (b > 0)
    O["pr6"] = y, _sfg(y, np.where(ok, 3 * (j + 1) * (j - 2. * k) ** 2 / np.where(ok, 2 * a, 1), np.nan), np.where(ok, a / np.where(ok, b, 1), np.nan))
    y = -3 * n / (2 * j + 1) * ld[0]
    O["mm"] = y, _sfc(y, 1.5 * j * (j + 1) / (2 * j + 1) - k)
    W = lambda x: np.array([((i - j[:i] + 1) / i * w[:i] * x[:i] ** 2).sum() for i in j])
    a, s = _gam(j, k)
    O["wlb"] = W(r), _sfg(W(r), a, s)
    O["wmo"] = W(p), _sfg(W(p), a, s)
    y = np.empty(M)
    t = np.arange(1, n)
    ra = acf(e, min(n - 1, M))
    for i in j:
        kw = np.maximum(1 - t / (i + 1), 0)                  # Bartlett kernel
        C, D = ((1 - t / n) * kw ** 2).sum(), 2 * ((1 - t / n) * (1 - (t + 1) / n) * kw ** 4).sum()
        y[i - 1] = (n * (kw[:i] ** 2 * ra[:i] ** 2).sum() - C) / np.sqrt(D)
    O["hong"] = y, stats.norm.sf(y)
    if X is not None and k:
        y, d = np.full(M, np.nan), np.zeros(M)
        for i in range(k + 1, M + 1):
            Q, s, _ = np.linalg.svd(X[:i], full_matrices=False)
            Q = Q[:, s > 1e-7 * s[0]]
            g = rt[:i] - Q @ (Q.T @ rt[:i])
            y[i - 1], d[i - 1] = n * g @ g, i - Q.shape[1]
        O["kat"] = y, _sfc(y, d)
        # gamma law with the exact first two moments of the weighted sum, in place of the approximation for many lags
        for key, f in (("pr2", lambda i: (i + 1 - j[:i]) / i), ("pr6", lambda i: (i + 1 - j[:i]) / (i + 1)), ("mm", lambda i: 3 * (i + 1 - j[:i]) / (2 * i + 1)), ("wlb", lambda i: (i + 1 - j[:i]) / i), ("wmo", lambda i: (i + 1 - j[:i]) / i), ("hong", lambda i: (1 - j[:i] / (i + 1)) ** 2)):
            y, pv = O[key][0], np.full(M, np.nan)
            for i in range(k + 1, M + 1):
                G = (np.eye(i) - X[:i] @ X[:i].T) * f(i)
                a, b = np.trace(G), 2 * (G * G.T).sum()
                if a > 1e-8 and np.isfinite(y[i - 1]):
                    v = n * (f(i) * ra[:i] ** 2).sum() if key == "hong" else y[i - 1]
                    pv[i - 1] = stats.gamma.sf(v, a * a / b, scale=b / a)
            O[key] = y, pv
    g = np.array([z[a:] @ z[:n - a] for a in j]) / n
    ta = np.array([q[a:] @ q[:n - a] for a in j]) / (n - j)
    y = n * np.cumsum(g ** 2 / ta)
    O["lns"] = y, _sfc(y, df)
    H = hetero(e, M)
    O["dgp"] = H["Q"], _sfc(H["Q"], df)
    O["ml"] = S(r2), _sfc(S(r2), j)
    a, s = _gam(j, 0)
    O["wml"] = W(r2), _sfg(W(r2), a, s)
    y = S(r) + S(r2) + np.maximum(S(c1), S(c2))
    O["mah"] = S(r) + S(r2) + S(c1), _sfc(S(r) + S(r2) + S(c1), 3 * j - k)
    return O


# ============================================================ effect of estimation, weak white noise
def influence(m, M):
    """Innovations of an ARMA model, linear parts of their autocorrelations at 1 to M lags, and the matrix of the effect of estimation."""
    c, fr = m.c, np.flatnonzero(m.free)
    b = m.b
    w = m.w[:, 0] - m.w[:, 1:] @ b if m.k else m.w[:, 0]
    a0 = len(m.phi)

    def err(v):
        x = c.copy()
        x[fr] = v
        return _css(w[:, None], *m.poly(x))[a0:, 0]
    x = c[fr]
    e = err(x)
    n = len(e)
    s2 = e @ e / n
    E = np.column_stack([np.r_[np.zeros(k), e[:n - k]] for k in range(1, M + 1)])
    P = e[:, None] * E / s2
    if not len(fr):
        return e, P, None
    h = 1e-4
    G = np.column_stack([(err(x + h * i) - err(x - h * i)) / (2 * h) for i in np.eye(len(x))])
    if not np.isfinite(G).all() or np.abs(G).max() > 1e12:
        return e, P, None
    D = E.T @ G / n / s2                                     # derivative of the autocorrelations
    J = G.T @ G / n / s2
    Ji = np.linalg.pinv(J)
    P = P - (G * e[:, None] / s2) @ Ji @ D.T
    w_, V = np.linalg.eigh(Ji)
    return e, P, D @ V * np.sqrt(np.maximum(w_, 0))


def weak(e, P, lags, B=999, block=1, seed=1):
    """Tests that only need innovations without autocorrelation, not independent ones: random weights (Zhu 2016), weighted chi-square law (Francq, Roy and Zakoian 2005), largest autocorrelation (Hill and Motegi 2020), spectral distribution (Shao 2011)."""
    n, M = P.shape
    r = acf(e, M)
    rng = np.random.default_rng(seed)
    k = int(np.ceil(n / block))
    Q = P - P.mean(0)
    R = np.empty((B, M))
    for i in range(0, B, 200):
        b = min(200, B - i)
        W = np.repeat(rng.exponential(1, (b, k)) - 1, block, 1)[:, :n]
        R[i:i + b] = W @ Q / n
    j = np.arange(1, M + 1)
    w = n * (n + 2) / (n - j)
    out = []
    pv = lambda s, d: float((1 + (d >= s).sum()) / (B + 1))
    for m in lags:
        s, d = float((w[:m] * r[:m] ** 2).sum()), (R[:, :m] ** 2 * n).sum(1)
        out.append((f"Zhu (2016), random weights, {m} lag{'s' * (m > 1)}", s, pv(s, d), "no serial correlation"))
        S = Q[:, :m].T @ Q[:, :m] / n
        for l in range(1, block):
            G = Q[l:, :m].T @ Q[:-l, :m] / n * (1 - l / block)
            S += G + G.T
        l = np.maximum(np.linalg.eigvalsh(S), 0)
        d = rng.chisquare(1, (20000, m)) @ l
        out.append((f"Francq, Roy and Zakoïan (2005), {m} lag{'s' * (m > 1)}", s, float((1 + (d >= s).sum()) / 20001), "no serial correlation"))
    s, d = float(np.sqrt(n) * np.abs(r).max()), np.sqrt(n) * np.abs(R).max(1)
    out.append((f"Hill and Motegi (2020), largest of {M} autocorrelations", s, pv(s, d), "no serial correlation"))
    g = 1 / (j * np.pi) ** 2
    s, d = float(n * (r ** 2 * g).sum()), n * (R ** 2) @ g
    out.append(("Shao (2011), Cramér-von Mises on the spectrum", s, pv(s, d), "no serial correlation"))
    return out, np.quantile(np.abs(R).max(1), .95), np.quantile(np.abs(R), .95, 0)


_SN = {}


def lobato(e, m, seed=7):
    """Lobato (2001): self-normalised statistic, no variance to estimate. Critical values by simulation."""
    n = len(e)
    z = e - e.mean()
    C = np.column_stack([np.r_[np.zeros(k), z[k:] * z[:n - k]] for k in range(1, m + 1)])
    c = C.mean(0)
    S = np.cumsum(C - c, 0)
    s = float(n * c @ np.linalg.pinv(S.T @ S / n ** 2) @ c)
    if m not in _SN:
        rng = np.random.default_rng(seed)
        D = np.empty(4000)
        for i in range(4000):
            u = rng.standard_normal((300, m))
            g = u.mean(0)
            F = np.cumsum(u - g, 0)
            D[i] = 300 * g @ np.linalg.solve(F.T @ F / 300 ** 2, g)
        _SN[m] = D
    return s, float((1 + (_SN[m] >= s).sum()) / 4001)


def montecarlo(m, lags, B=199, seed=1, how="norm", cb=None):
    """Lin and McLeod (2006), Mahdi and McLeod (2012): the statistics on samples of the fitted model, estimated again each time."""
    rng = np.random.default_rng(seed)
    M = max(lags)
    e = m.resid()[len(m.phi) if m.method == "CSS" else 0:]
    keys = ("lb", "mo", "pr2", "mm", "wlb", "wmo", "ml")
    k = int(m.free.sum())
    O = battery(e, M, k)
    n = m.n
    C = {q: np.ones(len(lags)) for q in keys}
    T = np.ones(len(lags))
    L = np.asarray(lags) - 1
    done = 0
    b0 = 100 + len(m.phi)
    from scipy.signal import lfilter
    for i in range(B):
        x = rng.standard_normal(n + b0) * np.sqrt(m.s2ml) if how == "norm" else rng.choice(e - e.mean(), n + b0)
        w = lfilter(np.r_[1., m.theta], np.r_[1., -m.phi], x)[b0:]
        try:
            f = Arima(w, (m.order[0], 0, m.order[2]), (m.seas[0], 0, m.seas[2]), m.s, const=bool(m.trend) or m.k > 0, method="CSS").fit(None if k else None)
        except Exception:
            continue
        S = battery(f.z[len(f.phi):], M, k)
        if not np.isfinite(S["lb"][0]).all():
            continue
        done += 1
        for q in keys:
            C[q] += np.nan_to_num(S[q][0][L], nan=np.inf) >= O[q][0][L]
        if cb and i % 10 == 0:
            cb((i + 1) / B)
    return {q: (O[q][0][L], C[q] / (done + 1)) for q in keys}, done


# ============================================================ dependence of any kind
@njit(cache=True)
def _dc(x, y):
    n = len(x)
    A, B = np.empty((n, n)), np.empty((n, n))
    for i in range(n):
        for j in range(n):
            A[i, j], B[i, j] = abs(x[i] - x[j]), abs(y[i] - y[j])
    a, b = np.empty(n), np.empty(n)
    for i in range(n):
        a[i], b[i] = A[i].mean(), B[i].mean()
    ma, mb = a.mean(), b.mean()
    c = u = v = 0.
    for i in range(n):
        for j in range(n):
            p, q = A[i, j] - a[i] - a[j] + ma, B[i, j] - b[i] - b[j] + mb
            c += p * q
            u += p * p
            v += q * q
    return max(c, 0.) / n ** 2, np.sqrt(max(c, 0.) / np.sqrt(u * v)) if u * v > 0 else 0.


@njit(cache=True)
def _dcs(x, m):
    n = len(x)
    V, R = np.empty(m), np.empty(m)
    for k in range(1, m + 1):
        V[k - 1], R[k - 1] = _dc(x[k:], x[:n - k])
    return V, R


def distance(x, m, B=199, seed=1, cb=None):
    """Auto-distance correlation (Zhou 2012; Fokianos and Pitsillou 2017): zero only without dependence of any kind."""
    z = np.asarray(x, float)
    if len(z) > 700:                                         # the last periods, to keep the work small
        z = z[-700:]
    n = len(z)
    V, R = _dcs(z, m)
    rng = np.random.default_rng(seed)
    D, T = np.empty((B, m)), np.empty(B)
    j = np.arange(1, m + 1)
    w = (n - j) * (1 - j / (m + 1)) ** 2                    # Bartlett kernel
    for i in range(B):
        a, D[i] = _dcs(rng.permutation(z), m)
        T[i] = w @ a
        if cb and i % 10 == 0:
            cb((i + 1) / B)
    s = float(w @ V)
    return dict(r=R, band=np.quantile(D, .95, 0), p=(1 + (D >= R).sum(0)) / (B + 1), stat=s, pt=float((1 + (T >= s).sum()) / (B + 1)), n=n)


def xi(x, m, seed=1):
    """Chatterjee (2021): rank coefficient between a period and the one k before; near one when the past fixes the present, linear or not."""
    n0, out = len(x), []
    rng = np.random.default_rng(seed)
    for k in range(1, m + 1):
        a, b = x[:n0 - k], x[k:]
        n = len(a)
        o = np.lexsort((rng.random(n), a))
        r = stats.rankdata(b[o], "max")
        l = n + 1 - stats.rankdata(b[o], "min")
        out.append(1 - n * np.abs(np.diff(r)).sum() / (2 * (l * (n - l)).sum()))
    return np.array(out), np.sqrt(2 / 5 / (n0 - np.arange(1, m + 1)))


def supband(n, m, level=.95):
    """Limit that covers m autocorrelations together, not one at a time."""
    return float(stats.norm.ppf(.5 + level ** (1 / m) / 2) / np.sqrt(n))


def partialhc(x, m):
    """Partial autocorrelations with standard errors that allow a changing variance."""
    n, p, s = len(x), np.full(m, np.nan), np.full(m, np.nan)
    for k in range(1, m + 1):
        if n - k < 2 * k + 5:
            break
        Z = np.column_stack([np.ones(n - k)] + [x[k - j:n - j] for j in range(1, k + 1)])
        G = np.linalg.pinv(Z.T @ Z)
        b = G @ Z.T @ x[k:]
        u = x[k:] - Z @ b
        p[k - 1], s[k - 1] = b[-1], np.sqrt(((Z @ G[-1]) ** 2 * u ** 2).sum() * (n - k) / (n - 2 * k - 1))
    return p, s
