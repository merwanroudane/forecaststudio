"""Description of single series: outliers, turning points, change points, trends and cycles, linearity, normality.

Developed by Dr Merwan Roudane (merwanroudane920@gmail.com, https://github.com/merwanroudane).
"""
import numpy as np
from scipy import ndimage, optimize, signal, sparse, stats
from scipy.sparse.linalg import spsolve
from .base import ModelError
from .ur import arfit, bw, lrv, out


# ================================================================ outliers
def _runmed(x, k):
    n = len(x)
    m = np.array([np.median(x[max(0, i - k):i + k + 1]) for i in range(n)])
    s = np.array([1.4826 * np.median(np.abs(x[max(0, i - k):i + k + 1] - m[i])) for i in range(n)])
    return m, s


def hampel(x, k=5, c=3.):
    """Distance from the running median in robust standard deviations."""
    m, s = _runmed(x, k)
    z = np.where(s > 0, np.abs(x - m) / np.where(s > 0, s, 1), 0)
    return z, z > c, m


def tukey(x, c=1.5):
    a, b = np.quantile(x, [.25, .75])
    return (x < a - c * (b - a)) | (x > b + c * (b - a)), (a - c * (b - a), b + c * (b - a))


def gesd(x, r=None, alpha=.05):
    """Rosner (1983): generalised extreme studentised deviate, up to r outliers. Returns positions and the table."""
    n = len(x)
    r = r or max(1, n // 20)
    i, R, best = np.arange(n), [], 0
    z = x.astype(float)
    for k in range(1, r + 1):
        s = z.std(ddof=1)
        if s == 0:
            break
        j = int(np.argmax(np.abs(z - z.mean())))
        g = abs(z[j] - z.mean()) / s
        q = stats.t.ppf(1 - alpha / (2 * (n - k + 1)), n - k - 1)
        l = (n - k) * q / np.sqrt((n - k - 1 + q * q) * (n - k + 1))
        R.append((k, int(i[j]), float(x[i[j]]), g, l))
        if g > l:
            best = k
        z, i = np.delete(z, j), np.delete(i, j)
    return [a[1] for a in R[:best]], R


def stl_parts(x, per, robust=True):
    if per > 1 and len(x) >= 2 * per + 1:
        from statsmodels.tsa.seasonal import STL
        s = STL(x, period=per, robust=robust).fit()
        return s.trend, s.seasonal, s.resid
    from statsmodels.nonparametric.smoothers_lowess import lowess
    t = np.arange(len(x))
    m = lowess(x, t, min(.5, max(.15, 12 / len(x))), it=3 if robust else 0, return_sorted=False)
    return m, np.zeros(len(x)), x - m


KIND = {"AO": "Additive: one period", "LS": "Level shift: permanent", "TC": "Transitory change: fades away", "IO": "Innovational: through the dynamics"}


def _effects(phi, d, n, delta=.7):
    """Residual patterns of each outlier type for an AR(p) in the d-th difference, starting at the date."""
    pi = np.r_[1, -phi]
    if d:
        pi = np.convolve(pi, [1, -1])
    o = np.zeros(n)
    o[:min(n, len(pi))] = pi[:n]
    f = lambda x: np.convolve(o, x)[:n]
    e = np.zeros(n)
    e[0] = 1
    return {"IO": e, "AO": o, "LS": f(np.ones(n)), "TC": f(delta ** np.arange(n))}


def chenliu(y, d=1, p=None, c=3.5, kinds=("AO", "LS", "TC"), maxit=20):
    """Chen and Liu (1993): detects additive, level-shift, transitory and innovational outliers one by one, re-estimating the autoregression, then keeps the jointly significant ones."""
    T = len(y)
    found = []

    def series(k, b, phi):
        x = np.zeros(T)
        if k == "AO":
            x[b] = 1
        elif k == "LS":
            x[b:] = 1
        elif k == "TC":
            x[b:] = .7 ** np.arange(T - b)
        else:
            q = np.r_[1, -phi]
            q = np.convolve(q, [1, -1]) if d else q
            i = np.zeros(T - b)
            i[0] = 1
            x[b:] = signal.lfilter([1.], q, i)
        return x

    def resid(z):
        w = np.diff(z) if d else z - z.mean()
        w = w - np.median(w) if d else w
        a = arfit(w, p if p is not None else 8, 2, p)
        phi = np.asarray(a["phi"])
        return np.r_[np.zeros(len(w) - len(a["e"]) + (T - len(w))), a["e"]], phi, T - len(a["e"])

    def joint(z, F, phi, s0):
        X = np.column_stack([series(k, b, phi) for k, b in F])
        q = np.r_[1, -phi]
        q = np.convolve(q, [1, -1]) if d else q
        fl = lambda v: signal.lfilter(q, [1.], v, axis=0)[s0:]
        A, w = np.column_stack([fl(X), np.ones(T - s0)]), fl(z)
        b = np.linalg.lstsq(A, w, rcond=None)[0]
        u = w - A @ b
        s = 1.483 * np.median(np.abs(u - np.median(u)))
        se = s * np.sqrt(np.diag(np.linalg.pinv(A.T @ A)))
        return b[:-1], b[:-1] / se[:-1], X
    z = y.astype(float).copy()
    for _ in range(maxit):
        e, phi, s0 = resid(z)
        s = 1.483 * np.median(np.abs(e[s0:] - np.median(e[s0:])))
        if s <= 0:
            break
        best = None
        G = _effects(phi, d, T)
        for b in range(s0, T - 1):
            for k in kinds:
                x = G[k][:T - b]
                xx = x @ x
                t = (x @ e[b:]) / xx * np.sqrt(xx) / s
                if (best is None or abs(t) > abs(best[0])) and (k, b) not in found and not any(a == b for _, a in found):
                    best = t, k, b
        if best is None or abs(best[0]) < c:
            break
        found.append(best[1:])
        w, tt, X = joint(y, found, phi, s0)
        z = y - X @ w
    while found:
        e, phi, s0 = resid(z)
        w, tt, X = joint(y, found, phi, s0)
        j = int(np.argmin(np.abs(tt)))
        if abs(tt[j]) >= c:
            break
        found.pop(j)
        z = y - joint(y, found, phi, s0)[2] @ joint(y, found, phi, s0)[0] if found else y.copy()
    if not found:
        return [], y.copy()
    o = sorted((b, k, float(a), float(t)) for (k, b), a, t in zip(found, w, tt))
    return o, y - X @ w


# ================================================================ turning points
def turnpoints(x):
    """Kendall (1976), as in pastecs: every local peak and pit, the test of randomness and the information of each point."""
    x = np.asarray(x, float)
    i = np.r_[0, np.flatnonzero(np.diff(x) != 0) + 1]                 # ties count as one point
    v, n = x[i], len(i)
    pk = np.r_[False, (v[1:-1] > v[:-2]) & (v[1:-1] > v[2:]), False]
    pt = np.r_[False, (v[1:-1] < v[:-2]) & (v[1:-1] < v[2:]), False]
    tp = np.flatnonzero(pk | pt)
    k = len(tp)
    m, s2 = 2 * (n - 2) / 3, (16 * n - 29) / 90
    z = (k - m) / np.sqrt(s2)
    P = []
    for a, j in enumerate(tp):                                        # probability of a longer or equal phase on both sides
        l, r = j - (tp[a - 1] if a else 0), (tp[a + 1] if a + 1 < k else n - 1) - j
        from math import gamma
        w = 2 / (gamma(l + 1.) * gamma(r + 1.) * (l + r + 1)) if l + r < 150 else 0.
        P.append(w)
    P = np.array(P)
    return dict(n=n, k=k, expected=m, z=z, p=2 * stats.norm.sf(abs(z)), pos=i[tp], peak=pk[tp], prob=P, info=np.where(P > 0, -np.log2(np.where(P > 0, P, 1)), np.inf))


BB = {12: (5, 5, 15), 4: (2, 2, 5), 1: (1, 1, 2), 52: (20, 20, 60)}


def bry(x, per=12, win=None, phase=None, cycle=None):
    """Bry and Boschan (1971) dating in the version of Harding and Pagan (2002)."""
    a, b, c = BB.get(per, (5, 5, 15))
    k, ph, cy = win or a, phase or b, cycle or c
    n = len(x)
    P = [(t, 1) for t in range(k, n - k) if x[t] == x[t - k:t + k + 1].max() and x[t] > x[t - k] and x[t] > x[t + k]] + [(t, -1) for t in range(k, n - k) if x[t] == x[t - k:t + k + 1].min() and x[t] < x[t - k] and x[t] < x[t + k]]
    P = sorted(P)

    def alt(P):
        o = []
        for t, s in P:
            if o and o[-1][1] == s:
                if s * x[t] > s * x[o[-1][0]]:
                    o[-1] = (t, s)
            else:
                o.append((t, s))
        return o
    P = alt(P)
    for _ in range(200):
        bad = None
        for i in range(len(P) - 2):                                   # full cycles
            if P[i + 2][0] - P[i][0] < cy:
                bad = i if P[i][1] * x[P[i][0]] < P[i][1] * x[P[i + 2][0]] else i + 2
                break
        if bad is None:
            for i in range(len(P) - 1):                               # phases
                if P[i + 1][0] - P[i][0] < ph:
                    bad = i + 1
                    break
        if bad is None:
            break
        P = alt(P[:bad] + P[bad + 1:])
    return P


def phases(x, P):
    """Duration, amplitude, cumulated movement and excess of expansions and contractions."""
    R = []
    for (a, s), (b, _) in zip(P[:-1], P[1:]):
        d, m = b - a, x[b] - x[a]
        c = (x[a + 1:b + 1] - x[a]).sum() - .5 * m
        R.append((a, b, "Expansion" if s < 0 else "Contraction", d, m, c, (c - .5 * d * m) / d))
    return R


def inflections(x, win=None):
    """Points where the curvature of the smoothed series changes sign (local cubic, Savitzky and Golay 1964)."""
    n = len(x)
    w = win or max(7, n // 10)
    w += 1 - w % 2
    w = min(w, n - 1 + n % 2)
    s = signal.savgol_filter(x, w, 3)
    d1, d2 = signal.savgol_filter(x, w, 3, 1), signal.savgol_filter(x, w, 3, 2)
    d2 = signal.savgol_filter(d2, w, 2)
    i = np.flatnonzero(np.sign(d2[1:]) != np.sign(d2[:-1])) + 1
    i = i[(i > w // 4) & (i < n - w // 4)]
    keep = []
    for j in i:
        if not keep or j - keep[-1] >= max(3, w // 4):
            keep.append(int(j))
    return s, d1, d2, [(j, "accelerates after" if d2[min(j + 1, n - 1)] > 0 else "slows after", float(d1[j])) for j in keep]


# ================================================================ change points and trend
def changepoints(x):
    """Pettitt, Buishand, standard normal homogeneity, and CUSUM with a long-run variance."""
    n = len(x)
    r = stats.rankdata(x)
    U = 2 * np.cumsum(r) - np.arange(1, n + 1) * (n + 1)
    k = int(np.argmax(np.abs(U[:-1])))
    K = abs(U[k])
    o = [("Pettitt", K, min(1., 2 * np.exp(-6 * K ** 2 / (n ** 3 + n ** 2))), k + 1)]
    z = (x - x.mean()) / x.std()
    S = np.cumsum(z)
    R = np.random.default_rng(5).standard_normal((4000, n))
    R = (R - R.mean(1, keepdims=True)) / R.std(1, keepdims=True)
    C = np.cumsum(R, 1)
    j = np.arange(1, n)
    q = np.abs(S).max() / np.sqrt(n)
    o.append(("Buishand Q", q, (np.abs(C).max(1) / np.sqrt(n) >= q).mean(), int(np.argmax(np.abs(S))) + 1))
    g = lambda c: c[..., :-1] ** 2 / j + (c[..., -1:] - c[..., :-1]) ** 2 / (n - j)
    t = g(S)
    o.append(("Standard normal homogeneity", t.max(), (g(C).max(1) >= t.max()).mean(), int(np.argmax(t)) + 1))
    b = np.abs(np.cumsum(x - x.mean())) / np.sqrt(n * lrv(x - x.mean(), "bartlett", bw(n)))
    kk = np.arange(1, 100)
    o.append(("CUSUM, allows serial correlation", b.max(), float(np.clip(2 * ((-1.) ** (kk + 1) * np.exp(-2 * kk ** 2 * b.max() ** 2)).sum(), 0, 1)), int(np.argmax(b)) + 1))
    return o


def mannkendall(x):
    """Mann-Kendall with the variance corrected for serial correlation (Hamed and Rao 1998), and the slope of Sen."""
    n = len(x)
    i, j = np.triu_indices(n, 1)
    S = np.sign(x[j] - x[i]).sum()
    _, t = np.unique(x, return_counts=True)
    v = (n * (n - 1) * (2 * n + 5) - (t * (t - 1) * (2 * t + 5)).sum()) / 18
    sl = np.median((x[j] - x[i]) / (j - i))
    r = stats.rankdata(x - sl * np.arange(n))
    r = r - r.mean()
    ac = np.array([(r[k:] @ r[:-k]) / (r @ r) for k in range(1, n - 1)])
    k = np.arange(1, n - 1)
    ac = np.where(np.abs(ac) > 1.96 / np.sqrt(n), ac, 0)
    cf = 1 + 2 / (n * (n - 1) * (n - 2)) * ((n - k) * (n - k - 1) * (n - k - 2) * ac).sum()
    z = lambda w: (S - np.sign(S)) / np.sqrt(w) if S else 0.
    a, b = z(v), z(v * max(cf, .05))
    return dict(tau=S / (n * (n - 1) / 2), z=a, p=2 * stats.norm.sf(abs(a)), zc=b, pc=2 * stats.norm.sf(abs(b)), slope=sl)


# ================================================================ filters
def hp(x, lam):
    n = len(x)
    D = sparse.diags([1., -2., 1.], [0, 1, 2], shape=(n - 2, n)).tocsc()
    t = spsolve(sparse.eye(n).tocsc() + lam * D.T @ D, x)
    return t, x - t


def bk(x, lo, hi, K):
    a, b = 2 * np.pi / hi, 2 * np.pi / lo
    j = np.arange(1, K + 1)
    w = np.r_[(b - a) / np.pi, (np.sin(j * b) - np.sin(j * a)) / (np.pi * j)]
    w = np.r_[w[:0:-1], w]
    w -= w.mean()
    c = np.full(len(x), np.nan)
    c[K:-K] = np.convolve(x, w[::-1], "valid")
    return x - c, c


def cf(x, lo, hi, drift=True):
    """Christiano and Fitzgerald (2003), random-walk version."""
    n = len(x)
    z = x - np.arange(n) * (x[-1] - x[0]) / (n - 1) if drift else x
    a, b = 2 * np.pi / hi, 2 * np.pi / lo
    j = np.arange(1, n)
    B = np.r_[(b - a) / np.pi, (np.sin(j * b) - np.sin(j * a)) / (np.pi * j)]
    c = np.zeros(n)
    for t in range(n):
        w = np.zeros(n)
        i = np.abs(np.arange(n) - t)
        w[1:-1] = B[i[1:-1]]
        if n - 1 > t:
            w[-1] = -B[0] / 2 - B[1:n - 1 - t].sum()
        if t > 0:
            w[0] = -B[0] / 2 - B[1:t].sum()
        if t == 0:
            w[0] = B[0] / 2
        if t == n - 1:
            w[-1] = B[0] / 2
        c[t] = w @ z
    return x - c, c


def hamilton(x, h, p):
    """Hamilton (2018): residual of a regression of the series on its values h periods earlier."""
    n = len(x)
    X = np.column_stack([np.ones(n - h - p + 1)] + [x[p - 1 - i:n - h - i] for i in range(p)])
    y = x[h + p - 1:]
    f = X @ np.linalg.lstsq(X, y, rcond=None)[0]
    a = np.full(h + p - 1, np.nan)
    return np.r_[a, f], np.r_[a, y - f]


def bn(x, p):
    """Beveridge and Nelson (1981) from an AR(p) of the first differences."""
    d = np.diff(x)
    m = d.mean()
    a = arfit(d - m, max(p, 1), 1, p)
    phi = np.asarray(a["phi"])
    F = np.zeros((p, p))
    F[0] = phi
    F[1:, :-1] = np.eye(p - 1)
    Z = np.column_stack([np.r_[np.zeros(i), (d - m)[:len(d) - i]] for i in range(p)])
    c = -(Z @ (F @ np.linalg.inv(np.eye(p) - F)).T)[:, 0]
    c = np.r_[np.nan, c]
    return x - c, c


# ================================================================ linearity, dependence, normality
def _rss(y, X):
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    e = y - X @ b
    return e @ e, e, X @ b


def _lagm(x, p):
    return np.column_stack([np.ones(len(x) - p)] + [x[p - j:len(x) - j] for j in range(1, p + 1)]), x[p:]


def _Ft(name, r0, r1, q, df, null="linearity"):
    f = (r0 - r1) / q / (r1 / df)
    return out(name, f, None, stats.f.ppf([.99, .95, .9], q, df), stats.f.sf(f, q, df), "right", null, "F distribution")


def linearity(x, p):
    """Tests of a linear autoregression of order p against general nonlinearity."""
    X, y = _lagm(x, p)
    n = len(y)
    r0, e, f = _rss(y, X)
    k = p + 1
    L = X[:, 1:]
    s = (L - L.mean(0)) / L.std(0)
    ix = [(i, j) for i in range(p) for j in range(i, p)]
    Q = np.column_stack([s[:, i] * s[:, j] for i, j in ix])
    C = np.column_stack([s[:, i] * s[:, j] * s[:, m] for i, j in ix for m in range(j, p)])
    o = []
    v = _rss(f ** 2, X)[1]                                            # Keenan (1985)
    g = (v @ e) ** 2 / (v @ v)
    o.append(_Ft("Keenan", r0, r0 - g, 1, n - 2 * p - 2))
    z = np.column_stack([X, f ** 2, f ** 3])
    o.append(_Ft("Ramsey RESET, powers 2 and 3", r0, _rss(y, z)[0], 2, n - k - 2))
    if n > k + Q.shape[1] + 5:
        o.append(_Ft("Tsay", r0, _rss(y, np.column_stack([X, Q]))[0], Q.shape[1], n - k - Q.shape[1]))
    A = np.column_stack([Q, C])
    if n > k + A.shape[1] + 10:
        o.append(_Ft("Teräsvirta neural network", r0, _rss(y, np.column_stack([X, A]))[0], A.shape[1], n - k - A.shape[1]))
    R = np.random.default_rng(11)                                     # Lee, White and Granger (1993)
    u = (L - L.min(0)) / np.ptp(L, 0)
    G = R.uniform(-2, 2, (p + 1, 10))
    H = 1 / (1 + np.exp(-np.column_stack([np.ones(n), u]) @ G))
    pc = np.linalg.svd(H - H.mean(0), full_matrices=False)[0][:, 1:3]
    e1 = _rss(e, np.column_stack([X, pc]))[0]
    lm = n * (1 - e1 / r0)
    o.append(out("White neural network", lm, None, stats.chi2.ppf([.99, .95, .9], 2), stats.chi2.sf(lm, 2), "right", "linearity", "χ² distribution"))
    return o, e


def harveyleybourne(y, p=1):
    """Harvey and Leybourne (2007) and Harvey, Leybourne and Xiao (2008): linearity tests that do not need to know the order of integration."""
    T = len(y)
    d = np.diff(y)

    def W(dep, X, q, white=False):
        b, *_ = np.linalg.lstsq(X, dep, rcond=None)
        e = dep - X @ b
        V = np.linalg.pinv(X.T @ X)
        S = V @ (X * (e ** 2)[:, None]).T @ X @ V if white else V * (e @ e) / (len(dep) - X.shape[1])
        i = q
        return float(b[i] @ np.linalg.solve(S[np.ix_(i, i)], b[i]))
    a = max(1, p)
    n0 = a + 1
    D = [d[n0 - 1 - j:T - 1 - j] for j in range(1, a + 1)]
    l, Y = y[n0 - 1:-1], y[n0:]
    c = np.ones(len(Y))
    w0 = W(Y, np.column_stack([c, l, l ** 2, l ** 3] + D), [2, 3])
    dl = d[n0 - 2:T - 2]
    w1 = W(d[n0 - 1:], np.column_stack([dl, dl ** 2, dl ** 3] + D[1:]), [1, 2])
    from .ur import adf, regress, dem
    u = adf(y, "c", 8, "aic")["t"]
    e = y - y.mean()
    S = (np.cumsum(e) ** 2).sum() / T ** 2 / lrv(e, "bartlett", bw(T))
    lam = np.exp(-.1 * (u / S) ** 2)
    w = (1 - lam) * w0 + lam * w1
    return out("Harvey-Leybourne-Xiao, any order of integration", w, a, stats.chi2.ppf([.99, .95, .9], 2), stats.chi2.sf(w, 2), "right", "linearity", "χ² distribution")


def depend(e, m):
    """Portmanteau tests of a series and of its squares."""
    n = len(e)
    r = lambda z: np.array([((z - z.mean())[k:] @ (z - z.mean())[:-k]) / ((z - z.mean()) @ (z - z.mean())) for k in range(1, m + 1)])
    k = np.arange(1, m + 1)
    q1, q2 = (n * (n + 2) * (r(v) ** 2 / (n - k)).sum() for v in (e, e * e))
    X, y = _lagm(e * e, m)
    a = len(y) * (1 - _rss(y, X)[0] / ((y - y.mean()) ** 2).sum())
    c = stats.chi2.ppf([.99, .95, .9], m)
    return [out(f"Ljung-Box, {m} lags", q1, None, c, stats.chi2.sf(q1, m), "right", "no serial correlation", "χ² distribution"), out(f"McLeod-Li, {m} lags", q2, None, c, stats.chi2.sf(q2, m), "right", "no ARCH or nonlinearity", "χ² distribution"), out(f"ARCH LM, {m} lags", a, None, c, stats.chi2.sf(a, m), "right", "no ARCH", "χ² distribution")]


def bds(e, dims=4, eps=(.5, 1., 1.5, 2.)):
    from statsmodels.tsa.stattools import bds as f
    R = []
    for a in eps:
        s, p = f(e, max_dim=dims, epsilon=a * e.std(ddof=1))
        R += [(a, m + 2, float(v), float(q)) for m, (v, q) in enumerate(zip(np.atleast_1d(s), np.atleast_1d(p)))]
    return R


def runs(x):
    s = x > np.median(x)
    n1, n2, r = s.sum(), (~s).sum(), 1 + (s[1:] != s[:-1]).sum()
    m = 2 * n1 * n2 / (n1 + n2) + 1
    v = (m - 1) * (m - 2) / (n1 + n2 - 1)
    z = (r - m) / np.sqrt(v)
    return out("Runs test", z, None, None, 2 * stats.norm.sf(abs(z)), "right", "randomness", "Normal distribution")


def normality(x):
    from statsmodels.stats.diagnostic import lilliefors, normal_ad
    j = stats.jarque_bera(x)
    a, s = normal_ad(x), stats.shapiro(x) if len(x) <= 5000 else (np.nan, np.nan)
    l, d = lilliefors(x), stats.normaltest(x)
    return [("Jarque-Bera", float(j[0]), float(j[1])), ("Doornik-type skewness and kurtosis", float(d[0]), float(d[1])), ("Shapiro-Wilk", float(s[0]), float(s[1])), ("Anderson-Darling", float(a[0]), float(a[1])), ("Lilliefors", float(l[0]), float(l[1]))]


def acf(x, m):
    z = x - x.mean()
    r = np.array([z[k:] @ z[:-k] / (z @ z) for k in range(1, m + 1)])
    p, phi = np.zeros(m), np.zeros(0)
    for k in range(m):                                                # Durbin and Levinson
        a = (r[k] - phi @ r[:k][::-1]) / (1 - phi @ r[:k]) if k else r[0]
        phi = np.r_[phi - a * phi[::-1], a]
        p[k] = a
    return r, p
