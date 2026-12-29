"""Autocorrelations of one series and of two: ordinary, robust to changing variance, robust to outliers; tests, identification of the orders."""
import numpy as np
from numba import njit
from scipy import stats
from .base import ModelError
from .rarima import mscale, tau, eta, _rkf, _start, B1, B2, C1

ROB = {"qn": "Pairwise scales, Qn (Ma and Genton 2000)", "tau": "Pairwise scales, τ (Gnanadesikan and Kettenring 1972)", "ssd": "Pairwise scales, fast Qn (Smirnov and Shevlyakov 2014)", "mad": "Pairwise scales, median absolute deviation",
       "spear": "Ranks, Spearman", "kend": "Ranks, Kendall", "gauss": "Ranks, normal scores", "quad": "Signs around the median, quadrant", "sign": "Spatial signs (Dürre, Vogel and Fried 2015)",
       "trim": "Trimmed (Chan and Wei 1992)", "ra": "Bounded observations, Huber (Bustos and Yohai 1986)", "bi": "Biweight midcorrelation", "bireg": "Robust regression in both directions", "flt": "Robust autoregressive filter (Masreliez 1975)"}
PAC = {"dl": "Durbin-Levinson recursion on the autocorrelations", "ols": "Regression on the lags, last coefficient", "burg": "Burg"}


# ============================================================ ordinary
def durbin(r):
    """Partial autocorrelations from autocorrelations at lags 1, 2, ..."""
    m = len(r)
    f, p = np.zeros(m), np.zeros(m)
    v = 1.
    for k in range(m):
        a = (r[k] - f[:k] @ r[:k][::-1]) / v if v > 1e-12 else np.nan
        p[k] = a
        if not np.isfinite(a) or abs(a) >= 1:
            p[k] = np.clip(a, -1, 1) if np.isfinite(a) else np.nan
            p[k + 1:] = np.nan
            break
        f[:k] = f[:k] - a * f[:k][::-1]
        f[k] = a
        v *= 1 - a * a
    return p


def acf(x, m, unbiased=False):
    z = x - x.mean()
    n = len(z)
    r = np.array([z[k:] @ z[:n - k] for k in range(1, m + 1)]) / (z @ z)
    return r * n / (n - np.arange(1, m + 1)) if unbiased else r


def pacf(x, m, how="dl", r=None):
    n = len(x)
    if how == "dl":
        return durbin(acf(x, m) if r is None else r)
    z = x - x.mean()
    if how == "burg":
        f, b, p = z.copy(), z.copy(), np.zeros(m)
        for k in range(m):
            u, v = f[k + 1:], b[k:n - 1]
            p[k] = 2 * (u @ v) / (u @ u + v @ v)
            f[k + 1:], b[k + 1:] = u - p[k] * v, v - p[k] * u
        return p
    p = np.full(m, np.nan)
    for k in range(1, m + 1):
        if n - k < k + 3:
            break
        Z = np.column_stack([np.ones(n - k)] + [x[k - j:n - j] for j in range(1, k + 1)])
        p[k - 1] = np.linalg.lstsq(Z, x[k:], rcond=None)[0][-1]
    return p


def bartlett(r, n):
    """Standard errors when the process is a moving average of the order before each lag."""
    return np.sqrt((1 + 2 * np.r_[0, np.cumsum(r ** 2)[:-1]]) / n)


def hetero(x, m, lam=2.576, y=None):
    """Dalla, Giraitis and Phillips (2022): t statistics valid without identical distributions or constant variance, and the cumulative tests.

    With y: correlation of x(t) with y(t - k), k = 0 to m."""
    n = len(x)
    a = x - x.mean()
    b = a if y is None else y - y.mean()
    K = range(1, m + 1) if y is None else range(0, m + 1)
    E = np.zeros((n, len(K)))
    for j, k in enumerate(K):
        E[k:, j] = a[k:] * b[:n - k]
    q = np.sqrt((E ** 2).sum(0))
    t = E.sum(0) / q
    r = E.sum(0) / np.sqrt((a @ a) * (b @ b))
    R = (E.T @ E) / np.outer(q, q)
    T = E.sum(0)[:, None] * E.sum(0)[None]
    th = np.abs((E.T @ E) / np.sqrt(np.maximum((E ** 2).T @ (E ** 2), 1e-300)))       # t statistics of the products
    Rs = np.where(th > lam, R, 0)
    np.fill_diagonal(Rs, 1)
    Q = np.empty(len(K))
    for j in range(len(K)):
        Q[j] = t[:j + 1] @ np.linalg.pinv(Rs[:j + 1, :j + 1]) @ t[:j + 1]
    return dict(r=r, t=t, se=np.abs(r / np.where(t == 0, np.inf, t)), Q=Q, p=2 * stats.norm.sf(np.abs(t)), pQ=stats.chi2.sf(Q, np.arange(1, len(K) + 1)), R=Rs, wse=q / np.sqrt((a @ a) * (b @ b)))


# ============================================================ robust to outliers
@njit(cache=True)
def _qn(x):
    """Rousseeuw and Croux: an order statistic of all the pairwise distances. The search halves the range until few pairs are left, then takes the exact value among them."""
    x = np.sort(x)
    n = len(x)
    h = n // 2 + 1
    q = h * (h - 1) // 2
    lo, hi, clo, chi = -1., x[-1] - x[0], 0, n * (n - 1) // 2
    for _ in range(60):
        if chi - clo <= 2 * n:
            break
        t = .5 * (max(lo, 0.) + hi)
        if t <= lo or t >= hi:
            break
        c, i = 0, 0
        for j in range(n):                                    # pairs at a distance of t or less
            while x[j] - x[i] > t:
                i += 1
            c += j - i
        if c >= q:
            hi, chi = t, c
        else:
            lo, clo = t, c
    d = np.empty(chi - clo)
    k, i = 0, 0
    for j in range(n):
        while x[j] - x[i] > hi:
            i += 1
        for m in range(i, j):
            v = x[j] - x[m]
            if v > lo:
                d[k] = v
                k += 1
            else:
                break
    return 2.21914 * np.partition(d[:k], q - clo - 1)[q - clo - 1]


@njit(cache=True)
def _mad(x):
    return 1.4826 * np.median(np.abs(x - np.median(x)))


@njit(cache=True)
def _fqn(x):
    """Smirnov and Shevlyakov: one step from the median absolute deviation."""
    s = _mad(x)
    if s <= 0:
        return 0.
    u = ((x - np.median(x)) / s) ** 2
    e = np.exp(-u / 2)
    z1 = e.sum()
    z2 = (u * e).sum()
    return s * (1 - (z1 - len(x) / np.sqrt(2)) / z2)


@njit(cache=True)
def _tsc(x):
    """Tau scale of Maronna and Zamar (2002), with its location."""
    m = np.median(x)
    s = np.median(np.abs(x - m))
    if s <= 0:
        return 0.
    w = np.maximum(0, 1 - ((x - m) / (4.5 * s)) ** 2) ** 2
    mu = (w * x).sum() / w.sum()
    return s * np.sqrt(np.minimum(((x - mu) / s) ** 2, 9.).mean())


@njit(cache=True)
def _scale(x, k):
    return _qn(x) if k == 0 else _tsc(x) if k == 1 else _fqn(x) if k == 2 else _mad(x)


@njit(cache=True)
def _gk(u, v, k):
    a, b = _scale(u, k), _scale(v, k)
    if a <= 0 or b <= 0:
        return np.nan
    p, q = _scale(u / a + v / b, k) ** 2, _scale(u / a - v / b, k) ** 2
    return (p - q) / (p + q) if p + q > 0 else np.nan


@njit(cache=True)
def _kend(u, v):
    n, s, a, b = len(u), 0., 0., 0.
    for i in range(n):
        for j in range(i):
            x, y = np.sign(u[i] - u[j]), np.sign(v[i] - v[j])
            s += x * y
            a += x * x
            b += y * y
    return s / np.sqrt(a * b)


_TAB = {}


def _curve(kind, c):
    """Correlation of transformed normal pairs as a function of the correlation of the pair, for the correction of bounded and trimmed moments."""
    if (kind, c) not in _TAB:
        g = np.linspace(-6, 6, 241)
        w = np.exp(-g ** 2 / 2)
        w /= w.sum()
        R = np.linspace(-.995, .995, 81)
        X, Z = np.meshgrid(g, g, indexing="ij")
        W = np.outer(w, w)
        out = []
        for r in R:
            Y = r * X + np.sqrt(1 - r * r) * Z
            if kind == "ra":
                a, b = np.clip(X, -c, c), np.clip(Y, -c, c)
                out.append((W * a * b).sum() / (W * a * a).sum())
            else:
                i = (np.abs(X) <= c) & (np.abs(Y) <= c)
                out.append((W * i * X * Y).sum() / (W * i).sum() / ((W * (np.abs(X) <= c) * X * X).sum() / (W * (np.abs(X) <= c)).sum()))
        _TAB[kind, c] = np.r_[-1, R, 1], np.r_[-1, np.clip(out, -1, 1), 1] if kind == "ra" else np.r_[out[0] - 1e-3, out, out[-1] + 1e-3]
    return _TAB[kind, c]


def _undo(r, kind, c):
    x, y = _curve(kind, c)
    return float(np.interp(r, y, x))


@njit(cache=True)
def _slope(u, v):
    """MM-type slope of u on v through the medians, bisquare weights."""
    mu, mv = np.median(u), np.median(v)
    a, b = u - mu, v - mv
    s = _mad(a)
    B, best = 0., np.inf
    for j in range(39):                                      # a coarse search gives the beginning
        g = (j - 19) / 20 * 1.3 * s / max(_mad(b), 1e-300)
        q = np.median(np.abs(a - g * b))
        if q < best:
            best, B = q, g
    s = max(1.4826 * best, 1e-300)
    m = 0.
    for _ in range(50):
        e = a - m - B * b
        w = np.maximum(0, 1 - (e / (4.685 * s)) ** 2) ** 2
        # high leverage counts less
        w = w * np.minimum(1, 2.5 * _mad(b) / np.maximum(np.abs(b), 1e-300))
        sw = w.sum()
        if sw <= 0:
            break
        xb, yb = (w * b).sum() / sw, (w * a).sum() / sw
        n = (w * (b - xb) * (a - yb)).sum() / max((w * (b - xb) ** 2).sum(), 1e-300)
        m = yb - n * xb
        if abs(n - B) < 1e-10:
            B = n
            break
        B = n
    return B


def cor(u, v, how="qn", c=None):
    """Robust correlation of two samples of the same length."""
    if how in ("qn", "tau", "ssd", "mad"):
        return float(_gk(u, v, ("qn", "tau", "ssd", "mad").index(how)))
    if how in ("spear", "gauss"):
        a, b = stats.rankdata(u), stats.rankdata(v)
        if how == "gauss":
            a, b = stats.norm.ppf(a / (len(a) + 1)), stats.norm.ppf(b / (len(b) + 1))
        r = np.corrcoef(a, b)[0, 1]
        return float(2 * np.sin(np.pi * r / 6)) if how == "spear" else float(r)
    if how == "kend":
        return float(np.sin(np.pi / 2 * _kend(u, v)))
    a, b = u - np.median(u), v - np.median(v)
    if how == "quad":
        s = np.sign(a) * np.sign(b)
        return float(np.sin(np.pi / 2 * s.sum() / max(np.abs(s).sum(), 1)))
    a, b = a / max(_mad(u), 1e-300), b / max(_mad(v), 1e-300)
    if how == "sign":
        q = np.hypot(a, b)
        i = q > 0
        s = (a[i] * b[i] / q[i] ** 2).mean()                 # equal scales: s = (1 - sqrt(1 - r^2)) / (2 r)
        return float(np.clip(4 * s / (1 + 4 * s * s), -1, 1))
    if how == "ra":
        c = c or 1.37
        a, b = np.clip(a, -c, c), np.clip(b, -c, c)
        return _undo((a @ b) / np.sqrt((a @ a) * (b @ b)), "ra", c)
    if how == "bi":
        g = lambda x: x * np.maximum(0, 1 - (x / (9 / 1.4826)) ** 2) ** 2
        a, b = g(a), g(b)
        return float((a @ b) / np.sqrt((a @ a) * (b @ b)))
    if how == "bireg":
        p, q = _slope(u, v), _slope(v, u)
        return float(np.sign(p) * np.sqrt(min(max(p * q, 0), 1)))
    raise ModelError("Unknown correlation.")


def _trimmed(x, m, al):
    n = len(x)
    s = np.sort(x)
    g = max(1, int(al * n))
    L = ((x > s[g - 1]) & (x < s[n - g])).astype(float)
    z = (x - (x * L).sum() / L.sum()) * L
    c0 = (z @ z) / L.sum()
    c = float(stats.norm.ppf(1 - al))
    return np.array([_undo((z[k:] @ z[:n - k]) / max(L[k:] @ L[:n - k], 1) / c0, "trim", round(c, 3)) for k in range(1, m + 1)])


@njit(cache=True)
def _arf(y, f, s, c):
    """Innovations of an autoregression after the robust filter, and the filtered series."""
    n, p = len(y), len(f)
    P0 = np.eye(p) * 1.
    for _ in range(30):                                      # state variance of the lags, by iteration
        T = np.zeros((p, p))
        T[0] = f
        for i in range(1, p):
            T[i, i - 1] = 1
        N = T @ P0 @ T.T
        N[0, 0] += 1
        if np.abs(N - P0).max() < 1e-8:
            break
        P0 = N
    X, P = np.zeros(p), P0 * s * s
    E, C = np.empty(n), np.empty(n)
    for t in range(n):
        d = P[0, 0]
        v = y[t] - X[0]
        q = np.sqrt(max(d, 1e-300))
        u = v / q
        w = 1. if u == 0 else eta(u / c) / (u / c)
        E[t] = u
        K = P[:, 0] / max(d, 1e-300)
        X = X + K * w * v
        C[t] = X[0]
        P = P - w * np.outer(K, K) * d
        N = np.empty(p)
        N[0] = (f * X).sum()
        N[1:] = X[:-1]
        X = N
        T = np.zeros((p, p))
        T[0] = f
        for i in range(1, p):
            T[i, i - 1] = 1
        P = T @ P @ T.T
        P[0, 0] += s * s
    return E, C


@njit(cache=True)
def _arfit(y, m, b1, b2, c1):
    """Partial autocorrelations one after the other, each with the smallest scale of the filtered innovations."""
    p, f = np.zeros(m), np.zeros(0)
    sx = mscale(y, b1, c1)
    s = sx
    for k in range(m):
        def val(a):
            g = np.empty(k + 1)
            for i in range(k):
                g[i] = f[i] - a * f[k - 1 - i]
            g[k] = a
            z = s * np.sqrt(max(1 - a * a, 1e-6))
            E, _ = _arf(y, g, z, 1.25)
            r = tau(E[k + 1:], b1, b2, c1) * z
            return r, g
        best, A = np.inf, 0.
        for j in range(39):
            a = -.95 + .05 * j
            r = val(a)[0]
            if r < best:
                best, A = r, a
        h = .025
        while h > 5e-4:
            for a in (A - h, A + h):
                if abs(a) < .998:
                    r = val(a)[0]
                    if r < best:
                        best, A = r, a
            h /= 2
        p[k] = A
        f = val(A)[1]
        s = min(best, s)
    return p, f, s


def racf(x, m, how="qn", trim=.05):
    """Robust autocorrelations at lags 1 to m, and the partial ones when the method gives them directly."""
    n = len(x)
    if how == "trim":
        return _trimmed(x, m, trim), None
    if how == "flt":
        z = x - np.median(x)
        k = min(m, max(1, int(8 * (n / 100) ** .25)))
        p, f, s = _arfit(z, k, B1, B2, C1)
        r = np.zeros(m + 1)
        r[0] = 1
        g = np.zeros(0)
        for j in range(1, m + 1):                            # autocorrelations implied by the autoregression
            if j <= k:
                a = p[j - 1]
                d = 1 - (g @ r[1:j]) if j > 1 else 1.
                r[j] = a * d + (g @ r[1:j][::-1] if j > 1 else 0)
                g = np.r_[g - a * g[::-1], a]
            else:
                r[j] = g @ r[j - k:j][::-1]
        return r[1:], np.r_[p, np.zeros(m - k)]
    return np.array([cor(x[k:], x[:n - k], how) for k in range(1, m + 1)]), None


def psd(r):
    """Nearest valid autocorrelations: negative eigenvalues of the Toeplitz matrix become zero, the diagonals are averaged."""
    from scipy.linalg import toeplitz
    q = np.r_[1, np.nan_to_num(r)]
    m = len(q)
    for i in range(200):
        w, V = np.linalg.eigh(toeplitz(q))
        if w[0] > -1e-10:
            return q[1:], i > 0
        A = (V * np.maximum(w, 1e-8)) @ V.T
        q = np.array([np.diagonal(A, k).mean() for k in range(m)])
        q /= q[0]
    return q[1:], True


@njit(cache=True)
def _mmreg(X, y):
    """Bounded regression with the weights of the regressors, from least absolute deviations."""
    n, k = X.shape
    b = np.linalg.lstsq(X, y)[0]
    lev = np.ones(n)
    for j in range(1, k):
        z = np.abs(X[:, j] - np.median(X[:, j])) / max(_mad(X[:, j]), 1e-300)
        lev = np.minimum(lev, np.minimum(1, 2.5 / np.maximum(z, 1e-300)))
    for i in range(80):
        e = y - X @ b
        s = max(1.4826 * np.median(np.abs(e)), 1e-300)
        u = np.abs(e) / s
        w = lev / np.maximum(u, .05) if i < 40 else lev * np.maximum(0, 1 - (u / 4.685) ** 2) ** 2
        q = np.sqrt(w)
        N = np.linalg.lstsq(X * q.reshape(-1, 1), y * q)[0]
        d = np.abs(N - b).max()
        b = N
        if d < 1e-9:
            if i >= 40:
                break
    return b


def rpacf(x, m, r, how="dl"):
    """Partial autocorrelations from robust autocorrelations, or from robust regressions on the lags."""
    if how != "reg":
        return durbin(psd(r)[0])
    n, p = len(x), np.full(m, np.nan)
    z = (x - np.median(x)) / max(_mad(x), 1e-300)
    for k in range(1, m + 1):
        if n - k < 2 * k + 5:
            break
        p[k - 1] = _mmreg(np.column_stack([np.ones(n - k)] + [z[k - j:n - j] for j in range(1, k + 1)]), z[k:])[-1]
    return p


def permbands(x, m, how, B=199, seed=1, trim=.05, pac="dl", level=.95, cb=None):
    """Bands of the robust autocorrelations of a series without dependence: the same observations in random order."""
    rng = np.random.default_rng(seed)
    R, P = np.empty((B, m)), np.empty((B, m))
    for i in range(B):
        z = rng.permutation(x)
        r, p = racf(z, m, how, trim)
        R[i], P[i] = r, p if p is not None else rpacf(z, m, r, pac)
        if cb and i % 5 == 0:
            cb((i + 1) / B)
    a = (1 - level) / 2
    return dict(r=np.nanquantile(R, [a, 1 - a], 0), p=np.nanquantile(P, [a, 1 - a], 0), R=R, P=P)


# ============================================================ tests of no autocorrelation
def portmanteau(x, m, k=0):
    """Joint tests at lags 1 to m. k: estimated ARMA coefficients."""
    n = len(x)
    r = acf(x, m)
    p = durbin(r)
    j = np.arange(1, m + 1)
    c = {"Box and Pierce (1970)": n * np.cumsum(r ** 2), "Ljung and Box (1978)": n * (n + 2) * np.cumsum(r ** 2 / (n - j)), "Li and McLeod (1981)": n * np.cumsum(r ** 2) + j * (j + 1) / (2 * n),
         "Monti (1994), partial": n * (n + 2) * np.cumsum(p ** 2 / (n - j))}
    q = acf((x - x.mean()) ** 2, m)
    df = np.maximum(j - k, 0)
    out = {a: (v, df, np.where(df > 0, stats.chi2.sf(v, np.maximum(df, 1)), np.nan)) for a, v in c.items()}
    v = n * (n + 2) * np.cumsum(q ** 2 / (n - j))
    out["McLeod and Li (1983), squares"] = v, j, stats.chi2.sf(v, j)
    H = hetero(x, m)
    out["Dalla, Giraitis and Phillips (2022), robust"] = H["Q"], j, H["pQ"]
    # determinant test of Pena and Rodriguez (2006), normal approximation of the log version
    from scipy.linalg import toeplitz
    D = np.empty(m)
    for i in j:
        rr = r[:i] * np.sqrt((n + 2) / (n - j[:i]))
        s, l = np.linalg.slogdet(toeplitz(np.r_[1, rr]))
        D[i - 1] = -n / (i + 1) * l if s > 0 else np.nan
    a = 3 * (j + 1) * np.maximum(j - 2 * k, .1) ** 2 / (2 * (2 * j * (2 * j + 1) - 12 * (j + 1) * k))
    b = 3 * (j + 1) * np.maximum(j - 2 * k, .1) / (2 * j * (2 * j + 1) - 12 * (j + 1) * k)
    ok = (a > 0) & (b > 0)
    out["Peña and Rodríguez (2006), determinant"] = D, np.where(ok, a, np.nan), np.where(ok, stats.gamma.sf(D, np.where(ok, a, 1), scale=1 / np.where(ok, b, 1)), np.nan)
    return out


def autoq(x, m, q=2.4):
    """Escanciano and Lobato (2009): portmanteau test that chooses its number of lags and allows a changing variance."""
    n = len(x)
    z = x - x.mean()
    g = np.array([z[k:] @ z[:n - k] for k in range(1, m + 1)]) / n
    t = np.array([(z[k:] ** 2) @ (z[:n - k] ** 2) for k in range(1, m + 1)]) / (n - np.arange(1, m + 1))
    v = g ** 2 / t
    L = n * np.cumsum(v)
    j = np.arange(1, m + 1)
    pen = j * np.log(n) if np.sqrt(n) * np.sqrt(v.max()) <= np.sqrt(q * np.log(n)) else 2 * j
    k = int(np.argmax(L - pen))
    return float(L[k]), k + 1, float(stats.chi2.sf(L[k], 1))


# ============================================================ identification
def eacf(x, P=7, Q=13):
    """Extended autocorrelations (Tsay and Tiao 1984), by the recursion used in the R package TSA."""
    n = len(x)
    z = x - x.mean()
    ncov = P + Q + 3
    c = acf(z, ncov)
    c = np.r_[c[::-1], 1, c]
    N = P + Q + 1
    M = np.zeros((N + 1, N))
    for i in range(1, N + 1):
        if n - i < i:
            raise ModelError("Too few periods for these orders.")
        Z = np.column_stack([z[i - j:n - j] for j in range(1, i + 1)])
        M[:i, i - 1] = np.linalg.lstsq(Z, z[i:], rcond=None)[0]
    zm = np.column_stack([np.r_[np.full(i, np.nan), z[:n - i]] for i in range(1, P + 1)])
    E, nc = np.empty((P + 1, Q + 1)), N
    for q in range(1, Q + 2):
        m2 = np.zeros((N + 1, nc - 1))
        for i in range(nc - 1):
            w = np.r_[-1, M[:-1, i]]
            v = M[:, i + 1] - w * M[i + 1, i + 1] / M[i, i]
            v[i + 1] = 0
            m2[:, i] = v
        nc -= 1
        E[0, q - 1] = c[ncov + q]
        for i in range(1, P + 1):
            u = z[i:] - zm[i:, :i] @ m2[:i, i - 1]
            E[i, q - 1] = acf(u, q)[-1] if len(u) > q + 1 else np.nan
        M = m2
    se = 1 / np.sqrt(n - np.arange(P + 1)[:, None] - np.arange(Q + 1)[None])
    return E, se


def iacf(x, m, p=None):
    """Inverse autocorrelations from a long autoregression (Cleveland 1972; Chatfield 1979)."""
    n = len(x)
    p = p or min(n // 4, max(m, int(10 * np.log10(n))))
    r = np.r_[1, acf(x, p)]
    from scipy.linalg import solve_toeplitz
    f = np.r_[1, -solve_toeplitz(r[:-1], r[1:])]
    g = np.array([f[k:] @ f[:len(f) - k] if k < len(f) else 0. for k in range(m + 1)])
    return g[1:] / g[0]


def minic(x, P=5, Q=5, ic="bic"):
    """Smallest information criterion over ARMA orders, from two regressions (Hannan and Rissanen 1982)."""
    n = len(x)
    z = x - x.mean()
    L = min(n // 4, max(P, Q, int(10 * np.log10(n))))
    best = None
    for k in range(1, L + 1):
        Z = np.column_stack([z[L - j:n - j] for j in range(1, k + 1)])
        b = np.linalg.lstsq(Z, z[L:], rcond=None)[0]
        v = np.log(np.mean((z[L:] - Z @ b) ** 2)) + 2 * k / (n - L)
        if best is None or v < best[0]:
            best = v, k, b
    k, b = best[1:]
    e = np.r_[np.zeros(k), z[k:] - np.column_stack([z[k - j:n - j] for j in range(1, k + 1)]) @ b]
    s = k + max(P, Q)
    G = np.empty((P + 1, Q + 1))
    for p in range(P + 1):
        for q in range(Q + 1):
            C = [z[s - j:n - j] for j in range(1, p + 1)] + [e[s - j:n - j] for j in range(1, q + 1)]
            u = z[s:]
            if C:
                Z = np.column_stack(C)
                u = u - Z @ np.linalg.lstsq(Z, u, rcond=None)[0]
            G[p, q] = np.log(np.mean(u ** 2)) + (p + q) * (np.log(n - s) if ic == "bic" else 2) / (n - s)
    return G


# ============================================================ two series
def ccf(x, y, m, how="ols"):
    """Correlation of x(t + k) with y(t), k = -m to m. Positive k: y leads."""
    n = len(x)
    if how == "ols":
        a, b = x - x.mean(), y - y.mean()
        d = np.sqrt((a @ a) * (b @ b))
        return np.array([(a[k:] @ b[:n - k] if k >= 0 else a[:n + k] @ b[-k:]) / d for k in range(-m, m + 1)])
    return np.array([cor(x[k:], y[:n - k], how) if k >= 0 else cor(x[:n + k].copy(), y[-k:].copy(), how) for k in range(-m, m + 1)])


def prewhiten(x, y, mx=None):
    """Both series through the autoregression of the second one, with its order by the Akaike criterion (Box and Jenkins 1970)."""
    n = len(y)
    mx = mx or min(n // 4, int(10 * np.log10(n)))
    z = y - y.mean()
    best = (np.log(np.mean(z[mx:] ** 2)), 0, np.zeros(0))
    for k in range(1, mx + 1):
        Z = np.column_stack([z[mx - j:n - j] for j in range(1, k + 1)])
        b = np.linalg.lstsq(Z, z[mx:], rcond=None)[0]
        v = np.log(np.mean((z[mx:] - Z @ b) ** 2)) + 2 * k / (n - mx)
        if v < best[0]:
            best = v, k, b
    k, b = best[1:]
    f = lambda u: u[k:] - (np.column_stack([u[k - j:n - j] for j in range(1, k + 1)]) @ b if k else 0)
    return f(x - x.mean()), f(z), k


def cross_tests(r, n, m):
    """Haugh (1976) and Hong (1996), both directions and each one, from cross-correlations of prewhitened series."""
    k = np.arange(-m, m + 1)
    out = []
    for nm, i in (("Any direction, lags −m to m", k == k), ("Second series leads, lags 1 to m", k > 0), ("First series leads, lags 1 to m", k < 0), ("Same period", k == 0)):
        s = n * n * float((r[i] ** 2 / (n - np.abs(k[i]))).sum())
        d = int(i.sum())
        out.append((nm, s, d, float(stats.chi2.sf(s, d))))
    j = np.arange(1, n)
    w = np.where(j / m < 1, 1 - j / m, 0)
    for nm, i in (("Second series leads, declining weights", k > 0), ("First series leads, declining weights", k < 0)):
        q = np.abs(k[i])
        wt = np.maximum(1 - q / m, 0) ** 2
        S = n * float((wt * r[i] ** 2).sum())
        C, D = ((1 - j / n) * w ** 2).sum(), 2 * ((1 - j / n) * (1 - (j + 1) / n) * w ** 4).sum()
        t = (S - C) / np.sqrt(D)
        out.append((nm, float(t), 0, float(stats.norm.sf(t))))
    return out


def moving(x, m, w, how="ols", trim=.05, step=1):
    """Autocorrelations inside a moving window: ends of the windows and one row per lag."""
    E = np.arange(w, len(x) + 1, step)
    return E - 1, np.array([acf(x[e - w:e], m) if how == "ols" else racf(x[e - w:e], m, how, trim)[0] for e in E]).T
