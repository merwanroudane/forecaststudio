"""Tests of linearity: thresholds, smooth transitions, neglected nonlinearity, general dependence, reversibility, with bootstrap versions."""
import math
import numpy as np
from numba import prange
from scipy import stats
from . import tsw as S
from .base import ModelError
from .cbreak import pjit
from .nbx import ca, jit

FAM = {"thr": "Threshold", "str": "Smooth transition", "neg": "Neglected nonlinearity", "dep": "General dependence"}
CHI2, NORM = stats.chi2, stats.norm


# ================================================================ design
def design(y, p, X=None, start=0):
    """Dependent variable, regressors (constant, lags, others) from period max(p, start)."""
    s, T = max(p, start), len(y)
    L = [y[s - j:T - j] for j in range(1, p + 1)]
    return y[s:], np.column_stack([np.ones(T - s)] + L + ([X[s:]] if X is not None and X.shape[1] else []))


def basis(X):
    s = np.sqrt((X ** 2).mean(0))
    U, d, _ = np.linalg.svd(X / np.where(s > 0, s, 1), full_matrices=False)
    return U[:, d > 1e-10 * d[0]]


def added(Q, e, Z):
    """F of the columns Z added to the regressors with orthonormal basis Q; e: errors without them."""
    s = np.sqrt((Z ** 2).mean(0))
    Z = Z[:, s > 0] / s[s > 0]
    Z = Z - Q @ (Q.T @ Z)
    G = Z.T @ Z
    w, V = np.linalg.eigh(G)
    ok = w > 1e-10 * max(w[-1], len(Z) * 1e-6)
    r, f = int(ok.sum()), len(e) - Q.shape[1] - int(ok.sum())
    if not r or f < 1:
        return np.nan, r, f, np.nan
    c = (V[:, ok] / np.sqrt(w[ok])).T @ (Z.T @ e)
    a, b = c @ c, e @ e
    F = a / r / max((b - a) / f, 1e-300)
    return float(F), r, f, float(stats.f.sf(F, r, f))


def _std(L):
    s = L.std(0)
    return (L - L.mean(0)) / np.where(s > 0, s, 1)


def products(L, cubic=False):
    k = L.shape[1]
    q = [L[:, i] * L[:, j] for i in range(k) for j in range(i, k)]
    if cubic:
        q += [L[:, i] * L[:, j] * L[:, m] for i in range(k) for j in range(i, k) for m in range(j, k)]
    return np.column_stack(q)


# ================================================================ neglected nonlinearity
def network(L, kind, seed=1, units=20):
    """Hidden units with random weights: logistic on the scaled lags, or radial around points of the sample."""
    r = np.random.default_rng(seed)
    n, k = L.shape
    if kind == "log":
        u = 2 * (L - L.min(0)) / np.maximum(np.ptp(L, 0), 1e-300) - 1
        g = r.uniform(-2, 2, (k + 1, units))
        return 1 / (1 + np.exp(-(g[0] + u @ g[1:])))
    z = _std(L)
    c = z[r.choice(n, units, False) if n >= units else r.integers(0, n, units)]
    return np.exp(-((z[:, None] - c) ** 2).sum(2) / (2 * max(k, 1)))


def _pcs(H, Q, m, skip):
    """Principal components of the hidden units that are not collinear with the regressors."""
    H = _std(H)
    U = np.linalg.svd(H, full_matrices=False)[0]
    return U[:, skip:skip + m]


def _spher(L):
    """Covariance of the random field of Hamilton (2001), scaled by 2 / sqrt(k s2)."""
    k = L.shape[1]
    g = 2 / np.sqrt(k * L.var(0))
    d = np.sqrt((((L[:, None] - L[None]) * g) ** 2).sum(2)) / 2
    h = np.clip(d, 0, 1)
    if k == 1:
        return 1 - h
    if k == 2:
        return 1 - 2 / math.pi * (h * np.sqrt(1 - h ** 2) + np.arcsin(h))
    if k == 3:
        return 1 - 1.5 * h + .5 * h ** 3
    if k == 4:
        return 1 - 2 / math.pi * (2 / 3 * h * (1 - h ** 2) ** 1.5 + h * np.sqrt(1 - h ** 2) + np.arcsin(h))
    # five lags and more: G_k(h) = -h (1-h2)^((k-1)/2) / k + (k-1)/k G_(k-2)
    G = {0: lambda q: np.sqrt(1 - q ** 2)}
    c = lambda q, j: (1 - q if j == 1 else math.pi / 4 - .5 * (q * np.sqrt(1 - q ** 2) + np.arcsin(q)) if j == 2 else -q / (1 + j - 1) * (1 - q ** 2) ** ((j - 1) / 2) + (j - 1) / j * c(q, j - 2))
    return c(h, k) / c(np.zeros(1), k)[0]


def hamilton(Q, e, L):
    H = _spher(L)
    n, k = len(e), Q.shape[1]
    M = H - Q @ (Q.T @ H)
    M = M - (M @ Q) @ Q.T
    s2 = e @ e / (n - k)
    t = np.trace(M)
    A = M - t / (n - k) * (np.eye(n) - Q @ Q.T)
    v = (e @ H @ e - s2 * t) ** 2 / (s2 ** 2 * 2 * (A * A).sum())
    return float(v), 1, np.nan, float(CHI2.sf(v, 1))


@jit
def _liw(e, Z, h):
    """Kernel test of the form of the regression (Zheng 1996, Li and Wang 1998)."""
    n, k = Z.shape
    a = b = 0.
    for i in range(n):
        for j in range(i):
            d = 0.
            for m in range(k):
                d += ((Z[i, m] - Z[j, m]) / h) ** 2
            if d < 60:
                w = np.exp(-d / 2) * e[i] * e[j]
                a += 2 * w
                b += 2 * w * w
    return a / np.sqrt(2 * b) if b > 0 else 0.


def kernel(e, L):
    k = min(L.shape[1], 3)
    v = _liw(ca(e), ca(_std(L[:, :k])), len(e) ** (-1 / (4 + k)))
    return float(v), 1, np.nan, float(NORM.sf(v))


NEG = {"keenan": ("Keenan (1985)", "one squared fitted value"), "reset2": ("RESET, square of the fit", "Ramsey (1969)"), "reset3": ("RESET, square and cube", "Ramsey (1969)"), "reset4": ("RESET, powers 2 to 4", "Thursby and Schmidt (1977)"),
       "tsay86": ("Tsay (1986), squares and products", "every product of two lags"), "tlg": ("Teräsvirta-Lin-Granger network", "squares, cubes and products"), "white": ("White network, random units", "Lee, White and Granger (1993)"), "rbf": ("Radial basis network", "Blake and Kapetanios (2003)"),
       "index": ("Castle-Hendry index", "squares, cubes and exponentials of the components"), "hamilton": ("Hamilton random field", "any smooth form"), "kernel": ("Kernel test of the form", "Zheng (1996), Li and Wang (1998)")}


def neglected(Y, X, L, heavy=True, only=None):
    """name -> (statistic, df1, df2, p)."""
    Q = basis(X)
    e = Y - Q @ (Q.T @ Y)
    f = Y - e
    f = _std(f[:, None])[:, 0]
    z = _std(L)
    n, k = L.shape
    o = {"keenan": added(Q, e, (f ** 2)[:, None]), "reset2": added(Q, e, (f ** 2)[:, None]), "reset3": added(Q, e, np.column_stack([f ** 2, f ** 3])), "reset4": added(Q, e, np.column_stack([f ** 2, f ** 3, f ** 4]))}
    del o["reset2"]                                                       # the same number as Keenan's test
    a = products(z)
    if n > Q.shape[1] + a.shape[1] + 5:
        o["tsay86"] = added(Q, e, a)
    a = products(z, True)
    if n > Q.shape[1] + a.shape[1] + 10:
        o["tlg"] = added(Q, e, a)
    o["white"] = added(Q, e, _pcs(network(L, "log"), Q, 3 if n > 60 else 2, 1))
    o["rbf"] = added(Q, e, _pcs(network(L, "rbf"), Q, 3 if n > 60 else 2, 0))
    c = np.linalg.svd(z, full_matrices=False)[0] * math.sqrt(n)
    a = np.column_stack([c ** 2, c ** 3, c * np.exp(-np.abs(c))])
    if n > Q.shape[1] + a.shape[1] + 5:
        o["index"] = added(Q, e, a)
    if heavy and n <= 1200:
        try:
            o["hamilton"] = hamilton(Q, e, L)
        except (np.linalg.LinAlgError, ZeroDivisionError):
            pass
        o["kernel"] = kernel(e, L)
    return o


# ================================================================ thresholds and smooth transitions, one candidate at a time
@jit
def _sup(A, q, need, most):
    """Likelihood ratios n ln(S0 / S1) of a threshold in all the coefficients: largest, mean, exponential mean, place. A: regressors and Y."""
    n = len(A)
    c = S._cutgrid(q, need, most)
    k = A.shape[1] - 1
    out = np.full(4, np.nan)
    if len(c) < 3:
        return out, np.empty(0), np.empty(0)
    C = S._cums(A, q, c)
    u = np.ones((2, k), np.bool_)
    v0 = S._value(C, c, np.zeros(0, np.int64), u[:1], k, 0, n, False, False)
    L = np.empty(len(c) - 1)
    for i in range(len(c) - 1):
        L[i] = n * (v0 - S._value(C, c, np.array([i]), u, k, 0, n, False, False))
    s = np.sort(q)
    x = np.empty(len(L))
    for i in range(len(L)):
        x[i] = s[c[i] - 1]
    m = np.nanmax(L)
    j = 0
    t = g = 0.
    z = 0
    for i in range(len(L)):
        if L[i] == m:
            j = i
        if not np.isnan(L[i]):
            t += L[i]
            g += np.exp((L[i] - m) / 2)
            z += 1
    out[0], out[1], out[2], out[3] = m, t / z, np.log(g / z) + m / 2, x[j]
    return out, x, L


def arranged(Y, X, q, down=False):
    """Standardised one-step errors with the periods ordered by q, and the regressors in that order."""
    n, k = X.shape
    s = np.sqrt((X ** 2).mean(0))
    x = ca(X / np.where(s > 0, s, 1))
    o = np.argsort(q, kind="mergesort")
    o = o[::-1].copy() if down else o
    m = max(n // 10 + k, k + 2)
    for m in range(m, min(m + 40, n - k - 5)):                               # tied values at the start can leave the first block collinear
        if np.linalg.matrix_rank(x[o[:m]]) == k:
            try:
                e = S._arranged(ca(Y[:, None]), x, o, m)[:, 0]
                return e, x[o[m:]], q[o[m:]]
            except Exception:
                return None
    return None


def cusum(e):
    """Largest distance of the centred cumulated errors from zero; law of the Brownian bridge."""
    n = len(e)
    w = (np.cumsum(e) - np.arange(1, n + 1) / n * e.sum()) / (math.sqrt(e @ e / n) * math.sqrt(n))
    m = float(np.abs(w).max())
    return m, float(stats.kstwobign.sf(m)), w


def bydelay(Y, X, C, trim=.15, most=60, full=True):
    """Tests that need a switching variable. C: list of (label, values). name -> array over the candidates of (statistic, df1, df2, p)."""
    Q = basis(X)
    e = Y - Q @ (Q.T @ Y)
    n, k = X.shape
    need = max(int(math.ceil(trim * n)), k + 2)
    o = {a: [] for a in ("sup", "ave", "exp", "tsay89", "cusum", "lst1", "lst3", "ej")}
    ex = []
    A = ca(np.column_stack([X / np.sqrt((X ** 2).mean(0)).clip(1e-300), Y / Y.std()]))
    for _, q in C:
        r, x, L = _sup(A, ca(q), need, most)
        for i, a in enumerate(("sup", "ave", "exp")):
            o[a].append((r[i], k, n - 2 * k, np.nan))
        g = arranged(Y, X, q)
        if g is None:
            o["tsay89"].append((np.nan, k, 0, np.nan))
            o["cusum"].append((np.nan, 0, 0, np.nan))
        else:
            m = len(g[0])
            B = basis(g[1])
            a, b = ((B.T @ g[0]) ** 2).sum(), g[0] @ g[0]
            f = m - k
            F = a / k / ((b - a) / f)
            o["tsay89"].append((float(F), k, f, float(stats.f.sf(F, k, f))))
            u = cusum(g[0])
            o["cusum"].append((u[0], 0, 0, u[1]))
        z = (q - q.mean()) / q.std()
        W = [X * z[:, None] ** j for j in range(1, 5)]
        o["lst1"].append(added(Q, e, W[0]))
        o["lst3"].append(added(Q, e, np.column_stack(W[:3])) if n > 4 * k + 5 else (np.nan, 0, 0, np.nan))
        o["ej"].append(added(Q, e, np.column_stack(W)) if n > 5 * k + 5 else (np.nan, 0, 0, np.nan))
        if full:
            ex.append(dict(th=float(r[3]), x=x, L=L, arr=g, W=W))
    return {a: np.array(b, float) for a, b in o.items()}, ex


DEL = {"sup": ("Largest likelihood ratio", "thr"), "ave": ("Mean likelihood ratio", "thr"), "exp": ("Exponential mean", "thr"), "tsay89": ("Tsay (1989), arranged regression", "thr"), "cusum": ("CUSUM of the arranged errors", "thr"),
       "lst1": ("Lagrange multiplier, first order", "str"), "lst3": ("Lagrange multiplier, third order", "str"), "ej": ("Escribano-Jordá, fourth order", "str")}


def sequences(Y, X, q):
    """Choice between a logistic and an exponential transition: Terasvirta (1994) and Escribano and Jorda (1999)."""
    Q = basis(X)
    e = Y - Q @ (Q.T @ Y)
    z = (q - q.mean()) / q.std()
    W = [X * z[:, None] ** j for j in range(1, 5)]

    def f(base, new):
        B = basis(np.column_stack([X] + base)) if base else Q
        return added(B, Y - B @ (B.T @ Y), np.column_stack(new))
    out = [("H04: third power", f(W[:2], [W[2]])), ("H03: second power, no third", f(W[:1], [W[1]])), ("H02: first power alone", f([], [W[0]]))]
    ej = [("H0E: even powers (exponential)", f([W[0], W[2]], [W[1], W[3]])), ("H0L: odd powers (logistic)", f([W[1], W[3]], [W[0], W[2]]))] if len(Y) > 5 * X.shape[1] + 5 else []
    p = [a[1][3] for a in out]
    q_ = [a[1][3] for a in ej]
    return out, ej, "exponential" if p[1] < min(p[0], p[2]) else "logistic", ("exponential" if q_[0] < q_[1] else "logistic") if ej else None


# ================================================================ general dependence of the errors
@jit
def _bds(x, eps, M):
    """BDS statistics for dimensions 2..M."""
    n = len(x)
    I = np.zeros((n, n), np.bool_)
    for i in range(n):
        for j in range(n):
            I[i, j] = abs(x[i] - x[j]) < eps
    out = np.empty(M - 1)
    # full-sample c and k
    c = k = 0.
    for i in range(n):
        r = 0.
        for j in range(n):
            r += I[i, j]
        c += r
        k += r * r
    k = (k - 3 * c + 2 * n) / (n * (n - 1.) * (n - 2.))
    c = (c - n) / (n * (n - 1.))
    J = I.copy()
    for m in range(2, M + 1):
        # J[i, j] for i, j >= m - 1: all the last m distances are small
        for i in range(n - 1, m - 2, -1):
            for j in range(n - 1, m - 2, -1):
                J[i, j] = J[i - 1, j - 1] and I[i, j]
        nm = n - m + 1
        a = b = 0.
        for i in range(m - 1, n):
            for j in range(m - 1, i):
                a += J[i, j]
                b += I[i, j]
        cm, c1 = a / (nm * (nm - 1) / 2), b / (nm * (nm - 1) / 2)
        v = 0.
        for j in range(1, m):
            v += k ** (m - j) * c ** (2 * j)
        v = 4 * (k ** m + 2 * v + (m - 1) ** 2 * c ** (2 * m) - m * m * k * c ** (2 * m - 2))
        out[m - 2] = np.sqrt(nm) * (cm - c1 ** m) / np.sqrt(v) if v > 0 else np.nan
    return out


def _acf(x, m):
    x = x - x.mean()
    d = x @ x
    return np.array([x[k:] @ x[:-k] for k in range(1, m + 1)]) / d


def dependence(e, m=8, dims=5, eps=(.5, 1., 1.5)):
    """name -> (statistic, df, p) for the errors of the linear model."""
    n = len(e)
    e = (e - e.mean()) / e.std()
    k = np.arange(1, m + 1)
    r2 = _acf(e ** 2, m)
    q = n * (n + 2) * (r2 ** 2 / (n - k)).sum()
    X = np.column_stack([np.ones(n - m)] + [e[m - j:n - j] ** 2 for j in range(1, m + 1)])
    y = e[m:] ** 2
    u = y - X @ np.linalg.lstsq(X, y, rcond=None)[0]
    lm = len(y) * (1 - u @ u / ((y - y.mean()) ** 2).sum())
    R = np.eye(m + 1)
    for a in range(m + 1):
        for b in range(a):
            R[a, b] = R[b, a] = r2[a - b - 1]
    pr = -n / (m + 1) * np.linalg.slogdet(R)[1]
    a_, b_ = 3 * (m + 1) * m ** 2 / (2 * (2 * m * (2 * m + 1))), 3 * (m + 1) * m / (2 * m * (2 * m + 1))
    a_, b_ = 3 * (m + 1) * m / (4 * (2 * m + 1)), 3 * m / (2 * (2 * m + 1))
    o = {"mcleod": (float(q), m, float(CHI2.sf(q, m))), "arch": (float(lm), m, float(CHI2.sf(lm, m))), "pr2": (float(pr), a_, float(stats.gamma.sf(pr, a_, scale=1 / b_)))}
    L = max(2, int(n ** .4))
    H = bicorr(e, L)
    v = (H ** 2)[np.triu_indices(L, 1)].sum()
    d = L * (L - 1) // 2
    o["hinich"] = (float(v), d, float(CHI2.sf(v, d)))
    B = np.array([_bds(ca(e), a, dims) for a in eps])
    j = np.abs(B[list(eps).index(1.) if 1. in eps else 0])
    o["bds"] = (float(np.nanmax(j)), 0, float(min(1., 2 * NORM.sf(np.nanmax(j)) * len(j))))
    return o, B, H


DEP = {"bds": ("BDS, largest over the dimensions", "independent errors"), "mcleod": ("McLeod-Li, squares", "no link between the squares"), "arch": ("ARCH-LM", "constant conditional variance"), "pr2": ("Peña-Rodríguez on the squares", "no link between the squares"), "hinich": ("Hinich bicorrelations", "no third-order link")}


def bicorr(e, L):
    """Standardised third-order correlations C(r, s), r < s <= L; under independence each is a standard normal."""
    n = len(e)
    e = (e - e.mean()) / e.std()
    H = np.zeros((L, L))
    for r in range(1, L + 1):
        for s in range(r + 1, L + 1):
            H[r - 1, s - 1] = (e[s:] * e[s - r:n - r] * e[:n - s]).sum() / math.sqrt(n - s)
    return H


# ================================================================ bootstrap of everything
@jit
def _again(y0, X, b, p, u):
    """Autoregression rebuilt from the errors u; the other regressors (columns after the lags) are held."""
    n = len(u)
    y = np.empty(n + p)
    y[:p] = y0
    for t in range(n):
        v = b[0] + u[t]
        for j in range(p):
            v += b[1 + j] * y[t + p - 1 - j]
        for j in range(p + 1, len(b)):
            v += b[j] * X[t, j]
        y[t + p] = v if abs(v) < 1e100 else np.nan
    return y


class Linear:
    """A linear autoregression with other regressors, the null hypothesis of every test."""

    def __init__(self, y, p, Xe=None, zcols=True):
        self.y, self.p, self.Xe = y, p, Xe
        self.Y, self.X = design(y, p, Xe)
        self.n, self.k = self.X.shape
        if self.n < self.k + 20:
            raise ModelError(f"Only {self.n} usable periods for {self.k} coefficients. Use fewer lags.")
        s = np.sqrt((self.X ** 2).mean(0))
        self.b = np.linalg.lstsq(self.X / s, self.Y, rcond=None)[0] / s
        self.e = self.Y - self.X @ self.b
        self.L = self.X[:, 1:]
        if not self.L.shape[1]:
            raise ModelError("These tests need at least one lag or one regressor.")
        self.r2 = 1 - self.e @ self.e / ((self.Y - self.Y.mean()) ** 2).sum()

    def cands(self, d, y=None, q=None):
        """Switching variables: own lags 1..d, or outside ones that are held."""
        y = self.y if y is None else y
        s, T = self.p, len(y)
        out = [(f"{j} period{'s' if j > 1 else ''} before", np.r_[np.full(max(0, j - s), np.nan), y[max(s - j, 0):T - j]]) for j in range(1, d + 1)]
        return out

    def sample(self, rg, how):
        e = self.e * math.sqrt(self.n / (self.n - self.k))
        u = e * rg.standard_normal(self.n) if how == "wild" else (e - e.mean())[rg.integers(0, self.n, self.n)]
        y = _again(self.y[:self.p], self.X, self.b, self.p, u)
        if not np.isfinite(y).all():
            return None
        Y = y[self.p:]
        X = np.column_stack([np.ones(self.n)] + [y[self.p - j:len(y) - j] for j in range(1, self.p + 1)] + [self.X[:, self.p + 1:]])
        return y, Y, X


def battery(M, d, trim=.15, B=199, how="wild", heavy=True, out=None, seed=1, cb=lambda a: None):
    """All the tests with their usual and bootstrap p-values. d: largest delay; out: outside switching variables (label, values), already cut to the sample."""
    def cd(y):
        c = M.cands(d, y)
        return [(a, v) for a, v in c if np.isfinite(v).all()] + (out or [])
    heavyb = heavy and M.n <= 600
    C = cd(M.y)
    D, ex = bydelay(M.Y, M.X, C, trim)
    G = neglected(M.Y, M.X, M.L, heavy)
    dep, Bd, Hc = dependence(M.e)
    rg = np.random.default_rng(seed)
    DB, GB, PB, BB = {a: [] for a in D}, {a: [] for a in G}, {a: [] for a in dep}, []
    Q = basis(M.X)
    for b in range(B):
        s = M.sample(rg, how)
        if s is not None:
            y, Y, X = s
            q, _ = bydelay(Y, X, cd(y), trim, 40, False)
            for a in D:
                DB[a].append(q[a][:, 0])
            g = neglected(Y, X, X[:, 1:], heavyb)
            for a in G:
                GB[a].append(g[a][0] if a in g else np.nan)
        s = M.sample(rg, "iid")                                             # the tests of dependence have independent errors under the null
        if s is not None:
            q = basis(s[2])
            v, w, _ = dependence(s[1] - q @ (q.T @ s[1]))
            for a in dep:
                PB[a].append(v[a][0])
            BB.append(w)
        cb((b + 1) / max(B, 1))
    pv = lambda o, x: float(((np.asarray(x) >= o - 1e-12).sum() + 1) / (np.isfinite(x).sum() + 1)) if len(x) and np.isfinite(x).any() else np.nan
    # the sup-type statistics of the observed series on the grid used in the samples
    D40 = bydelay(M.Y, M.X, C, trim, 40, False)[0] if B else D
    R = []
    for a, (nm, fam) in DEL.items():
        o, A = D[a], np.array(DB[a]) if B else np.empty((0, len(C)))
        pb = np.array([pv(D40[a][i, 0], A[:, i]) for i in range(len(C))])
        j = int(np.nanargmax(o[:, 0] if not np.isfinite(o[:, 3]).any() else -o[:, 3]))
        mx = np.nanmax(D40[a][:, 0]) if np.isfinite(D40[a][:, 0]).any() else np.nan
        pa = pv(mx, np.where(np.isfinite(A).any(1), np.where(np.isfinite(A), A, -np.inf).max(1), np.nan)) if len(A) else np.nan                   # the search over the candidates is repeated in every sample
        R.append(dict(key=a, name=nm, fam=fam, stat=o[j, 0], d1=o[j, 1], d2=o[j, 2], p=o[j, 3], pb=pb[j], pall=pa, best=j, all=o, pball=pb, draws=A[np.isfinite(A[:, j]), j] if len(A) else np.empty(0), ref=D40[a][j, 0]))
    for a, (v, d1, d2, q) in G.items():
        x = np.array(GB[a])
        R.append(dict(key=a, name=NEG[a][0], src=NEG[a][1], fam="neg", stat=v, d1=d1, d2=d2, p=q, pb=pv(v, x), draws=x[np.isfinite(x)], ref=v))
    for a, (v, d1, q) in dep.items():
        x = np.array(PB[a])
        R.append(dict(key=a, name=DEP[a][0], src=DEP[a][1], fam="dep", stat=v, d1=d1, d2=np.nan, p=q, pb=pv(v, x), draws=x[np.isfinite(x)], ref=v))
    BB = np.array(BB)
    pbd = ((np.abs(BB) >= np.abs(Bd)).sum(0) + 1) / (len(BB) + 1) if len(BB) else np.full(Bd.shape, np.nan)
    return dict(rows=R, C=[a for a, _ in C], Cv=[b for _, b in C], ex=ex, bds=Bd, pbds=pbd, bic=Hc)


def rolling(M, w, d=2, step=1, trim=.15, cb=lambda a: None):
    """p-values of the usual tests in moving windows: names, ends, matrix."""
    keys = ["tsay89", "cusum", "lst3"], ["keenan", "reset3", "tsay86", "tlg", "white", "index"], ["mcleod", "bds"]
    E, P = range(w, len(M.y) + 1, step), []
    for i, e in enumerate(E):
        s = slice(e - w, e)
        try:
            m = Linear(M.y[s], M.p, None if M.Xe is None else M.Xe[s])
            D = bydelay(m.Y, m.X, [c for c in m.cands(d) if np.isfinite(c[1]).all()], trim, 20, False)[0]
            G = neglected(m.Y, m.X, m.L, False)
            h = dependence(m.e, 4, 3, (1.,))[0]
            r = [np.nanmin(np.r_[1., D[a][:, 3] * len(D[a])]) for a in keys[0]] + [G[a][3] if a in G else np.nan for a in keys[1]] + [h[a][2] for a in keys[2]]
        except (ModelError, np.linalg.LinAlgError, ValueError):
            r = [np.nan] * 11
        P.append(r)
        cb((i + 1) / len(E))
    nm = [DEL[a][0] for a in keys[0]] + [NEG[a][0] for a in keys[1]] + [DEP[a][0] for a in keys[2]]
    return nm, np.array(list(E)) - 1, np.array(P)


# ================================================================ threshold ARMA
@jit
def _arma(x, b, p, q):
    """Errors and their derivatives with respect to the constant, the autoregressive and the moving-average coefficients."""
    n, k = len(x), p + 1 + q
    e, G = np.zeros(n), np.zeros((n, k))
    for t in range(p, n):
        v = x[t] - b[0]
        G[t, 0] = -1.
        for i in range(p):
            v -= b[1 + i] * x[t - 1 - i]
            G[t, 1 + i] = -x[t - 1 - i]
        for s in range(q):
            if t - 1 - s >= 0:
                th = b[p + 1 + s]
                v += th * e[t - 1 - s]
                for j in range(k):
                    G[t, j] += th * G[t - 1 - s, j]
                G[t, p + 1 + s] += e[t - 1 - s]
        e[t] = v
    return e, G


@jit
def _armafit(x, p, q):
    k, n = p + 1 + q, len(x)
    b = np.zeros(k)
    A = np.ones((n - p, p + 1))
    for t in range(p, n):
        for i in range(p):
            A[t - p, i + 1] = x[t - 1 - i]
    b[:p + 1] = np.linalg.solve(A.T @ A, A.T @ x[p:])
    e, G = _arma(x, b, p, q)
    s = e @ e
    for it in range(60):
        H = G[p:].T @ G[p:]
        for j in range(k):
            H[j, j] *= 1 + 1e-10
        st = -np.linalg.solve(H, G[p:].T @ e[p:])
        l = 1.
        ok = False
        for h in range(25):
            c = b + l * st
            inv = True
            if q > 0:
                M = np.zeros((q, q))
                for j in range(q):
                    M[0, j] = c[p + 1 + j]
                for j in range(1, q):
                    M[j, j - 1] = 1.
                W = np.eye(q)
                for j in range(6):
                    M = M @ M
                inv = np.abs(M).max() < .5 and np.isfinite(M).all()       # powers of the companion matrix die out
            if inv:
                e1, G1 = _arma(x, c, p, q)
                s1 = e1 @ e1
                if s1 < s:
                    ok = True
                    break
            l /= 2
        if not ok:
            break
        d = s - s1
        b, e, G, s = c, e1, G1, s1
        if d < 1e-9 * s:
            break
    return b, e, G, s / (n - p)


@jit
def _slm(x, b, e, G, s2, p, q, d, g, star):
    """Lagrange multiplier statistic of a threshold for each value in g."""
    n, k = len(x), p + 1 + (q if star else 0)
    s = max(p, d)
    I = np.linalg.inv(G[s:].T @ G[s:])
    out = np.full(len(g), np.nan)
    for a in range(len(g)):
        H = np.zeros((n, k))
        for t in range(p, n):
            on = t - d >= 0 and x[t - d] <= g[a]
            if on:
                H[t, 0] = -1.
                for i in range(p):
                    H[t, 1 + i] = -x[t - 1 - i]
                if star:
                    for i in range(q):
                        if t - 1 - i >= 0:
                            H[t, p + 1 + i] = e[t - 1 - i]
            for i in range(q):
                if t - 1 - i >= 0:
                    th = b[p + 1 + i]
                    for j in range(k):
                        H[t, j] += th * H[t - 1 - i, j]
        h = H[s:]
        C = G[s:].T @ h
        M = h.T @ h - C.T @ I @ C
        v = h.T @ e[s:]
        try:
            r = v @ np.linalg.solve(M, v) / s2
        except Exception:
            r = np.nan
        if r >= 0:
            out[a] = r
    return out


@jit
def _tgrid(x, d, lo, hi, most):
    s = np.sort(x[:len(x) - d])
    a, b = int(np.ceil(lo * len(s))) - 1, int(np.floor(hi * len(s))) - 1
    v = s[max(a, 0):b + 1]
    u = [v[i] for i in range(len(v)) if i == 0 or v[i] > v[i - 1]]
    if len(u) > most:
        st = (len(u) - 1) / (most - 1)
        u = [u[int(round(i * st))] for i in range(most)]
    return np.array(u)


@pjit
def _tboot(x, b, e, p, q, d, lo, hi, most, wild, B, seed):
    n = len(x)
    out = np.full((B, 2), np.nan)
    u0 = e[p:] - e[p:].mean()
    for r in prange(B):
        np.random.seed(seed + r)
        y = np.empty(n)
        u = np.zeros(n)
        y[:p] = x[:p]
        for t in range(p, n):
            u[t] = u0[t - p] * np.random.randn() if wild else u0[np.random.randint(0, n - p)]
            v = b[0] + u[t]
            for i in range(p):
                v += b[1 + i] * y[t - 1 - i]
            for i in range(q):
                if t - 1 - i >= 0:
                    v -= b[p + 1 + i] * u[t - 1 - i]
            y[t] = v
        if not np.isfinite(y.sum()):
            continue
        c, f, G, s2 = _armafit(y, p, q)
        g = _tgrid(y, d, lo, hi, most)
        if len(g) < 3:
            continue
        out[r, 0] = np.nanmax(_slm(y, c, f, G, s2, p, q, d, g, False))
        if q:
            out[r, 1] = np.nanmax(_slm(y, c, f, G, s2, p, q, d, g, True))
    return out


TAB = {(0, 1): [(9.61, 11.37, 15.19), (11.53, 13.41, 17.22), (13.74, 15.71, 19.98), (15.65, 17.68, 22.25)], (0, 2): [(9.64, 11.47, 15.50), (11.71, 13.48, 17.61), (13.46, 15.35, 19.33), (15.55, 17.58, 21.82)],
       (1, 1): [(11.64, 13.44, 17.42), (13.48, 15.46, 19.63), (15.59, 17.61, 21.91), (17.42, 19.52, 24.02)], (1, 2): [(13.69, 15.57, 19.67), (15.59, 17.58, 21.95), (17.13, 19.18, 23.54), (18.97, 21.21, 26.42)]}


def tarma(y, p=1, q=1, d=1, trim=.25, B=199, wild=False, seed=1, most=80):
    """Goracci, Giannerini, Chan and Tong (2023): ARMA against threshold ARMA; bootstrap of Giannerini, Goracci and Rahbek (2024)."""
    x = ca(np.asarray(y, float))
    if len(x) < 4 * (p + q) + 30:
        raise ModelError("Too few periods for the threshold ARMA test.")
    sc = x.std()
    x = ca((x - x.mean()) / sc)
    b, e, G, s2 = _armafit(x, p, q)
    g = _tgrid(x, d, trim, 1 - trim, 400)
    P = [_slm(x, b, e, G, s2, p, q, d, g, bool(s)) for s in range(1 + (q > 0))]
    gb = _tgrid(x, d, trim, 1 - trim, most)
    o = [np.nanmax(_slm(x, b, e, G, s2, p, q, d, gb, bool(s))) for s in range(len(P))]
    D = _tboot(x, b, e, p, q, d, trim, 1 - trim, most, wild, B, seed) if B else np.empty((0, 2))
    rows = []
    for s, nm in enumerate(("Threshold in the autoregressive part", "Threshold in both parts")[:len(P)]):
        v = D[np.isfinite(D[:, s]), s]
        rows.append(dict(name=nm, stat=float(np.nanmax(P[s])), th=float(g[np.nanargmax(P[s])]), pb=float(((v >= o[s]).sum() + 1) / (len(v) + 1)) if len(v) else np.nan, draws=v, ref=float(o[s]), cv=TAB.get((s, q), [None] * 9)[p - 1] if 1 <= p <= 4 and abs(trim - .25) < 1e-9 else None))
    m, sd = np.mean(y), sc
    for r in rows:
        r["th"] = r["th"] * sd + m
    return dict(rows=rows, grid=g * sd + m, path=P, b=np.r_[b[0] * sd + m * (1 - b[1:p + 1].sum()), b[1:p + 1], -b[p + 1:]], s2=s2 * sd ** 2)


# ================================================================ reversibility, surrogates, chaos
def _rev(z, K):
    """Ramsey-Rothman and Chen-Chou-Kuan statistics of the rows of z for lags 1..K."""
    out = np.empty((len(z), K, 2))
    for k in range(1, K + 1):
        a, b = z[:, k:], z[:, :-k]
        out[:, k - 1, 0] = (a * a * b - a * b * b).mean(1)
        d = a - b
        d = d / d.std(1, keepdims=True)
        out[:, k - 1, 1] = (d / (1 + d * d)).mean(1)
    return out


def reversible(x, K=12, B=299, seed=1):
    """Ramsey and Rothman (1996) and Chen, Chou and Kuan (2000) for lags 1..K, against reversible series with the same values and the same spectrum."""
    z = (x - x.mean()) / x.std()
    o = _rev(z[None], K)[0]
    d = _rev(iaaft(z, B, seed, 60), K)
    s = d.std(0)
    p = (np.minimum((d <= o).sum(0), (d >= o).sum(0)) * 2 + 2) / (B + 1)
    m = np.abs(d / s).max(1)
    pj = ((m >= np.abs(o / s).max(0)).sum(0) + 1) / (B + 1)
    return dict(stat=o, lo=np.quantile(d, .025, 0), hi=np.quantile(d, .975, 0), z=o / s, p=np.minimum(p, 1), joint=np.abs(o / s).max(0), pj=pj)


def iaaft(x, B, seed=1, it=100):
    """Surrogates with the same values and the same spectrum (Schreiber and Schmitz 1996)."""
    r = np.random.default_rng(seed)
    n = len(x)
    s, A = np.sort(x), np.abs(np.fft.rfft(x))
    y = np.array([r.permutation(x) for _ in range(B)])
    for _ in range(it):
        f = np.fft.rfft(y, axis=1)
        z = np.fft.irfft(A * np.exp(1j * np.angle(f)), n, 1)
        o = np.argsort(np.argsort(z, 1), 1)
        w = s[o]
        if (w == y).all():
            break
        y = w
    return y


@jit
def _npe(x, m, k):
    """Error of forecasts from the k nearest histories of length m, over the variance."""
    n = len(x)
    T = n - m
    e = 0.
    d = np.empty(T)
    for i in range(T):
        for j in range(T):
            s = 0.
            for h in range(m):
                s += (x[i + h] - x[j + h]) ** 2
            d[j] = s if abs(i - j) > m else np.inf
        o = np.argsort(d)[:k]
        f = 0.
        for j in o:
            f += x[j + m]
        e += (x[i + m] - f / k) ** 2
    return np.sqrt(e / T) / x.std()


def surrogate(x, B=199, m=2, seed=1):
    """Statistics of the series against those of linear surrogates; the null is a linear Gaussian process seen through a monotone function."""
    x = ca((x - x.mean()) / x.std())
    F = [("Asymmetry in time, lag 1", lambda v: np.mean((v[1:] - v[:-1]) ** 3) / np.mean((v[1:] - v[:-1]) ** 2) ** 1.5, 2), ("Third-order link, lags 1 and 2", lambda v: np.mean(v[2:] * v[1:-1] * v[:-2]), 2),
         (f"Error of forecasts from similar histories of {m}", lambda v: _npe(ca(v), m, max(3, int(len(v) ** .4))), -1), ("BDS of the series, dimension 3", lambda v: _bds(ca(v), 1., 3)[1], 2)]
    s = iaaft(x, B, seed)
    out = []
    for n, f, side in F:
        o, d = float(f(x)), np.array([f(v) for v in s])
        p = ((d <= o).sum() + 1) / (B + 1) if side < 0 else 2 * min((d <= o).sum() + 1, (d >= o).sum() + 1) / (B + 1)
        out.append((n, o, float(min(p, 1)), d))
    return out, s[0]


def lyapunov(x, m=3, tau=1, H=None):
    """Mean log distance of near neighbours as time passes (Rosenstein, Collins and De Luca 1993); the slope at the start is the largest exponent."""
    n = len(x) - (m - 1) * tau
    E = np.column_stack([x[j * tau:j * tau + n] for j in range(m)])
    H = H or max(6, min(20, n // 10))
    N = n - H
    f = np.abs(np.fft.rfft(x - x.mean())) ** 2
    w = max(2, int(round(1 / max((np.arange(len(f)) @ f) / f.sum() / len(x), 1e-3))))                    # mean period
    w = min(w, n // 6)
    D = np.sqrt(((E[:N, None] - E[None, :N]) ** 2).sum(2))
    i = np.arange(N)
    D[np.abs(i[:, None] - i) <= w] = np.inf
    j = D.argmin(1)
    L = []
    for h in range(H + 1):
        d = np.sqrt(((E[i + h] - E[j + h]) ** 2).sum(1))
        L.append(np.log(d[d > 0]).mean())
    L = np.array(L)
    k = max(2, min(5, H // 3))
    return L, float(np.polyfit(np.arange(k + 1), L[:k + 1], 1)[0]), w


def mutual(x, K=12, B=99, seed=1):
    """Mutual information of the series and its lags with the value that a Gaussian link would give, and the 95% limit under independence."""
    n = len(x)
    q = max(4, int(round((n / 5) ** .5)) if n < 400 else 9)
    g = np.minimum((np.argsort(np.argsort(x)) * q) // n, q - 1)

    def mi(a, b):
        P = np.zeros((q, q))
        np.add.at(P, (a, b), 1)
        P /= len(a)
        o = P > 0
        return float((P[o] * np.log(P[o] / np.outer(P.sum(1), P.sum(0))[o])).sum() - (q - 1) ** 2 / (2 * len(a)))
    M = np.array([mi(g[k:], g[:-k]) for k in range(1, K + 1)])
    r = np.random.default_rng(seed)
    d = np.array([mi(r.permutation(g), g) for _ in range(B)])
    z = NORM.ppf((np.argsort(np.argsort(x)) + .5) / n)
    c = np.array([np.corrcoef(z[k:], z[:-k])[0, 1] for k in range(1, K + 1)])
    return M, -.5 * np.log(1 - c ** 2), float(np.quantile(d, .95))


def bispectrum(x, c=.55):
    """Hinich (1982): bispectrum averaged over squares; tests of a Gaussian and of a linear process."""
    n = len(x)
    x = x - x.mean()
    M = max(3, int(n ** c))
    M += M % 2 == 0
    F = np.fft.fft(x)
    I = np.abs(F) ** 2 / n
    k = np.arange(-(M // 2), M // 2 + 1)
    Sx = np.mean([np.roll(I, a) for a in k], 0)
    G = np.arange(M // 2 + 1, n // 2, M)
    V = np.full((len(G), len(G)), np.nan)
    for i, a in enumerate(G):
        for j, b in enumerate(G):
            if b > a or 2 * a + b > n:
                continue
            u, v = np.meshgrid(a + k, b + k, indexing="ij")
            ok = (v <= u) & (2 * u + v <= n) & (v > 0)
            Q = ok.sum()
            if Q < .5 * M * M:
                continue
            u, v = u[ok], v[ok]
            f = F[u % n] * F[v % n] * np.conj(F[(u + v) % n]) / n
            V[i, j] = 2 * abs((f / np.sqrt(n * Sx[u % n] * Sx[v % n] * Sx[(u + v) % n])).sum()) ** 2 / Q
    v = V[np.isfinite(V)]
    P = len(v)
    if P < 3:
        return None
    s = v.sum()
    lam = max(v.mean() - 2, 0)
    x0 = stats.ncx2.ppf(.8, 2, lam) if lam > 1e-8 else CHI2.ppf(.8, 2)
    f0 = stats.ncx2.pdf(x0, 2, lam) if lam > 1e-8 else CHI2.pdf(x0, 2)
    z = (np.quantile(v, .8) - x0) / math.sqrt(.16 / P) * f0
    return dict(V=V, f=G / n, P=P, M=M, gauss=(float(s), 2 * P, float(CHI2.sf(s, 2 * P))), lin=(float(z), float(NORM.sf(z))), lam=lam)


def smoother(x, y, m=60, h=None):
    """Local linear regression with a 95% band."""
    g = np.linspace(*np.quantile(x, [.02, .98]), m)
    h = h or 1.06 * min(x.std(), np.subtract(*np.quantile(x, [.75, .25])) / 1.34 or x.std()) * len(x) ** -.2 * 1.3
    f, s = np.empty(m), np.empty(m)
    b = np.polyfit(x, y, 1)
    for i, a in enumerate(g):
        w = np.exp(-.5 * ((x - a) / h) ** 2)
        X = np.column_stack([np.ones(len(x)), x - a])
        A = np.linalg.pinv(X.T @ (X * w[:, None]))
        c = A @ (X * w[:, None]).T
        q = c @ y
        f[i] = q[0]
        e = y - (q[0] + q[1] * (x - a))
        s[i] = math.sqrt(((c[0] * e) ** 2).sum() / max(1 - w.max() / w.sum(), .2))
    return g, f, s, b


def multivariate(Y, W, L):
    """Several equations together: squares of the fits, products of the lags (Harvill and Ray 1999), third powers, network."""
    n, k = Y.shape
    Q = basis(W)
    f = _std(Q @ (Q.T @ Y))
    z = _std(L)
    out = [("Keenan, squares and products of the fits", S.added(Y, W, products(f))), ("RESET, squares and cubes of the fits", S.added(Y, W, np.column_stack([f ** 2, f ** 3])))]
    a = products(z)
    if n > W.shape[1] + a.shape[1] + k + 10:
        out.append(("Tsay, squares and products of the lags", S.added(Y, W, a)))
    a = np.column_stack([z ** 2, z ** 3])
    if n > W.shape[1] + a.shape[1] + k + 10:
        out.append(("Squares and cubes of the lags", S.added(Y, W, a)))
    out.append(("White network, random units", S.added(Y, W, _pcs(network(L, "log"), Q, 3, 1))))
    out.append(("Radial basis network", S.added(Y, W, _pcs(network(L, "rbf"), Q, 3, 0))))
    return out


def orders(y, top, X=None):
    """Criteria of autoregressions of order 0..top on the same periods."""
    out = []
    for p in range(0 if X is not None and X.shape[1] else 1, top + 1):
        Y, Z = design(y, p, X, top)
        Z = basis(Z)
        n, k = Z.shape
        if n < k + 12:
            break
        e = Y - Z @ (Z.T @ Y)
        l = n * math.log(e @ e / n)
        out.append(dict(p=p, aic=l + 2 * k, bic=l + math.log(n) * k, hq=l + 2 * math.log(math.log(n)) * k, aicc=l + 2 * k * n / (n - k - 1)))
    if not out:
        raise ModelError("Too few periods for an autoregression.")
    return out
