"""Coefficients that change over time: qLL test, Muller-Petalas path, kernel estimates, random walks by the Kalman filter."""
import math
import numpy as np
from scipy import optimize, stats
from .base import ModelError
from .nbx import jit
from .reg import lrcov

QLL = np.array([[-7.14, -12.80, -18.07, -23.37, -28.55, -33.45, -38.49, -43.59, -48.78, -53.38], [-8.36, -14.32, -19.84, -25.28, -30.6, -35.74, -40.80, -46.18, -51.1, -56.14], [-11.05, -17.57, -23.42, -29.18, -35.09, -40.24, -45.85, -51.18, -56.46, -61.77]])


def _nw(u, L, demean=False):
    u = u - u.mean(0) if demean else u
    V = u.T @ u / len(u)
    for j in range(1, L + 1):
        G = u[j:].T @ u[:-j] / len(u)
        V += (1 - j / (L + 1)) * (G + G.T)
    return V


def qll(y, X, Z=None, L=0):
    """Elliott and Muller (2006): X may change, Z is stable. Large negative values reject stability."""
    n, k = X.shape
    Q = X if Z is None or not Z.shape[1] else np.column_stack([X, Z])
    e = y - Q @ np.linalg.lstsq(Q, y, rcond=None)[0]
    u = X * e[:, None]
    u = np.linalg.solve(np.linalg.cholesky(_nw(u, L)), u.T).T
    r = 1 - 10 / n
    w = u.copy()
    for t in range(1, n):
        w[t] = r * w[t - 1] + u[t] - u[t - 1]
    x = r ** np.arange(1, n + 1)
    s = np.sum(w ** 2) - np.sum((x @ w) ** 2) / (x @ x)
    v = float(r * s - np.sum(u ** 2))
    return v, (QLL[:, k - 1] if k <= 10 else np.full(3, np.nan))


@jit
def _qnull(n, k, B, seed):
    np.random.seed(seed)
    r = 1 - 10 / n
    x = r ** np.arange(1, n + 1)
    xx = x @ x
    out = np.empty(B)
    for b in range(B):
        s = 0.
        for _ in range(k):
            u = np.random.standard_normal(n)
            u -= u.mean()
            w, a, c = u[0], 0., 0.
            a += w * w
            c += w * x[0]
            for t in range(1, n):
                w = r * w + u[t] - u[t - 1]
                a += w * w
                c += w * x[t]
            s += r * (a - c * c / xx) - u @ u
        out[b] = s
    return out


def qllp(v, n, k, B=4000):
    d = _qnull(min(n, 500), k, B, 1)
    return float((np.sum(d <= v) + 1) / (B + 1)), d


def path(y, X, slopes=None, var=True, L=0, grid=np.arange(0, 51, 5.), level=.95):
    """Muller and Petalas (2010): path of the coefficients (and of the log standard deviation) that minimises weighted average risk. slopes: positions that may change; the others and, without var, the variance are constant."""
    from .tvpath import Path, linear
    k = X.shape[1]
    M = linear(y, X)
    P = Path(M["th"], M["s"], M["H"], L, np.r_[np.arange(k) if slopes is None else np.asarray(slopes, int), [k] if var else []].astype(int), grid, level)
    return dict(ix=P.ix, b=P.b, se=P.se, lo=P.lo, hi=P.hi, const=P.const, w=P.w, grid=P.gr, sd0=P.sd0)


# ================================================================ kernel
KER = {"tri": "Triweight", "epa": "Epanechnikov", "gau": "Gaussian"}


@jit
def _kern(u, k):
    if k == 2:
        return np.exp(-.5 * u * u) / 2.506628274631
    if abs(u) > 1:
        return 0.
    return 1.09375 * (1 - u * u) ** 3 if k == 0 else .75 * (1 - u * u)


@jit
def _tv(Y, X, z, at, bw, k, ll, skip):
    """Local constant or local linear estimates at the points at. skip >= 0: leave the point and its neighbours out (at must be z)."""
    n, p = X.shape
    q = p * (1 + ll)
    m = Y.shape[1]
    B = np.full((len(at), p, m), np.nan)
    for s in range(len(at)):
        G, g = np.zeros((q, q)), np.zeros((q, m))
        c = 0
        for t in range(n):
            if skip >= 0 and abs(t - s) <= skip:
                continue
            w = _kern((z[t] - at[s]) / bw, k)
            if w <= 1e-12:
                continue
            c += 1
            d = z[t] - at[s]
            for i in range(q):
                xi = X[t, i] if i < p else X[t, i - p] * d
                for j in range(i, q):
                    G[i, j] += w * xi * (X[t, j] if j < p else X[t, j - p] * d)
                for j in range(m):
                    g[i, j] += w * xi * Y[t, j]
        if c < q:
            continue
        sc = np.zeros(q)
        for i in range(q):
            sc[i] = np.sqrt(max(G[i, i], 1e-300))
        for i in range(q):
            for j in range(i, q):
                G[i, j] /= sc[i] * sc[j]
                G[j, i] = G[i, j]
            g[i] /= sc[i]
        for i in range(q):
            G[i, i] += 1e-11
        v = np.linalg.solve(G, g)
        for i in range(p):
            B[s, i] = v[i] / sc[i]
    return B


def kernel(y, X, z=None, bw=None, ker="tri", ll=False, skip=0, B=200, level=.95, wild=True, seed=1, grid=None):
    """Casas and Fernandez-Casal (2022). z: smoothing variable, time by default."""
    n, p = X.shape
    t = np.arange(1, n + 1) / n if z is None else np.asarray(z, float)
    k = list(KER).index(ker)
    Y = np.ascontiguousarray(y[:, None])
    X = np.ascontiguousarray(X)
    rg = 1. if z is None else np.ptp(t)
    tab = None
    if bw is None:
        g = rg * np.r_[np.arange(.05, .5, .025), .5, .6, .8, 1., 1.5, 3., 20.]
        cv = []
        for h in g:
            b = _tv(Y, X, t, t, h, k, int(ll), max(skip, 0))[:, :, 0]
            f = (X * b).sum(1)
            cv.append(np.mean((y - f) ** 2) if np.isfinite(f).all() else np.nan)
        cv = np.array(cv)
        if not np.isfinite(cv).any():
            raise ModelError("Too few periods for the kernel estimates. Use fewer regressors.")
        bw = float(g[np.nanargmin(cv)])
        tab = (g / rg, cv)
    else:
        bw = bw * rg
    at = t if grid is None else grid
    b = _tv(Y, X, t, at, bw, k, int(ll), -1)[:, :, 0]
    f = (X * (b if grid is None else _tv(Y, X, t, t, bw, k, int(ll), -1)[:, :, 0])).sum(1)
    if not np.isfinite(b).all():
        raise ModelError("The bandwidth is too small: some windows hold fewer periods than coefficients.")
    e = y - f
    rng = np.random.default_rng(seed)
    e0 = e - e.mean()
    if wild:
        a = np.where(rng.random((n, B)) < (5 + math.sqrt(5)) / 10, (1 - math.sqrt(5)) / 2, (1 + math.sqrt(5)) / 2)
        E = e0[:, None] * a
    else:
        E = e0[rng.integers(0, n, (n, B))]
    D = _tv(np.ascontiguousarray(f[:, None] + E), X, t, at, bw, k, int(ll), -1)
    se = np.nanstd(D, 2, ddof=1)
    q = np.nanquantile(np.abs(D - D.mean(2, keepdims=True)) / se[:, :, None], level, axis=2)
    # stability: distance to constant coefficients, bootstrap under the constant model
    b0 = np.linalg.lstsq(X, y, rcond=None)[0]
    e1 = y - X @ b0
    s0 = np.sum(e1 ** 2) / np.sum(e ** 2) - 1
    a = np.where(rng.random((n, B)) < (5 + math.sqrt(5)) / 10, (1 - math.sqrt(5)) / 2, (1 + math.sqrt(5)) / 2)
    Y1 = (X @ b0)[:, None] + e1[:, None] * a
    R0 = Y1 - X @ np.linalg.lstsq(X, Y1, rcond=None)[0]
    B1 = _tv(np.ascontiguousarray(Y1), X, t, t, bw, k, int(ll), -1)
    R1 = Y1 - np.einsum("ti,tib->tb", X, B1)
    d = (R0 ** 2).sum(0) / (R1 ** 2).sum(0) - 1
    return dict(b=b, se=se, lo=b - q * se, hi=b + q * se, fit=f, e=e, bw=bw / rg, tab=tab, at=at, test=(float(s0), float((np.sum(d >= s0) + 1) / (B + 1))), r2=1 - np.sum(e ** 2) / np.sum((y - y.mean()) ** 2))


# ================================================================ random walk coefficients
@jit
def _kf(y, X, q, h, d0, store):
    """Kalman filter with diffuse start. q: innovation variances relative to h=1."""
    n, k = X.shape
    a, P = np.zeros(k), np.eye(k) * d0
    l, s = 0., 0.
    A, PP = np.zeros((n, k)), np.zeros((n, k, k))
    V, F = np.zeros(n), np.zeros(n)
    m = 0
    for t in range(n):
        if t:
            for i in range(k):
                P[i, i] += q[i]
        A[t] = a
        PP[t] = P
        x = X[t]
        g = P @ x
        f = x @ g + h
        v = y[t] - x @ a
        V[t], F[t] = v, f
        a = a + g * v / f
        P = P - np.outer(g, g) / f
        if t >= k:
            l += np.log(f)
            s += v * v / f
            m += 1
    return l, s, m, A, PP, V, F, a, P


def rw(y, X, change=None, level=.95):
    """Coefficients follow random walks; variances by maximum likelihood (concentrated on the error variance); smoothed paths."""
    n, k = X.shape
    X = np.ascontiguousarray(X)
    on = np.ones(k, bool) if change is None else np.isin(np.arange(k), change)
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    s2 = np.mean((y - X @ b) ** 2)
    sc = np.sqrt(s2 / np.maximum((X ** 2).mean(0), 1e-300) / n)
    d0 = 1e6

    def neg(u):
        q = np.zeros(k)
        q[on] = (np.exp(u) * sc[on]) ** 2 / s2
        l, s, m = _kf(y, X, q, 1., d0 * max(1., (sc ** 2).max() / s2 * n), False)[:3]
        return .5 * (l + m * math.log(s / m) + m * (1 + math.log(2 * math.pi)))
    best = None
    for st in (-1., .5, -4.):
        r = optimize.minimize(neg, np.full(on.sum(), st), method="L-BFGS-B", bounds=[(-12, 6)] * int(on.sum()))
        if best is None or r.fun < best.fun - 1e-6:
            best = r
    q = np.zeros(k)
    q[on] = (np.exp(best.x) * sc[on]) ** 2 / s2
    d = d0 * max(1., (sc ** 2).max() / s2 * n)
    l, s, m, A, PP, V, F, _, _ = _kf(y, X, q, 1., d, True)
    h = s / m
    # smoother of Durbin and Koopman
    r, N = np.zeros(k), np.zeros((k, k))
    S, SV = np.empty((n, k)), np.empty((n, k))
    for t in range(n - 1, -1, -1):
        x = X[t]
        L = np.eye(k) - np.outer(PP[t] @ x, x) / F[t]
        r = x * V[t] / F[t] + L.T @ r
        N = np.outer(x, x) / F[t] + L.T @ N @ L
        S[t] = A[t] + PP[t] @ r
        SV[t] = h * np.maximum(np.diag(PP[t] - PP[t] @ N @ PP[t]), 0)
    z = stats.norm.ppf(.5 + level / 2)
    se = np.sqrt(SV)
    l0 = -neg(np.full(on.sum(), -12.))
    lr = 2 * (-best.fun - l0)
    e = V / np.sqrt(F * h)
    return dict(b=S, se=se, lo=S - z * se, hi=S + z * se, filt=A, sig=math.sqrt(h), sdq=np.sqrt(q * h), ll=-best.fun, lr=float(max(lr, 0)), k=int(on.sum()), u=e[k:], fit=(X * S).sum(1), on=on)


@jit
def _lrnull(y0, X, G, B, seed, d0):
    np.random.seed(seed)
    n, k = X.shape
    out = np.empty(B)
    for b in range(B):
        y = np.random.standard_normal(n)
        best = np.inf
        z = 0.
        for g in range(len(G)):
            l, s, m, _, _, _, _, _, _ = _kf(y, X, G[g], 1., d0, False)
            v = .5 * (l + m * np.log(s / m))
            if g == 0:
                z = v
            best = min(best, v)
        out[b] = 2 * (z - best)
    return out


def rwtest(y, X, r, B=199, seed=1):
    """p-value of the likelihood ratio against constant coefficients: the variances lie on the border under the null, so the distribution is simulated over a grid of common ratios."""
    n, k = X.shape
    q = np.where(r["on"], 1 / np.maximum((X ** 2).mean(0), 1e-300) / n, 0.)
    G = np.array([q * v ** 2 for v in (0., .3, 1., 2., 4., 8., 16., 32.)])
    X = np.ascontiguousarray(X)
    d0 = 1e6 * max(1., q.max() * n)
    s = np.std(y - X @ np.linalg.lstsq(X, y, rcond=None)[0])
    f = [0.5 * (a[0] + a[2] * math.log(a[1] / a[2])) for a in (_kf(y / s, X, g, 1., d0, False) for g in G)]
    v = 2 * (f[0] - min(f))
    d = _lrnull(y, X, G, B, seed, d0)
    return float(v), float((np.sum(d >= v - 1e-9) + 1) / (B + 1)), float(np.quantile(d, .95))
