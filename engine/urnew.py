"""More unit-root tests: trend breaks at unknown dates by generalised least squares, adaptive lasso, forward and reverse regressions, covariates with a point-optimal test, semiparametric test of two unit roots, and changes in persistence.

References: Harvey, Leybourne and Taylor (2013), Arnold and Reinschlüssel (2024, 2026), Leybourne (1995), Elliott and Jansson (2003), Haldrup (1994), Kim (2000), Busetti and Taylor (2004), Cavaliere and Taylor (2008), Kejriwal, Yu and Perron (2020)."""
import functools
import json
import math
import os
import numpy as np
from . import ur
from .base import ModelError
from .nbx import jit

out = ur.out
UR = ur.UR


# ================================================================ minimum GLS t with trend breaks
@jit
def _gt(y, tb, c, p):
    """Generalised least squares trend with breaks in the slope, then the t statistic of the detrended series with p lags."""
    T, m = len(y), len(tb)
    k = m + 2
    a = 1 + c / T
    XX, Xy = np.zeros((k, k)), np.zeros(k)
    x, x0 = np.empty(k), np.zeros(k)
    for t in range(T):
        x[0], x[1] = 1., t + 1.
        for j in range(m):
            x[2 + j] = max(t + 1. - tb[j], 0.)
        w = 0. if t == 0 else a
        yd = y[t] - (w * y[t - 1] if t else 0.)
        for i in range(k):
            u = x[i] - w * x0[i]
            Xy[i] += u * yd
            for j in range(i + 1):
                XX[i, j] += u * (x[j] - w * x0[j])
        x0[:] = x
    for i in range(k):
        for j in range(i):
            XX[j, i] = XX[i, j]
    b = np.linalg.solve(XX, Xy)
    v = np.empty(T)
    for t in range(T):
        s = b[0] + b[1] * (t + 1.)
        for j in range(m):
            s += b[2 + j] * max(t + 1. - tb[j], 0.)
        v[t] = y[t] - s
    return _dft(v, p), v


@jit
def _dft(v, p):
    T = len(v)
    q = p + 1
    if q == 1:
        a = b = s = 0.
        for t in range(1, T):
            d = v[t] - v[t - 1]
            a += v[t - 1] ** 2
            b += v[t - 1] * d
            s += d * d
        r = b / a
        return r / math.sqrt((s - r * b) / (T - 2) / a)
    XX, Xy, yy = np.zeros((q, q)), np.zeros(q), 0.
    x = np.empty(q)
    for t in range(q, T):
        x[0] = v[t - 1]
        for j in range(1, q):
            x[j] = v[t - j] - v[t - j - 1]
        d = v[t] - v[t - 1]
        yy += d * d
        for i in range(q):
            Xy[i] += x[i] * d
            for j in range(q):
                XX[i, j] += x[i] * x[j]
    P = np.linalg.inv(XX)
    b = P @ Xy
    s2 = (yy - b @ Xy) / (T - q - q)
    return b[0] / math.sqrt(s2 * P[0, 0])


CB = {0: -13.5, 1: -17.6, 2: -21.5, 3: -25.5}


@jit
def _mdf(y, m, c, p, h, step):
    T = len(y)
    best, bb = np.inf, np.zeros(m, np.int64)
    path = np.full(T, np.nan)
    if m == 1:
        for i in range(h, T - h + 1):
            s = _gt(y, np.array([i]), c, p)[0]
            path[min(i, T - 1)] = s
            if s < best:
                best, bb = s, np.array([i])
        return best, bb, path
    g = np.arange(h, T - h + 1, step)
    for a in range(len(g)):
        for b in range(a + 1, len(g)):
            if g[b] - g[a] < h:
                continue
            if m == 2:
                s = _gt(y, np.array([g[a], g[b]]), c, p)[0]
                if s < best:
                    best, bb = s, np.array([g[a], g[b]])
            else:
                for d in range(b + 1, len(g)):
                    if g[d] - g[b] < h:
                        continue
                    s = _gt(y, np.array([g[a], g[b], g[d]]), c, p)[0]
                    if s < best:
                        best, bb = s, np.array([g[a], g[b], g[d]])
    return best, bb, path


@functools.lru_cache(None)
def _tab():
    f = os.path.join(ur.HERE, "tables", "mdf.json")
    return json.load(open(f)) if os.path.exists(f) else {}


def mdfstep(T, m):
    return 1 if m == 1 or T <= 120 and m == 2 or T <= 60 else 2 if m == 2 or T <= 110 else 4 if T <= 250 else max(5, T // 60)


def t_mdf(y, m=1, pmax=8, ic="maic", trim=.15):
    """Smallest DF-GLS statistic over the dates of m breaks in the trend."""
    T = len(y)
    h = max(int(trim * T), 3)
    if T - (m + 1) * h < 1:
        raise ModelError("The series is too short for that many breaks.")
    c, st = CB[m], mdfstep(T, m)
    s, b, path = _mdf(y, m, c, 0, h, st)
    p = 0
    for _ in range(3):                                      # lags at the dates found, then the dates with those lags
        v = _gt(y, b, c, 0)[1]
        q = min(ur.adf(v, "n", pmax, ic)["p"], max(0, T // 6))
        if q == p:
            break
        p = q
        s, b, path = _mdf(y, m, c, p, h, st)
    if st > 1:                                              # finer search around the best dates
        for _ in range(3):
            o = b.copy()
            for j in range(m):
                for d in range(-st, st + 1):
                    n = b.copy()
                    n[j] += d
                    if np.diff(np.r_[0, n, T]).min() >= h:
                        a = _gt(y, n, c, p)[0]
                        if a < s:
                            s, b = a, n
            if (o == b).all():
                break
    q = _tab().get(str(m))
    pv, cv = None, None
    if q:
        A = np.array(q["q"])
        g = 1 / np.array(q["T"], float)
        i = np.argsort(g)
        w = np.array([np.interp(1 / T, g[i], A[i, j]) for j in range(A.shape[1])])
        P = np.array(q["p"])
        pv, cv = float(np.interp(s, w, P)), np.interp([.01, .05, .1], P, w)
    return out(f"Minimum GLS t, {m} trend break{'s' if m > 1 else ''}", s, p, cv, pv, src="Simulated for this sample size", ref="Harvey, Leybourne and Taylor (2013)", breaks=[int(a) for a in b], **(dict(path=path) if m == 1 else {}), flags=(1, 0, 1))


# ================================================================ forward and reverse
def t_max(y, d="c", pmax=8, ic="tsig", common=True):
    """Leybourne (1995): the larger of the ADF statistics of the series and of the series read backwards."""
    a = ur.adf(y, d, pmax, ic, common)
    b = ur.adf(y[::-1].copy(), d, a["p"], "fixed", common)
    s = max(a["t"], b["t"])
    Q = _maxsim(len(y) if len(y) < 400 else 400, d)
    return out("ADF max, forward and reverse", s, a["p"], np.quantile(Q, [.01, .05, .1]), float((Q <= s).mean()), src="Simulated for this sample size", ref="Leybourne (1995)")


@functools.lru_cache(64)
def _maxsim(T, d):
    r = np.random.default_rng(7)
    Z = {"n": 0, "c": 1, "ct": 2}[d]
    Y = r.standard_normal((T, 20000)).cumsum(0)
    X = np.vander(np.linspace(-1, 1, T), 2, increasing=True)[:, :Z]
    S = []
    for V in (Y, Y[::-1]):
        dv, l = np.diff(V, axis=0), V[:-1]
        if Z:
            q = np.linalg.qr(X[1:])[0]
            dv, l = dv - q @ (q.T @ dv), l - q @ (q.T @ l)
        a = (l * l).sum(0)
        b = (l * dv).sum(0) / a
        S.append(b / np.sqrt(((dv - b * l) ** 2).sum(0) / (T - 2 - Z) / a))
    return np.sort(np.maximum(*S))


# ================================================================ adaptive lasso
LCV = {"n": [[7.43, 4.30, 3.07, 15.87, 5.73, 3.06], [7.23, 4.22, 3.03, 15.94, 5.81, 3.11], [7.18, 4.23, 3.03, 16.55, 5.93, 3.15], [7.06, 4.18, 3.00, 16.32, 5.94, 3.17], [7.03, 4.15, 2.99, 16.60, 5.98, 3.20], [7.00, 4.13, 2.97, 16.65, 6.01, 3.20], [6.97, 4.13, 2.97, 16.78, 6.04, 3.22]],
       "c": [[7.40, 4.28, 3.06, 13.21, 5.32, 3.08], [7.25, 4.23, 3.02, 13.55, 5.40, 3.12], [7.18, 4.21, 3.02, 13.72, 5.49, 3.17], [7.12, 4.19, 3.01, 14.02, 5.59, 3.22], [7.08, 4.16, 2.99, 13.98, 5.58, 3.21], [6.97, 4.15, 2.98, 13.96, 5.62, 3.23], [6.95, 4.15, 2.98, 13.93, 5.65, 3.23]],
       "ct": [[10.97, 7.22, 5.65, 20.15, 10.49, 7.24], [10.65, 7.07, 5.56, 20.85, 10.85, 7.51], [10.51, 7.03, 5.55, 21.41, 11.08, 7.65], [10.37, 6.94, 5.49, 21.68, 11.21, 7.72], [10.21, 6.90, 5.47, 21.84, 11.31, 7.83], [10.15, 6.85, 5.46, 22.06, 11.41, 7.88], [10.13, 6.87, 5.44, 22.25, 11.51, 7.93]]}


def _knot(Y, X, w, path=None):
    """Largest penalty at which the first coefficient leaves zero, on the path of the lasso."""
    Z = X / w
    k = Z.shape[1]
    G, g = Z.T @ Z, Z.T @ Y
    lam = np.abs(g).max()
    A = [int(np.argmax(np.abs(g)))]
    s = {A[0]: np.sign(g[A[0]])}
    if path is not None:
        path.append((lam, np.zeros(k)))
    kn = lam if A[0] == 0 else None
    if kn is not None and path is None:
        return kn
    for _ in range(10 * k + 60):
        Gi = np.linalg.pinv(G[np.ix_(A, A)])
        b, d = Gi @ g[A], Gi @ np.array([s[j] for j in A])
        best, jb, drop = -1., None, False
        for j in range(k):
            if j not in A:
                r, e = g[j] - G[j, A] @ b, G[j, A] @ d
                for u, v in ((r, 1 - e), (-r, 1 + e)):
                    if abs(v) > 1e-11 and best < u / v < lam - 1e-11:
                        best, jb, drop, sg = u / v, j, False, (1. if v == 1 - e and u == r else -1.)
        for i, j in enumerate(A):
            if abs(d[i]) > 1e-11 and best < b[i] / d[i] < lam - 1e-11:
                best, jb, drop = b[i] / d[i], j, True
        if best <= 1e-11 or jb is None:
            break
        lam = best
        if path is not None:
            q = np.zeros(k)
            q[A] = b - lam * d
            path.append((lam, q / w))
        if drop:
            A.remove(jb)
            if not A:
                break
        else:
            A.append(jb)
            s[jb] = sg
            if jb == 0 and kn is None:
                kn = lam
                if path is None:
                    return kn
    if path is not None:
        path.append((0., np.linalg.lstsq(X, Y, rcond=None)[0]))
    return kn if kn is not None else 0.


def _fd(y, d):
    v = y - y[0] if d != "n" else y.copy()
    return v - np.arange(len(y)) / (len(y) - 1) * v[-1] if d == "ct" else v


def _pad(y, p):
    dy = np.diff(y)
    return dy, np.column_stack([y[:-1]] + [np.r_[np.zeros(j), dy[:len(dy) - j]] for j in range(1, p + 1)])


def _npve(e, h=.1):
    r = np.arange(1, len(e) + 1) / len(e)
    K = np.exp(-.5 * ((r[:, None] - r) / h) ** 2)
    return K @ e ** 2 / K.sum(1)


def _rsmaic(v, pmin, pmax, h=.1):
    """Lag order by the modified criterion on the series rescaled by its volatility."""
    dy, X = _pad(v, 0)
    e = dy - X @ (X.T @ dy / (X.T @ X).ravel())
    s = np.sqrt(np.maximum(_npve(e, h), 1e-300))
    y = np.r_[0, np.cumsum(dy / s)]
    dy, X = _pad(y, pmax)
    n = len(dy) - pmax
    if n < 10:
        pmax = max(0, len(dy) - 12)
        n = len(dy) - pmax
    B = []
    for k in range(min(pmin, pmax), pmax + 1):
        Z = X[:, :k + 1]
        b = np.linalg.lstsq(Z, dy, rcond=None)[0]
        e = (dy - Z @ b)[pmax:]
        s2 = e @ e / n
        B.append((math.log(s2) + 2 * (k + Z[pmax:, 0] @ Z[pmax:, 0] * b[0] ** 2 / s2) / n, k))
    return min(B)[1]


def _ladj(y, d):
    if d == "n":
        return y
    Z = np.vander(np.arange(1., len(y) + 1), 2 if d == "ct" else 1, increasing=True)
    return y - Z @ np.linalg.lstsq(Z, y, rcond=None)[0]


def _lasstat(y, d, p, rng, path=None, R=150):
    v = _fd(y, d)
    dy, X = _pad(v, p)
    b = np.linalg.lstsq(X, dy, rcond=None)[0]
    e = dy - X @ b
    s2 = max(e @ e / (len(dy) - p - 1), 1e-300)
    w = 1 / np.maximum(np.abs(b), 1e-12)
    t = _knot(dy, X, w, path) / s2
    u = _ladj(y, d)
    du, Z = _pad(u, p)
    c = np.linalg.lstsq(Z, du, rcond=None)[0]
    r = du - Z @ c
    o = r @ r / len(r) / max((1 - c[1:].sum()) ** 2, 1e-12)
    n = len(y)
    W = np.vstack([np.zeros(R), rng.standard_normal((n - 1, R)).cumsum(0)])
    q = np.linalg.qr(np.vander(np.arange(1., n + 1), 2, increasing=True))[0]
    W, h = W - q @ (q.T @ W), u / math.sqrt(o)
    h = h - q @ (q.T @ h)
    J = float(np.diff(np.quantile(h @ W / (W * W).sum(0), [.05, .95]))[0])
    w2 = w.copy()
    w2[0] *= max(J, 1e-10)
    return t, _knot(dy, X, w2) / s2, b, e, J


def t_lasso(y, d="c", pmax=8, B=299, seed=1, boot=True, cb=None):
    """Two statistics: where the lasso path first uses the lagged level, and the same with a weight that measures persistence."""
    rng = np.random.default_rng(seed)
    p = _rsmaic(_ladj(y, d), 0, pmax)
    P = []
    a, b, c, e, J = _lasstat(y, d, p, rng, P)
    T = len(y) - 1
    g = np.array([50, 75, 100, 150, 250, 500, 1000.])
    C = np.array([np.interp(T, g, q) for q in np.array(LCV[d]).T])
    R = []
    S = None
    if boot:
        e = e - e.mean()
        S = np.empty((B, 2))
        for i in range(B):
            u = rng.standard_normal(len(e)) * e
            for t in range(len(u)):
                for j in range(1, p + 1):
                    if t >= j:
                        u[t] += c[j] * u[t - j]
            z = np.r_[0, np.cumsum(u)]
            S[i] = _lasstat(z, d, _rsmaic(_ladj(z, d), 0, pmax), rng)[:2]
            if cb and i % 20 == 0:
                cb(i / B)
    for i, (n, s) in enumerate((("Adaptive lasso, τ", a), ("Adaptive lasso with persistence weight, τ(IE)", b))):
        R.append(out(n, s, p, C[3 * i:3 * i + 3] if not boot else np.quantile(S[:, i], [.99, .95, .9]), None if not boot else float((S[:, i] >= s).mean()), "right", UR, "Sieve wild bootstrap" if boot else "Arnold and Reinschlüssel (2024)", "Arnold and Reinschlüssel (2024, 2026)", lasso=P, rho=float(c[0]), **(dict(draws=S[:, i]) if boot else {})))
    return R


# ================================================================ Elliott and Jansson
EJ = np.array([[3.34, 3.41, 3.54, 3.76, 4.15, 4.79, 5.88, 7.84, 12.12, 25.69], [3.34, 3.41, 3.54, 3.76, 4.15, 4.79, 5.88, 7.84, 12.12, 25.69], [3.34, 3.41, 3.54, 3.70, 3.96, 4.41, 5.12, 6.37, 9.17, 17.99], [5.70, 5.79, 5.98, 6.38, 6.99, 7.97, 9.63, 12.60, 19.03, 39.62], [5.70, 5.77, 6.00, 6.40, 7.07, 8.15, 10.00, 13.36, 20.35, 41.87]])


def _varres(Z, k, d):
    T = len(Z)
    X = np.column_stack([Z[k - j:T - j] for j in range(1, k + 1)] + ([np.ones(T - k)] if d else []) + ([np.arange(1., T - k + 1)] if d == 2 else []))
    B = np.linalg.lstsq(X, Z[k:], rcond=None)[0]
    return B, Z[k:] - X @ B


def t_ej(y, x, case=3, k=1):
    """Point-optimal test with stationary covariates. case: 1 none, 2 constant for y, 3 constants, 4 also a trend for y, 5 trends."""
    Z = np.column_stack([y, x])
    Z = Z[np.isfinite(Z).all(1)]
    n = Z.shape[1]
    d = 0 if case == 1 else 1 if case <= 3 else 2
    # long-run covariance of (Δy with the root imposed, x): VAR in (y quasi-differenced under the null, x)
    V = np.column_stack([np.r_[0., np.diff(Z[:, 0])], Z[:, 1:]])[1:]
    B, e = _varres(V, k, d)
    S = e.T @ e / len(e)
    A = np.linalg.inv(np.eye(n) - sum(B[n * j:n * (j + 1)].T for j in range(k)))
    O = A @ S @ A.T
    r2 = float(np.clip(O[0, 1:] @ np.linalg.solve(O[1:, 1:], O[1:, 0]) / O[0, 0], 0, .999))
    P = np.linalg.inv(O)
    c = -7. if case <= 3 else -13.5
    T = len(Z)
    m = n - 1
    s = np.zeros(2 * n)
    s[{1: slice(0, 0), 2: slice(0, 1), 3: slice(0, n), 4: slice(0, n + 1), 5: slice(0, 2 * n)}[case]] = 1
    L = []
    t = np.arange(1., T + 1)
    for rho in (1., 1 + c / T):
        z = Z.copy()
        z[1:, 0] -= rho * Z[:-1, 0]
        D = np.zeros((T, n, 2 * n))
        D[:, 0, 0] = np.r_[1, np.full(T - 1, 1 - rho)]
        D[:, 0, n] = np.r_[1, t[1:] - rho * t[:-1]]
        for j in range(1, n):
            D[:, j, j], D[:, j, n + j] = 1, t
        H = np.einsum("tia,ij,tjb->ab", D, P, D) * np.outer(s, s)
        h = np.einsum("tia,ij,tj->a", D, P, z) * s
        b = np.linalg.pinv(H) @ h
        u = z - np.einsum("tia,a->ti", D, b)
        e = _varres(u, k, 0)[1]
        L.append(e.T @ e / len(e))
    lam = T * (np.trace(np.linalg.solve(L[0], L[1])) - (m + 1 + c / T))
    q = float(np.interp(10 * r2, np.arange(10.), EJ[case - 1]))
    return dict(stat=float(lam), cv=q, r2=r2, case=case, k=k, n=T)


# ================================================================ two unit roots, semiparametric
def t_haldrup(y, d="c", l=None, kind="bartlett"):
    """Haldrup (1994): joint test of two unit roots, corrected for serial correlation with a long-run variance and not with lags."""
    from .urmore import _i2x
    X, Y = _i2x(y, d, 0)
    if X.shape[1] > 2:
        q = np.linalg.qr(X[:, 2:])[0]
        W, v = X[:, :2] - q @ (q.T @ X[:, :2]), Y - q @ (q.T @ Y)
    else:
        W, v = X[:, :2], Y
    e = v - W @ np.linalg.lstsq(W, v, rcond=None)[0]
    n = len(e)
    s0 = e @ e / n
    l = ur.bw(n) if l is None else l
    s = s0 + 2 * sum((1 - j / (l + 1)) * (e[j:] @ e[:-j]) / n for j in range(1, l + 1))
    g = W.T @ v - np.array([0, n * .5 * (s - s0)])
    F = float(g @ np.linalg.solve(W.T @ W, g)) / 2 / s
    q, c = ur.pv(f"hf_{d}", len(y), F, "right")
    return out("Haldrup semiparametric F, two unit roots", F, None, c, q, "right", "two unit roots", "Simulated for this sample size", "Haldrup (1994)", bw=l)


# ================================================================ change in persistence
@jit
def _ratio(y, k, h):
    """Kim's ratio for every date: squares of the partial sums after the date over those before it."""
    T = len(y)
    K = np.full(T, np.nan)
    for b in range(h, T - h + 1):
        r = np.zeros(2)
        for w in range(2):
            lo, hi = (0, b) if w == 0 else (b, T)
            n = hi - lo
            m = y[lo:hi].mean()
            s = 0.
            if k == 2:
                a = c = 0.
                for t in range(n):
                    x = t - (n - 1) / 2
                    a += x * (y[lo + t] - m)
                    c += x * x
                s = a / c
            q = S = 0.
            for t in range(n):
                S += y[lo + t] - m - s * (t - (n - 1) / 2)
                q += S * S
            r[w] = q / n / n
        K[b - 1] = r[1] / r[0]
    return K


def _func(K):
    K = K[np.isfinite(K)]
    R = 1 / K
    f = lambda v: (v.mean(), math.log(np.mean(np.exp(np.minimum(.5 * v, 700)))), v.max())
    a, b = f(K), f(R)
    return np.array([*a, *b, *np.maximum(a, b)])


def ratios(y, d="c", trim=.2, B=499, seed=1, cb=None):
    """Nine statistics: mean, exponential mean and maximum for a rise of persistence, a fall, and an unknown direction."""
    T, k = len(y), 2 if d == "ct" else 1
    h = max(int(trim * T), 5)
    K = _ratio(y, k, h)
    s = _func(K)
    X = np.vander(np.arange(1., T + 1), k, increasing=True)
    e = y - X @ np.linalg.lstsq(X, y, rcond=None)[0]
    r = np.random.default_rng(seed)
    S, W = np.empty((B, 9)), np.empty((B, 9))
    for i in range(B):
        S[i] = _func(_ratio(r.standard_normal(T), k, h))
        W[i] = _func(_ratio(e * r.standard_normal(T), k, h))
        if cb and i % 50 == 0:
            cb(i / B)
    n = [f"{a}, {b}" for b in ("from I(0) to I(1)", "from I(1) to I(0)", "either direction") for a in ("Mean", "Exponential mean", "Maximum")]
    d0, d1 = int(np.nanargmax(K)) + 1, int(np.nanargmin(K)) + 1
    return dict(K=K, rows=[(a, s[i], float((S[:, i] >= s[i]).mean()), float((W[:, i] >= s[i]).mean())) for i, a in enumerate(n)], up=d0, down=d1, h=h)


@jit
def _csum(D):
    T, k = D.shape
    C = np.zeros((T + 1, k, k))
    for t in range(T):
        for i in range(k):
            for j in range(k):
                C[t + 1, i, j] = C[t, i, j] + D[t, i] * D[t, j]
    return C


@jit
def _segssr(C, a, b):
    """Sum of squares explained by constant and lagged level inside [a, b): columns 0 dependent, 1 constant, 2 level."""
    n = C[b, 1, 1] - C[a, 1, 1]
    y1, x1 = C[b, 0, 1] - C[a, 0, 1], C[b, 1, 2] - C[a, 1, 2]
    xx = C[b, 2, 2] - C[a, 2, 2] - x1 * x1 / n
    xy = C[b, 0, 2] - C[a, 0, 2] - x1 * y1 / n
    return y1 * y1 / n + xy * xy / xx if xx > 1e-12 and xy < 0 else 0.   # only a root below one counts as stationary


@jit
def _shift(D, h, two):
    """Largest gain over a unit root everywhere: patterns 01, 10, 010, 101 (0: stationary part)."""
    T = len(D)
    C = _csum(D)
    tot = C[T, 0, 0]
    best = np.zeros(4)
    at = np.zeros((4, 2), np.int64)
    for b in range(h, T - h + 1):
        for w in range(2):
            g = _segssr(C, 0, b) if w == 0 else _segssr(C, b, T)
            if g > best[w]:
                best[w] = g
                at[w, 0] = b
    if two:
        for b in range(h, T - 2 * h + 1):
            g0 = _segssr(C, 0, b)
            for c in range(b + h, T - h + 1):
                g = g0 + _segssr(C, c, T)
                if g > best[2]:
                    best[2] = g
                    at[2, 0], at[2, 1] = b, c
                g = _segssr(C, b, c)
                if g > best[3]:
                    best[3] = g
                    at[3, 0], at[3, 1] = b, c
    F = np.empty(4)
    for w in range(4):
        q = 4 if w == 2 else 2
        F[w] = best[w] / q / ((tot - best[w]) / (T - q))
    return F, at


PAT = ["I(0), then I(1)", "I(1), then I(0)", "I(0), I(1), I(0)", "I(1), I(0), I(1)"]


def _swprep(y, p, tr):
    dy = np.diff(y)
    L = [np.r_[np.full(j, np.nan), dy[:-j]] for j in range(1, p + 1)] + ([np.ones(len(dy))] if tr else [])
    D = np.column_stack([dy, np.ones(len(dy)), y[:-1] - y.mean()] + L)[p:]
    if len(L):
        X = D[:, 3:]
        q = np.linalg.qr(X)[0]
        f = D[:, 0] - q @ (q.T @ D[:, 0])
        g = D[:, 2] - q @ (q.T @ D[:, 2])
        c = np.linalg.lstsq(X, D[:, 0], rcond=None)[0]
        return np.ascontiguousarray(np.column_stack([f, np.ones(len(f)), g])), c
    return np.ascontiguousarray(D[:, :3]), np.zeros(0)


def switches(y, d="c", pmax=8, trim=.15, B=299, seed=1, two=True, cb=None):
    """Unit root everywhere against one or two moves between a unit root and a stationary part, wild bootstrap."""
    p = ur.adf(y, d, pmax, "bic")["p"]
    D, c = _swprep(y, p, d == "ct")
    T = len(D)
    h = max(int(trim * T), p + 6)
    if 3 * h > T:
        two = False
    if 2 * h > T:
        raise ModelError("The series is too short to look for changes in persistence.")
    F, at = _shift(D, h, two)
    e = D[:, 0]
    r = np.random.default_rng(seed)
    S = np.empty((B, 4))
    phi = c[:p]
    mu = c[-1] if d == "ct" else 0.
    for i in range(B):
        u = np.r_[np.zeros(p), e * (2. * r.integers(0, 2, T) - 1) + mu]
        for t in range(p, len(u)):
            for j in range(p):
                u[t] += phi[j] * u[t - 1 - j]
        S[i] = _shift(_swprep(np.r_[0, np.cumsum(u)], p, d == "ct")[0], h, two)[0]
        if cb and i % 20 == 0:
            cb(i / B)
    n = 4 if two else 2
    p1 = np.array([(S[:, j] >= F[j]).mean() for j in range(n)])
    pb = np.column_stack([1 - (np.argsort(np.argsort(S[:, j]))) / B for j in range(n)]).min(1)        # smallest p-value of each sample
    j = min(range(n), key=lambda i: (p1[i], -F[i] / np.quantile(S[:, i], .95)))
    return dict(F=F[:n], p=[float((S[:, j] >= F[j]).mean()) for j in range(n)], best=j, top=float(p1[j]), ptop=float((pb <= max(p1[j], 1 / B)).mean()), at=[(at[j, :1] if j < 2 else at[j]) + p + 1 for j in range(n)], lag=p, h=h)


# ================================================================ trend and trend break without knowing whether the noise has a unit root
def _tau50(m, l=None):
    """Percentile of the unit-root t statistic that the bias correction uses: the median for the trend test, the 5% point with a break (by its place), which keeps the root at one more often."""
    q = TAU50[m]
    return q[4] if l is None else np.interp(l, np.arange(1, 10) / 10, q)


TAU50 = {'t': [-2.19, -2.19, -2.19, -2.19, -2.19, -2.19, -2.19, -2.19, -2.19],
         'A': [-3.71, -3.88, -3.88, -3.83, -3.77, -3.8, -3.86, -3.86, -3.81],
         'B': [-3.47, -3.69, -3.81, -3.87, -3.9, -3.91, -3.86, -3.81, -3.69],
         'C': [-3.64, -3.99, -4.18, -4.29, -4.32, -4.3, -4.24, -4.12, -3.9]}


@jit
def _feas(y, X, p, tp, r):
    """Quasi-differenced regression: estimate of the root, corrected for bias and set to one when it is close to one (Perron and Yabu 2009)."""
    T, k = X.shape
    A = np.linalg.inv(X.T @ X)
    u = y - X @ (A @ (X.T @ y))
    n = T - p - 1
    Z = np.empty((n, p + 1))
    d = np.empty(n)
    for i in range(n):
        t = i + p + 1
        d[i] = u[t]
        Z[i, 0] = u[t - 1]
        for j in range(p):
            Z[i, 1 + j] = u[t - 1 - j] - u[t - 2 - j]
    P = np.linalg.inv(Z.T @ Z)
    b = P @ (Z.T @ d)
    e = d - Z @ b
    s2 = e @ e / (n - p - 1)
    se = math.sqrt(s2 * P[0, 0])
    a, tau = b[0], (b[0] - 1) / se
    Ip = (p + 1 + 1) // 2
    aa = 10.
    c1 = (1 + r) * T
    c2 = (c1 - tp * tp * (Ip + T)) / (tp * (aa + tp) * (Ip + T))
    if tau > tp:
        C = -tau
    elif tau > -aa:
        C = Ip / T * tau - (1 + r) / (tau + c2 * (tau + aa))
    elif tau > -math.sqrt(c1):
        C = Ip / T * tau - (1 + r) / tau
    else:
        C = 0.
    a = min(a + C * se, 1.)
    if abs(a - 1) < 1 / math.sqrt(T):
        a = 1.
    a = max(a, -.99)
    Y, W = y.copy(), X.copy()
    for t in range(T - 1, 0, -1):
        Y[t] -= a * y[t - 1]
        W[t] -= a * X[t - 1]
    Q = np.linalg.inv(W.T @ W)
    g = Q @ (W.T @ Y)
    v = Y - W @ g
    if a == 1.:                                              # long-run variance: autoregressive at a unit root, kernel otherwise
        m = T - 1 - p
        if p:
            S = np.empty((m, p))
            for i in range(m):
                for j in range(p):
                    S[i, j] = v[i + p - j]
            c = np.linalg.inv(S.T @ S) @ (S.T @ v[p + 1:])
            w = v[p + 1:] - S @ c
            h = w @ w / m / max(1 - c.sum(), .05) ** 2
        else:
            h = v[1:] @ v[1:] / m
    else:
        g0 = v @ v / T
        g1 = v[1:] @ v[:-1] / g0 / T
        g1 = min(max(g1, -.97), .97)
        bw = 1.3221 * (4 * g1 * g1 / (1 - g1) ** 4 * T) ** .2
        h = g0
        if bw > .05:
            for j in range(1, T):
                x = 6 * math.pi * j / bw / 5
                h += 2 * 3 / (x * x) * (math.sin(x) / x - math.cos(x)) * (v[j:] @ v[:-j]) / T
    return a, g, Q, max(h, 1e-12), v


def _bic(u, pmax):
    n, B = len(u), []
    for p in range(pmax + 1):
        Z = np.column_stack([u[pmax:-1]] + [(u[1:] - u[:-1])[pmax - j:n - 1 - j] for j in range(1, p + 1)])
        d = u[pmax + 1:]
        e = d - Z @ np.linalg.lstsq(Z, d, rcond=None)[0]
        B.append((math.log(e @ e / len(d)) + (p + 1) * math.log(len(d)) / len(d), p))
    return min(B)[1]


def t_trend(y, pmax=4):
    """Is there a trend? Perron and Yabu (2009) and the weighted statistic of Harvey, Leybourne and Taylor (2007); both are normal under the null."""
    T = len(y)
    X = np.column_stack([np.ones(T), np.arange(1., T + 1)])
    u = ur.ols(y, X)[0]
    p = _bic(u, pmax)
    a, g, Q, h, _ = _feas(y, X, p, _tau50("t"), 2)
    t = g[1] / math.sqrt(h * Q[1, 1])
    lr = lambda e: ur.lrv(e - e.mean(), "qs")
    z0 = g0 = np.linalg.lstsq(X, y, rcond=None)[0][1]
    z0 = g0 / math.sqrt(lr(u) / ((X[:, 1] - X[:, 1].mean()) ** 2).sum())
    d = np.diff(y)
    z1 = d.mean() / math.sqrt(lr(d) / len(d))
    U, S = ur.t_dfgls(y, "ct", pmax, "maic")["stat"], ur.t_kpss(y, "ct", "qs")["stat"]
    l = math.exp(-.00025 * (U / S) ** 2)
    z = (1 - l) * z0 + l * z1
    from scipy.stats import norm
    q = lambda s: float(2 * norm.sf(abs(s)))
    return dict(rows=[("Perron-Yabu t", t, q(t)), ("Perron-Yabu t, simulated for this sample size", t, float(max((k >= abs(t)).mean() for k in _tsim(T)))), ("Harvey-Leybourne-Taylor zλ", z, q(z)), ("t if the noise is I(0)", z0, q(z0)), ("t if the noise is I(1)", z1, q(z1))], root=float(a), slope=float(g[1]), se=math.sqrt(h * Q[1, 1]), lag=p, lam=l, slope0=float(g0), slope1=float(d.mean()))


@functools.lru_cache(64)
def _tsim(T, B=3000):
    r, X, S = np.random.default_rng(12), np.column_stack([np.ones(T), np.arange(1., T + 1)]), []
    for rw in (0, 1):
        s = []
        for _ in range(B):
            e = r.standard_normal(T)
            _, g, Q, h, _ = _feas(e.cumsum() if rw else e, X, 0, _tau50("t"), 2)
            s.append(abs(g[1]) / math.sqrt(h * Q[1, 1]))
        S.append(np.array(s))
    return S


@jit
def _wpath(y, m, h, p, tp):
    T = len(y)
    W, R = np.full(T, np.nan), np.full(T, np.nan)
    k = 4 if m == 2 else 3
    for b in range(h, T - h + 1):
        X = np.ones((T, k))
        for t in range(T):
            X[t, 1] = t + 1
            du, dt = 1. if t >= b else 0., t + 1. - b if t >= b else 0.
            if m == 0:
                X[t, 2] = du
            elif m == 1:
                X[t, 2] = dt
            else:
                X[t, 2], X[t, 3] = du, dt
        a, g, Q, hv, _ = _feas(y, X, p, tp[b], k)
        q = np.ascontiguousarray(Q[2:, 2:])
        c = np.ascontiguousarray(g[2:])
        W[min(b, T - 1)] = c @ np.linalg.solve(q, c) / hv
        R[min(b, T - 1)] = a
    return W, R


def _wsim(T, m, trim, B=1000):
    """The larger of the critical values under white noise and under a random walk."""
    r, S = np.random.default_rng(11), []
    h = max(int(trim * T), 4)
    for rw in (0, 1):
        s = []
        for _ in range(B):
            e = r.standard_normal(T)
            w = _wpath(e.cumsum() if rw else e, m, h, 0, _tau50("ABC"[m], np.arange(T + 1) / T))[0]
            w = w[np.isfinite(w)]
            s.append(math.log(np.mean(np.exp(np.minimum(w / 2, 700)))))
        S.append(np.sort(s))
    return S


@functools.lru_cache(None)
def _wtab():
    return json.load(open(os.path.join(ur.HERE, "tables", "wbreak.json")))


def t_wbreak(y, model="C", pmax=4, trim=.15):
    """Does the level or the slope break at an unknown date? Exponential mean of Wald statistics (Perron and Yabu 2009)."""
    T, m = len(y), "ABC".index(model)
    h = max(int(trim * T), 4)
    X0 = np.column_stack([np.ones(T), np.arange(1., T + 1)])
    best = np.inf
    for b in range(h, T - h + 1):                            # lags from the residuals at the least-squares date
        X = np.column_stack([X0] + ([np.r_[np.zeros(b), np.ones(T - b)]] if m != 1 else []) + ([np.maximum(X0[:, 1] - b, 0)] if m else []))
        u = ur.ols(y, X)[0]
        if u @ u < best:
            best, ub, d = u @ u, u, b
    p = _bic(ub, pmax)
    W, R = _wpath(y, m, h, p, _tau50(model, np.arange(T + 1) / T))
    w = W[np.isfinite(W)]
    s = math.log(np.mean(np.exp(np.minimum(w / 2, 700))))
    q = _wtab()[str(m)]
    g = 1 / np.array([float(k) for k in q["q"]])
    A = np.array(list(q["q"].values()))                      # T, noise, probability
    i = np.argsort(g)
    P = np.array(q["p"])
    S = [np.array([np.interp(1 / T, g[i], A[i, w_, j]) for j in range(len(P))]) for w_ in (0, 1)]
    cv = np.max([np.interp([.99, .95, .9], P, k) for k in S], 0)
    p0, p1 = (float(1 - np.interp(s, k, P)) for k in S)
    return dict(stat=s, cv=cv, p=max(p0, p1), p0=p0, p1=p1, W=W, root=R, at=int(np.nanargmax(W)), ls=d, lag=p, h=h)


# ================================================================ additive outliers
def outliers(y, a=.05, mx=5):
    """Perron and Rodriguez (2003): outliers one by one from the first differences. Critical values from a random walk of the same length."""
    d, at, T = np.diff(y), [], len(y)
    for _ in range(mx):
        k = np.ones(len(d), bool)
        for i in at:
            k[max(i - 1, 0):i + 1] = False
        v = d - np.where(k, d, np.nan)[k].mean()
        w = np.where(k, v, 0)
        R0, R1 = (w ** 2).sum() / k.sum(), (w[1:] * w[:-1]).sum() / k.sum()
        s = np.full(T, 0.)
        s[1:-1] = np.abs(v[:-1] - v[1:]) / 2 / math.sqrt(max(R0 - R1, 1e-300) / 2)
        for i in at:
            s[max(i - 1, 0):i + 2] = 0
        j = int(np.argmax(s))
        if s[j] <= _aocv(T, a):
            break
        at.append(j)
    return sorted(at)


@functools.lru_cache(64)
def _aocv(T, a):
    d = np.random.default_rng(3).standard_normal((4000, T - 1))
    d -= d.mean(1, keepdims=True)
    s = np.abs(d[:, :-1] - d[:, 1:]).max(1) / 2 / np.sqrt(((d ** 2).mean(1) - (d[:, 1:] * d[:, :-1]).sum(1) / (T - 1)) / 2)
    return float(np.quantile(s, 1 - a))


def t_ao(y, d="c", pmax=8, ic="tsig", common=True):
    """ADF with dummies for the additive outliers that the data show (Franses and Haldrup 1994)."""
    at = outliers(y)
    T = len(y)
    p = ur.adf(y, d, pmax, ic, common)["p"]
    dy = np.diff(y)
    D = [np.r_[np.zeros(i + j), 1, np.zeros(max(T - i - j - 1, 0))][:T] for i in at for j in range(p + 2) if i + j < T]
    X = np.column_stack([y[:-1], ur.det(T, d)[1:]] + [np.r_[np.zeros(j), dy[:-j]] for j in range(1, p + 1)] + [v[1:] for v in D])[p:]
    X = X[:, (np.abs(X) > 0).any(0)]
    Y = dy[p:]
    P = np.linalg.pinv(X.T @ X)
    b = P @ X.T @ Y
    e = Y - X @ b
    s = b[0] / math.sqrt(e @ e / (len(Y) - np.linalg.matrix_rank(X)) * P[0, 0])
    q, c = ur.pv(f"adf_{d}", T, s)
    if c is None:
        c = ur.t_adf(y, d, p, "fixed")["cv"]
    return out(f"ADF free of additive outliers ({len(at)} found)", s, p, c, q, src="As the ADF test", ref="Franses and Haldrup (1994)", outliers=at)


# ================================================================ seasonal difference
def t_ocsb(y, s=12, pmax=3, ic="aic"):
    """Osborn, Chui, Smith and Birchenhall (1988): is a seasonal difference needed on top of the first one?"""
    def reg(p, cut):
        z = np.diff(y)
        z = z[s:] - z[:-s]                                    # first and seasonal difference
        n = len(z)
        Z = np.column_stack([z[p - j:n - j] for j in range(1, p + 1)]) if p else np.zeros((n, 0))
        a = np.linalg.lstsq(Z, z[p:], rcond=None)[0] if p else np.zeros(0)
        f = lambda v: v[p:] - sum((a[j - 1] * v[p - j:len(v) - j] for j in range(1, p + 1)), np.zeros(len(v) - p)) if p else v
        z4 = f(y[s:] - y[:-s])
        z5 = f(np.diff(y))
        m = n - p
        A = z4[len(z4) - m - 1:-1]
        B = z5[len(z5) - m - s:len(z5) - s]
        X = np.column_stack([A, B, Z[len(Z) - m:]])[cut - p:]
        Y = z[p:][cut - p:]
        P = np.linalg.inv(X.T @ X)
        b = P @ X.T @ Y
        e = Y - X @ b
        s2 = e @ e / (len(Y) - X.shape[1])
        k = X.shape[1] + 1
        L = len(Y) * math.log(e @ e / len(Y))
        return b[:2] / np.sqrt(s2 * np.diag(P)[:2]), {"aic": L + 2 * k, "bic": L + k * math.log(len(Y)), "fixed": -p}[ic]
    p = min(range(pmax + 1), key=lambda q: reg(q, pmax)[1]) if ic != "fixed" else pmax
    t = reg(p, p)[0]
    l = math.log(s)
    cv = -.2937411 * math.exp(-.2850853 * (l - .7656451) - .05983644 * (l - .7656451) ** 2) - 1.652202
    return out("OCSB, seasonal unit root", t[1], p, [np.nan, cv, np.nan], None, src="Response surface at 5%", ref="Osborn, Chui, Smith and Birchenhall (1988)", t1=float(t[0]))
