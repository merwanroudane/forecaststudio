"""Volatility and correlations of several series: constant, dynamic, asymmetric and equal correlations in two steps, and the BEKK model in one.

References: Bollerslev (1990), Engle (2002), Engle and Sheppard (2001), Cappiello, Engle and Sheppard (2006), Engle and Kelly (2012), Engle and Kroner (1995), Kroner and Ng (1998), Tse (2000)."""
import math
import numpy as np
from scipy import linalg, optimize, special, stats
from .base import ModelError
from . import garch as G
from .nbx import jit

MODEL = {"dcc": "Dynamic correlations (DCC)", "adcc": "Asymmetric dynamic correlations (ADCC)", "deco": "One dynamic correlation for all (DECO)", "ccc": "Constant correlations (CCC)", "bekk": "Full BEKK", "dbekk": "Diagonal BEKK"}


@jit
def _corr(z, a, b, g, S, N, deco):
    """Correlation matrices by period. Q starts at its long-run value."""
    T, n = z.shape
    R = np.empty((T, n, n))
    Q = S.copy()
    w = np.empty((n, n))
    for i in range(n):
        for j in range(n):
            w[i, j] = (1 - a - b) * S[i, j] - g * N[i, j]
    for t in range(T):
        if t:
            for i in range(n):
                for j in range(n):
                    ni, nj = min(z[t - 1, i], 0.), min(z[t - 1, j], 0.)
                    Q[i, j] = w[i, j] + a * z[t - 1, i] * z[t - 1, j] + g * ni * nj + b * Q[i, j]
        m = 0.
        for i in range(n):
            for j in range(n):
                R[t, i, j] = Q[i, j] / math.sqrt(Q[i, i] * Q[j, j])
                if i != j:
                    m += R[t, i, j]
        if deco:
            m /= n * (n - 1)
            for i in range(n):
                for j in range(n):
                    R[t, i, j] = 1. if i == j else m
    return R


@jit
def _qll(z, R):
    """log|R| and z'R^-1 z by period."""
    T, n = z.shape
    d, q = np.empty(T), np.empty(T)
    L = np.zeros((n, n))
    u = np.empty(n)
    for t in range(T):
        ld = s = 0.
        for i in range(n):
            for j in range(i + 1):
                v = R[t, i, j]
                for k in range(j):
                    v -= L[i, k] * L[j, k]
                if i == j:
                    if not v > 0:
                        d[t] = q[t] = np.nan
                        return d, q
                    L[i, i] = math.sqrt(v)
                    ld += 2 * math.log(L[i, i])
                else:
                    L[i, j] = v / L[j, j]
            v = z[t, i]
            for k in range(i):
                v -= L[i, k] * u[k]
            u[i] = v / L[i, i]
            s += u[i] * u[i]
        d[t], q[t] = ld, s
    return d, q


def _tll(d, q, n, nu):
    """Log density of the vector: normal, or Student t with unit variances."""
    if nu is None:
        return -.5 * (n * math.log(2 * math.pi) + d + q)
    return special.gammaln((nu + n) / 2) - special.gammaln(nu / 2) - n / 2 * math.log(math.pi * (nu - 2)) - .5 * d - (nu + n) / 2 * np.log1p(q / (nu - 2))


class Corr:
    """Second step on the standardized residuals z."""

    def __init__(s, z, kind="dcc", t=False):
        s.z, s.kind, s.t = np.ascontiguousarray(z), kind, t
        s.T, s.n = z.shape
        s.S = z.T @ z / s.T
        m = np.minimum(z, 0)
        s.N = m.T @ m / s.T
        s.names = {"ccc": [], "dcc": ["a", "b"], "deco": ["a", "b"], "adcc": ["a", "b", "g"]}[kind] + (["Degrees of freedom"] if t else [])

    def mats(s, th):
        if s.kind == "ccc":
            D = 1 / np.sqrt(np.diag(s.S))
            return np.broadcast_to(s.S * D[:, None] * D, (s.T, s.n, s.n)).copy()
        a, b = th[:2]
        return _corr(s.z, float(a), float(b), float(th[2]) if s.kind == "adcc" else 0., s.S, s.N, s.kind == "deco")

    def ll(s, th):
        d, q = _qll(s.z, s.mats(th))
        return _tll(d, q, s.n, float(th[-1]) if s.t else None)

    def fit(s):
        k = len(s.names)
        dl = float(linalg.eigh(s.N, s.S, eigvals_only=True)[-1])
        f = lambda th: (lambda v: v if np.isfinite(v) else 1e6)(-float(np.mean(s.ll(th))))
        best = None
        con = [dict(type="ineq", fun=lambda t: .9995 - t[0] - t[1] - (dl * t[2] if s.kind == "adcc" else 0))] if s.kind != "ccc" else []
        bd = ([] if s.kind == "ccc" else [(1e-8, .9995)] * 2 + ([(0., 1.)] if s.kind == "adcc" else [])) + ([(2.05, 200.)] if s.t else [])
        if not k:
            s.b, s.V, s.edge = np.zeros(0), np.zeros((0, 0)), []
        else:
            for x in ((.03, .94), (.05, .8), (.1, .5), (.01, .98)):
                lo = np.array([a[0] for a in bd])
                x0 = ([] if s.kind == "ccc" else list(x) + ([.01] if s.kind == "adcc" else [])) + ([8.] if s.t else [])
                r = optimize.minimize(f, x0, method="SLSQP", bounds=bd, constraints=con, options=dict(maxiter=200, ftol=1e-12))
                if best is None or r.fun < best.fun - 1e-10:
                    best = r
                if s.kind == "ccc":
                    break
            s.b = best.x
            lo, hi = np.array(bd).T
            st = 1e-4 * np.maximum(np.abs(s.b), 1e-2)
            free = np.flatnonzero((s.b - lo > 2 * st) & (hi - s.b > 2 * st))
            s.edge = [s.names[i] for i in range(k) if i not in free]
            s.V = _sand(lambda t: s.ll(t), s.b, st, free)
        s.R = s.mats(s.b)
        s.l = s.ll(s.b)
        return s


def _sand(f, b, st, free):
    """Robust covariance from the scores and the second derivatives."""
    k, m = len(b), len(free)
    V = np.full((k, k), np.nan)
    e = np.diag(st)
    U = np.column_stack([(f(b + e[i]) - f(b - e[i])) / (2 * st[i]) for i in free]) if m else np.zeros((1, 0))
    H = np.zeros((m, m))
    g = lambda t: float(f(t).sum())
    for a in range(m):
        for c in range(a, m):
            i, j = e[free[a]], e[free[c]]
            H[a, c] = H[c, a] = (g(b + i + j) - g(b + i - j) - g(b - i + j) + g(b - i - j)) / (4 * st[free[a]] * st[free[c]])
    try:
        P = np.linalg.inv(-H)
        V[np.ix_(free, free)] = P @ (U.T @ U) @ P
    except np.linalg.LinAlgError:
        pass
    return V


# ================================================================ BEKK
@jit
def _bekk(C, A, B, e, H0):
    T, n = e.shape
    H = np.empty((T, n, n))
    H[0] = H0
    W = C @ C.T
    for t in range(1, T):
        u = A.T @ e[t - 1]
        M = B.T @ H[t - 1] @ B
        for i in range(n):
            for j in range(n):
                H[t, i, j] = W[i, j] + u[i] * u[j] + .5 * (M[i, j] + M[j, i])
    return H


class Bekk:
    """H = CC' + A'ee'A + B'HB. Element (i, j) of A and B: from series i to series j."""

    def __init__(s, e, diag=False, t=False):
        s.e, s.diag, s.t = np.ascontiguousarray(e), diag, t
        s.T, s.n = e.shape
        s.sd = e.std(0)
        n = s.n
        s.il = np.tril_indices(n)
        s.kc, s.ka = n * (n + 1) // 2, n if diag else n * n
        s.k = s.kc + 2 * s.ka + int(t)
        s.names = [f"c{i + 1}{j + 1}" for i, j in zip(*s.il)] + [f"{m}{i + 1}{j + 1}" for m in "ab" for i in range(n) for j in range(n) if i == j or not diag] + (["Degrees of freedom"] if t else [])

    def mats(s, th):
        n = s.n
        C = np.zeros((n, n))
        C[s.il] = th[:s.kc]
        a, b = th[s.kc:s.kc + s.ka], th[s.kc + s.ka:s.kc + 2 * s.ka]
        return C, np.ascontiguousarray(np.diag(a) if s.diag else a.reshape(n, n)), np.ascontiguousarray(np.diag(b) if s.diag else b.reshape(n, n))

    def ll(s, th, e=None):
        e = s.e if e is None else e
        H = _bekk(*s.mats(th), e, e.T @ e / s.T)
        return _tll(*_qll(e, H), s.n, float(th[-1]) if s.t else None)

    def fit(s, cb=None):
        n, z = s.n, np.ascontiguousarray(s.e / s.sd)
        S = z.T @ z / s.T
        f = lambda th: (lambda v: v if np.isfinite(v) else 1e4)(-float(np.mean(s.ll(th, z))))

        def pers(th):
            _, A, B = s.mats(th)
            return float(np.abs(np.linalg.eigvals(np.kron(A, A) + np.kron(B, B))).max())
        best = None
        for q, (a, b) in enumerate(((.25, .95), (.35, .85), (.2, .7))):
            C = np.linalg.cholesky(S * (1 - a * a - b * b))
            I = np.ones(n) if s.diag else np.eye(n).ravel()
            x = np.r_[C[s.il], a * I, b * I, [8.] * s.t]
            pen = lambda th: f(th) + 100 * max(0, pers(th) - .9995) ** 2 + (1e3 * max(0, 2.05 - th[-1]) ** 2 if s.t else 0)
            r = optimize.minimize(pen, x, method="BFGS", options=dict(maxiter=300, gtol=1e-6))
            if best is None or r.fun < best.fun - 1e-9:
                best = r
            if cb:
                cb((q + 1) / 3)
        th = best.x.copy()
        C, A, B = s.mats(th)
        D = s.sd
        for j in range(n):                                    # signs: positive diagonals
            if C[j, j] < 0:
                C[:, j] *= -1
        A, B = A * np.sign(A[0, 0] or 1), B * np.sign(B[0, 0] or 1)
        A, B, C = A / D[:, None] * D, B / D[:, None] * D, C * D[:, None]
        g = (lambda M: np.diag(M)) if s.diag else (lambda M: M.ravel())
        s.b = np.r_[C[s.il], g(A), g(B), th[-1:] if s.t else []]
        i, j = s.il
        sc = np.r_[np.sqrt(D[i] * D[j]) * 1.0, (np.ones(n) if s.diag else np.outer(1 / D, D).ravel()), (np.ones(n) if s.diag else np.outer(1 / D, D).ravel()), [1.] * s.t]
        st = 1e-4 * np.maximum(np.abs(s.b), .02 * sc)
        s.V = _sand(s.ll, s.b, st, np.arange(s.k))
        s.A, s.B, s.C = A, B, C
        s.H = _bekk(C, A, B, s.e, s.e.T @ s.e / s.T)
        s.l = s.ll(s.b)
        s.pe = float(np.abs(np.linalg.eigvals(np.kron(A, A) + np.kron(B, B))).max())
        s.edge = []
        return s


# ================================================================ model
class Model:
    """Everything the page needs: H, R, z, coefficients."""

    def __init__(s, Y, kind="dcc", uni="garch", p=1, q=1, ar=0, dist="norm", names=(), cb=None):
        T, n = Y.shape
        s.kind, s.n, s.T, s.names = kind, n, T, list(names)
        s.t = dist == "std"
        s.g = []
        d1 = "norm"
        for i in range(n):
            s.g.append(G.Garch(Y[:, i], uni, d1, p, q, ar=ar).fit())
            if cb:
                cb(.5 * (i + 1) / n)
        e = np.column_stack([g.e for g in s.g])
        s.e = e
        if kind in ("bekk", "dbekk"):
            s.m = Bekk(e, kind == "dbekk", s.t).fit(lambda a: cb and cb(.5 + .4 * a))
            s.H = s.m.H
            d = np.sqrt(np.einsum("tii->ti", s.H))
            s.R = s.H / d[:, :, None] / d[:, None, :]
            s.k = s.m.k + n * (1 + ar)
            s.ll = float(s.m.l.sum())
            s.z = e / d
        else:
            s.z = np.column_stack([g.z for g in s.g])
            s.m = Corr(s.z, kind, s.t).fit()
            s.R = s.m.R
            d = np.sqrt(np.column_stack([g.h for g in s.g]))
            s.H = s.R * d[:, :, None] * d[:, None, :]
            s.ll = float(s.m.l.sum() - np.log(d).sum())
            s.k = sum(g.k for g in s.g) + len(s.m.b) + n * (n - 1) // 2
        s.sd = np.sqrt(np.einsum("tii->ti", s.H))
        s.b, s.V = s.m.b, s.m.V
        with np.errstate(all="ignore"):
            s.se = np.sqrt(np.diag(s.V)) if len(s.b) else np.zeros(0)
        # residuals free of the correlation
        s.u = np.stack([linalg.solve_triangular(np.linalg.cholesky(h), x, lower=True) for h, x in zip(s.H, e)])

    def ic(s):
        l = -2 * s.ll
        return {"AIC": l + 2 * s.k, "BIC": l + s.k * math.log(s.T), "HQ": l + 2 * s.k * math.log(math.log(s.T))}

    def forecast(s, h):
        """Variances, covariances and correlations of the next h periods."""
        n = s.n
        out = np.empty((h, n, n))
        if s.kind in ("bekk", "dbekk"):
            C, A, B = s.m.C, s.m.A, s.m.B
            e, H = s.e[-1:], s.H[-1]
            H1 = C @ C.T + A.T @ e.T @ e @ A + B.T @ H @ B
            for i in range(h):
                out[i] = H1
                H1 = C @ C.T + A.T @ H1 @ A + B.T @ H1 @ B
            return out
        v = np.column_stack([g.forecast(h, 4000, 1)[1].mean(0) for g in s.g])
        if s.kind == "ccc":
            R = np.repeat(s.R[-1:], h, 0)
        else:
            a, b = s.b[:2]
            g = s.b[2] if s.kind == "adcc" else 0.
            z, S, N = s.z[-1], s.m.S, s.m.N
            Q = S.copy()
            w = (1 - a - b) * S - g * N
            for t in range(1, s.T):
                m = np.minimum(s.z[t - 1], 0)
                Q = w + a * np.outer(s.z[t - 1], s.z[t - 1]) + g * np.outer(m, m) + b * Q
            m = np.minimum(z, 0)
            Q = w + a * np.outer(z, z) + g * np.outer(m, m) + b * Q
            R = np.empty((h, n, n))
            for i in range(h):
                d = np.sqrt(np.diag(Q))
                r = Q / np.outer(d, d)
                if s.kind == "deco":
                    r = np.where(np.eye(n) > 0, 1., (r.sum() - n) / (n * (n - 1)))
                R[i] = r
                Q = w + (a + b) * Q + g * N
        d = np.sqrt(v)
        return R * d[:, :, None] * d[:, None, :]


# ================================================================ tests and uses
def constcorr(z, L=2):
    """Engle and Sheppard (2001): constant correlations against dynamic ones."""
    S = np.corrcoef(z.T)
    w, V = np.linalg.eigh(S)
    u = z @ V @ np.diag(w ** -.5) @ V.T
    T, n = u.shape
    i, j = np.triu_indices(n, 1)
    Y = u[:, i] * u[:, j]
    X = np.column_stack([np.ones((T - L) * len(i))] + [Y[L - k:T - k].ravel(order="F") for k in range(1, L + 1)])
    y = Y[L:].ravel(order="F")
    P = np.linalg.inv(X.T @ X)
    b = P @ X.T @ y
    e = y - X @ b
    s = float(b @ (X.T @ X) @ b) / (e @ e / (len(y) - L - 1))
    return s, special.chdtrc(L + 1, s)


def tse(z):
    """Tse (2000): Lagrange multiplier test of constant correlations, from the scores of a normal likelihood."""
    T, n = z.shape
    R = np.corrcoef(z.T)
    P = np.linalg.inv(R)
    u = z @ P
    i, j = np.triu_indices(n, 1)
    g0 = u[:, i] * u[:, j] - P[i, j]
    zz = np.vstack([np.zeros((1, len(i))), z[:-1, i] * z[:-1, j]])
    g1 = g0 * zz
    S = np.column_stack([g0, g1])
    q = S.sum(0)
    s = float(q @ np.linalg.pinv(S.T @ S) @ q)
    return s, special.chdtrc(len(i), s)


def hosking(u, L):
    """Multivariate portmanteau test."""
    T, n = u.shape
    u = u - u.mean(0)
    P = np.linalg.inv(u.T @ u / T)
    s = 0.
    for k in range(1, L + 1):
        C = u[k:].T @ u[:-k] / T
        s += np.trace(C.T @ P @ C @ P) / (T - k)
    s *= T * T
    return s, special.chdtrc(n * n * L, s)


def hedge(H, i, j):
    """Hedge ratio of i with j and optimal weight of i in the pair (Kroner and Sultan 1993; Kroner and Ng 1998)."""
    b = H[:, i, j] / H[:, j, j]
    w = (H[:, j, j] - H[:, i, j]) / (H[:, i, i] - 2 * H[:, i, j] + H[:, j, j])
    return b, np.clip(w, 0, 1)
