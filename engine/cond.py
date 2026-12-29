"""Conditional forecasts with a vector autoregression: exact and soft conditions, chosen shocks, plausibility.

Waggoner and Zha (1999); Andersson, Palmqvist and Waggoner (2010); Leeper and Zha (2003); Antolín-Díaz, Petrella and Rubio-Ramírez (2021).

Developed by Dr Merwan Roudane (merwanroudane920@gmail.com, https://github.com/merwanroudane).
"""
import numpy as np
from scipy import stats
from .base import ModelError


def prior(Y, p, s, lam, rw, trend=False):
    """Dummy observations of the Minnesota prior. lam: tightness, 0 for none."""
    m = Y.shape[1]
    sg = []
    for i in range(m):
        z = Y[:, i]
        X = np.column_stack([np.ones(len(z) - 1), z[:-1]])
        sg.append(np.std(z[1:] - X @ np.linalg.lstsq(X, z[1:], rcond=None)[0]))
    sg = np.maximum(np.array(sg), 1e-9)
    if not lam:
        return np.zeros((0, m)), np.zeros((0, m * p)), sg
    yd, xd = [], []
    for l in range(1, p + 1):
        for i in range(m):
            r, x = np.zeros(m), np.zeros(m * p)
            x[(l - 1) * m + i] = sg[i] * l / lam
            if l == 1:
                r[i] = rw[i] * sg[i] / lam
            yd.append(r), xd.append(x)
    return np.array(yd), np.array(xd), sg


def det(t, s, seas, trend):
    c = [np.ones(len(t))]
    if trend:
        c.append(t / 100.)
    if seas and s > 1:
        c += [(t % s == j) - 1 / s for j in range(s - 1)]
    return np.column_stack(c)


class Var:
    def __init__(self, Y, p, s=1, seas=False, lam=.2, trend=False):
        n, m = Y.shape
        if n - p < 2 * m + 10:
            raise ModelError("Too few periods for a system of this size. Choose fewer series or lags.")
        rw = np.array([1. if _ar(Y[:, i]) > .9 else 0. for i in range(m)])
        self.Y, self.p, self.s, self.seas, self.trend, self.n, self.m, self.rw = Y, p, s, seas, trend, n, m, rw
        yd, xd, sg = prior(Y, p, s, lam, rw)
        t = np.arange(p, n)
        D = det(t, s, seas, trend)
        X = np.hstack([np.hstack([Y[t - l] for l in range(1, p + 1)]), D])
        Xs = np.vstack([X, np.hstack([xd, np.zeros((len(xd), D.shape[1]))])])
        Ys = np.vstack([Y[p:], yd, np.diag(sg)]) if lam else Y[p:]
        if lam:
            Xs = np.vstack([Xs, np.zeros((m, Xs.shape[1]))])
        self.XX = np.linalg.pinv(Xs.T @ Xs, hermitian=True)
        self.B = self.XX @ Xs.T @ Ys
        U = Ys - Xs @ self.B
        self.df = max(len(Ys) - Xs.shape[1], m + 2)
        self.S = U.T @ U
        self.V = self.S / self.df
        self.U = Y[p:] - X @ self.B
        self.k = X.shape[1]

    def draw(self, g):
        W = stats.invwishart.rvs(self.df, self.S, random_state=g)
        W = np.atleast_2d(W)
        A = np.linalg.cholesky(self.XX + 1e-12 * np.trace(self.XX) * np.eye(len(self.XX)))
        return self.B + A @ g.standard_normal(self.B.shape) @ np.linalg.cholesky(W).T, W

    def stable(self, B):
        m, p = self.m, self.p
        C = np.zeros((m * p, m * p))
        C[:m] = B[:m * p].T
        C[m:, :-m] = np.eye(m * (p - 1))
        return np.abs(np.linalg.eigvals(C)).max()

    def path(self, B, H, Y=None, n=None):
        """Forecast without shocks, H x m."""
        Y = self.Y if Y is None else Y
        Z = [r for r in Y[-self.p:]]
        D = det(np.arange(len(Y) if n is None else n, (len(Y) if n is None else n) + H), self.s, self.seas, self.trend)
        for h in range(H):
            Z.append(np.concatenate([np.concatenate([Z[-l] for l in range(1, self.p + 1)]), D[h]]) @ B)
        return np.array(Z[self.p:])

    def load(self, B, V, H):
        """R: stacked effect of the orthogonal shocks (Cholesky) on the H x m path; row h*m+i, column q*m+j."""
        m, p = self.m, self.p
        P = np.linalg.cholesky(V)
        Ps = [np.eye(m)]
        for h in range(1, H):
            Ps.append(sum(B[(l - 1) * m:l * m].T @ Ps[h - l] for l in range(1, min(h, p) + 1)))
        R = np.zeros((H * m, H * m))
        for h in range(H):
            for q in range(h + 1):
                R[h * m:(h + 1) * m, q * m:(q + 1) * m] = Ps[h - q] @ P
        return R


def _ar(z):
    a, b = z[:-1] - z[:-1].mean(), z[1:] - z[1:].mean()
    return a @ b / max(a @ a, 1e-300)


def solve(y0, R, C, soft=None, use=None):
    """y0: H x m without shocks. C: H x m with the wanted values, nan where free. soft: standard deviation of each condition (0: exact).
    use: columns of shocks that may move (None: all). Returns mean, covariance of the path, shocks, statistic."""
    c = np.flatnonzero(np.isfinite(C.ravel()))
    n = R.shape[1]
    if not len(c):
        return y0, R @ R.T, np.zeros(n), 0., 0
    u = np.arange(n) if use is None else use
    D = R[np.ix_(c, u)]
    d = C.ravel()[c] - y0.ravel()[c]
    DD = D @ D.T
    if np.linalg.matrix_rank(DD, tol=1e-10 * max(np.trace(DD), 1e-300)) < len(c):
        raise ModelError("These conditions cannot be met by the chosen shocks. Free some values or allow more shocks.")
    o = R[c]
    rest = np.setdiff1d(np.arange(n), u)
    K = np.linalg.solve(DD, D).T
    e = np.zeros(n)
    e[u] = K @ d
    W = np.eye(n)
    Om = np.zeros((len(c), len(c))) if soft is None else np.diag(soft.ravel()[c] ** 2)
    # chosen shocks absorb the other shocks, so that the conditions hold whatever these are
    M = np.zeros((n, n))
    M[np.ix_(rest, rest)] = np.eye(len(rest))
    G = np.zeros((n, len(c)))
    G[u] = K
    F = np.eye(n) - G @ o                                                      # shocks after the conditions remove their part
    A = F @ W @ F.T + G @ Om @ G.T
    mean = y0 + (R @ e).reshape(y0.shape)
    return mean, R @ A @ R.T, e, float(e @ e), len(c)
