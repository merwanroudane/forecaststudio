"""Fully modified VAR: systems that mix I(0) and I(1) series (Phillips 1995), and I(2) series as well (Chang 2000), with cointegration of any kind, without testing for it first."""
import numpy as np
from scipy import stats
from . import caus as K, vsys as V
from .base import ModelError
from .nbx import ca

DET = {"first": "First value", "mean": "Mean", "trend": "Mean and trend", "none": "Nothing"}


def mean(Y, det, H=0):
    """Deterministic part of the levels, with H more periods."""
    T, k = Y.shape
    t = np.arange(T + H) / T
    if det == "none":
        return np.zeros((T + H, k))
    if det == "first":
        return np.tile(Y[0], (T + H, 1))
    X = np.column_stack([np.ones(T + H), t] if det == "trend" else [np.ones(T + H)])
    return X @ np.linalg.lstsq(X[:T], Y, rcond=None)[0]


def levels(F, n, p):
    """A_1 .. A_p of the VAR in levels from the coefficients on (second differences, first difference, level)."""
    A = np.zeros((p, n, n))
    nz = F.shape[1] - 2 * n
    P1, P2 = F[:, nz:nz + n], F[:, nz + n:]
    A[0] += P1 + P2
    A[1] -= P1
    for j in range(nz // n):
        G = F[:, j * n:(j + 1) * n]
        A[j] += G
        A[j + 1] -= 2 * G
        A[j + 2] += G
    return A


class FM(V.Sys):
    free = True

    def __init__(self, Y, p, kern="bartlett", bw=None, det="first", ols=False, ver="chang"):
        if p < 2:
            raise ModelError("This method needs at least two lags.")
        self.Z, self.p, self.kern, self.det, self.ols, self.ver = Y, p, kern, det, ols, ver
        self.T, self.k = Y.shape
        self.m = mean(Y, det)
        self.r = r = K.rbfm(Y - self.m, p, kern, bw, False, ver=ver)
        self.bw, self.X, self.Y, self.G, self.nz = r["bw"], r["X"], Y[p:], r["G"], r["nz"]
        self.B = r["ols"] if ols else r["F"]
        self.S = self.Sml = r["S"]
        self.n, self.q = self.X.shape
        self.df = self.n - self.q
        self.A = levels(self.B, self.k, p)
        self.E = r["Y"] - self.X @ self.B.T
        self.F = self.fixed(self.m)

    def fixed(self, m):
        return m[self.p:] - sum(m[self.p - j - 1:len(m) - j - 1] @ self.A[j].T for j in range(self.p))

    def ahead(self, H):
        return self.fixed(mean(self.Z, self.det, H))[-H:]

    def se(self):
        return np.sqrt(np.outer(np.diag(self.S), np.diag(self.G)))

    def simulate(self, E):
        return V._sim(self.Z[:self.p], self.F, ca(self.A), E)

    def refit(self, Y):
        if not np.isfinite(Y).all() or np.abs(Y).max() > 1e12:
            raise np.linalg.LinAlgError
        r = K.rbfm(Y - mean(Y, self.det), self.p, self.kern, self.bw, False, False, self.ver)
        return levels(r["ols"] if self.ols else r["F"], self.k, self.p), r["S"], r["E"], None

    def roots(self):
        return np.linalg.eigvals(V._comp(self.A))

    def cols(self, v):
        return [j * self.k + i for j in range(self.p) for i in v]

    def wald(self, eqs, cols, ols=False, lib=False):
        """Coefficients of the columns cols in the equations eqs are zero; chi-squared is an upper bound, so the test is conservative.
        lib: with the conditional long-run variance the test rejects too often at most (Phillips 1995, remark 6.2)."""
        B = self.r["ols"] if ols else self.r["F"]
        b = np.concatenate([B[e, cols] for e in eqs])
        S = self.r["S2"] if lib else self.S
        W = np.kron(S[np.ix_(eqs, eqs)], self.G[np.ix_(cols, cols)])
        w = float(b @ np.linalg.pinv(W) @ b)
        return w, len(b), float(stats.chi2.sf(w, len(b)))


def holdout(Y, p, kern, bw, det, H, hs=(1, 4, 8), ver="chang"):
    """Forecasts of the last H periods, estimated again every time: fully modified, least squares, last value."""
    T = len(Y)
    out = {h: ([], [], []) for h in hs}
    for t in range(T - H, T):
        try:
            Ms = [FM(Y[:t], p, kern, bw, det, o, ver) for o in (False, True)]
        except (ModelError, np.linalg.LinAlgError):
            return None
        mx = min(max(hs), T - t)
        f = [V.forecast(M, mx, M.ahead(mx))[0] for M in Ms]
        for h in hs:
            if h <= mx:
                for j in (0, 1):
                    out[h][j].append(Y[t + h - 1] - f[j][h - 1])
                out[h][2].append(Y[t + h - 1] - Y[t - 1])
    return {h: tuple(np.array(a) for a in v) for h, v in out.items() if v[0]}


# ================================================================ small samples: the experiment of Chang (2000, section 5)
CASES = {"a": ("Both series I(2), no causality", 1., 0.), "b": ("First series I(1), second I(2), no causality", .5, 0.), "c": ("The second series causes the first", -.3, -.15)}


def montecarlo(case, T, reps, kern="bartlett", seed=1, p=2, cb=None, ver="chang"):
    """Estimates of the first-difference coefficients and rejections of 'the second series does not cause the first'."""
    r1, r2 = CASES[case][1:]
    rng = np.random.default_rng(seed)
    L = np.linalg.cholesky(np.array([[1, .5], [.5, 1.5]]))
    true = np.array([r1, -r2, 0., 1.])
    est, W = np.empty((reps, 2, 4)), np.empty((reps, 2))
    A = levels(np.array([[r1, -r2, 1 + r2, 0], [0, 1, 0, 1.]]), 2, 2)
    for i in range(reps):
        Y = V._sim(np.zeros((2, 2)), np.zeros((T + 50, 2)), ca(A), rng.standard_normal((T + 50, 2)) @ L.T)[52:]
        r = K.rbfm(Y, p, kern, ver=ver)
        nz = r["nz"]
        for j, B in enumerate((r["ols"], r["F"])):
            est[i, j] = B[:, nz:nz + 2].ravel()
        q = r["tab"][0]
        W[i] = q["ols"], q["stat"]
        if cb and i % 20 == 0:
            cb(i / reps)
    return est - true, W, p
