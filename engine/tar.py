"""Threshold regression: one to three thresholds, tests, confidence sets, kinks, instruments, quantiles, threshold autoregressions."""
import math
import numpy as np
from scipy import stats
from .base import ModelError
from .brk import _dp, _ssr
from .lsq import LS
from .nbx import jit, ca

LRCV = lambda level: -2 * math.log(1 - math.sqrt(level))


@jit
def _cum(R):
    n, k = R.shape
    A = np.zeros((n + 1, k, k))
    for t in range(n):
        for i in range(k):
            for j in range(k):
                A[t + 1, i, j] = A[t, i, j] + R[t, i] * R[t, j]
    return A


@jit
def _part(M, kx):
    """What is left of [W, y] after X is taken out within a regime."""
    k = len(M)
    d = np.zeros(kx)
    for i in range(kx):
        d[i] = 1 / np.sqrt(max(M[i, i], 1e-300))
    G = np.zeros((kx, kx))
    B = np.zeros((kx, k - kx))
    for i in range(kx):
        for j in range(kx):
            G[i, j] = M[i, j] * d[i] * d[j]
        G[i, i] += 1e-11
        for j in range(k - kx):
            B[i, j] = M[i, kx + j] * d[i]
    S = np.linalg.solve(G, B)
    return M[kx:, kx:].copy() - B.T @ S


@jit
def _fin(S):
    k = len(S) - 1
    if k == 0:
        return S[0, 0]
    G = S[:k, :k].copy()
    for i in range(k):
        G[i, i] += 1e-11 * max(G[i, i], 1e-300)
    return S[k, k] - S[k, :k] @ np.linalg.solve(G, S[:k, k].copy())


@jit
def _scan(A, kx, cuts, j, cand, h):
    """Moves cut j over the candidates with the others fixed."""
    n, m = len(A) - 1, len(cuts)
    lo = cuts[j - 1] if j else 0
    hi = cuts[j + 1] if j + 1 < m else n
    k = A.shape[1]
    S = np.zeros((k - kx, k - kx))
    a = 0
    for i in range(m + 1):
        b = cuts[i] if i < m else n
        if i != j and i != j + 1:
            S += _part(A[b] - A[a], kx)
        a = b
    out = np.full(len(cand), np.inf)
    for i in range(len(cand)):
        c = cand[i]
        if c - lo >= h and hi - c >= h:
            out[i] = _fin(S + _part(A[c] - A[lo], kx) + _part(A[hi] - A[c], kx))
    return out


@jit
def _best(A, kx, m, cand, h):
    """m thresholds: added one at a time, then each moved until nothing changes."""
    cuts = np.zeros(0, np.int64)
    s = _fin(_part(A[-1], kx))
    for r in range(m):
        bv, bc = np.inf, cuts
        for j in range(r + 1):
            c = np.zeros(r + 1, np.int64)
            c[:j] = cuts[:j]
            c[j + 1:] = cuts[j:]
            c[j] = (c[j - 1] if j else 0) + 1
            v = _scan(A, kx, c, j, cand, h)
            i = np.argmin(v)
            if v[i] < bv:
                c[j] = cand[i]
                bv, bc = v[i], c
        if not np.isfinite(bv):
            return cuts, s
        cuts, s = bc, bv
        for _ in range(10):
            old = s
            for j in range(r + 1):
                v = _scan(A, kx, cuts, j, cand, h)
                i = np.argmin(v)
                if v[i] < s:
                    cuts[j], s = cand[i], v[i]
            if r == 0 or s >= old * (1 - 1e-12):
                break
    return cuts, s


class Threshold:
    """y on X, whose coefficients differ between the regimes of q, and W with common coefficients. Regime 1: q <= first threshold."""

    def __init__(self, y, X, W, q, trim=.15, most=0):
        self.y, self.X, self.W, self.q = (np.asarray(a, float) for a in (y, X, W, q))
        n, self.kx, self.kw = len(y), self.X.shape[1], self.W.shape[1]
        self.n = n
        self.o = np.argsort(self.q, kind="stable")
        self.qs = self.q[self.o]
        self.h = max(int(math.ceil(trim * n)), self.kx + 2)
        c = np.flatnonzero(np.diff(self.qs) > 1e-6 * np.ptp(self.qs)) + 1          # values that differ only by rounding are the same value
        self.cand = c[(c >= self.h) & (n - c >= self.h)]
        if not len(self.cand):
            raise ModelError("The threshold variable has too few different values to split the sample. Use a smaller share of periods in a regime or another variable.")
        self.A = _cum(ca(np.column_stack([self.X, self.W, self.y])[self.o]))
        self.few = self.cand if not most or len(self.cand) <= most else self.cand[np.unique(np.linspace(0, len(self.cand) - 1, most).round().astype(int))]
        self.s0 = float(_fin(_part(self.A[-1], self.kx)))
        self.est = {}

    def search(self, m):
        """Positions of the cuts among the sorted values and the sum of squares."""
        if m not in self.est:
            if self.kw or m == 1 or self.n > 1200:
                c, s = _best(self.A, self.kx, m, self.cand, self.h)
            else:
                if not hasattr(self, "dp"):
                    S = _ssr(ca(self.y[self.o]), ca(self.X[self.o]), self.h)
                    ok = np.zeros(self.n, bool)
                    ok[self.cand - 1] = ok[-1] = True
                    S[:, ~ok] = np.inf
                    self.dp = _dp(S, self.h, 3)
                c, s = self.dp[1][m - 1, :m], self.dp[0][m]
                if not np.isfinite(s):
                    c = c[:0]
            if len(c) < m:
                raise ModelError(f"The sample does not allow {m + 1} regimes. Lower the smallest share of periods in a regime.")
            self.est[m] = np.array(c), float(s)
        return self.est[m]

    def value(self, c):
        """Threshold of a cut: the largest value of the lower regime."""
        return self.qs[np.asarray(c, int) - 1]

    def regime(self, g):
        return np.searchsorted(np.atleast_1d(g), self.q, side="left")

    def design(self, g, Xn, Wn):
        r = self.regime(g)
        m = len(np.atleast_1d(g)) + 1
        return np.column_stack([self.X * (r == i)[:, None] for i in range(m)] + [self.W]), [f"{v} · regime {i + 1}" for i in range(m) for v in Xn] + list(Wn), r

    def fit(self, m, Xn, Wn, vce="hc1"):
        g = self.value(self.search(m)[0]) if m else np.zeros(0)
        Z, nm, r = self.design(g, Xn, Wn)
        return LS(self.y, Z, nm, vce), g, r

    def profile(self, m, j=0, robust=True, level=.95):
        """Likelihood ratio of each value of threshold j with the others at their estimates (Hansen 2000), and its confidence set."""
        c, s = self.search(m)
        v = _scan(self.A, self.kx, np.array(c), j, self.cand, self.h)
        ok = np.isfinite(v)
        lr = self.n * (v[ok] - s) / s
        eta = 1.
        if robust:
            g = self.value(c)
            Z, _, r = self.design(g, [""] * self.kx, [""] * self.kw)
            b = np.linalg.lstsq(Z, self.y, rcond=None)[0]
            e = self.y - Z @ b
            d = b[(j + 1) * self.kx:(j + 2) * self.kx] - b[j * self.kx:(j + 1) * self.kx]
            u = (self.X @ d) ** 2
            z = (self.q - self.q.mean()) / self.q.std()
            P = np.column_stack([np.ones(self.n), z, z * z])
            at = np.array([1, (g[j] - self.q.mean()) / self.q.std(), ((g[j] - self.q.mean()) / self.q.std()) ** 2])
            f = lambda a: at @ np.linalg.lstsq(P, a, rcond=None)[0]
            num, den = f(u * e ** 2), f(u) * s / self.n
            eta = num / den if num > 0 and den > 0 else 1.
        x = self.value(self.cand[ok])
        inn = lr / eta <= LRCV(level)
        return dict(x=x, lr=lr / eta, eta=float(eta), cv=LRCV(level), lo=float(x[inn].min()), hi=float(x[inn].max()), inside=x[inn], joined=bool(np.diff(np.flatnonzero(inn)).max(initial=1) == 1))

    def wide(self, m, Xn, Wn, vce, level=.95, first=.8):
        """Intervals of the coefficients that also count the uncertainty of the threshold: union over an 80% set of the threshold (Hansen 2000)."""
        if m != 1:
            return None
        x = self.profile(1, 0, True, first)["inside"]
        x = x[np.unique(np.linspace(0, len(x) - 1, 40).round().astype(int))]
        lo, hi = np.inf, -np.inf
        for g in x:
            Z, nm, _ = self.design([g], Xn, Wn)
            q = LS(self.y, Z, nm, vce)
            c = stats.t.ppf(.5 + level / 2, q.df)
            lo, hi = np.minimum(lo, q.b - c * q.se), np.maximum(hi, q.b + c * q.se)
        return lo, hi

    def suptest(self, B=999, robust=True, seed=1):
        """Hansen (1996): no threshold. Sup, average and exponential LM statistics; the distribution is simulated with the regressors held fixed."""
        Z = np.column_stack([self.X, self.W])
        Q = np.linalg.qr(Z)[0]
        e = self.y - Q @ (Q.T @ self.y)
        rng = np.random.default_rng(seed)
        eta = rng.standard_normal((self.n, B))
        s2 = e @ e / (self.n - Q.shape[1])
        J, T = np.empty((len(self.few), B)), np.empty(len(self.few))
        for i, c in enumerate(self.few):
            D = np.zeros_like(self.X)
            D[self.o[:c]] = self.X[self.o[:c]]
            D = D - Q @ (Q.T @ D)
            U = D * e[:, None]
            V = U.T @ U if robust else s2 * D.T @ D
            w, H = np.linalg.eigh(V)
            k = w > 1e-10 * w.max()
            L = (H[:, k] / np.sqrt(w[k])).T @ (U if robust else D).T
            T[i] = np.sum((L @ (np.ones(self.n) if robust else e)) ** 2)
            J[i] = np.sum((L @ (eta if robust else eta * math.sqrt(s2))) ** 2, 0)
        f = lambda A: (A.max(0), A.mean(0), np.log(np.exp((A - A.max(0)) / 2).mean(0)) + A.max(0) / 2)
        out = [(n, float(a), float((np.sum(d >= a) + 1) / (B + 1)), float(np.quantile(d, .95))) for n, a, d in zip(("Largest (sup LM)", "Average (ave LM)", "Exponential (exp LM)"), f(T), f(J))]
        return out, self.value(self.few), T, f(J)[0]


# ================================================================ number of regimes
@jit
def _bootf(f, e, X, W, o, few, h, m0, m1, B, seed, wild):
    """F statistics of m0 against m1 thresholds under the model with m0, regressors held fixed."""
    np.random.seed(seed)
    n, kx = X.shape
    out = np.empty(B)
    R = np.empty((n, kx + W.shape[1] + 1))
    for b in range(B):
        for t in range(n):
            u = e[t] * (1. if np.random.random() < .5 else -1.) if wild else e[np.random.randint(0, n)]
            R[t, -1] = f[t] + u
        R[:, :kx] = X
        R[:, kx:-1] = W
        A = _cum(R[o])
        s0 = _best(A, kx, m0, few, h)[1] if m0 else _fin(_part(A[-1], kx))
        s1 = _best(A, kx, m1, few, h)[1]
        out[b] = n * (s0 - s1) / s1
    return out


@jit
def _boots(b, g, e, y0, n, p, d, con, h, m0, m1, B, seed, wild, most):
    """The same for a threshold autoregression: samples are built recursively. b: regimes x (constant, lags)."""
    np.random.seed(seed)
    out = np.empty(B)
    L = max(p, d)
    for r in range(B):
        y = np.empty(n + L)
        y[:L] = y0
        for t in range(L, n + L):
            i = 0
            while i < len(g) and y[t - d] > g[i]:
                i += 1
            v = b[i, 0]
            for j in range(p):
                v += b[i, 1 + j] * y[t - 1 - j]
            u = e[t - L] * (1. if np.random.random() < .5 else -1.) if wild else e[np.random.randint(0, n)]
            y[t] = v + u
            if abs(y[t]) > 1e12:
                y[t] = y[t - 1]
        R = np.empty((n, con + p + 1))
        for t in range(n):
            if con:
                R[t, 0] = 1
            for j in range(p):
                R[t, con + j] = y[t + L - 1 - j]
            R[t, -1] = y[t + L]
        q = y[L - d:L - d + n]
        o = np.argsort(q)
        A = _cum(R[o])
        step = max(1, (n - 2 * h) // most)
        few = np.arange(h, n - h + 1, step)
        s0 = _best(A, con + p, m0, few, h)[1] if m0 else _fin(_part(A[-1], con + p))
        s1 = _best(A, con + p, m1, few, h)[1]
        out[r] = n * (s0 - s1) / s1
    return out


def regimes(T, M=2, B=199, wild=True, seed=1, self_=None, cb=None):
    """Tests of m0 against m1 thresholds (Hansen 1999). self_: dict(p, d, con, y0) for a threshold autoregression."""
    few = T.cand if len(T.cand) <= 60 else T.cand[np.unique(np.linspace(0, len(T.cand) - 1, 60).round().astype(int))]
    s = {0: T.s0}
    for m in range(1, M + 1):
        try:
            s[m] = T.search(m)[1]
        except ModelError:
            break
    out = []
    pairs = [(0, m) for m in s if m] + [(m, m + 1) for m in s if m and m + 1 in s]
    for i, (a, b) in enumerate(pairs):
        F = T.n * (s[a] - s[b]) / s[b]
        g = T.value(T.search(a)[0]) if a else np.zeros(0)
        Z, _, r = T.design(g, [""] * T.kx, [""] * T.kw)
        c = np.linalg.lstsq(Z, T.y, rcond=None)[0]
        e = T.y - Z @ c
        e = (e - e.mean()) * math.sqrt(T.n / (T.n - Z.shape[1]))
        if self_:
            C = np.zeros((a + 1, 1 + self_["p"]))
            C[:, 1 - self_["con"]:] = c.reshape(a + 1, -1)
            d = _boots(C, np.asarray(g, float), e, np.asarray(self_["y0"], float), T.n, self_["p"], self_["d"], self_["con"], T.h, a, b, B, seed, wild, 60)
        else:
            d = _bootf(Z @ c, e, ca(T.X), ca(T.W), T.o, few, T.h, a, b, B, seed, wild)
        out.append(dict(a=a, b=b, F=F, p=float((np.sum(d >= F) + 1) / (B + 1)), cv=[float(v) for v in np.quantile(d, [.9, .95, .99])], draws=d))
        if cb:
            cb((i + 1) / len(pairs))
    return out


def tsay(y, X, q, m0=None):
    """Tsay (1989, 1998): predictive residuals of the regression arranged by q, regressed on X."""
    o = np.argsort(q, kind="stable")
    y, X = y[o], X[o]
    n, k = X.shape
    m = m0 or max(int(n / 10) + k, k + 3)
    P = np.linalg.pinv(X[:m].T @ X[:m])
    b = P @ (X[:m].T @ y[:m])
    e = np.empty(n - m)
    for t in range(m, n):
        x = X[t]
        f = 1 + x @ P @ x
        v = y[t] - x @ b
        e[t - m] = v / math.sqrt(f)
        g = P @ x / f
        b = b + g * v
        P = P - np.outer(g, x @ P)
    Z = X[m:]
    u = e - Z @ np.linalg.lstsq(Z, e, rcond=None)[0]
    N = n - m
    F = (e @ e - u @ u) / k / (u @ u / (N - k))
    return float(F), float(stats.f.sf(F, k, N - k)), e


# ================================================================ kink
def kink(y, x, W, trim=.1, B=499, level=.95, robust=True, seed=1, gmax=400):
    """Hansen (2017): continuous regression whose slope in x changes at an unknown point."""
    n = len(y)
    v = np.unique(x)
    lo, hi = np.quantile(x, [trim, 1 - trim])
    g = v[(v >= lo) & (v <= hi)]
    if len(g) > gmax:
        g = np.linspace(lo, hi, gmax)
    if len(g) < 5:
        raise ModelError("The variable of the kink has too few different values.")
    D = lambda c: np.column_stack([np.minimum(x - c, 0), np.maximum(x - c, 0), W])
    Q = [np.linalg.qr(D(c))[0] for c in g]
    Q0 = np.linalg.qr(np.column_stack([x, W]))[0]
    ss = lambda Y: np.array([np.sum(Y ** 2, 0) - np.sum((q.T @ Y) ** 2, 0) for q in Q])
    S = ss(y[:, None])[:, 0]
    i = int(np.argmin(S))
    c = float(g[i])
    Z = D(c)
    b = np.linalg.lstsq(Z, y, rcond=None)[0]
    e = y - Z @ b
    e0 = y - Q0 @ (Q0.T @ y)
    H = np.column_stack([Z, -b[0] * (x < c) - b[1] * (x > c)])
    G = np.linalg.pinv(H.T @ H)
    s2 = e @ e / (n - H.shape[1])
    V = G @ ((H * (e ** 2)[:, None]).T @ H) @ G * n / (n - H.shape[1]) if robust else G * s2
    F = n * (e0 @ e0 - S[i]) / S[i]
    rng = np.random.default_rng(seed)
    u = rng.standard_normal((n, B))
    Y = e0[:, None] * u                                      # null: linear
    r = np.sum(Y ** 2, 0) - np.sum((Q0.T @ Y) ** 2, 0)
    f = ss(Y).min(0)
    d = n * (r - f) / f
    Y = (Z @ b)[:, None] + e[:, None] * u                    # for the interval of the kink: value at the estimate
    A = ss(Y)
    k = n * (A[i] - A.min(0)) / A.min(0)
    cv = float(np.quantile(k, level))
    lr = n * (S - S[i]) / S[i]
    inn = g[lr <= cv]
    return dict(c=c, b=b, e=e, V=V, se=np.sqrt(np.diag(V)), g=g, lr=lr, cv=cv, chi=float(stats.chi2.ppf(level, 1)), lo=float(inn.min()), hi=float(inn.max()), F=float(F), p=float((np.sum(d >= F) + 1) / (B + 1)), draws=d, ssr=float(S[i]), Z=Z, df=n - H.shape[1], r2=1 - S[i] / np.sum((y - y.mean()) ** 2))


# ================================================================ instruments
def _tsls(y, X, Z, two=True):
    """Two-stage least squares, then efficient moments."""
    W = np.linalg.pinv(Z.T @ Z)
    A = X.T @ Z @ W
    b = np.linalg.solve(A @ Z.T @ X, A @ Z.T @ y)
    if two:
        u = Z * (y - X @ b)[:, None]
        W = np.linalg.pinv(u.T @ u)
        A = X.T @ Z @ W
        b = np.linalg.solve(A @ Z.T @ X, A @ Z.T @ y)
    e = y - X @ b
    u = Z * e[:, None]
    O = np.linalg.pinv(u.T @ u)
    M = np.linalg.pinv(X.T @ Z @ O @ Z.T @ X)
    g = Z.T @ e
    return b, M, e, float(g @ O @ g), Z.shape[1] - X.shape[1]


def ivthreshold(y, X, E, Z, q, trim=.15, endo=False, split=False, level=.95):
    """Caner and Hansen (2004): endogenous regressors E with instruments Z; X exogenous. endo: the threshold variable is endogenous too (Kourtellos, Stengos and Tan 2016). split: the first stage also has a threshold."""
    n = len(y)
    I = np.column_stack([X, Z])
    if np.linalg.matrix_rank(I) < I.shape[1]:
        raise ModelError("The instruments repeat each other or the exogenous regressors.")
    if split:
        c = Threshold(E[:, 0], I, np.zeros((n, 0)), q, trim)
        lo = q <= c.value(c.search(1)[0])[0]
        Eh = np.empty_like(E)
        for a in (lo, ~lo):
            Eh[a] = I[a] @ np.linalg.lstsq(I[a], E[a], rcond=None)[0]
    else:
        Eh = I @ np.linalg.lstsq(I, E, rcond=None)[0]
    Xh, Xa = np.column_stack([X, Eh]), np.column_stack([X, E])
    T = Threshold(y, Xh, np.zeros((n, 0)), q, trim)
    if endo:                                                 # bias terms of a selection model
        pq = I @ np.linalg.lstsq(I, q, rcond=None)[0]
        v = q - pq
        s = v.std()
        S = []
        for c in T.cand:
            g = T.value(c)
            lo = q <= g
            z = (g - pq) / s
            l = np.where(lo, -np.exp(stats.norm.logpdf(z) - stats.norm.logcdf(z)), np.exp(stats.norm.logpdf(z) - stats.norm.logsf(z)))
            D = np.column_stack([Xh * lo[:, None], Xh * ~lo[:, None], l])
            r = y - D @ np.linalg.lstsq(D, y, rcond=None)[0]
            S.append(r @ r)
        S = np.array(S)
        i = int(np.argmin(S))
        g = float(T.value(T.cand[i]))
        lr = n * (S - S[i]) / S[i]
        x = T.value(T.cand)
        inn = x[lr <= LRCV(level)]
        prof = dict(x=x, lr=lr, eta=1., cv=LRCV(level), lo=float(inn.min()), hi=float(inn.max()))
        z = (g - pq) / s
        lam = np.where(q <= g, -np.exp(stats.norm.logpdf(z) - stats.norm.logcdf(z)), np.exp(stats.norm.logpdf(z) - stats.norm.logsf(z)))
    else:
        g = float(T.value(T.search(1)[0])[0])
        prof = T.profile(1, 0, True, level)
        lam = None
    lo = q <= g
    out = []
    for a in (lo, ~lo):
        A, B = (Xa[a], I[a]) if lam is None else (np.column_stack([Xa[a], lam[a]]), np.column_stack([I[a], lam[a]]))
        if A.shape[0] < A.shape[1] + 3:
            raise ModelError("A regime has too few periods for the instruments. Use a larger smallest regime.")
        out.append(_tsls(y[a], A, B))
    k = Xa.shape[1]
    d = out[0][0][:k] - out[1][0][:k]
    w = float(d @ np.linalg.pinv(out[0][1][:k, :k] + out[1][1][:k, :k]) @ d)
    f = []
    for j in range(E.shape[1]):
        r0 = E[:, j] - X @ np.linalg.lstsq(X, E[:, j], rcond=None)[0] if X.shape[1] else E[:, j]
        r1 = E[:, j] - I @ np.linalg.lstsq(I, E[:, j], rcond=None)[0]
        f.append((r0 @ r0 - r1 @ r1) / Z.shape[1] / (r1 @ r1 / (n - I.shape[1])))
    return dict(g=g, prof=prof, fits=out, T=T, wald=(w, k, float(stats.chi2.sf(w, k))), first=f, lam=lam is not None, lo=lo)


# ================================================================ simulation of autoregressive models with regimes
@jit
def simulate(b, g, e, start, H, S, d, seed, shock, kind, gam, sc):
    """Paths of a threshold (kind 0), logistic (1), two-threshold logistic (2) or exponential (3) autoregression. b: regimes x (constant, lags). shock added in the first period."""
    np.random.seed(seed)
    p, L = b.shape[1] - 1, len(start)
    out = np.empty((S, H))
    for s in range(S):
        y = np.empty(L + H)
        y[:L] = start
        for t in range(L, L + H):
            q = y[t - d]
            i, w = 0, 0.
            if kind == 0:
                while i < len(g) and q > g[i]:
                    i += 1
            elif kind == 1:
                w = 1 / (1 + np.exp(-gam * (q - g[0]) / sc))
            elif kind == 2:
                w = 1 / (1 + np.exp(-gam * (q - g[0]) * (q - g[1]) / sc ** 2))
            else:
                w = 1 - np.exp(-gam * (q - g[0]) ** 2 / sc ** 2)
            v = 0.
            for j in range(p + 1):
                x = 1. if j == 0 else y[t - j]
                v += x * (b[i, j] if kind == 0 else b[0, j] + w * b[1, j])
            y[t] = v + e[np.random.randint(0, len(e))] + (shock if t == L else 0.)
            if abs(y[t]) > 1e10:
                y[t] = 1e10 * np.sign(y[t])
        out[s] = y[L:]
    return out


def girf(b, g, e, Y, reg, d, H, shocks, S=200, kind=0, gam=1., sc=1., most=60, seed=1):
    """Generalised responses (Koop, Pesaran and Potter 1996): mean over the histories of each regime. Y: histories (oldest first)."""
    out = {}
    rng = np.random.default_rng(seed)
    for r in np.unique(reg):
        ix = np.flatnonzero(reg == r)
        ix = rng.choice(ix, min(most, len(ix)), replace=False)
        base = [simulate(b, g, e, Y[i], H, S, d, int(i) + 1, 0., kind, gam, sc).mean(0) for i in ix]
        for s in shocks:
            q = [simulate(b, g, e, Y[i], H, S, d, int(i) + 1, float(s), kind, gam, sc).mean(0) - a for i, a in zip(ix, base)]
            out[int(r), float(s)] = np.array(q)
    return out


# ================================================================ threshold in a quantile
def qthreshold(y, X, q, taus, trim=.15, B=499, seed=1, most=100):
    """A threshold at each quantile: least absolute loss over the candidates, and a score test of no threshold whose null distribution depends only on the regressors."""
    from . import qr
    T = Threshold(y, X, np.zeros((len(y), 0)), q, trim, most)
    n, k = X.shape
    out = []
    X = ca(X)
    w1 = np.ones(n)
    rng = np.random.default_rng(seed)
    U = rng.random((n, B))
    for tau in taus:
        Q = []
        for c in T.few:
            v = 0.
            for ix in (T.o[:c], T.o[c:]):
                b = qr.wrq(ca(X[ix]), ca(y[ix]), tau, w1[:len(ix)])
                u = y[ix] - X[ix] @ b
                v += np.sum(u * (tau - (u < 0)))
            Q.append(v)
        i = int(np.argmin(Q))
        g = float(T.value(T.few[i]))
        # score process
        b = qr.wrq(X, ca(y), tau, w1)
        h = qr.bw(tau, n)
        bb = [qr.wrq(X, ca(y), float(np.clip(tau + s * h, .01, .99)), w1) for s in (-1, 1)]
        f = np.maximum(2 * h / np.maximum(X @ (bb[1] - bb[0]), 1e-8), 0)
        f = np.minimum(f, np.quantile(f, .95))
        r = y - X @ b
        psi = tau - (r < 1e-9 * np.std(y)).astype(float)
        P = tau - (U < tau)
        Hi = np.linalg.pinv((X * f[:, None]).T @ X)
        t0, dr = 0., np.zeros(B)
        for c in T.few:
            D = np.zeros_like(X)
            D[T.o[:c]] = X[T.o[:c]]
            D = D - X @ (Hi @ ((X * f[:, None]).T @ D))
            V = np.linalg.pinv(tau * (1 - tau) * D.T @ D)
            a = D.T @ psi
            t0 = max(t0, float(a @ V @ a))
            A = D.T @ P
            dr = np.maximum(dr, np.einsum("ib,ij,jb->b", A, V, A))
        out.append(dict(tau=tau, g=g, x=T.value(T.few), loss=np.array(Q), stat=t0, p=float((np.sum(dr >= t0) + 1) / (B + 1)), lo=q <= g))
    return out
