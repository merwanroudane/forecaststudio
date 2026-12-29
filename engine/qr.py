"""Quantile regression: estimates, five kinds of standard errors, tests across quantiles, quantile autoregression, quantile correlations.

References: Koenker and Bassett (1978), Koenker and Machado (1999), Newey and Powell (1987), Chernozhukov and Fernandez-Val (2005),
Koenker and Xiao (2006), Li, Li and Tsai (2015).
"""
import numpy as np
from scipy import stats
from .base import ModelError
from .nbx import jit, ca
from .qreg import rq
from .urnl import _hs

SE = {"nid": "Robust to different densities (Hendricks-Koenker)", "iid": "Identical errors", "ker": "Kernel (Powell)", "hac": "Robust to serial correlation (HAC)",
      "pairs": "Bootstrap of pairs", "block": "Block bootstrap", "wild": "Wild bootstrap"}


@jit
def wrq(X, y, tau, w):
    """Weighted quantile regression; rows with a negligible weight are left out and columns are rescaled."""
    n, k = X.shape
    c = 1e-9 * w.max()
    m = 0
    for i in range(n):
        m += w[i] > c
    A, b, s = np.empty((m, k)), np.empty(m), np.zeros(k)
    j = 0
    for i in range(n):
        if w[i] > c:
            b[j] = y[i] * w[i]
            for l in range(k):
                A[j, l] = X[i, l] * w[i]
                s[l] = max(s[l], abs(A[j, l]))
            j += 1
    for l in range(k):
        if s[l] == 0:
            s[l] = 1.0
        for i in range(m):
            A[i, l] /= s[l]
    z = np.abs(b).max()
    if m <= k or z == 0:
        return np.full(k, np.nan)
    return rq(A, b / z, tau) * z / s


@jit
def vertex(X, y, tau, b):
    """The exact solution next to an interior-point one: it passes through as many observations as there are coefficients."""
    n, k = X.shape
    u = y - X @ b
    o = np.argsort(np.abs(u))
    A, Q, v, m = np.empty((k, k)), np.zeros((k, k)), np.empty(k), 0
    s = np.empty(k)
    for l in range(k):
        s[l] = max(np.abs(X[:, l]).max(), 1e-300)
    for i in o[:min(n, k + 20)]:
        r = X[i] / s
        g = np.sqrt((r * r).sum())
        for l in range(m):
            r = r - (r * Q[l]).sum() * Q[l]
        h = np.sqrt((r * r).sum())
        if h > 1e-6 * g:
            Q[m], A[m], v[m] = r / h, X[i] / s, y[i]
            m += 1
            if m == k:
                break
    if m < k:
        return b
    c = np.linalg.solve(A, v) / s
    e = y - X @ c
    f = lambda z: (z * (tau - (z < 0))).sum()
    return c if f(e) <= f(u) * (1 + 1e-10) else b


@jit
def rqs(X, y, taus):
    B, w = np.empty((len(taus), X.shape[1])), np.ones(len(y))
    for i in range(len(taus)):
        B[i] = vertex(X, y, taus[i], wrq(X, y, taus[i], w))
    return B


@jit
def redraw(n, L):
    """Rows of a bootstrap sample: single rows (L = 1) or blocks of L neighbours."""
    ix = np.empty(n, np.int64)
    i = 0
    while i < n:
        s = np.random.randint(0, n - L + 1)
        for j in range(L):
            if i < n:
                ix[i] = s + j
                i += 1
    return ix


@jit
def boots(X, y, w, taus, B, seed, L):
    np.random.seed(seed)
    n, k = X.shape
    D = np.empty((B, len(taus), k))
    for b in range(B):
        ix = redraw(n, L)
        A, v, u = X[ix], y[ix], w[ix]
        for i in range(len(taus)):
            D[b, i] = wrq(A, v, taus[i], u)
    return D


@jit
def bootwild(X, y, taus, C, B, seed):
    """Feng, He and Hu (2011)."""
    np.random.seed(seed)
    n, k = X.shape
    D, w = np.empty((B, len(taus), k)), np.ones(n)
    for i in range(len(taus)):
        t, f = taus[i], X @ C[i]
        u = np.abs(y - f)
        for b in range(B):
            v = np.empty(n)
            for j in range(n):
                v[j] = f[j] + u[j] * (2 * (1 - t) if np.random.random() < 1 - t else -2 * t)
            D[b, i] = wrq(X, v, t, w)
    return D


def below(u):
    """u < 0, where the observations on the line count as zero."""
    return u < -1e-9 * np.abs(u).max(0)


def bw(tau, n, hs=True):
    h = _hs(tau, n, hs)
    while tau - h < 0 or tau + h > 1:
        h /= 2
    return h


def loss(u, tau, w=1.):
    return float(np.sum(w * u * (tau - (u < 0))))


def wquant(y, tau, w=None):
    if w is None:
        return float(np.quantile(y, tau))
    i = np.argsort(y)
    c = np.cumsum(w[i])
    return float(y[i][min(np.searchsorted(c, tau * c[-1]), len(y) - 1)])


def _sparsity(u, k, tau, n):
    """1 / density of the errors at the quantile, as in the iid option of R's quantreg."""
    pz = int(np.sum(np.abs(u) < 1e-9 * np.abs(u).max()))
    h = max(k + 1, int(np.ceil(n * _hs(tau, n))))
    ir = np.arange(pz, min(h + pz + 1, n))
    r = np.sort(u[np.argsort(np.abs(u), kind="stable")][ir])
    x = (ir + 1) / (n - k)
    return float(wrq(np.column_stack([np.ones(len(r)), x]), r, .5, np.ones(len(r)))[1])


class QR:
    """Fit at every quantile with the joint covariance of all coefficients."""

    def __init__(self, y, X, taus, names, se="nid", B=400, seed=1, L=None, lags=None, hs=True, boot=False):
        self.y, self.X, self.taus, self.names, self.se = y, ca(X), np.asarray(taus, float), list(names), se
        n, k = X.shape
        m = len(self.taus)
        if n < k + 10:
            raise ModelError(f"{n} periods are not enough for {k} coefficients.")
        if np.linalg.matrix_rank(X / np.abs(X).max(0)) < k:
            raise ModelError("Some regressors are combinations of others. Leave one of them out.")
        self.n, self.k, self.m = n, k, m
        self.B = rqs(self.X, y, self.taus)
        self.fit = X @ self.B.T
        self.U = y[:, None] - self.fit
        self.L = L or max(2, int(np.ceil(n ** (1 / 3))))
        self.lags = lags if lags is not None else int(4 * (n / 100) ** (2 / 9))
        self.draws = None
        if boot or se in ("pairs", "block", "wild"):
            self.draws = bootwild(self.X, y, self.taus, self.B, B, seed) if se == "wild" else boots(self.X, y, np.ones(n), self.taus, B, seed, 1 if se == "pairs" else self.L)
        if se in ("pairs", "block", "wild"):
            D = self.draws.reshape(B, -1)
            self.V = np.cov(D[np.isfinite(D).all(1)].T).reshape(m * k, m * k)
        else:
            self.V = self._cov(se, hs)
        self.s = np.sqrt(np.maximum(np.diag(self.V), 0)).reshape(m, k)
        self.df = n - k
        with np.errstate(all="ignore"):
            self.t = self.B / self.s
        self.p = 2 * stats.t.sf(np.abs(self.t), self.df)
        v = np.array([np.sum(self.U[:, i] * (t - (self.U[:, i] < 0))) for i, t in enumerate(self.taus)])
        v0 = np.array([loss(y - np.quantile(y, t, method="inverted_cdf"), t) for t in self.taus])
        self.loss, self.loss0, self.R1 = v, v0, 1 - v / v0

    def _cov(self, se, hs):
        X, n, k, m = self.X, self.n, self.k, self.m
        XX = X.T @ X
        H = []
        self.f = np.empty(m)
        for i, t in enumerate(self.taus):
            u = self.U[:, i]
            if se == "iid":
                s = _sparsity(u, k, t, n)
                H.append(np.linalg.inv(XX) * s)
                self.f[i] = 1 / s
                continue
            h = bw(t, n, hs)
            if se == "ker":
                b = (stats.norm.ppf(t + h) - stats.norm.ppf(t - h)) * min(np.std(u, ddof=1), stats.iqr(u) / 1.34)
                f = stats.norm.pdf(u / b) / b
            else:
                d = X @ (rqs(X, self.y, np.array([t + h]))[0] - rqs(X, self.y, np.array([t - h]))[0])
                f = np.maximum(0, 2 * h / (d - np.finfo(float).eps ** (2 / 3)))
            self.f[i] = f.mean()
            H.append(np.linalg.pinv((X * f[:, None]).T @ X))
        V = np.empty((m * k, m * k))
        if se == "hac":
            G = [X * (t - below(self.U[:, i]))[:, None] for i, t in enumerate(self.taus)]
        for i, a in enumerate(self.taus):
            for j, b in enumerate(self.taus):
                if se == "hac":
                    M = G[i].T @ G[j]
                    for l in range(1, self.lags + 1):
                        w = 1 - l / (self.lags + 1)
                        M = M + w * (G[i][l:].T @ G[j][:-l] + G[i][:-l].T @ G[j][l:])
                else:
                    M = (min(a, b) - a * b) * XX
                V[i * k:(i + 1) * k, j * k:(j + 1) * k] = H[i] @ M @ H[j]
        return (V + V.T) / 2

    def wald(self, R, r=0.):
        """R b = r for the stacked coefficients (quantile by quantile)."""
        b = self.B.ravel()
        d = R @ b - r
        W = R @ self.V @ R.T
        q = np.linalg.matrix_rank(W, tol=1e-10 * np.abs(W).max()) if np.isfinite(W).all() else 0
        s = float(d @ np.linalg.pinv(W, rcond=1e-10) @ d) if q else np.nan
        return s, q, float(stats.chi2.sf(s, q)) if q else np.nan, float(stats.f.sf(s / q, q, self.df)) if q else np.nan

    def pick(self, i, j):
        e = np.zeros(self.m * self.k)
        e[i * self.k + j] = 1
        return e

    def equal(self, js, ts=None):
        """Same coefficients at every quantile."""
        ts = range(self.m) if ts is None else ts
        ts = list(ts)
        return self.wald(np.array([self.pick(ts[0], j) - self.pick(i, j) for i in ts[1:] for j in js]))

    def symmetric(self, js):
        """b(t) + b(1 - t) = 2 b(1/2), for the pairs of quantiles that are present (Newey and Powell 1987)."""
        T = np.round(self.taus, 6)
        md = np.flatnonzero(T == .5)
        P = [(i, int(np.flatnonzero(T == round(1 - t, 6))[0])) for i, t in enumerate(T) if t < .5 and (T == round(1 - t, 6)).any()]
        if not len(md) or not P:
            return None
        return self.wald(np.array([self.pick(i, j) + self.pick(l, j) - 2 * self.pick(md[0], j) for i, l in P for j in js])), [T[i] for i, _ in P]

    def joint(self, i, js):
        return self.wald(np.array([self.pick(i, j) for j in js]))

    def process(self, j, D=None):
        """Sup and mean statistics over all quantiles with recentred bootstrap draws: no effect, constant effect, effect never negative or never positive."""
        D = self.draws if D is None else D
        d = D[:, :, j] - self.B[:, j]
        d = d[np.isfinite(d).all(1)]
        b, s = self.B[:, j], d.std(0, ddof=1)
        md = int(np.argmin(np.abs(self.taus - .5)))
        out = {}
        for n, f, g in (("No effect at any quantile", lambda v: v, np.abs), ("Same effect at every quantile", lambda v: v - v.mean(-1, keepdims=True), np.abs),
                        ("Effect never negative", lambda v: v, lambda v: np.maximum(-v, 0)), ("Effect never positive", lambda v: v, lambda v: np.maximum(v, 0))):
            a, z = f(b[None])[0], f(d)
            sc = z.std(0, ddof=1) if n[0] == "S" else s
            a, z = g(a / sc), g(z / sc)
            out[n] = (float(a.max()), float((1 + (z.max(1) >= a.max()).sum()) / (len(z) + 1)), float((a ** 2).mean()), float((1 + ((z ** 2).mean(1) >= (a ** 2).mean()).sum()) / (len(z) + 1)))
        c = np.quantile(np.abs(d / s).max(1), .95)
        return out, (b - c * s, b + c * s), md


def ols(y, X, lags=None):
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    u = y - X @ b
    n, k = X.shape
    A = np.linalg.inv(X.T @ X)
    if lags is None:
        V = A * (u @ u) / (n - k)
    else:
        G = X * u[:, None]
        M = G.T @ G
        for l in range(1, lags + 1):
            c = G[l:].T @ G[:-l]
            M += (1 - l / (lags + 1)) * (c + c.T)
        V = A @ M @ A * n / (n - k)
    s = np.sqrt(np.diag(V))
    return b, s, u, 1 - u @ u / ((y - y.mean()) @ (y - y.mean()))


def crossings(F):
    """Share of the periods in which a higher quantile lies below a lower one."""
    return float((np.diff(F, axis=1) < -1e-9 * np.ptp(F)).any(1).mean())


def qtests(Q, X, m=4):
    """At each quantile: is the hit sequence unpredictable? Lagged hits, lagged errors, their size, squared fit, and a break in the middle."""
    out = []
    n = Q.n
    for i, t in enumerate(Q.taus):
        u = Q.U[:, i]
        v = t - below(u)
        a, f = np.abs(u) / np.abs(u).mean(), Q.fit[:, i]
        f = (f - f.mean()) / (f.std() or 1)
        lg = lambda z: np.column_stack([np.r_[np.zeros(l), z[:-l]] for l in range(1, m + 1)])
        G = {f"No serial dependence in the hits, {m} lags": lg(v), f"No dependence on the size of past errors, {m} lags": lg(a - a.mean()), "Functional form (powers of the fit)": np.column_stack([f ** 2, f ** 3]),
             "Stable coefficients, two halves": X * (np.arange(n) >= n // 2)[:, None], "No trend left": ((np.arange(n) + .5) / n)[:, None]}
        r = {}
        for s, Z in G.items():
            Z = Z - X @ np.linalg.lstsq(X, Z, rcond=None)[0]
            sv = np.linalg.svd(Z, compute_uv=False)
            q = int((sv > 1e-8 * sv[0]).sum())
            g = Z.T @ v
            W = float(g @ np.linalg.pinv(Z.T @ Z) @ g / (t * (1 - t)))
            r[s] = (W, q, float(stats.chi2.sf(W, q)))
        out.append(r)
    return out


# ================================================================ autoregression and correlograms
def lagmat(y, L):
    p = max(L) if len(L) else 0
    return y[p:], np.column_stack([np.ones(len(y) - p)] + [y[p - l:len(y) - l] for l in L])


def _psi(u, t):
    return t - below(u)


def qpacf(y, tau, K):
    """Quantile partial autocorrelations (Li, Li and Tsai 2015)."""
    n, out = len(y), []
    for k in range(1, K + 1):
        Z = np.column_stack([np.ones(n - k)] + [y[k - j:n - j] for j in range(1, k)])
        x = y[:n - k]
        r = x - Z @ np.linalg.lstsq(Z, x, rcond=None)[0]
        u = y[k:] - Z @ rqs(ca(Z), ca(y[k:]), np.array([tau]))[0]
        out.append(np.mean(_psi(u, tau) * x) / np.sqrt(tau * (1 - tau) * np.mean(r ** 2)))
    return np.array(out)


def qacf(e, tau, K):
    """Quantile autocorrelations of residuals and the Box-Pierce type statistic."""
    n, m, v = len(e), e.mean(), e.var()
    return np.array([np.mean(_psi(e[k:], tau) * (e[:n - k] - m)) / np.sqrt(tau * (1 - tau) * v) for k in range(1, K + 1)])


def qar(y, tau, K, lags=None, alpha=.05, prune=True, se="nid"):
    """Identification by the partial correlogram, estimation, backward elimination, portmanteau check."""
    pc = qpacf(y, tau, K)
    band = stats.norm.ppf(1 - alpha / 2) / np.sqrt(len(y) - np.arange(1, K + 1))
    steps = []
    if lags is None:
        sig = np.flatnonzero(np.abs(pc) > band) + 1
        L = list(range(1, sig.max() + 1)) if len(sig) else []
        steps.append(f"Partial correlogram: order {len(L)}")
        while L and prune:
            Y, X = lagmat(y, L)
            q = QR(Y, X, [tau], ["Constant"] + [f"Lag {l}" for l in L], se)
            j = int(np.argmax(q.p[0, 1:]))
            if q.p[0, 1 + j] <= alpha:
                break
            steps.append(f"Lag {L[j]} left out, p = {q.p[0, 1 + j]:.3f}")
            L.pop(j)
    else:
        L = list(lags)
    Y, X = lagmat(y, L)
    q = QR(Y, X, [tau], ["Constant"] + [f"Lag {l}" for l in L], se)
    e = q.U[:, 0]
    r = qacf(e, tau, K)
    Q = len(e) * float(np.sum(r ** 2))
    d = max(K - len(L), 1)
    return dict(tau=tau, pacf=pc, band=band, L=L, fit=q, res=r, Q=Q, df=d, pQ=float(stats.chi2.sf(Q, d)), steps=steps)


def simulate(y, L, C, grid, H, S, seed):
    """Paths from a quantile autoregression: each step draws a quantile and uses its coefficients (Koenker and Xiao 2006)."""
    g = np.random.default_rng(seed)
    P = np.repeat(np.asarray(y[-max(L + [1]):])[None], S, 0)
    for h in range(H):
        u = np.clip(g.random(S), grid[0], grid[-1])
        c = np.column_stack([np.interp(u, grid, C[:, j]) for j in range(C.shape[1])])
        v = c[:, 0] + sum(c[:, 1 + j] * P[:, -l] for j, l in enumerate(L))
        P = np.column_stack([P, v])
    return P[:, -H:]


# ================================================================ quantile correlation
def qcor(y, x, tau, Z=None):
    """Quantile correlation of y given its quantile with x; partial when Z is given."""
    if Z is None:
        u = y - np.quantile(y, tau)
        return float(np.mean(_psi(u, tau) * (x - x.mean())) / np.sqrt(tau * (1 - tau) * x.var()))
    Z = np.column_stack([np.ones(len(y)), Z])
    r = x - Z @ np.linalg.lstsq(Z, x, rcond=None)[0]
    u = y - Z @ rqs(ca(Z), ca(y), np.array([tau]))[0]
    return float(np.mean(_psi(u, tau) * x) / np.sqrt(tau * (1 - tau) * np.mean(r ** 2)))


def qcorse(y, x, tau):
    """Asymptotic standard error of the quantile correlation."""
    n, q = len(y), np.quantile(y, tau)
    psi, m, s2 = _psi(y - q, tau), x.mean(), x.var()
    c = np.mean(psi * (x - m))
    h = 1.06 * y.std() * n ** -.2
    w = np.exp(-.5 * ((y - q) / h) ** 2)
    mx = np.sum(w * x) / w.sum()
    a = np.mean((x - m) ** 4) - s2 ** 2
    b = np.mean((psi * (x - mx)) ** 2) - c ** 2
    d = np.mean(psi * (x - mx) * (x - m) ** 2) - s2 * c
    return float(np.sqrt(max((a * c * c / (4 * s2 ** 3) - d * c / s2 ** 2 + b / s2) / (tau * (1 - tau)), 0) / n))


def qcors(y, X, taus, Z=None, B=300, seed=1, L=1):
    """Table of estimates (quantile by variable) with bootstrap standard errors and p-values."""
    g = np.random.default_rng(seed)
    n, m = len(y), X.shape[1]
    f = lambda a, b, c: np.array([[qcor(a, b[:, j], t, None if c is None or not c[j].shape[1] else c[j]) for j in range(m)] for t in taus])
    z = None if Z is None else [np.column_stack([X[:, [i for i in range(m) if i != j]], Z]) if Z.shape[1] else X[:, [i for i in range(m) if i != j]] for j in range(m)]
    E, D = f(y, X, z), []
    for b in range(B):
        i = g.integers(0, n, n) if L == 1 else np.concatenate([np.arange(s, s + L) for s in g.integers(0, n - L + 1, int(np.ceil(n / L)))])[:n]
        D.append(f(y[i], X[i], None if z is None else [a[i] for a in z]))
    D = np.array(D)
    s = D.std(0, ddof=1)
    return dict(E=E, se=s, p=2 * stats.norm.sf(np.abs(E / s)), D=D, ase=np.array([[qcorse(y, X[:, j], t) for j in range(m)] for t in taus]) if Z is None else None)


# ================================================================ interval data
def uqar(lo, hi, taus, k=None, kmax=5, how="last", split=.8, beta=.05, level=95):
    """Uncertain quantile autoregression for observations known as intervals (Shi and Sheng 2025). Each value is spread evenly over its interval.
    The integrals over the interval are linear, so they are computed exactly: middle of the residual and half its spread."""
    m, w = (lo + hi) / 2, hi - lo
    n = len(m)
    if (w < 0).any():
        raise ModelError("The lower limit is above the upper limit in some periods. Exchange the two series.")
    if n < 20:
        raise ModelError("At least 20 periods are needed.")

    def fit(t, p):
        Y, X = lagmat(m, list(range(1, p + 1)))
        return rqs(ca(X), ca(Y), np.array([t]))[0], Y, X
    T0 = max(int(split * n), 12)
    ate = {}
    for p in range(1, (kmax if k is None else k) + 1):                       # mean squared error of the median equation: all periods, or the last ones with coefficients of the first ones
        c, Y, X = fit(.5, p)
        if how == "last":
            c = rqs(ca(X[:T0 - p]), ca(Y[:T0 - p]), np.array([.5]))[0]
            Y, X = Y[T0 - p:], X[T0 - p:]
        ate[p] = float(((Y - X @ c) ** 2).mean())
    k = k or min(ate, key=ate.get)
    z = lambda a: np.sqrt(3) / np.pi * np.log(a / (1 - a))
    T = max(int(split * n), k + 1)
    out = []
    for t in taus:
        c, Y, X = fit(float(t), k)
        r = Y - X @ c
        h = (w[k:] + sum(abs(c[i]) * w[k - i:n - i] for i in range(1, k + 1))) / 2      # half spread of the residual
        e = r.mean()
        s = np.sqrt(((r - e) ** 2 + h ** 2 / 3).mean())
        up, dn = r + h * (1 - 2 * beta), r - h * (1 - 2 * beta)
        out_ = (up < e + s * z(beta)) | (dn > e + s * z(1 - beta))
        ste = float((r ** 2 + h ** 2 / 3)[T - k:].sum())
        x1 = m[::-1][:k]
        mu = float(c[0] + c[1:] @ x1 + e)
        hw = float(np.abs(c[1:]) @ w[::-1][:k]) / 2
        q = .5 + level / 200                                                # the distribution is symmetric about the forecast
        b = hw * (2 * q - 1) + s * z(q)
        out.append(dict(tau=float(t), c=c, e=float(e), s=float(s), res=r, half=h, out=out_, nout=int(out_.sum()), limit=beta * (n - k), ok=bool(out_.sum() < beta * (n - k)), ste=ste, mu=mu, b=float(b), fit=X @ c + e))
    ok = [o for o in out if o["ok"]] or out
    return dict(k=k, ate=ate, R=out, best=min(ok, key=lambda o: o["ste"])["tau"], n=n, m=m, train=T, anyok=any(o["ok"] for o in out))
