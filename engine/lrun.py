"""Estimators of a long-run relation between I(1) series, tests of cointegration built on them, restrictions and rolling estimates.

Developed by Dr Merwan Roudane (merwanroudane920@gmail.com, https://github.com/merwanroudane).
Least squares, fully modified least squares (Phillips and Hansen 1990), canonical cointegrating regression (Park 1992), leads
and lags (Saikkonen 1991; Stock and Watson 1993), integrated modified least squares (Vogelsang and Wagner 2014), and transformed
and augmented least squares (Hwang and Sun 2018). Stability tests of Hansen (1992) and added trends of Park (1990).
"""
import numpy as np
from scipy import stats
from .base import ModelError
from .nbx import jit
from .ur import det, out
from .cbreak import prange, pjit

KERN = {"bartlett": "Bartlett", "parzen": "Parzen", "qs": "Quadratic spectral", "tukey": "Tukey-Hanning", "none": "None"}
BW = {"andrews": "Andrews", "nw": "Newey-West", "rule": "4 (T/100)^(2/9)", "fix": "Fixed"}
EST = {"ols": "Least squares", "fm": "Fully modified", "ccr": "Canonical", "dols": "Leads and lags", "im": "Integrated modified", "ta": "Transformed and augmented"}
SHORT = {"ols": "OLS", "fm": "FMOLS", "ccr": "CCR", "dols": "DOLS", "im": "IM-OLS", "ta": "TAOLS"}
C0 = "cointegration"


# ================================================================ long-run covariances
def weights(kern, b, n):
    """Weights of the lags 1..n-1 for the bandwidth b."""
    j = np.arange(1, n)
    if kern == "none" or b <= 0:
        return np.zeros(0)
    x = j / b
    if kern == "bartlett":
        w = np.clip(1 - x, 0, None)
    elif kern == "parzen":
        w = np.where(x <= .5, 1 - 6 * x ** 2 + 6 * x ** 3, 2 * np.clip(1 - x, 0, None) ** 3)
    elif kern == "tukey":
        w = np.where(x <= 1, (1 + np.cos(np.pi * x)) / 2, 0)
    else:
        a = 6 * np.pi * x / 5
        return 3 / a ** 2 * (np.sin(a) / a - np.cos(a))
    return w[:np.max(np.nonzero(w)[0], initial=-1) + 1]


def bandwidth(U, kern, how, fix=None):
    n = len(U)
    if kern == "none":
        return 0.
    if how == "fix":
        return float(fix)
    if how == "rule":
        return float(int(4 * (n / 100) ** (2 / 9)) + 1)
    q = 1 if kern == "bartlett" else 2
    if how == "andrews":
        a = b = 0.
        for u in U.T:
            r = u[1:] @ u[:-1] / max(u[:-1] @ u[:-1], 1e-300)
            r = float(np.clip(r, -.97, .97))
            e = u[1:] - r * u[:-1]
            s = (e @ e / (n - 1)) ** 2
            a += 4 * r * r * s / ((1 - r) ** 6 * (1 + r) ** 2) if q == 1 else 4 * r * r * s / (1 - r) ** 8
            b += s / (1 - r) ** 4
        c = {"bartlett": 1.1447, "parzen": 2.6614, "qs": 1.3221, "tukey": 1.7462}[kern]
        return max(c * (a / max(b, 1e-300) * n) ** (1 / (2 * q + 1)), 1e-6)
    m = int({"bartlett": 4 * (n / 100) ** (2 / 9), "qs": 4 * (n / 100) ** (2 / 25)}.get(kern, 4 * (n / 100) ** (4 / 25)))
    v = U.sum(1)
    g = np.array([v[j:] @ v[:n - j] / n for j in range(m + 1)])
    s0, sq = g[0] + 2 * g[1:].sum(), 2 * (np.arange(1, m + 1) ** q * g[1:]).sum()
    c = {"bartlett": 1.1447, "parzen": 2.6614, "qs": 1.3221, "tukey": 1.7462}[kern]
    return max(c * ((sq / s0) ** 2 * n) ** (1 / (2 * q + 1)), 1e-6) if s0 > 0 else 1.


def lrcov(U, kern="bartlett", how="andrews", fix=None, pre=0):
    """Covariance, sum of the covariances with the past (lag 0 included), long-run covariance, bandwidth."""
    U = np.asarray(U, float)
    n, m = U.shape
    S = U.T @ U / n
    E = U
    if pre:
        Z = np.column_stack([U[pre - j:n - j] for j in range(1, pre + 1)])
        A = np.linalg.lstsq(Z, U[pre:], rcond=None)[0].T
        E = U[pre:] - Z @ A.T
    b = bandwidth(E, kern, how, fix)
    w, k = weights(kern, b, len(E)), len(E)
    L = E.T @ E / k
    O = L.copy()
    for j, a in enumerate(w, 1):
        G = a * (E[j:].T @ E[:-j]) / k
        L, O = L + G, O + G + G.T
    if pre:
        F = np.zeros((m * pre, m * pre))
        F[:m], F[m:, :-m] = A, np.eye(m * (pre - 1))
        v = np.abs(np.linalg.eigvals(F)).max()
        if v >= .97:                                        # keep the filter away from a unit root
            F = F * .97 / v
            A = F[:m]
        q = m * pre
        W = np.column_stack([U[pre - 1 - j:n - j] for j in range(pre)])     # state at t
        V, P = W[1:], W[:-1]
        e = np.zeros_like(V)
        e[:, :m] = V[:, :m] - P @ A.T
        Le = np.zeros((q, q))
        Le[:m, :m] = L
        G, H = e.T @ V / len(V), P.T @ V / len(V)           # E e(t)u(t)', E u(t-1)u(t)'
        I = np.eye(q)
        C = np.linalg.solve(I - F, (Le - G @ F.T).T).T if False else (Le - G @ F.T) @ np.linalg.inv(I - F.T)
        L = (np.linalg.solve(I - F, F @ H + C))[:m, :m]
        D = np.linalg.inv(np.eye(m) - sum(A[:, i * m:(i + 1) * m] for i in range(pre)))
        O = D @ O @ D.T
    return S, L, O, b


# ================================================================ estimators
def _names(d, names):
    return list(names) + {"n": [], "c": ["Constant"], "ct": ["Constant", "Trend"], "ctt": ["Constant", "Trend", "Trend squared"]}[d]


def dt(T, d):
    """Deterministic terms with the trend in periods."""
    t = np.arange(1, T + 1.)
    return np.column_stack([t ** j for j in range({"n": 0, "c": 1, "ct": 2, "ctt": 3}[d])]) if d != "n" else np.empty((T, 0))


def inv(A):
    s = np.sqrt(np.abs(np.diag(A)))
    s[s == 0] = 1
    return np.linalg.pinv(A / np.outer(s, s)) / np.outer(s, s)


def ls(Z, y):
    s = np.abs(Z).max(0)
    s[s == 0] = 1
    return np.linalg.lstsq(Z / s, y, rcond=None)[0] / s


def _pack(key, nm, b, V, y, fit, k, df=None, **x):
    """df: degrees of freedom of t, or None for the normal distribution."""
    se = np.sqrt(np.clip(np.diag(V), 0, None))
    t = b / np.where(se > 0, se, np.nan)
    p = 2 * (stats.norm.sf(np.abs(t)) if df is None else stats.t.sf(np.abs(t), df))
    u = y - fit
    return dict(key=key, name=EST[key], names=nm, b=b, V=V, se=se, t=t, p=p, u=u, fit=fit, k=k, df=df, r2=1 - u @ u / ((y - y.mean()) ** 2).sum(), **x)


def _u2(X, T, xd, diff):
    """Shocks of the regressors: changes of their residuals on the deterministic terms, or residuals of their changes."""
    dx = np.diff(X, axis=0)
    if xd == "n":
        return dx
    if diff:
        D = np.diff(dt(T, xd), axis=0)[:, 1:]
        return dx - D @ np.linalg.lstsq(D, dx, rcond=None)[0] if D.shape[1] else dx
    D = dt(T, xd)
    return np.diff(X - D @ np.column_stack([ls(D, x) for x in X.T]), axis=0)


def order(a, b):
    return a if ["n", "c", "ct", "ctt"].index(a) >= ["n", "c", "ct", "ctt"].index(b) else b


def fm(y, X, names, d="c", xd=None, kern="bartlett", how="andrews", fix=None, pre=0, dof=True, stage=1, diff=False, kind="fm", shock=None, i2=0):
    """Fully modified least squares or canonical cointegrating regression. shock: the shocks, when they are not the changes of all
    the regressors; i2: number of leading regressors that are sums of the others, for which no bias has to be removed."""
    T, k = X.shape
    Z0, nm = np.column_stack([X, dt(T, d)]), _names(d, names)
    q = Z0.shape[1]
    if T < q + 8:
        raise ModelError("Too few periods for these regressors.")
    b0 = ls(Z0, y)
    u2 = _u2(X, T, order(xd or d, d), diff) if shock is None else shock
    Z, Y = Z0[1:], y[1:]
    n, b = T - 1, b0
    for _ in range(max(1, stage)):
        u1 = (y - Z0 @ b)[1:]
        U = np.column_stack([u1, u2])
        S, L, O, h = lrcov(U, kern, how, fix, pre)
        i22 = np.linalg.pinv(O[1:, 1:])
        w = i22 @ O[1:, 0]
        o12 = max(float(O[0, 0] - O[0, 1:] @ w), 1e-300)
        if kind == "fm":
            lam = L[0, 1:] - O[0, 1:] @ i22 @ L[1:, 1:]
            W, V = Z, Y - u2 @ w
            r = W.T @ V
            r[i2:k] -= n * lam
            M = inv(W.T @ W)
            b = M @ r
        else:
            G = np.linalg.solve(S, L[:, 1:])
            W = Z.copy()
            W[:, i2:k] -= U @ G
            V = Y - U @ (G @ b[i2:k] + np.r_[0., w])
            M = inv(W.T @ W)
            b = M @ (W.T @ V)
    if dof:
        o12 *= n / (n - q)
    return _pack(kind, nm, b, M * o12, y, Z0 @ b, k, lrv=o12, bw=h, W=W, ys=V, res=V - W @ b, Z=Z, O=O, n=n,
                 lam=lam if kind == "fm" else np.zeros(k - i2))


def ols(y, X, names, d="c", kern="bartlett", how="andrews", fix=None, pre=0, dof=True):
    T, k = X.shape
    Z = np.column_stack([X, dt(T, d)])
    b = ls(Z, y)
    u = y - Z @ b
    _, _, O, h = lrcov(u[:, None], kern, how, fix, pre)
    w = float(O[0, 0]) * (T / (T - Z.shape[1]) if dof else 1)
    return _pack("ols", _names(d, names), b, inv(Z.T @ Z) * w, y, Z @ b, k, lrv=w, bw=h, n=T)


def _dolsd(y, X, d, lead, lag):
    T, k = X.shape
    dx = np.vstack([np.full((1, k), np.nan), np.diff(X, axis=0)])
    a, b = 1 + lag, T - lead
    return a, b, np.column_stack([X, dt(T, d)])[a:b], np.column_stack([dx[a + j:b + j] for j in range(-lag, lead + 1)])


def dols(y, X, names, d="c", lead=1, lag=1, ic=None, mx=None, vce="rescaled", kern="bartlett", how="andrews", fix=None, pre=0, dof=True):
    """Leads and lags of the changes; ic chooses them on one common sample."""
    T, k = X.shape
    q = k + dt(T, d).shape[1]
    tab = None
    if ic:
        mx = min(mx if mx is not None else 99, int(min((T - q) / 3, 12) * (T / 100) ** .25), max(0, (T - q - 6) // (3 * k + 3)))
        _, _, _, _ = a, b, Z, D = _dolsd(y, X, d, mx, mx)
        tab = np.full((mx + 1, mx + 1), np.nan)
        for lg in range(mx + 1):
            for ld in range(mx + 1):
                W = np.column_stack([Z, D[:, (mx - lg) * k:(mx + ld + 1) * k]])
                e = y[a:b] - W @ ls(W, y[a:b])
                n, m = len(e), W.shape[1]
                tab[lg, ld] = np.log(e @ e / n) + m / n * {"aic": 2, "bic": np.log(n), "hq": 2 * np.log(np.log(n))}[ic]
        lag, lead = (int(i) for i in np.unravel_index(np.nanargmin(tab), tab.shape))
    if lag < 0:
        a, b, Z = 0, T, np.column_stack([X, dt(T, d)])
        D = np.empty((T, 0))
    else:
        a, b, Z, D = _dolsd(y, X, d, lead, lag)
    W = np.column_stack([Z, D])
    n, m = W.shape
    if n - m < 5:
        raise ModelError("Too few periods for these leads and lags.")
    g = ls(W, y[a:b])
    e = y[a:b] - W @ g
    A = inv(W.T @ W)
    c, h = n / (n - m) if dof else 1., 0.
    if vce == "ols":
        s = e @ e / n * c
        V = A * s
    elif vce == "hac":
        sc = W / np.abs(W).max(0)
        _, _, O, h = lrcov(sc * e[:, None], kern, how, fix, pre)
        Q = np.abs(W).max(0)
        V = A @ (O * np.outer(Q, Q) * n * c) @ A
        s = np.nan
    else:
        _, _, O, h = lrcov(e[:, None], kern, how, fix, pre)
        s = float(O[0, 0]) * c
        V = A * s
    Z0 = np.column_stack([X, dt(T, d)])
    return _pack("dols", _names(d, names), g[:q], V[:q, :q], y, Z0 @ g[:q], k, lrv=s, bw=h, lead=lead, lag=lag, tab=tab, n=n, short=g[q:], res=e)


# ---------------------------------------------------------------- integrated modified least squares
@jit
def _imcore(y, X, D, w, nrt):
    """Sums; estimates, their variance without the long-run variance, and that variance from the changes of the residuals with weights w."""
    T, k = X.shape
    q = D.shape[1]
    Z = np.empty((T, 2 * k + q))
    c = np.zeros(k + q)
    s = 0.
    S = np.empty(T)
    for t in range(T):
        for j in range(k):
            c[j] += X[t, j]
            Z[t, j] = c[j]
            Z[t, k + q + j] = X[t, j]
        for j in range(q):
            c[k + j] += D[t, j]
            Z[t, k + j] = c[k + j]
        s += y[t]
        S[t] = s
    m = Z.shape[1]
    sc = np.empty(m)
    for j in range(m):
        sc[j] = np.abs(Z[:, j]).max()
        if sc[j] == 0:
            sc[j] = 1.
        Z[:, j] /= sc[j]
    A = np.linalg.inv(Z.T @ Z)
    b = A @ (Z.T @ S)
    u = S - Z @ b
    C = np.zeros((T, m))                                    # sums from t to T
    g = np.zeros(m)
    for t in range(T - 1, -1, -1):
        g += Z[t]
        C[t] = g
    V = A @ (C.T @ C) @ A
    e = u[1:] - u[:-1]
    n = T - 1
    o = 0.
    for t in range(n):
        o += e[t] * e[t]
    for j in range(1, min(len(w), n - 1) + 1):
        a = 0.
        for t in range(j, n):
            a += e[t] * e[t - j]
        o += 2 * w[j - 1] * a
    for i in range(m):
        b[i] /= sc[i]
        for j in range(m):
            V[i, j] /= sc[i] * sc[j]
    return b, V, o / n, u


@pjit
def _imsim(T, k, D, w, B, seed):
    R = np.empty((B, k))
    for r in prange(B):
        np.random.seed(seed + r)
        X = np.empty((T, k))
        for j in range(k):
            X[:, j] = np.cumsum(np.random.standard_normal(T))
        b, V, o, _ = _imcore(np.random.standard_normal(T), X, D, w, 0)
        for j in range(k):
            R[r, j] = b[j] / np.sqrt(V[j, j] * o)
    return R


def imols(y, X, names, d="c", kern="bartlett", how="andrews", fix=None, B=999, seed=1):
    """The t distribution is simulated for this sample size, number of regressors and share of the sample in the bandwidth."""
    T, k = X.shape
    D = dt(T, d)
    q = k + D.shape[1]
    if T < 2 * k + D.shape[1] + 8:
        raise ModelError("Too few periods for these regressors.")
    Xa, Da, ya = (np.ascontiguousarray(a, float) for a in (X, D, y))
    u = _imcore(ya, Xa, Da, np.zeros(1), 0)[3]
    h = bandwidth(np.diff(u)[:, None], kern, how, fix)
    w = weights(kern, h, T - 1)
    w = np.ascontiguousarray(w if len(w) else np.zeros(1))
    b, V, o, u = _imcore(ya, Xa, Da, w, 0)
    ix = np.r_[:q]
    r = _pack("im", _names(d, names), b[:q], V[np.ix_(ix, ix)] * o, y, np.column_stack([X, D]) @ b[:q], k, lrv=o, bw=h, n=T, gamma=b[q:], bf=b, Vf=V * o)
    if B:
        s = np.abs(_imsim(T, k, Da, w, B, seed * 100003)).ravel()
        r["draws"], r["crit"] = s, float(np.quantile(s, .95))
        r["p"] = np.array([(1 + (s >= abs(a)).sum()) / (1 + len(s)) for a in r["t"]])
    return r


# ---------------------------------------------------------------- transformed and augmented least squares
def basis(T, K, sine=False):
    """Cosines and sines of whole cycles, or sines of odd quarter cycles."""
    r = np.arange(1, T + 1) / T
    if sine:
        return np.sqrt(2) * np.sin(np.outer(r, (np.arange(1, K + 1) - .5) * np.pi))
    c = []
    for i in range(1, K // 2 + 1):
        c += [np.sqrt(2) * np.cos(2 * np.pi * i * r), np.sqrt(2) * np.sin(2 * np.pi * i * r)]
    return np.column_stack(c)


def ksel(U, lo):
    """Even number of terms that balances bias and variance of the series estimate of the long-run covariance, from a first-order VAR."""
    n, m = U.shape
    A = np.linalg.lstsq(U[:-1], U[1:], rcond=None)[0].T
    v = np.abs(np.linalg.eigvals(A)).max()
    if v > .97:
        A *= .97 / v
    e = U[1:] - U[:-1] @ A.T
    S = e.T @ e / len(e)
    I = np.eye(m)
    G = np.linalg.solve(np.eye(m * m) - np.kron(A, A), S.ravel()).reshape(m, m)
    P = np.linalg.inv(I - A)
    O = P @ S @ P.T
    H = P @ P @ P @ (A + A @ A) @ G                         # sum of h^2 times the covariance at lag h
    B = -np.pi ** 2 / 6 * (H + H.T)
    W = np.linalg.pinv(O)
    num = m * m + m                                          # trace of (I + commutation) after standardising by O
    den = 4 * np.trace(W @ B @ W @ B)
    K = 2 * int(np.ceil(.5 * (num / max(den, 1e-12)) ** .2 * n ** .8))
    return int(np.clip(K, lo + lo % 2, max(lo + lo % 2, 2 * (n // 4))))


def taols(y, X, names, d="c", K=None, sine=False):
    """t and F tests are exact in the limit: t with K minus the number of regressors degrees of freedom."""
    T, k = X.shape
    Z0 = np.column_stack([X, dt(T, d)])
    dx = np.diff(X, axis=0)
    Zs, Y = Z0[1:], y[1:]
    n = T - 1
    keep = list(range(k)) + [j for j in range(k, Z0.shape[1]) if sine or j != k]          # the constant is orthogonal to whole cycles
    m = len(keep) + k
    lo = m + 4
    if K is None:
        u = (y - Z0 @ ls(Z0, y))[1:]
        K = ksel(np.column_stack([u, dx - dx.mean(0)]), lo)
    if K < m + 1 or K >= n:
        raise ModelError(f"The number of basis functions must lie between {m + 1} and {n - 1}.")
    F = basis(n, K, sine)
    K = F.shape[1]
    W = F.T @ np.column_stack([Zs[:, keep], dx]) / np.sqrt(n)
    V = F.T @ Y / np.sqrt(n)
    g = ls(W, V)
    e = V - W @ g
    s = e @ e / (K - m)
    A = inv(W.T @ W) * s
    q = Z0.shape[1]
    b, Vb = np.zeros(q), np.full((q, q), np.nan)
    for i, a in enumerate(keep):
        b[a] = g[i]
        for j, c in enumerate(keep):
            Vb[a, c] = A[i, j]
    if not sine and d != "n":
        b[k] = (y - np.delete(Z0, k, 1) @ np.delete(b, k)).mean()
    r = _pack("ta", _names(d, names), b, np.nan_to_num(Vb), y, Z0 @ b, k, K - m, lrv=s, bw=np.nan, K=K, n=n, delta=g[len(keep):])
    for i in range(q):
        if i not in keep:
            r["se"][i] = r["t"][i] = r["p"][i] = np.nan
    return r


# ================================================================ restrictions
def wald(m, R, c, scale=None):
    """Wald test of R b = c on the regressors; F with the degrees of freedom of the estimator when it has some."""
    R = np.atleast_2d(np.asarray(R, float))
    v = R @ m["b"][:R.shape[1]] - np.asarray(c, float)
    V = R @ m["V"][:R.shape[1], :R.shape[1]] @ R.T
    q = np.linalg.matrix_rank(R)
    w = float(v @ np.linalg.pinv(V) @ v)
    if m["df"] is not None:
        return dict(stat=w / q, df=(q, m["df"]), p=float(stats.f.sf(w / q, q, m["df"])), dist="F")
    if q == 1 and m.get("draws") is not None:
        return dict(stat=w, df=(1,), p=float((1 + (m["draws"] ** 2 >= w).sum()) / (1 + len(m["draws"]))), dist="Simulated")
    return dict(stat=w, df=(q,), p=float(stats.chi2.sf(w, q)), dist="Chi-squared")


# ================================================================ stability tests of Hansen
@jit
def _stab(s, M, w, a, b):
    """Scores s, moment matrix M, long-run variance w: Lc, mean F, largest F, its position, path."""
    n, q = s.shape
    Mi = np.linalg.inv(M)
    S, P = np.zeros((n, q)), np.zeros(n)
    g = np.zeros(q)
    lc = 0.
    for t in range(n):
        g += s[t]
        S[t] = g
        lc += g @ Mi @ g
    return S, lc / (n * w)


@jit
def _fpath(Z, S, M, w, a, b):
    """F statistic of a change of all the coefficients at every date between a and b."""
    n, q = Z.shape
    F = np.full(n, np.nan)
    A = np.zeros((q, q))
    for t in range(b):
        for i in range(q):
            for j in range(q):
                A[i, j] += Z[t, i] * Z[t, j]
        if t + 1 >= a:
            V = A - A @ np.linalg.inv(M) @ A
            F[t] = S[t] @ np.linalg.solve(V, S[t]) / w
    return F


@pjit
def _hsim(T, k, D, tr, B, seed):
    R = np.empty((B, 3))
    q = D.shape[1]
    for r in prange(B):
        np.random.seed(seed + r)
        Z = np.empty((T, k + q))
        for j in range(k):
            Z[:, j] = np.cumsum(np.random.standard_normal(T))
        for j in range(q):
            Z[:, k + j] = D[:, j]
        for j in range(k + q):
            Z[:, j] /= np.abs(Z[:, j]).max()
        u = np.random.standard_normal(T)
        M = Z.T @ Z
        u = u - Z @ np.linalg.solve(M, Z.T @ u)
        s = np.empty((T, k + q))
        for t in range(T):
            for j in range(k + q):
                s[t, j] = Z[t, j] * u[t]
        w = (u * u).sum() / (T - k - q)
        S, lc = _stab(s, M, w, 0, 0)
        a = max(int(tr * T), k + q + 1)
        F = _fpath(Z, S, M, w, a, T - a)
        R[r, 0] = lc
        m = c = 0.
        h = 0.
        for t in range(T):
            if F[t] == F[t]:
                c += 1
                m += F[t]
                h = max(h, F[t])
        R[r, 1], R[r, 2] = m / c, h
    return R


def hansen(m, d, trim=.15, B=1999, seed=1):
    """Lc, mean F and largest F from a fully modified fit. Lc: against no cointegration; F: against a change of the coefficients."""
    Z, k = m["Z"], m["k"]
    n, q = Z.shape
    sc = np.abs(Z).max(0)
    Zs = np.ascontiguousarray(Z / sc)
    s = Zs * m["res"][:, None]
    s[:, :k] -= m["lam"] / sc[:k]
    M = Zs.T @ Zs
    S, lc = _stab(np.ascontiguousarray(s), M, m["lrv"], 0, 0)
    a = max(int(trim * n), q + 1)
    if n - 2 * a < 3:
        raise ModelError("Too few periods for the stability tests with this trimming.")
    F = _fpath(Zs, S, M, m["lrv"], a, n - a)
    D = np.ascontiguousarray(Zs[:, k:]) if q > k else np.zeros((n, 0))
    N = _hsim(n, k, D, trim, B, seed * 100003)
    v = [lc, np.nanmean(F), np.nanmax(F)]
    R = []
    for i, (nm, nl) in enumerate((("Hansen Lc", C0), ("Hansen mean F", "stable coefficients"), ("Hansen largest F", "stable coefficients"))):
        R.append(out(nm, v[i], None, np.quantile(N[:, i], [.99, .95, .9]), (1 + (N[:, i] >= v[i]).sum()) / (1 + B), "right", nl, "Simulated", "Hansen (1992)", scv=None))
    tb = int(np.nanargmax(F)) + 1                            # position in the full sample of the last period before the change
    each = np.array([(np.cumsum(s[:, j]) ** 2).sum() / (n * m["lrv"] * M[j, j]) for j in range(q)])
    return R, np.r_[np.nan, F], tb, float(np.quantile(N[:, 2], .95)), each, [N[:, i] for i in range(3)]


def park(y, X, names, d="c", add=3, **o):
    """Added powers of time in the canonical regression: they are not significant when the series are cointegrated."""
    p0 = {"n": 0, "c": 1, "ct": 2, "ctt": 3}[d]
    T, k = X.shape
    t = np.arange(1, T + 1) / T
    m = fm(y, X, names, d, kind="ccr", **o)
    W, V, w = m["W"], m["ys"], m["lrv"]
    R = []
    for q in range(1, add + 1):
        P = np.column_stack([t[1:] ** (p0 + j) for j in range(q)])
        A = np.column_stack([W, P])
        e0, e1 = V - W @ ls(W, V), V - A @ ls(A, V)
        s = float(e0 @ e0 - e1 @ e1) / w
        R.append(out(f"Park, {q} added power{'s' if q > 1 else ''} of time", s, None, stats.chi2.isf([.01, .05, .1], q), stats.chi2.sf(s, q), "right", C0, "Chi-squared", "Park (1990)", scv=None))
    return R


# ================================================================ all estimates
def estimate(key, y, X, names, x):
    """One estimator with the options x: d, xd, kern, how, fix, pre, dof, stage, diff, lead, lag, ic, mx, vce, K, sine, B, seed."""
    c = dict(kern=x["kern"], how=x["how"], fix=x["fix"])
    if key in ("fm", "ccr"):
        return fm(y, X, names, x["d"], x["xd"], pre=x["pre"], dof=x["dof"], stage=x["stage"], diff=x["diff"], kind=key, **c)
    if key == "ols":
        return ols(y, X, names, x["d"], pre=x["pre"], dof=x["dof"], **c)
    if key == "dols":
        return dols(y, X, names, x["d"], x["lead"], x["lag"], x["ic"], x["mx"], x["vce"], pre=x["pre"], dof=x["dof"], **c)
    if key == "im":
        return imols(y, X, names, x["d"], B=x["B"], seed=x["seed"], **c)
    return taols(y, X, names, x["d"], x["K"], x["sine"])


def rolling(key, y, X, names, x, w, recursive=False):
    """Coefficients of the regressors over moving or growing windows: last period of each window, estimates, standard errors."""
    T, k = X.shape
    x = x | dict(B=0)
    E, b, s = [], [], []
    for e in range(w, T + 1):
        a = 0 if recursive else e - w
        try:
            m = estimate(key, y[a:e], X[a:e], names, x)
        except (ModelError, np.linalg.LinAlgError):
            continue
        E.append(e - 1)
        b.append(m["b"][:k])
        s.append(m["se"][:k])
    return np.array(E), np.array(b), np.array(s)
