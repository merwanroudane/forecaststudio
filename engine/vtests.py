"""Tests of a system of equations that allow for changing variances or look for them: autocorrelation tests with robust covariances and the wild bootstrap,
and ARCH tests of the whole system with simulated p-values.

Hafner and Herwartz (2009); Ahlgren and Catani (2017); Eklund and Terasvirta (2007); Catani and Ahlgren (2017); Dufour, Khalaf and Beaulieu (2010).
Developed by Dr Merwan Roudane (merwanroudane920@gmail.com, https://github.com/merwanroudane).
"""
import math
import numpy as np
from scipy import stats
from .base import CHI2, ModelError, syminv
from . import sysboot as SB

HC = {"LM": "Constant variance", "HC0": "Robust, HC0", "HC1": "Robust, HC1", "HC2": "Robust, HC2", "HC3": "Robust, HC3"}
WILD = {"rade": "Signs (Rademacher)", "norm": "Normal", "mam": "Mammen"}
ERR = {"norm": "Normal", "t": "Student or skewed Student", "res": "Standardised residuals, at random"}


def weights(kind, rng, n):
    if kind == "rade":
        return rng.choice([-1., 1.], n)
    if kind == "norm":
        return rng.standard_normal(n)
    g = (1 + math.sqrt(5)) / 2
    return np.where(rng.random(n) < g / math.sqrt(5), 1 - g, g)


def _lags(E, h):
    n, k = E.shape
    return np.column_stack([np.vstack([np.zeros((j, k)), E[:-j]]) for j in range(1, h + 1)])


def _scaled(X):
    s = np.sqrt((X ** 2).mean(0))
    return X[:, s > 0] / s[s > 0]


def auto(E, Z, h, one=True):
    """No autocorrelation up to lag h. E: residuals (n, k), Z: regressors. Returns the five statistics of the system, their degrees of freedom, and those of each equation (k, 5)."""
    n, k = E.shape
    Z = _scaled(Z)
    X = np.column_stack([Z, _lags(E, h)])
    q, w = Z.shape[1], X.shape[1]
    if n <= w + k:
        raise ModelError("Too few periods for this number of lags in the autocorrelation tests.")
    P = syminv(X.T @ X)
    G = P[q:] @ X.T                                          # the last rows of the projection
    psi = G @ E
    m = h * k
    S = E.T @ E / n
    Pq = P[q:, q:]
    lm = float(np.trace(np.linalg.solve(Pq, psi) @ np.linalg.solve(S, psi.T)))
    lev = np.einsum("ti,ij,tj->t", Z, syminv(Z.T @ Z), Z)
    c = 1 / np.maximum(1 - lev, 1e-8)
    out, uni = [lm], []
    if one:
        uni.append([_uni(E[:, i], Z, h, None) for i in range(k)])
    v = psi.ravel()
    for a in (np.ones(n), np.full(n, n / (n - q)), c, c ** 2):
        A = np.einsum("it,tj->tij", G, E).reshape(n, m * k) * np.sqrt(a)[:, None]
        out.append(float(v @ np.linalg.lstsq(A.T @ A, v, rcond=None)[0]))
        if one:
            uni.append([_uni(E[:, i], Z, h, a) for i in range(k)])
    return np.array(out), h * k * k, np.array(uni).T if one else None


def _uni(e, Z, h, a):
    n = len(e)
    X = np.column_stack([Z, _lags(e[:, None], h)])
    P = syminv(X.T @ X)
    q = Z.shape[1]
    G = P[q:] @ X.T
    b = G @ e
    V = P[q:, q:] * (e @ e / n) if a is None else (G * (e ** 2 * a)) @ G.T
    return float(b @ np.linalg.solve(V, b))


def autoboot(M, h, dist="rade", design="rec", B=399, seed=1, X=None, cb=None, one=True):
    """Wild bootstrap of the autocorrelation tests. rec: samples built period by period; fix: the regressors are kept."""
    X = M.X if X is None else X
    E = M.E
    n = len(E)
    ob = auto(E, X, h, one)
    rng = np.random.default_rng(seed)
    big = 1e8 * (1 + np.abs(M.Z).max())
    D, U = [], []
    if design == "fix":
        Zs = _scaled(X)
        Hq = np.linalg.qr(Zs)[0]
    for b in range(B):
        e = E * weights(dist, rng, n)[:, None]
        try:
            if design == "fix":
                q = auto(e - Hq @ (Hq.T @ e), X, h, one)
            else:
                Y = M.simulate(e)
                if not np.isfinite(Y).all() or np.abs(Y).max() > big:
                    continue
                q = auto(*SB.redo(M, Y), h, one)
        except (np.linalg.LinAlgError, ModelError):
            continue
        D.append(q[0])
        U.append(q[2])
        if cb and b % 20 == 0:
            cb((b + 1) / B)
    if len(D) < B / 2:
        raise ModelError("Most bootstrap samples of this system explode. Use the design that keeps the regressors.")
    D = np.array(D)
    p = (1 + (D >= ob[0]).sum(0)) / (1 + len(D))
    pu = (1 + (np.array(U) >= ob[2]).sum(0)) / (1 + len(D)) if one else None
    return dict(stat=ob[0], df=ob[1], uni=ob[2], p=p, pu=pu, draws=D, cv=np.quantile(D, [.9, .95, .99], axis=0))


# ================================================================ ARCH in the system
def _std(E):
    return np.linalg.solve(np.linalg.cholesky(np.atleast_2d(E.T @ E / len(E))), E.T).T


def ca(W, h):
    """LM statistic of ARCH for each uncorrelated error (Catani and Ahlgren 2017)."""
    n, k = W.shape
    Q = W ** 2
    out = np.empty(k)
    for i in range(k):
        y = Q[h:, i]
        X = np.column_stack([np.ones(n - h)] + [Q[h - j:n - j, i] for j in range(1, h + 1)])
        e = y - X @ np.linalg.lstsq(X, y, rcond=None)[0]
        out[i] = n * (1 - e @ e / ((y - y.mean()) ** 2).sum())
    return out


def ccc(W, h):
    """LM test of constant variances against ARCH with constant correlations (Eklund and Terasvirta 2007). Normal information matrix."""
    n, k = W.shape
    w = W / W.std(0, ddof=1)
    P = np.corrcoef(W.T) if k > 1 else np.ones((1, 1))
    Pi = np.linalg.inv(P)
    Q = w ** 2
    v = [np.column_stack([np.ones(n - h)] + [Q[h - j:n - j, i] for j in range(1, h + 1)]) for i in range(k)]
    r = (w[h:] @ Pi) * w[h:] - 1
    g = np.concatenate([.5 * v[i].T @ r[:, i] for i in range(k)])
    J = .25 * np.block([[((i == j) + P[i, j] * Pi[i, j]) * (v[i].T @ v[j]) for j in range(k)] for i in range(k)])
    if k > 1:
        il = [(i, j) for i in range(k) for j in range(i)]
        Dp = np.zeros((len(il), k, k))
        for c, (i, j) in enumerate(il):
            Dp[c, i, j] = Dp[c, j, i] = 1
        A = np.einsum("ab,cbd->cad", Pi, Dp)
        J33 = .5 * (n - h) * np.einsum("cab,dba->cd", A, A)
        C = .5 * np.vstack([np.outer(v[i].sum(0), A[:, i, i]) for i in range(k)])
        J = J - C @ np.linalg.solve(J33, C.T)
    return float(g @ np.linalg.lstsq(J, g, rcond=None)[0])


def march(W, h):
    """LM statistic of ARCH in all variances and covariances (Doornik and Hendry), first lags set to zero."""
    n, k = W.shape
    i, j = np.tril_indices(k)
    V = W[:, i] * W[:, j]
    X = np.column_stack([np.ones(n)] + [np.vstack([np.zeros((l, V.shape[1])), V[:-l]]) for l in range(1, h + 1)])
    if n <= X.shape[1] + V.shape[1]:
        return np.nan
    s = np.sqrt((X ** 2).mean(0))
    e = V - X / s @ np.linalg.lstsq(X / s, V, rcond=None)[0]
    d = V - V.mean(0)
    return float(n * (V.shape[1] - np.trace(np.linalg.solve(d.T @ d, e.T @ e))))


def arch(E, X, h, B=499, dist="norm", nu=5., skew=0., seed=1, cb=None):
    """The three tests of ARCH up to lag h with p-values from samples of independent errors: exact when the errors have the chosen distribution."""
    n, k = E.shape
    W = _std(E)
    mdf = k * k * (k + 1) ** 2 * h // 4
    S = lambda w: np.r_[ca(w, h), ccc(w, h), march(w, h)]
    ob = S(W)
    c = float(CHI2.cdf(ob[:k].max(), h))
    Q = np.linalg.qr(_scaled(X))[0]
    rng = np.random.default_rng(seed)
    zs = (W - W.mean(0)) / W.std(0)
    D = np.empty((B, k + 2))
    for b in range(B):
        if dist == "res":
            z = zs[rng.integers(0, n, n)]
        else:
            z = rng.standard_normal((n, k))
            if dist == "t":
                if skew:
                    d = skew / math.sqrt(1 + skew * skew)
                    z = d * np.abs(rng.standard_normal((n, k))) + math.sqrt(1 - d * d) * z
                z = z / np.sqrt(rng.chisquare(nu, n) / nu)[:, None]
                z = z - z.mean(0)
        D[b] = S(_std(z - Q @ (Q.T @ z)))
        if cb and b % 20 == 0:
            cb((b + 1) / B)
    Dc = CHI2.cdf(D[:, :k].max(1), h)
    pv = lambda s, d: float((1 + (d >= s).sum()) / (1 + B)) if np.isfinite(s) else np.nan
    q = lambda d: np.quantile(d, [.9, .95, .99]) if np.isfinite(d).all() else np.full(3, np.nan)
    return dict(W=W, one=[dict(stat=ob[i], p=float(CHI2.sf(ob[i], h)), pb=pv(ob[i], D[:, i])) for i in range(k)],
                rows=[dict(name="Catani-Ahlgren: the largest of the single tests", stat=c, df=None, p=np.nan, pb=pv(c, Dc), cv=q(Dc), draws=Dc),
                      dict(name="Eklund-Teräsvirta: ARCH with constant correlations", stat=ob[k], df=k * h, p=float(CHI2.sf(ob[k], k * h)), pb=pv(ob[k], D[:, k]), cv=q(D[:, k]), draws=D[:, k]),
                      dict(name="ARCH in all variances and covariances", stat=ob[k + 1], df=mdf, p=float(CHI2.sf(ob[k + 1], mdf)) if np.isfinite(ob[k + 1]) else np.nan, pb=pv(ob[k + 1], D[:, k + 1]), cv=q(D[:, k + 1]), draws=D[:, k + 1])])
