"""Relative importance of regressors: shares of the R² by several methods, dominance and commonality analysis, bootstrap, paths over time, quantiles, forecasts, random forest."""
import math
import numpy as np
from numba import njit
from scipy import stats
from .base import ModelError

NAME = {"lmg": "Average over orders (LMG, Shapley)", "pmvd": "Proportional (PMVD)", "rw": "Relative weights (Johnson, Genizi)", "car": "CAR scores", "pratt": "Pratt", "beta": "Standardised coefficient, squared", "first": "Entered first", "last": "Entered last"}
SUMS = ("lmg", "pmvd", "rw", "car", "pratt")                 # methods that add up to the R²


@njit(cache=True)
def _all(A, lo, hi, p):
    """Explained sum of squares of every subset of groups. A: cross products with the dependent variable last; group g holds columns lo[g] to hi[g]."""
    k = A.shape[0] - 1
    out = np.zeros(1 << p)
    S = np.zeros((p + 1, k + 1, k + 1))
    S[0] = A
    yy = A[k, k]
    bit = np.zeros(p + 1, np.int64)
    d, g, mask = 0, 0, 0
    while True:
        if g < p:                                            # add group g to the current set
            S[d + 1] = S[d]
            M = S[d + 1]
            for c in range(lo[g], hi[g]):
                v = M[c, c]
                if v > 1e-10 * max(A[c, c], 1e-300):
                    for i in range(c + 1, k + 1):
                        f = M[c, i] / v
                        if f != 0.:
                            for j in range(i, k + 1):
                                M[i, j] -= f * M[c, j]
            bit[d + 1] = g
            d += 1
            mask |= 1 << g
            out[mask] = yy - M[k, k]
            g += 1
        else:
            if d == 0:
                break
            g = bit[d]
            mask &= ~(1 << g)
            d -= 1
            g += 1
    return out


def moments(y, X, F):
    """Cross products after the fixed terms are taken out, scaled to correlations."""
    Q = np.linalg.qr(F / np.sqrt((F ** 2).mean(0)))[0] if F.shape[1] else np.zeros((len(y), 0))
    A = np.column_stack([X, y])
    A = A - Q @ (Q.T @ A)
    s = np.sqrt((A ** 2).sum(0))
    s[s < 1e-12 * np.sqrt((np.column_stack([X, y]) ** 2).sum(0))] = np.inf
    A = A / s
    C = A.T @ A
    tss = float(((y - y.mean()) ** 2).sum())
    return C, s, s[-1] ** 2 / tss                             # share of the variance left after the fixed terms


@njit(cache=True)
def _lmg(r, p):
    """Shapley values, and the mean gain by number of regressors already in."""
    lf = np.zeros(p + 2)
    for i in range(1, p + 2):
        lf[i] = lf[i - 1] + math.log(i)
    D = np.zeros((p, p))
    for m in range(1 << p):
        c = 0
        t = m
        while t:
            t &= t - 1
            c += 1
        for j in range(p):
            if not (m >> j) & 1:
                D[j, c] += r[m | (1 << j)] - r[m]
    for c in range(p):
        w = math.exp(lf[p - 1] - lf[c] - lf[p - 1 - c])       # number of sets of this size
        D[:, c] /= w
    return D


@njit(cache=True)
def _pmvd(r, p):
    """Weights of the orders proportional to what is still unexplained (Feldman 2005)."""
    n = 1 << p
    full = n - 1
    d = np.ones(n)
    for m in range(n - 1):
        d[m] = max(r[full] - r[m], 1e-12)
    f = np.zeros(n)
    f[0] = 1.
    for m in range(1, n):
        s = 0.
        for j in range(p):
            if (m >> j) & 1:
                s += f[m ^ (1 << j)]
        f[m] = s / d[m] if m != full else s
    b = np.zeros(n)
    b[full] = 1.
    for m in range(n - 2, -1, -1):
        s = 0.
        for j in range(p):
            if not (m >> j) & 1:
                s += b[m | (1 << j)]
        b[m] = s / d[m] if m else s
    o = np.zeros(p)
    for m in range(n - 1):
        for j in range(p):
            if not (m >> j) & 1:
                o[j] += f[m] * b[m | (1 << j)] * (r[m | (1 << j)] - r[m])
    return o / f[full]


def metrics(C, lo, hi, what=tuple(NAME)):
    """All the methods from the correlation matrix. Returns dict name -> shares, explained part of every subset, conditional dominance."""
    p, k = len(lo), C.shape[0] - 1
    r = _all(C, lo, hi, p)
    D = _lmg(r, p)
    out = {"lmg": D.mean(1)}
    if "pmvd" in what:
        out["pmvd"] = _pmvd(r, p)
    R, c = C[:k, :k], C[:k, k]
    w, U = np.linalg.eigh(R)
    ok = w > 1e-10
    h = (U[:, ok] * np.sqrt(w[ok])) @ U[:, ok].T
    hi_ = (U[:, ok] / np.sqrt(w[ok])) @ U[:, ok].T
    b = hi_ @ (hi_ @ c)
    g = lambda v: np.array([v[a:e].sum() for a, e in zip(lo, hi)])
    out["rw"] = g(h ** 2 @ (hi_ @ c) ** 2)
    out["car"] = g((hi_ @ c) ** 2)
    out["pratt"] = g(b * c)
    out["beta"] = g(b ** 2)
    out["first"] = D[:, 0]
    out["last"] = D[:, -1]
    return out, r, D


def blocks(n, B, l, rng):
    l = max(1, int(l))
    i = rng.integers(0, n - l + 1, (B, -(-n // l)))
    return (i[:, :, None] + np.arange(l)).reshape(B, -1)[:, :n]


def bootstrap(y, X, F, lo, hi, B=499, l=0, seed=1, cb=None):
    """Moving-block bootstrap of the periods: every method in every sample, and complete dominance."""
    n = len(y)
    rng = np.random.default_rng(seed)
    l = l or max(1, int(round(n ** (1 / 3))))
    out = {k: np.zeros((B, len(lo))) for k in NAME}
    R2 = np.zeros(B)
    cd = np.zeros((len(lo), len(lo)))
    for i, ix in enumerate(blocks(n, B, l, rng)):
        C, _, s = moments(y[ix], X[ix], F[ix])
        m, r, _ = metrics(C, lo, hi)
        for k, v in m.items():
            out[k][i] = v * s
        R2[i] = r[-1] * s + 1 - s
        cd += complete(r, len(lo))
        if cb and i % 25 == 0:
            cb(i / B)
    return dict(draws=out, R2=R2, cd=cd / B, l=l)


@njit(cache=True)
def complete(r, p):
    """1 when the row dominates the column in every subset of the others."""
    o = np.zeros((p, p))
    for i in range(p):
        for j in range(p):
            if i != j:
                ok = True
                for m in range(1 << p):
                    if not (m >> i) & 1 and not (m >> j) & 1 and r[m | (1 << i)] <= r[m | (1 << j)] + 1e-14:
                        ok = False
                        break
                o[i, j] = ok
    return o


def dominance(r, D):
    """Complete, conditional and general dominance of each pair."""
    p = len(D)
    c = complete(r, p)
    k = np.array([[i != j and (D[i] > D[j]).all() for j in range(p)] for i in range(p)])
    g = np.array([[i != j and D[i].mean() > D[j].mean() for j in range(p)] for i in range(p)])
    return c > 0, k, g


def commonality(r, p):
    """Unique and common parts of the explained variance (Newton and Spurrell 1967; Nimon and others 2008)."""
    n = 1 << p
    full = n - 1
    out = []
    for S in range(1, n):
        rest, v, T = full & ~S, 0., S
        while True:
            v += (1 if bin(T).count("1") % 2 else -1) * r[rest | T]
            if not T:
                break
            T = (T - 1) & S
        out.append((S, v))
    return out


def suppress(r):
    """Pairs with a negative common part."""
    return [(S, v) for S, v in commonality(r, int(math.log2(len(r)))) if v < 0]


def window(y, X, F, lo, hi, W):
    """Shares of LMG in every window."""
    A, R = np.full((len(W), len(lo)), np.nan), np.full(len(W), np.nan)
    for i, (a, b) in enumerate(W):
        C, _, s = moments(y[a:b], X[a:b], F[a:b])
        if not np.isfinite(C).all():
            continue
        r = _all(C, lo, hi, len(lo))
        A[i], R[i] = _lmg(r, len(lo)).mean(1) * s, r[-1] * s + 1 - s
    return A, R


def quantile(y, X, F, lo, hi, taus):
    """Shapley shares of the goodness of fit of Koenker and Machado (1999) at each quantile."""
    from .qr import loss, rqs
    p, n = len(lo), len(y)
    F = F if F.shape[1] else np.ones((n, 1))
    sc = np.abs(X).max(0)
    V = np.zeros((1 << p, len(taus)))
    for m in range(1 << p):
        ix = [c for g in range(p) if (m >> g) & 1 for c in range(lo[g], hi[g])]
        Z = np.column_stack([F / np.abs(F).max(0), X[:, ix] / sc[ix]])
        B = np.asarray(rqs(Z, y, np.asarray(taus, float)))
        B = B if B.shape[0] == Z.shape[1] else B.T
        V[m] = [np.sum(loss(y - Z @ B[:, i], t)) for i, t in enumerate(taus)]
    one = [np.sum(loss(y - np.quantile(y, t), t)) for t in taus]
    R = 1 - V / np.array(one)
    return np.array([_lmg(np.ascontiguousarray(R[:, i]), p).mean(1) for i in range(len(taus))]), R[-1], R[0]


def forecasts(y, X, F, lo, hi, first, w=None):
    """One-step forecasts of every subset with observed regressors, estimated again every period. Returns mean squared errors and errors."""
    n, p = len(y), len(lo)
    Z = np.column_stack([F, X])
    Z = Z / np.sqrt((Z ** 2).mean(0))
    kf = F.shape[1]
    C = np.concatenate([np.zeros((1,) + (Z.shape[1],) * 2), np.cumsum(Z[:, :, None] * Z[:, None, :], 0)])
    c = np.concatenate([np.zeros((1, Z.shape[1])), np.cumsum(Z * y[:, None], 0)])
    T = np.arange(first, n)
    a = np.zeros(len(T), int) if w is None else np.maximum(T - w, 0)
    A, b = C[T] - C[a], c[T] - c[a]
    E = np.zeros((1 << p, len(T)))
    for m in range(1 << p):
        ix = list(range(kf)) + [kf + q for g in range(p) if (m >> g) & 1 for q in range(lo[g], hi[g])]
        if not ix:
            E[m] = y[T]
            continue
        G = A[:, ix][:, :, ix]
        G = G + 1e-10 * np.trace(G, axis1=1, axis2=2)[:, None, None] / len(ix) * np.eye(len(ix))
        be = np.linalg.solve(G, b[:, ix][:, :, None])[:, :, 0]
        E[m] = y[T] - np.einsum("ti,ti->t", Z[T][:, ix], be)
    return T, E


def forecast_shares(E):
    """Shapley shares of the reduction of the mean squared error, in % of the error without the regressors."""
    ms = (E ** 2).mean(1)
    p = int(math.log2(len(ms)))
    return _lmg(np.ascontiguousarray(1 - ms / ms[0]), p).mean(1), ms


def forest(y, X, lo, hi, l=0, trees=300, reps=30, seed=1):
    """Random forest: loss of accuracy when a regressor is shuffled in blocks in the last 30% of the sample, and inside the trees."""
    from sklearn.ensemble import RandomForestRegressor
    n = len(y)
    h = int(.7 * n)
    rng = np.random.default_rng(seed)
    l = l or max(1, int(round(n ** (1 / 3))))
    f = RandomForestRegressor(trees, min_samples_leaf=max(2, n // 60), max_features=max(1, -(-X.shape[1] // 3)), random_state=seed, n_jobs=1, oob_score=True).fit(X[:h], y[:h])
    b = float(np.mean((y[h:] - f.predict(X[h:])) ** 2))
    D = np.zeros((reps, len(lo)))
    m = n - h
    P = []
    for r in range(reps):
        ix = np.concatenate([np.arange(s, min(s + l, m)) for s in rng.permutation(np.arange(0, m, l))])
        for g in range(len(lo)):
            Z = X[h:].copy()
            Z[:, lo[g]:hi[g]] = Z[ix, lo[g]:hi[g]]
            P.append(Z)
    q = f.predict(np.vstack(P)).reshape(reps, len(lo), m)
    D = ((y[h:] - q) ** 2).mean(2) - b
    imp = np.array([f.feature_importances_[a:e].sum() for a, e in zip(lo, hi)])
    v = float(np.mean((y[h:] - y[:h].mean()) ** 2))
    return dict(perm=D.mean(0) / v, sd=D.std(0) / v, tree=imp, oob=float(f.oob_score_), r2=1 - b / v)
