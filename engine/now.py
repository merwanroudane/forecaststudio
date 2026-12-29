"""Nowcasting with data of two frequencies and a ragged edge: vintages, bridge equations, MIDAS, dynamic factors, mixed-frequency VAR, learners, news.

Developed by Dr Merwan Roudane (merwanroudane920@gmail.com, https://github.com/merwanroudane).
"""
import numpy as np
import pandas as pd
from numba import njit
from scipy import linalg, optimize
from .base import ModelError

AGG = {"mean": "Mean of its periods", "sum": "Sum of its periods", "last": "Last period", "mm": "Growth over the same length: weights 1, 2, 3, 2, 1 (Mariano and Murasawa)"}


def aggw(kind, m):
    """Weights on the present and earlier high-frequency periods."""
    if kind == "mean":
        return np.full(m, 1 / m)
    if kind == "sum":
        return np.ones(m)
    if kind == "last":
        return np.array([1.])
    return np.r_[np.arange(1., m + 1), np.arange(m - 1., 0, -1)] / m


# ==================================================================== data and vintages
class Mixed:
    """Y: target, observed every m-th row; X: indicators in every row. Delays are read from the end of the file."""

    def __init__(self, y, X, names, delay=None, ydelay=0):
        y, X = np.asarray(y, float), np.asarray(X, float)
        P = np.flatnonzero(np.isfinite(y))
        if len(P) < 16:
            raise ModelError("The target needs at least 16 observed values.")
        g = np.bincount(np.diff(P)).argmax()
        if g < 2:
            raise ModelError("The target is observed as often as the indicators. Nowcasting needs a target of lower frequency, such as quarterly output with monthly indicators.")
        if np.any(np.diff(P) % g):
            raise ModelError("The target is not observed at regular distances.")
        self.m, self.y, self.X, self.names, self.P = int(g), y, X, list(names), P
        self.T, self.n = len(y), X.shape[1]
        if not np.isfinite(X).any(0).all():
            raise ModelError("An indicator has no values.")
        last = np.array([np.flatnonzero(np.isfinite(X[:, j]))[-1] for j in range(self.n)])
        self.now = self.T - 1
        self.delay = self.now - last if delay is None else np.asarray(delay, int)
        self.yd = int(ydelay) or int(np.clip(self.now - P[-1], 1, self.m))
        self.target = P[-1] + self.m                                           # the first period without a value
        self.steps = np.arange(-self.m + 1, max(self.yd, 1))                   # months relative to the end of the target period

    def vintage(self, t, q):
        """What was known at row t, for the target period that ends at row q."""
        R = max(t, q) + 1
        X = np.full((R, self.n), np.nan)
        k = min(self.T, R)
        X[:k] = self.X[:k]
        r = np.arange(R)
        for j in range(self.n):
            X[r > t - self.delay[j], j] = np.nan
        y = np.full(R, np.nan)
        k = min(k, max(t - self.yd + 1, 0))
        y[:k] = self.y[:k]
        y[q:] = np.nan
        return X, y


def standard(X):
    a, s = np.nanmean(X, 0), np.nanstd(X, 0)
    return a, np.where(s > 0, s, 1.)


def ols(X, y, lam=0.):
    X1 = np.column_stack([np.ones(len(X)), X])
    if len(y) < X1.shape[1] + 3:
        raise ModelError("Too few periods of the target for this equation.")
    R = np.eye(X1.shape[1]) * lam
    R[0, 0] = 0
    b = np.linalg.solve(X1.T @ X1 + R, X1.T @ y) if lam else np.linalg.lstsq(X1, y, rcond=None)[0]
    e = y - X1 @ b
    h = np.trace(np.linalg.solve(X1.T @ X1 + R + 1e-12 * np.eye(len(R)), X1.T @ X1))
    return b, e, np.sqrt(e @ e / max(len(y) - h, 1))


def arfill(x, R, pmax=6):
    """An indicator to row R by an autoregression with the order of the smallest BIC; gaps inside by interpolation."""
    k = np.flatnonzero(np.isfinite(x))
    z = np.interp(np.arange(k[0], k[-1] + 1), k, x[k])
    n = len(z)
    best = (np.inf,)
    pm = min(pmax, n // 6)
    for p in range(0, pm + 1):
        Z = np.column_stack([np.ones(n - pm)] + [z[pm - i:n - i] for i in range(1, p + 1)])
        b = np.linalg.lstsq(Z, z[pm:], rcond=None)[0]
        v = ((z[pm:] - Z @ b) ** 2).mean()
        c = np.log(max(v, 1e-300)) + (p + 1) * np.log(n - pm) / (n - pm)
        if c < best[0]:
            best = c, p, b
    p, b = best[1:]
    o = list(z)
    lo, hi = z.min() - np.ptp(z), z.max() + np.ptp(z)
    while len(o) + k[0] < R:
        o.append(float(np.clip(b[0] + sum(b[i] * o[-i] for i in range(1, p + 1)), lo, hi)))
    return np.r_[np.full(k[0], np.nan), o][:R]


# ==================================================================== weights of MIDAS
KIND = {"beta": "Beta, falling", "beta2": "Beta, free shape", "expal": "Exponential Almon", "almon": "Almon polynomial", "legendre": "Legendre polynomials", "step": "Steps", "free": "Unrestricted, U-MIDAS", "equal": "Equal weights"}


def wbeta(K, a, b):
    u = np.clip((np.arange(K) + .5) / K, 1e-6, 1 - 1e-6)
    w = u ** (a - 1) * (1 - u) ** (b - 1)
    return w / w.sum()


def wexp(K, a, b):
    k = np.arange(K, dtype=float)
    v = a * k / 10 + b * k ** 2 / 100
    w = np.exp(v - v.max())
    return w / w.sum()


def basis(kind, K, m):
    """Linear kinds: lags x K times this matrix gives the regressors."""
    k = np.arange(K, dtype=float)
    if kind == "free":
        return np.eye(K)
    if kind == "equal":
        return np.full((K, 1), 1 / K)
    if kind == "step":
        g = np.minimum(np.arange(K) // max(m, 1), 3)
        return np.array([(g == i) / max((g == i).sum(), 1) for i in range(g.max() + 1)]).T
    u = 2 * k / max(K - 1, 1) - 1
    d = min(3, K)
    return np.polynomial.legendre.legvander(u, d - 1) / K if kind == "legendre" else np.vander(k / max(K - 1, 1), d, increasing=True) / K


def lags(x, rows, d, K):
    """Rows x K matrix: x at row - d, row - d - 1, ..."""
    i = np.asarray(rows)[:, None] - d - np.arange(K)
    o = np.full(i.shape, np.nan)
    g = (i >= 0) & (i < len(x))
    o[g] = x[i[g]]
    return o


def fitmidas(kind, L, W, y, m):
    """One indicator: y on W (others, no constant) and weighted L. Returns weights times slope, constant and others, residuals, sd."""
    K = L.shape[1]
    q = W.shape[1]

    def lin(Z):
        b, e, s = ols(np.column_stack([W, Z]), y)
        return b, e, s
    if kind in ("beta", "beta2", "expal"):
        f = {"beta": lambda t: wbeta(K, 1., np.exp(t[0])), "beta2": lambda t: wbeta(K, np.exp(t[0]), np.exp(t[1])), "expal": lambda t: wexp(K, t[0], t[1])}[kind]
        G = {"beta": [(a,) for a in np.linspace(0, 3.5, 9)], "beta2": [(a, b) for a in np.linspace(0, 2, 5) for b in np.linspace(0, 3, 6)], "expal": [(a, b) for a in (-5, -2, 0, 2, 5) for b in (-20, -8, -3, -1, 0)]}[kind]
        X1 = np.column_stack([np.ones(len(y)), W])
        Qm, _ = np.linalg.qr(X1)
        yr, Lr = y - Qm @ (Qm.T @ y), L - Qm @ (Qm.T @ L)

        def ssr(t):
            z = Lr @ f(t)
            v = z @ z
            return yr @ yr - (z @ yr) ** 2 / v if v > 1e-12 else yr @ yr
        t = min(G, key=ssr)
        r = optimize.minimize(ssr, t, method="Nelder-Mead", options=dict(maxiter=60, xatol=1e-2, fatol=1e-6 * (yr @ yr)))
        lim = {"beta": lambda t: -1 <= t[0] <= 5, "beta2": lambda t: -1 <= min(t) and max(t) <= 5, "expal": lambda t: abs(t[0]) < 50 and -100 < t[1] <= .5}[kind]
        t = r.x if r.fun < ssr(t) and lim(r.x) else t
        w = f(t)
        b, e, s = lin((L @ w)[:, None])
        return w * b[-1], b[:1 + q], e, s
    B = basis(kind, K, m)
    b, e, s = lin(L @ B)
    return B @ b[1 + q:], b[:1 + q], e, s


# ==================================================================== equations for one date
def _known(M, X, y, q, lag=True):
    """Rows of the target with a value, and the distance to the last known target value."""
    rows = M.P[(M.P < q) & np.isfinite(y[M.P])] if len(y) > M.P[-1] else M.P[(M.P < min(q, len(y)))]
    rows = rows[np.isfinite(y[rows])]
    return rows, q - rows[-1]


def _ar(M, y, rows, q, p):
    """Own lags of the target at the distance that is known at q."""
    d = q - rows[-1]
    R = np.r_[rows, q]
    W = np.column_stack([lags(y, R, d + M.m * i, 1)[:, 0] for i in range(p)]) if p else np.zeros((len(R), 0))
    return W


def bridge(M, X, y, q, o):
    """Indicators to the end of the period, averaged over the period, then a regression."""
    rows, _ = _known(M, X, y, q)
    W = _ar(M, y, rows, q, o["ar"])
    a = aggw(o["agg"], M.m)
    Z = np.empty((len(rows) + 1, M.n))
    for j in range(M.n):
        x = arfill(X[:, j], q + 1, o["fill"]) if o["fill"] >= 0 else _hold(X[:, j], q + 1)
        Z[:, j] = lags(x, np.r_[rows, q], 0, len(a)) @ a
    return combine(M, W, [Z[:, [j]] for j in range(M.n)], y[rows], o, [n for n in M.names])


def _hold(x, R):
    v = pd.Series(np.r_[x[:R], np.full(max(R - len(x), 0), np.nan)]).ffill().to_numpy()
    return v


def combine(M, W, Zs, y, o, names):
    """Single equations and their weights, or one equation with a small penalty. The last row is the target period."""
    how = o["how"]
    F, S, E, B, use = [], [], [], [], []
    if how == "one":
        Z = np.column_stack(Zs)
        g = np.isfinite(np.column_stack([W, Z])).all(1)
        if not g[-1]:
            raise ModelError("An indicator has no value for the period of the nowcast.")
        g, D = g[:-1], np.column_stack([W, Z])
        a, s = D[:-1][g].mean(0), D[:-1][g].std(0)
        s = np.where(s > 0, s, 1)
        b, e, sd = ols((D[:-1][g] - a) / s, y[g], o["lam"])
        f = b[0] + (D[-1] - a) / s @ b[1:]
        return dict(f=float(f), sd=float(sd), b=pd.DataFrame({"Regressor": [f"Own lag {i + 1}" for i in range(W.shape[1])] + names, "Coefficient, standardised": b[1:]}), e=e, fit=np.r_[b[0] + (D[:-1] - a) / s @ b[1:]], single=None)
    for j, Z in enumerate(Zs):
        D = np.column_stack([W, Z])
        g = np.isfinite(D).all(1)
        if not g[-1] or g[:-1].sum() < D.shape[1] + 6:
            continue
        g = g[:-1]
        b, e, sd = ols(D[:-1][g], y[g])
        F.append(b[0] + D[-1] @ b[1:]), S.append(sd), use.append(j), B.append(b), E.append(np.where(g, y - b[0] - np.nan_to_num(D[:-1]) @ b[1:], np.nan))
    return weigh(F, S, E, y, use, names, how, [len(b) for b in B])


def weigh(F, S, E, y, use, names, how, kp):
    if not F:
        raise ModelError("No indicator is long enough for these equations.")
    F, S, E, n = np.array(F), np.array(S), np.array(E), len(y)
    if how == "best":
        w = (S == S.min()).astype(float)
    elif how == "mean":
        w = np.ones(len(F))
    elif how == "bic":
        b = n * np.log(S ** 2) + np.array(kp) * np.log(n)
        w = np.exp(-.5 * (b - b.min()))
    else:
        w = 1 / S ** 2
    w /= w.sum()
    e = np.nansum(w[:, None] * E, 0) / np.sum(w[:, None] * np.isfinite(E), 0).clip(1e-12)
    T = pd.DataFrame({"Indicator": [names[j] for j in use], "Nowcast of its equation": F, "Standard error": S, "Weight, %": 100 * w})
    return dict(f=float(w @ F), sd=float(np.sqrt(np.nanmean(e ** 2) * n / max(n - np.mean(kp), 1))), single=T, e=e, fit=y - e, b=None)


def midas(M, X, y, q, o):
    """Direct equations: each indicator from its last known value backwards."""
    rows, _ = _known(M, X, y, q)
    W = _ar(M, y, rows, q, o["ar"])
    R = np.r_[rows, q]
    Ls, ds = [], []
    for j in range(M.n):
        k = np.flatnonzero(np.isfinite(X[:q + 1, j]))[-1]
        ds.append(q - k)
        Ls.append(lags(X[:, j], R, q - k, o["K"]))
    if o["how"] in ("sgl", "ridge"):
        return sglasso(M, W, Ls, y[rows], o)
    F, S, E, use, C, kp = [], [], [], [], {}, []
    for j, L in enumerate(Ls):
        D = np.column_stack([W, L])
        g = np.isfinite(D).all(1)
        if not g[-1] or g[:-1].sum() < 14 + W.shape[1]:
            continue
        g = g[:-1]
        try:
            w, b, e, s = fitmidas(o["kind"], L[:-1][g], W[:-1][g], y[rows][g], M.m)
        except (ModelError, np.linalg.LinAlgError):
            continue
        F.append(b[0] + W[-1] @ b[1:] + L[-1] @ w), S.append(s), use.append(j), kp.append(len(b) + 2)
        v = np.full(len(rows), np.nan)
        v[g] = e
        E.append(v)
        C[M.names[j]] = (ds[j], w)
    r = weigh(F, S, E, y[rows], use, M.names, o["how"], kp)
    r["w"] = C
    return r


def sglasso(M, W, Ls, y, o):
    """Sparse-group LASSO on Legendre polynomials of the lags (Babii, Ghysels and Striaukas 2022), or ridge. Penalty by blocks in time."""
    B = basis("legendre" if o["kind"] in ("beta", "beta2", "expal", "legendre") else o["kind"], o["K"], M.m)
    Z = np.column_stack([W] + [L @ B for L in Ls])
    G = np.r_[np.full(W.shape[1], -1), np.repeat(np.arange(M.n), B.shape[1])]
    g = np.isfinite(Z).all(1)
    if not g[-1]:
        raise ModelError("An indicator has no value for the period of the nowcast.")
    g = g[:-1]
    a, s = Z[:-1][g].mean(0), Z[:-1][g].std(0)
    s = np.where(s > 1e-12, s, 1)
    A, v = (Z[:-1][g] - a) / s, y[g]
    z = (Z[-1] - a) / s
    n = len(v)
    if n < 16:
        raise ModelError("Too few periods of the target.")
    al = o["alpha"]
    fit = (lambda A, v, l: np.linalg.solve(A.T @ A / len(v) + l * np.eye(A.shape[1]), A.T @ (v - v.mean()) / len(v))) if o["how"] == "ridge" else (lambda A, v, l: _sgl(A, v - v.mean(), G.astype(np.int64), l, al))
    top = np.abs(A.T @ (v - v.mean())).max() / n
    Ls_ = top * np.geomspace(1, .02, 14) * (10 if o["how"] == "ridge" else 1)
    cut = [n * k // 6 for k in (3, 4, 5, 6)]
    cv = np.zeros(len(Ls_))
    for i in range(3):
        tr, te = slice(0, cut[i]), slice(cut[i], cut[i + 1])
        for k, l in enumerate(Ls_):
            b = fit(A[tr], v[tr], l)
            cv[k] += ((v[te] - v[tr].mean() - A[te] @ b) ** 2).sum()
    l = Ls_[int(np.argmin(cv))]
    b = fit(A, v, l)
    e = v - v.mean() - A @ b
    k = int((np.abs(b) > 1e-9).sum()) if o["how"] == "sgl" else np.trace(np.linalg.solve(A.T @ A / n + l * np.eye(A.shape[1]), A.T @ A / n))
    c = np.array([(z[G == j] * b[G == j]).sum() for j in range(M.n)])
    T = pd.DataFrame({"Indicator": M.names, "Contribution to the nowcast": c, "Size of its coefficients": [np.sqrt((b[G == j] ** 2).sum()) for j in range(M.n)]})
    E = np.full(len(y), np.nan)
    E[g] = e
    return dict(f=float(v.mean() + z @ b), sd=float(np.sqrt(e @ e / max(n - k - 1, 1))), single=None, b=T, e=E, fit=y - E, w={M.names[j]: (0, B @ (b / s)[G == j]) for j in range(M.n)}, cv=(Ls_, np.sqrt(cv / (n - cut[0]))))


@njit(cache=True)
def _sgl(A, v, G, lam, al):
    """Proximal gradient with groups; group -1 has no penalty."""
    n, p = A.shape
    S = A.T @ A / n
    c = A.T @ v / n
    x = np.ones(p)
    for _ in range(60):
        x = S @ x
        x /= np.sqrt((x ** 2).sum()) + 1e-300
    L = (x @ (S @ x)) * 1.05 + 1e-9
    b, z, t = np.zeros(p), np.zeros(p), 1.
    ng = G.max() + 1
    for it in range(3000):
        u = z - (S @ z - c) / L
        new = u.copy()
        for g in range(ng):
            s, k = 0., 0
            for j in range(p):
                if G[j] == g:
                    k += 1
                    a = abs(u[j]) - al * lam / L
                    new[j] = np.sign(u[j]) * a if a > 0 else 0.
                    s += new[j] ** 2
            s = np.sqrt(s)
            f = max(0., 1 - (1 - al) * lam * np.sqrt(k) / L / s) if s > 0 else 0.
            for j in range(p):
                if G[j] == g:
                    new[j] *= f
        t2 = (1 + np.sqrt(1 + 4 * t * t)) / 2
        z = new + (t - 1) / t2 * (new - b)
        d = np.abs(new - b).max()
        b, t = new, t2
        if d < 1e-7:
            break
    return b


# ==================================================================== learners
LRN = {"ridge": "Ridge regression", "enet": "Elastic net", "pcr": "Principal components", "tprf": "Three-pass filter (Kelly and Pruitt)", "pls": "Partial least squares", "rf": "Random forest", "extra": "Extra trees", "gbm": "Gradient boosting", "svr": "Support vector regression", "gp": "Gaussian process", "knn": "Nearest neighbours", "mlp": "Neural networks", "stack": "Mean of ridge, components, forest and support vectors"}


def features(M, X, y, q, o):
    rows, _ = _known(M, X, y, q)
    R = np.r_[rows, q]
    C, N = [_ar(M, y, rows, q, o["ar"])], [f"Own lag {i + 1}" for i in range(o["ar"])]
    for j in range(M.n):
        k = np.flatnonzero(np.isfinite(X[:q + 1, j]))[-1]
        L = lags(X[:, j], R, q - k, o["K"])
        if o["feat"] == "block":                                               # last value, mean of a period, mean of the one before
            a = min(M.m, o["K"])
            L = np.column_stack([L[:, 0], L[:, :a].mean(1)] + ([L[:, a:2 * a].mean(1)] if o["K"] >= 2 * a else []))
            N += [f"{M.names[j]}: last", f"{M.names[j]}: mean of {a}"] + ([f"{M.names[j]}: mean before"] if o["K"] >= 2 * a else [])
        else:
            N += [f"{M.names[j]}: {i} before the last" if i else f"{M.names[j]}: last" for i in range(o["K"])]
        C.append(L)
    return rows, np.column_stack(C), N


def fitml(k, A, v, seed, o):
    """A, v standardised. Returns predict."""
    import warnings
    from sklearn import ensemble, gaussian_process as gpm, linear_model as lm, neighbors, svm
    n, p = A.shape
    if k == "stack":
        f = [fitml(q, A, v, seed, o) for q in ("ridge", "pcr", "rf", "svr")]
        return lambda Z: np.mean([g(Z) for g in f], 0)
    if k == "pcr":
        U, s, V = np.linalg.svd(A, full_matrices=False)
        r = min(o["comp"], n // 6, len(s))
        F = A @ V[:r].T
        b = np.linalg.lstsq(F, v, rcond=None)[0]
        return lambda Z: Z @ V[:r].T @ b
    if k == "tprf":
        px, e, W = [], v.copy(), []
        for _ in range(min(o["comp"], 3)):                                     # automatic proxies
            ph = A.T @ (e - e.mean()) / ((e - e.mean()) ** 2).sum()
            W.append(ph / max(ph @ ph, 1e-300))
            F = np.column_stack([np.ones(n)] + [A @ w for w in W])
            b = np.linalg.lstsq(F, v, rcond=None)[0]
            e = v - F @ b
        return lambda Z: np.column_stack([np.ones(len(Z))] + [Z @ w for w in W]) @ b
    if k == "pls":
        from sklearn.cross_decomposition import PLSRegression
        m = PLSRegression(min(o["comp"], p, n // 6)).fit(A, v)
        return lambda Z: np.ravel(m.predict(Z))
    ts = [(np.arange(c), np.arange(c, d)) for c, d in zip([n // 2, n * 2 // 3, n * 5 // 6], [n * 2 // 3, n * 5 // 6, n])]
    m = {"ridge": lambda: lm.RidgeCV(np.geomspace(.1, 3000, 16)), "enet": lambda: lm.ElasticNetCV(l1_ratio=[.2, .6, 1], n_alphas=20, cv=ts, max_iter=4000), "rf": lambda: ensemble.RandomForestRegressor(o["trees"], min_samples_leaf=3, max_features=.4, random_state=seed),
         "extra": lambda: ensemble.ExtraTreesRegressor(o["trees"], min_samples_leaf=3, max_features=.5, random_state=seed), "gbm": lambda: ensemble.GradientBoostingRegressor(n_estimators=o["trees"], max_depth=2, learning_rate=.05, subsample=.7, max_features=.4, random_state=seed),
         "svr": lambda: svm.SVR(C=1., epsilon=.1, gamma=1 / (2 * p)), "knn": lambda: neighbors.KNeighborsRegressor(min(7, n // 4), weights="distance"),
         "gp": lambda: gpm.GaussianProcessRegressor(gpm.kernels.DotProduct(1.) + gpm.kernels.RBF(np.sqrt(p) * 2) + gpm.kernels.WhiteKernel(.5), random_state=seed)}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if k == "mlp":
            from sklearn.neural_network import MLPRegressor
            N = [MLPRegressor(hidden_layer_sizes=(6,), activation="tanh", solver="lbfgs", alpha=5., max_iter=200, random_state=seed + i).fit(A, v) for i in range(5)]
            return lambda Z: np.mean([q.predict(Z) for q in N], 0)
        q = m[k]().fit(A, v)
    return lambda Z: np.ravel(q.predict(Z))


def learn(M, X, y, q, o):
    rows, D, N = features(M, X, y, q, o)
    g = np.isfinite(D[:-1]).all(1)
    ok = np.isfinite(D[-1])
    D = D[:, ok]
    N = [a for a, b in zip(N, ok) if b]
    g = np.isfinite(D[:-1]).all(1)
    A, v = D[:-1][g], y[rows][g]
    if len(v) < 16:
        raise ModelError("Too few periods of the target.")
    a, s = A.mean(0), A.std(0)
    s = np.where(s > 0, s, 1)
    c, d = v.mean(), v.std() or 1.
    f = fitml(o["learner"], (A - a) / s, (v - c) / d, o.get("seed", 1), o)
    p = lambda Z: c + d * f((Z - a) / s)
    E = np.full(len(rows), np.nan)
    E[g] = v - p(A)
    return dict(f=float(p(D[[-1]])[0]), sd=float(np.nanstd(E)), e=E, fit=y[rows] - E, b=None, single=None, pred=p, D=D, N=N, y=y[rows])


# ==================================================================== state space with missing values
@njit(cache=True)
def kalman(Y, C, R, A, Q, s0, P0, full):
    """Filter and smoother without inverses of predicted covariances. Rows of Y may have any missing values. R: variances of the measurement errors."""
    T, n = Y.shape
    k = A.shape[0]
    a, P = s0.copy(), P0.copy()
    As, Ps, Lm, rv, Nv = np.empty((T, k)), np.empty((T, k, k)), np.empty((T, k, k)), np.empty((T, k)), np.empty((T, k, k))
    ll = 0.
    for t in range(T):
        As[t], Ps[t] = a, P
        o = np.flatnonzero(np.isfinite(Y[t]))
        if len(o):
            Co = C[o]
            G = P @ Co.T
            F = Co @ G
            for i in range(len(o)):
                F[i, i] += R[o[i]]
            v = Y[t][o] - Co @ a
            Fi = np.linalg.inv((F + F.T) / 2)
            ll -= .5 * (len(o) * 1.8378770664093453 + np.log(np.abs(np.linalg.det(F)) + 1e-300) + v @ (Fi @ v))
            K = G @ Fi
            rv[t] = Co.T @ (Fi @ v)
            Nv[t] = Co.T @ Fi @ Co
            a = a + K @ v
            I = np.eye(k) - K @ Co
            P = P - K @ G.T
            Lm[t] = A @ I
        else:
            rv[t] = 0
            Nv[t] = 0
            Lm[t] = A
        a = A @ a
        P = A @ P @ A.T + Q
        P = (P + P.T) / 2
    S = np.empty((T, k))
    V, W = (np.empty((T, k, k)), np.empty((T, k, k))) if full else (np.empty((1, k, k)), np.empty((1, k, k)))
    r, N = np.zeros(k), np.zeros((k, k))
    for t in range(T - 1, -1, -1):
        if full and t < T - 1:                                                 # Cov(s[t+1], s[t])
            W[t + 1] = (np.eye(k) - Ps[t + 1] @ N) @ Lm[t] @ Ps[t]
        r = rv[t] + Lm[t].T @ r
        N = Nv[t] + Lm[t].T @ N @ Lm[t]
        S[t] = As[t] + Ps[t] @ r
        if full:
            V[t] = Ps[t] - Ps[t] @ N @ Ps[t]
    return ll, S, V, W


def lyap(A, Q):
    if np.abs(np.linalg.eigvals(A)).max() < .999:
        try:
            P = linalg.solve_discrete_lyapunov(A, Q)
            return (P + P.T) / 2 + 1e-9 * np.eye(len(A))
        except (np.linalg.LinAlgError, ValueError):
            pass
    return np.eye(len(A)) * 10 * max(np.diag(Q).max(), 1e-6)


class Dfm:
    """Dynamic factor model with two frequencies and missing values, by the EM algorithm (Doz, Giannone and Reichlin 2012; Bańbura and Modugno 2014)."""

    def __init__(self, X, y, w, r=1, p=2, idio="iid", it=60, tol=1e-5, start=None):
        self.r, self.p, self.w, self.idio = r, p, np.asarray(w, float), idio
        self.L = max(p, len(w))
        self.n = X.shape[1]
        self.ax, self.sx = standard(X)
        self.ay, self.sy = np.nanmean(y), np.nanstd(y) or 1.
        Y = self.std(X, y)
        if start is None:
            Z = np.where(np.isfinite(Y[:, :-1]), Y[:, :-1], 0)
            U, s, V = np.linalg.svd(Z, full_matrices=False)
            F = Z @ V[:r].T
            F = F / F.std(0)
            lam = np.linalg.lstsq(F, Z, rcond=None)[0].T
            A, Qv = self._var(F)
            Fw = sum(self.w[i] * np.r_[np.zeros((i, r)), F[:len(F) - i]] for i in range(len(self.w)))
            g = np.isfinite(Y[:, -1])
            ly = np.linalg.lstsq(Fw[g], Y[g, -1], rcond=None)[0]
            R = np.r_[np.maximum(np.nanvar(Y[:, :-1] - F @ lam.T, 0), .02), max(np.var(Y[g, -1] - Fw[g] @ ly), .02)]
            al = np.full(self.n, .2)
        else:
            lam, ly, A, Qv, R, al = (np.copy(q) for q in start.par)
        self.par = lam, ly, A, Qv, R, al
        self.trace = []
        for i in range(it):
            ll = self._em(Y)
            self.trace.append(ll)
            if i > 3 and abs(ll - self.trace[-2]) < tol * abs(ll):
                break
        self.ll = self.trace[-1] if self.trace else np.nan

    def std(self, X, y):
        return np.column_stack([(X - self.ax) / self.sx, (y - self.ay) / self.sy])

    def _var(self, F):
        p = self.p
        Z = np.column_stack([F[p - i:len(F) - i] for i in range(1, p + 1)])
        B = np.linalg.lstsq(Z, F[p:], rcond=None)[0].T
        e = F[p:] - Z @ B.T
        return B, np.atleast_2d(np.cov(e.T)) + 1e-6 * np.eye(self.r)

    def system(self):
        lam, ly, A, Qv, R, al = self.par
        r, L, n = self.r, self.L, self.n
        k = r * L + (n if self.idio == "ar" else 0)
        C, T, Q = np.zeros((n + 1, k)), np.zeros((k, k)), np.zeros((k, k))
        C[:n, :r] = lam
        for i, v in enumerate(self.w):
            C[n, r * i:r * (i + 1)] = v * ly
        T[:r, :r * self.p] = A
        T[r:r * L, :r * (L - 1)] = np.eye(r * (L - 1))
        Q[:r, :r] = Qv
        H = R.copy()
        if self.idio == "ar":
            C[:n, r * L:] = np.eye(n)
            T[r * L:, r * L:] = np.diag(al)
            Q[r * L:, r * L:] = np.diag(R[:n])
            H[:n] = 1e-4
        return C, H, T, Q

    def smooth(self, Y, full=True):
        C, H, T, Q = self.system()
        k = len(T)
        return kalman(Y, C, H, T, Q, np.zeros(k), lyap(T, Q), full)

    def _em(self, Y):
        r, p, L, n = self.r, self.p, self.L, self.n
        ll, S, V, W = self.smooth(Y)
        lam, ly, A, Qv, R, al = self.par
        T = len(Y)
        rp = r * p
        S11 = S[1:, :r].T @ S[1:, :r] + V[1:, :r, :r].sum(0)
        S10 = S[1:, :r].T @ S[:-1, :rp] + W[1:, :r, :rp].sum(0)
        S00 = S[:-1, :rp].T @ S[:-1, :rp] + V[:-1, :rp, :rp].sum(0)
        A = np.linalg.solve(S00 + 1e-8 * np.eye(rp), S10.T).T
        Qv = (S11 - A @ S10.T) / (T - 1)
        Qv = (Qv + Qv.T) / 2 + 1e-8 * np.eye(r)
        lam, R, al = lam.copy(), R.copy(), al.copy()
        for i in range(n):
            g = np.isfinite(Y[:, i])
            M = S[g, :r].T @ S[g, :r] + V[g][:, :r, :r].sum(0)
            if self.idio == "ar":
                j = r * L + i
                c = S[g, :r].T @ Y[g, i] - S[g, :r].T @ S[g, j] - V[g][:, :r, j].sum(0)
                lam[i] = np.linalg.solve(M, c)
                e0, e1 = S[:-1, j] @ S[:-1, j] + V[:-1, j, j].sum(), S[1:, j] @ S[:-1, j] + W[1:, j, j].sum()
                e2 = S[1:, j] @ S[1:, j] + V[1:, j, j].sum()
                al[i] = np.clip(e1 / e0, -.98, .98)
                R[i] = max((e2 - 2 * al[i] * e1 + al[i] ** 2 * e0) / (T - 1), 1e-4)
            else:
                lam[i] = np.linalg.solve(M, S[g, :r].T @ Y[g, i])
                e = Y[g, i] - S[g, :r] @ lam[i]
                R[i] = max((e @ e + np.einsum("i,tij,j->", lam[i], V[g][:, :r, :r], lam[i])) / g.sum(), 1e-4)
        g = np.isfinite(Y[:, n])
        K = np.zeros((r, r * L))
        for i, v in enumerate(self.w):
            K[:, r * i:r * (i + 1)] = v * np.eye(r)
        Sy, Vy = S[g, :r * L] @ K.T, K @ V[g][:, :r * L, :r * L] @ K.T
        ly = np.linalg.solve(Sy.T @ Sy + Vy.sum(0), Sy.T @ Y[g, n])
        e = Y[g, n] - Sy @ ly
        R[n] = max((e @ e + np.einsum("i,tij,j->", ly, Vy, ly)) / g.sum(), 1e-4)
        self.par = lam, ly, A, Qv, R, al
        return ll

    def now(self, X, y, rows):
        """Mean and sd of the target at these rows, factors, and the filled panel."""
        Y = self.std(X, y)
        ll, S, V, _ = self.smooth(Y)
        C, H, *_ = self.system()
        f = S @ C.T
        v = np.array([C[-1] @ V[t] @ C[-1] + H[-1] for t in rows])
        fx = self.ax + self.sx * f[:, :-1]
        return self.ay + self.sy * f[rows, -1], self.sy * np.sqrt(np.maximum(v, 0)), S[:, :self.r], fx, V[:, :self.r, :self.r]


def nfac(X, kmax=5):
    """Bai and Ng (2002) criteria on the filled standardised panel."""
    a, s = standard(X)
    Z = np.where(np.isfinite(X), (X - a) / s, 0)
    T, n = Z.shape
    d = np.linalg.svd(Z, compute_uv=False) ** 2 / (n * T)
    k = np.arange(0, min(kmax, n - 1) + 1)
    V = np.array([d[i:].sum() for i in k])
    c = (n + T) / (n * T)
    return pd.DataFrame({"Factors": k, "Share of the variance, %": 100 * (1 - V / d.sum()), "ICp1": np.log(V) + k * c * np.log(1 / c), "ICp2": np.log(V) + k * c * np.log(min(n, T)), "ICp3": np.log(V) + k * np.log(min(n, T)) / min(n, T)})


def dfm(M, X, y, q, o, state=None):
    k = np.isfinite(X).any(1) | np.isfinite(y)
    i0 = int(np.argmax(k))
    f = Dfm(X[i0:], y[i0:], aggw(o["agg"], M.m), o["r"], o["p"], o["idio"], o["it"]) if state is None else state
    v, s, F, fx, VF = f.now(X, y, [q])
    return dict(f=float(v[0]), sd=float(s[0]), model=f, F=F, fx=fx, VF=VF)


def news(f, X0, y0, X1, y1, q, names):
    """Nowcast before and after a release, split into the surprises (Bańbura and Modugno 2014). Later corrections of old values are a line of their own."""
    R = max(len(X0), len(X1))
    pad = lambda v: np.r_[v, np.full((R - len(v),) + v.shape[1:], np.nan)]
    X0, X1, y0, y1 = pad(X0), pad(X1), pad(y0), pad(y1)
    A, B = np.column_stack([X0, y0]), np.column_stack([X1, y1])
    old = f.now(A[:, :-1], A[:, -1], [q])[0][0]
    C = np.where(np.isfinite(A), B, np.nan)                                    # old coverage, corrected values
    rev = f.now(C[:, :-1], C[:, -1], [q])[0][0]
    new = np.argwhere(np.isfinite(B) & ~np.isfinite(A))
    fx = f.now(C[:, :-1], C[:, -1], np.arange(R))
    E = np.column_stack([fx[3], fx[0]])
    D = C.copy()
    for t, j in new:
        D[t, j] = E[t, j]
    base = f.now(D[:, :-1], D[:, -1], [q])[0][0]
    out = []
    for t, j in new:
        G = D.copy()
        sc = (np.r_[f.sx, f.sy])[j]
        G[t, j] += sc
        b = (f.now(G[:, :-1], G[:, -1], [q])[0][0] - base) / sc
        out.append((int(t), int(j), E[t, j], B[t, j], B[t, j] - E[t, j], b, b * (B[t, j] - E[t, j])))
    end = f.now(B[:, :-1], B[:, -1], [q])[0][0]
    return old, rev, end, pd.DataFrame(out, columns=["row", "col", "Expected", "Released", "Surprise", "Weight", "Effect"])


# ==================================================================== mixed-frequency VAR
class MfVar:
    """Monthly VAR with a latent monthly target. Minnesota prior; the mode by EM, or draws by Gibbs sampling (Schorfheide and Song 2015)."""

    def __init__(self, X, y, w, p=3, tight=.2, decay=1., it=25, draws=0, burn=100, seed=1, own=0., cb=None):
        self.p, self.w, self.n = p, np.asarray(w, float), X.shape[1] + 1
        self.L = max(p, len(w))
        self.ax, self.sx = standard(X)
        self.ay, self.sy = np.nanmean(y), np.nanstd(y) or 1.
        sw = self.w.sum()
        self.k0 = sw
        Y = self.std(X, y)
        n, L = self.n, self.L
        D = [np.zeros(1 + n * p)]                                              # prior as weights on the coefficients (variables are standardised)
        l = np.repeat(np.arange(1, p + 1), n)
        self.pr = np.r_[1e-4, (l ** decay / tight) ** 2]
        self.b0 = np.zeros((1 + n * p, n))
        for j in range(n):
            self.b0[1 + j, j] = own
        z = np.where(np.isfinite(Y), Y, 0.)
        k = np.flatnonzero(np.isfinite(Y[:, -1]))
        z[:, -1] = np.interp(np.arange(len(Y)), k, Y[k, -1])
        self.B, self.S = self._reg(z)
        self.trace = []
        for _ in range(it):
            ll, S, V, W = self._smooth(Y)
            self._m(S, V, W)
            self.trace.append(ll)
            if len(self.trace) > 3 and abs(ll - self.trace[-2]) < 1e-5 * abs(ll):
                break
        self.draws = []
        if draws:
            r = np.random.default_rng(seed)
            for i in range(burn + draws):
                Z = self._sim(Y, r)
                self._post(Z, r)
                if i >= burn:
                    self.draws.append((self.B.copy(), self.S.copy()))
                if cb and i % 10 == 0:
                    cb(i / (burn + draws))
            self.B, self.S = np.mean([d[0] for d in self.draws], 0), np.mean([d[1] for d in self.draws], 0)

    def std(self, X, y):
        return np.column_stack([(X - self.ax) / self.sx, (y - self.ay) / self.sy])

    def _reg(self, z):
        p, T = self.p, len(z)
        Z = np.column_stack([np.ones(T - p)] + [z[p - i:T - i] for i in range(1, p + 1)])
        B = np.linalg.solve(Z.T @ Z + np.diag(self.pr), Z.T @ z[p:] + self.pr[:, None] * self.b0)
        e = z[p:] - Z @ B
        return B, (e.T @ e + .1 * np.eye(self.n)) / (T - p + 2)

    def system(self, B=None, S=None):
        B, S = (self.B, self.S) if B is None else (B, S)
        n, L, p = self.n, self.L, self.p
        k = n * L + 1                                                          # the last state is the constant
        T, Q, C = np.zeros((k, k)), np.zeros((k, k)), np.zeros((n, k))
        T[:n, :n * p] = B[1:].T
        T[:n, -1] = B[0]
        T[n:n * L, :n * (L - 1)] = np.eye(n * (L - 1))
        T[-1, -1] = 1
        Q[:n, :n] = S
        C[:n - 1, :n - 1] = np.eye(n - 1)
        for i, v in enumerate(self.w):
            C[n - 1, n * i + n - 1] = v / self.k0
        return C, np.r_[np.full(n - 1, 1e-6), 1e-6], T, Q

    def _init(self, T, Q):
        k = len(T)
        s = np.zeros(k)
        s[-1] = 1
        P = np.zeros((k, k))
        P[:-1, :-1] = np.eye(k - 1) * 2
        return s, P

    def _smooth(self, Y, full=True, B=None, S=None):
        C, H, T, Q = self.system(B, S)
        s, P = self._init(T, Q)
        return kalman(Y, C, H, T, Q, s, P, full)

    def _m(self, S, V, W):
        n, p = self.n, self.p
        a = np.r_[len(S[0]) - 1, np.arange(n * p)]
        S00 = S[:-1][:, a].T @ S[:-1][:, a] + V[:-1][:, a][:, :, a].sum(0)
        S10 = S[1:, :n].T @ S[:-1][:, a] + W[1:][:, :n][:, :, a].sum(0)
        S11 = S[1:, :n].T @ S[1:, :n] + V[1:, :n, :n].sum(0)
        G = np.diag(self.pr)
        B = np.linalg.solve(S00 + G, S10.T + self.pr[:, None] * self.b0)
        D = B - self.b0
        E = S11 - B.T @ S10.T - S10 @ B + B.T @ S00 @ B + D.T @ G @ D + .1 * np.eye(n)
        self.B, self.S = B, (E + E.T) / 2 / (len(S) + 1)

    def _sim(self, Y, r):
        """Durbin and Koopman (2002): a draw of the states."""
        C, H, T, Q = self.system()
        k, n = len(T), self.n
        s0, P0 = self._init(T, Q)
        L_ = np.linalg.cholesky(self.S + 1e-10 * np.eye(n))
        s = s0 + np.sqrt(np.diag(P0)) * r.standard_normal(k)
        X = np.empty((len(Y), k))
        e = r.standard_normal((len(Y), n)) @ L_.T
        for t in range(len(Y)):
            X[t] = s
            s = T @ s
            s[:n] += e[t]
        Yp = X @ C.T + r.standard_normal(Y.shape) * np.sqrt(H)
        D = np.where(np.isfinite(Y), Y - Yp, np.nan)
        s1 = s0.copy()
        s1[:] = 0                                                              # the constant state cancels in the difference
        P1 = P0
        _, S, _, _ = kalman(D, C, H, T, Q, s1, P1, False)
        return (X + S)[:, :n]

    def _post(self, z, r):
        from scipy.stats import invwishart
        p, T, n = self.p, len(z), self.n
        Z = np.column_stack([np.ones(T - p)] + [z[p - i:T - i] for i in range(1, p + 1)])
        K = Z.T @ Z + np.diag(self.pr)
        B = np.linalg.solve(K, Z.T @ z[p:] + self.pr[:, None] * self.b0)
        e = z[p:] - Z @ B
        D = B - self.b0
        S = e.T @ e + D.T @ (self.pr[:, None] * D) + .1 * np.eye(n)
        self.S = np.atleast_2d(invwishart.rvs(T - p + n + 2, (S + S.T) / 2, random_state=r))
        L1 = np.linalg.cholesky(np.linalg.inv(K) + 1e-12 * np.eye(len(K)))
        self.B = B + L1 @ r.standard_normal(B.shape) @ np.linalg.cholesky(self.S).T

    def now(self, X, y, rows, r=None):
        """Mean and sd at the rows; with draws the parameters are uncertain too. Also the monthly path of the target."""
        Y = self.std(X, y)
        C, *_ = self.system()
        if self.draws and r is not None:
            G = []
            for B, S in self.draws[:: max(1, len(self.draws) // 150)]:
                _, s, V, _ = self._smooth(Y, True, B, S)
                G.append([s[t] @ C[-1] + np.sqrt(max(C[-1] @ V[t] @ C[-1], 0)) * r.standard_normal(20) for t in rows])
            G = self.ay + self.sy * np.transpose(G, (1, 0, 2)).reshape(len(rows), -1)
        else:
            G = None
        _, s, V, _ = self._smooth(Y)
        v = np.array([C[-1] @ V[t] @ C[-1] for t in rows])
        n = self.n
        path = self.ay / self.k0 + self.sy * s[:, n - 1] / self.k0 if False else self.ay + self.sy * s[:, n - 1]
        sd = self.sy * np.sqrt(np.maximum(V[:, n - 1, n - 1], 0))
        return self.ay + self.sy * s[rows] @ C[-1], self.sy * np.sqrt(np.maximum(v, 0)), G, path, sd, self.ax + self.sx * s[:, :n - 1]


def mfvar(M, X, y, q, o, state=None):
    f = MfVar(X, y, aggw(o["agg"], M.m), o["p"], o["tight"], it=o["it"]) if state is None else state
    v, s, *_ = f.now(X, y, [q])
    return dict(f=float(v[0]), sd=float(s[0]), model=f)


# ==================================================================== benchmarks and evaluation
def arq(M, X, y, q, o):
    """Autoregression of the target alone, with the values known at the date."""
    rows, d = _known(M, X, y, q)
    W = _ar(M, y, rows, q, o.get("ar") or 1)
    g = np.isfinite(W[:-1]).all(1)
    b, e, s = ols(W[:-1][g], y[rows][g])
    return dict(f=float(b[0] + W[-1] @ b[1:]), sd=float(s))


def meanq(M, X, y, q, o):
    rows, _ = _known(M, X, y, q)
    v = y[rows]
    return dict(f=float(v.mean()), sd=float(v.std() * np.sqrt(1 + 1 / len(v))))


BASE = {"AR of the target": arq, "Mean of the past": meanq}
FN = {"bridge": bridge, "midas": midas, "learn": learn, "dfm": dfm, "mfvar": mfvar}


def evaluate(M, kinds, k=16, cb=None, every=4):
    """Pseudo-real-time nowcasts of the last k known periods at every step of the calendar. kinds: name -> (function, options). Models with a state are estimated again every few periods, always with data known at the date."""
    Q = M.P[-k:]
    Q = Q[Q > M.P[13]]
    if len(Q) < 4:
        raise ModelError("Too few periods of the target for an evaluation.")
    A = M.y[Q]
    R = {n: np.full((len(Q), len(M.steps)), np.nan) for n in kinds}
    SD = {n: R[n].copy() for n in kinds}
    st = {}
    tot = len(Q) * len(kinds)
    c = 0
    for n, (f, o) in kinds.items():
        fn = FN.get(f, f)
        for i, q in enumerate(Q):
            for j, v in enumerate(M.steps):
                X, y = M.vintage(q + v, q)
                try:
                    if f in ("dfm", "mfvar"):
                        if (i % every == 0 and j == 0) or n not in st:
                            st[n] = fn(M, X, y, q, o)["model"]
                        r = fn(M, X, y, q, o, st[n])
                    else:
                        r = fn(M, X, y, q, o)
                    R[n][i, j], SD[n][i, j] = r["f"], r["sd"]
                except (ModelError, np.linalg.LinAlgError, ValueError):
                    pass
            c += 1
            if cb:
                cb(c / tot)
    return Q, A, R, SD


# ==================================================================== temporal disaggregation
DIS = {"chow": "Chow and Lin: errors AR(1)", "fern": "Fernandez: errors are a random walk", "litt": "Litterman: random walk with AR(1) steps", "ssc": "Santos Silva and Cardoso: dynamic", "dent": "Denton: smallest changes", "dentp": "Denton, proportional (Cholette)", "unif": "Spread evenly", "bfl": "Boot, Feibes and Lisman: smooth, no indicator", "spline": "Cubic spline"}


def conv(n, T, m, off, kind):
    """n low-frequency values from T high-frequency ones; the i-th period ends at off + i m."""
    C = np.zeros((n, T))
    for i in range(n):
        e = off + i * m
        if kind == "last":
            C[i, e] = 1
        elif kind == "first":
            C[i, e - m + 1] = 1
        else:
            C[i, e - m + 1:e + 1] = 1 / m if kind == "mean" else 1
    return C


def disagg(yl, X, m, off, T, agg="sum", how="chow", est="ml", d=1, rho=None):
    """High-frequency series that adds up exactly to yl. X: T x k indicators (without constant) or None. Also standard errors for the regression methods."""
    n = len(yl)
    C = conv(n, T, m, off, agg)
    yl = np.asarray(yl, float)
    one = np.ones((T, 1))
    out = {}
    if how in ("unif", "spline", "bfl", "dent", "dentp"):
        if how == "dentp" and (X is None or (np.abs(X[:, 0]) < 1e-12).any()):
            raise ModelError("The proportional method needs an indicator without zeros.")
        p = np.zeros(T) if how in ("bfl", "unif") or X is None else X[:, 0].copy()
        if how in ("dent", "dentp") and X is not None and how == "dent":
            b = np.linalg.lstsq(np.column_stack([C @ one, C @ p]), yl, rcond=None)[0]   # indicator on the scale of the target
            p = b[0] + b[1] * p
        if how == "unif":
            v = np.empty(T)
            v[:] = np.nan
            for i in range(n):
                v[off + i * m - m + 1:off + i * m + 1] = yl[i] / (m if agg == "sum" else 1)
            v = pd.Series(v).ffill().bfill().to_numpy()
            return dict(z=v, se=None, C=C)
        if how == "spline":
            from scipy.interpolate import CubicSpline
            e = off + m * np.arange(n)
            if agg in ("sum", "mean"):                                         # spline through the cumulated values
                s = CubicSpline(np.r_[e[0] - m, e], np.r_[0, np.cumsum(yl * (m if agg == "mean" else 1))], bc_type="natural")
                t = np.arange(T)
                return dict(z=s(t) - s(t - 1), se=None, C=C)
            return dict(z=CubicSpline(e - (m - 1 if agg == "first" else 0), yl, bc_type="natural")(np.arange(T)), se=None, C=C)
        k = 2 if how == "bfl" else d
        D = np.diff(np.eye(T), k, axis=0) if k else np.eye(T)
        S = np.diag(1 / p) if how == "dentp" else np.eye(T)
        G = S @ D.T @ D @ S
        q = p if how != "dentp" else np.zeros(T)                                # proportional: smooth ratio
        K = np.block([[G, C.T], [C, np.zeros((n, n))]])
        z = q + np.linalg.solve(K + 1e-12 * np.eye(T + n) * np.r_[np.ones(T), np.zeros(n)][:, None], np.r_[np.zeros(T), yl - C @ q])[:T]
        return dict(z=z, se=None, C=C)
    Z = one if X is None else np.column_stack([one, X])
    Zs = Z / np.maximum(np.abs(Z).max(0), 1e-300)
    I = np.eye(T)
    dl = I - np.eye(T, k=-1)

    def cov(r):
        if how == "chow":
            return r ** np.abs(np.subtract.outer(np.arange(T), np.arange(T))) / (1 - r ** 2)
        if how == "fern":
            i = np.linalg.inv(dl.T @ dl)
            return i
        if how == "litt":
            h = I - r * np.eye(T, k=-1)
            q = np.linalg.inv(h @ dl)
            return q @ q.T
        h = I - r * np.eye(T, k=-1)
        q = np.linalg.inv(h)
        return q @ q.T

    def reg(r):
        W = Zs
        if how == "ssc":                                                       # y_t = r y_{t-1} + x_t b + e
            H = np.linalg.inv(I - r * np.eye(T, k=-1))
            W = np.column_stack([H @ Zs, H[:, 0]])
        V = cov(r)
        S = C @ V @ C.T
        S = (S + S.T) / 2
        L = np.linalg.cholesky(S + 1e-12 * np.trace(S) / n * np.eye(n))
        A, b = linalg.solve_triangular(L, C @ W, lower=True), linalg.solve_triangular(L, yl, lower=True)
        be, *_ = np.linalg.lstsq(A, b, rcond=None)
        u = b - A @ be
        k = W.shape[1]
        s2 = u @ u / (n if est == "ml" else max(n - k, 1))
        ld = 2 * np.log(np.diag(L)).sum()
        ll = -.5 * (n * np.log(2 * np.pi * max(u @ u / n, 1e-300)) + ld + n)
        if est == "reml":
            ll = -.5 * ((n - k) * np.log(max(u @ u, 1e-300)) + ld + np.linalg.slogdet(A.T @ A)[1])
        if est == "rss":
            ll = -(u @ u)
        return ll, be, V, S, s2, W, A
    if how == "fern":
        r = 0.
    elif rho is not None:
        r = float(rho)
    else:
        g = np.linspace(.01, .985, 28)
        v = [reg(a)[0] for a in g]
        i = int(np.argmax(v))
        r = float(optimize.minimize_scalar(lambda a: -reg(a)[0], bounds=(g[max(i - 1, 0)], min(g[min(i + 1, 27)], .995)), method="bounded", options=dict(xatol=1e-5)).x)
        out["curve"] = (g, np.array(v))
    ll, be, V, S, s2, W, A = reg(r)
    G = V @ C.T @ np.linalg.inv(S)
    z = W @ be + G @ (yl - C @ W @ be)
    J = W - G @ C @ W
    E = s2 * (V - G @ C @ V) + s2 * J @ np.linalg.pinv(A.T @ A) @ J.T
    sc = np.maximum(np.abs(Z).max(0), 1e-300)
    se = np.sqrt(np.diag(np.linalg.pinv(A.T @ A)) * s2)
    k = Z.shape[1]
    out |= dict(z=z, se=np.sqrt(np.maximum(np.diag(E), 0)), C=C, rho=r, b=be[:k] / sc, sb=se[:k] / sc, ll=ll, s2=s2, u=yl - C @ W @ be)
    return out
