"""Types of forecast: strategies for several periods ahead, windows, intervals, bands for whole paths, quantile forecasts.

Developed by Dr Merwan Roudane (merwanroudane920@gmail.com, https://github.com/merwanroudane).
"""
import numpy as np
from scipy import stats
from . import fc
from .base import ModelError
from .fc import METHODS, TAUS, Data

QUICK = {"theta": "Theta", "ets": "ETS", "autoarima": "Automatic ARIMA", "ar": "Autoregression", "arma": "ARMA", "ses": "Simple exponential smoothing", "holt": "Holt, damped", "hw": "Holt-Winters", "drift": "Random walk with drift", "naive": "Naive", "snaive": "Seasonal naive", "mean": "Mean", "tslm": "Trend and season regression", "ucm": "Structural model", "ridge": "Ridge on lags", "lgbm": "LightGBM"}


def do(k, y, H, s, X=None, Xf=None, xn=(), show=False, preset="quick", trans="none", seed=1):
    """One forecast of a method with ready options."""
    m = METHODS[k]
    d = Data(s, X if m.x else None, Xf if m.x else None, list(xn) if m.x else [], None, None, seed, None, None, show)
    return fc.once(m, np.asarray(y, float), H, d, {q.n: q.value(preset) for q in m.opts}, trans, "none" if m.can["season"] or s < 2 else "auto")


def roll(k, y, H, s, E, moving=0, X=None, cb=lambda v: None):
    """Forecasts at the dates E with a quick method; also the quantiles when it has them."""
    n = len(y)
    F, A, Q = np.full((len(E), H), np.nan), np.full((len(E), H), np.nan), np.full((len(E), H, len(TAUS)), np.nan)
    for i, e in enumerate(E):
        a = max(0, e - moving) if moving else 0
        r = do(k, y[a:e], H, s) if X is None else do(k, y[a:e], H, s, X[a:e], np.vstack([X[e:e + H], np.repeat(X[-1:], max(0, e + H - len(X)), 0)]), [f"x{j}" for j in range(X.shape[1])])
        F[i] = r.mean
        q = r.quant()
        if q is not None:
            Q[i] = q
        g = y[e:e + H]
        A[i, :len(g)] = g
        cb((i + 1) / len(E))
    return fc.Track(np.asarray(E), F, A, Q if np.isfinite(Q).all() else None, y[np.asarray(E) - 1])


# ==================================================================== strategies
STR = {"rec": "Recursive", "dir": "Direct", "dirrec": "DirRec", "mimo": "MIMO: all horizons at once", "dirmo": "DIRMO: blocks of horizons", "rect": "Rectify: recursive plus direct correction", "mean": "Mean of recursive and direct"}
BASE = {"ols": "Linear regression", "ridge": "Ridge regression", "knn": "Nearest neighbours", "rf": "Random forest", "gbm": "Gradient boosting", "mlp": "Neural network", "svr": "Support vector regression"}


def learner(k, seed=1):
    from sklearn.multioutput import MultiOutputRegressor as MO
    from sklearn.pipeline import make_pipeline as mp
    from sklearn.preprocessing import StandardScaler as SS
    if k == "ols":
        from sklearn.linear_model import LinearRegression
        return LinearRegression()
    if k == "ridge":
        from sklearn.linear_model import Ridge
        return mp(SS(), Ridge(1.))
    if k == "knn":
        from sklearn.neighbors import KNeighborsRegressor
        return KNeighborsRegressor(5, weights="distance")
    if k == "rf":
        from sklearn.ensemble import RandomForestRegressor
        return RandomForestRegressor(80, min_samples_leaf=3, max_features=.5, random_state=seed, n_jobs=2)
    if k == "gbm":
        from lightgbm import LGBMRegressor
        return MO(LGBMRegressor(n_estimators=80, num_leaves=7, learning_rate=.07, min_child_samples=8, random_state=seed, n_jobs=2, verbose=-1))
    if k == "mlp":
        from sklearn.neural_network import MLPRegressor
        return mp(SS(), MLPRegressor(hidden_layer_sizes=(24,), alpha=.1, max_iter=400, random_state=seed))
    from sklearn.svm import SVR
    return mp(SS(), MO(SVR(C=3., epsilon=.05)))


class Strat:
    """Windows of L lags; the target is the distance from the last value, so that trends are no problem."""

    def __init__(self, y, H, L, s, k, seed=1):
        self.y, self.H, self.L, self.k, self.seed = np.asarray(y, float), H, L, k, seed
        self.sd = np.std(np.diff(y)) or 1.
        n = len(y)
        self.per = s if s > 1 else 0
        t = np.arange(L, n + 1)                                                # origins: periods known before t
        W = self.y[t[:, None] + np.arange(-L, 0)]
        self.b = W[:, -1]
        self.t, self.Z = t, self.feat(W, t)
        self.models = 0
        self.cases = []

    def feat(self, W, t):
        z = (W - W[:, -1:])[:, :-1] / self.sd
        if self.per:
            a = 2 * np.pi * np.asarray(t)[:, None] / self.per
            z = np.hstack([z] + [f(j * a) for j in range(1, min(3, self.per // 2) + 1) for f in (np.sin, np.cos)])
        return z

    def fit(self, X, Y):
        Y = Y if Y.ndim == 2 else Y[:, None]
        if len(X) < 12:
            raise ModelError("The sample is too short for this horizon and these lags.")
        self.models += 1
        self.cases.append(len(X))
        m = learner(self.k, self.seed)
        m.fit(X, Y if Y.shape[1] > 1 or self.k in ("gbm", "svr") else Y[:, 0])
        return lambda Q: np.asarray(m.predict(Q), float).reshape(len(Q), -1)

    def target(self, hs):
        i = self.t[:, None] + np.array(hs) - 1
        ok = (i < len(self.y)).all(1)
        return ok, (self.y[np.minimum(i, len(self.y) - 1)] - self.b[:, None]) / self.sd

    def rec(self, at=None):
        """Recursive forecasts from the end, or from many past origins at once."""
        ok, Y = self.target([1])
        g = self.fit(self.Z[ok], Y[ok])
        t = np.array([len(self.y)]) if at is None else at
        W = self.y[t[:, None] + np.arange(-self.L, 0)]
        out = []
        for h in range(self.H):
            f = W[:, -1] + self.sd * g(self.feat(W, t + h))[:, 0]
            out.append(f)
            W = np.column_stack([W[:, 1:], f])
        return np.array(out).T

    def run(self, how, block=3):
        H, y = self.H, self.y
        q, b = self.Z[-1:], y[-1]
        if how == "rec":
            return self.rec()[0]
        if how == "dir":
            o = []
            for h in range(1, H + 1):
                ok, Y = self.target([h])
                o.append(b + self.sd * self.fit(self.Z[ok], Y[ok])(q)[0, 0])
            return np.array(o)
        if how == "mean":
            return .5 * (self.run("rec") + self.run("dir"))
        if how in ("mimo", "dirmo"):
            o, B = [], H if how == "mimo" else max(1, block)
            for a in range(1, H + 1, B):
                hs = list(range(a, min(a + B, H + 1)))
                ok, Y = self.target(hs)
                o.append(b + self.sd * self.fit(self.Z[ok], Y[ok])(q)[0])
            return np.concatenate(o)
        if how == "dirrec":
            o, X, x = [], self.Z, q
            for h in range(1, H + 1):
                ok, Y = self.target([h])
                g = self.fit(X[ok], Y[ok])
                f = g(x)[0, 0]
                o.append(b + self.sd * f)
                i = np.minimum(self.t + h - 1, len(y) - 1)
                X, x = np.column_stack([X, (y[i] - self.b) / self.sd]), np.column_stack([x, [f]])
            return np.array(o)
        base = self.rec()[0]                                                    # rectify: a direct model for the errors of the recursive forecasts
        t = self.t[self.t < len(y)]
        R = self.rec(t)
        o = []
        from sklearn.linear_model import Ridge
        for h in range(1, H + 1):
            ok = t + h - 1 < len(y)
            e = (y[(t + h - 1)[ok]] - R[ok, h - 1]) / self.sd
            m = Ridge(10. * self.Z.shape[1]).fit(self.Z[:len(t)][ok], e)
            self.models += 1
            o.append(base[h - 1] + self.sd * float(m.predict(q)[0]))
        return np.array(o)


# ==================================================================== intervals
IV = {"own": "Of the model", "root": "Normal, width grows with √h", "norm": "Normal, past errors by horizon", "emp": "Quantiles of the past errors", "boot": "Bootstrap: one-step errors added up", "split": "Conformal, symmetric", "asym": "Conformal, two sides apart", "nex": "Conformal, recent errors count more", "aci": "Adaptive conformal (ACI)", "agaci": "Adaptive conformal, step chosen online (AgACI)", "pid": "Conformal PID control", "cqr": "Conformal quantile regression (CQR)", "spci": "Sequential predictive conformal (SPCI)"}


def wq(z, w, p):
    o = np.argsort(z)
    c = np.cumsum(w[o])
    return z[o][min(np.searchsorted(c, p * c[-1]), len(z) - 1)]


def intervals(tr, y, a, ways, first=12, gam=.03, half=.98):
    """Intervals of level 1 - a at every date, each with what was known there; the last row is for the forecast of today when its mean is appended to tr.F."""
    O, H = tr.F.shape
    E, ends = tr.A - tr.F, tr.ends
    z_ = stats.norm.ppf(1 - a / 2)
    R = {w: np.full((O, H, 2), np.nan) for w in ways}
    for h in range(H):
        al, G = a, np.array([.002, .005, .01, .03, .06, .12])
        ag, wt = np.full(len(G), a), np.ones(len(G)) / len(G)
        I, qp = 0., None
        hist = {}
        done = 0
        for i in range(O):
            j = np.flatnonzero((ends + h + 1 <= ends[i]) & np.isfinite(E[:, h]))
            while done < len(j):                                               # feedback of the outcomes that have just arrived
                q = j[done]
                done += 1
                s = abs(E[q, h])
                if q in hist:
                    p = hist[q]
                    if "aci" in p:
                        al = np.clip(al + gam * (a - (s > p["aci"])), .001, .6)
                    if "ag" in p:
                        b = p["ag"]
                        l = np.where(s > b, (1 - a) * (s - b), a * (b - s))
                        sc = np.nanmean(np.abs(E[j, h])) + 1e-12
                        wt = wt * np.exp(-2. * l / sc)
                        wt = .98 * wt / wt.sum() + .02 / len(G)
                        ag = np.clip(ag + G * (a - (s > b)), .001, .6)
                    if "pid" in p:
                        er = (s > p["pid"]) - a
                        I += er
                        qp = max(p["pid0"] + p["lr"] * er, 0)
            e = E[j, h]
            if len(e) < first:
                continue
            f = tr.F[i, h]
            c = len(e)
            ab = np.abs(e)
            qa = lambda p: np.quantile(ab, min(np.ceil((c + 1) * p) / c, 1))
            hist[i] = {}
            for w in ways:
                if w == "own":
                    if tr.Q is None:
                        continue
                    lo, hi = np.interp([a / 2, 1 - a / 2], TAUS, tr.Q[i, h])
                elif w == "root":
                    j1 = np.flatnonzero((ends + 1 <= ends[i]) & np.isfinite(E[:, 0]))
                    d = z_ * np.sqrt(np.mean(E[j1, 0] ** 2) * (h + 1))
                    lo, hi = f - d, f + d
                elif w == "norm":
                    d = z_ * np.sqrt(np.mean(e ** 2))
                    lo, hi = f - d, f + d
                elif w == "emp":
                    lo, hi = f + np.quantile(e, [a / 2, 1 - a / 2])
                elif w == "split":
                    lo, hi = f - qa(1 - a), f + qa(1 - a)
                elif w == "asym":
                    lo = f + np.quantile(e, max(((c + 1) * a / 2 - 1) / c, 0))
                    hi = f + np.quantile(e, min((c + 1) * (1 - a / 2) / c, 1))
                elif w == "nex":
                    v = half ** np.arange(c)[::-1]
                    d = wq(np.r_[ab, ab.max() * 1.05], np.r_[v, 1], 1 - a)
                    lo, hi = f - d, f + d
                elif w == "aci":
                    d = qa(1 - al)
                    hist[i]["aci"] = d
                    lo, hi = f - d, f + d
                elif w == "agaci":
                    b = np.array([qa(1 - v) for v in ag])
                    hist[i]["ag"] = b
                    lo, hi = f - wt @ b, f + wt @ b
                elif w == "pid":
                    lr = .1 * (ab[-30:].max() + 1e-12)
                    q0 = qp if qp is not None else qa(1 - a)
                    x = np.clip(I * np.log(c + 1) / (5. * (c + 1)), -1.4, 1.4)
                    d = max(q0 + ab[-30:].max() * np.tan(x) * .5, 0)
                    hist[i] |= {"pid": d, "pid0": q0, "lr": lr}
                    lo, hi = f - d, f + d
                elif w in ("cqr", "spci") and c < 25:                          # too few errors for a regression of the tails
                    lo, hi = f - qa(1 - a), f + qa(1 - a)
                elif w in ("cqr", "spci"):
                    from .qr import rqs
                    v = np.abs(np.diff(y[:ends[-1]]))
                    vol = np.array([np.mean(v[max(0, ends[q] - 7):ends[q] - 1]) for q in np.r_[j, i]])
                    if w == "cqr":
                        k = c * 2 // 3
                        X = np.column_stack([np.ones(c + 1), vol])
                        B = np.asarray(rqs(X[:k], e[:k], [a / 2, 1 - a / 2]))
                        B = B if B.shape[0] == 2 else B.T
                        L_, U_ = X @ B[0], X @ B[1]
                        g = np.maximum(L_[k:c] - e[k:], e[k:] - U_[k:c])
                        d = np.quantile(g, min(np.ceil((len(g) + 1) * (1 - a)) / len(g), 1))
                        lo, hi = f + min(L_[-1], U_[-1]) - d, f + max(L_[-1], U_[-1]) + d
                    else:
                        X = np.column_stack([np.ones(c - 1), e[:-1], vol[1:c]])
                        x = np.array([1, e[-1], vol[-1]])
                        B = np.asarray(rqs(X, e[1:], [a / 2, 1 - a / 2]))
                        B = B if B.shape[0] == 2 else B.T
                        lo, hi = np.sort(f + B @ x)
                else:
                    e1 = E[np.flatnonzero((ends + 1 <= ends[i]) & np.isfinite(E[:, 0])), 0]
                    lo, hi = f + np.quantile(np.random.default_rng(i).choice(e1, (2000, h + 1)).sum(1), [a / 2, 1 - a / 2])
                R[w][i, h] = lo, hi
    return R


def ivcrit(I, A, a, sc):
    """Coverage, width, Winkler score, tests of Kupiec and Christoffersen for one set of intervals (dates x horizons x 2)."""
    from .fceval import coverage
    ok = np.isfinite(I[..., 0]) & np.isfinite(A)
    l, u, y = I[..., 0][ok], I[..., 1][ok], A[ok]
    c = (y >= l) & (y <= u)
    w = u - l
    W = w + 2 / a * (np.maximum(l - y, 0) + np.maximum(y - u, 0))
    o1 = ok[:, 0]
    k = coverage(((A[:, 0] >= I[:, 0, 0]) & (A[:, 0] <= I[:, 0, 1]))[o1].astype(int), a) if o1.sum() > 10 else None
    return dict(n=len(y), cov=100 * c.mean(), width=w.mean() / sc, wink=W.mean() / sc, below=100 * (y < l).mean(), above=100 * (y > u).mean(), tests=k, W=np.where(ok, 0, np.nan))


def bands(E, f, a, rng, B=4000):
    """Bands that hold the whole path. E: complete paths of past errors."""
    E = E[np.isfinite(E).all(1)]
    n, H = E.shape
    s = np.sqrt((E ** 2).mean(0))
    s = np.where(s > 0, s, 1e-12)
    S = np.cov(E.T).reshape(H, H) if n > H + 2 else np.corrcoef(E.T).reshape(H, H) * np.outer(s, s)
    lw = min(1., H / max(n, 1))
    S = (1 - lw) * S + lw * np.diag(s ** 2)
    P = np.linalg.cholesky(S + 1e-10 * np.trace(S) / H * np.eye(H))
    q = stats.norm.ppf(1 - a / 2)
    out = {"Point by point": q * s, "Bonferroni": stats.norm.ppf(1 - a / 2 / H) * s}
    out["Scheffé (Jordà and Marcellino)"] = np.abs(P) @ np.ones(H) * np.sqrt(stats.chi2.ppf(1 - a, H) / H)
    Z = rng.standard_normal((B, H)) @ P.T
    out["Largest deviation, simulated"] = np.quantile(np.max(np.abs(Z) / s, 1), 1 - a) * s
    M = np.max(np.abs(E) / s, 1)
    out["Largest deviation, conformal"] = np.quantile(M, min(np.ceil((n + 1) * (1 - a)) / n, 1)) * s
    k = np.argsort(np.max(np.abs(Z) / s, 1))[:int(B * (1 - a))]                       # Staszewska-Bystrova: the most distant paths are dropped
    out["Neighbouring paths"] = (Z[k].min(0), Z[k].max(0))
    R = {}
    for nm, d in out.items():
        lo, hi = (f + d[0], f + d[1]) if isinstance(d, tuple) else (f - d, f + d)
        R[nm] = (lo, hi, 100 * np.mean([((e >= lo - f) & (e <= hi - f)).all() for e in E]), 100 * ((Z >= lo - f) & (Z <= hi - f)).all(1).mean())
    return R, S


# ==================================================================== quantile forecasts
QM = {"qr": "Quantile regression", "qlasso": "Quantile regression with lasso", "qrf": "Quantile regression forest", "qgbm": "Gradient boosting for quantiles", "qknn": "Nearest neighbours", "hs": "Historical quantiles of the changes"}


def qmat(y, X, L, h, s, mode, xn):
    """Direct design for horizon h: lags, last predictors, season."""
    n = len(y)
    t = np.arange(L - 1, n)                                                    # origin: last known period
    V = np.column_stack([y[t - j] for j in range(L)])
    N = ["Last value"] + [f"Lag {j}" for j in range(1, L)]
    if mode == "dif":
        V = np.column_stack([V[:, :-1] - V[:, 1:]]) if L > 1 else np.empty((len(t), 0))
        N = [f"Change, lag {j}" for j in range(L - 1)]
    if X is not None:
        V, N = np.column_stack([V, X[t]]), N + list(xn)
    if s > 1:
        a = 2 * np.pi * (t + h) / s
        V, N = np.column_stack([V] + [g(j * a) for j in range(1, min(2, s // 2) + 1) for g in (np.sin, np.cos)]), N + [f"Season, {g} {j}" for j in range(1, min(2, s // 2) + 1) for g in ("sin", "cos")]
    b = y[t] if mode == "dif" else np.zeros(len(t))
    ok = t + h < n
    return V, b, np.where(ok, y[np.minimum(t + h, n - 1)], np.nan) - b, ok, N


def qfore(k, V, Y, q, taus, seed=1):
    """Quantiles at the rows q; V, Y: learning cases. Also the coefficients when there are any."""
    m, s = V.mean(0), np.where(V.std(0) > 0, V.std(0), 1)
    Z, W = (V - m) / s, (q - m) / s
    B = None
    if k == "hs":
        P = np.tile(np.quantile(Y, taus), (len(q), 1))
    elif k == "qr":
        from .qr import rqs
        B = np.asarray(rqs(np.column_stack([np.ones(len(Z)), Z]), Y, taus))
        B = B if B.shape[0] == len(taus) else B.T
        P = np.column_stack([np.ones(len(W)), W]) @ B.T
    elif k == "qlasso":
        from sklearn.linear_model import QuantileRegressor
        B = []
        for t in taus:
            r = QuantileRegressor(quantile=float(t), alpha=.01 * np.std(Y), solver="highs").fit(Z, Y)
            B.append(np.r_[r.intercept_, r.coef_])
        B = np.array(B)
        P = np.column_stack([np.ones(len(W)), W]) @ B.T
    elif k == "qrf":
        from sklearn.ensemble import RandomForestRegressor
        r = RandomForestRegressor(200, min_samples_leaf=5, max_features=.6, random_state=seed, n_jobs=2).fit(Z, Y)
        a, b = r.apply(Z), r.apply(W)
        P = []
        for i in range(len(W)):
            g = a == b[i]
            w = (g / np.maximum(g.sum(0), 1)).sum(1)
            P.append([wq(Y, w, t) for t in taus])
        P = np.array(P)
    elif k == "qgbm":
        from lightgbm import LGBMRegressor
        P = np.column_stack([LGBMRegressor(objective="quantile", alpha=float(t), n_estimators=80, num_leaves=5, learning_rate=.06, min_child_samples=10, n_jobs=2, random_state=seed, verbose=-1).fit(Z, Y).predict(W) for t in taus])
    else:
        d = ((Z[None] - W[:, None]) ** 2).sum(2)
        c = max(20, int(2.5 * np.sqrt(len(Y))))
        P = np.array([np.quantile(Y[np.argsort(r)[:c]], taus) for r in d])
    return np.sort(P, 1), B
