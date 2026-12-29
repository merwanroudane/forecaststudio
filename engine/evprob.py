"""Probabilities of events, extreme values, growth at risk.

Developed by Dr Merwan Roudane (merwanroudane920@gmail.com, https://github.com/merwanroudane).
"""
import numpy as np
from scipy import optimize, special, stats
from .base import ModelError
from .fc import TAUS

EV = {"below": "The series is below a level", "above": "The series is above a level", "fall": "The series falls", "bigfall": "The series falls by more than …%", "rec": "Two falls in a row", "top": "The series reaches a peak (Bry and Boschan)", "own": "The series is already 0 and 1"}
PM = {"logit": "Logit", "probit": "Probit", "dyn": "Dynamic logit: also the state today", "lasso": "Logit with lasso", "cloglog": "Complementary log-log, for rare events", "firth": "Firth logit, for rare events", "rf": "Random forest", "gbm": "Gradient boosting", "svm": "Support vector machine", "nb": "Naive Bayes", "sim": "Simulated from an autoregression", "base": "Past frequency"}


def event(y, kind, c, per=1):
    y = np.asarray(y, float)
    d = np.r_[np.nan, np.diff(y)]
    if kind == "below":
        return (y < c).astype(float)
    if kind == "above":
        return (y > c).astype(float)
    if kind == "fall":
        return np.where(np.isnan(d), np.nan, d < 0).astype(float)
    if kind == "bigfall":
        r = np.r_[np.nan, 100 * (y[1:] / y[:-1] - 1)]
        return np.where(np.isnan(r), np.nan, r < -abs(c))
    if kind == "rec":
        e = np.full(len(y), np.nan)
        e[2:] = (d[2:] < 0) & (d[1:-1] < 0)
        return e
    if kind == "top":
        from .desc import bry
        P = bry(y, max(per, 1))
        e = np.zeros(len(y))
        for t, k in P:
            if k > 0:
                e[int(t)] = 1
        return e
    if len(set(np.unique(y)) - {0., 1.}):
        raise ModelError("This series is not made of 0 and 1. Choose another kind of event.")
    return y.copy()


def design(y, e, X, L, h, how):
    """Row t: what is known at t; target: the event at t+h, or at least once in the next h periods."""
    n = len(y)
    t = np.arange(L, n)
    d = np.diff(y, prepend=y[0])
    V = [y[t]] + [d[t - j] for j in range(L)]
    if X is not None:
        V += [X[t, j] for j in range(X.shape[1])]
    T = np.full(len(t), np.nan)
    for i, q in enumerate(t):
        w = e[q + 1:q + h + 1]
        if len(w) == h and np.isfinite(w).all():
            T[i] = w.max() if how == "any" else w[-1]
    return t, np.column_stack(V), T


def _irls(X, y, link="logit", firth=False, w=None, it=60):
    b = np.zeros(X.shape[1])
    for _ in range(it):
        z = np.clip(X @ b, -30, 30)
        if link == "logit":
            p = special.expit(z)
            d = p * (1 - p)
        elif link == "probit":
            p = stats.norm.cdf(z)
            d = stats.norm.pdf(z)
        else:
            p = -np.expm1(-np.exp(z))
            d = np.exp(z - np.exp(z))
        p = np.clip(p, 1e-10, 1 - 1e-10)
        v = np.maximum(p * (1 - p), 1e-12)
        W = d ** 2 / v
        A = X.T @ (W[:, None] * X) + 1e-6 * np.eye(X.shape[1])
        r = d / v * (y - p)
        if firth:
            H = (X * (X @ np.linalg.inv(A))).sum(1) * W
            r = r + H * (.5 - p)
        s = np.linalg.solve(A, X.T @ r)
        s *= min(1, 5 / max(np.abs(s).max(), 1e-12))
        b = b + s
        if np.abs(s).max() < 1e-8:
            break
    return b, np.linalg.inv(A), p


def pfit(k, V, T, Q, state=None, qs=None, seed=1):
    """Probabilities for the rows Q. Returns them and the coefficients when the model has some."""
    m, s = V.mean(0), np.where(V.std(0) > 1e-12, V.std(0), 1)
    Z, W = (V - m) / s, (Q - m) / s
    f = T.mean()
    if k == "base" or f in (0, 1):
        return np.full(len(Q), (T.sum() + .5) / (len(T) + 1)), None
    if k == "dyn":
        Z, W = np.column_stack([Z, state]), np.column_stack([W, qs])
    if k in ("logit", "probit", "cloglog", "dyn", "firth"):
        X, G = np.column_stack([np.ones(len(Z)), Z]), np.column_stack([np.ones(len(W)), W])
        l = {"probit": "probit", "cloglog": "cloglog"}.get(k, "logit")
        b, C, p = _irls(X, T, l, k == "firth")
        z = G @ b
        g = special.expit(z) if l == "logit" else stats.norm.cdf(z) if l == "probit" else -np.expm1(-np.exp(np.clip(z, -30, 30)))
        ll = np.sum(T * np.log(p) + (1 - T) * np.log(1 - p))
        l0 = len(T) * (f * np.log(f) + (1 - f) * np.log(1 - f))
        return g, dict(b=b, se=np.sqrt(np.diag(C)), r2=1 - ll / l0, lr=2 * (ll - l0), k=len(b) - 1, p=p)
    if min(T.sum(), len(T) - T.sum()) < 4:
        return np.full(len(Q), f), None
    if k == "lasso":
        from sklearn.linear_model import LogisticRegression
        best, C0 = -np.inf, 1.
        c = int(len(T) * .75)
        if len(np.unique(T[:c])) == 2 and len(np.unique(T[c:])) == 2:
            for C in (.03, .1, .3, 1, 3):
                p = np.clip(LogisticRegression(C=C, l1_ratio=1, solver="liblinear").fit(Z[:c], T[:c]).predict_proba(Z[c:])[:, 1], 1e-6, 1 - 1e-6)
                v = np.mean(T[c:] * np.log(p) + (1 - T[c:]) * np.log(1 - p))
                if v > best:
                    best, C0 = v, C
        g = LogisticRegression(C=C0, l1_ratio=1, solver="liblinear").fit(Z, T)
        return g.predict_proba(W)[:, 1], dict(b=np.r_[g.intercept_, g.coef_[0]], se=None)
    if k == "rf":
        from sklearn.ensemble import RandomForestClassifier
        g = RandomForestClassifier(200, min_samples_leaf=5, random_state=seed, n_jobs=2).fit(Z, T)
    elif k == "gbm":
        from sklearn.ensemble import GradientBoostingClassifier
        g = GradientBoostingClassifier(n_estimators=60, max_depth=2, learning_rate=.07, subsample=.8, random_state=seed).fit(Z, T)
    elif k == "nb":
        from sklearn.naive_bayes import GaussianNB
        g = GaussianNB().fit(Z, T)
    else:
        from sklearn.svm import SVC
        g = SVC(C=1., random_state=seed).fit(Z, T)
        a, b = g.decision_function(Z), g.decision_function(W)
        q, _, _ = _irls(np.column_stack([np.ones(len(a)), a]), (T * (T.sum() + 1) / (T.sum() + 2) + (1 - T) / (len(T) - T.sum() + 2)))
        return special.expit(q[0] + q[1] * b), None
    p = g.predict_proba(W)
    return (p[:, 1] if p.shape[1] == 2 else np.full(len(W), float(g.classes_[0]))), None


def simprob(y, kind, c, h, how, per, B=1000, seed=1, L=4):
    """Probability of the event from simulated futures of an autoregression in changes or levels."""
    n = len(y)
    z = np.diff(y)
    L = min(L, len(z) // 6)
    X = np.column_stack([np.ones(len(z) - L)] + [z[L - 1 - j:len(z) - 1 - j] for j in range(L)] + [y[L:-1] - y.mean()])
    b = np.linalg.lstsq(X, z[L:], rcond=None)[0]
    b[-1] = min(b[-1], 0)
    e = z[L:] - X @ b
    g = np.random.default_rng(seed)
    P = np.tile(y[-(L + 2):], (B, 1))
    for _ in range(h):
        d = np.diff(P[:, -(L + 1):], axis=1)[:, ::-1]
        P = np.column_stack([P, P[:, -1] + b[0] + d[:, :L] @ b[1:1 + L] + b[-1] * (P[:, -1] - y.mean()) + g.choice(e, B)])
    if kind in ("top", "own"):
        return np.nan
    E = np.array([event(p, kind, c, per)[-h:] for p in P])
    return float(np.nanmean(np.nanmax(E, 1) if how == "any" else E[:, -1]))


def roc(p, t):
    o = np.argsort(-p, kind="stable")
    p, t = p[o], t[o]
    d = np.r_[np.flatnonzero(np.diff(p)), len(p) - 1]
    tp, fp = np.cumsum(t)[d], np.cumsum(1 - t)[d]
    P, N = max(t.sum(), 1e-9), max((1 - t).sum(), 1e-9)
    return np.r_[0, fp / N], np.r_[0, tp / P], np.r_[1, tp / (tp + fp)], p[d]


def auc(p, t):
    r = stats.rankdata(p)
    a, b = t.sum(), (1 - t).sum()
    if not a or not b:
        return np.nan, np.nan
    v = (r[t == 1].sum() - a * (a + 1) / 2) / (a * b)
    # DeLong
    x, z = p[t == 1], p[t == 0]
    v10 = np.array([np.mean((i > z) + .5 * (i == z)) for i in x])
    v01 = np.array([np.mean((x > j) + .5 * (x == j)) for j in z])
    return float(v), float(np.sqrt(v10.var(ddof=1) / a + v01.var(ddof=1) / b)) if a > 1 and b > 1 else np.nan


def brier(p, t, k=8):
    """Brier score and Murphy's parts: calibration (small is good), resolution (large is good), uncertainty."""
    q = np.unique(np.quantile(p, np.linspace(0, 1, k + 1)))
    j = np.clip(np.searchsorted(q, p, side="right") - 1, 0, max(len(q) - 2, 0))
    f = t.mean()
    B = [(p[j == i].mean(), t[j == i].mean(), (j == i).sum()) for i in np.unique(j)]
    n = len(t)
    return float(np.mean((p - t) ** 2)), sum(m * (a - b) ** 2 for a, b, m in B) / n, sum(m * (b - f) ** 2 for a, b, m in B) / n, f * (1 - f), B


# ==================================================================== extremes
def gpd(z):
    """Generalised Pareto by maximum likelihood: shape, scale, covariance."""
    z = np.asarray(z, float)
    m = z.mean()

    def nll(v):
        k, s = v[0], np.exp(v[1])
        if abs(k) < 1e-6:
            return len(z) * v[1] + z.sum() / s
        u = 1 + k * z / s
        return np.inf if (u <= 0).any() or k < -.9 else len(z) * v[1] + (1 + 1 / k) * np.log(u).sum()
    r = min((optimize.minimize(nll, [a, np.log(m * (1 - a))], method="Nelder-Mead", options=dict(maxiter=4000, xatol=1e-7, fatol=1e-8)) for a in (.1, -.1, .4)), key=lambda r: r.fun)
    k, s = r.x[0], np.exp(r.x[1])
    f = lambda a, b: nll([a, np.log(b)])
    return k, s, hess([k, s], f), -r.fun


def hess(v, f):
    v = np.asarray(v, float)
    h = np.maximum(np.abs(v) * 1e-3, 1e-4)
    n = len(v)
    H = np.empty((n, n))
    for i in range(n):
        for j in range(n):
            a, b = np.eye(n)[i] * h, np.eye(n)[j] * h
            H[i, j] = (f(*(v + a + b)) - f(*(v + a - b)) - f(*(v - a + b)) + f(*(v - a - b))) / (4 * h[i] * h[j])
    try:
        C = np.linalg.inv(H)
        return C if (np.diag(C) > 0).all() else np.full((n, n), np.nan)
    except np.linalg.LinAlgError:
        return np.full((n, n), np.nan)


def gev(x, t=None):
    """Generalised extreme value distribution by maximum likelihood; t: a trend in the location."""
    x = np.asarray(x, float)
    s0 = np.sqrt(6) / np.pi * x.std()
    T_ = None if t is None else np.asarray(t, float)

    def nll(*v):
        mu, s, k = v[0], v[1], v[2]
        if s <= 0:
            return 1e12
        z = (x - mu - (v[3] * T_ if T_ is not None else 0)) / s
        if abs(k) < 1e-6:
            return len(x) * np.log(s) + (z + np.exp(-z)).sum()
        u = 1 + k * z
        return 1e12 if (u <= 0).any() or k < -.9 else len(x) * np.log(s) + ((1 + 1 / k) * np.log(u) + u ** (-1 / k)).sum()
    p0 = [x.mean() - .5772 * s0, s0, .05] + ([0.] if T_ is not None else [])
    r = min((optimize.minimize(lambda v: nll(*v), np.r_[p0[:2], [a], p0[3:]], method="Nelder-Mead", options=dict(maxiter=8000, xatol=1e-7, fatol=1e-8)) for a in (.05, -.1, .25)), key=lambda r: r.fun)
    return r.x, hess(r.x, nll), -r.fun


def gevq(mu, s, k, p):
    """Quantile p."""
    y = -np.log(p)
    return mu - s * np.log(y) if abs(k) < 1e-6 else mu + s / k * (y ** -k - 1)


def extremal(x, u, r=None):
    """Extremal index: intervals estimator of Ferro and Segers, and the clusters."""
    i = np.flatnonzero(x > u)
    if len(i) < 3:
        return 1., [i]
    T = np.diff(i).astype(float)
    if T.max() <= 2:
        th = 2 * T.sum() ** 2 / (len(T) * (T ** 2).sum())
    else:
        th = 2 * (T - 1).sum() ** 2 / (len(T) * ((T - 1) * (T - 2)).sum())
    th = float(min(max(th, .05), 1))
    if r is None:
        k = min(int(th * len(i)) + 1, len(T))
        r = np.sort(T)[::-1][k - 1] if k else 1
        r = max(int(r), 1)
    return th, np.split(i, np.flatnonzero(T >= r) + 1) if r > 1 else [np.array([j]) for j in i]


def hill(x, k):
    z = np.sort(x[x > 0])[::-1]
    return float(np.mean(np.log(z[:k])) - np.log(z[k])) if len(z) > k else np.nan


# ==================================================================== growth at risk
def stpdf(x, m, s, a, v):
    """Skewed t density of Azzalini and Capitanio."""
    z = (x - m) / s
    return 2 / s * stats.t.pdf(z, v) * stats.t.cdf(a * z * np.sqrt((v + 1) / (v + z ** 2)), v + 1)


_G = np.r_[-np.geomspace(300, 8, 60), np.linspace(-7.9, 7.9, 317), np.geomspace(8, 300, 60)]


def _stq(p, a, v):
    d = stpdf(_G, 0, 1, a, v)
    c = np.r_[0, np.cumsum((d[1:] + d[:-1]) / 2 * np.diff(_G))]
    c = c / c[-1]
    return np.interp(p, c + np.arange(len(c)) * 1e-14, _G)


def skewt(q, p):
    """Skewed t whose quantiles are nearest to q at the probabilities p (Adrian, Boyarchenko and Giannone 2019)."""
    best = None
    for v in (2.5, 4, 8, 30):
        def f(a):
            z = _stq(p, a, v)
            X = np.column_stack([np.ones(len(p)), z])
            b = np.linalg.lstsq(X, q, rcond=None)[0]
            if b[1] <= 0:
                b = np.array([q.mean() - 1e-3 * z.mean(), 1e-3])
            return ((q - X @ b) ** 2).sum(), b
        r = optimize.minimize_scalar(lambda a: f(a)[0], bounds=(-8, 8), method="bounded", options=dict(xatol=.02))
        if best is None or r.fun < best[0]:
            best = (r.fun, *f(r.x)[1], r.x, v)
    return best[1:]


def gar(q, p, lev=.05):
    """Density, quantiles, expected shortfall and longrise from four quantiles."""
    m, s, a, v = skewt(q, p)
    Q = m + s * _stq(TAUS, a, v)
    u = np.linspace(.0005, .9995, 2000)
    z = m + s * _stq(u, a, v)
    return dict(par=(m, s, a, v), Q=Q, es=float(z[u <= lev].mean()), lr=float(z[u >= 1 - lev].mean()), mean=float(z.mean()), med=float(np.interp(.5, u, z)), cdf=lambda x: float(np.interp(x, z, u)), pdf=lambda x: stpdf(x, m, s, a, v))
