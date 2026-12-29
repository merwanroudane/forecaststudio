"""Combination of forecasts: weights that use only past errors, online learning, pools of distributions, stacking, FFORMA.

Developed by Dr Merwan Roudane (merwanroudane920@gmail.com, https://github.com/merwanroudane).
"""
import numpy as np
from scipy import optimize, stats
from .base import ModelError
from .fc import TAUS

WAYS = {"mean": "Mean", "median": "Median", "trim": "Trimmed mean, 20%", "wins": "Winsorised mean, 20%", "best": "Best so far", "best3": "Mean of the three best so far", "cluster": "Mean of the better half", "imse": "Inverse mean squared error", "disc": "Inverse squared error, recent errors count more", "rank": "Inverse rank", "after": "AFTER (Yang)",
        "bg": "Bates and Granger, with correlations", "shr": "Bates and Granger, shrunk to equal weights", "eig": "Eigenvector (Hsiao and Wan)", "gr": "Regression with a constant (Granger and Ramanathan)", "cls": "Regression, weights sum to one", "nnls": "Regression, positive weights that sum to one", "lad": "Least absolute deviations", "elasso": "Egalitarian lasso (Diebold and Shin)", "eridge": "Egalitarian ridge", "bma": "Bayesian averaging of regressions",
        "ewa": "Online: exponential weights", "poly": "Online: polynomial weights (ML-Poly)", "boa": "Online: Bernstein (BOA)", "fs": "Online: fixed share, follows changes"}
GROUPS = {"Simple": "mean median trim wins".split(), "By past errors": "best best3 cluster imse disc rank after".split(), "By errors and their correlation": "bg shr eig".split(), "By regression": "gr cls nnls lad elasso eridge bma".split(), "Online learning": "ewa poly boa fs".split()}


def _simplex(P, q):
    """min w'Pw - 2q'w, w >= 0, sum 1."""
    K = len(q)
    f = lambda w: w @ P @ w - 2 * q @ w
    r = optimize.minimize(f, np.full(K, 1 / K), jac=lambda w: 2 * (P @ w - q), bounds=[(0, 1)] * K, constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1, "jac": lambda w: np.ones(K)}], method="SLSQP", options=dict(maxiter=200))
    w = np.maximum(r.x, 0)
    return w / w.sum()


def _batch(how, X, y, t, K):
    """Weights (constant, w) from known forecasts X (cases x K), outcomes y; t: age order of the cases."""
    e = y[:, None] - X
    m = (e ** 2).mean(0)
    eq = np.full(K, 1 / K)
    n = len(y)
    c = 0.
    if how in ("best", "best3", "cluster"):
        q = {"best": 1, "best3": 3, "cluster": max(1, (K + 1) // 2)}[how]
        w = np.zeros(K)
        w[np.argsort(m)[:q]] = 1
    elif how == "imse":
        w = 1 / np.maximum(m, 1e-300)
    elif how == "disc":
        d = .9 ** (t.max() - t)
        w = 1 / np.maximum((e ** 2 * d[:, None]).sum(0) / d.sum(), 1e-300)
    elif how == "rank":
        w = 1 / stats.rankdata(m)
    elif how == "after":
        l = np.full(K, -np.log(K))
        s = np.maximum(m, 1e-300)
        l = l - .5 * n * np.log(s) - .5 * (e ** 2 / s).sum(0)
        w = np.exp(l - l.max())
    elif how in ("bg", "shr", "eig"):
        S = e.T @ e / n
        S = .9 * S + .1 * np.diag(np.diag(S)) + 1e-10 * np.trace(S) / K * np.eye(K)
        if how == "eig":
            v, U = np.linalg.eigh(S)
            d = U.sum(0)
            j = np.argmin(v / np.maximum(d ** 2, 1e-12))
            w = U[:, j] / d[j]
        else:
            w = np.linalg.solve(S, np.ones(K))
            w = w / w.sum()
            if how == "shr":
                k = max(0., 1 - K / max(n - 1 - K, 1e-9)) if n > K + 1 else 0.
                w = k * w + (1 - k) * eq
        w = np.clip(w, -1, 2)
    elif how == "gr":
        if n < K + 4:
            return 0., eq
        b = np.linalg.lstsq(np.column_stack([np.ones(n), X]), y, rcond=None)[0]
        return b[0], b[1:]
    elif how == "cls":
        if n < K + 3:
            return 0., eq
        Z = X[:, :-1] - X[:, -1:]
        b = np.linalg.lstsq(Z, y - X[:, -1], rcond=None)[0]
        return 0., np.r_[b, 1 - b.sum()]
    elif how == "nnls":
        s = max(m.min(), 1e-300)
        w = _simplex(e.T @ e / n / s, np.zeros(K))
    elif how == "lad":
        A = np.block([[X, np.eye(n), -np.eye(n)], [np.ones((1, K)), np.zeros((1, 2 * n))]])
        r = optimize.linprog(np.r_[np.zeros(K), np.ones(2 * n)], A_eq=A, b_eq=np.r_[y, 1], bounds=(0, None), method="highs")
        w = r.x[:K] if r.success else eq
    elif how in ("elasso", "eridge"):
        g = y - X.mean(1)
        sx = np.sqrt((e ** 2).mean())
        Z, u = (X - X.mean(1, keepdims=True)) / sx, g / sx
        L = np.geomspace(1e-3, 10, 12)
        cut = max(int(n * .7), 2)

        def fit(Z, u, l):
            if how == "eridge":
                return np.linalg.solve(Z.T @ Z / len(u) + l * np.eye(K), Z.T @ u / len(u))
            b, a = np.zeros(K), (Z ** 2).mean(0) + 1e-12
            r = u.copy()
            for _ in range(60):
                b0 = b.copy()
                for j in range(K):
                    r += Z[:, j] * b[j]
                    v = Z[:, j] @ r / len(u)
                    b[j] = np.sign(v) * max(abs(v) - l / 2, 0) / a[j]
                    r -= Z[:, j] * b[j]
                if np.abs(b - b0).max() < 1e-7:
                    break
            return b
        o = np.argsort(t, kind="stable")
        a, b_ = o[:cut], o[cut:]
        sc = [((u[b_] - Z[b_] @ fit(Z[a], u[a], l)) ** 2).mean() for l in L] if len(b_) > 1 else [0] * len(L)
        w = eq + fit(Z, u, L[len(L) - 1 - int(np.argmin(sc[::-1]))])
        return 0., w + (1 - w.sum()) / K
    elif how == "bma":
        s = np.maximum(m, 1e-300)
        l = -.5 * n * np.log(s)
        w = np.exp(l - l.max())
    else:
        w = eq
    s = w.sum()
    return c, w / s if np.isfinite(s) and abs(s) > 1e-9 else eq


def _online(how, E, A, F, ends):
    """Weights before each date; losses arrive when the outcome is known. F: K x O x H."""
    K, O, H = F.shape
    sq = np.nanmean((A[None] - F.mean(0)[None]) ** 2) or 1.
    ev = sorted((E[i] + h + 1, i, h) for i in range(O) for h in range(H) if np.isfinite(A[i, h]))
    W = np.full((O + 1, K), 1 / K)
    p, R, V, mx = np.full(K, 1 / K), np.zeros(K), np.zeros(K), np.full(K, 1e-12)
    q, eta = 0, min(1.5, np.sqrt(8 * np.log(K) / max(len(ev), 1)) * 1.5)
    P = np.full((O, K), 1 / K)
    for i in range(O + 1):
        while q < len(ev) and ev[q][0] <= ends[i]:
            _, a, h = ev[q]
            q += 1
            f = F[:, a, h]
            pa = P[a]
            y = A[a, h]
            l = 2 * (pa @ f - y) * f / sq                                      # gradient trick: linear losses
            r = pa @ l - l
            if how in ("ewa", "fs"):
                w = p * np.exp(-eta * np.clip((y - f) ** 2 / sq, 0, 30))
                w = w / w.sum() if w.sum() > 0 else np.full(K, 1 / K)
                p = w if how == "ewa" else .95 * w + .05 / K
            elif how == "poly":
                R += r
                V += r ** 2
                w = np.maximum(R, 0) / (1 + V)
                p = w / w.sum() if w.sum() > 0 else np.full(K, 1 / K)
            else:
                mx = np.maximum(mx, np.abs(r))
                V += r ** 2
                et = np.minimum(1 / (2 * mx), np.sqrt(np.log(K) / np.maximum(V, 1e-12)))
                R += r - et * r ** 2
                w = np.log(et) + et * R
                w = np.exp(w - w.max())
                p = w / w.sum()
        W[i] = p
        if i < O:
            P[i] = p
    return W


def recursive(E, A, F, how, first=4, win=0):
    """Weights at every date from outcomes that were known there. F: methods x dates x horizons. Returns constants and weights, dates + 1 rows."""
    K, O, H = F.shape
    ends = np.r_[E, 10 ** 9]
    if how in ("ewa", "poly", "boa", "fs"):
        return np.zeros(O + 1), _online(how, E, A, F, ends)
    C, W = np.zeros(O + 1), np.full((O + 1, K), 1 / K)
    ts = E[:, None] + np.arange(1, H + 1)
    ok = np.isfinite(A)
    sh = np.sqrt(np.nanmean((A - F.mean(0)) ** 2, 0))                          # horizons on one scale
    sh = np.where(np.isfinite(sh) & (sh > 0), sh, 1.) / (np.nanmean(sh) or 1.)
    for i in range(O + 1):
        k = ok & (ts <= ends[i])
        if win:
            k &= np.arange(O)[:, None] >= i - win
        if k.any(1).sum() < first:
            continue
        a, h = np.nonzero(k)
        y, X = A[a, h], F[:, a, h].T
        if how == "gr":
            c, w = _batch(how, X, y, ts[a, h], K)
        else:
            z = X.mean(1)
            c, w = _batch(how, z[:, None] + (X - z[:, None]) / sh[h][:, None], z + (y - z) / sh[h], ts[a, h], K)
        C[i], W[i] = c, w
    return C, W


def combine(E, A, F, f, how, first=4, win=0):
    """Forecasts at the past dates, forecast now, weights over time."""
    if how == "mean":
        return F.mean(0), f.mean(0), np.full((len(E) + 1, len(F)), 1 / len(F))
    if how == "median":
        return np.median(F, 0), np.median(f, 0), None
    if how == "trim":
        return stats.trim_mean(F, .2, 0), stats.trim_mean(f, .2, 0), None
    if how == "wins":
        g = lambda M: np.clip(M, np.quantile(M, .2, 0), np.quantile(M, .8, 0)).mean(0)
        return g(F), g(f), None
    C, W = recursive(E, A, F, how, first, win)
    return C[:-1, None] + np.einsum("ok,koh->oh", W[:-1], F), C[-1] + W[-1] @ f, W


# ==================================================================== distributions
POOL = {"lin": "Linear pool: mixture of the distributions", "vin": "Quantile averaging (Vincent)", "log": "Logarithmic pool", "blp": "Beta-transformed linear pool", "med": "Median of the quantiles"}
WT = {"eq": "Equal", "crps": "Inverse CRPS", "log": "Best past log score (Hall and Mitchell)", "opt": "Best past CRPS"}


def _cdf(q, g):
    q = np.maximum.accumulate(q) + np.arange(len(q)) * 1e-9 * (np.ptp(q) + 1e-9)
    z = np.interp(g, q, TAUS)
    a, b = (q[1] - q[0]) / (TAUS[1] - TAUS[0]) + 1e-12, (q[-1] - q[-2]) / (TAUS[-1] - TAUS[-2]) + 1e-12
    z = np.where(g < q[0], TAUS[0] * np.exp((g - q[0]) / (a * TAUS[0])), z)
    return np.where(g > q[-1], 1 - (1 - TAUS[-1]) * np.exp(-(g - q[-1]) / (b * (1 - TAUS[-1]))), z)


def grid(Q, n=401):
    r = Q[:, -1].max() - Q[:, 0].min()
    return np.linspace(Q[:, 0].min() - .25 * r, Q[:, -1].max() + .25 * r, n)


def pool(Q, w, how, ab=(1., 1.)):
    """Q: methods x quantiles. One distribution."""
    if how == "vin":
        return w @ Q
    if how == "med":
        return np.median(Q, 0)
    g = grid(Q)
    P = np.array([_cdf(q, g) for q in Q])
    if how in ("lin", "blp"):
        c = w @ P
        if how == "blp":
            c = stats.beta.cdf(np.clip(c, 1e-9, 1 - 1e-9), *ab)
    else:
        d = np.maximum(np.gradient(P, g, axis=1), 1e-300)
        l = w @ np.log(d)
        d = np.exp(l - l.max())
        c = np.cumsum(d)
        c = c / c[-1]
    c = np.maximum.accumulate(c) + np.arange(len(g)) * 1e-12
    return np.interp(TAUS, c, g)


def dens_at(q, y):
    """Density of a distribution given by quantiles, at y."""
    h = max((q[-1] - q[0]) / 60, 1e-12)
    a, b = _cdf(q, np.array([y - h, y + h]))
    return max((b - a) / (2 * h), 1e-12)


def pin(Q, y):
    """CRPS from quantiles; Q: ... x quantiles."""
    u = np.asarray(y)[..., None] - Q
    return 2 * np.trapezoid(np.maximum(TAUS * u, (TAUS - 1) * u), TAUS, axis=-1)


def dweights(Q, y, how):
    """Q: methods x cases x quantiles."""
    K = len(Q)
    if how == "eq" or len(y) < 4:
        return np.full(K, 1 / K)
    if how == "crps":
        w = 1 / np.maximum(np.array([pin(q, y).mean() for q in Q]), 1e-300)
        return w / w.sum()
    if how == "log":
        D = np.array([[dens_at(q[i], y[i]) for i in range(len(y))] for q in Q])
        w = np.full(K, 1 / K)
        for _ in range(400):                                                   # EM steps of Hall and Mitchell (2007), Conflitti et al. (2015)
            v = (w[:, None] * D / (w @ D)).mean(1)
            if np.abs(v - w).max() < 1e-7:
                break
            w = v
        return w
    f = lambda w: pin(np.tensordot(w, Q, 1), y).mean()
    r = optimize.minimize(f, np.full(K, 1 / K), bounds=[(0, 1)] * K, constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1}], method="SLSQP", options=dict(maxiter=60))
    w = np.maximum(r.x, 0)
    return w / w.sum()


def pit_of(q, y):
    return float(_cdf(q, np.array([y]))[0])


def beta_ab(u):
    """Parameters of the beta transformation from past PIT values."""
    if len(u) < 8:
        return 1., 1.
    u = np.clip(u, .005, .995)
    r = optimize.minimize(lambda v: -stats.beta.logpdf(u, *np.exp(v)).sum() + 2 * (v ** 2).sum(), [0., 0.], method="Nelder-Mead")
    return tuple(np.clip(np.exp(r.x), .3, 4))


# ==================================================================== FFORMA
def simulate(n, s, rng):
    """A random series: mixture of trends, seasons, memories and shocks (in the spirit of GRATIS)."""
    t = np.arange(n)
    e = rng.standard_t(rng.integers(4, 30), n) * np.exp(.3 * rng.normal() * np.sin(t / n * 3))
    k = rng.integers(4)
    if k == 0:
        a = rng.uniform(-.5, .97)
        x = np.zeros(n)
        for i in range(1, n):
            x[i] = a * x[i - 1] + e[i]
    elif k == 1:
        x = np.cumsum(e) + rng.normal(0, .3) * t
    elif k == 2:
        b, l, x = rng.normal(0, .1), 0., np.zeros(n)
        for i in range(n):
            b += .05 * e[i]
            b *= .97
            l += b + .3 * e[i]
            x[i] = l + e[i]
    else:
        x = np.where(t > n * rng.uniform(.2, .9), rng.normal(0, 4), 0) + e + rng.normal(0, .08) * t
    if s > 1 and rng.random() < .75:
        p = rng.normal(0, 1, s)
        x = x + rng.uniform(.3, 5) * p[t % s] * (1 + rng.uniform(-.3, 1) * t / n)
    x = x - x.min() + rng.uniform(1, 20) * (np.std(x) + .1)
    return x


def features(y, s):
    from . import desc
    y = np.asarray(y, float)
    n = len(y)
    z = (y - y.mean()) / (y.std() or 1)
    ac = lambda v, k: float(np.corrcoef(v[k:], v[:-k])[0, 1]) if len(v) > k + 3 and np.std(v[k:]) > 0 and np.std(v[:-k]) > 0 else 0.
    d = np.diff(z)
    t = np.linspace(-1, 1, n)
    b = np.polyfit(t, z, 2)
    w = max(s, 5)
    tr = np.convolve(np.pad(z, w // 2, mode="edge"), np.ones(w) / w, "same")[w // 2:][:n]
    r = z - tr
    if s > 1 and n >= 2 * s:
        S = np.array([r[j::s].mean() for j in range(s)])
        S = S - S.mean()
        g = r - S[np.arange(n) % s]
    else:
        S, g = np.zeros(1), r
    v = lambda a: float(np.var(a))
    k = max(4, n // 10)
    M = [z[i:i + k] for i in range(0, n - k + 1, k)]
    f = np.abs(np.fft.rfft(z)[1:]) ** 2
    f = f / f.sum()
    return np.array([n, s, max(0, 1 - v(g) / max(v(tr + g - tr.mean()), 1e-9)), max(0, 1 - v(g) / max(v(r), 1e-9)), b[1], b[0], ac(z, 1), ac(d, 1), ac(np.diff(d), 1), ac(z, s) if s > 1 else 0, ac(d, s) if s > 1 else 0, ac(g, 1), np.var([a.mean() for a in M]), np.var([a.var() for a in M]), stats.skew(d), min(stats.kurtosis(d), 30), v(d), float(-(f * np.log(f + 1e-12)).sum() / np.log(len(f))), (np.diff(np.sign(z - np.median(z))) != 0).mean(), y.std() / (abs(y.mean()) + 1e-9), abs(z[-1] - z[-min(n, w):].mean()), ac(np.abs(g), 1)])


FEAT = ["Length", "Season length", "Strength of trend", "Strength of season", "Slope", "Curvature", "Autocorrelation 1", "Autocorrelation 1, changes", "Autocorrelation 1, second changes", "Autocorrelation of the season", "Autocorrelation of the season, changes", "Autocorrelation of the rest", "Stability of the mean", "Stability of the variance", "Skewness of changes", "Kurtosis of changes", "Variance of changes", "Spectral entropy", "Crossings of the median", "Spread over mean", "Distance of the last value", "Volatility clusters"]


def pool_methods(y, H, s, keys):
    """Quick forecasts of the pool, one row each."""
    from . import fc
    F = []
    for k in keys:
        if k in ("naive", "snaive", "drift", "mean", "theta", "ses"):
            F.append(np.asarray(fc.simple(k, y, s, H), float))
        else:
            m = fc.METHODS[k]
            r = fc.once(m, y, H, fc.Data(s), {q.n: q.value("quick") for q in m.opts}, "none", "none" if m.can["season"] or s < 2 else "auto")
            F.append(r.mean)
    F = np.array(F)
    lo, hi = y.min() - 3 * np.ptp(y), y.max() + 3 * np.ptp(y)
    return np.clip(np.where(np.isfinite(F), F, y[-1]), lo, hi)


def loss_owa(F, A, y, s):
    """Error of each method over that of the seasonal naive, on the same case."""
    k = s if s > 1 and len(y) > 2 * s else 1
    b = np.abs(y[k:] - y[:-k]).mean() + 1e-9
    a = np.abs(F - A).mean(1) / b
    p = (2 * np.abs(F - A) / (np.abs(F) + np.abs(A) + 1e-9)).mean(1)
    return a, p


def fforma(y, H, s, keys, others=(), nsim=300, seed=1, trees=200, cb=lambda v: None):
    """Montero-Manso et al. (2020): boosting maps the features of a series to weights that minimise the expected error."""
    import xgboost as xgb
    rng = np.random.default_rng(seed)
    X, L, src = [], [], []
    mn = max(3 * s if s > 1 else 16, 16)

    def add(z, q):
        try:
            a, p = loss_owa(pool_methods(z[:-H], H, s, keys), z[-H:], z[:-H], s)
        except (ModelError, np.linalg.LinAlgError, ValueError, IndexError):
            return
        if np.isfinite(a).all():
            X.append(features(z[:-H], s)), L.append(a), src.append(q)
    n = len(y)
    for z0, q in [(y, "own")] + [(o, "other") for o in others]:
        cut = len(z0) - (H if q == "own" else 0)                               # the last season of outcomes of the own series stays out
        E = np.unique(np.linspace(mn + H, cut, 25 if q == "own" else 12).astype(int)) if cut > mn + H else []
        for e in E:
            add(z0[:e], q)
    for i in range(nsim):
        m = int(rng.integers(mn, max(mn + 1, min(len(y), 240)))) + H
        add(simulate(m, s, rng), "sim")
        cb((i + 1) / nsim * .8)
    X, L = np.array(X), np.array(L)
    if len(X) < 40:
        raise ModelError("Too few training cases. Raise the number of simulated series.")
    L = np.minimum(L, np.quantile(L, .98))
    w0 = np.where(np.array(src) == "sim", 1., 3.)
    K = len(keys)

    def obj(pred, dm):
        P = np.exp(pred.reshape(-1, K) - pred.reshape(-1, K).max(1, keepdims=True))
        P /= P.sum(1, keepdims=True)
        l = LL[0]
        m = (P * l).sum(1, keepdims=True)
        w = dm.get_weight()[:, None]
        g = P * (l - m) * w
        h = np.maximum(P * (1 - P) * np.abs(l - m), 1e-3) * w
        return g, h
    LL = {}
    j = rng.permutation(len(X))
    va, tr = j[:len(j) // 5], j[len(j) // 5:]
    P0 = dict(max_depth=5, eta=.1, subsample=.8, colsample_bytree=.7, num_class=K, disable_default_eval_metric=1, seed=seed, nthread=2, min_child_weight=.1, reg_lambda=2)

    def soft(m, Q, it=None):
        p = m.predict(xgb.DMatrix(Q), output_margin=True, iteration_range=(0, it) if it else (0, 0)).reshape(len(Q), K)
        p = np.exp(p - p.max(1, keepdims=True))
        return p / p.sum(1, keepdims=True)

    def train(i, r, ev=None):
        d = xgb.DMatrix(X[i], label=np.zeros(len(i)), weight=w0[i])
        LL[0] = L[i]
        return xgb.train(P0, d, r, obj=obj)
    m = train(tr, trees)
    G = list(range(10, trees + 1, 10))
    c = [(soft(m, X[va], r) * L[va]).sum(1).mean() for r in G]
    r = G[int(np.argmin(c))]
    m = train(np.arange(len(X)), r)
    val = dict(rounds=r, curve=(G, c), fforma=min(c), mean=L[va].mean(), best=L[va][:, np.argmin(L[tr].mean(0))].mean(), oracle=L[va].min(1).mean(), n=len(X), src={q: src.count(q) for q in ("own", "other", "sim")}, loss=L.mean(0))
    im = m.get_score(importance_type="gain")
    imp = np.array([im.get(f"f{j}", 0.) for j in range(X.shape[1])])
    return (lambda z: soft(m, features(z, s)[None])[0]), val, imp / max(imp.sum(), 1e-12), X
