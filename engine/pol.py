"""Evaluation of a policy or an event with time series: effects from draws, tests at a known date, placebo dates, power."""
import numpy as np
from scipy import stats
from .base import ModelError


# ================================================================ effects
def effects(E, F, level=.95):
    """E: draws of the effect (draws x periods), F: draws of the path without the policy, same shape. Pointwise, cumulative, mean and relative effects."""
    a = (1 - level) / 2
    q = lambda D, ax=0: np.quantile(D, [a, 1 - a], axis=ax)
    C = np.cumsum(E, 1)
    m = np.arange(1, E.shape[1] + 1)
    M = C / m
    S = F.sum(1)
    with np.errstate(all="ignore"):
        R = 100 * E.sum(1) / S
        Rt = 100 * E / F
        Rc = 100 * C / np.cumsum(F, 1)
    o = dict(level=level, m=len(m), n=len(E))
    for k, D in (("point", E), ("cum", C), ("run", M), ("rel", Rt), ("crel", Rc)):
        o[k] = (np.mean(D, 0), *q(D), np.std(D, 0, ddof=1))
    for k, d in (("avg", M[:, -1]), ("sum", C[:, -1]), ("pct", R)):
        o[k] = (d.mean(), *np.quantile(d, [a, 1 - a]), d.std(ddof=1))
    s = C[:, -1]
    n = len(s) + 1
    o["tail"] = min((s >= 0).sum() + 1, (s <= 0).sum() + 1) / n                # one side, as CausalImpact reports
    o["p"] = min(1., 2 * o["tail"])
    o["pt"] = np.minimum(1, 2 * np.minimum((E >= 0).sum(0) + 1, (E <= 0).sum(0) + 1) / n)
    o["pc"] = np.minimum(1, 2 * np.minimum((C >= 0).sum(0) + 1, (C <= 0).sum(0) + 1) / n)
    o["f"] = F.mean(0), *q(F)
    return o


def gauss(mean, V, S=4000, seed=1):
    """Draws of a normal vector; V may be singular."""
    w, U = np.linalg.eigh((V + V.T) / 2)
    r = np.random.default_rng(seed)
    z = r.standard_normal((S - S // 2, len(w)))
    z = np.vstack([z, -z])[:S]                                  # mirrored draws: their mean is exact
    return mean + (z * np.sqrt(np.maximum(w, 0))) @ U.T


def student(mean, V, df, S=4000, seed=1):
    r = np.random.default_rng(seed + 1)
    D = gauss(np.zeros(len(mean)), V, S, seed)
    c = r.chisquare(df, S - S // 2)
    return mean + D * np.sqrt(df / np.r_[c, c][:S])[:, None]


def scores(e, y=None):
    """Quality of a counterfactual where nothing happened: errors e."""
    r = dict(rmse=float(np.sqrt(np.mean(e ** 2))), mae=float(np.mean(np.abs(e))), bias=float(np.mean(e)))
    if y is not None:
        s = np.sum((y - y.mean()) ** 2)
        r["r2"] = float(1 - np.sum(e ** 2) / s) if s > 0 else np.nan
        with np.errstate(all="ignore"):
            r["mape"] = float(100 * np.mean(np.abs(e / y))) if (np.abs(y) > 0).all() else np.nan
        r["corr"] = float(np.corrcoef(y, y - e)[0, 1]) if np.std(y - e) > 0 else np.nan
    return r


# ================================================================ long-run variance
def nwlag(n):
    return int(np.floor(4 * (n / 100) ** (2 / 9)))


def lrv(u, L=None, prew=False):
    """Bartlett long-run variance about zero; prew: first-order prewhitening."""
    u = np.asarray(u, float)
    n = len(u)
    L = nwlag(n) if L is None else int(L)
    r = 0.
    if prew and n > 6:
        r = float(np.clip(u[1:] @ u[:-1] / max(u[:-1] @ u[:-1], 1e-300), -.97, .97))
        u = u[1:] - r * u[:-1]
        n -= 1
    s = u @ u / n + 2 * sum((1 - j / (L + 1)) * (u[j:] @ u[:-j]) / n for j in range(1, min(L, n - 1) + 1))
    return max(s, 1e-300) / (1 - r) ** 2


def meantest(e, L=None, df=None):
    """Is the mean of a dependent series zero? Mean, standard error, t, p."""
    n = len(e)
    m = float(np.mean(e))
    s = np.sqrt(lrv(e - m, L, n > 20) / n)
    t = m / s if s > 0 else np.nan
    return m, s, t, float(2 * stats.t.sf(abs(t), df or n - 1))


# ================================================================ a known date
def chow(y, X, n0):
    """Chow (1960): change of all the coefficients, and prediction test for the periods after n0; robust Wald version (HAC)."""
    n, k = X.shape
    rss = lambda a, b: (lambda r: r @ r)(b - a @ np.linalg.lstsq(a, b, rcond=None)[0])
    out = []
    s0, s1 = rss(X, y), rss(X[:n0], y[:n0])
    m = n - n0
    if n0 > k:
        F = ((s0 - s1) / m) / (s1 / (n0 - k))
        out.append(("Chow prediction test", F, float(stats.f.sf(F, m, n0 - k)), "the periods after the date follow the model of the periods before"))
    if m > k and n0 > k:
        s2 = rss(X[n0:], y[n0:])
        F = ((s0 - s1 - s2) / k) / ((s1 + s2) / (n - 2 * k))
        out.append(("Chow test of the coefficients", F, float(stats.f.sf(F, k, n - 2 * k)), "all the coefficients are the same before and after"))
        d = np.r_[np.zeros(n0), np.ones(m)][:, None]
        Z = np.column_stack([X, X * d])
        b = np.linalg.lstsq(Z, y, rcond=None)[0]
        u = y - Z @ b
        V = nwcov(Z, u, nwlag(n))
        V = V[k:, k:]
        if np.linalg.cond(V) < 1e14:
            W = float(b[k:] @ np.linalg.solve(V, b[k:]))
            out.append(("Same test, robust to autocorrelation (Wald)", W, float(stats.chi2.sf(W, k)), "all the coefficients are the same before and after"))
    return out


def nwcov(X, u, L):
    """Newey-West covariance with the small-sample factor n/(n-k)."""
    n, k = X.shape
    A = np.linalg.pinv(X.T @ X)
    H = X * u[:, None]
    S = H.T @ H
    for j in range(1, min(int(L), n - 1) + 1):
        G = H[j:].T @ H[:-j]
        S += (1 - j / (L + 1)) * (G + G.T)
    return A @ S @ A * n / max(n - k, 1)


def endtest(y, X, n0, kind="S"):
    """Instability in the last periods when they are too few for a Chow test. S: Andrews (2003), stationary regressors.
    P and R: Andrews and Kim (2006), cointegrated series, sum of squares and sum of squared partial sums.
    Statistic, p-value from the blocks of the same length before the date, those statistics."""
    n, k = X.shape
    m = n - n0
    if n0 < max(2 * m, k + m + 5) and kind == "S" or n0 < k + m + 4:
        return None
    ols = lambda a, b: np.linalg.lstsq(a, b, rcond=None)[0]
    if kind == "S":
        b = ols(X, y)
        u = y - X @ b
        S = sum(np.outer(u[j:j + m], u[j:j + m]) for j in range(n0 + 1)) / (n0 + 1)
        Si = np.linalg.pinv(S)
        big = m >= k

        def st(bb, a):
            e, Z = y[a:a + m] - X[a:a + m] @ bb, X[a:a + m]
            if not big:
                return float(e @ Si @ e)
            A = Z.T @ Si @ e
            return float(A @ np.linalg.pinv(Z.T @ Si @ Z) @ A)
        s = st(b, n0)
        h = int(np.ceil(m / 2))
        J = []
        for a in range(n0 - m + 1):                             # leave out half a block, as Andrews recommends
            keep = np.ones(n0, bool)
            keep[a:a + h] = False
            J.append(st(ols(X[:n0][keep], y[:n0][keep]), a))
        J = np.array(J)
    else:
        f = (lambda e: float(e @ e)) if kind == "P" else (lambda e: float((np.cumsum(e[::-1]) ** 2).sum()))
        h = int(np.ceil(m / 2))
        b = ols(X[:n0 + h], y[:n0 + h])                         # versions P_c and R_c, the ones they recommend
        s = f(y[n0:] - X[n0:] @ b)
        J = []
        for a in range(n0 - m + 1):
            keep = np.ones(n0, bool)
            keep[a:a + h] = False
            J.append(f(y[a:a + m] - X[a:a + m] @ ols(X[:n0][keep], y[:n0][keep])))
        J = np.array(J)
    return s, float(np.mean(J >= s)), J


def trends(y, n0, L=None):
    """Was there already a change of slope before the date? Regression on the periods before: trend, its square, slope of the last third."""
    y0 = y[:n0]
    t = np.arange(n0) / n0
    out = []
    for nm, z, nul in (("Trend before the date", None, "no trend before the date"), ("Curved trend before the date", t ** 2, "the trend before the date is a straight line"),
                       ("Change of slope in the last third", np.maximum(t - 2 / 3, 0), "the slope did not change in the last third of the periods before")):
        X = np.column_stack([np.ones(n0), t] + ([z] if z is not None else []))
        if n0 <= X.shape[1] + 3:
            continue
        b = np.linalg.lstsq(X, y0, rcond=None)[0]
        u = y0 - X @ b
        s = np.sqrt(max(nwcov(X, u, nwlag(n0) if L is None else L)[-1, -1], 1e-300))
        out.append((nm, b[-1] / s, float(2 * stats.t.sf(abs(b[-1] / s), n0 - X.shape[1])), nul))
    return out


def supf(y, X, D, dates, B=499, seed=1, cb=None, L=None):
    """Date of the change not known: F statistic of the columns D(a) at every date a, sup with a sieve bootstrap under no change. D: function date -> columns."""
    n = len(y)
    Q = np.linalg.qr(X)[0]
    M = lambda A: A - Q @ (Q.T @ A)
    P = []
    for a in dates:
        Z = M(D(a))
        q, r = np.linalg.qr(Z)
        P.append(q[:, np.abs(np.diag(r)) > 1e-9 * max(1e-300, np.abs(np.diag(r)).max())])
    k = X.shape[1]

    def path(v):
        e = M(v)
        s = e @ e
        g = np.array([((q.T @ e) ** 2).sum() for q in P])
        return np.array([(a / q.shape[1]) / ((s - a) / (n - k - q.shape[1])) for a, q in zip(g, P)])
    F = path(y)
    fit = Q @ (Q.T @ y)
    phi, e = arsieve(y - fit)
    r = np.random.default_rng(seed)
    S = np.empty(B)
    for b in range(B):
        S[b] = path(fit + simar(phi, e, n, r)).max()
        if cb and b % 25 == 0:
            cb(b / B)
    s = F.max()
    return F, s, float((np.sum(S >= s) + 1) / (B + 1)), float(np.quantile(S, .95)), S


# ================================================================ autoregressive resampling
def arsieve(u, mx=None):
    """Autoregression of residuals with the order of AICc: coefficients and centred innovations."""
    u = np.asarray(u, float) - np.mean(u)
    n = len(u)
    mx = max(1, min(int(10 * np.log10(max(n, 10))), n // 5, 12)) if mx is None else mx
    best = None
    for p in range(mx + 1):
        Y = u[mx:]
        if p:
            X = np.column_stack([u[mx - j:n - j] for j in range(1, p + 1)])
            b = np.linalg.lstsq(X, Y, rcond=None)[0]
            e = Y - X @ b
        else:
            b, e = np.zeros(0), Y
        m = len(Y)
        c = m * np.log(max(e @ e, 1e-300) / m) + 2 * (p + 1) + 2 * (p + 1) * (p + 2) / max(m - p - 2, 1)
        if best is None or c < best[0] - 1e-9:
            best = c, b, e
    b, e = best[1], best[2]
    p = len(b)
    if p:                                                       # all the periods for the chosen order
        X = np.column_stack([u[p - j:n - j] for j in range(1, p + 1)])
        b = np.linalg.lstsq(X, u[p:], rcond=None)[0]
        e = u[p:] - X @ b
        C = np.zeros((p, p))
        C[0] = b
        C[1:, :-1] = np.eye(p - 1)
        z = np.abs(np.linalg.eigvals(C)).max()
        if z > .985:
            b = b * (.985 / z) ** np.arange(1, p + 1)
    return b, (e - e.mean()) * np.sqrt(len(e) / max(len(e) - p, 1))


def simar(phi, e, n, r, burn=100, S=None):
    """Series of length n from an autoregression with resampled innovations; S: that many at once."""
    from scipy.signal import lfilter
    k = 1 if S is None else S
    v = r.choice(e, (k, n + burn))
    x = lfilter([1.], np.r_[1., -np.asarray(phi)], v, axis=1)[:, burn:]
    return x[0] if S is None else x


# ================================================================ placebo
def placebo(fit, n0, m, first=None, most=40):
    """Fake dates among the periods before the policy. fit(a, b): mean effect when the policy is dated a and the sample ends at b.
    Dates, effects."""
    first = max(20, n0 // 3) if first is None else first
    A = np.arange(first, n0 - m + 1)
    if not len(A):
        return np.zeros(0, int), np.zeros(0)
    A = A[np.unique(np.linspace(0, len(A) - 1, min(most, len(A))).astype(int))]
    G = []
    for a in A:
        try:
            G.append(fit(int(a), int(a + m)))
        except (ModelError, np.linalg.LinAlgError, ValueError):
            G.append(np.nan)
    G = np.array(G, float)
    k = np.isfinite(G)
    return A[k], G[k]


def rankp(s, G):
    """Share of the placebo effects at least as large in size as s."""
    return float((np.sum(np.abs(G) >= abs(s)) + 1) / (len(G) + 1)) if len(G) else np.nan


# ================================================================ size of effect that can be seen
def mde(se, power=.8, alpha=.05, df=None):
    d = stats.t(df) if df else stats.norm
    return float((d.ppf(1 - alpha / 2) + d.ppf(power)) * se)


def powercurve(se, eff, alpha=.05, df=None):
    c = (stats.t(df) if df else stats.norm).ppf(1 - alpha / 2)
    z = np.abs(np.asarray(eff, float)) / se
    return stats.norm.sf(c - z) + stats.norm.cdf(-c - z)
