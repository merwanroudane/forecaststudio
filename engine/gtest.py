"""Tests around a GARCH model: before it, and of its specification after it.

Li and Mak (1994), Li and Li (2005), Wong and Ling (2005), Fisher and Gallagher (2012), Lundbergh and Terasvirta (2002), Engle and Ng (1993), Halunga and Orme (2009),
Lee and King (1993), Hong and Shehadeh (1999), Hansen (1982), Hong and Li (2005), Christoffersen and Pelletier (2004), Acerbi and Szekely (2014), Lamoureux and Lastrapes (1990)."""
import math
import numpy as np
from scipy import optimize, special, stats
from . import garch as G
from .nbx import jit

CH = lambda v, k: float(stats.chi2.sf(v, k)) if k > 0 and np.isfinite(v) else np.nan


# ================================================================ before the model
def leeking(e, m):
    """One-sided test of ARCH effects, most powerful near constant variance."""
    q = e ** 2
    s = np.sum([q[m - i:len(q) - i] for i in range(1, m + 1)], 0)
    u = q[m:] / q.mean() - 1
    n = len(u)
    v = math.sqrt(n * (s @ s) - s.sum() ** 2)
    a = float(n * (u @ s) / math.sqrt(u @ u) / v) if v > 0 else np.nan
    return a, float(stats.norm.sf(a))


def hongshehadeh(e, M):
    """Spectral test of ARCH effects with the Daniell kernel: every lag, weighted downwards."""
    n = len(e)
    j = np.arange(1, n - 1)
    r = G._acf2(e ** 2, n - 2)
    x = math.sqrt(3) * j / M
    k = np.sin(np.pi * x) / (np.pi * x)
    C, D = ((1 - j / n) * k ** 2).sum(), ((1 - j / n) * (1 - (j + 1) / n) * k ** 4).sum()
    a = float((n * (k ** 2 * r ** 2).sum() - C) / math.sqrt(2 * D))
    return a, float(stats.norm.sf(a))


def rankbox(e, m):
    """Ljung-Box on the ranks of the squares: not disturbed by outliers."""
    return G.box(stats.rankdata(e ** 2), m)[:2]


def before(e, lags):
    """Rows: name, statistic, law, p-value, null hypothesis."""
    n, nu, R = len(e), "constant variance", []
    L = lambda k: f"{k} lag{'s' * (k > 1)}"
    lags = [k for k in lags if k < n // 4]
    for k in lags:
        a, p = G.archlm(e, k)
        R.append((f"Engle ARCH LM, {L(k)}", a, f"χ²({k})", float(p), nu))
    for k in lags:
        a, p, w, pw = G.box(e ** 2, k)
        R.append((f"McLeod and Li, {L(k)}", a, f"χ²({k})", float(p), nu))
    for k in lags:
        a, p, w, pw = G.box(e ** 2, k)
        R.append((f"Weighted McLeod and Li, {L(k)}", w, "Gamma", float(pw), nu))
    for k in lags:
        a, p = leeking(e, k)
        R.append((f"Lee and King, one-sided, {L(k)}", a, "N(0, 1)", p, nu))
    for k in lags:
        a, p = rankbox(e, k)
        R.append((f"Ranks of the squares, {L(k)}", a, f"χ²({k})", float(p), nu))
    for M in sorted({max(3, int(round(3 * n ** .2))), max(5, int(round(5 * n ** .2)))}):
        a, p = hongshehadeh(e, M)
        R.append((f"Hong and Shehadeh, bandwidth {M}", a, "N(0, 1)", p, nu))
    return R


def bias(e):
    """Engle and Ng (1993) on the residuals of the mean equation: does the sign of a shock say something about the next variance?"""
    return [(a, b, c, "no asymmetry") for a, b, c in G.signbias(e / e.std(), e)]


# ================================================================ after the model: conditional moments
class Moments:
    """Moment tests whose law allows for the estimation of every coefficient, valid for any law of the errors: derivatives of the residuals and of the variance, and the influence of the estimates."""

    def __init__(s, g):
        s.g, s.n, s.z = g, g.n, g.z
        s.fr = np.flatnonzero(np.isfinite(np.diag(g.V1)) & (np.diag(g.V1) > 0) & np.isfinite(g.U).all(0) & np.isfinite(g.De).all(0) & np.isfinite(g.Dh).all(0))
        s.sd = np.sqrt(g.h)
        z, k = g.z, g.id
        s.X1, s.X2 = g.De[:, s.fr] / s.sd[:, None], g.Dh[:, s.fr]
        s.Dz = s.X1 - .5 * z[:, None] * s.X2
        xi, nu = g.tailpar(g.b)
        d = 1e-5 * (1 + np.abs(z))
        f = lambda v: G.logpdf(v, G.DI[g.dist], xi, nu)
        s.dl = (f(z + d) - f(z - d)) / (2 * d)               # slope of the log density
        s.sh = np.where(s.fr >= k, g.U[:, s.fr], 0.)          # scores of the shape of the law
        s.A = g.V1[np.ix_(s.fr, s.fr)] * g.n
        u, X1, X2, S = .5 * (1 + z * s.dl), s.X1, s.X2, s.sh
        n = g.n
        C = -(s.dl * u).mean() * (X1.T @ X2 / n) + np.outer(X1.mean(0), (s.dl[:, None] * S).mean(0)) - np.outer(X2.mean(0), (u[:, None] * S).mean(0))
        B = (s.dl ** 2).mean() * (X1.T @ X1 / n) + (u ** 2).mean() * (X2.T @ X2 / n) + S.T @ S / n + C + C.T
        s.O = s.A @ B @ s.A

    def test(s, a, da, W, t0=0):
        """Mean of a(z) W is zero. a: values, da: derivatives at each period, W: known one period before; t0: periods left out."""
        return s.many([(a, da, W)], t0)

    def many(s, L, t0=0):
        """Several families at once. The variance uses the independence of the standardized errors from the past, which keeps the level with heavy tails."""
        n = s.n - t0
        L = [(a[t0:], da[t0:], np.asarray(W, float).reshape(s.n, -1)[t0:]) for a, da, W in L]
        z = s.z[t0:]
        m = np.concatenate([(a[:, None] * W).mean(0) for a, _, W in L])
        D = np.vstack([(W * da[:, None]).T @ s.Dz[t0:] / n for _, da, W in L])
        C = np.vstack([(a * s.dl[t0:]).mean() * (W.T @ s.X1[t0:] / n) - .5 * (a * (1 + z * s.dl[t0:])).mean() * (W.T @ s.X2[t0:] / n) + np.outer(W.mean(0), (a[:, None] * s.sh[t0:]).mean(0)) for a, _, W in L])
        S = np.block([[(a * b).mean() * (V.T @ W / n) for b, _, W in L] for a, _, V in L])
        K = C @ s.A @ D.T
        S = S + K + K.T + D @ s.O @ D.T
        c = np.sqrt(np.maximum(np.diag(S), 1e-300))
        w, Q = np.linalg.eigh(S / np.outer(c, c))
        i = w > 1e-3
        v = float(n * (((m / c) @ Q[:, i]) ** 2 / w[i]).sum())
        return v, int(i.sum()), CH(v, int(i.sum()))

    def lagm(s, x, m):
        return np.column_stack([np.r_[np.zeros(k), x[:-k]] for k in range(1, m + 1)])


def after(g, lags):
    """Groups of rows: name, statistic, law, p-value, null hypothesis."""
    M = Moments(g)
    z, h, e, n = g.z, g.h, g.e, g.n
    q, a = z ** 2, np.abs(z)
    L = lambda k: f"{k} lag{'s' * (k > 1)}"
    row = lambda nm, r, nu: (nm, r[0], f"χ²({r[1]})", r[2], nu)
    lags = [k for k in lags if k < n // 5]
    o1 = np.ones(n)
    R = {}
    G1 = []
    for k in lags:
        G1.append(row(f"Residuals, {L(k)}", M.test(z, o1, M.lagm(z, k), k), "no serial correlation"))
    for k in lags:
        G1.append(row(f"Li and Mak, squared residuals, {L(k)}", M.test(q - 1, 2 * z, M.lagm(q - 1, k), k), "no ARCH left"))
    for k in lags:
        G1.append(row(f"Li and Li, absolute residuals, {L(k)}", M.test(a - a.mean(), np.sign(z), M.lagm(a - a.mean(), k), k), "no ARCH left"))
    for k in lags:
        W1, W2 = M.lagm(z, k), M.lagm(q - 1, k)
        G1.append(row(f"Wong and Ling, residuals and squares together, {L(k)}", M.many([(z, o1, W1), (q - 1, 2 * z, W2)], k), "mean and variance are right"))
    gp = g.p + g.q
    for k in lags:
        if k > gp:
            G1.append((f"Weighted Li and Mak, {L(k)}", *_wlm(q, k, gp), "no ARCH left"))
    R["Portmanteau"] = G1
    neg = (np.r_[0., e[:-1]] < 0).astype(float)
    pe = np.r_[0., e[:-1]]
    ph = np.r_[h[0], h[:-1]]
    v2 = lambda W, t0=1: M.test(q - 1, 2 * z, W, t0)
    G2 = [row("Sign bias", v2(neg - neg.mean()), "no asymmetry left"),
          row("Negative size bias", v2(neg * pe / math.sqrt(h.mean())), "no asymmetry left"),
          row("Positive size bias", v2((1 - neg) * pe / math.sqrt(h.mean())), "no asymmetry left"),
          row("Sign and size bias together", v2(np.column_stack([neg - neg.mean(), neg * pe, (1 - neg) * pe])), "no asymmetry left"),
          row("Threshold term I(e < 0) e²", v2(neg * pe ** 2 / h), "no asymmetry left"),
          row("Smooth transition, third-order terms", v2(np.column_stack([pe ** 2, pe ** 3 / np.sqrt(ph), np.abs(pe) ** 3 / np.sqrt(ph)]) / h[:, None]), "linear in the squares")]
    R["Asymmetry and nonlinearity"] = G2
    k = g.p + 1
    G3 = []
    for m in (1, 2, 4):
        W = np.column_stack([np.r_[np.zeros(g.p + j), e[:n - g.p - j] ** 2] for j in range(1, m + 1)]) / h[:, None]
        G3.append(row(f"{m} more ARCH term{'s' * (m > 1)}", M.test(q - 1, 2 * z, W, g.p + m), "the orders are enough"))
    W = np.r_[np.full(g.q + 1, h[0]), h[:n - g.q - 1]] / h
    G3.append(row("One more GARCH term", M.test(q - 1, 2 * z, W, g.q + 1), "the orders are enough"))
    if not g.am:
        G3.append(row("Volatility in the mean", M.test(z, o1, M.sd / M.sd.mean(), 0), "the variance does not enter the mean"))
    x = np.column_stack([1 / h, pe ** 2 / h, ph / h])
    t = np.arange(1, n + 1) / n
    for j, nm in ((1, "first order"), (3, "third order")):
        W = np.column_stack([x * (t ** i)[:, None] for i in range(1, j + 1)])
        G3.append(row(f"Coefficients of the variance change smoothly, {nm}", M.test(q - 1, 2 * z, W, 1), "constant coefficients"))
    G3.append(row("Trend in the variance", M.test(q - 1, 2 * z, t - .5, 0), "no trend"))
    R["Orders and constant coefficients"] = G3
    return R


def _wlm(q, k, f):
    """Weighted Li-Mak statistic of Fisher and Gallagher (2012), as in the R packages WeightedPortTest and rugarch."""
    r = G._acf2(q, k)[f:]
    w = (k - np.arange(f + 1, k + 1) + f + 1) / k
    a = float(len(q) * (w * r ** 2).sum())
    v = 2 * k * k + 3 * k + 2 * k * f + 2 * f * f + 3 * f + 1
    return a, "Gamma", float(stats.gamma.sf(a, .75 * (k + f + 1) ** 2 * (k - f) / v, scale=2 / 3 * v / (k * (k + f + 1))))


# ================================================================ the law of the errors
def _gmm(z, m, lags):
    n = len(z) - lags
    T, H = [], []
    U = (z, z ** 2 - 1, z ** 3 - m[0], z ** 4 - m[1])
    for u in U:
        u = u[lags:]
        H.append(u[:, None])
        T.append(u.mean() / math.sqrt((u ** 2).mean() / n))
    for u in U[1:]:
        F = np.column_stack([u[lags:] * u[lags - j:len(u) - j] for j in range(1, lags + 1)])
        H.append(F)
        T.append(n * F.mean(0) @ np.linalg.pinv(F.T @ F / n) @ F.mean(0))
    F = np.hstack(H)
    F = F / np.sqrt((F ** 2).mean(0))
    return np.array(T + [n * F.mean(0) @ np.linalg.pinv(F.T @ F / n) @ F.mean(0)])


def gmm(g, lags=1, B=499, seed=1):
    """Orthogonality conditions (Hansen 1982; Nelson 1991): moments of the standardized residuals and their lagged products. p-values from samples of the assumed law, with mean zero and variance one like the residuals."""
    xi, nu = g.tailpar(g.b)
    x = G.GX / (1 - G.GX)
    J = G.GW / (1 - G.GX) ** 2
    m = [float((J * x ** k * (np.exp(G.logpdf(x, G.DI[g.dist], xi, nu)) + (-1) ** k * np.exp(G.logpdf(-x, G.DI[g.dist], xi, nu)))).sum()) for k in (3, 4)]
    if not np.isfinite(m[1]) or G._base(g.dist) == "std" and nu <= 4.05:
        m[1] = float((g.z ** 4).mean())
    o = _gmm(g.z, m, lags)
    rng = np.random.default_rng(seed)
    Z = G.draw(rng, (B, g.n), g.dist, xi, nu)
    Z = (Z - Z.mean(1)[:, None]) / Z.std(1)[:, None]
    D = np.array([_gmm(v, m, lags) for v in Z])
    N = f"{lags} lag{'s' * (lags > 1)}"
    nm = ["Third moment", "Fourth moment", f"Products of z², {N}", f"Products of z³, {N}", f"Products of z⁴, {N}", "All the conditions together"]
    return [(a, float(o[j]), "simulated", float((1 + (np.abs(D[:, j]) >= abs(o[j])).sum()) / (B + 1)), "as the model says" if j < 4 else "no dependence" if j < 7 else "the model is right") for j, a in enumerate(nm, 2)], m


@jit
def _bk(x, u, h):
    """Quartic kernel with the correction at the borders of [0, 1]."""
    K = lambda b: 15 / 16 * (b - 2 * b ** 3 / 3 + b ** 5 / 5)
    v = (x - u) / h
    if abs(v) >= 1:
        return 0.
    k = 15 / 16 * (1 - v * v) ** 2 / h
    if x < h:
        return k / (K(1.) + K(x / h))
    if x > 1 - h:
        return k / (K((1 - x) / h) + K(1.))
    return k


@jit
def _hl(u, p, h, x, w):
    """Squared distance between the joint density of the transforms at two dates and one."""
    n, G_ = len(u), len(x)
    B = np.empty((n, G_))
    for t in range(n):
        for i in range(G_):
            B[t, i] = _bk(x[i], u[t], h)
    out = np.empty(p)
    for j in range(1, p + 1):
        s = 0.
        g = B[j:].T.copy() @ B[:n - j].copy() / (n - j)
        for a in range(G_):
            for b in range(G_):
                s += w[a] * w[b] * (g[a, b] - 1) ** 2
        out[j - 1] = s
    return out


def hongli(u, p=4):
    """Hong and Li (2005): uniform and independent transforms. The statistics by moment keep the scaling of the paper."""
    n = len(u)
    h = u.std() * n ** (-1 / 6)
    x, w = np.polynomial.legendre.leggauss(40)
    x, w = .5 * (x + 1), .5 * w
    b = x
    t1 = (8 / 15 + b - 2 / 3 * b ** 3 + b ** 5 / 5) ** -2.
    t2 = b * (1 - b ** 2) ** 4 + 128 / 315 + 8 / 3 * b ** 3 - 24 / 5 * b ** 5 + 24 / 7 * b ** 7 - 8 / 9 * b ** 9
    A = ((1 / h - 2) * 5 / 7 + 2 * float((w * t1 * t2).sum())) ** 2 - 1
    V = 2 * (50 / 49 - 300 / 294 + 1950 / 1960 - 900 / 1568 + 450 / 2304) ** 2
    Q = (np.arange(n - 1, n - p - 1, -1) * h * _hl(u, p, h, x, w) - h * A) / math.sqrt(V)
    R = []
    L = max(p, int(round(4 * (n / 100) ** (2 / 9))) + 2)
    for m, l, nm in ((1, 1, "Mean"), (2, 2, "Variance"), (3, 3, "Skewness"), (4, 4, "Kurtosis"), (1, 2, "Volatility in the mean"), (2, 1, "Leverage")):
        a, c = (u - .5) ** m, (u - .5) ** l
        a, c = a - a.mean(), c - c.mean()
        j = np.arange(1, L)
        k = 1 - j / L
        r = np.array([a[i:] @ c[:-i] for i in j]) / n / (a.std() * c.std())
        s = float(((k ** 2 * (n - j) * r ** 2).sum() - (k ** 2).sum()) / math.sqrt(2 * (k ** 4).sum()))
        R.append((f"{nm}: past of order {l}, present of order {m}", s, "N(0, 1)", float(stats.norm.sf(s)), "no dependence"))
    W = float(Q.sum() / math.sqrt(p))
    R.append((f"Joint density of the transforms, {p} lags", W, "N(0, 1)", float(stats.norm.sf(W)), "the whole model is right"))
    return R


def fitlaw(g):
    """Does the assumed law fit? Distances between the empirical and the assumed distribution."""
    xi, nu = g.tailpar(g.b)
    u = np.clip(np.sort(G.cdf(g.z, g.dist, xi, nu)), 1e-12, 1 - 1e-12)
    n, i = g.n, np.arange(1, g.n + 1)
    k = max((i / n - u).max(), (u - (i - 1) / n).max())
    w = 1 / (12 * n) + ((u - (2 * i - 1) / (2 * n)) ** 2).sum()
    a = -n - ((2 * i - 1) * (np.log(u) + np.log(1 - u[::-1]))).sum() / n
    return {"Kolmogorov-Smirnov": float(k), "Cramér-von Mises": float(w), "Anderson-Darling": float(a)}


def lawsim(g, B=499, seed=1):
    """Distances with p-values from samples of the assumed law, standardized in the same way."""
    rng = np.random.default_rng(seed)
    xi, nu = g.tailpar(g.b)
    n, i = g.n, np.arange(1, g.n + 1)

    def f(z):
        u = np.clip(np.sort(G.cdf((z - z.mean()) / z.std(), g.dist, xi, nu)), 1e-12, 1 - 1e-12)
        return max((i / n - u).max(), (u - (i - 1) / n).max()), 1 / (12 * n) + ((u - (2 * i - 1) / (2 * n)) ** 2).sum(), -n - ((2 * i - 1) * (np.log(u) + np.log(1 - u[::-1]))).sum() / n
    o = np.array(f(g.z))
    D = np.array([f(G.draw(rng, n, g.dist, xi, nu)) for _ in range(B)])
    return [(a, float(o[j]), "simulated", float((1 + (D[:, j] >= o[j]).sum()) / (B + 1)), "the distribution is right") for j, a in enumerate(("Kolmogorov-Smirnov", "Cramér-von Mises", "Anderson-Darling"))]


# ================================================================ comparing models
def losses(r2, h):
    """Six loss functions of Hansen and Lunde (2005) for a variance forecast h and squared errors r2, one column each."""
    r2 = np.maximum(r2, 1e-300)
    s, c = np.sqrt(r2), np.sqrt(h)
    return {"MSE of the standard deviation": (s - c) ** 2, "MSE of the variance": (r2 - h) ** 2, "QLIKE": np.log(h) + r2 / h, "R²LOG": np.log(np.maximum(r2, 1e-12 * h) / h) ** 2, "MAE of the standard deviation": np.abs(s - c), "MAE of the variance": np.abs(r2 - h)}


def restrict(g, cb=None):
    """Likelihood ratio tests of simpler models: name, statistic, law, p-value, null hypothesis."""
    R = []

    def lr(nm, m, k, nu, edge=0):
        a = max(2 * (g.ll - m.ll), 0.)
        p = CH(a, k) if not edge else .5 * CH(a, k) + .5 * (CH(a, k - 1) if k > 1 else float(a <= 0))
        R.append((nm, a, f"χ²({k})" if not edge else f"half χ²({k})", p, nu))
    L = []
    if g.model in G.ASY and g.p:
        s = {"gjr": "garch", "tgarch": "avgarch", "aparch": "ngarch", "nagarch": "garch"}.get(g.model)
        if s:
            L.append(("Symmetric answer to shocks", dict(model=s), g.p, "γ = 0", 0))
    if g.model in ("aparch", "ngarch"):
        L.append(("Power of two", dict(model="gjr" if g.model == "aparch" else "garch"), 1, "δ = 2", 0))
        L.append(("Power of one", dict(model="tgarch" if g.model == "aparch" else "avgarch"), 1, "δ = 1", 0))
    if g.model == "garch" and g.q:
        L.append(("Integrated variance", dict(model="igarch"), 1, "α + β = 1", 0))
    if g.model == "csgarch":
        L.append(("One component", dict(model="garch"), 2, "no permanent component", 0))
    if g.model == "figarch" and g.p and g.q:
        L.append(("Short memory of the variance", dict(model="garch"), 0, "", 0))
    if g.model == "hygarch":
        L.append(("Fractionally integrated variance", dict(model="figarch"), 1, "κ = 1", 1))
    if g.model == "fiaparch":
        L.append(("Symmetric with squares", dict(model="figarch"), 2, "γ = 0, δ = 2", 0))
    b = G._base(g.dist)
    if g.dist in ("snorm", "sstd", "sged"):
        L.append(("Symmetric errors", dict(dist=b), 1, "no skewness", 0))
    if g.dist in ("std", "sstd"):
        L.append(("Errors without heavy tails", dict(dist="norm" if g.dist == "std" else "snorm"), 1, "normal tails", 1))
    if g.dist in ("ged", "sged"):
        L.append(("Shape of a normal law", dict(dist="norm" if g.dist == "ged" else "snorm"), 1, "shape = 2", 0))
    if g.am:
        L.append(("No volatility in the mean", dict(archm=0), 1, "the variance does not enter the mean", 0))
    if getattr(g, "frace", False):
        L.append(("Short memory of the mean", dict(frac=False), 1, "no fractional difference", 0))
    if hasattr(g, "order") and (g.arl or g.mal) and not g.seas[0] and not g.seas[2]:
        L.append(("No ARMA terms", dict(order=(0, g.order[1], 0), arl=None, mal=None), len(g.arl) + len(g.mal), "no serial correlation", 0))
    L = [a for a in L if a[2]]
    from .base import ModelError
    for i, (nm, new, k, nu, ed) in enumerate(L):
        try:
            lr(nm, g.clone(**new), k, nu, ed)
        except (ModelError, np.linalg.LinAlgError, ValueError, ZeroDivisionError):
            pass
        if cb:
            cb((i + 1) / len(L))
    return R


def breaks(g, D):
    """Persistence after dividing the residuals by the standard deviation of each regime of the variance (Lamoureux and Lastrapes 1990). D: first periods of the regimes."""
    e = g.e - g.e.mean()
    E = [0] + [int(d) for d in D] + [len(e)]
    u = np.concatenate([e[a:b] / max(e[a:b].std(), 1e-300) for a, b in zip(E[:-1], E[1:])]) * e.std()
    kw = dict(model=g.model, dist=g.dist, p=g.p, q=g.q, const=False)
    return G.Garch(e, **kw).fit(2), G.Garch(u, **kw).fit(2)


# ================================================================ value at risk
def duration(I):
    """Christoffersen and Pelletier (2004): the time between two exceedances has no memory."""
    I = np.asarray(I, bool)
    t = np.flatnonzero(I)
    if len(t) < 3:
        return np.nan, np.nan, np.nan
    D, C = list(np.diff(t)), [0] * (len(t) - 1)
    if not I[0]:
        D, C = [t[0] + 1] + D, [1] + C
    if not I[-1]:
        D, C = D + [len(I) - 1 - t[-1]], C + [1]
    D, C = np.array(D, float), np.array(C)

    def f(b):
        a = ((len(D) - C.sum()) / (D ** b).sum()) ** (1 / b)
        return float(np.where(C, -(a * D) ** b, b * math.log(a) + math.log(b) + (b - 1) * np.log(D) - (a * D) ** b).sum())
    r = optimize.minimize_scalar(lambda b: -f(b), bounds=(.01, 10), method="bounded", options=dict(xatol=1e-8))
    s = max(2 * (-r.fun - f(1.)), 0)
    return float(s), CH(s, 1), float(r.x)


def acerbi(y, mu, sd, v, es, a, draw, B=1999, seed=1):
    """Second test of Acerbi and Szekely (2014) of the expected shortfall; losses further out than forecast give small values. draw(rng, size): standardized errors of the model."""
    f = lambda x: np.where(x < v, (x - mu) / (es - mu), 0.).sum(-1) / (a * len(y)) - 1
    rng = np.random.default_rng(seed)
    o = float(f(y))
    d = f(mu + sd * draw(rng, (B, len(y))))
    return o, float((1 + (d >= o).sum()) / (B + 1))


def anatolyev(f, y):
    """Anatolyev and Gerko (2005): would trading on the sign of the forecast have paid?"""
    s, n = np.sign(f), len(y)
    p = .5 * (1 + s.mean())
    v = 4 / n ** 2 * p * (1 - p) * ((y - y.mean()) ** 2).sum()
    a = float(((s * y).mean() - s.mean() * y.mean()) / math.sqrt(v)) if v > 0 else np.nan
    return a, float(stats.norm.sf(a)) if np.isfinite(a) else np.nan
