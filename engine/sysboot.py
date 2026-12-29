"""Bootstrap tests of the residuals of a system of equations: samples made by the estimated system, estimated again, tested again."""
import math
import numpy as np
from .base import ModelError
from . import vsys as V

DRAW = {"auto": "Suited to each test", "iid": "Resampled in pairs of periods", "wild": "Wild, signs", "normal": "Normal"}


class _R:
    """Residuals and regressors in the shape that the tests of the system expect."""

    def __init__(s, E, X, p):
        s.E, s.X, s.p = E, X, p


def level(Z, D0, p):
    """A vector autoregression from the series and the values of its fixed terms in the periods of the regression."""
    return V.Var(Z, p, np.vstack([np.zeros((p, D0.shape[1])), D0]))


def redo(M, Y):
    """Estimate the system again on a sample: residuals and regressors."""
    if hasattr(M, "redo"):
        return M.redo(Y)
    if isinstance(M, V.Var):
        _, _, E, _ = M.refit(Y)
        return E, np.column_stack([M.D[M.p:]] + [Y[M.p - j:M.T - j] for j in range(1, M.p + 1)])
    if isinstance(M, V.Vecm):
        _, _, E, _ = M.refit(Y)
        d, p = np.diff(Y, axis=0), M.p
        return E, np.column_stack([np.column_stack([Y[p - 1:-1], M.Lr]) @ M.b, M.U] + [d[p - 1 - j:len(d) - j] for j in range(1, p)])
    from . import fmvar as F
    r = F.K.rbfm(Y - F.mean(Y, M.det), M.p, M.kern, M.bw, False, False, getattr(M, "ver", "chang"))
    return (r["E"] if not M.ols else r["Y"] - r["X"] @ r["ols"].T), r["X"]


def values(E, X, p, hs, hp, qs, less):
    """name -> (kind of draws, statistic)."""
    M = _R(E, X, p)
    o = {}
    for h in hs:
        o[f"Serial correlation, lags 1 to {h}: LM" if h > 1 else "Serial correlation, lag 1: LM"] = ("wild", V.serial(M, h, X)["lm"], "no serial correlation")
    for h, _, a, df, *_ in V.portmanteau(M, hp, less) if hp else []:
        if df > 0:
            o[f"Portmanteau, {h} lags, adjusted"] = ("wild", a, "no serial correlation")
    for q in qs:
        a = V.march(E, q)
        if a:
            o[f"Multivariate ARCH, lag{f's 1 to {q}' if q > 1 else ' 1'}"] = ("iid", a[0], "constant variances and covariances")
    a = V.white(M, X)
    if a:
        o["White, without cross products"] = ("iid", a[0], "constant variances and covariances")
    for n, v, *_ in V.normal(E):
        o[f"Normality: {n.lower() if n[0] != 'J' else n}"] = ("normal", v, "normal errors")
    k = E.shape[1]
    for j in range(k):
        e = E[:, j] - E[:, j].mean()
        o[f"Durbin-Watson distance from 2, equation {j + 1}"] = ("wild", abs(np.sum(np.diff(e) ** 2) / (e @ e) - 2), "no serial correlation")
    return o


def run(M, p, less, B=199, draw="auto", seed=1, X=None, cb=None):
    """Statistics, bootstrap p-values and draws of the tests of a system."""
    E = M.E
    X = M.X if X is None else X
    n, k = E.shape
    hm = max(1, min(4, int((n - X.shape[1]) / k / 3)))
    hs = sorted({1, 2, hm}) if hm > 1 else [1]
    hp = [h for h in (p + 2, max(8, 2 * p + 2), max(12, 3 * p)) if h < n / 3]
    qs = [q for q in (1, 4) if n > q * (k * (k + 1) // 2) + 15]
    ob = values(E, X, p, hs, hp, qs, less)
    names = list(ob)
    rng = np.random.default_rng(seed)
    U = (E - E.mean(0)) * math.sqrt(n / max(n - X.shape[1], 1))
    C = np.linalg.cholesky(np.atleast_2d(E.T @ E / max(n - X.shape[1], 1)))
    D = {a: [] for a in names}
    kinds = ("wild", "iid", "normal") if draw == "auto" else (draw,)
    bad = 0
    for i, kd in enumerate(kinds):
        for b in range(B):
            e = U[rng.integers(0, n, n)] if kd == "iid" else U * rng.choice([-1., 1.], (n, 1)) if kd == "wild" else rng.standard_normal((n, k)) @ C.T
            Y = M.simulate(e)
            if not np.isfinite(Y).all() or np.abs(Y).max() > 1e8 * (1 + np.abs(M.Z).max()):
                bad += 1
                continue
            try:
                s = values(*redo(M, Y), p, hs, hp, qs, less)
            except (np.linalg.LinAlgError, ValueError):
                bad += 1
                continue
            for a in names:
                if a in s and (draw != "auto" or ob[a][0] == kd):
                    D[a].append(s[a][1])
            if cb and b % 10 == 0:
                cb((i + (b + 1) / B) / len(kinds))
    if bad > .5 * B * len(kinds):
        raise ModelError("Most bootstrap samples of this system explode, so its residual tests cannot be bootstrapped.")
    R = []
    for a in names:
        d = np.array(D[a], float)
        d = d[np.isfinite(d)]
        R.append(dict(name=a, stat=float(ob[a][1]), null=ob[a][2], draw=ob[a][0] if draw == "auto" else draw, p=float((1 + (d >= ob[a][1] - 1e-12).sum()) / (1 + len(d))), cv=np.quantile(d, [.9, .95, .99]) if len(d) else np.full(3, np.nan), draws=d))
    return R


# ================================================================ quantile regressions
QNAMES = 5                                                   # the tests of qdiag whose null is a right quantile


def quantile(Z, taus, B, U, L=4, reps=199, seed=1, cb=None):
    """Wild bootstrap of the tests of quantile residuals (Feng, He and Hu 2011): regressors kept, |u| kept, the side of the quantile drawn with its probability. Returns (names, statistics, p-values, draws)."""
    from types import SimpleNamespace as NS
    from .ardlx import qdiag
    from . import qr
    n = len(Z)
    Zc = np.ascontiguousarray(Z / np.maximum(np.abs(Z).max(0), 1e-300))
    sc = np.maximum(np.abs(Z).max(0), 1e-300)
    M = NS(n=n, Z=Zc)
    ob = qdiag(M, NS(taus=taus, U=U, B=B * sc), L)
    nm = list(ob[0])[:QNAMES]
    S = np.array([[o[a][0] for a in nm] for o in ob])
    D = np.full((reps, len(taus), len(nm)), np.nan)
    rng = np.random.default_rng(seed)
    for r in range(reps):
        v = rng.random(n)
        for i, t in enumerate(taus):
            y = Zc @ (B[i] * sc) + np.where(v < t, -2 * t, 2 * (1 - t)) * np.abs(U[:, i])
            b = np.asarray(qr.rqs(Zc, y, np.array([t]))).reshape(-1)[:Z.shape[1]]
            u = y - Zc @ b
            u[np.abs(u) < 1e-9 * np.abs(y).max()] = 0
            a = qdiag(M, NS(taus=[t], U=u[:, None], B=b[None]), L)[0]
            D[r, i] = [a[k][0] for k in nm]
        if cb and r % 5 == 0:
            cb((r + 1) / reps)
    return nm, S, (1 + (D >= S[None]).sum(0)) / (1 + reps), D


# ================================================================ volatility models
def garch(g, B=99, seed=1, draw="res", lags=(1, 5), cb=None):
    """Samples made by the estimated volatility model, estimated and tested again. draw: standardised residuals drawn at random, or the distribution of the model."""
    from . import garch as E
    rng = np.random.default_rng(seed)
    n = g.n

    def tests(m):
        z = m.z
        o = {}
        for l in lags:
            o[f"Serial correlation, {l} lag{'s' * (l > 1)}"] = E.box(z, l)[0]
            o[f"ARCH left, squared residuals, {l} lag{'s' * (l > 1)}"] = E.box(z ** 2, l)[0]
            o[f"ARCH LM, {l} lag{'s' * (l > 1)}"] = E.archlm(z, l)[0]
        for a, s, _ in E.signbias(z, m.e):
            o[f"Sign and size bias: {a.lower()}"] = abs(s)
        o["Constant parameters, all together (Nyblom)"] = E.nyblom(m.U)[1]
        xi, nu = m.tailpar(m.b)
        u = np.sort(E.cdf(z, m.dist, xi, nu))
        i = np.arange(1, n + 1)
        o["Distribution of the errors (Kolmogorov-Smirnov)"] = max((i / n - u).max(), (u - (i - 1) / n).max())
        o["Distribution of the errors (Cramér-von Mises)"] = 1 / (12 * n) + ((u - (2 * i - 1) / (2 * n)) ** 2).sum()
        return o
    ob = tests(g)
    xi, nu = g.tailpar(g.b)
    zs = (g.z - g.z.mean()) / g.z.std()
    D, bad = {a: [] for a in ob}, 0
    for b in range(B):
        for kind in ("res", "par") if draw == "both" else (draw,):
            y = g.simulate(zs[rng.integers(0, n, n)] if kind == "res" else E.draw(rng, n, g.dist, xi, nu))
            try:
                if not np.isfinite(y).all() or y.std() > 50 * g.y.std():
                    raise ModelError("explodes")
                t = tests(g.refit(y))
            except (ModelError, np.linalg.LinAlgError, ValueError, FloatingPointError):
                bad += 1
                continue
            for a in ob:
                if draw != "both" or ("Distribution" in a) == (kind == "par"):
                    D[a].append(t[a])
        if cb:
            cb((b + 1) / B)
    out = []
    for a in ob:
        d = np.array(D[a], float)
        d = d[np.isfinite(d)]
        if len(d) < B / 2:
            raise ModelError("The model could not be estimated on most of the simulated samples, so its tests cannot be bootstrapped.")
        out.append(dict(name=a, stat=float(ob[a]), p=float((1 + (d >= ob[a] - 1e-12).sum()) / (1 + len(d))), cv=np.quantile(d, [.9, .95, .99]), draws=d))
    return out, bad


def portfolio(u, lags, B=499, seed=1):
    """Portmanteau tests of several series together, against the same residuals in random order."""
    from .mgarch import hosking
    rng = np.random.default_rng(seed)
    f = lambda v: np.array([hosking(a, l)[0] for a in (v, v ** 2) for l in lags])
    ob = f(u)
    D = np.array([f(u[rng.permutation(len(u))]) for _ in range(B)])
    nm = [f"{a}, {l} lag{'s' * (l > 1)}" for a in ("Residuals", "Squared residuals") for l in lags]
    return [dict(name=a, stat=float(ob[i]), p=float((1 + (D[:, i] >= ob[i]).sum()) / (1 + B)), cv=np.quantile(D[:, i], [.9, .95, .99]), draws=D[:, i]) for i, a in enumerate(nm)]
