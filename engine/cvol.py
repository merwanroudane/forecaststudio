"""Cointegration when the variance of the shocks changes: residual tests with GARCH or wild-bootstrap distributions, the null of
cointegration with a wild bootstrap, rank tests weighted by the volatility, and stochastic cointegration.

Developed by Dr Merwan Roudane (merwanroudane920@gmail.com, https://github.com/merwanroudane).
Lee and Tse (1996); Franses, Kofman and Moser (1994); Enders and Siklos (2001); Kapetanios, Shin and Snell (2006); Shin (1994);
Cavaliere and Taylor (2006); Choi and Saikkonen (2010); Hanck and Massing (2025); Boswijk and Zu (2022); Boswijk, Cavaliere,
De Angelis and Taylor (2023); Sin, Mi and Ling (2024); Harris, McCabe and Leybourne (2002); McCabe, Leybourne and Harris (2006);
Hansen (1992).
"""
import numpy as np
from scipy import optimize, stats
from . import joh as J, lrun as LR
from .base import ModelError
from .nbx import jit
from .ur import out
from .cbreak import NC, prange, pjit

C0 = "cointegration"


# ================================================================ volatility
@jit
def _garchlik(w, a, b, e, h0):
    h, s = h0, 0.
    for t in range(len(e)):
        if t:
            h = w + a * e[t - 1] ** 2 + b * h
        s += np.log(h) + e[t] ** 2 / h
    return s


@jit
def _garchvar(w, a, b, e, h0):
    h = np.empty(len(e))
    h[0] = h0
    for t in range(1, len(e)):
        h[t] = w + a * e[t - 1] ** 2 + b * h[t - 1]
    return h


def garch(e):
    """GARCH(1,1) by Gaussian likelihood: constant, reaction, persistence, variances, test of no ARCH (Engle, 4 lags)."""
    e = np.ascontiguousarray(e - np.mean(e), float)
    v = float(e.var())
    x = e / np.sqrt(v)

    def un(q):
        s = .999 / (1 + np.exp(-q[1]))
        f = 1 / (1 + np.exp(-q[2]))
        return np.exp(q[0]) * (1 - s), s * f, s * (1 - f)
    best = None
    for q0 in ([0., 2.2, -2.2], [0., 0., 0.], [0., 4., -3.]):
        m = optimize.minimize(lambda q: _garchlik(*un(np.clip(q, -12, 12)), x, 1.), q0, method="Nelder-Mead", options=dict(maxiter=600, xatol=1e-5, fatol=1e-7))
        if best is None or m.fun < best.fun:
            best = m
    w, a, b = un(np.clip(best.x, -12, 12))
    z = x ** 2
    n = len(z) - 4
    Z = np.column_stack([np.ones(n)] + [z[4 - j:len(z) - j] for j in range(1, 5)])
    u = z[4:] - Z @ np.linalg.lstsq(Z, z[4:], rcond=None)[0]
    lm = n * (1 - u @ u / ((z[4:] - z[4:].mean()) ** 2).sum())
    return dict(w=w * v, a=a, b=b, h=_garchvar(w, a, b, x, 1.) * v, lm=float(lm), p=float(stats.chi2.sf(lm, 4)), lr=float(_garchlik(1., 0., 0., x, 1.) - best.fun))


def profile(e):
    """Share of the variance accumulated up to each date; a straight line means a constant variance. Test: largest distance (Kolmogorov)."""
    s = np.cumsum(e ** 2)
    n = len(e)
    v = s / s[-1]
    d = e ** 2 - (e ** 2).mean()
    _, _, O, _ = LR.lrcov(d[:, None], "bartlett", "nw")
    k = float(np.abs(s - np.arange(1, n + 1) * s[-1] / n).max() / np.sqrt(n * O[0, 0]))
    return v, k, float(stats.kstwobign.sf(k))


# ================================================================ residual tests
@jit
def _gs(M, v):
    """Solution of M b = v after scaling, and the diagonal of the inverse."""
    k = len(v)
    d = np.empty(k)
    for i in range(k):
        d[i] = np.sqrt(max(M[i, i], 1e-300))
    A = np.empty((k, k))
    for i in range(k):
        for j in range(k):
            A[i, j] = M[i, j] / (d[i] * d[j])
        A[i, i] += 1e-12
    I = np.linalg.inv(A)
    b = np.zeros(k)
    g = np.empty(k)
    for i in range(k):
        for j in range(k):
            b[i] += I[i, j] * v[j] / d[j]
        b[i] /= d[i]
        g[i] = I[i, i] / d[i] ** 2
    return b, g


@jit
def _core(y, Z, p):
    """t, T(a-1), Durbin-Watson, t with White's variance, cubic t, F with two speeds by the level and by the change of the residual."""
    T = len(y)
    b, _ = _gs(Z.T @ Z, Z.T @ y)
    u = y - Z @ b
    R = np.empty(7)
    du = np.zeros(T)
    du[1:] = u[1:] - u[:-1]
    R[2] = (du ** 2).sum() / (u ** 2).sum()
    n = T - p - 1
    Y = du[p + 1:]
    L = np.empty((n, p))
    for j in range(p):
        L[:, j] = du[p - j:T - 1 - j]
    ul = u[p:T - 1]
    # own lags out
    if p:
        A = np.linalg.pinv(L.T @ L)
        My = Y - L @ (A @ (L.T @ Y))
    else:
        A = np.zeros((0, 0))
        My = Y.copy()

    for m in range(4):
        q = 1 if m < 2 else 2
        X = np.zeros((n, q))
        for t in range(n):
            if m == 0:
                X[t, 0] = ul[t]
            elif m == 1:
                X[t, 0] = ul[t] ** 3
            else:
                s = ul[t] >= 0 if m == 2 else du[p + t] >= 0
                X[t, 0 if s else 1] = ul[t]
        MX = X - L @ (A @ (L.T @ X)) if p else X
        g, dg = _gs(MX.T @ MX, MX.T @ My)
        e = My - MX @ g
        s2 = (e ** 2).sum() / (n - p - q)
        if m == 0:
            R[0] = g[0] / np.sqrt(s2 * dg[0])
            R[1] = T * g[0]
            w = 0.
            for t in range(n):
                w += (MX[t, 0] * e[t]) ** 2
            R[3] = g[0] / (np.sqrt(w) * dg[0])
        elif m == 1:
            R[4] = g[0] / np.sqrt(s2 * dg[0])
        else:
            R[5 + m - 2] = ((My ** 2).sum() - (e ** 2).sum()) / 2 / s2
    return R


@pjit
def _ressim(T, k, D, p, a, b, B, seed):
    """Independent random walks whose shocks follow GARCH(1,1) with reaction a and persistence b."""
    R = np.empty((B, 7))
    q = D.shape[1]
    for r in prange(B):
        np.random.seed(seed + r)
        W = np.empty((T, k + 1))
        for j in range(k + 1):
            h, e, c = 1., 0., 0.
            for t in range(-200, T):
                h = 1 - a - b + a * e * e + b * h
                e = np.sqrt(h) * np.random.standard_normal()
                if t >= 0:
                    c += e
                    W[t, j] = c
        Z = np.empty((T, k + q))
        Z[:, :k] = W[:, 1:]
        Z[:, k:] = D
        R[r] = _core(W[:, 0].copy(), Z, p)
    return R


@pjit
def _reswild(Z, e, G, p, mam, B, seed):
    """Wild bootstrap: the shocks of the residual keep their size at each date, the regressors are fixed, a unit root is imposed."""
    n, T = len(e), len(Z)
    R = np.empty((B, 7))
    s5 = np.sqrt(5.)
    for r in prange(B):
        np.random.seed(seed + r)
        d = np.zeros(T)
        y = np.zeros(T)
        for t in range(1, T):
            i = t - (T - n)
            if i >= 0:
                if mam:
                    w = -(s5 - 1) / 2 if np.random.random() < (s5 + 1) / (2 * s5) else (s5 + 1) / 2
                else:
                    w = 1. if np.random.random() < .5 else -1.
                d[t] = e[i] * w
                for j in range(len(G)):
                    if t - 1 - j >= 0:
                        d[t] += G[j] * d[t - 1 - j]
            y[t] = y[t - 1] + d[t]
        R[r] = _core(y, Z, p)
    return R


RN = ("Engle-Granger t", "Coefficient T(a-1)", "Durbin-Watson of the relation", "t with White's variance", "Kapetanios-Shin-Snell, cubic t", "Enders-Siklos, two speeds by level", "Enders-Siklos, two speeds by change")
RS = ("left", "left", "right", "left", "left", "right", "right")
RR = ("Engle and Granger (1987)", "Lee and Tse (1996)", "Engle and Granger (1987)", "White (1980)", "Kapetanios, Shin and Snell (2006)", "Enders and Siklos (2001)", "Enders and Siklos (2001)")


def resid(y, X, d="c", p=1, ab=None, mam=True, B=1999, seed=1):
    """Residual tests under three nulls without cointegration: constant variance, GARCH(1,1) shocks, wild bootstrap."""
    T, k = X.shape
    D = LR.dt(T, d)
    s = np.abs(D).max(0) if D.shape[1] else 1
    D = np.ascontiguousarray(D / s)
    Z = np.ascontiguousarray(np.column_stack([X, D]))
    if T < 2 * p + k + D.shape[1] + 12:
        raise ModelError("Too few periods for these lags.")
    S = _core(np.ascontiguousarray(y, float), Z, p)
    u = y - Z @ LR.ls(Z, y)
    du = np.diff(u)
    if p:
        L = np.column_stack([du[p - j:len(du) - j] for j in range(1, p + 1)])
        G = np.linalg.lstsq(L, du[p:], rcond=None)[0]
        e = du[p:] - L @ G
    else:
        G, e = np.zeros(0), du
    e = np.ascontiguousarray(e - e.mean())
    g = garch(e)
    a, b = ab if ab else (g["a"], g["b"])
    N = [_ressim(T, k, D, p, 0., 0., B, seed * 100003), _ressim(T, k, D, p, a, b, B, seed * 100003 + 50021), _reswild(Z, e, np.ascontiguousarray(G), p, mam, B, seed * 100003 + 90001)]
    R = []
    for i, (n, sd) in enumerate(zip(RN, RS)):
        q = [.01, .05, .1] if sd == "left" else [.99, .95, .9]
        cv = [np.quantile(M[:, i], q) for M in N]
        pv = [float((1 + ((M[:, i] <= S[i]) if sd == "left" else (M[:, i] >= S[i])).sum()) / (1 + B)) for M in N]
        R.append(out(n, S[i], p, cv[2], pv[2], sd, NC, "Simulated", RR[i], scv=None, cvs=cv, ps=pv))
    return R, dict(garch=g, ab=(a, b), e=e, u=u, draws=N)


# ================================================================ null of cointegration
def _w2(z):
    """Distribution function of the integral of a squared Wiener process."""
    from scipy.special import kv, gammaln
    z = np.atleast_1d(np.asarray(z, float))
    r = np.zeros(len(z))
    for i, x in enumerate(z):
        if x <= 0:
            continue
        s = 0.
        for j in range(40):
            g = np.exp(gammaln(j + .5) - gammaln(j + 1.) - gammaln(.5))
            c = 2 * j + .5
            v = c * c / (4 * x)
            a = (-1) ** j * 2 ** .5 * g * stats.norm.sf((2 * j + .5) / np.sqrt(x)) * 2
            s += a
            if abs(a) < 1e-14:
                break
        r[i] = s
    return np.clip(r, 0, 1)


def _w2sf(x):
    return float(1 - _w2([x])[0])


def _eta(e, l):
    """Sums of squared partial sums over the long-run variance (Bartlett, l lags; zero: no autocorrelation)."""
    n = len(e)
    v = e @ e / n + 2 * sum((1 - j / (l + 1)) * (e[j:] @ e[:-j]) / n for j in range(1, l + 1))
    return float((np.cumsum(e) ** 2).sum() / n ** 2 / max(v, 1e-300))


def _terms(X, d, model, deg, q, c, sl):
    """Regressors of the long-run relation: polynomial, two regimes, or a smooth change along the series q."""
    T = len(X)
    D = LR.dt(T, d)
    if model == "poly":
        s = np.abs(X).max(0)
        return np.column_stack([D] + [(X / s) ** j * s for j in range(1, deg + 1)])
    if model == "thr":
        return np.column_stack([D, X, X * (q > c)[:, None]])
    if model == "str":
        g = 1 / (1 + np.exp(-np.clip(sl * (q - c), -500, 500)))
        return np.column_stack([D, X, g])
    return np.column_stack([D, X])


def nullco(y, X, d="c", model="lin", deg=2, q=None, trim=.15, leads=0, l=None, slope=None, mam=False, B=499, seed=1):
    """Partial sums of the residuals with a wild bootstrap that keeps the regressors and the variance at each date.
    leads: leads and lags of the changes of the regressors. The change point is searched again in every sample."""
    T, k = X.shape
    q = X[:, 0] if q is None else q
    grid = [np.nan]
    if model in ("thr", "str"):
        g = np.sort(q)[int(np.ceil(trim * T)):int((1 - trim) * T)]
        grid = np.unique(g)[np.unique(np.linspace(0, len(np.unique(g)) - 1, 40).astype(int))]
    sls = [np.nan] if model != "str" else [slope / q.std()] if slope else [v / q.std() for v in (2, 5, 15)]
    a, b = (1 + leads, T - leads) if leads else (0, T)
    V = np.vstack([np.zeros((1, k)), np.diff(X, axis=0)])
    H = np.column_stack([V[a + j:b + j] for j in range(-leads, leads + 1)]) if leads else np.empty((T, 0))
    Q, C = [], []
    for c in grid:
        for s in sls:
            A = np.column_stack([_terms(X, d, model, deg, q, c, s)[a:b], H])
            m = np.abs(A).max(0)
            m[m == 0] = 1
            u, sv, _ = np.linalg.svd(A / m, full_matrices=False)
            Q.append(u[:, sv > 1e-10 * sv[0]])
            C.append((c, s))
    n = b - a
    if n - Q[0].shape[1] < 8:
        raise ModelError("Too few periods for this relation.")
    l = int(4 * (n / 100) ** .25) if l is None else l

    def fit(v):                                              # residuals at the change point with the smallest squares; v: n x samples
        best, E = np.full(v.shape[1], np.inf), np.empty_like(v)
        w = np.zeros(v.shape[1], int)
        for i, u in enumerate(Q):
            e = v - u @ (u.T @ v)
            s = (e ** 2).sum(0)
            j = s < best
            best[j], E[:, j], w[j] = s[j], e[:, j], i
        return E, w
    E, w = fit(y[a:b][:, None])
    e, (c, s) = E[:, 0], C[int(w[0])]
    S = _eta(e, l)
    rng = np.random.default_rng(seed)
    W = rng.choice([-1., 1.], (n, B)) if not mam else rng.choice([-(5 ** .5 - 1) / 2, (5 ** .5 + 1) / 2], (n, B), p=[(5 ** .5 + 1) / (2 * 5 ** .5), (5 ** .5 - 1) / (2 * 5 ** .5)])
    N0 = np.array([_eta(v, l) for v in fit(e[:, None] * W)[0].T])
    N1 = np.array([_eta(v, l) for v in fit(e.std() * rng.standard_normal((n, B)))[0].T])
    cv = np.quantile(N0, [.99, .95, .9])
    names = {"lin": "linear", "poly": f"polynomial of degree {deg}", "thr": "two regimes", "str": "smooth change"}
    R = [out(f"Partial sums, {names[model]}", S, l, cv, (1 + (N0 >= S).sum()) / (1 + B), "right", C0, "Wild bootstrap", "Cavaliere and Taylor (2006)" if model == "lin" else "Hanck and Massing (2025)", scv=None, cvs=[np.quantile(N1, [.99, .95, .9]), cv], ps=[float((1 + (N1 >= S).sum()) / (1 + B)), float((1 + (N0 >= S).sum()) / (1 + B))])]
    # subresiduals: blocks, Bonferroni; block length of least variation
    lo, hi = max(8, int(n ** .7)), min(n - 1, int(n ** .9))
    bs = np.unique(np.linspace(lo, hi, min(25, hi - lo + 1)).astype(int))

    def mx(bl):
        M = int(np.ceil(n / bl))
        st = np.unique(np.linspace(0, n - bl, M).astype(int))
        z = [_eta2(e[i:i + bl], e, l) for i in st]
        return max(z), len(st)
    v = np.array([mx(i)[0] for i in bs])
    sd = np.array([v[max(0, i - 2):i + 3].std() for i in range(len(v))])
    i = int(sd[2:-2].argmin()) + 2 if len(sd) > 4 else 0
    m, M = mx(bs[i])
    R.append(out("Largest over blocks, Bonferroni", m, l, None, min(1., M * _w2sf(m)), "right", C0, "Bonferroni", "Choi and Saikkonen (2010)", scv=None, block=int(bs[i]), M=M))
    fitv = np.full(T, np.nan)
    fitv[a:b] = y[a:b] - e
    prof = None
    if model in ("thr", "str"):
        prof = (np.array([z[0] for z in C]), np.array([((y[a:b] - u @ (u.T @ y[a:b])) ** 2).sum() for u in Q]), np.array([z[1] for z in C]))
    return R, dict(e=e, a=a, b=b, c=c, slope=s, fit=fitv, draws=(N1, N0), prof=prof, bs=bs, bv=v, l=l)


def _eta2(s, e, l):
    n = len(s)
    v = e @ e / len(e) + 2 * sum((1 - j / (l + 1)) * (e[j:] @ e[:-j]) / len(e) for j in range(1, l + 1))
    return float((np.cumsum(s) ** 2).sum() / n ** 2 / max(v, 1e-300))


# ================================================================ rank weighted by the volatility
def _kern(n, h):
    i = np.arange(n)
    return np.exp(-.5 * ((i[:, None] - i[None]) / (n * h)) ** 2)


def kernvol(E, h=None):
    """Covariance matrix at each date by a Gaussian kernel; the bandwidth, a share of the sample, minimises the leave-one-out error."""
    n, p = E.shape
    F = (E[:, :, None] * E[:, None]).reshape(n, -1)

    def cv(h):
        W = _kern(n, h)
        s = W.sum(1)
        return float((((F - W @ F / s[:, None]) / (1 - 1 / s)[:, None]) ** 2).sum() / n)
    tab_ = None
    if h is None:
        g = np.exp(np.linspace(np.log(max(2 / n, .01)), 0, 25))
        c = np.array([cv(a) for a in g])
        j = int(c.argmin())
        m = optimize.minimize_scalar(lambda a: cv(np.exp(a)), bounds=(np.log(g[max(j - 1, 0)]), np.log(g[min(j + 1, 24)])), method="bounded", options=dict(xatol=1e-3))
        h, tab_ = float(np.exp(m.x)) if m.fun < c[j] else float(g[j]), (g, c)
    W = _kern(n, h)
    S = (W @ F / W.sum(1)[:, None]).reshape(n, p, p)
    return _reg(S), h, tab_


def _reg(S):
    """Keeps every matrix well away from singularity."""
    m = np.trace(S, axis1=1, axis2=2) / S.shape[1]
    d = np.sqrt(np.einsum("tii->ti", S))
    return S + 1e-6 * np.einsum("ti,ij->tij", d ** 2, np.eye(S.shape[1])) if (m > 0).all() else S


def ccc(E):
    """GARCH(1,1) in each equation with constant correlations."""
    G = [garch(e) for e in E.T]
    h = np.column_stack([g["h"] for g in G])
    Z = E / np.sqrt(h)
    C = np.corrcoef(Z.T) if E.shape[1] > 1 else np.ones((1, 1))
    return _reg(np.sqrt(h)[:, :, None] * C[None] * np.sqrt(h)[:, None]), G, C


def _gls(Z0, Z1, Z2, A):
    """Moments of the weighted regression with the coefficients of Z2 concentrated out."""
    p, m, q = Z0.shape[1], Z1.shape[1], Z2.shape[1]
    W = np.column_stack([Z1, Z2])
    k = m + q
    AW = (A[:, :, :, None] * W[:, None, None]).reshape(len(W), p * p, k)      # t, (i,j), a
    JJ = np.einsum("tua,tb->uab", AW, W, optimize=True).reshape(p, p, k, k).transpose(0, 2, 1, 3).reshape(p * k, p * k)
    x = np.einsum("tij,tj->ti", A, Z0)
    S = (x.T @ W).ravel()
    ix = np.array([i * k + a for i in range(p) for a in range(m)])
    jx = np.array([i * k + a for i in range(p) for a in range(m, k)], int)
    dd = float((x * Z0).sum())
    if not q:
        return JJ, S, dd, None
    d = np.sqrt(np.diag(JJ)[jx])
    I = np.linalg.pinv(JJ[np.ix_(jx, jx)] / np.outer(d, d)) / np.outer(d, d)
    Jw = JJ[np.ix_(ix, jx)]
    return JJ[np.ix_(ix, ix)] - Jw @ I @ Jw.T, S[ix] - Jw @ I @ S[jx], dd - S[jx] @ I @ S[jx], (I, Jw, S[jx])


def _sol(M, v):
    d = np.sqrt(np.maximum(np.abs(np.diag(M)), 1e-300))
    return np.linalg.lstsq(M / np.outer(d, d), v / d, rcond=1e-13)[0] / d


def _switch(M, p, m, r, V, tol=1e-7, mx=400):
    """Reduced-rank estimate by turns: adjustment given the relations, relations given the adjustment. Returns twice the gain and Pi."""
    Jm, S = M[0], M[1]
    if r == 0:
        return 0., np.zeros((p, m)), None, None
    if r >= p:
        b = _sol(Jm, S)
        return float(b @ S), b.reshape(p, m), None, None
    b, old = V[:, :r].copy(), None
    for _ in range(mx):
        b = np.linalg.qr(b)[0]
        G = np.kron(np.eye(p), b)
        a = _sol(G.T @ Jm @ G, G.T @ S).reshape(p, r)
        H = np.kron(a, np.eye(m))
        t = _sol(H.T @ Jm @ H, H.T @ S)
        b = t.reshape(r, m).T
        v = (a @ b.T).ravel()
        g = float(2 * v @ S - v @ Jm @ v)
        if old is not None and abs(g - old) < tol * (1 + abs(g)):
            break
        old = g
    return g, a @ b.T, a, b


def adaptive(Y, k=2, case=3, vol="kernel", h=None, wild=True, ranks=None, B=199, seed=1, cb=None):
    """Likelihood-ratio tests of the rank with a covariance matrix that changes over time, next to Johansen's trace. The bootstrap
    keeps the volatility: wild shocks, or normal shocks with the estimated volatility."""
    Z0, Z1, Z2 = (np.asarray(a, float) for a in J.parts(Y, k, case)[:3])
    n, p = Z0.shape
    m, q = Z1.shape[1], Z2.shape[1]
    if n < p * (p * k + 2) // 2 + 15:
        raise ModelError("Too few periods for this system.")
    s1, s2 = np.abs(Z1).max(0), np.abs(Z2).max(0) if q else None

    def joh(z0, z1, z2):
        P = (lambda a: a - z2 @ np.linalg.lstsq(z2, a, rcond=None)[0]) if q else (lambda a: a)
        l, V = J.rrr(P(z0), P(z1))[:2]
        return np.clip(np.asarray(l)[:p], 0, 1 - 1e-12), V
    l, V = joh(Z0, Z1, Z2)
    tr = np.array([-n * np.log(1 - l[r:]).sum() for r in range(p)])
    W = np.column_stack([Z1 / s1] + ([Z2 / s2] if q else []))
    E = Z0 - W @ np.linalg.lstsq(W, Z0, rcond=None)[0]
    info = {}
    if vol == "kernel":
        S, info["h"], info["cv"] = kernvol(E, h)
    else:
        S, info["garch"], info["corr"] = ccc(E)
    A = np.linalg.inv(S)
    A = (A + A.transpose(0, 2, 1)) / 2
    w, U = np.linalg.eigh(S)
    H = np.einsum("tij,tj,tkj->tik", U, np.sqrt(np.clip(w, 0, None)), U)
    M = _gls(Z0, Z1 / s1, Z2 / s2 if q else Z2, A)
    full = _switch(M, p, m, p, None)[0]
    rng = np.random.default_rng(seed)
    R, Bt = [], []
    T = len(Y)
    for r in ranks if ranks is not None else range(p):
        g, Pi, a, b = _switch(M, p, m, r, V * s1[:, None])
        q_ = dict(r=r, stat=full - g, trace=float(tr[r]), beta=None if b is None else b / s1[:, None], alpha=a)
        P1 = Pi / s1
        if B:
            Q0 = Z0 - Z1 @ P1.T
            G = (np.linalg.lstsq(Z2 / s2, Q0, rcond=None)[0] / s2[:, None]).T if q else np.zeros((p, 0))
            if q:                                            # weighted estimate of the short run given the rank
                I, Jw, Sw = M[3]
                G = (I @ (Sw - Jw.T @ (Pi).ravel())).reshape(p, q) / s2
            e = E - E.mean(0)
            Ys = np.empty((B, T, p))
            Ys[:, :k] = Y[:k]
            sh = e[None] * rng.choice([-1., 1.], (B, n, 1)) if wild else np.einsum("tij,btj->bti", H, rng.standard_normal((B, n, p)))
            ld = Z1[:, p:]
            nl = p * (k - 1)
            lagpos = _lagpos(Y, Z2, k)
            for t in range(k, T):
                i = t - k
                v = Ys[:, t - 1] @ P1[:, :p].T + sh[:, i]
                if m > p:
                    v = v + ld[i] @ P1[:, p:].T
                if q:
                    z = np.repeat(Z2[i][None], B, 0)
                    for j in range(1, k):
                        z[:, lagpos + (j - 1) * p:lagpos + j * p] = Ys[:, t - j] - Ys[:, t - j - 1]
                    v = v + z @ G.T
                Ys[:, t] = Ys[:, t - 1] + v
            st = np.full((B, 2), np.nan)
            for c in range(B):
                yb = Ys[c]
                if not np.isfinite(yb).all() or np.abs(yb).max() > 1e8 * (1 + np.abs(Y).max()):
                    continue
                z0, z1, z2 = (np.asarray(x, float) for x in J.parts(yb, k, case)[:3])
                try:
                    lb, Vb = joh(z0, z1, z2)
                    st[c, 1] = -n * np.log(1 - lb[r:]).sum()
                    c1 = np.abs(z1).max(0)
                    Mb = _gls(z0, z1 / c1, z2 / s2 if q else z2, A)
                    st[c, 0] = _switch(Mb, p, m, p, None)[0] - _switch(Mb, p, m, r, Vb * c1[:, None], 1e-6, 100)[0]
                except np.linalg.LinAlgError:
                    continue
            st = st[np.isfinite(st).all(1)]
            q_ |= dict(p=float((1 + (st[:, 0] >= q_["stat"]).sum()) / (1 + len(st))), ptrace=float((1 + (st[:, 1] >= tr[r]).sum()) / (1 + len(st))), cv=float(np.quantile(st[:, 0], .95)), cvt=float(np.quantile(st[:, 1], .95)), draws=st, kept=len(st))
        R.append(q_)
        if cb:
            cb((r + 1) / p)
    return dict(tab=R, S=S, E=E, l=l, n=n, k=k, **info)


def _lagpos(Y, Z2, k):
    """Column of Z2 where the lagged changes start."""
    if k < 2:
        return 0
    d = np.diff(Y, axis=0)[k - 2:-1, 0]
    return next(j for j in range(Z2.shape[1]) if np.allclose(Z2[:, j], d))


# ================================================================ stochastic and heteroskedastic cointegration
def _lam(a, l):
    """Sum of the long-run covariances with weights 1 - j/l."""
    G = a.T @ a
    for j in range(1, int(np.ceil(l))):
        g = a[j:].T @ a[:-j]
        G = G + (1 - j / l) * (g + g.T)
    return G


def _nwl(h, T):
    n = min(int(4 * (T / 100) ** (2 / 9)), len(h) - 1)
    s = [h[j:] @ h[:len(h) - j] / T for j in range(n + 1)]
    s0, s1 = s[0] + 2 * sum(s[1:]), 2 * sum(j * s[j] for j in range(1, n + 1))
    return int(1.1447 * ((s1 / s0) ** 2) ** (1 / 3) * T ** (1 / 3)) + 1 if s0 > 0 else int(12 * (len(h) / 100) ** .25)


def stochastic(y, X, names, d="c", k=None, l=None, est="aiv"):
    """Relation whose variance may grow with the regressors: estimates with lagged regressors as instruments, tests of
    no relation, of a constant variance of the deviations, and of the changes of each series."""
    T = len(y)
    k = int(np.ceil(np.sqrt(T))) if not k else k
    Z = np.column_stack([X, LR.dt(T, d)])
    if T - k < Z.shape[1] + 10:
        raise ModelError("Too few periods for this instrument lag.")
    s = np.abs(Z).max(0)
    W = Z / s

    def iv(k):
        b = np.linalg.solve(W[:T - k].T @ W[k:], W[:T - k].T @ y[k:])
        return b, y - W @ b
    b, u = iv(k)
    ut = u
    if est == "aiv":
        A, a = W[:T - k].T @ W[k:], W[:T - k] * u[k:, None]
    else:
        A = W.T @ W
        b = np.linalg.solve(A, W.T @ y)
        u = y - W @ b
        a = W * u[:, None]
    lu = l or min(_nwl(a[:, :X.shape[1]].sum(1), T), k - 1 if est == "aiv" else T)
    I = np.linalg.inv(A)
    V = I @ _lam(a, max(lu, 1)) @ I.T
    m = LR._pack("ols", LR._names(d, names), b / s, V / np.outer(s, s), y, W @ b, X.shape[1], lrv=np.nan, bw=lu, n=len(a))
    m["name"] = "Lagged instruments" if est == "aiv" else "Least squares, robust"
    R = []

    def add(n, st, nl, ref):
        q = stats.norm.isf([.005, .025, .05])
        R.append(out(n, abs(st), None, q, 2 * stats.norm.sf(abs(st)), "right", nl, "Normal", ref, scv=None, signed=float(st)))
    z = ut[k:] * ut[:T - k]
    li = min(l or _nwl(z, T), max(k - 1, 1))
    add("Correlation of the deviations at long lags", z.sum() / np.sqrt(T) / np.sqrt(max(_lam(z[:, None], li)[0, 0] / T, 1e-300)), C0, "McCabe, Leybourne and Harris (2006)")

    def hc(v, kx, n, nl):
        q = len(v)
        e = v * v - v @ v / q
        li = l or _nwl(e, q)
        li = min(li, kx) if kx else li
        add(n, np.sqrt(12) * q ** -1.5 * (np.arange(1, q + 1) @ e) / np.sqrt(max(_lam(e[:, None], li)[0, 0] / q, 1e-300)), nl, "McCabe, Leybourne and Harris (2006)")
    hc(ut, max(k - 1, 1), "Growing variance of the deviations", "constant variance of the deviations")
    for n, v in zip(["the dependent variable"] + list(names), np.column_stack([y, X]).T):
        dv = np.diff(v)
        hc(dv - dv.mean() if d == "ct" else dv, None, f"Growing variance of the changes of {n}", "constant variance of the changes")
    # split of the sample
    h = T // 2
    G = np.column_stack([np.ones(T), np.arange(T) >= h]).astype(float)
    e2 = (y - W @ np.linalg.lstsq(W, y, rcond=None)[0]) ** 2
    g = np.linalg.lstsq(G, e2, rcond=None)[0]
    rr = e2 - G @ g
    Q = np.linalg.inv(G.T @ G)
    Vs = Q @ _lam(G * rr[:, None], 6) @ Q
    t = g[1] / np.sqrt(Vs[1, 1])
    add("Variance in the two halves of the sample", t, "constant variance of the deviations", "Hansen (1992)")
    return m, R, dict(k=k, u=ut, half=(float(g[0]), float(g[0] + g[1])))
