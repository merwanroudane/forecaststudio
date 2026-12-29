"""Unit-root and stationarity tests for one series: classical, sharp breaks, Fourier terms.

Developed by Dr Merwan Roudane (merwanroudane920@gmail.com, https://github.com/merwanroudane).
Every test returns a dict: name, stat, side ("left": small values reject, "right": large values reject), lag, cv (1, 5, 10%), p, null, extra.
"""
import json
import os
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from scipy import stats
from .base import ModelError
from .nbx import jit

HERE = os.path.dirname(os.path.abspath(__file__))
TAB = json.load(open(os.path.join(HERE, "tables", "gtab.json")))
IC = {"tsig": 3, "aic": 1, "bic": 2, "hq": 4, "maic": 5, "fixed": 0}
ICN = {"tsig": "Last lag significant at 10%", "aic": "Akaike", "bic": "Schwarz", "hq": "Hannan-Quinn", "maic": "Modified AIC (Ng-Perron)", "fixed": "Fixed: the maximum"}
UR, ST = "unit root", "stationarity"
POOL = ThreadPoolExecutor(min(8, os.cpu_count() or 2))


# ================================================================ kernels
@jit
def _chol(S, idx, m, R):
    """Upper factor of S[idx, idx]; columns that are collinear with earlier ones get a zero row. Returns the rank without the last column."""
    k = 0
    for a in range(m):
        ia = idx[a]
        s = S[ia, ia]
        d = s
        for i in range(a):
            s -= R[i, a] * R[i, a]
        if s <= 1e-10 * d or d <= 0:
            for b in range(a, m):
                R[a, b] = 0.
            if a == m - 1:
                R[a, a] = np.sqrt(max(s, 0.))
            continue
        r = np.sqrt(s)
        R[a, a] = r
        if a < m - 1:
            k += 1
        for b in range(a + 1, m):
            v = S[ia, idx[b]]
            for i in range(a):
                v -= R[i, a] * R[i, b]
            R[a, b] = v / r
    return k


@jit
def _fit(S, q, g, pmax, p, R, idx):
    """Regression with p lags read from the cross products. Columns: Z (q), lags (g for each), X, dep.
    Returns coefficient and t of X, SSR, number of regressors, t of the last lag, sum of squares of X given Z."""
    m = 0
    for i in range(q):
        idx[m] = i
        m += 1
    for i in range(g * p - (1 if p else 0)):
        idx[m] = q + i
        m += 1
    x = m
    idx[m] = q + g * pmax
    m += 1
    if p:
        idx[m] = q + g * p - 1
        m += 1
    idx[m] = q + g * pmax + 1
    m += 1
    k = _chol(S, idx, m, R)
    d = m - 1
    ssr = R[d, d] ** 2
    xx = S[idx[x], idx[x]]
    for i in range(q):
        xx -= R[i, x] ** 2
    if R[x, x] == 0:
        return 0., 0., ssr, k, 0., xx
    if p and R[x + 1, x + 1] > 0:
        l = x + 1
        bl = R[l, d] / R[l, l]
        bx = (R[x, d] - R[x, l] * bl) / R[x, x]
        vx = (1 + (R[x, l] / R[l, l]) ** 2) / R[x, x] ** 2
        tl = R[l, d]
    else:
        bx, vx, tl = R[x, d] / R[x, x], 1 / R[x, x] ** 2, 0.
    return bx, bx / np.sqrt(vx), ssr, k, tl, xx


@jit
def lagsel(dep, X, Z, D, first, pmax, ic, common):
    """dep on X, Z and lags of D, with the lag order chosen by ic. Rows before `first` are unusable.
    common: every order is compared on the same rows, and the chosen one is then estimated on all of its rows.
    Returns t of X, lag, coefficient, SSR, rows, regressors."""
    T, q, g = len(dep), Z.shape[1], D.shape[1]
    K = q + g * pmax + 2
    M = np.zeros((T, K))
    for t in range(first, T):
        for i in range(q):
            M[t, i] = Z[t, i]
        for j in range(1, pmax + 1):
            if t - j >= first:
                for i in range(g):
                    M[t, q + g * (j - 1) + i] = D[t - j, i]
        M[t, K - 2] = X[t]
        M[t, K - 1] = dep[t]
    A = np.ascontiguousarray(M[first + pmax:])
    S = A.T @ A
    R, idx = np.zeros((K, K)), np.zeros(K, np.int64)
    out = np.zeros((pmax + 1, 6))
    lo = first + pmax
    for p in range(pmax, -1, -1):
        if ic == 0 and p < pmax:
            break
        if not common:
            while lo > first + p:
                lo -= 1
                for a in range(K):
                    for b in range(K):
                        S[a, b] += M[lo, a] * M[lo, b]
        n = T - lo
        b, tt, ssr, k, tl, xx = _fit(S, q, g, pmax, p, R, idx)
        s = np.sqrt(ssr / max(n - k, 1)) + 1e-300
        out[p, 0], out[p, 1], out[p, 2], out[p, 4] = tt / s, b, ssr, k
        out[p, 3] = n
        if ic == 3:
            out[p, 5] = abs(tl / s)
            if out[p, 5] > 1.645:
                break
        elif ic:
            l = np.log(ssr / n + 1e-300)
            c = 2. if ic in (1, 5) else np.log(n) if ic == 2 else 2 * np.log(np.log(n))
            out[p, 5] = l + c * (k + (b * b * xx / (ssr / n) if ic == 5 else 0.)) / n
    if ic == 0:
        p = pmax
    elif ic == 3:
        p = 0
        for j in range(pmax, 0, -1):
            if out[j, 5] > 1.645:
                p = j
                break
    else:
        p = int(np.argmin(out[:, 5]))
    if common and lo > first + p:
        while lo > first + p:
            lo -= 1
            for a in range(K):
                for b in range(K):
                    S[a, b] += M[lo, a] * M[lo, b]
        n = T - lo
        b, tt, ssr, k, tl, xx = _fit(S, q, g, pmax, p, R, idx)
        s = np.sqrt(ssr / max(n - k, 1)) + 1e-300
        out[p, 0], out[p, 1], out[p, 2], out[p, 3], out[p, 4] = tt / s, b, ssr, n, k
    return out[p, 0], p, out[p, 1], out[p, 2], out[p, 3], out[p, 4]


@jit
def ols(y, Z):
    """Residuals and SSR of a least-squares fit; collinear columns are dropped."""
    T, q = Z.shape
    M = np.zeros((T, q + 1))
    M[:, :q] = Z
    M[:, q] = y
    S = M.T @ M
    R, idx = np.zeros((q + 1, q + 1)), np.arange(q + 1)
    _chol(S, idx, q + 1, R)
    b = np.zeros(q)
    for i in range(q - 1, -1, -1):
        if R[i, i] > 0:
            v = R[i, q]
            for j in range(i + 1, q):
                v -= R[i, j] * b[j]
            b[i] = v / R[i, i]
    e = y - Z @ b
    return e, b, (e * e).sum()


@jit
def brkz(T, tb, trend, lev, slo, pul):
    """Deterministic terms: constant, trend, then for each break (last period of the old regime, 1-based) level, slope, pulse."""
    nb = len(tb)
    Z = np.zeros((T, 1 + trend + nb * (lev + slo + pul)))
    for t in range(T):
        Z[t, 0] = 1
        if trend:
            Z[t, 1] = (t + 1) / T
        c = 1 + trend
        for j in range(nb):
            if lev:
                Z[t, c] = 1. if t >= tb[j] else 0.
                c += 1
            if slo:
                Z[t, c] = max(t + 1 - tb[j], 0) / T
                c += 1
            if pul:
                Z[t, c] = 1. if t == tb[j] else 0.
                c += 1
    return Z


@jit
def brk1(y, tb, kind, trend, lev, slo, pul, pmax, ic, common, sel, tr):
    """Unit-root regression at given break dates. kind 0: innovational, 1: additive outlier, 2: LM (Lee-Strazicich).
    sel 0: the t statistic; 1: also t^2 of the last break term; 2: SSR of the regression. Returns statistic, lag, criterion to minimise."""
    T, nb = len(y), len(tb)
    dy = np.zeros(T)
    dy[1:] = y[1:] - y[:-1]
    y1 = np.zeros(T)
    if kind == 0:
        y1[1:] = y[:-1]
        Z = brkz(T, tb, trend, lev, slo, pul)
        r = lagsel(dy, y1, Z, dy.reshape(T, 1), 1, pmax, ic, common)
        c = r[0]
        if sel == 1:                                            # significance of one break term
            w = Z.shape[1] - 1
            Z0 = Z[:, :w].copy()
            u = lagsel(dy, y1, Z0, dy.reshape(T, 1), 1, r[1], 0, common)
            c = -(u[3] - r[3]) / (r[3] / (r[4] - r[5]))
        elif sel == 2:                                          # compared at one lag order
            c = lagsel(dy, y1, Z, dy.reshape(T, 1), 1, pmax, 0, common)[3] if ic else r[3]
        return r[0], r[1], c
    if kind == 1:
        Z = brkz(T, tb, trend, lev, slo, 0)
        e, b, ssr = ols(y, Z)
        de = np.zeros(T)
        de[1:] = e[1:] - e[:-1]
        y1[1:] = e[:-1]
        P = np.zeros((T, nb if lev and pul else 0))
        D = np.zeros((T, P.shape[1] + 1))
        D[:, -1] = de
        if P.shape[1]:
            for j in range(nb):
                P[tb[j], j] = 1
                D[tb[j], j] = 1
        r = lagsel(de, y1, P, D, 1, pmax, ic, common)
        c = r[0]
        if sel == 1:
            w = Z.shape[1] - 1
            Z0 = Z[:, :w].copy()
            c = -(ols(y, Z0)[2] - ssr) / (ssr / (T - w - 1))
        elif sel == 2:
            c = ssr
        return r[0], r[1], c
    # Lagrange multiplier principle: detrend with coefficients from first differences
    Z = np.zeros((T, 1 + nb * (lev + slo)))
    for t in range(T):
        Z[t, 0] = 1
        c = 1
        for j in range(nb):
            if lev:
                Z[t, c] = 1. if t == tb[j] else 0.
                c += 1
            if slo:
                Z[t, c] = 1. if t >= tb[j] else 0.
                c += 1
    e, b, ssr = ols(dy[1:], np.ascontiguousarray(Z[1:]))
    s = np.zeros(T)
    for t in range(1, T):
        s[t] = s[t - 1] + e[t - 1]
    if tr:                                                      # free of the break position
        a = 0
        for j in range(nb + 1):
            z = tb[j] if j < nb else T
            for t in range(a, z):
                s[t] = s[t] * T / (z - a)
            a = z
    ds = np.zeros((T, 1))
    ds[1:, 0] = s[1:] - s[:-1]
    y1[1:] = s[:-1]
    r = lagsel(dy, y1, Z, ds, 1, pmax, ic, common)
    return r[0], r[1], r[3] if sel == 2 else r[0]


@jit
def _row(y, a, fix, nb, lo, hi, gap, kind, trend, lev, slo, pul, pmax, ic, common, sel, tr):
    """All candidates whose first break is a (or the only new break with `fix` dates held)."""
    o = np.full((len(y) + 1, 3), np.nan)
    if nb == 1:
        for f in fix:
            if abs(f - a) < gap:
                return o
        tb = np.zeros(len(fix) + 1, np.int64)
        tb[:-1] = fix
        tb[-1] = a
        if kind == 2:
            tb = np.sort(tb)
        r = brk1(y, tb, kind, trend, lev, slo, pul, pmax, ic, common, sel, tr)
        o[a, 0], o[a, 1], o[a, 2] = r[0], r[1], r[2]
        return o
    for b in range(a + gap, hi + 1):
        r = brk1(y, np.array([a, b]), kind, trend, lev, slo, pul, pmax, ic, common, sel, tr)
        o[b, 0], o[b, 1], o[b, 2] = r[0], r[1], r[2]
    return o


NOFIX = np.zeros(0, np.int64)


def search(y, nb=1, kind=0, trend=1, lev=1, slo=0, pul=0, pmax=0, ic=0, common=True, sel=0, tr=0, trim=.1, gap=None, fix=NOFIX, serial=False, rng=None):
    """Grid search over one or two break dates. Returns statistic, lag, dates (0-based last period of the old regime + 1), grid of statistics."""
    T = len(y)
    k = pmax + 3
    lo, hi = rng or (max(int(np.ceil(trim * T)), k), min(int((1 - trim) * T), T - 3))
    gap = gap or (3 if slo else 2)
    if hi <= lo + (gap if nb > 1 else 0):
        raise ModelError("There are too few periods for this break test. Reduce the trimming or the maximum number of lags.")
    A = range(lo, hi + 1 if nb == 1 else hi - gap + 1)
    f = lambda a: _row(y, a, fix, nb, lo, hi, gap, kind, trend, lev, slo, pul, pmax, ic, common, sel, tr)
    if nb == 1:
        o = np.full((T + 1, 3), np.nan)
        for a in A:
            o[a] = f(a)[a]
        j = int(np.nanargmin(o[:, 2]))
        return o[j, 0], int(o[j, 1]), [j], o[:, 0]
    G = np.stack([f(a) for a in A] if serial else list(POOL.map(f, A)))
    j = np.unravel_index(int(np.nanargmin(G[:, :, 2])), G.shape[:2])
    return G[j][0], int(G[j][1]), [lo + int(j[0]), int(j[1])], (lo, G[:, :, 0])


# ================================================================ helpers
def det(T, d, extra=()):
    t = np.arange(1, T + 1.)
    c = ([np.ones(T)] if d != "n" else []) + ([t / T] if d in ("ct", "ctt", "ctq") else []) + ([(t / T) ** 2] if d in ("ctt", "ctq") else []) + ([(t / T) ** 3] if d == "ctq" else [])
    return np.column_stack(c + list(extra)) if c or len(extra) else np.zeros((T, 0))


def mi(d):
    return {"n": 0, "c": 1, "ct": 2}[d]


def dem(y, d):
    return ols(y, det(len(y), d))[0] if d != "n" else y.copy()


def bw(T, k=4):
    return int(round(k * (T / 100) ** (2 / 9)))


def lrv(e, kind="bartlett", l=None):
    """Long-run variance: iid, bartlett, qs, spc (Sul-Phillips-Choi, with Bartlett), kurozumi, ar."""
    e, n = np.asarray(e, float), len(e)
    g = lambda j: e[j:] @ e[:n - j] / n
    if kind == "iid":
        return g(0)
    if kind in ("bartlett", "qs"):
        l = bw(n) if l is None else l
        if kind == "bartlett":
            return g(0) + 2 * sum((1 - j / (l + 1)) * g(j) for j in range(1, int(l) + 1))
        if l <= 0:
            return g(0)
        a = 6 * np.pi * np.arange(1, n) / (5 * l)
        w = 3 / a ** 2 * (np.sin(a) / a - np.cos(a))
        return g(0) + 2 * sum(w[j - 1] * g(j) for j in range(1, n))
    if kind in ("spc", "kurozumi"):
        if kind == "kurozumi":
            a = e[1:] @ e[:-1] / (e[:-1] @ e[:-1])
            k = .7
            l = min(1.1447 * (4 * a * a * n / ((1 + a) ** 2 * (1 - a) ** 2)) ** (1 / 3), 1.1447 * (4 * k * k * n / ((1 + k) ** 2 * (1 - k) ** 2)) ** (1 / 3))
            return lrv(e, "bartlett", int(l))
        r = arfit(e, 8, 2)
        a = r["phi"].sum()
        u = r["e"]
        s = u[1:] @ u[:-1] / (u[:-1] @ u[:-1])
        l = 1.1447 * (4 * s * s * len(u) / ((1 + s) ** 2 * (1 - s) ** 2)) ** (1 / 3)
        return min(lrv(u, "bartlett", int(l)) / (1 - a) ** 2, n * g(0))
    raise ModelError("Unknown long-run variance.")


def arfit(e, pmax=8, ic=2, p=None):
    """Autoregression without constant, order by ic on a common sample."""
    n = len(e)
    best = None
    for q in range(1, pmax + 1) if p is None else [p]:
        X = np.column_stack([e[pmax - j:n - j] for j in range(1, q + 1)])
        y = e[pmax:]
        b = np.linalg.lstsq(X, y, rcond=None)[0]
        u = y - X @ b
        v = np.log(u @ u / len(u)) + (np.log(len(u)) if ic == 2 else 2) * q / len(u)
        if best is None or v < best[0]:
            best = v, q, b, u
    return dict(phi=best[2], e=best[3], p=best[1])


def adf(y, d="c", pmax=8, ic="tsig", common=True, Z=None):
    """t statistic of the lagged level; Z replaces the deterministic terms."""
    T = len(y)
    dy, y1 = np.zeros(T), np.zeros(T)
    dy[1:], y1[1:] = np.diff(y), y[:-1]
    r = lagsel(dy, y1, np.ascontiguousarray(det(T, d) if Z is None else Z), dy.reshape(T, 1), 1, int(pmax), IC[ic] if isinstance(ic, str) else ic, common)
    return dict(t=r[0], p=int(r[1]), b=r[2], ssr=r[3], n=int(r[4]), k=int(r[5]))


def regress(y, d, p, Z=None, x=None):
    """Full output of the test regression at p lags: names, coefficients, standard errors, residuals."""
    T = len(y)
    dy = np.r_[np.nan, np.diff(y)]
    Z = det(T, d) if Z is None else Z
    X = np.column_stack([np.r_[np.nan, y[:-1]] if x is None else x, Z] + [np.r_[np.full(j, np.nan), dy[:-j]] for j in range(1, p + 1)])[p + 1:]
    Y = dy[p + 1:]
    b, *_ = np.linalg.lstsq(X, Y, rcond=None)
    e = Y - X @ b
    s2 = e @ e / (len(Y) - X.shape[1])
    V = np.linalg.pinv(X.T @ X) * s2
    return dict(b=b, se=np.sqrt(np.diag(V)), V=V, e=e, s2=s2, X=X, y=Y, n=len(Y))


def interp(cv, r2):
    """Critical values tabulated at squared correlations .1, .2, ..., 1."""
    A = np.asarray(cv, float)
    x = min(max(r2, .1), 1.) * 10
    i = min(int(np.floor(x)), 9)
    return (1 - x + i) * A[i - 1] + (x - i) * A[i]


def step(cv, T, cuts):
    return cv[int(np.searchsorted(cuts, T))]


def rsf(name, i, x):
    return np.asarray(TAB[name]["mat_param"][i]) @ x


# ----------------------------------------------------- simulated distributions
_ND = None
PG = np.r_[.001, .0025, np.arange(1, 200) / 200, .9975, .999]


def nd():
    global _ND
    if _ND is None:
        f = os.path.join(HERE, "tables", "nulldist.npz")
        _ND = dict(np.load(f)) if os.path.exists(f) else {}
    return _ND


def nullq(key, T):
    """Quantiles of a statistic without lags under a Gaussian random walk, by the length of the series (interpolated in 1/T)."""
    N = nd()
    if key not in N:
        return None
    A = N[key]                                                  # first column: T
    g = A[:, 0]
    x, xg = 1 / T, 1 / g
    o = np.argsort(xg)
    return np.array([np.interp(x, xg[o], A[o, j]) for j in range(1, A.shape[1])])


def pv(key, T, s, side="left"):
    """p-value and critical values (1, 5, 10%) from the simulated distribution."""
    q = nullq(key, T)
    if q is None or not np.isfinite(s):
        return None, None
    c = float(np.interp(s, q, PG))
    if side == "left":
        return c, np.interp([.01, .05, .1], PG, q)
    return 1 - c, np.interp([.99, .95, .9], PG, q)


def out(name, stat, lag=None, cv=None, p=None, side="left", null=UR, src="", ref="", **x):
    return dict(name=name, stat=float(stat), lag=lag, cv=None if cv is None else [float(v) for v in np.ravel(cv)], p=None if p is None else float(min(max(p, 0), 1)), side=side, null=null, src=src, ref=ref, extra=x)


def verdict(r, a=.05):
    """True: the null is rejected at level a (1, 5 or 10%)."""
    if r["cv"] is not None:
        c = r["cv"][{.01: 0, .05: 1, .1: 2}[a]]
        return r["stat"] < c if r["side"] == "left" else r["stat"] > c
    return None if r["p"] is None else r["p"] < a


# ================================================================ classical tests
def t_adf(y, d="c", pmax=8, ic="tsig", common=True):
    from statsmodels.tsa.adfvalues import mackinnoncrit, mackinnonp
    r = adf(y, d, pmax, ic, common)
    return out("ADF", r["t"], r["p"], mackinnoncrit(1, d, r["n"]), mackinnonp(r["t"], d, 1), src="MacKinnon (2010)", rho=1 + r["b"], reg=("y", d))


def t_pp(y, d="c", kind="bartlett", l=None):
    from statsmodels.tsa.adfvalues import mackinnoncrit, mackinnonp
    T = len(y)
    r = regress(y, d, 0)
    n, g0 = r["n"], r["e"] @ r["e"] / r["n"]
    lam = lrv(r["e"], kind, bw(T) if l is None else l)
    tau = r["b"][0] / r["se"][0]
    s = np.sqrt(r["s2"])
    zt = tau * np.sqrt(g0 / lam) - n * (lam - g0) * r["se"][0] / (2 * np.sqrt(lam) * s)
    za = n * r["b"][0] - .5 * (lam - g0) * (n * r["se"][0] / s) ** 2
    c = np.asarray(TAB["_get_cv_Za"]["crit"][mi(d)])
    p, _ = pv(f"pp_za_{d}", T, za)
    return [out("Phillips-Perron Zt", zt, None, mackinnoncrit(1, d, n), mackinnonp(zt, d, 1), src="MacKinnon (2010)"),
            out("Phillips-Perron Zα", za, None, step(c, T, [25, 50, 100, 250, 500, 750]), p, src="Fuller (1996)")]


def t_kpss(y, d="c", kind="bartlett", l=None, Z=None):
    T = len(y)
    e = ols(y, det(T, d) if Z is None else Z)[0]
    s = float((np.cumsum(e) ** 2).sum() / (T ** 2 * lrv(e, kind, l)))
    if Z is not None:
        return s
    A = np.asarray(TAB["rsf_kpss"]["mat_param"][mi(d) - 1]) @ (1 / T) ** np.arange(5)
    P = np.r_[.0001, .0002, .0005, np.arange(1, 10) / 1000, .01 + .005 * np.arange(197), .991 + .001 * np.arange(9), .9995, .9998, .9999]
    return out("KPSS", s, None, rsf("_get_cv_KPSSrsf", mi(d) - 1, [1, 1 / T]), 1 - np.interp(s, A, P), "right", ST, "Response surface, Sephton (2022)", bw=l if l is not None else bw(T))


CBAR = {"c": -7., "ct": -13.5}


@jit
def gls(y, Z, cbar):
    """Local-to-unity detrending: residual series and SSR of the quasi-differenced regression."""
    T = len(y)
    a = 1 + cbar / T
    ya, Za = y.copy(), Z.copy()
    ya[1:] = y[1:] - a * y[:-1]
    Za[1:] = Z[1:] - a * Z[:-1]
    e, b, ssr = ols(ya, Za)
    return y - Z @ b, ssr


def t_dfgls(y, d="c", pmax=8, ic="maic", common=True):
    T = len(y)
    u, _ = gls(y, det(T, d), CBAR[d])
    r = adf(u, "n", pmax, ic, common)
    n, p = T - r["p"], r["p"] + 1
    x = [1, 1 / n, 1 / n ** 2, 1 / n ** 3, 1 / n ** 4, p / n, p ** 2 / n, p ** 3 / n, p ** 4 / n]
    pr, cv = pv(f"dfgls_{d}", T, r["t"])
    cr = rsf("_get_cv_DFGLSrsf", mi(d) - 1, x) if T >= 40 else cv
    return out("DF-GLS", r["t"], r["p"], cr, pr, src="Response surface, Sephton (2021)", rho=1 + r["b"])


def s2ar(u, p):
    """Autoregressive estimate of the spectral density at frequency zero (Ng-Perron)."""
    r = regress(u, "n", p)
    return (r["e"] @ r["e"] / r["n"]) / (1 - r["b"][1:].sum()) ** 2


def mstats(u, s2, d, cbar, T):
    k = (u[:-1] ** 2).sum() / T ** 2
    e = u[-1] ** 2 / T
    za = (e - s2) / (2 * k)
    msb = np.sqrt(k / s2)
    mpt = (cbar ** 2 * k - cbar * e) / s2 if d == "c" else (cbar ** 2 * k + (1 - cbar) * e) / s2
    return za, za * msb, msb, mpt


NPCV = {"c": [[-13.8, -8.1, -5.7], [-2.58, -1.98, -1.62], [.174, .233, .275], [1.78, 3.17, 4.45]], "ct": [[-23.8, -17.3, -14.2], [-3.42, -2.91, -2.62], [.143, .168, .185], [4.03, 5.48, 6.67]]}


def t_ngp(y, d="c", pmax=8, ic="maic"):
    """M tests and the point-optimal test; lags chosen on OLS-detrended data (Perron-Qu 2007)."""
    T = len(y)
    Z = det(T, d)
    u, sa = gls(y, Z, CBAR[d])
    p = adf(dem(y, d), "n", pmax, ic)["p"]
    s2 = s2ar(u, p)
    m = mstats(u, s2, d, CBAR[d], T)
    pt = (sa - (1 + CBAR[d] / T) * gls(y, Z, 0.)[1]) / s2
    o = [out(n, v, p, c, pv(f"{k}_{d}", T, v)[0], src="Ng and Perron (2001), Table 1") for n, k, v, c in zip(("Ng-Perron MZα", "Ng-Perron MZt", "Ng-Perron MSB", "Ng-Perron MPT"), ("mza", "mzt", "msb", "mpt"), m, NPCV[d])]
    c = step(TAB["_get_cv_erspt"]["crit"][mi(d) - 1], T, [50, 100, 200])
    return o + [out("ERS point-optimal", pt, p, c, pv(f"pt_{d}", T, pt)[0], src="Elliott, Rothenberg and Stock (1996)")]


def t_lm(y, pmax=8, ic="tsig", common=True):
    s, p, *_ = brk1(y, NOFIX, 2, 1, 0, 0, 0, pmax, IC[ic], common, 0, 0)
    n, q = len(y) - p - 1, p + 1
    return out("Schmidt-Phillips LM", s, int(p), rsf("_get_cv_LMrsf", 0, [1, 1 / n, 1 / n ** 2, q / n, (q / n) ** 2]), pv("lm0", len(y), s)[0], src="Response surface, Nazlioglu and Lee (2020)")


def t_vr(y, qs=(2, 4, 8, 16), B=0):
    """Lo-MacKinlay variance ratios with heteroskedasticity-robust statistics and the Chow-Denning maximum."""
    d = np.diff(y)
    n, m = len(d), d.mean()
    s = ((d - m) ** 2).sum() / (n - 1)
    a = (d - m) ** 2
    R = []
    for q in qs:
        if q >= n / 2:
            continue
        r = y[q:] - y[:-q] - q * m
        vr = (r @ r) / (q * (n - q + 1) * (1 - q / n)) / s
        dl = [(a[j:] @ a[:-j]) / a.sum() ** 2 for j in range(1, q)]
        v = sum((2 * (q - j) / q) ** 2 * dl[j - 1] for j in range(1, q))
        v0 = 2 * (2 * q - 1) * (q - 1) / (3 * q * n)
        R.append((q, vr, (vr - 1) / np.sqrt(v0), (vr - 1) / np.sqrt(v)))
    z = max(abs(r[3]) for r in R)
    return R, out("Variance ratio, Chow-Denning maximum", z, None, [stats.norm.ppf(1 - (1 - (1 - x) ** (1 / len(R))) / 2) for x in (.01, .05, .1)], 1 - (2 * stats.norm.cdf(z) - 1) ** len(R), "right", "random walk", "Studentised maximum modulus")


def t_hlm(y, d="c", c=2 / 3, l=.66):
    """Harris, Leybourne and McCabe (2007): stationarity test that allows near integration; standard normal."""
    T = len(y)
    a = 1 - (10 if d == "c" else 15) / T
    z = np.r_[y[0], y[1:] - a * y[:-1]]
    Z = det(T, d)
    Zq = np.vstack([Z[:1], Z[1:] - a * Z[:-1]])
    e = ols(z, Zq)[0]
    k = int(np.floor((c * T) ** .5)) if c else 1
    u = e[k:] * e[:-k]
    s = u.sum() / np.sqrt(len(u) * lrv(u - 0, "bartlett", int(l * 12 * (T / 100) ** .25)))
    return out("Harris-Leybourne-McCabe", s, k, stats.norm.ppf([.99, .95, .9]), stats.norm.sf(s), "right", ST, "Standard normal")


# ================================================================ one and two breaks
def _named(tb):
    return sorted(int(b) for b in tb)


def _br(name, key, y, src, cv=None, d=None, flags=None, **k):
    s, p, tb, path = search(y, **k)
    q, c = pv(key, len(y), s)
    return out(name, s, p, cv if cv is not None else c, q, src=src if cv is not None else "Simulated for this sample size", breaks=_named(tb), path=path, flags=flags)


ZA = {"A": (1, 0, [-5.34, -4.80, -4.58]), "B": (0, 1, [-4.93, -4.42, -4.11]), "C": (1, 1, [-5.57, -5.08, -4.82])}
BM = {"A": "level", "B": "trend slope", "C": "level and slope"}


def t_za(y, m="A", pmax=8, ic="tsig", trim=.15, common=True):
    l, s, cv = ZA[m]
    return _br(f"Zivot-Andrews, {BM[m]}", f"za_{m}", y, "Zivot and Andrews (1992)", cv, flags=(1, l, s), trend=1, lev=l, slo=s, pmax=pmax, ic=IC[ic], common=common, trim=trim)


def t_perron(y, m="IO1", pmax=8, ic="tsig", trim=.1, sel="mint", common=True):
    """Perron (1997): IO1 level, IO2 level and slope, AO slope."""
    l, s, u, k = {"IO1": (1, 0, 1, 0), "IO2": (1, 1, 1, 0), "AO": (0, 1, 0, 1)}[m]
    n = {"IO1": "level, innovational", "IO2": "level and slope, innovational", "AO": "slope, additive"}[m]
    if sel == "maxt":                                           # date where the break term is most significant
        o = [brk1(y, np.array([a]), k, 1, l, s, u, pmax, IC[ic], common, 0, 0) for a in range(max(int(trim * len(y)), pmax + 3), int((1 - trim) * len(y)))]
        lo = max(int(trim * len(y)), pmax + 3)
        w = [_tterm(y, lo + i, k, l, s, u, int(r[1]), m) for i, r in enumerate(o)]
        i = int(np.argmax(w))
        q, c = pv(f"pe_{m}_t", len(y), o[i][0])
        path = np.full(len(y) + 1, np.nan)
        path[lo:lo + len(o)] = [r[0] for r in o]
        return out(f"Perron, {n}", o[i][0], int(o[i][1]), c, q, src="Simulated for this sample size", breaks=[lo + i], path=path, flags=(1, l, s))
    return _br(f"Perron, {n}", f"pe_{m}", y, "", None, flags=(1, l, s), kind=k, trend=1, lev=l, slo=s, pul=u, pmax=pmax, ic=IC[ic], common=common, trim=trim)


def _tterm(y, b, k, l, s, u, p, m):
    """|t| of the break in slope (IO2, AO) or in level (IO1)."""
    T = len(y)
    tb = np.array([b])
    if k == 0:
        Z = brkz(T, tb, 1, l, s, u)
        r = regress(y, "c", p, Z)
        return abs(r["b"][1 + (3 if s else 2)] / r["se"][1 + (3 if s else 2)])
    Z = brkz(T, tb, 1, l, s, 0)
    e, c, ssr = ols(y, Z)
    return np.sqrt((ols(y, Z[:, :-1].copy())[2] - ssr) / (ssr / (T - 3)))


def t_pv(y, kind="IO", nb=1, pmax=8, ic="tsig", trim=.05, common=True):
    """Perron-Vogelsang (1992) with one break in the mean, Clemente-Montanes-Reyes (1998) with two."""
    n = ("Perron-Vogelsang" if nb == 1 else "Clemente-Montañés-Reyes") + (", innovational" if kind == "IO" else ", additive")
    return _br(n, f"pv_{kind}{nb}", y, "", None, flags=(0, 1, 0), nb=nb, kind=int(kind == "AO"), trend=0, lev=1, slo=0, pul=1, pmax=pmax, ic=IC[ic], common=common, trim=trim)


LPC = {"A": [-6.74, -6.16, -5.89], "C": [-7.19, -6.75, -6.48]}


def t_lp(y, m="C", pmax=8, ic="tsig", trim=.1, common=True):
    l, s, _ = ZA[m]
    return _br(f"Lumsdaine-Papell, {BM[m]}", f"lp_{m}", y, "", None, flags=(1, l, s), nb=2, trend=1, lev=l, slo=s, pmax=pmax, ic=IC[ic], common=common, trim=trim)


def t_np(y, m="A", pmax=8, ic="tsig", trim=.2, common=True):
    """Narayan-Popp (2010): two innovational breaks dated one after the other by the significance of the impulse."""
    s = int(m == "C")
    tb = NOFIX
    for _ in range(2):
        *_, n, _g = search(y, 1, 0, 1, 1, s, 1, pmax, IC[ic], common, 1, trim=trim, fix=tb)
        tb = np.r_[tb, n].astype(np.int64)
    r = brk1(y, np.sort(tb), 0, 1, 1, s, 1, pmax, IC[ic], common, 0, 0)
    q, c = pv(f"np_{m}", len(y), r[0])
    return out(f"Narayan-Popp, two breaks in {BM[m]}", r[0], int(r[1]), c, q, src="Simulated for this sample size", breaks=_named(tb), flags=(1, 1, s))


def t_ls(y, nb=1, m="C", pmax=8, ic="tsig", trim=.1, tr=False, common=True):
    """Lee-Strazicich minimum LM: A breaks in level, C breaks in level and slope; tr: statistic free of the break position."""
    s = int(m == "C")
    k = f"ls{nb}{m}{'t' if tr and s else ''}"
    r = _br(f"Lee-Strazicich LM, {nb} break{'s' if nb > 1 else ''} in {BM[m]}", k, y, "", None, flags=(1, 1, s), nb=nb, kind=2, trend=1, lev=1, slo=s, pmax=pmax, ic=IC[ic], common=common, trim=trim, tr=int(tr))
    return r


def t_kapet(y, m=3, model="C", pmax=8, ic="tsig", trim=.1, common=True):
    """Kapetanios (2005): up to m breaks added one at a time where the SSR is smallest; the statistic is the smallest t met on the way."""
    l, s, _ = ZA[model]
    tb, best = NOFIX, (np.inf, 0)
    gap = max(int(np.ceil(trim * len(y))), 2)
    steps = []
    for j in range(m):
        t, p, b, path = search(y, 1, 0, 1, l, s, 0, pmax, IC[ic], common, 2, trim=trim, gap=gap, fix=tb)
        v = np.nanmin(path)
        steps.append((j + 1, b[0], v))
        tb = np.r_[tb, b].astype(np.int64)
        if v < best[0]:
            best = v, int(p)
    q, c = pv(f"ka{m}{model}", len(y), best[0])
    return out(f"Kapetanios, up to {m} breaks in {BM[model]}", best[0], best[1], c, q, src="Simulated for this sample size", breaks=_named(tb), steps=steps, flags=(1, l, s))


def lam5(b, T):
    return np.r_[np.sort(b) / T, np.zeros(5 - len(b))]


def cbar(b, T):
    """Non-centrality parameter of Carrion-i-Silvestre, Kim and Perron (2009) for breaks in the trend."""
    L = lam5(b, T)
    D = np.abs(np.array([L[i] - L[j] for i in range(5) for j in range(i + 1, 5)]))
    return float(np.r_[1, L, L ** 2, L ** 3, L ** 4, D, D ** 2, D ** 3, D ** 4] @ np.ravel(TAB["_get_cbar"]["param"][0]))


def glscv(b, T, cb):
    """1, 5, 10% critical values of MSB, MZa, MZt (also the ADF) and PT (also MPT)."""
    L = lam5(b, T)
    D = np.abs(np.array([L[i] - L[j] for i in range(5) for j in range(i + 1, 5)]))
    x = np.r_[1, L, L ** 2, cb, L * cb, cb ** 2, L * cb ** 2, D * cb, D ** 2 * cb, D ** 3 * cb, D ** 4 * cb]
    c = x @ np.asarray(TAB["pd_msbur_rsf"]["param"][0])
    return dict(MSB=c[[0, 2, 3]], MZa=c[[4, 6, 7]], MZt=c[[8, 10, 11]], PT=c[[12, 14, 15]])


@jit
def _glsssr(y, tb, lev, slo, cb):
    return gls(y, brkz(len(y), tb, 1, lev, slo, 0), cb)[1]


def glsbreaks(y, m, lev, slo, trim=.1, known=None):
    """Dates that minimise the SSR of the quasi-differenced regression. The non-centrality parameter depends on the dates, so the two are iterated."""
    if known is not None:
        return np.asarray(known, np.int64)
    T = len(y)
    b = _glsb(y, m, lev, slo, trim, -float(T) if slo else -13.5)     # start from least squares in levels
    for _ in range(20 if slo else 0):
        n = _glsb(y, m, lev, slo, trim, cbar(b, T))
        if (n == b).all():
            break
        b = n
    return b


def _glsb(y, m, lev, slo, trim, cb):
    """Coordinate search from several starts at a given non-centrality parameter."""
    T = len(y)
    h = max(int(trim * T), 3)
    f = lambda b: _glsssr(y, np.sort(b).astype(np.int64), lev, slo, cb)
    if m == 1:
        g = np.arange(h, T - h + 1)
        return np.array([g[np.argmin([f(np.array([b])) for b in g])]])
    R = np.random.default_rng(0)
    best = None
    seqb = NOFIX
    for _ in range(m):                                          # start: one date at a time
        g = [b for b in range(h, T - h + 1) if all(abs(b - c) >= h for c in seqb)]
        if not g:
            raise ModelError("The series is too short for that many breaks. Reduce their number or the trimming.")
        seqb = np.r_[seqb, g[int(np.argmin([f(np.r_[seqb, b]) for b in g]))]]
    S = [seqb, np.round(np.arange(1, m + 1) * T / (m + 1)).astype(int)]
    while len(S) < 6:
        c = np.sort(R.integers(h, T - h, m))
        if np.diff(np.r_[0, c, T]).min() >= h:
            S.append(c)
        elif len(S) == 2 and h * (m + 1) > .8 * T:
            break
    for b in S:
        b, v = np.sort(b).astype(np.int64), np.inf
        while True:
            for j in range(m):
                lo, hi = (b[j - 1] if j else 0) + h, (b[j + 1] if j < m - 1 else T) - h
                g = np.arange(lo, hi + 1)
                if len(g):
                    w = [f(np.r_[b[:j], c, b[j + 1:]]) for c in g]
                    b[j] = g[int(np.argmin(w))]
            n = f(b)
            if n >= v - 1e-9:
                break
            v = n
        if best is None or v < best[0]:
            best = v, b.copy()
    return best[1]


def t_ckp(y, m=1, model="C", pmax=8, ic="maic", trim=.1, known=None):
    """GLS and M tests with m breaks (Perron-Rodriguez 2003; Carrion-i-Silvestre, Kim and Perron 2009). A level, B slope, C both."""
    T = len(y)
    l, s, _ = ZA[model]
    b = glsbreaks(y, m, l, s, trim, known) if m else NOFIX
    cb = cbar(b, T) if s or not m else -13.5
    Z = brkz(T, b, 1, l, s, 0)
    u, sa = gls(y, Z, cb)
    p = adf(ols(y, Z)[0], "n", pmax, ic)["p"]
    s2 = s2ar(u, p)
    za, zt, msb, mpt = mstats(u, s2, "ct", cb, T)
    pt = (sa - (1 + cb / T) * gls(y, Z, 0.)[1]) / s2
    a = adf(u, "n", p, "fixed")["t"]
    c = glscv(b, T, cb) if s else dict(MSB=NPCV["ct"][2], MZa=NPCV["ct"][0], MZt=NPCV["ct"][1], PT=NPCV["ct"][3])
    nm = f"{m} break{'s' if m != 1 else ''} in {BM[model]}"
    return [out(f"{n}, {nm}", v, p, c[k], src="Carrion-i-Silvestre, Kim and Perron (2009)", breaks=_named(b), cbar=cb, flags=(1, l, s)) for n, v, k in (("ADF-GLS", a, "MZt"), ("MZα", za, "MZa"), ("MZt", zt, "MZt"), ("MSB", msb, "MSB"), ("MPT", mpt, "PT"), ("PT", pt, "PT"))]


@jit
def _ssr2(y, a, hi, gap, trend, lev, slo):
    o = np.full(len(y) + 1, np.inf)
    for b in range(a + gap, hi + 1):
        o[b] = ols(y, brkz(len(y), np.array([a, b]), trend, lev, slo, 0))[2]
    return o


KPB = {"AN": (0, 1, 0), "A": (1, 1, 0), "B": (1, 0, 1), "C": (1, 1, 1)}
KPN = {"AN": "level, no trend", "A": "level", "B": "trend slope", "C": "level and slope"}


def t_kpssb(y, m="C", nb=1, kind="bartlett", l=None, trim=.1):
    """KPSS with one or two breaks at the dates that minimise the SSR (Kurozumi 2002; Carrion-i-Silvestre and Sanso 2007)."""
    T = len(y)
    tr, lv, sl = KPB[m]
    lo, hi = max(int(round(trim * T)), 2), int(round((1 - trim) * T))
    if nb == 1:
        w = np.full(T + 1, np.inf)
        for b in range(lo, hi + 1):
            w[b] = ols(y, brkz(T, np.array([b]), tr, lv, sl, 0))[2]
        tb = [int(np.argmin(w))]
    else:
        lo, hi = max(int(.05 * T), 2), min(int(.95 * T), T - 2)
        G = np.stack(list(POOL.map(lambda a: _ssr2(y, a, hi, 3 if sl else 2, tr, lv, sl), range(lo, hi - 1))))
        i = np.unravel_index(int(np.argmin(G)), G.shape)
        tb = [lo + int(i[0]), int(i[1])]
    s = t_kpss(y, "ct", kind, l, brkz(T, np.array(tb), tr, lv, sl, 0))
    if nb == 2:
        k = {"AN": 0, "A": 1, "B": 2, "C": 3}[m]
        i, j = min(max(int(np.floor(10 * tb[0] / T + .5)), 1), 8) - 1, min(max(int(np.floor(10 * tb[1] / T + .5)), 2), 9) - 2
        cv = [TAB["cv_kpss2"][a][k][i][j] for a in ("mat_cv1", "mat_cv5", "mat_cv10")]
    else:
        cv = kpcv(m, tb[0] / T)
    return out(f"KPSS, {nb} break{'s' if nb > 1 else ''} in {KPN[m]}", s, None, cv, None, "right", ST, "Carrion-i-Silvestre and Sansó (2007)" if nb == 2 else "Simulated at the estimated date", breaks=tb, flags=KPB[m])


_KP = {}


def kpcv(m, lam):
    """Limit distribution of the KPSS statistic with one break at the fraction lam, by simulation (seed fixed)."""
    k = (m, round(min(max(lam, .05), .95), 2))
    if k not in _KP:
        n, R = 400, np.random.default_rng(7)
        Z = np.linalg.qr(brkz(n, np.array([int(round(k[1] * n))]), *KPB[m], 0))[0]
        E = R.standard_normal((n, 6000))
        E -= Z @ (Z.T @ E)
        _KP[k] = np.quantile((np.cumsum(E, 0) ** 2).sum(0) / n ** 2 / (E ** 2).mean(0), [.99, .95, .9])
    return _KP[k]


# ================================================================ Fourier terms
def four(T, k):
    t = 2 * np.pi * np.arange(1, T + 1) / T
    k = np.atleast_1d(k)
    return np.column_stack([f(j * t) for j in k for f in (np.sin, np.cos)])


FK = {"int": list(range(1, 6)), "frac": [round(.1 * i, 1) for i in range(1, 51)]}


def _fk(kmax, frac):
    return [round(.1 * i, 1) for i in range(1, int(10 * kmax) + 1)] if frac else [float(i) for i in range(1, int(kmax) + 1)]


def fkey(k):
    return f"{k:g}" if k != round(k) else str(int(k))


def _fF(e0, e1, q, dfn):
    return ((e0 - e1) / q) / (e1 / dfn)


def t_fadf(y, d="c", pmax=8, ic="tsig", kmax=5, frac=False, common=True, cum=False):
    """Enders-Lee (2012): ADF with one Fourier frequency, integer or fractional; cum: frequencies 1..n together."""
    T, best = len(y), None
    W = []
    for k in _fk(kmax, frac):
        Z = np.column_stack([det(T, d), four(T, np.arange(1, int(k) + 1) if cum else k)])
        r = adf(y, d, pmax, ic, common, Z)
        w = r["ssr"] / r["n"] if not cum else np.log(r["ssr"] / r["n"]) + 2 * r["k"] / r["n"]
        W.append(w)
        if best is None or w < best[0]:
            best = w, k, r
    _, k, r = best
    u = adf(y, d, r["p"], "fixed")
    F = _fF(u["ssr"], r["ssr"], 2 * (int(k) if cum else 1), r["n"] - r["k"])
    i = 0 if T <= 150 else 1 if T <= 349 else 2 if T <= 500 else 3
    key = f"f{'c' if cum else ''}adf_{d}_{fkey(k)}"
    cv = TAB["_getFourierADFCrit"]["crit"][4 * (mi(d) - 1) + i][int(k) - 1] if not frac and not cum and k <= 5 else None
    q, c = pv(key, T, r["t"])
    Fc = TAB["fstatADFcv"]["crit"][4 * (mi(d) - 1) + i][0] if not frac and not cum else None
    return out("Fourier ADF" + (" (cumulative)" if cum else " (fractional)" if frac else ""), r["t"], r["p"], cv if cv is not None else c, q, src="Enders and Lee (2012)" if cv is not None else "Simulated for this sample size", k=k, F=F, Fcv=Fc, freq=(_fk(kmax, frac), W), fit=(d, k, cum))


def t_flm(y, pmax=8, ic="tsig", kmax=5, frac=False, common=True):
    T, best, W = len(y), None, []
    dy, D = np.r_[0, np.diff(y)], np.zeros((T, 1))
    for k in _fk(kmax, frac):
        f = four(T, k)
        df = np.vstack([np.zeros((1, 2)), np.diff(f, axis=0)])
        Z = np.column_stack([np.ones(T), df])
        e = ols(dy[1:], Z[1:].copy())[0]
        s = np.r_[0, np.cumsum(e)]
        D[1:, 0] = np.diff(s)
        r = lagsel(dy, np.r_[0, s[:-1]], Z, D.copy(), 1, pmax, IC[ic], common)
        W.append(r[3] / r[4])
        if best is None or W[-1] < best[0]:
            best = W[-1], k, r
    _, k, r = best
    i = 0 if T <= 150 else 1 if T <= 349 else 2 if T <= 500 else 3
    q, c = pv(f"flm_{fkey(k)}", T, r[0])
    cv = TAB["_getFourierLMCrit"]["crit"][i][int(k) - 1] if not frac else None
    return out("Fourier LM", r[0], int(r[1]), cv if cv is not None else c, q, src="Enders and Lee (2012)" if cv is not None else "Simulated for this sample size", k=k, freq=(_fk(kmax, frac), W), fit=("ct", k, False))


FCB = {"c": [-7, -12.25, -8.25, -7.75, -7.5, -7.25], "ct": [-13.5, -22, -16.25, -14.75, -14.25, -14]}


def t_fgls(y, d="c", pmax=8, ic="maic", kmax=5, common=True):
    """Rodrigues and Taylor (2012)."""
    T, best, W = len(y), None, []
    for k in range(1, min(int(kmax), 5) + 1):
        u, _ = gls(y, np.column_stack([det(T, d), four(T, k)]), float(FCB[d][k]))
        r = adf(u, "n", pmax, ic, common)
        W.append(r["ssr"] / r["n"])
        if best is None or W[-1] < best[0]:
            best = W[-1], k, r
    _, k, r = best
    i = 0 if T <= 150 else 1 if T <= 350 else 2
    q, _ = pv(f"fgls_{d}_{k}", T, r["t"])
    return out("Fourier DF-GLS", r["t"], r["p"], TAB["_getFourierGLSCrit"]["crit"][3 * (mi(d) - 1) + i][k - 1], q, src="Rodrigues and Taylor (2012)", k=k, freq=(list(range(1, len(W) + 1)), W), fit=(d, k, False))


def fstar(y, d, kmax=5, frac=False):
    """Frequency with the smallest SSR and the F test of its two terms."""
    T = len(y)
    K = _fk(kmax, frac)
    W = [ols(y, np.column_stack([det(T, d), four(T, k)]))[2] for k in K]
    j = int(np.argmin(W))
    z = det(T, d).shape[1] + 2
    e0 = ols(y, det(T, d))[2] if d != "n" else y @ y
    return K[j], _fF(e0, W[j], 2, T - z), (K, W)


def t_fkpss(y, d="c", kmax=5, kind="bartlett", l=None):
    """Becker, Enders and Lee (2006)."""
    T = len(y)
    k, F, W = fstar(y, d, min(kmax, 5))
    s = t_kpss(y, d, kind, l, np.column_stack([det(T, d), four(T, k)]))
    i = 0 if T <= 250 else 1 if T <= 500 else 2
    A = np.asarray(TAB["rsf_kpss_fourier"]["mat_param"][5 * (mi(d) - 1) + int(k) - 1]) @ (1 / T) ** np.arange(5)
    P = np.r_[.0001, .0002, .0005, np.arange(1, 10) / 1000, .01 + .005 * np.arange(197), .991 + .001 * np.arange(9), .9995, .9998, .9999]
    return out("Fourier KPSS", s, None, TAB["_getFourierKPSSCrit"]["crit"][3 * (mi(d) - 1) + i][int(k) - 1], 1 - np.interp(s, A, P), "right", ST, "Becker, Enders and Lee (2006)", k=k, F=F, Fcv=TAB["fstatKPSScv"]["crit"][2 * (mi(d) - 1) + int(T >= 500)][0], freq=W, fit=(d, k, False))


def t_dfadf(y, d="c", pmax=8, ic="tsig", kmax=3, stepk=.1, common=True):
    """Omay (2015), Cai and Omay (2022): double frequency, one for the sine and one for the cosine."""
    T, best = len(y), None
    K = np.round(np.arange(stepk, kmax + 1e-9, stepk), 2)
    t = 2 * np.pi * np.arange(1, T + 1) / T
    B = det(T, d)
    G = np.zeros((len(K), len(K)))
    p0 = adf(y, d, pmax, ic, common)["p"]
    for i, a in enumerate(K):
        for j, b in enumerate(K):
            r = adf(y, d, p0, "fixed", common, np.column_stack([B, np.sin(a * t), np.cos(b * t)]))
            G[i, j] = r["ssr"]
            if best is None or r["ssr"] < best[0]:
                best = r["ssr"], a, b
    _, a, b = best
    r = adf(y, d, pmax, ic, common, np.column_stack([B, np.sin(a * t), np.cos(b * t)]))
    u = adf(y, d, r["p"], "fixed", common)
    return out("Double-frequency Fourier ADF", r["t"], r["p"], None, None, src="Bootstrap", ks=float(a), kc=float(b), F=_fF(u["ssr"], r["ssr"], 2, r["n"] - r["k"]), grid=(K, G), fit=(d, (a, b), "double"))


def fitted(y, r):
    """Deterministic component a break or Fourier test removed, for the figure."""
    x, T = r["extra"], len(y)
    if "fit" in x:
        d, k, c = x["fit"]
        t = 2 * np.pi * np.arange(1, T + 1) / T
        f = np.column_stack([np.sin(k[0] * t), np.cos(k[1] * t)]) if c == "double" else four(T, np.arange(1, int(k) + 1) if c else k)
        return y - ols(y, np.column_stack([det(T, d), f]))[0]
    if x.get("breaks") and x.get("flags"):
        tr, l, s = x["flags"]
        return y - ols(y, brkz(T, np.array(x["breaks"]), tr, l, s, 0))[0]
    return None


# ================================================================ bootstrap p-values for any test
def sieve(y, B, seed=1, wild=False, pmax=8):
    """Series generated under a unit root: autoregression of the first differences, resampled or wild errors."""
    d = np.diff(y)
    m = d.mean()
    p = max(arfit(d - m, pmax, 1)["p"], 0)
    r = arfit(d - m, p, 1, p) if p else dict(phi=np.zeros(0), e=d - m, p=0)
    e, phi, n = r["e"] - r["e"].mean(), r["phi"], len(d)
    R = np.random.default_rng(seed)
    for _ in range(B):
        if wild:
            u = np.r_[np.full(n - len(e), 0.), e] * R.standard_normal(n)
        else:
            u = e[R.integers(0, len(e), n + 30)]
        v = np.zeros(len(u))
        for t in range(len(u)):
            v[t] = u[t] + sum(phi[j] * v[t - 1 - j] for j in range(min(p, t)))
        yield y[0] + np.r_[0, np.cumsum(v[-n:] + m)]


def boot(fn, y, B=399, seed=1, wild=False, cb=None, side="left"):
    """fn(series) -> statistic. Returns p-value, critical values and the bootstrap draws."""
    s = fn(y)
    L = list(sieve(y, B, seed, wild))
    out_, o = np.full(B, np.nan), 0
    for i in range(0, B, 16):
        for j, v in enumerate(POOL.map(lambda z: _safe(fn, z), L[i:i + 16])):
            out_[i + j] = v
        if cb:
            cb(min((i + 16) / B, 1))
    g = out_[np.isfinite(out_)]
    if side == "left":
        return s, (1 + (g <= s).sum()) / (len(g) + 1), np.quantile(g, [.01, .05, .1]), g
    return s, (1 + (g >= s).sum()) / (len(g) + 1), np.quantile(g, [.99, .95, .9]), g


def _safe(fn, z):
    try:
        return fn(z)
    except Exception:
        return np.nan
