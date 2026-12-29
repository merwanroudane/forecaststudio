"""Nonlinear, smooth-transition, wavelet, quantile and RALS unit-root tests.

Developed by Dr Merwan Roudane (merwanroudane920@gmail.com, https://github.com/merwanroudane).
"""
import numpy as np
from scipy import stats
from .base import ModelError
from .nbx import jit
from . import ur
from .ur import IC, POOL, PG, TAB, _chol, adf, brk1, dem, det, four, fstar, lagsel, mi, nullq, ols, out, pv
from .qreg import rq


# ================================================================ joint tests with lag choice
@jit
def joint(dep, X, Z, D, first, pmax, ic, common):
    """dep on X (tested), Z and lags of the single series D. Returns coefficients of X, their covariance, SSR, SSR without X, rows, regressors, lag."""
    T, m, q = len(dep), X.shape[1], Z.shape[1]
    K = q + pmax + m + 1
    M = np.zeros((T, K))
    for t in range(first, T):
        M[t, :q] = Z[t]
        for j in range(1, pmax + 1):
            if t - j >= first:
                M[t, q + j - 1] = D[t - j]
        M[t, q + pmax:q + pmax + m] = X[t]
        M[t, K - 1] = dep[t]
    R, idx = np.zeros((K, K)), np.zeros(K, np.int64)
    A = np.ascontiguousarray(M[first + pmax:])
    S = A.T @ A
    lo = first + pmax
    best, bv = pmax, np.inf
    if ic:
        for p in range(pmax, -1, -1):
            if not common:
                while lo > first + p:
                    lo -= 1
                    for a in range(K):
                        for b in range(K):
                            S[a, b] += M[lo, a] * M[lo, b]
            n = T - lo
            k = 0
            for i in range(q):
                idx[k] = i
                k += 1
            for i in range(m):
                idx[k] = q + pmax + i
                k += 1
            for i in range(p):
                idx[k] = q + i
                k += 1
            idx[k] = K - 1
            r = _chol(S, idx, k + 1, R)
            ssr = R[k, k] ** 2
            if ic == 3:
                best = p
                if p == 0 or abs(R[k - 1, k]) / np.sqrt(ssr / (n - r)) > 1.645:
                    break
            else:
                c = 2. if ic in (1, 5) else np.log(n) if ic == 2 else 2 * np.log(np.log(n))
                v = np.log(ssr / n + 1e-300) + c * r / n
                if v < bv:
                    best, bv = p, v
    p = best
    B = np.ascontiguousarray(M[first + p:])
    c = np.zeros(q + p + m + 1, np.int64)
    c[:q + p] = np.arange(q + p)
    c[q + p:] = np.arange(q + pmax, K)
    W = np.zeros((B.shape[0], len(c)))
    for i in range(len(c)):
        W[:, i] = B[:, c[i]]
    S = W.T @ W
    w = q + p
    k = _chol(S, np.arange(w + m + 1), w + m + 1, R)
    n = W.shape[0]
    ssr = R[w + m, w + m] ** 2
    ssr0 = ssr
    for i in range(m):
        ssr0 += R[w + i, w + m] ** 2
    U = np.zeros((m, m))
    b = np.zeros(m)
    for i in range(m - 1, -1, -1):
        if R[w + i, w + i] > 0:
            v = R[w + i, w + m]
            for j in range(i + 1, m):
                v -= R[w + i, w + j] * b[j]
            b[i] = v / R[w + i, w + i]
            U[i, i] = 1 / R[w + i, w + i]
            for l in range(i + 1, m):
                v = 0.
                for j in range(i + 1, l + 1):
                    v += R[w + i, w + j] * U[j, l]
                U[i, l] = -v / R[w + i, w + i]
    V = U @ U.T * (ssr / max(n - k, 1))
    return b, V, ssr, ssr0, n, k, p


def _j(dep, X, Z=None, D=None, pmax=0, ic=0, common=True, first=1):
    T = len(dep)
    return joint(dep, np.ascontiguousarray(X), np.zeros((T, 0)) if Z is None else np.ascontiguousarray(Z), dep if D is None else D, first, pmax, ic, common)


def F(r, m):
    return (r[3] - r[2]) / m / (r[2] / (r[4] - r[5]))


def _l(v):
    return np.r_[0, v[:-1]]


def onesided(b, V):
    """Wald statistic for coefficients of which the first can only be negative under the alternative (Kruse 2011; Hu and Chen 2016)."""
    w = b[1:] - V[1:, 0] / V[0, 0] * b[0]
    S = V[1:, 1:] - np.outer(V[1:, 0], V[0, 1:]) / V[0, 0]
    return float(w @ np.linalg.solve(S, w) + (b[0] < 0) * b[0] ** 2 / V[0, 0])


# kind: (powers of the lagged series, statistic)
PW = {"kss": ((3,), "t"), "kruse": ((3, 2), "one"), "sollis": ((3, 4), "F"), "huchen": ((3, 2, 1), "one"), "pascalau": ((4, 3, 2), "F"), "cg": ((3, 2), "W"), "adf": ((1,), "t")}
NM = {"kss": "Kapetanios-Shin-Snell (ESTAR)", "kruse": "Kruse (ESTAR, any location)", "sollis": "Sollis 2009 (asymmetric ESTAR)", "huchen": "Hu-Chen (ESTAR and LSTAR)", "pascalau": "Pascalau (asymmetric NLSTAR)",
      "cg": "Cuestas-Garratt (cubic trend)", "adf": "ADF"}
SRC = "Simulated for this sample size"


def nlstat(v, kind, pmax=0, ic=0, common=True):
    """Statistic of a series already free of deterministic terms, with its regression."""
    s = np.std(v) + 1e-300
    v = v / s
    dv = np.r_[0, np.diff(v)]
    pw, how = PW[kind]
    r = _j(dv, np.column_stack([_l(v) ** a for a in pw]), pmax=pmax, ic=ic, common=common)
    b, V = r[0], r[1]
    if how == "t":
        return float(b[0] / np.sqrt(V[0, 0])), r
    if how == "one":
        return onesided(b, V), r
    f = F(r, len(pw))
    return float(f * len(pw) if how == "W" else f), r


def _side(kind):
    return "left" if PW[kind][1] == "t" else "right"


def t_nl(y, kind="kss", d="c", pmax=8, ic="tsig", common=True):
    if kind == "cg":
        d = "ctq"
    v = ols(y, det(len(y), d))[0] if d != "n" else y
    s, r = nlstat(v, kind, pmax, IC[ic], common)
    p, c = pv(f"{kind}_{d}", len(y), s, _side(kind))
    x = {}
    if kind == "sollis":                                        # symmetry, used when the unit root is rejected
        x["sym"] = (r[0][1] ** 2 / r[1][1, 1], float(stats.f.sf(r[0][1] ** 2 / r[1][1, 1], 1, r[4] - r[5])))
    return out(NM[kind], s, r[6], c, p, _side(kind), src=SRC, b=r[0], **x)


def t_fnl(y, kind="kss", d="c", pmax=8, ic="tsig", kmax=5, frac=False, common=True):
    """Fourier detrending first (Christopoulos and Leon-Ledesma 2010, and the Kruse and Sollis versions)."""
    T = len(y)
    k, Fk, W = fstar(y, d, kmax, frac)
    v = ols(y, np.column_stack([det(T, d), four(T, k)]))[0]
    s, r = nlstat(v, kind, pmax, IC[ic], common)
    p, c = pv(f"f{'r' if kind == 'adf' else kind}_{d}_{ur.fkey(k)}", T, s, _side(kind))
    n = {"kss": "Fourier KSS", "kruse": "Fourier Kruse", "sollis": "Fourier Sollis", "adf": "Fourier residual ADF"}[kind]
    return out(n + (" (fractional)" if frac else ""), s, r[6], c, p, _side(kind), src=SRC, k=k, F=Fk, freq=W, fit=(d, k, False))


# ---------------------------------------------------- threshold adjustment
def _tarx(v, mtar, th=0.):
    l = _l(v)
    z = np.r_[0, 0, np.diff(v)[:-1]] if mtar else l
    i = z >= th
    return np.column_stack([l * i, l * ~i]), i


def t_tar(y, mtar=False, d="c", pmax=8, ic="tsig", search=False, trim=.15, common=True):
    """Enders and Granger (1998); search: threshold that minimises the SSR (Chan 1993)."""
    v = dem(y, d)
    dv = np.r_[0, np.diff(v)]
    f = 2 if mtar else 1
    th = 0.
    if search:
        z = np.sort((np.r_[0, 0, np.diff(v)[:-1]] if mtar else _l(v))[f:])
        g = np.unique(z[int(trim * len(z)):int((1 - trim) * len(z))])
        th = min(g, key=lambda a: _j(dv, _tarx(v, mtar, a)[0], first=f)[2])
    X, i = _tarx(v, mtar, th)
    r = _j(dv, X, pmax=pmax, ic=IC[ic], common=common, first=f)
    b, V = r[0], r[1]
    w = (b[0] - b[1]) ** 2 / (V[0, 0] + V[1, 1] - 2 * V[0, 1])
    k = f"{'mtar' if mtar else 'tar'}{'s' if search else ''}_{d}"
    p, c = pv(k, len(y), F(r, 2), "right")
    return out(f"Enders-Granger {'M-' if mtar else ''}TAR" + (", estimated threshold" if search else ""), F(r, 2), r[6], c, p, "right", src=SRC, b=b, se=np.sqrt(np.diag(V)), sym=(w, float(stats.f.sf(w, 1, r[4] - r[5]))), th=float(th), tmax=float(max(b / np.sqrt(np.diag(V)))))


def t_bbc(y, d="c", pmax=8, ic="aic", trim=.15, common=True):
    """Symmetric three-regime SETAR: random walk inside a band, mean reversion outside; sup Wald (Bec, Ben Salem and Carrasco 2004)."""
    v = dem(y, d)
    dv = np.r_[0, np.diff(v)]
    l = _l(v)
    a = np.sort(np.abs(l[1:]))
    p0 = lagsel(dv, l, np.zeros((len(y), 0)), dv.reshape(-1, 1), 1, pmax, IC[ic], common)[1]
    G = np.quantile(a, np.linspace(trim, 1 - trim, 60))
    W = []
    for g in G:
        o = l > g
        u = l < -g
        i = ~(o | u)
        r = _j(dv, np.column_stack([l * i, (l - g) * o, (l + g) * u]), np.column_stack([i.astype(float), o.astype(float) + u]), pmax=int(p0))
        W.append(3 * F(r, 3))
    j = int(np.argmax(W))
    p, c = pv(f"bbc_{d}", len(y), W[j], "right")
    return out("Bec-Ben Salem-Carrasco (three-regime SETAR)", W[j], int(p0), c, p, "right", src=SRC, th=float(G[j]), path2=(G, W))


@jit
def _inft(v, dv, z2, G, pmax, ic, common):
    best = (np.inf, 0., 0)
    T = len(v)
    Z, D = np.zeros((T, 0)), dv.reshape(T, 1)
    x = np.zeros(T)
    for g in G:
        for t in range(2, T):
            x[t] = v[t - 1] * (1 - np.exp(-g * z2[t]))
        r = lagsel(dv, x, Z, D, 2, pmax, ic, common)
        if r[0] < best[0]:
            best = (r[0], g, int(r[1]))
    return best


def t_inft(y, kind="kilic", d="c", pmax=8, ic="tsig", common=True):
    """Smallest t over the speed of transition. Kilic (2011): the last change drives the transition; Park and Shintani (2016): the lagged level does."""
    v = dem(y, d)
    dv = np.r_[0, np.diff(v)]
    if kind == "kilic":
        z = np.r_[0, 0, dv[1:-1]] ** 2
        s = np.std(dv[1:])
        G = np.geomspace(.01, 100, 60) / s ** 2
    else:
        z = _l(v) ** 2
        G = np.geomspace(.1, 1000, 60) ** 2 / np.mean(v ** 2) / 100
    s, g, p = _inft(v, dv, z, G, pmax, IC[ic], common)
    q, c = pv(f"{kind}_{d}", len(y), s)
    return out({"kilic": "Kiliç inf-t (ESTAR, transition by changes)", "ps": "Park-Shintani inf-t (ESTAR, transition by levels)"}[kind], s, p, c, q, src=SRC, gamma=float(g))


# ---------------------------------------------------- smooth transition in the trend
@jit
def _basis(T, model, a, b, c, e):
    """A: level; B: level with a fixed trend; C: level and trend; D: trend only; E: level and trend, no trend before. Second transition when e >= 0."""
    n = 2 if e >= 0 else 1
    k = {0: 1, 1: 1, 2: 2, 3: 1, 4: 2}[model]
    base = 2 if model in (1, 2) else 1
    Z = np.zeros((T, base + n * k))
    for t in range(T):
        x = (t + 1) / T
        Z[t, 0] = 1
        if base == 2:
            Z[t, 1] = x
        for j in range(n):
            g, m = (a, b) if j == 0 else (c, e)
            u = -np.exp(g) * (x - m)
            s = 1 / (1 + np.exp(min(max(u, -500.), 500.)))
            if model in (0, 1):
                Z[t, base + j] = s
            elif model == 3:
                Z[t, base + j] = x * s
            else:
                Z[t, base + 2 * j] = s
                Z[t, base + 2 * j + 1] = x * s
    return Z


@jit
def smooth(y, model, double):
    """Least squares over speed and midpoint: a grid, then a pattern search. Returns residuals and the parameters."""
    T = len(y)
    GS = np.array([1.5, 2.3, 3., 3.7, 4.5, 5.5, 7.])
    best = np.inf
    P = np.array([3., .5, 3., -1.])
    if double:
        MS = np.linspace(.08, .92, 13)
        for i in range(13):
            for j in range(i + 2, 13):
                for g in (2.3, 3.7, 6.):
                    for h in (2.3, 3.7, 6.):
                        s = ols(y, _basis(T, model, g, MS[i], h, MS[j]))[2]
                        if s < best:
                            best = s
                            P[:] = np.array([g, MS[i], h, MS[j]])
    else:
        for g in GS:
            for m in np.linspace(.05, .95, 25):
                s = ols(y, _basis(T, model, g, m, 0., -1.))[2]
                if s < best:
                    best = s
                    P[:] = np.array([g, m, 0., -1.])
    st = np.array([.6, .03, .6, .03])
    for _ in range(40):
        ok = False
        for i in range(4 if double else 2):
            for s in (1., -1.):
                Q = P.copy()
                Q[i] += s * st[i]
                if i % 2 == 0:
                    Q[i] = min(max(Q[i], 1.), 9.)
                else:
                    Q[i] = min(max(Q[i], .05), .95)
                v = ols(y, _basis(T, model, Q[0], Q[1], Q[2], Q[3]))[2]
                if v < best * (1 - 1e-9):
                    best, P, ok = v, Q, True
        if not ok:
            st = st / 2
            if st[1] < 1e-4:
                break
    e, b, s = ols(y, _basis(T, model, P[0], P[1], P[2], P[3]))
    return e, P


MD = {"A": "level", "B": "level, fixed trend", "C": "level and trend", "D": "trend", "E": "level and trend, none before"}


def t_lstr(y, m="A", kind="adf", double=False, pmax=8, ic="tsig", common=True):
    """Leybourne-Newbold-Vougas (1998), Vougas (2006), Harvey-Mills (2002), Sollis (2004), Cook-Vougas (2009), Cuestas-Ordonez (2014)."""
    e, P = smooth(y, "ABCDE".index(m), double)
    x = {}
    if kind in ("tar", "mtar"):
        X, i = _tarx(e, kind == "mtar")
        r = _j(np.r_[0, np.diff(e)], X, pmax=pmax, ic=IC[ic], common=common, first=2 if kind == "mtar" else 1)
        s, p, side = F(r, 2), r[6], "right"
        b, V = r[0], r[1]
        w = (b[0] - b[1]) ** 2 / (V[0, 0] + V[1, 1] - 2 * V[0, 1])
        x["sym"] = (w, float(stats.f.sf(w, 1, r[4] - r[5])))
    else:
        s, r = nlstat(e, kind, pmax, IC[ic], common)
        p, side = r[6], _side(kind)
    n = "Harvey-Mills, two transitions" if double else {"adf": "Leybourne-Newbold-Vougas" if m in "ABC" else "Vougas", "tar": "Sollis 2004 (transition and TAR)", "mtar": "Cook-Vougas (transition and M-TAR)", "kss": "Cuestas-Ordóñez (transition and ESTAR)"}[kind]
    q, c = pv(f"{'hm' if double else 'st'}{kind}_{m}", len(y), s, side)
    return out(f"{n}: {MD[m]}", s, p, c, q, side, src=SRC, mid=[float(P[1])] + ([float(P[3])] if double else []), speed=[float(np.exp(P[0]))] + ([float(np.exp(P[2]))] if double else []), fitv=y - e, **x)


# ---------------------------------------------------- wavelets
def haar(y):
    """First-level scaling and detail coefficients."""
    n = len(y) // 2 * 2
    a, b = y[len(y) - n::2], y[len(y) - n + 1::2]
    return (a + b) / np.sqrt(2), (b - a) / np.sqrt(2)


def t_wav(y, kind="adf", d="c", pmax=8, ic="tsig", fourier=False, kmax=5, common=True):
    """The test on the low-frequency half of the series (Eroglu and Soybilgen 2018; Aydin and Pata 2020)."""
    v, _ = haar(y)
    if fourier:
        r = ur.t_fadf(v, d, pmax, ic, kmax, common=common) if kind == "adf" else t_fnl(v, kind, d, pmax, ic, kmax, common=common)
    else:
        r = ur.t_adf(v, d, pmax, ic, common) if kind == "adf" else t_nl(v, kind, d, pmax, ic, common)
    r["name"] = ("Fourier wavelet " if fourier else "Wavelet ") + {"adf": "ADF", "kss": "KSS", "kruse": "Kruse", "sollis": "Sollis"}[kind]
    r["extra"].pop("fit", None)
    r["extra"].pop("reg", None)
    return r


def t_fg(y, d="c", l=None):
    """Fan and Gencay (2010): share of the energy in the scaling coefficients of the maximal-overlap transform."""
    v = dem(y, d)
    T = len(v)
    w, s = (v[1:] - v[:-1]) / 2, (v[1:] + v[:-1]) / 2
    g = (s @ s) / (s @ s + w @ w)
    e = ur.regress(v, "n", 0)["e"]
    st = T * (g - 1) * ur.lrv(e, "bartlett", l) / (e @ e / len(e)) * 1.
    p, c = pv(f"fg_{d}", T, st)
    return out("Fan-Gençay wavelet energy ratio", st, None, c, p, src=SRC, ratio=float(g))


# ================================================================ RALS
def mixq(key, T, rho2):
    """Quantiles of rho*tau + sqrt(1-rho2)*N(0,1), the limit of a t statistic with stationary covariates (Hansen 1995)."""
    q = nullq(key, T)
    if q is None:
        return None
    r = np.sqrt(min(max(rho2, .01), 1))
    s = np.sqrt(max(1 - r * r, 1e-10))
    w = np.diff(np.r_[0, (PG[1:] + PG[:-1]) / 2, 1])
    x = np.linspace(r * q[0] - 4 * s, r * q[-1] + 4 * s, 1200)
    return x, (stats.norm.cdf((x[:, None] - r * q[None]) / s) * w).sum(1)


def mixp(key, T, rho2, s):
    m = mixq(key, T, rho2)
    if m is None:
        return None, None
    x, P = m
    return float(np.interp(s, x, P)), np.interp([.01, .05, .1], P, x)


def rals(dep, X, W):
    """t of the first column of X with and without the terms in the second and third moments of the residuals (Im, Lee and Tieslau 2014)."""
    b, *_ = np.linalg.lstsq(X, dep, rcond=None)
    e = dep - X @ b
    m2, m3 = np.mean(e ** 2), np.mean(e ** 3)
    A = np.column_stack([X, e ** 2 - m2, e ** 3 - m3 - 3 * m2 * e])
    c, *_ = np.linalg.lstsq(A, dep, rcond=None)
    u = dep - A @ c
    s = u @ u / (len(dep) - A.shape[1])
    return float(c[0] / np.sqrt(s * np.linalg.pinv(A.T @ A)[0, 0])), float(s / (e @ e / (len(dep) - X.shape[1])))


def t_rals(y, kind="adf", d="c", pmax=8, ic="tsig", kmax=5, m="C", nb=1, trim=.1, common=True):
    """RALS versions of ADF, LM, LM with breaks, Fourier ADF and KSS."""
    T = len(y)
    dy = np.r_[0, np.diff(y)]
    lags = lambda u, p: [np.r_[np.zeros(j), u[:-j]] for j in range(1, p + 1)]
    x, cv = {}, None
    if kind in ("adf", "fadf"):
        Z = det(T, d)
        if kind == "fadf":
            r = ur.t_fadf(y, d, pmax, ic, kmax, common=common)
            k, p = r["extra"]["k"], r["lag"]
            Z = np.column_stack([Z, four(T, k)])
            x, key, n = dict(k=k, fit=r["extra"]["fit"]), f"fadf_{d}_{ur.fkey(k)}", "RALS Fourier ADF"
        else:
            p, key, n = adf(y, d, pmax, ic, common)["p"], f"adf_{d}", "RALS-ADF"
        X = np.column_stack([_l(y), Z] + lags(dy, p))[p + 1:]
        s, r2 = rals(dy[p + 1:], X, None)
        if kind == "adf":
            cv = ur.interp(TAB["crit_RALSadf"]["crt"][mi(d) - 1], r2)
    elif kind in ("lm", "lmb"):
        tb = np.zeros(0, np.int64)
        sl = 0
        if kind == "lmb":
            r = ur.t_ls(y, nb, m, pmax, ic, trim, tr=m == "C", common=common)
            tb, sl, p = np.array(r["extra"]["breaks"]), int(m == "C"), r["lag"]
            x = dict(breaks=r["extra"]["breaks"], flags=r["extra"]["flags"])
            key, n = f"ls{nb}{m}{'t' if sl else ''}", f"RALS-LM, {nb} break{'s' if nb > 1 else ''} in {ur.BM[m]}"
        else:
            p, key, n = ur.t_lm(y, pmax, ic, common)["lag"], "lm0", "RALS-LM"
        t = np.arange(T)
        Z = np.column_stack([np.ones(T)] + [(t == b) * 1. for b in tb] + ([(t >= b) * 1. for b in tb] if sl else []))
        e = ols(dy[1:], Z[1:].copy())[0]
        S = np.r_[0, np.cumsum(e)]
        if sl:
            g = np.r_[0, np.sort(tb), T]
            for a, z in zip(g[:-1], g[1:]):
                S[a:z] *= T / (z - a)
        X = np.column_stack([_l(S), Z] + lags(np.r_[0, np.diff(S)], p))[p + 1:]
        s, r2 = rals(dy[p + 1:], X, None)
        if kind == "lm":
            cv = ur.interp(TAB["crit_RALSlm"]["crt"][0], r2)
        else:
            cv = ur.interp(TAB["_get_cv_RALSLM_breaks"]["crt"][0 if m == "A" else nb], r2)
    else:
        v = dem(y, d)
        s0, r = nlstat(v, "kss", pmax, IC[ic], common)
        p, key, n = r[6], f"kss_{d}", "RALS-KSS"
        dv = np.r_[0, np.diff(v)]
        s, r2 = rals(dv[p + 1:], np.column_stack([_l(v) ** 3 / np.var(v)] + lags(dv, p))[p + 1:], None)
    q, c = mixp(key, T, r2, s)
    return out(n, s, p, cv if cv is not None else c, q, src="Hansen (1995) form, table" if cv is not None else "Hansen (1995) form, simulated", rho2=r2, **x)


def t_cadf(y, x, d="c", p=1, q1=0, q2=0, l=None):
    """Hansen (1995): stationary covariates x (columns) with q1 leads and q2 lags."""
    T = len(y)
    x = np.asarray(x, float).reshape(T, -1)
    dy = np.r_[np.nan, np.diff(y)]
    sh = lambda v, j: np.r_[np.full(j, np.nan), v[:T - j]] if j >= 0 else np.r_[v[-j:], np.full(-j, np.nan)]
    X = np.column_stack([sh(y, 1), det(T, d)] + [sh(dy, j) for j in range(1, p + 1)] + [sh(v, j) for v in x.T for j in range(-q1, q2 + 1)])
    ok = np.isfinite(np.column_stack([dy, X])).all(1)
    X, Y = X[ok], dy[ok]
    b = np.linalg.lstsq(X, Y, rcond=None)[0]
    e = Y - X @ b
    s2 = e @ e / (len(Y) - X.shape[1])
    t = b[0] / np.sqrt(s2 * np.linalg.pinv(X.T @ X)[0, 0])
    m = X.shape[1] - x.shape[1] * (q1 + q2 + 1)
    v = Y - X[:, :m] @ b[:m]                                    # error before the covariates
    l = ur.bw(len(Y)) if l is None else l
    U = np.column_stack([v - v.mean(), e])
    S = U.T @ U / len(Y)
    for j in range(1, l + 1):
        G = U[j:].T @ U[:-j] / len(Y)
        S += (1 - j / (l + 1)) * (G + G.T)
    r2 = min(float(S[0, 1] ** 2 / (S[0, 0] * S[1, 1])), 1.)
    pq, c = mixp(f"adf_{d}", T, r2, t)
    return out("CADF with covariates (Hansen)", t, p, ur.interp(TAB["crit_QRadf"]["crt"][mi(d)], r2), pq, src="Hansen (1995)", rho2=r2, b=b, n=len(Y))


# ================================================================ quantile tests
def _hs(tau, n, hs=True, a=.05):
    x = stats.norm.ppf(tau)
    f = stats.norm.pdf(x)
    if hs:
        return n ** (-1 / 3) * stats.norm.ppf(1 - a / 2) ** (2 / 3) * (1.5 * f * f / (2 * x * x + 1)) ** (1 / 3)
    return n ** -.2 * (4.5 * f ** 4 / (2 * x * x + 1) ** 2) ** .2


def qbw(tau, n):
    h, m = _hs(tau, n), min(tau, 1 - tau)
    if h > m:
        h = _hs(tau, n, False)
    return h if h <= m else m / 1.5


def _qrf(y, X, tau):
    s = np.abs(X).max(0)
    return np.asarray(rq(np.ascontiguousarray(X / s), y, float(tau))).ravel()[:X.shape[1]] / s


def qdesign(y, d, p, k=None, kss=False):
    """Rows for the quantile regression: dependent variable, regressors (constant first, tested level second), column number of the tested one."""
    T = len(y)
    dy = np.r_[0, np.diff(y)]
    x1 = _l(y ** 3) if kss else _l(y)
    c = [np.ones(T), x1] + ([np.arange(1, T + 1) / T] if d == "ct" else []) + ([four(T, k)] if k else []) + [np.r_[np.zeros(j), dy[:-j]] for j in range(1, p + 1)]
    return (dy if kss else y)[p + 1:], np.column_stack(c)[p + 1:]


def qstat(Y, X, tau, kss=False, full=False):
    n = len(Y)
    b = _qrf(Y, X, tau)
    h = qbw(tau, n)
    u, l = _qrf(Y, X, min(tau + h, .999)), _qrf(Y, X, max(tau - h, .001))
    f = 2 * h / (X.mean(0) @ (u - l))
    f = f if f > 0 else .01
    O = np.delete(X, 1, 1)
    r = ols(X[:, 1], O)[0]
    t = f / np.sqrt(tau * (1 - tau)) * np.sqrt(r @ r) * (b[1] - (0 if kss else 1))
    return (t, b, f) if full else t


def t_quant(y, taus, d="c", pmax=8, ic="tsig", k=None, kss=False, p=None):
    """Koenker and Xiao (2004) by quantile, with Fourier terms (Li and Zheng 2018) or the ESTAR term; and the Kolmogorov-Smirnov statistic."""
    T = len(y)
    v = dem(y, d) if kss else y
    v = v / np.std(v) if kss else v
    if p is None:
        p = adf(y, d, pmax, ic)["p"]
    Y, X = qdesign(v, d if not kss else "c", p, k, kss)
    dy = np.r_[0, np.diff(v)][p + 1:]
    R = []
    for a in taus:
        t, b, f = qstat(Y, X, a, kss, True)
        e = Y - X @ b
        psi = a - (e < 0)
        w = dy if not k else e
        d2 = (np.cov(w, psi)[0, 1] / (np.std(w, ddof=1) * np.sqrt(a * (1 - a)))) ** 2
        cv = ur.interp(TAB["crit_qr_kss"]["crt"][mi(d) - 1] if kss else TAB["crit_QRadf"]["crt"][mi(d)], d2) if not k else None
        rho = b[1] if not kss else 1 + b[1]
        R.append(dict(tau=a, t=t, rho=rho, a0=b[0], d2=min(d2, 1), cv=cv, half=np.log(.5) / np.log(rho) if 0 < rho < 1 else np.inf))
    return dict(rows=R, p=p, k=k, kss=kss, qks=max(abs(r["t"]) for r in R), qcm=float(np.mean([r["t"] ** 2 for r in R])), d=d)


def quantboot(y, r, taus, B=299, seed=1, cb=None):
    """Bootstrap under a unit root: critical values by quantile and for the two summary statistics (Koenker and Xiao 2004)."""
    d, p, k, kss = r["d"], r["p"], r["k"], r["kss"]

    def one(z):
        try:
            v = dem(z, d) if kss else z
            v = v / np.std(v) if kss else v
            Y, X = qdesign(v, d if not kss else "c", p, k, kss)
            return [qstat(Y, X, a, kss) for a in taus]
        except Exception:
            return [np.nan] * len(taus)
    L, S = list(ur.sieve(y, B, seed)), []
    for i in range(0, B, 16):
        S += list(POOL.map(one, L[i:i + 16]))
        if cb:
            cb(min((i + 16) / B, 1))
    S = np.array(S)
    S = S[np.isfinite(S).all(1)]
    K, C = np.abs(S).max(1), (S ** 2).mean(1)
    t = np.array([q["t"] for q in r["rows"]])
    return dict(cv=np.quantile(S, [.01, .05, .1], axis=0).T, p=(1 + (S <= t).sum(0)) / (len(S) + 1), qks=(np.quantile(K, [.99, .95, .9]), (1 + (K >= r["qks"]).sum()) / (len(S) + 1)),
                qcm=(np.quantile(C, [.99, .95, .9]), (1 + (C >= r["qcm"]).sum()) / (len(S) + 1)), B=len(S))
