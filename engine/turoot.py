"""Unit roots in threshold autoregressions: Caner and Hansen (2001), Seo (2008), Kapetanios and Shin (2006), Bec, Ben Salem and Carrasco (2004), Chan, Giannerini, Goracci and Tong (threshold ARMA)."""
import math
import numpy as np
from scipy import stats
from .base import ModelError
from .cbreak import pjit, prange
from .nbx import ca, chol, jit, lsolve

# Caner and Hansen (2001), Tables 2 and 3: 10, 5 and 1% values for the trimming .15, .10, .05
CH_CV = {("R1", 0): ((10.84, 12.75, 16.97), (11.09, 13.00, 17.23), (11.35, 13.29, 17.51)), ("R2", 0): ((11.31, 13.24, 17.50), (11.66, 13.59, 17.85), (12.04, 14.03, 18.24)), ("t", 0): ((2.97, 3.26, 3.82), (3.01, 3.31, 3.85), (3.05, 3.34, 3.89)),
         ("R1", 1): ((14.06, 16.24, 20.75), (14.30, 16.44, 20.98), (14.56, 16.73, 21.21)), ("R2", 1): ((14.32, 16.49, 21.00), (14.66, 16.81, 21.36), (15.07, 17.22, 21.73)), ("t", 1): ((3.40, 3.69, 4.26), (3.45, 3.73, 4.29), (3.49, 3.77, 4.32))}
# their p-value functions: a + b s + c s**2 is compared with a chi2(d)
CH_P = {("R1", 0): ((1.11284, 1.13011, 0, 8), (.959260, 1.11866, 0, 8), (.783900, 1.10665, 0, 8)), ("R2", 0): ((-.0107136, 1.06417, 0, 7), (-.261715, 1.05436, 0, 7), (-.572447, 1.04393, 0, 7)),
        ("t", 0): ((1.47612, -.0230281, 1.04816, 6), (1.21165, -.561992, 1.07020, 5), (2.57297, 1.63643, 1.03960, 11)),
        ("R1", 1): ((.455551, 1.10432, 0, 10), (.281771, 1.09842, 0, 10), (.102428, 1.0908, 0, 10)), ("R2", 1): ((-.284809, 1.04342, 0, 9), (-.0204306, 1.09231, 0, 10), (-.349898, 1.08470, 0, 10)),
        ("t", 1): ((6.47943, 3.82216, .974897, 22), (5.93011, 3.74162, 1.00551, 22), (4.96307, 3.96004, .985536, 22))}
# Kapetanios and Shin (2006), Table 1: zero mean, mean, mean and trend; sup and average, exponential average
KS_CV = {"W": ((6.01, 7.49, 10.94), (7.29, 9.04, 12.64), (10.35, 12.16, 16.28)), "E": ((20.18, 42.30, 237.46), (38.28, 91.83, 555.57), (176.80, 437.03, 3428.92))}


def chp(kind, trend, trim, s):
    a, b, c, d = CH_P[(kind, trend)][trim]
    s = np.asarray(s, float)
    return stats.chi2.sf(np.maximum(a + b * s + c * s * s, 0), d)


# ================================================================ random numbers and series under the null
@jit
def _innov(u, n, kind, b):
    """0: drawn one by one; 1: signs changed at random (wild); 2: blocks of b neighbours."""
    m = len(u)
    out = np.empty(n)
    if kind == 0:
        for i in range(n):
            out[i] = u[np.random.randint(0, m)]
    elif kind == 1:
        d = n - m
        for i in range(n):
            out[i] = u[i - d if i >= d else np.random.randint(0, m)] * (1. if np.random.random() < .5 else -1.)
    else:
        i = 0
        while i < n:
            s = np.random.randint(0, m - b + 1)
            for j in range(b):
                if i < n:
                    out[i] = u[s + j]
                    i += 1
    return out


@jit
def _levels(y0, a, u):
    """Autoregression in levels with coefficients a, started from y0 (its last len(a) values count)."""
    k, h = len(a), len(y0)
    n = h + len(u)
    x = np.empty(n)
    x[:h] = y0
    for t in range(h, n):
        s = u[t - h]
        for i in range(k):
            if t - i - 1 >= 0:
                s += a[i] * x[t - i - 1]
        x[t] = s
    return x


def levels_of(rho, phi):
    """Lags in levels of dy = rho y(-1) + sum phi_j dy(-j)."""
    p = len(phi)
    a = np.zeros(p + 1)
    a[0] = 1 + rho
    for j in range(p):
        a[j] += phi[j]
        a[j + 1] -= phi[j]
    return a


# ================================================================ Caner and Hansen
@jit
def _chdesign(y, p, trend):
    T = len(y)
    n = T - 1 - p
    k = 2 + trend + p
    X, d = np.empty((n, k)), np.empty(n)
    for i in range(n):
        t = i + p + 1
        d[i] = y[t] - y[t - 1]
        X[i, 0] = 1.
        if trend:
            X[i, 1] = i + 1.
        X[i, 1 + trend] = y[t - 1]
        for j in range(1, p + 1):
            X[i, 1 + trend + j] = y[t - j] - y[t - j - 1]
    return X, d


@jit
def _chq(y, p, m, kind):
    T = len(y)
    n = T - 1 - p
    q = np.empty(n)
    for i in range(n):
        t = i + p                                                 # date of the last value known
        q[i] = y[t] - y[t - m] if kind == 0 else y[t - m + 1] - y[t - m] if kind == 1 else y[t - m + 1]
    return q


@jit
def _chgrid(s, p1, p2):
    """Candidate thresholds from sorted values: distinct values at the shares p1, p1 + .01, ..., p2."""
    n = len(s)
    u = np.empty(n)
    r = 0
    for i in range(n):
        if i == 0 or s[i] != s[i - 1]:
            u[r] = s[i]
            r += 1
    if r > 100:
        g = int(np.floor((p2 - p1) * 100 + .5)) + 1
        o = np.empty(g)
        for i in range(g):
            j = int(np.floor((p1 + .01 * i) * r + .5))
            o[i] = u[min(max(j, 1), r) - 1]
        return o
    a, b = max(int(np.floor(n * p1)), 1), min(int(np.ceil(n * p2)), r)
    return u[a - 1:b].copy() if b >= a else u[:0].copy()


@jit
def _solve(A, v, want):
    """b, quadratic form v'A^-1 v, and the diagonal of the inverse when wanted. Scaled first."""
    k = len(v)
    s = np.empty(k)
    for i in range(k):
        s[i] = 1 / np.sqrt(A[i, i]) if A[i, i] > 0 else 0.
        if s[i] == 0:
            return v, np.nan, v
    C = np.empty((k, k))
    for i in range(k):
        for j in range(k):
            C[i, j] = A[i, j] * s[i] * s[j]
    L = chol(C)
    if np.isnan(L[k - 1, k - 1]) or L[k - 1, k - 1] < 1e-7:
        return v, np.nan, v
    w = lsolve(L, v * s)
    g = np.sum(w * w)
    if not want:
        return v, g, v
    b = np.empty(k)
    for i in range(k - 1, -1, -1):
        c = w[i]
        for j in range(i + 1, k):
            c -= L[j, i] * b[j]
        b[i] = c / L[i, i]
    e = np.zeros(k)
    D = np.zeros(k)
    for i in range(k):
        e[:] = 0.
        e[i] = 1.
        z = lsolve(L, e)
        D[i] = np.sum(z * z)
    return b * s, g, D * s * s


@jit
def _split(S, S1, v, v1, sw, ns):
    a, r = len(sw), len(ns)
    K = 2 * a + r
    A, w = np.empty((K, K)), np.empty(K)
    for i in range(a):
        w[i], w[a + i] = v1[sw[i]], v[sw[i]] - v1[sw[i]]
        for j in range(a):
            A[i, j] = S1[sw[i], sw[j]]
            A[a + i, a + j] = S[sw[i], sw[j]] - A[i, j]
            A[i, a + j] = A[a + i, j] = 0.
        for j in range(r):
            A[i, 2 * a + j] = A[2 * a + j, i] = S1[sw[i], ns[j]]
            A[a + i, 2 * a + j] = A[2 * a + j, a + i] = S[sw[i], ns[j]] - S1[sw[i], ns[j]]
    for i in range(r):
        w[2 * a + i] = v[ns[i]]
        for j in range(r):
            A[2 * a + i, 2 * a + j] = S[ns[i], ns[j]]
    return A, w


@jit
def _ch(y, p, trend, kind, m1, m2, mf, p1, p2, sw, ns, J):
    """All statistics for every delay. Columns: threshold, SSR, W, R1, R2, -t1, -t2, periods below. Then the tests of each coefficient and the joint one at the delay in use."""
    X, d = _chdesign(y, p, trend)
    n, k = X.shape
    S, v, yy = X.T @ X, X.T @ d, d @ d
    b0, g0, _ = _solve(S, v, True)
    s0 = yy - g0
    a = len(sw)
    K = 2 * a + len(ns)
    M = m2 - m1 + 1
    out = np.full((M, 8), np.nan)
    ir = -1
    for i in range(a):
        if sw[i] == 1 + trend:
            ir = i
    one = np.full(a, np.nan)
    wj = np.nan
    best = np.full((M, 0), np.nan)
    keep = -1
    for i in range(M):
        q = _chq(y, p, m1 + i, kind)
        o = np.argsort(q)
        s = q[o]
        G = _chgrid(s, p1, p2)
        S1, v1 = np.zeros((k, k)), np.zeros(k)
        c, top, at = 0, -1., -1
        for g in range(len(G)):
            while c < n and s[c] < G[g]:
                t = o[c]
                for x in range(k):
                    v1[x] += X[t, x] * d[t]
                    for z in range(k):
                        S1[x, z] += X[t, x] * X[t, z]
                c += 1
            if c < k + 2 or n - c < k + 2:
                continue
            A, w = _split(S, S1, v, v1, sw, ns)
            f = _solve(A, w, False)[1]
            if f > top:
                top, at = f, g
        if at < 0:
            continue
        lam = G[at]
        S1[:], v1[:] = 0., 0.
        c = 0
        for t in range(n):
            if q[t] < lam:
                c += 1
                for x in range(k):
                    v1[x] += X[t, x] * d[t]
                    for z in range(k):
                        S1[x, z] += X[t, x] * X[t, z]
        A, w = _split(S, S1, v, v1, sw, ns)
        b, f, D = _solve(A, w, True)
        ss = yy - f
        s2 = ss / (n - K)
        t1, t2 = b[ir] / np.sqrt(D[ir] * s2), b[a + ir] / np.sqrt(D[a + ir] * s2)
        out[i] = np.array([lam, ss, (n - K) * (s0 - ss) / ss, t1 * t1 * (t1 < 0) + t2 * t2 * (t2 < 0), t1 * t1 + t2 * t2, -t1, -t2, float(c)])
        if keep < 0 or (mf == 0 and ss < out[keep, 1]) or m1 + i == mf:
            keep = i
            for x in range(a):
                one[x] = (b[x] - b[a + x]) ** 2 / ((D[x] + D[a + x]) * s2)
            if len(J):
                H = np.linalg.inv(A)
                nj = len(J)
                V, e = np.empty((nj, nj)), np.empty(nj)
                for x in range(nj):
                    e[x] = b[J[x]] - b[a + J[x]]
                    for z in range(nj):
                        V[x, z] = s2 * (H[J[x], J[z]] + H[a + J[x], a + J[z]] - H[J[x], a + J[z]] - H[a + J[x], J[z]])
                wj = _solve(V, e, False)[1]
    bi = -1
    for i in range(M):
        if out[i, 1] == out[i, 1] and (bi < 0 or out[i, 1] < out[bi, 1]):
            bi = i
    return out, one, wj, bi, keep, b0, s0


@pjit
def _chboot(B, T, y0, a, u, kind_, blk, p, trend, kind, m1, m2, mf, p1, p2, sw, ns, J, seed):
    M = m2 - m1 + 1
    W, C, Z = np.full((B, M, 5), np.nan), np.full((B, len(sw)), np.nan), np.full((B, 2), np.nan)
    for b in prange(B):
        np.random.seed(seed + b)
        x = _levels(y0, a, _innov(u, T - len(y0), kind_, blk))
        out, one, wj, bi, _, _, _ = _ch(x, p, trend, kind, m1, m2, mf, p1, p2, sw, ns, J)
        W[b] = out[:, 2:7]
        C[b] = one
        Z[b, 0], Z[b, 1] = out[bi, 2] if bi >= 0 else np.nan, wj
    return W, C, Z


def canerhansen(y, p=1, trend=False, kind=0, m1=1, m2=1, mf=0, trim=0, sw=None, J=(), B=499, inn=0, blk=0, seed=1):
    """kind 0: y(-1) - y(-m-1); 1: the difference m periods ago; 2: the level m periods ago. trim 0, 1, 2: .15, .10, .05. sw: lags of the differences that change (None: all). J: lags of the differences tested together; each must be allowed to change."""
    y, tr = ca(np.asarray(y, float)), int(trend)
    T = len(y)
    m2 = max(m1, m2)
    if p < 1:
        raise ModelError("This test needs at least one lag of the differences.")
    if m2 > p + (kind == 2):
        raise ModelError(f"The longest delay cannot exceed the number of lags, {p}" + (", plus one." if kind == 2 else "."))
    k = 2 + tr + p
    s = np.arange(k) if sw is None else np.r_[np.arange(2 + tr), 1 + tr + np.array(sorted(set(sw)), int)] if len(sw) else np.arange(2 + tr)
    ns = np.setdiff1d(np.arange(k), s)
    n = T - 1 - p
    if n < 2 * k + 12:
        raise ModelError(f"{n} periods are too few for {2 * k} coefficients. Use fewer lags.")
    p1 = (.15, .10, .05)[trim]
    J = np.array([int(np.flatnonzero(s == 1 + tr + j)[0]) for j in J if (s == 1 + tr + j).any()], np.int64)
    a = (p, tr, kind, m1, m2, mf, p1, 1 - p1, s.astype(np.int64), ns.astype(np.int64), J)
    out, one, wj, bi, ke, b0, s0 = _ch(y, *a)
    if bi < 0:
        raise ModelError("No threshold leaves enough periods in both regimes. Use fewer lags or a longer sample.")
    X, d = _chdesign(y, p, tr)
    e0 = d - X @ b0
    r = dict(tab=out, one=one, joint=float(wj), best=m1 + bi, m=m1 + ke, i=ke, th=float(out[ke, 0]), X=X, d=d, q=_chq(y, p, m1 + ke, kind), b0=b0, s0=s0, sw=s, ns=ns, n=n, k=k, trend=tr, p1=p1, ms=np.arange(m1, m2 + 1), W=float(out[bi, 2]))
    r["low"] = r["q"] < r["th"]
    tb = np.sqrt(np.diag(np.linalg.inv(X.T @ X)) * s0 / (n - k))
    r["se0"], r["adf"] = tb, float(b0[1 + tr] / tb[1 + tr])
    r["pa"] = {"R1": chp("R1", tr, trim, out[:, 3]), "R2": chp("R2", tr, trim, out[:, 4]), "t1": chp("t", tr, trim, out[:, 5]), "t2": chp("t", tr, trim, out[:, 6])}
    r["cv"] = {q: CH_CV[(q, tr)][trim] for q in ("R1", "R2", "t")}
    if B:
        y0, phi = ca(y[:p + 1] - y.mean()), b0[2 + tr:]
        blk = blk or max(2, round(1.3 * n ** (1 / 3)))
        U = {}
        for nm, rho in (("free", b0[1 + tr]), ("null", 0.)):
            U[nm] = _chboot(B, T, y0, levels_of(rho, phi), ca(e0), inn, blk, *a, seed)
        r["boot"] = U
        pv = lambda D, v: float(np.mean(D[np.isfinite(D)] > v)) if np.isfinite(D).any() else np.nan
        r["pw"] = {c: ([pv(U[c][0][:, i, 0], out[i, 2]) for i in range(len(out))], pv(U[c][2][:, 0], r["W"])) for c in U}
        r["pone"] = [pv(U["free"][1][:, j], one[j]) for j in range(len(one))]
        r["pjoint"] = pv(U["free"][2][:, 1], wj) if len(J) else np.nan
        r["pb"] = {q: [pv(U["null"][0][:, i, j], out[i, 2 + j]) for i in range(len(out))] for j, q in ((1, "R1"), (2, "R2"), (3, "t1"), (4, "t2"))}
    return r


# ================================================================ levels as the threshold variable
@jit
def _dem(y, d):
    n = len(y)
    if d == 0:
        return y.copy()
    m = y.mean()
    if d == 1:
        return y - m
    t = np.arange(n) - (n - 1) / 2
    return y - m - t * (np.sum(t * (y - m)) / np.sum(t * t))


@jit
def _aug(x, p, con):
    """dx, x(-1), constant and lags of dx."""
    n = len(x) - 1 - p
    Z = np.empty((n, con + p))
    d, l = np.empty(n), np.empty(n)
    for i in range(n):
        t = i + p + 1
        d[i], l[i] = x[t] - x[t - 1], x[t - 1]
        if con:
            Z[i, 0] = 1.
        for j in range(1, p + 1):
            Z[i, con + j - 1] = x[t - j] - x[t - j - 1]
    return d, l, Z


@jit
def _ks(x, p, c, delta, ng, mn, gap):
    """Wald statistics of Kapetanios and Shin on the grid of the two thresholds; the inside is a random walk."""
    d, l, Z = _aug(x, p, 0)
    n = len(d)
    s = np.sort(l)
    pb = np.mean(l <= 0)
    lo, hi = max(pb - c / n ** delta, .02), min(pb + c / n ** delta, .98)
    if hi <= lo:
        lo, hi = .25, .75
    a, b = max(int(np.ceil(lo * n)), 1), min(int(np.floor(hi * n)), n)
    F = np.full((ng, ng), np.nan)
    if b <= a or s[b - 1] <= s[a - 1]:
        return F, s[:0].copy()
    G = np.linspace(s[a - 1], s[b - 1], ng)
    K = 2 + p
    yy = d @ d
    ZZ, Zd = Z.T @ Z, Z.T @ d
    g0 = _solve(ZZ, Zd, False)[1] if p else 0.
    A = np.zeros((K, K))
    v = np.empty(K)
    A[2:, 2:] = ZZ
    v[2:] = Zd
    L, U = np.zeros((ng, 3 + p)), np.zeros((ng, 3 + p))
    for i in range(ng):
        for t in range(n):
            if l[t] <= G[i]:
                L[i, 0] += 1
                L[i, 1] += l[t] * l[t]
                L[i, 2] += l[t] * d[t]
                for j in range(p):
                    L[i, 3 + j] += l[t] * Z[t, j]
            else:
                U[i, 0] += 1
                U[i, 1] += l[t] * l[t]
                U[i, 2] += l[t] * d[t]
                for j in range(p):
                    U[i, 3 + j] += l[t] * Z[t, j]
    for i in range(ng):
        for j in range(i, ng):
            if L[i, 0] < mn or U[j, 0] < mn or G[j] - G[i] < gap:
                continue
            A[0, 0], A[1, 1], A[0, 1], A[1, 0] = L[i, 1], U[j, 1], 0., 0.
            v[0], v[1] = L[i, 2], U[j, 2]
            for h in range(p):
                A[0, 2 + h] = A[2 + h, 0] = L[i, 3 + h]
                A[1, 2 + h] = A[2 + h, 1] = U[j, 3 + h]
            g = _solve(A, v, False)[1]
            if g == g:
                F[i, j] = (g - g0) / ((yy - g) / (n - K))
    return F, G


@jit
def _ksum(F):
    m, s, n = -1., 0., 0
    for a in F.ravel():
        if a == a:
            m, s, n = max(m, a), s + a, n + 1
    if not n:
        return np.full(3, np.nan)
    e = 0.
    for a in F.ravel():
        if a == a:
            e += np.exp((a - m) / 2)
    return np.array([m, s / n, m / 2 + np.log(e / n)])            # the last one in logs


@jit
def _bbc(x, p, trim, ng):
    """Symmetric band: slopes inside, below and above; one constant inside and one outside. n (s0 / s1 - 1) for each half-width."""
    d, l, Z = _aug(x, p, 0)
    n = len(d)
    s = np.sort(np.abs(l))
    G = np.empty(ng)
    for i in range(ng):
        h = (trim + (1 - 2 * trim) * i / (ng - 1)) * (n - 1)
        a = int(h)
        G[i] = s[a] + (h - a) * (s[min(a + 1, n - 1)] - s[a])
    K = 5 + p
    X = np.zeros((n, K))
    X[:, 5:] = Z
    W = np.full(ng, np.nan)
    for i in range(ng):
        for t in range(n):
            o, u = l[t] > G[i], l[t] < -G[i]
            X[t, 0], X[t, 1], X[t, 2] = 0. if o or u else l[t], l[t] if u else 0., l[t] if o else 0.
            X[t, 3], X[t, 4] = 0. if o or u else 1., 1. if o or u else 0.
        A, v = X.T @ X, X.T @ d
        g, g0 = _solve(A, v, False)[1], _solve(A[3:, 3:].copy(), v[3:].copy(), False)[1]
        if g == g and g0 == g0:
            W[i] = (n - K) * (g - g0) / (d @ d - g)
    return W, G


@jit
def _seo(x, p, top, mn, band, ng):
    """Seo (2008): n (s0 / s1 - 1) over the thresholds in [-top, top]; band: a random walk between two thresholds."""
    d, l, Z = _aug(x, p, 1)
    n = len(d)
    K = 3 + p
    s = np.sort(l)
    a = np.searchsorted(s, -top)
    b = np.searchsorted(s, top, side="right")
    a, b = max(a, mn - 1), min(b, n - mn)
    if b - a < 2:
        return np.full((1, 1), np.nan), s[:1].copy()
    ng = min(ng, b - a)
    G = np.empty(ng)
    for i in range(ng):
        G[i] = s[a + int((b - 1 - a) * i / max(ng - 1, 1))]
    yy = d @ d
    ZZ, Zd = Z.T @ Z, Z.T @ d
    g0 = _solve(ZZ, Zd, False)[1]
    A, v = np.zeros((K, K)), np.empty(K)
    A[2:, 2:] = ZZ
    v[2:] = Zd
    r = p + 1
    L, U = np.zeros((ng, 2 + r)), np.zeros((ng, 2 + r))
    o = np.argsort(l)
    c = np.zeros(2 + r)
    w = np.zeros(2 + r)
    i = 0
    T = np.zeros(2 + r)
    for t in range(n):
        T[0] += l[t] * l[t]
        T[1] += l[t] * d[t]
        for h in range(r):
            T[2 + h] += l[t] * Z[t, h]
    for g in range(ng):
        while i < n and l[o[i]] <= G[g]:
            t = o[i]
            c[0] += l[t] * l[t]
            c[1] += l[t] * d[t]
            for h in range(r):
                c[2 + h] += l[t] * Z[t, h]
            i += 1
        L[g], U[g] = c, T - c
    F = np.full((ng, ng if band else 1), np.nan)
    for g in range(ng):
        for h in range(g if band else 0, ng if band else 1):
            j = h if band else g
            A[0, 0], A[1, 1], A[0, 1], A[1, 0] = L[g, 0], U[j, 0], 0., 0.
            v[0], v[1] = L[g, 1], U[j, 1]
            for q in range(r):
                A[0, 2 + q] = A[2 + q, 0] = L[g, 2 + q]
                A[1, 2 + q] = A[2 + q, 1] = U[j, 2 + q]
            f = _solve(A, v, False)[1]
            if f == f:
                F[g, h] = n * ((yy - g0) / (yy - f) - 1)
    return F, G


# ================================================================ integrated moving average against threshold ARMA
@jit
def _ma1(w, th):
    """Exact likelihood of w = delta + e + th e(-1): -2 log likelihood without constants, delta, variance, standardised residuals."""
    n = len(w)
    a = np.empty(n)
    c = np.empty(n)
    v = 1 + th * th
    ea, ec, ld = w[0], 1., np.log(v)
    a[0], c[0] = ea / np.sqrt(v), 1 / np.sqrt(v)
    for t in range(1, n):
        ea, ec = w[t] - th / v * ea, 1 - th / v * ec
        v = 1 + th * th - th * th / v
        a[t], c[t] = ea / np.sqrt(v), ec / np.sqrt(v)
        ld += np.log(v)
    m = np.sum(a * c) / np.sum(c * c)
    e = a - m * c
    s = np.sum(e * e) / n
    return n * np.log(s) + ld, m, s, e


@jit
def _mafit(w):
    g = np.linspace(-.98, .98, 25)
    f = np.array([_ma1(w, t)[0] for t in g])
    i = int(np.argmin(f))
    a, b = g[max(i - 1, 0)] if i else -1., g[min(i + 1, 24)] if i < 24 else 1.
    r = (np.sqrt(5) - 1) / 2
    x1, x2 = b - r * (b - a), a + r * (b - a)
    f1, f2 = _ma1(w, x1)[0], _ma1(w, x2)[0]
    for _ in range(40):
        if f1 < f2:
            b, x2, f2 = x2, x1, f1
            x1 = b - r * (b - a)
            f1 = _ma1(w, x1)[0]
        else:
            a, x1, f1 = x1, x2, f2
            x2 = a + r * (b - a)
            f2 = _ma1(w, x2)[0]
    return (a + b) / 2


@jit
def _tarma(x, pa, most):
    """Lagrange multiplier statistic of a unit root for each threshold: under it dx is a moving average of order one with a drift."""
    n = len(x)
    w = np.diff(x)
    th = _mafit(w)
    _, dr, s2, e = _ma1(w, th)
    m = n - 1
    l = x[:-1]
    s = np.sort(x)
    a, b = int(np.ceil(m * pa)) - 1, int(np.floor(m * (1 - pa))) - 1
    ng = min(b - a + 1, most)
    G = np.empty(ng)
    for i in range(ng):
        G[i] = s[a + int((b - a) * i / max(ng - 1, 1))]
    D0 = np.empty(m)
    c = 0.
    for t in range(m):
        c = 1. - th * c
        D0[t] = c
    A0 = np.sum(D0 * D0)
    F = np.empty(ng)
    for g in range(ng):
        u = z = 0.
        a11 = a12 = a22 = b1 = b2 = s1 = s3 = 0.
        for t in range(m):
            i = l[t] <= G[g]
            u = (1. if i else 0.) - th * u
            z = (l[t] if i else 0.) - th * z
            a11 += u * u
            a12 += u * z
            a22 += z * z
            b1 += u * D0[t]
            b2 += z * D0[t]
            s1 += u * e[t]
            s3 += z * e[t]
        a11, a12, a22 = a11 - b1 * b1 / A0, a12 - b1 * b2 / A0, a22 - b2 * b2 / A0
        dt = a11 * a22 - a12 * a12
        F[g] = (s1 * s1 * a22 - 2 * s1 * s3 * a12 + s3 * s3 * a11) / (dt * s2) if dt > 1e-12 * a11 * a22 else np.nan
    return F, G, th, dr, s2, e


@pjit
def _boot(test, B, n, x0, a, u, kind, blk, det, p, f1, f2, i1, i2, i3, seed):
    """Statistics of the tests on series with a unit root. 0 Kapetanios-Shin, 1 Bec and others, 2 Seo, 3 threshold ARMA (a[0]: moving average)."""
    D = np.full((B, 3), np.nan)
    for b in prange(B):
        np.random.seed(seed + b)
        if test == 3:
            v = _innov(u, n, kind, blk)
            x = np.empty(n)
            x[0] = x0[0]
            for t in range(1, n):
                x[t] = x[t - 1] + v[t] + a[0] * v[t - 1]
            D[b, 0] = np.nanmax(_tarma(x, f1, i1)[0])
            continue
        x = _levels(x0, a, _innov(u, n - len(x0), kind, blk))
        if test == 2:
            D[b, 0] = np.nanmax(_seo(x, p, f1, i1, i2, i3)[0])
            continue
        x = _dem(x, det)
        if test == 0:
            D[b] = _ksum(_ks(x, p, f1, f2, i1, i2, 0.)[0])
        else:
            D[b, 0] = np.nanmax(_bbc(x, p, f1, i1)[0])
    return D


def _null(y, p):
    """Residuals and coefficients of the differences under a unit root, without drift in what is simulated."""
    d = np.diff(y)
    d = d - d.mean()
    if not p:
        return d, np.zeros(0)
    Z = np.column_stack([d[p - j:len(d) - j] for j in range(1, p + 1)])
    f = np.linalg.lstsq(Z, d[p:], rcond=None)[0]
    e = d[p:] - Z @ f
    return e - e.mean(), f


def _pv(D, v):
    D = D[np.isfinite(D)]
    return (float((np.sum(D >= v) + 1) / (len(D) + 1)), float(np.quantile(D, .95))) if len(D) > 9 and np.isfinite(v) else (np.nan, np.nan)


def kapshin(y, p=0, det=1, c=3., delta=.5, ng=20, mn=0, B=499, inn=0, blk=0, seed=1):
    """det 0, 1, 2: as it is, mean, mean and trend."""
    y = ca(np.asarray(y, float))
    x = _dem(y, det)
    mn = mn or max(5, p + 3)
    F, G = _ks(x, p, c, delta, ng, mn, 0.)
    if not np.isfinite(F).any():
        raise ModelError("Kapetanios-Shin: no pair of thresholds leaves enough periods outside the band.")
    s = _ksum(F)
    i, j = np.unravel_index(int(np.nanargmax(F)), F.shape)
    r = dict(F=F, G=G, stat=s, r1=float(G[i]), r2=float(G[j]), x=x, cv=(KS_CV["W"][det], KS_CV["W"][det], tuple(np.log(KS_CV["E"][det]))))
    if B:
        e, f = _null(y, p)
        D = _boot(0, B, len(y), ca(np.zeros(p + 1)), levels_of(0., f), ca(e), inn, blk or 6, det, p, c, delta, ng, mn, 0, seed)
        r["draws"], r["pv"] = D, [_pv(D[:, k], s[k]) for k in range(3)]
    return r


def bbc(y, p=0, det=1, trim=.15, ng=60, B=499, inn=0, blk=0, seed=1):
    y = ca(np.asarray(y, float))
    x = _dem(y, det)
    W, G = _bbc(x, p, trim, ng)
    if not np.isfinite(W).any():
        raise ModelError("Bec, Ben Salem and Carrasco: no band leaves enough periods in every regime.")
    i = int(np.nanargmax(W))
    r = dict(W=W, G=G, stat=float(W[i]), th=float(G[i]), x=x)
    e, f = _null(y, p)
    D = _boot(1, max(B, 199), len(y), ca(np.zeros(p + 1)), levels_of(0., f), ca(e), inn, blk or 6, det, p, trim, 0., ng, 0, 0, seed)
    r["draws"], r["pv"] = D[:, 0], _pv(D[:, 0], r["stat"])
    return r


def seo(y, p=1, band=False, mn=10, ng=0, B=499, blk=0, seed=1):
    """The series less its mean; residual-based block bootstrap with the thresholds kept inside the range of the data."""
    y = np.asarray(y, float)
    x = ca(y - y.mean())
    n = len(x)
    top = float(np.abs(x).max())
    ng = ng or (30 if band else 200)
    F, G = _seo(x, p, top, mn, int(band), ng)
    if not np.isfinite(F).any():
        raise ModelError("Seo: no threshold leaves enough periods in both regimes.")
    i, j = np.unravel_index(int(np.nanargmax(F)), F.shape)
    r1, r2 = float(G[i]), float(G[j] if band else G[i])
    l, d = x[:-1], np.diff(x)
    X = np.column_stack([l * (l <= r1), l * (l > r2)])
    Z = np.column_stack([np.ones(n - 1)] + [np.r_[np.zeros(k), d[:-k]] for k in range(1, p + 1)])
    a = np.linalg.lstsq(np.column_stack([X, Z])[p:], d[p:], rcond=None)[0][:2]
    u = d - X @ a
    b = blk or max(2, round(1.3 * n ** (1 / 3)))
    m = np.convolve(u, np.ones(b) / b, "valid").mean()                   # the mean over the blocks, so that the blocks have mean zero
    D = _boot(2, max(B, 99), n, ca(x[:1]), np.ones(1), ca(u - m), 2, b, 0, p, top, 0., mn, int(band), ng, seed)
    s = float(F[i, j])
    return dict(F=F, G=G, stat=s, r1=r1, r2=r2, x=x, a=a, block=b, draws=D[:, 0], pv=_pv(D[:, 0], s))


def tarmaur(y, pa=.25, most=300, B=499, inn=1, blk=0, seed=1):
    y = ca(np.asarray(y, float))
    F, G, th, dr, s2, e = _tarma(y, pa, most)
    if not np.isfinite(F).any():
        raise ModelError("Threshold ARMA: the statistic cannot be computed for this series.")
    i = int(np.nanargmax(F))
    u = ca(np.r_[e.mean(), e] - e.mean())
    D = _boot(3, max(B, 99), len(y), ca(y[:1]), np.array([th]), u, inn, blk or 6, 0, 0, pa, 0., most, 0, 0, seed)
    return dict(F=F, G=G, stat=float(F[i]), th=float(G[i]), ma=float(th), drift=float(dr), s2=float(s2), draws=D[:, 0], pv=_pv(D[:, 0], float(F[i])))
