"""Breaks in the coefficients and in the error variance of a regression: Bai and Perron (1998, 2003), Perron, Yamamoto and Zhou (2020)."""
import itertools
import json
import math
import os
import warnings
import numpy as np
from numba import njit
from scipy import stats
from scipy.special import log_ndtr, ndtr
from .base import ModelError

CV = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "tables", "breaks.json")))
warnings.filterwarnings("ignore", message=".*is faster on contiguous.*")
LV = {1: "10%", 2: "5%", 3: "2.5%", 4: "1%"}
L2P = math.log(2 * math.pi) + 1


@njit(cache=True)
def _ssr(y, Z, h):
    """Sum of squares of every segment [i, j] of at least h periods, by recursive least squares."""
    n, q = Z.shape
    S = np.full((n, n), np.inf)
    m = max(h, q)
    for i in range(n - m + 1):
        e = i + m
        A = Z[i:e]
        G = A.T @ A
        P = np.linalg.pinv(G)
        b = P @ (A.T @ y[i:e])
        r = y[i:e] - A @ b
        s = r @ r
        S[i, e - 1] = s
        for j in range(e, n):
            x = Z[j]
            g = P @ x
            f = 1 + x @ g
            v = y[j] - x @ b
            b = b + g * v / f
            P = P - np.outer(g, g) / f
            s += v * v / f
            S[i, j] = s
    return S


@njit(cache=True)
def _dp(C, h, M):
    """Best partitions into 2..M+1 segments of at least h periods."""
    n = len(C)
    F = np.full((M + 1, n), np.inf)
    P = np.zeros((M + 1, n), np.int64)
    F[0] = C[0]
    for m in range(1, M + 1):
        for j in range((m + 1) * h - 1, n):
            v, a = np.inf, 0
            for k in range(m * h, j - h + 2):
                s = F[m - 1, k - 1] + C[k, j]
                if s < v:
                    v, a = s, k
            F[m, j], P[m, j] = v, a
    D = np.zeros((M, M), np.int64)
    for m in range(1, M + 1):
        e = n - 1
        for i in range(m, 0, -1):
            D[m - 1, i - 1] = P[i, e]
            e = P[i, e] - 1
    return F[:, n - 1], D


@njit(cache=True)
def _jh(v, w):
    """Quadratic spectral long-run variance, Andrews AR(1) bandwidth taken from w."""
    n, d = v.shape
    a, b = 0., 0.
    for i in range(d):
        r = (w[1:, i] @ w[:-1, i]) / (w[:-1, i] @ w[:-1, i])
        e = w[1:, i] - r * w[:-1, i]
        s = (e @ e) / (n - 1)
        a += 4 * r * r * s * s / (1 - r) ** 8
        b += s * s / (1 - r) ** 4
    st = 1.3221 * (a / b * n) ** .2
    J = v.T @ v
    for j in range(1, n):
        x = 1.2 * np.pi * j / max(st, 1e-10)
        k = 3 * (np.sin(x) / x - np.cos(x)) / (x * x)
        G = v[j:].T @ v[:n - j]
        J += k * (G + G.T)
    return J / (n - d)


def hac(v, w=None, prew=True, kb=0):
    w = v if w is None or kb == 0 else w
    v = w if kb == 1 else v
    v, w = np.ascontiguousarray(v), np.ascontiguousarray(w)
    if not prew:
        return _jh(v, w)
    B = np.linalg.lstsq(v[:-1], v[1:], rcond=None)[0]
    E = np.linalg.lstsq(w[:-1], w[1:], rcond=None)[0]
    J = _jh(np.ascontiguousarray(v[1:] - v[:-1] @ B), np.ascontiguousarray(w[1:] - w[:-1] @ E))
    A = np.linalg.inv(np.eye(v.shape[1]) - B.T)
    return A @ J @ A.T


def zbar(Z, b):
    n, q = Z.shape
    e = np.r_[0, b, n].astype(int)
    out = np.zeros((n, q * (len(b) + 1)))
    for i in range(len(b) + 1):
        out[e[i]:e[i + 1], i * q:(i + 1) * q] = Z[e[i]:e[i + 1]]
    return out


def ols(y, X):
    return np.linalg.lstsq(X, y, rcond=None)[0]


def dates(y, Z, X, h, M):
    """Global minimisation for 1..M breaks. Partial change: iterate between the fixed coefficients and the dates."""
    S = _ssr(y, Z, h)
    f, D = _dp(S, h, M)
    if not X.shape[1]:
        return f, D, S
    f = f.copy()
    f[0] = np.sum((y - np.column_stack([Z, X]) @ ols(y, np.column_stack([Z, X]))) ** 2)
    for m in range(1, M + 1):
        best = np.inf
        # two starting values: dates with everything changing, and with the other regressors taken out over the whole sample
        s1 = _dp(_ssr(y, np.ascontiguousarray(np.column_stack([Z, X])), h), h, m)[1][m - 1] if (m + 1) * max(h, Z.shape[1] + X.shape[1]) <= len(y) else D[m - 1]
        for b in (s1, D[m - 1]):
            last = np.inf
            for _ in range(50):
                W = np.column_stack([zbar(Z, b), X])
                c = ols(y, W)
                s = np.sum((y - W @ c) ** 2)
                if last - s < 1e-9 * last:
                    break
                last, bb = s, b
                b = _dp(_ssr(y - X @ c[-X.shape[1]:], Z, h), h, m)[1][m - 1]
            if last < best:
                best, D[m - 1, :m] = last, bb[:m]
        f[m] = best
    return f, D, S


def fit(y, Z, X, b, robust=True, prew=True, hetvar=True, full=True):
    """Coefficients and covariance for given dates. full: covariance also of the fixed coefficients."""
    n, q = Z.shape
    m, p = len(b), X.shape[1]
    W = zbar(Z, b)
    A = np.column_stack([W, X])
    c = ols(y, A)
    e = y - A @ c
    g = np.r_[0, b, n].astype(int)
    G = A if full or not p else W - X @ ols(W, X)
    Gi = np.linalg.pinv(G.T @ G)
    if robust:
        if p:
            H = n * hac(G * e[:, None], prew=prew)
        else:
            H = np.zeros((len(Gi),) * 2)
            S0 = None if hetvar else hac(Z * e[:, None], prew=prew)
            for i in range(m + 1):
                s = slice(i * q, (i + 1) * q)
                a = slice(g[i], g[i + 1])
                H[s, s] = (g[i + 1] - g[i]) * (hac(Z[a] * e[a][:, None], prew=prew) if hetvar else S0)
        V = Gi @ H @ Gi
    else:
        w = np.empty(n)
        for i in range(m + 1):
            a = slice(g[i], g[i + 1])
            w[a] = np.mean(e[a] ** 2) if hetvar else np.mean(e ** 2)
        V = Gi @ ((G * w[:, None]).T @ G) @ Gi
    return c, V, e


def rmat(m, q):
    return np.kron(np.eye(m + 1)[1:] - np.eye(m + 1)[:-1], np.eye(q))


def ftest(y, Z, X, b, robust, prew, hetvar):
    n, q = Z.shape
    m, p = len(b), X.shape[1]
    c, V, _ = fit(y, Z, X, b, robust, prew, hetvar, False)
    r = rmat(m, q)
    d = r @ c[:(m + 1) * q]
    return float((n - (m + 1) * q - p) / (n * m) * d @ np.linalg.pinv(r @ V[:(m + 1) * q, :(m + 1) * q] @ r.T) @ d)


def cv(tab, trim, sig, i, j=0, extra=""):
    t = CV[tab].get(f"{trim:g},{sig}" + extra)
    try:
        return t[i][j]
    except (TypeError, IndexError):
        return None


def _cdf(x, bet, al, b, dl, g):
    """Distribution of the argmax process of Bai (1997)."""
    if x <= 0:
        s = math.sqrt(-x)
        return -s / math.sqrt(2 * math.pi) * math.exp(x / 8) - math.exp(math.log(bet / al) - al * x + log_ndtr(-bet * s)) + (2 * bet ** 2 / al - 2 - x / 2) * ndtr(-s / 2)
    s = math.sqrt(x)
    return 1 + b / math.sqrt(2 * math.pi) * s * math.exp(-b * b * x / 8) + math.exp(math.log(b * dl / g) + g * x + log_ndtr(-dl * s)) + (2 - b * b * x / 2 - 2 * dl * dl / g) * ndtr(-b * s / 2)


def _q(eta, p1, p2, a):
    r = p1 / p2
    g = (p2 / p1 + 1) * eta / 2
    b = math.sqrt(p1 * eta / p2)
    d = math.sqrt(p2 * eta / p1) + b / 2
    lo, hi = -2000., 2000.
    for _ in range(70):
        x = (lo + hi) / 2
        if _cdf(x, (1 + 2 * r) / 2, r * (1 + r) / 2, b, d, g) > a:
            hi = x
        else:
            lo = x
    return x


def intervals(y, Z, X, b, robust=True, prew=True, het=True):
    """95 and 90% intervals of the last period of each regime (positions counted from 1)."""
    n, q = Z.shape
    c, _, e = fit(y, Z, X, b, False)
    g = np.r_[0, b, n].astype(int)
    out = []
    for i in range(1, len(b) + 1):
        d = c[i * q:(i + 1) * q] - c[(i - 1) * q:i * q]
        s1, s2 = (slice(g[i - 1], g[i]), slice(g[i], g[i + 1])) if het else (slice(None),) * 2
        Q1, Q2 = (Z[s].T @ Z[s] / len(Z[s]) for s in (s1, s2))
        if robust:
            O1, O2 = (hac(Z[s] * e[s][:, None], prew=prew) for s in (s1, s2))
            q1 = d @ Q1 @ d
            p1, p2, eta, a = d @ O1 @ d / q1, d @ O2 @ d / q1, d @ Q2 @ d / q1, q1 ** 2 / (d @ O1 @ d)
        else:
            q1 = d @ Q1 @ d
            p1, p2, eta = np.mean(e[s1] ** 2), np.mean(e[s2] ** 2), d @ Q2 @ d / q1
            a = q1 / p1
        k = [_q(eta, p1, p2, v) / a for v in (.975, .025, .95, .05)]
        r = np.clip([round(b[i - 1] - k[0]), round(b[i - 1] - k[1]) + 1, round(b[i - 1] - k[2]), round(b[i - 1] - k[3]) + 1], 1, n)
        out.append([int(v) for v in r])
    return out


def baiperron(y, Z, X, M=5, trim=.15, robust=True, prew=True, hetvar=True):
    """All tests for the number of breaks and the criteria."""
    y, Z, X = (np.ascontiguousarray(a, float) for a in (y, Z, X))
    n, q = Z.shape
    p = X.shape[1]
    h = int(trim * n)
    if q > 10:
        raise ModelError("At most ten coefficients may change.")
    if h < q + 2:
        raise ModelError(f"A regime of {h} periods is too short for {q} changing coefficients. Use a larger smallest regime or fewer regressors.")
    M = min(M, int(1 / trim) - 1, n // h - 1)
    M = max(1, next((m for m in range(M) if cv("cv1", trim, 2, q - 1, m) is None), M))   # as far as the tables go
    f, D, S = dates(y, Z, X, h, M)
    sf = [ftest(y, Z, X, D[m - 1, :m], robust, prew, hetvar) for m in range(1, M + 1)]
    cvs = {s: [cv("cv1", trim, s, q - 1, m) for m in range(M)] for s in LV}
    seq = [sf[0]]
    for l in range(1, M):                                    # l breaks against l + 1
        g = np.r_[0, D[l - 1, :l], n].astype(int)
        v = 0.
        for a, b in zip(g[:-1], g[1:]):
            if b - a >= 2 * h:
                d = dates(y[a:b], Z[a:b], X[a:b], h, 1)[1][0]
                v = max(v, ftest(y[a:b], Z[a:b], X[a:b], d, robust, prew, hetvar))
        seq.append(v)
    cq = {s: [cv("cv2", trim, s, q - 1, m) for m in range(M)] for s in LV}
    w = [cvs[2][0] / c for c in cvs[2]]
    # sequential procedure: split the segments one at a time, then refine each date
    sq = {}
    for s in LV:
        b = []
        while len(b) < M:
            g = np.r_[0, sorted(b), n].astype(int)
            best = None
            for a, e in zip(g[:-1], g[1:]):
                if e - a >= 2 * h:
                    d = int(dates(y[a:e], Z[a:e], X[a:e], h, 1)[1][0, 0])
                    F = ftest(y[a:e], Z[a:e], X[a:e], np.array([d]), robust, prew, hetvar)
                    if F > cq[s][len(b)] and (best is None or F > best[0]):
                        best = F, a + d
            if best is None:
                break
            b.append(best[1])
        b = sorted(b)
        if len(b) > 1:
            g = [0] + b + [n]
            b = [g[i - 1] + int(dates(y[g[i - 1]:g[i + 1]], Z[g[i - 1]:g[i + 1]], X[g[i - 1]:g[i + 1]], h, 1)[1][0, 0]) for i in range(1, len(b) + 1)]
        sq[s] = b
    ln = math.log(n)
    ic = []
    for m in range(M + 1):
        g = np.r_[0, D[m - 1, :m] if m else [], n].astype(int)
        c = ols(y, np.column_stack([zbar(Z, g[1:-1]), X])) if m else ols(y, np.column_stack([Z, X]))
        e = y - np.column_stack([zbar(Z, g[1:-1]) if m else Z, X]) @ c
        kt = sum((b - a) * math.log(np.mean(e[a:b] ** 2)) + q * math.log(b - a) for a, b in zip(g[:-1], g[1:])) + 2 * (m + 1) * ln
        ic.append((m, f[m], 1 - f[m] / np.sum((y - y.mean()) ** 2), math.log(f[m] / n) + ln * m * (q + 1) / n, math.log(f[m] / (n - (m + 1) * q - m - p)) + m * (q + 1) * .299 * ln ** 2.1 / n, kt))
    last = 0
    for l in range(M):                                       # by the global sequence of tests
        if seq[l] > cq[2][l]:
            last = l + 1
        else:
            break
    ud, wd = max(sf), max(a * b for a, b in zip(sf, w))
    return dict(M=M, h=h, n=n, q=q, D=D, sf=sf, cv1=cvs, seq=seq, cv2=cq, ud=ud, wd=wd, udcv={s: cv("cvdmax", trim, s, q - 1, 0) for s in LV}, wdcv={s: cv("cvdmax", trim, s, q - 1, 1) for s in LV},
                seqdates=sq, ic=ic, pick={"seq": len(sq[2]), "glob": last, "bic": min(ic, key=lambda a: a[3])[0], "lwz": min(ic, key=lambda a: a[4])[0], "kt": min(ic, key=lambda a: a[5])[0]}, ssr1=S)


# ================================================================ breaks in the coefficients and in the variance
@njit(cache=True)
def _vcost(e2, h):
    n = len(e2)
    C = np.full((n, n), np.inf)
    for i in range(n - h + 1):
        s = e2[i:i + h - 1].sum()
        for j in range(i + h - 1, n):
            s += e2[j]
            k = j - i + 1
            C[i, j] = .5 * k * np.log(max(s / k, 1e-300))
    return C


@njit(cache=True)
def _dpk(C, h):
    """Best dates when each regime has its own cost: C[k, i, j] for regime k over i..j."""
    M, n = len(C) - 1, C.shape[1]
    F, P = C[0, 0].copy(), np.zeros((M + 1, n), np.int64)
    for m in range(1, M + 1):
        G = np.full(n, np.inf)
        for j in range((m + 1) * h - 1, n):
            v, a = np.inf, 0
            for k in range(m * h, j - h + 2):
                s = F[k - 1] + C[m, k, j]
                if s < v:
                    v, a = s, k
            G[j], P[m, j] = v, a
        F = G
    b, e = np.zeros(M, np.int64), n - 1
    for i in range(M, 0, -1):
        b[i - 1] = P[i, e]
        e = P[i, e] - 1
    return b


def _w(e, bv):
    g = np.r_[0, bv, len(e)].astype(int)
    v = np.empty(len(e))
    for a, b in zip(g[:-1], g[1:]):
        v[a:b] = np.mean(e[a:b] ** 2)
    return v


def _ll(e, bv):
    v = _w(e, bv)
    return -.5 * float(np.sum(np.log(v))) - .5 * len(e) * L2P, e ** 2 / v - 1


def _gls(y, Z, X, bc, bv):
    """Feasible least squares with one variance for each variance regime, iterated."""
    A = np.column_stack([zbar(Z, bc) if len(bc) else Z, X])
    c = ols(y, A)
    for _ in range(100):
        s = 1 / np.sqrt(_w(y - A @ c, bv))
        c0, c = c, ols(y * s, A * s[:, None])
        if np.abs(c - c0).max() < 1e-7:
            break
    return c, y - A @ c


class Joint:
    """Estimates and tests with m breaks in the coefficients and n in the error variance, common or not."""

    def __init__(self, y, Z, X, trim=.15, robust=True, vrobust=True, prew=False, kb=2, h=None):
        self.y, self.Z, self.X = (np.ascontiguousarray(a, float) for a in (y, Z, X))
        self.n, self.q = self.Z.shape
        self.p = self.X.shape[1]
        self.h = h or int(trim * self.n)
        self.robust, self.vrobust, self.prew, self.kb = robust, vrobust, prew, kb
        a = self.y - self.X @ ols(self.y, self.X) if self.p else self.y
        B = self.Z - self.X @ ols(self.Z, self.X) if self.p else self.Z
        self.a, self.B = a, np.ascontiguousarray(B)
        S = _ssr(self.a, self.B, self.h)
        k = np.arange(self.n)[None] - np.arange(self.n)[:, None] + 1.
        with np.errstate(all="ignore"):
            self.C = np.where(np.isfinite(S), .5 * k * np.log(np.maximum(S, 1e-300) / np.maximum(k, 1)), np.inf)
        self.e0 = self.y - np.column_stack([self.Z, self.X]) @ ols(self.y, np.column_stack([self.Z, self.X]))
        self.cd, self.memo, self.mle = {}, {}, {}

    def cdates(self, m):
        if m not in self.cd:
            self.cd[m] = dates(self.y, self.Z, self.X, self.h, m)[1][m - 1, :m]
        return self.cd[m]

    def label(self, K, cb, vb):
        """Dates for one order of the breaks. Three starts: likelihood dating, and the separate dates of the coefficients and of the variance; then iteration as in Qu and Perron (2007)."""
        if K not in self.mle:
            self.mle[K] = _dp(self.C, self.h, K)[1][K - 1]
        st = [self.mle[K]]
        c0, v0 = self.cdates(len(cb)), self.vdates(len(vb))
        for one, two, o1, o2 in ((c0, v0, cb, vb), (v0, c0, vb, cb)):
            b = np.zeros(K, np.int64)
            b[o2] = two
            b[o1] = one
            if (np.diff(np.r_[0, b, self.n]) >= self.h).all():
                st.append(b)
        r = np.cumsum(np.r_[0, [i in cb for i in range(K)]]).astype(int)
        best = (-np.inf,)
        for b in st:
            for _ in range(11):
                c, e = _gls(self.y, self.Z, self.X, b[cb], b[vb])
                l = _ll(e, b[vb])[0]
                if l > best[0]:
                    best = l, b[cb], b[vb], e
                u = self.y - self.X @ c[len(c) - self.p:] if self.p else self.y
                nb = _dpk(np.stack([_vcost((u - self.Z @ c[a * self.q:(a + 1) * self.q]) ** 2, self.h) for a in r]), self.h)
                if (nb == b).all():
                    break
                b = nb
        return best[1:]

    def refine(self, bc, bv, e):
        v = _ll(e, bv)[0]
        u = sorted(set(bc.tolist()) | set(bv.tolist()))
        ic, iv = [u.index(a) for a in bc], [u.index(a) for a in bv]
        st = max(1, self.n // 150)
        for step in ((st, 1) if st > 1 else (1,)):
            for _ in range(5):
                v0 = v
                for k in range(len(u)):
                    lo = (u[k - 1] if k else 0) + self.h
                    hi = (u[k + 1] if k + 1 < len(u) else self.n) - self.h
                    for a in range(lo, hi + 1, st) if step > 1 or st == 1 else range(max(lo, u[k] - st), min(hi, u[k] + st) + 1):
                        w = np.array(u)
                        w[k] = a
                        r = _gls(self.y, self.Z, self.X, w[ic], w[iv])[1]
                        l = _ll(r, w[iv])[0]
                        if l > v + 1e-9:
                            v, e, z = l, r, a
                            u[k] = z
                if v <= v0 + 1e-9:
                    break
        w = np.array(u)
        return w[ic], w[iv], e

    def vdates(self, n):
        return _dp(_vcost(self.e0 ** 2, self.h), self.h, n)[1][n - 1]

    def labels(self, m, n):
        if (m, n) not in self.memo:
            out = []
            for K in range(max(m, n), m + n + 1):
                if (K + 1) * self.h > self.n:
                    continue
                for c in itertools.combinations(range(K), m):
                    for v in itertools.combinations(range(K), n):
                        if len(set(c) | set(v)) == K:
                            out.append(self.label(K, list(c), list(v)))
            if out:                                          # the best order is refined by moving one date at a time over the sample
                i = int(np.argmax([_ll(o[2], o[1])[0] for o in out]))
                out[i] = self.refine(*out[i])
            self.memo[m, n] = out
        return self.memo[m, n]

    def phi(self, t0, t1):
        return float(t0 @ t0 / (len(t0) - 1)) if not self.vrobust else float(hac(t0[:, None], t1[:, None], self.prew, self.kb)[0, 0])

    def wald(self, bc, s, scaled):
        """Robust Wald form of the test for breaks in the coefficients. s: inverse standard deviations."""
        Z, X, y, q, m, n = self.Z, self.X, self.y, self.q, len(bc), self.n
        s = s[:, None]
        zb = zbar(Z, bc)
        ys = y * s[:, 0]
        r0, r1 = np.column_stack([Z, X]), np.column_stack([zb, X])
        c0, c1 = ols(ys, r0 * s), ols(ys, r1 * s)
        u = s[:, 0] if scaled else 1.
        e0, e1 = (y - r0 @ c0) * u, (y - r1 @ c1) * u
        if self.p:
            xs = X * s
            g = zb * s - xs @ ols(zb * s, xs)
            H = hac(g * e0[:, None], g * e1[:, None], self.prew, self.kb)
            G = np.linalg.pinv(g.T @ g)
        else:
            w = Z * s if scaled else Z
            k = np.diff(np.r_[0, bc, n]) / n
            H = np.kron(np.diag(k), hac(w * e0[:, None], w * e1[:, None], self.prew, self.kb))
            g = zb * s if scaled else zb
            G = np.linalg.pinv(g.T @ g)
        V = n * G @ H @ G
        r = rmat(m, q)
        d = r @ c1[:(m + 1) * q]
        return float((n - (m + 1) * q - self.p) / n * d @ np.linalg.pinv(r @ V @ r.T) @ d)

    def coef(self, m, n):
        """m breaks in the coefficients against none, with n breaks in the variance."""
        if not n:
            b = self.cdates(m)
            if self.robust:
                return self.wald(b, np.ones(self.n), False) / m, b, None
            e = self.y - np.column_stack([zbar(self.Z, b), self.X]) @ ols(self.y, np.column_stack([zbar(self.Z, b), self.X]))
            return self.n * math.log(np.sum(self.e0 ** 2) / np.sum(e ** 2)) / m, b, None
        bv = _dp(_vcost(self.e0 ** 2, self.h), self.h, n)[1][n - 1]
        l0 = _ll(_gls(self.y, self.Z, self.X, np.zeros(0, int), bv)[1], bv)[0]
        s, bc, bv, e = max(((2 * (_ll(e, v)[0] - l0), c, v, e) for c, v, e in self.labels(m, n)), key=lambda a: a[0])
        if self.robust:
            s = self.wald(bc, 1 / np.sqrt(_w(e, bv)), False)
        return s / m, bc, bv

    def var(self, n, m):
        """n breaks in the variance against none, with m breaks in the coefficients."""
        if not m:
            bv = _dp(_vcost(self.e0 ** 2, self.h), self.h, n)[1][n - 1]
            l0, t0 = _ll(self.e0, [])
            l1, t1 = _ll(_gls(self.y, self.Z, self.X, np.zeros(0, int), bv)[1], bv)
            return 4 / self.phi(t0, t1) * (l1 - l0) / n, None, bv
        A = np.column_stack([zbar(self.Z, self.cdates(m)), self.X])
        l0, t0 = _ll(self.y - A @ ols(self.y, A), [])
        best = (-np.inf, None, None)
        for c, v, e in self.labels(m, n):
            l1, t1 = _ll(e, v)
            s = 4 / self.phi(t0, t1) * (l1 - l0)
            if s > best[0]:
                best = s, c, v
        return best[0] / n, best[1], best[2]

    def both(self, m, n):
        """No break at all against m breaks in the coefficients and n in the variance."""
        l0, t0 = _ll(self.e0, [])
        best = (-np.inf,)
        for c, v, e in self.labels(m, n):
            l1, t1 = _ll(e, v)
            A = np.column_stack([zbar(self.Z, c), self.X])
            r = self.y - A @ ols(self.y, A)
            a, b = _ll(r, [])[0], _ll(r, v)[0]
            ph = self.phi(t0, t1)
            s = 2 * (l1 - l0) - (ph - 2) / ph * 2 * (b - a)
            if s > best[0]:
                best = s, c, v, e, 4 / ph * (b - a)
        s, c, v, e, sv = best
        if self.robust:
            s = self.wald(c, 1 / np.sqrt(_w(e, v)), True) + sv
        return s / (m + n), c, v

    def best(self, m, n):
        """Dates of the largest likelihood."""
        if not n:
            return (self.cdates(m) if m else np.zeros(0, int)), np.zeros(0, int)
        if not m:
            return np.zeros(0, int), self.var(n, 0)[2]
        c, v, _ = max(self.labels(m, n), key=lambda a: _ll(a[2], a[1])[0])
        return c, v

    def ic(self, m, n):
        """Criterion for the numbers of breaks: likelihood with a BIC penalty, dates counted as parameters."""
        bc, bv = self.best(m, n)
        l = _ll(_gls(self.y, self.Z, self.X, bc, bv)[1], bv)[0]
        k = (m + 1) * self.q + self.p + n + 1 + len(set(bc) | set(bv))
        return -2 * l + k * math.log(self.n), l


def joint(y, Z, X, M=2, N=2, trim=.15, robust=True, vrobust=True, prew=False, cb=None):
    J = Joint(y, Z, X, trim, robust, vrobust, prew)
    if J.h < J.q + 2:
        raise ModelError("The smallest regime is too short for the number of changing coefficients.")
    M = min(M, J.n // J.h - 1)
    N = min(N, J.n // J.h - 1)
    out = dict(both={}, coef={}, var={}, ic={}, J=J, M=M, N=N)
    k, tot = 0, 3 * (M + 1) * (N + 1)
    for m in range(M + 1):
        for n in range(N + 1):
            for nm, ok, f in (("both", m and n, lambda: J.both(m, n)), ("coef", m, lambda: J.coef(m, n)), ("var", n, lambda: J.var(n, m))):
                k += 1
                if ok and (m == 0 or n == 0 or J.labels(m, n)):
                    out[nm][m, n] = f()
                if cb:
                    cb(k / tot)
            if m == 0 or n == 0 or J.labels(m, n):
                out["ic"][m, n] = J.ic(m, n)
    out["ud"] = max((v[0] for v in out["both"].values()), default=np.nan)
    out["udcv"] = {s: cv("cvdmax4", trim, s, J.q - 1, 0, f",{M},{N}") for s in LV}
    out["cv4"] = {s: CV["cv4"].get(f"{trim:g},{s},{J.q}") for s in LV}
    out["pick"] = min(out["ic"], key=lambda a: out["ic"][a][0])
    return out
