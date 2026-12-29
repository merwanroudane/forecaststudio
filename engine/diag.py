"""Diagnostic tests of a regression with lags: bootstrap p-values, joint tests, more classical tests, influence, collinearity.

Bootstrap samples rebuild the dependent variable step by step, so its own lags always agree with it (MacKinnon 2007)."""
import itertools
import math
import warnings
import numpy as np
from numba import njit, prange
from numba.core.errors import NumbaPerformanceWarning
from scipy import optimize, stats
from .ardl import _inv
from .base import ModelError
from .lsq import LS, _row, auxr2, rss

warnings.simplefilter("ignore", NumbaPerformanceWarning)

DGP = {"auto": "Suited to each test", "wild": "Wild, recursive", "residual": "Residuals drawn at random, recursive", "fixed": "Wild, regressors fixed", "sieve": "Autoregressive sieve", "block": "Moving blocks",
       "stationary": "Stationary (random blocks)", "blockwild": "Wild by blocks", "normal": "Normal errors"}
CODE = {k: i for i, k in enumerate(("residual", "wild", "fixed", "sieve", "block", "stationary", "blockwild", "normal"), 1)}
WT = {"rad": "Rademacher (±1)", "mam": "Mammen", "nor": "Normal"}
FTR = {"hc3": "Divided by 1 − leverage (HC3)", "hc2": "Divided by √(1 − leverage) (HC2)", "hc1": "Degrees of freedom (HC1)", "none": "None"}
SUIT = {"Serial correlation": "wild", "Stability": "wild", "Functional form": "wild", "Heteroskedasticity": "residual", "Normality": "normal", "Joint": "normal"}   # errors that satisfy the null
MAXN = 1200                                                 # the marked processes need n² steps


# ================================================================ small tools
@njit(cache=True)
def _gs(X, tol=1e-7):
    """Orthonormal basis of the columns of X, in order; columns that are combinations of earlier ones are left out."""
    n, k = X.shape
    Q = np.empty((n, k))
    r = 0
    for j in range(k):
        v = X[:, j].copy()
        s0 = np.sqrt(v @ v)
        if s0 == 0:
            continue
        for _ in range(2):
            for i in range(r):
                a = 0.
                for t in range(n):
                    a += Q[t, i] * v[t]
                for t in range(n):
                    v[t] -= a * Q[t, i]
        s = np.sqrt(v @ v)
        if s > tol * s0:
            Q[:, r] = v / s
            r += 1
    return Q[:, :r].copy()


@njit(cache=True)
def _res(Q, y):
    e = y.copy()
    for j in range(Q.shape[1]):
        a = 0.
        for t in range(len(y)):
            a += Q[t, j] * y[t]
        for t in range(len(y)):
            e[t] -= a * Q[t, j]
    return e


@njit(cache=True)
def _ess(G, g):
    """Explained sum of squares around the mean; the first column of G is the constant."""
    s = 0.
    for j in range(1, G.shape[1]):
        a = 0.
        for t in range(len(g)):
            a += G[t, j] * g[t]
        s += a * a
    return s


@njit(cache=True)
def _lagm(u, L):
    n = len(u)
    E = np.zeros((n, L))
    for q in range(1, L + 1):
        E[q:, q - 1] = u[:n - q]
    return E


@njit(cache=True)
def _quad(A, b):
    P, ok = _inv(A)
    return b @ (P @ b) if ok else np.nan


@njit(cache=True)
def _white(Z, cross):
    n, k = Z.shape
    m = 1 + 2 * k + (k * (k - 1) // 2 if cross else 0)
    C = np.ones((n, m))
    c = 1
    for i in range(k):
        s = np.abs(Z[:, i]).max()
        s = s if s > 0 else 1.
        C[:, c], C[:, c + 1] = Z[:, i] / s, (Z[:, i] / s) ** 2
        c += 2
    if cross:
        for i in range(k):
            for j in range(i):
                C[:, c] = Z[:, i] * Z[:, j]
                c += 1
    return _gs(C)


@njit(cache=True)
def _ncdf(x):
    return .5 * math.erfc(-x / 1.4142135623730951)


# ================================================================ statistics
@njit(cache=True)
def _all(d, Z, yc, lags, archq, trim, rp, nl, cross, mark, H):
    """Every statistic of one regression, in the order of `names`; then the autocorrelations up to H."""
    n, K = Z.shape
    nL = len(lags)
    out = np.full(4 * nL + 33 + H, np.nan)
    Q = _gs(Z)
    r = Q.shape[1]
    u = _res(Q, d)
    fit = d - u
    uu = u @ u
    s2 = uu / n
    one = np.ones((n, 1))
    # ------------------------------------------------ serial correlation
    W1 = np.empty((n, len(yc)))
    for j in range(len(yc)):
        W1[:, j] = Z[:, yc[j]]
    Q1 = _gs(W1) if len(yc) else np.zeros((n, 0))
    for a in range(nL):
        L = lags[a]
        E = _lagm(u, L)
        ME, M1 = np.empty((n, L)), np.empty((n, L))
        for j in range(L):
            ME[:, j], M1[:, j] = _res(Q, E[:, j]), _res(Q1, E[:, j])
        g = E.T @ u
        out[4 * a] = _quad(ME.T @ ME, g) / s2                       # n R² of the auxiliary regression
        out[4 * a + 1] = _quad((ME.T * (u * u)) @ ME, g)
        out[4 * a + 2] = _quad((M1.T * (u * u)) @ M1, g)
        q = 0.
        uc = u - u.mean()
        for j in range(1, L + 1):
            q += (uc[j:] @ uc[:n - j]) ** 2 / (n - j)
        out[4 * a + 3] = n * (n + 2) * q / (uc @ uc) ** 2
    c = 4 * nL
    out[c] = np.sum((u[1:] - u[:-1]) ** 2) / uu
    out[c + 1] = (u[1:] @ u[:-1]) / (u[:-1] @ u[:-1])
    c += 2
    # ------------------------------------------------ changing variance
    G = _gs(np.hstack((one, Z)))
    u2 = u * u
    tss = np.sum((u2 - s2) ** 2)
    ess = _ess(G, u2)
    BP = .5 * ess / s2 ** 2
    out[c], out[c + 1] = BP, n * ess / tss
    W = _white(Z, cross)
    if W.shape[1] < n - 5:
        out[c + 2] = n * _ess(W, u2) / tss
    au = np.abs(u)
    e1 = _ess(G, au)
    m = G.shape[1]
    out[c + 3] = (e1 / (m - 1)) / ((np.sum((au - au.mean()) ** 2) - e1) / (n - m))
    A = np.ones((n - archq, archq + 1))
    for j in range(1, archq + 1):
        A[:, j] = u2[archq - j:n - j]
    yy = u2[archq:]
    out[c + 4] = len(yy) * _ess(_gs(A), yy) / np.sum((yy - yy.mean()) ** 2)
    t = np.arange(1., n + 1)
    out[c + 5] = np.sum(2 * (1 - np.cos(np.pi * t / (n + 1))) * u2) / uu
    out[c + 6] = np.sqrt(6 * n / (n * n - 1.)) * (np.sum(t * u2) / uu - (n + 1) / 2)
    out[c + 7] = np.sum(u2[:n // 2]) / uu
    T1 = int(3 * n / 8)
    if T1 > K + 3:
        a, b = _gs(Z[:T1].copy()), _gs(Z[n - T1:].copy())
        ea, eb = _res(a, d[:T1].copy()), _res(b, d[n - T1:].copy())
        out[c + 8] = (eb @ eb / (T1 - b.shape[1])) / (ea @ ea / (T1 - a.shape[1]))
    v = np.empty(4)
    acc = n * np.log(s2)
    for i in range(4):
        w = u2[i * n // 4:(i + 1) * n // 4]
        v[i] = w.mean()
        acc -= len(w) * np.log(v[i])
    out[c + 9], out[c + 10], out[c + 11] = acc, v.max() / v.sum(), v.max() / v.min()
    c += 12
    # ------------------------------------------------ normality
    uc = u - u.mean()
    m2, m3, m4 = np.mean(uc ** 2), np.mean(uc ** 3), np.mean(uc ** 4)
    JB = n * (m3 ** 2 / m2 ** 3 / 6 + (m4 / m2 ** 2 - 3) ** 2 / 24)
    out[c] = JB
    G3, G4 = m2 ** 3, m2 ** 4
    for j in range(1, n):
        g_ = (uc[j:] @ uc[:n - j]) / n
        G3 += 2 * g_ ** 3
        G4 += 2 * g_ ** 4
    if G3 > 0 and G4 > 0:
        out[c + 1] = n * m3 ** 2 / (6 * G3) + n * (m4 - 3 * m2 ** 2) ** 2 / (24 * G4)
    z = np.sort(uc / np.sqrt(m2))
    F = np.empty(n)
    for i in range(n):
        F[i] = min(max(_ncdf(z[i]), 1e-12), 1 - 1e-12)
    s = 0.
    k_ = 0.
    for i in range(n):
        s += (2 * i + 1) * (np.log(F[i]) + np.log(1 - F[n - 1 - i]))
        k_ = max(k_, (i + 1) / n - F[i], F[i] - i / n)
    out[c + 2], out[c + 3] = -n - s / n, k_
    c += 4
    # ------------------------------------------------ stability, in the orthonormal coordinates
    a = r
    P, ok = np.zeros((r, r)), 0
    while a < n - 3:
        P, ok = _inv(Q[:a].T @ Q[:a])
        if ok:
            break
        a += 1
    if ok:
        b = P @ (Q[:a].T @ d[:a])
        w = np.empty(n - a)
        for i in range(a, n):
            x = Q[i]
            g = P @ x
            f = max(1 + x @ g, 1.)
            h = d[i] - x @ b
            w[i - a] = h / np.sqrt(f)
            b = b + g * h / f
            for p in range(r):
                for q_ in range(r):
                    P[p, q_] -= g[p] * g[q_] / f
        m = n - a
        sg = np.sqrt(np.sum((w - w.mean()) ** 2) / (m - 1))
        cs, sq, tot, x1, x2 = 0., 0., w @ w, 0., 0.
        for i in range(m):
            cs += w[i]
            sq += w[i] ** 2
            x1 = max(x1, abs(cs) / sg / (np.sqrt(m) + 2 * (i + 1) / np.sqrt(m)))
            x2 = max(x2, abs(sq / tot - (i + 1) / m))
        out[c], out[c + 1] = x1, x2
    lo, hi = max(int(np.floor(trim * n)), r + 1), min(n - int(np.floor(trim * n)), n - r - 1)
    if lo < hi:
        S1, g1, q1 = Q[:lo - 1].T @ Q[:lo - 1], Q[:lo - 1].T @ d[:lo - 1], d[:lo - 1] @ d[:lo - 1]
        g, qt = Q.T @ d, d @ d
        best, ave, ex, cnt = -1., 0., 0., 0
        for b_ in range(lo, hi + 1):
            x = Q[b_ - 1]
            for p in range(r):
                g1[p] += x[p] * d[b_ - 1]
                for q_ in range(r):
                    S1[p, q_] += x[p] * x[q_]
            q1 += d[b_ - 1] ** 2
            s1, s2_ = _quad(S1, g1), _quad(np.eye(r) - S1, g - g1)
            if np.isnan(s1) or np.isnan(s2_):
                continue
            ssr = qt - s1 - s2_
            f = (uu - ssr) / r / (ssr / (n - 2 * r))
            best = max(best, f)
            ave += f
            ex += np.exp(min(.5 * r * f, 650.))
            cnt += 1
        if cnt:
            out[c + 2], out[c + 3], out[c + 4] = best, ave / cnt, np.log(ex / cnt)
    c += 5
    # ------------------------------------------------ functional form
    fs = fit / np.sqrt(np.mean((fit - fit.mean()) ** 2))
    P2 = np.empty((n, r + rp - 1))
    P2[:, :r] = Q
    for j in range(2, rp + 1):
        P2[:, r + j - 2] = fs ** j
    q2 = _gs(P2)
    e2 = _res(q2, d)
    k2 = q2.shape[1] - r
    if k2 > 0:
        out[c] = ((uu - e2 @ e2) / k2) / (e2 @ e2 / (n - r - k2))
    if mark:
        acc, mx = 0., 0.
        for l in range(n):
            s = 0.
            for i in range(n):
                ok_ = True
                for j in range(K):
                    if Z[i, j] > Z[l, j]:
                        ok_ = False
                        break
                if ok_:
                    s += u[i]
            acc += s * s
            mx = max(mx, abs(s))
        out[c + 1], out[c + 2] = acc / n ** 2, mx / np.sqrt(n)
    c += 3
    # ------------------------------------------------ joint: normal, constant variance, independent
    I = 0.
    for j in range(1, nl + 1):
        I += (u[j:] @ u[:n - j] / uu) ** 2
    I *= n
    out[c], out[c + 1], out[c + 2], out[c + 3], out[c + 4], out[c + 5], out[c + 6] = JB + BP + I, JB, BP, I, JB + BP, JB + I, BP + I
    c += 7
    for j in range(1, H + 1):
        out[c + j - 1] = u[j:] @ u[:n - j] / uu
    return out, u


@njit(cache=True)
def _wts(n, w):
    v = np.empty(n)
    s5 = np.sqrt(5.)
    for i in range(n):
        if w == 0:
            v[i] = 1. if np.random.random() < .5 else -1.
        elif w == 1:
            v[i] = -(s5 - 1) / 2 if np.random.random() < (s5 + 1) / (2 * s5) else (s5 + 1) / 2
        else:
            v[i] = np.random.standard_normal()
    return v


@njit(cache=True)
def _draw(dgp, u, h, k, w, ft, blk, phi, eres):
    n = len(u)
    out = np.empty(n)
    if dgp in (2, 3):
        f = u.copy()
        if ft == 1:
            f = f * np.sqrt(n / (n - k))
        elif ft == 2:
            f = f / np.sqrt(1 - h)
        elif ft == 3:
            f = f / (1 - h)
        return f * _wts(n, w)
    if dgp == 8:
        return np.random.standard_normal(n) * np.sqrt(u @ u / n)
    if dgp == 4:
        p, m = len(phi), len(eres)
        z = np.zeros(n + 100)
        for t in range(n + 100):
            v = eres[np.random.randint(m)]
            for j in range(min(p, t)):
                v += phi[j] * z[t - 1 - j]
            z[t] = v
        return z[100:].copy()
    if dgp == 7:
        x = u - u.mean()
        m = int(np.ceil(n / blk))
        v = _wts(m, w)
        for t in range(n):
            out[t] = v[int(t // blk)] * x[t]
        return out
    e = u / np.sqrt(1 - h) if dgp == 1 and ft >= 2 else u * np.sqrt(n / (n - k))
    e = e - e.mean()
    if dgp == 1:
        for t in range(n):
            out[t] = e[np.random.randint(n)]
        return out
    i = 0
    for t in range(n):
        if dgp == 5:
            if t % int(blk) == 0:
                i = np.random.randint(n - int(blk) + 1)
        elif t == 0 or np.random.random() < 1 / blk:
            i = np.random.randint(n)
        out[t] = e[i % n]
        i += 1
    return out


@njit(cache=True)
def _path(Z, b, us, y0, yc, yk, yl, dep):
    """New sample. y0: values before it, last one is the period before the first equation. yk: 0 a lagged level, 1 a lagged change."""
    n, s = len(us), len(y0)
    Zs, d, Y = Z.copy(), np.empty(n), np.empty(s + n)
    Y[:s] = y0
    for t in range(n):
        for j in range(len(yc)):
            a = s + t - yl[j]
            Zs[t, yc[j]] = Y[a] if yk[j] == 0 else Y[a] - Y[a - 1]
        d[t] = Zs[t] @ b + us[t]
        Y[s + t] = Y[s + t - 1] + d[t] if dep else d[t]
    return Zs, d


@njit(cache=True)
def _coef(d, Z):
    s = np.empty(Z.shape[1])
    for j in range(Z.shape[1]):
        s[j] = np.sqrt(Z[:, j] @ Z[:, j])
        if s[j] == 0:
            s[j] = 1.
    X = Z / s
    P, ok = _inv(X.T @ X)
    if not ok:
        P = np.linalg.pinv(X.T @ X)
    b = P @ (X.T @ d)
    b = b + P @ (X.T @ (d - X @ b))
    h = np.empty(len(d))
    for t in range(len(d)):
        h[t] = min(max(X[t] @ (P @ X[t]), 0.), .999999)
    return b / s, d - X @ b, h


@njit(parallel=True, cache=True)
def _loop(R, seed, d, Z, y0, yc, yk, yl, dep, dgp, w, ft, blk, phi, eres, double, lags, archq, trim, rp, nl, cross, mark, H):
    b, u, h = _coef(d, Z)
    K = Z.shape[1]
    m = 4 * len(lags) + 33 + H
    A, B = np.full((R, m), np.nan), np.full((R if double else 1, m), np.nan)
    for r in prange(R):
        np.random.seed(seed + r)
        us = _draw(dgp, u, h, K, w, ft, blk, phi, eres)
        if dgp == 3:
            Zs, ds = Z, Z @ b + us
        else:
            Zs, ds = _path(Z, b, us, y0, yc, yk, yl, dep)
        if not np.all(np.isfinite(ds)) or np.abs(ds).max() > 1e12:
            continue
        A[r] = _all(ds, Zs, yc, lags, archq, trim, rp, nl, cross, mark, H)[0]
        if double:
            b2, u2, h2 = _coef(ds, Zs)
            us2 = _draw(dgp, u2, h2, K, w, ft, blk, phi, eres)
            if dgp == 3:
                Z2, d2 = Zs, Zs @ b2 + us2
            else:
                Z2, d2 = _path(Zs, b2, us2, y0, yc, yk, yl, dep)
            if np.all(np.isfinite(d2)) and np.abs(d2).max() < 1e12:
                B[r] = _all(d2, Z2, yc, lags, archq, trim, rp, nl, cross, mark, H)[0]
    return A, B


def names(lags, archq, rp, nl, K, cross):
    """(group, name, null hypothesis, tail, distribution for large samples, its degrees of freedom)."""
    s, v, z, f, k = "no serial correlation", "constant variance", "normal errors", "the functional form is right", "constant coefficients"
    N = []
    lg = lambda L: f"{L} lag{'s' * (L > 1)}"
    for L in lags:
        N += [("Serial correlation", f"Breusch-Godfrey, {lg(L)}", s, 1, "chi2", L), ("Serial correlation", f"Breusch-Godfrey, robust to changing variance, {lg(L)}", s, 1, "chi2", L),
              ("Serial correlation", f"Breusch-Godfrey, modified robust (Godfrey and Tremayne 2005), {lg(L)}", s, 1, "chi2", L), ("Serial correlation", f"Ljung-Box, {lg(L)}", s, 1, "chi2", L)]
    N += [("Serial correlation", "Durbin-Watson", s, 4, None, 0), ("Serial correlation", "First autocorrelation", s, 3, None, 0)]
    N += [("Heteroskedasticity", "Breusch-Pagan", v, 1, "chi2", K), ("Heteroskedasticity", "Koenker", v, 1, "chi2", K), ("Heteroskedasticity", "White" + ("" if cross else ", without cross terms"), v, 1, None, 0),
          ("Heteroskedasticity", "Glejser", v, 1, None, 0), ("Heteroskedasticity", f"ARCH, {lg(archq)}", "no ARCH effects", 1, "chi2", archq), ("Heteroskedasticity", "Szroeter, trigonometric weights", v, 1, None, 0),
          ("Heteroskedasticity", "Szroeter, ranks in time", v, 1, "norm", 0), ("Heteroskedasticity", "Harrison-McCabe", v, 2, None, 0), ("Heteroskedasticity", "Goldfeld-Quandt", v, 1, None, 0),
          ("Heteroskedasticity", "Bartlett, four parts of the sample", v, 1, "chi2", 3), ("Heteroskedasticity", "Cochran, four parts", v, 1, None, 0), ("Heteroskedasticity", "Hartley, four parts", v, 1, None, 0)]
    N += [("Normality", "Jarque-Bera", z, 1, "chi2", 2), ("Normality", "Lobato-Velasco", z, 1, "chi2", 2), ("Normality", "Anderson-Darling", z, 1, None, 0), ("Normality", "Kolmogorov-Smirnov, estimated mean and variance", z, 1, None, 0)]
    N += [("Stability", "CUSUM", k, 1, None, 0), ("Stability", "CUSUM of squares", k, 1, None, 0), ("Stability", "Largest Chow F", k, 1, None, 0), ("Stability", "Average Chow F", k, 1, None, 0), ("Stability", "Exponential Chow statistic", k, 1, None, 0)]
    N += [("Functional form", f"RESET, powers up to {rp}", f, 1, None, 0), ("Functional form", "Marked process, Cramér-von Mises", f, 1, None, 0), ("Functional form", "Marked process, Kolmogorov-Smirnov", f, 1, None, 0)]
    N += [("Joint", a, b, 1, "chi2", q) for a, b, q in (("Normal, constant variance and independent (Jarque and Bera 1980)", "all three", 2 + K + nl), ("Part: normality", z, 2), ("Part: constant variance", v, K), ("Part: independence", s, nl),
                                                       ("Normal and constant variance", "both", 2 + K), ("Normal and independent", "both", 2 + nl), ("Constant variance and independent", "both", K + nl))]
    return N


def blocklen(x, top=100):
    """Block length for a first-order autoregression, 1.147 α^(1/3) with α from the first autocorrelation."""
    x = x - x.mean()
    n = len(x)
    r = np.clip(x[1:] @ x[:-1] / (x[:-1] @ x[:-1]), -.97, .97)
    return int(np.clip(round(1.147 * (4 * n * r ** 2 / (1 - r * r) ** 2) ** (1 / 3)), 1, min(top, n // 4)))


def sieve(u, top=12):
    u = u - u.mean()
    n, best = len(u), None
    for p in range(min(top, int(10 * np.log10(n)), n // 4) + 1):
        X = np.column_stack([u[p - j:n - j] for j in range(1, p + 1)]) if p else np.zeros((n, 0))
        b = np.linalg.lstsq(X, u[p:], rcond=None)[0] if p else np.zeros(0)
        e = u[p:] - X @ b
        a = np.log(e @ e / (n - p)) + 2 * p / (n - p)
        if best is None or a < best[0]:
            best = a, b, e - e.mean()
    return best[1], best[2]


def eq(M):
    """What the bootstrap needs from an ARDL model in error correction form."""
    k, fr = M.p - 1, getattr(M.ls, "free", None)
    c = list(zip([0] + list(M.ldy), [0] + [1] * k, [1] + list(range(1, k + 1))))
    if fr is not None:                                      # restricted model: only the free coefficients
        c = [(fr.index(a), b, d) for a, b, d in c if a in fr]
    return dict(d=M.d, Z=M.res.Z, y0=M.y[:M.start], yc=[a[0] for a in c], yk=[a[1] for a in c], yl=[a[2] for a in c], dep=True)


def plain(m, y0=(), own=None):
    """The same for any least-squares regression. y0: values of the dependent variable before the sample; own: column -> lag, for its own lags."""
    own = own or {}
    return dict(d=m.y, Z=m.Z, y0=np.asarray(y0, float), yc=np.array(list(own), np.int64), yk=np.zeros(len(own), np.int64), yl=np.array(list(own.values()), np.int64), dep=False)


def bootdiag(E, dgp="auto", B=499, cb=None, **kw):
    """Bootstrap diagnostics. With dgp="auto" every family of tests gets errors that satisfy its own null hypothesis."""
    if dgp != "auto":
        r = _battery(E, B=B, dgp=dgp, cb=cb, **kw)
        r["dgp"] = [dgp] * len(r["names"])
        return r
    runs = {k: _battery(E, B=B, dgp=k, cb=cb and (lambda f, i=i: cb((i + f) / 3)), **kw) for i, k in enumerate(("wild", "residual", "normal"))}
    r = runs["wild"]
    use = ["residual" if x[1] in ("CUSUM of squares", "Part: constant variance", "Part: independence", "Constant variance and independent") else SUIT[x[0]] for x in r["names"]]
    m = max(x["B"] for x in runs.values())
    dr = np.full((m, len(use)), np.nan)
    for j, k in enumerate(use):
        dr[:runs[k]["B"], j] = runs[k]["draws"][:, j]
        for a in ("p", "pf"):
            if a in r:
                r[a][j] = runs[k][a][j]
        r["cv"][j] = runs[k]["cv"][j]
    return {**r, "draws": dr, "dgp": use, "B": m}


def _battery(E, B=499, dgp="wild", weight="rad", ft="hc3", block=0, lags=(1, 2, 4), arch=2, trim=.15, reset=4, nhi=1, seed=1, double=False, cont=False, pre=False, alpha=.05, top=6399, cb=None):
    """E: from eq(), or a dictionary with the same entries. Returns names, statistics, p-values, critical values and draws."""
    d, Z = np.ascontiguousarray(E["d"], float), np.ascontiguousarray(E["Z"], float)
    n, K = Z.shape
    lags = np.array(sorted({int(a) for a in lags if 1 <= a < n // 4}) or [1], np.int64)
    yc, yk, yl = (np.asarray(E[k], np.int64) for k in ("yc", "yk", "yl"))
    if dgp != "fixed" and len(E["y0"]) < (yl + yk).max(initial=0):
        raise ModelError("The bootstrap needs the periods before the sample.")
    v = np.ptp(Z, 0) > 0
    q = int(v.sum())
    cross = q * (q + 3) // 2 < n // 3
    H = min(24, n // 4)
    b, u, h = _coef(d, Z)
    phi, er = sieve(u) if dgp == "sieve" else (np.zeros(0), np.zeros(1))
    bl = float(block or (max(blocklen(u), blocklen(u ** 2), round(n ** (1 / 3))) if dgp in ("block", "stationary", "blockwild") else 1))
    a = (lags, int(arch), float(trim), int(reset), int(nhi), cross, n <= MAXN, H)
    N = names([int(x) for x in lags], arch, reset, nhi, q, cross)
    S = _all(d, Z, yc, *a)[0]
    y0 = np.ascontiguousarray(E["y0"], float) if len(E["y0"]) else np.zeros(1)
    fn = lambda R, s: _loop(R, s, d, Z, y0, yc, yk, yl, bool(E["dep"]), CODE[dgp], list(WT).index(weight), {"none": 0, "hc1": 1, "hc2": 2, "hc3": 3}[ft], bl, phi, er, double, *a)
    A, A2, done = [], [], 0
    s0, m, rng = int(seed) * 1000003 % (2 ** 31 - 10 ** 6), len(N), np.random.default_rng(seed)
    tail = np.array([x[3] for x in N])

    def pv(D, s, c=False):
        k = np.isfinite(D).sum(0)
        up, lw, sy = (np.where(np.isnan(D), False, D >= s).sum(0), np.where(np.isnan(D), False, D <= s).sum(0), np.where(np.isnan(D), False, abs(D) >= abs(s)).sum(0))
        x = np.where(tail == 1, up, np.where(tail == 2, lw, sy))
        p = (x + rng.random(len(s))) / (k + 1) if c else (x + 1) / (k + 1)
        p = np.where(tail == 4, np.minimum(1, 2 * (np.minimum(up, lw) + 1) / (k + 1)), p)
        return np.where(np.isnan(s) | (k < 10), np.nan, p)
    goal = 99 if pre else B
    while True:
        while done < goal:
            R = min(100 if n * K < 8000 else 40, goal - done)
            x = fn(R, s0 + done)
            A.append(x[0])
            A2.append(x[1])
            done += R
            if cb:
                cb(done / (top if pre else B))
        D = np.vstack(A)
        p = pv(D[:, :m], S[:m], cont)
        if not pre:
            break
        z = stats.norm.isf(.01) * np.sqrt(alpha * (1 - alpha) / done)
        w = np.isfinite(p)
        if (abs(p[w] - alpha) > z).all() or 2 * done + 1 > top:
            break
        goal = 2 * done + 1
    dr = D[:, :m]
    side = np.where(tail == 3, abs(dr), dr)
    qs = (.9, .95, .99)
    with np.errstate(all="ignore"):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            cv = np.array([np.nanquantile(side[:, j], [1 - c for c in qs] if tail[j] == 2 else qs) for j in range(m)])
    pa = [np.nan if x[4] is None or not np.isfinite(s) else stats.chi2.sf(s, x[5]) if x[4] == "chi2" else stats.norm.sf(s) for x, s in zip(N, S)]
    out = dict(names=N, stat=S[:m], p=p, cv=cv, pa=np.array(pa), draws=dr, B=done, acf=S[m:], acfq=np.nanquantile(D[:, m:], [.025, .975], axis=0), block=bl, sieve=len(phi), n=n)
    if double:                                              # fast double bootstrap of Davidson and MacKinnon (2007)
        D2 = np.vstack(A2)[:, :m]
        pf = np.full(m, np.nan)
        for j in range(m):
            a1, a2 = dr[:, j], D2[:, j]
            a1, a2 = a1[np.isfinite(a1)], a2[np.isfinite(a2)]
            if not np.isfinite(S[j]) or len(a1) < 10 or len(a2) < 10:
                continue
            f = (lambda x: x) if tail[j] == 1 else (lambda x: -x) if tail[j] == 2 else abs if tail[j] == 3 else None
            if f is None:
                q1 = [np.mean(a1 >= S[j]), np.mean(a1 <= S[j])]
                pf[j] = min(1, 2 * min((np.sum(a1 >= np.quantile(a2, 1 - q1[0])) + 1) / (len(a1) + 1), (np.sum(a1 <= np.quantile(a2, q1[1])) + 1) / (len(a1) + 1)))
            else:
                ph = np.mean(f(a1) >= f(S[j]))
                pf[j] = (np.sum(f(a1) > np.quantile(f(a2), 1 - ph)) + 1) / (len(a1) + 1)
        out["pf"] = pf
    return out


# ================================================================ joint tests
def _nr2(y, X):
    """n R² of y on a constant and X, with the rank of X."""
    r, q = auxr2(y, X)
    return len(y) * r, q


def _lagc(x, j):
    return np.r_[np.zeros(j), x[:len(x) - j]]


def _qf(w, D, c):
    """w'D (D'M D)^-1 D'w / c, M taking out the mean."""
    D = D - D.mean(0)
    s = np.sqrt((D ** 2).sum(0))
    D = D[:, s > 0] / s[s > 0]
    g = D.T @ w
    A = D.T @ D
    return float(g @ np.linalg.pinv(A, rcond=1e-10) @ g / c), int(np.linalg.matrix_rank(A, tol=1e-9))


def ar_fit(y, X, p, it=200):
    """Regression with AR(p) errors by nonlinear least squares, one block at a time."""
    e = y - X @ np.linalg.lstsq(X, y, rcond=None)[0]
    f = np.zeros(p)
    n, old = len(y), np.inf
    for _ in range(it):
        E = np.column_stack([e[p - j:n - j] for j in range(1, p + 1)])
        f = np.linalg.lstsq(E, e[p:], rcond=None)[0]
        ys = y[p:] - sum(f[j - 1] * y[p - j:n - j] for j in range(1, p + 1))
        Xs = X[p:] - sum(f[j - 1] * X[p - j:n - j] for j in range(1, p + 1))
        b = np.linalg.lstsq(Xs, ys, rcond=None)[0]
        e = y - X @ b
        s = float(((ys - Xs @ b) ** 2).sum())
        if old - s < 1e-10 * s:
            break
        old = s
    return b, f, ys - Xs @ b


@njit(cache=True)
def _archll(th, y, Q, p, q, s0):
    n, k = Q.shape
    e = np.empty(n)
    ll = 0.
    h_ = np.empty(n)
    om = np.exp(th[k + p])
    for t in range(n):
        v = y[t]
        for j in range(k):
            v -= Q[t, j] * th[j]
        e[t] = v
    u = np.zeros(n)
    for t in range(n):
        v = e[t]
        for j in range(1, p + 1):
            if t - j >= 0:
                v -= th[k + j - 1] * e[t - j]
        u[t] = v
        h = om
        for j in range(1, q + 1):
            h += th[k + p + j] ** 2 * (u[t - j] ** 2 if t - j >= 0 else s0)
        h_[t] = h
        ll += np.log(h) + v * v / h
    return ll / 2, u, h_


def arch_fit(y, X, p, q):
    """Regression with AR(p) errors and ARCH(q) variance, normal likelihood. Returns AR and ARCH coefficients, innovations and variances."""
    Q = _gs(np.ascontiguousarray(X, float))
    sc = np.std(y - Q @ (Q.T @ y))
    y = y / sc
    Q = Q * np.sqrt(len(y))
    b = Q.T @ y / len(y)
    e = y - Q @ b
    s0 = float(np.mean(e ** 2))
    k = Q.shape[1]
    best = None
    for g in (.05, .3):
        th = np.r_[b, np.zeros(p), np.log(s0 * (1 - g)), np.full(q, np.sqrt(g / q))]
        r = optimize.minimize(lambda a: min(_archll(a, y, Q, p, q, s0)[0], 1e10), th, method="BFGS", options=dict(maxiter=300, gtol=1e-4))
        if best is None or r.fun < best.fun:
            best = r
    th = best.x
    _, u, h = _archll(th, y, Q, p, q, s0)
    return th[k:k + p], th[k + p + 1:] ** 2, u * sc, h * sc ** 2


def joint(m, lags=1, archq=1, ar=1, level=.05, sims=999, seed=1, cross=True):
    """Joint tests for a fitted least-squares regression. Returns blocks of rows and the multiple-comparison table."""
    n, k, e, Z = m.n, m.k, m.e, m.Z
    s2 = m.ssr / n
    X = Z[:, np.ptp(Z, 0) > 0]
    X = X / np.abs(X).max(0)
    yv = m.fit
    B = {}

    # ---------------------------------------------- four directions (Bera and Jarque 1982)
    Q = np.linalg.qr(Z / np.abs(Z).max(0))[0]
    fz = (yv - yv.mean()) / yv.std() if yv.std() > 0 else yv
    sk, ku = np.mean((e - e.mean()) ** 3) / np.std(e) ** 3, np.mean((e - e.mean()) ** 4) / np.std(e) ** 4

    N_ = n * (sk ** 2 / 6 + (ku - 3) ** 2 / 24)

    def lmH(E, fv):
        g = E ** 2 / (E ** 2).mean(0) - 1
        z = fv - fv.mean(0)
        num = (z * g).sum(0) ** 2 / (z ** 2).sum(0)
        return num / (g ** 2).mean(0)                       # Koenker's version

    def lmI(E):
        out = np.empty(E.shape[1])
        for c in range(E.shape[1]):
            L = np.column_stack([_lagc(E[:, c], j) for j in range(1, lags + 1)])
            ML = L - Q @ (Q.T @ L)
            g = L.T @ E[:, c]
            out[c] = g @ np.linalg.solve(ML.T @ ML, g) / np.mean(E[:, c] ** 2)
        return out

    def lmF(E, fv):
        out = np.empty(E.shape[1])
        for c in range(E.shape[1]):
            z = (fv[:, c] - fv[:, c].mean()) / fv[:, c].std()
            W = np.column_stack([z ** 2, z ** 3, z ** 4])
            MW = W - Q @ (Q.T @ W)
            g = W.T @ E[:, c]
            out[c] = g @ np.linalg.lstsq(MW.T @ MW, g, rcond=None)[0] / np.mean(E[:, c] ** 2)
        return out
    E1, F1 = e[:, None], yv[:, None]
    P = {"N": (N_, 2), "H": (float(lmH(E1, F1)[0]), 1), "I": (float(lmI(E1)[0]), lags), "F": (float(lmF(E1, F1)[0]), 3)}
    lab = {"N": "normality", "H": "constant variance", "I": "independence", "F": "functional form"}
    R = []
    for r in (1, 2, 3, 4):
        for c in itertools.combinations("NHIF", r):
            s, df = sum(P[a][0] for a in c), sum(P[a][1] for a in c)
            t = " + ".join(lab[a] for a in c)
            R.append(dict(Test=("All four: " if r == 4 else "") + t[0].upper() + t[1:], Statistic=s, df=df, p=float(stats.chi2.sf(s, df))))
    B["dir"] = R
    rng = np.random.default_rng(seed)
    U = rng.standard_normal((n, sims)) * np.sqrt(m.s2)
    Y = yv[:, None] + U
    FV = Q @ (Q.T @ Y)
    EE = Y - FV
    c_ = EE - EE.mean(0)
    v = (c_ ** 2).mean(0)
    D = np.column_stack([n * (((c_ ** 3).mean(0) / v ** 1.5) ** 2 / 6 + ((c_ ** 4).mean(0) / v ** 2 - 3) ** 2 / 24), lmH(EE, FV), lmI(EE), lmF(EE, FV)])
    a1 = level / 4
    B["mcp"] = [dict(Direction=lab[a][0].upper() + lab[a][1:], Statistic=P[a][0], df=P[a][1], cv=float(stats.chi2.isf(a1, P[a][1])), cvs=float(np.quantile(D[:, j], 1 - a1))) for j, a in enumerate("NHIF")]
    B["moments"] = (sk, ku)

    # ---------------------------------------------- information matrix (White 1982, Hall 1987, Bera and Lee 1993)
    q = X.shape[1]
    W = np.column_stack([X, X ** 2])
    full = cross and q * (q + 3) // 2 < n // 3
    if full:
        W = np.column_stack([W] + [X[:, i] * X[:, j] for i in range(q) for j in range(i)])
    u2, w = e ** 2, e ** 2 - s2
    R = []
    if W.shape[1] < n - 5:
        t = _nr2(u2, W)
        R.append(("Changing variance" + ("" if full else ", without cross terms"), *t))
    g3 = e ** 3 - 3 * s2 * e
    x5 = _nr2_nocentre(g3, np.column_stack([np.ones(n), X]))
    R.append(("Skewness", x5[0], x5[1] - 1))                # degrees of freedom of Cameron and Trivedi (1990)
    g4 = e ** 4 - 6 * s2 * u2 + 3 * s2 ** 2
    R.append(("Kurtosis", *_nr2_nocentre(g4, np.ones((n, 1)))))
    L = np.column_stack([_lagc(u2, j) for j in range(1, archq + 1)])
    R.append((f"ARCH, {archq} lag{'s' * (archq > 1)}", *_nr2(u2[archq:], L[archq:])))
    try:
        _, _, a = ar_fit(m.y, Z, ar)
        A = np.column_stack([a[ar - j:len(a) - j] for j in range(1, ar + 1)])
        aw, XX = a[ar:] ** 2 - np.mean(a ** 2), X[2 * ar:]
        S2 = float(np.mean(a ** 2))
        D4 = np.column_stack([XX[:, i] * A[:, j] for i in range(q) for j in range(ar)])
        t4 = _nr2(aw, D4)
        R.append((f"Variance and regressors × past errors, AR({ar}) errors", *t4))
        R.append((f"Third moment and past errors, AR({ar}) errors", *_nr2(a[ar:] ** 3 - 3 * S2 * a[ar:], A)))
    except np.linalg.LinAlgError:
        pass
    R.insert(0, ("Together: variance, skewness, kurtosis", sum(r[1] for r in R[:3]), sum(r[2] for r in R[:3])))
    B["im"] = [dict(Test=a, Statistic=float(s), df=int(d), p=float(stats.chi2.sf(s, d))) for a, s, d in R]

    # ---------------------------------------------- ARCH and autocorrelation, each with and without the other
    def parch(u):
        v = u ** 2
        return _nr2(v[archq:], np.column_stack([v[archq - j:len(v) - j] for j in range(1, archq + 1)]))

    def par(u):
        return _nr2(u[ar:], np.column_stack([u[ar - j:len(u) - j] for j in range(1, ar + 1)]))
    R = [("ARCH, ignoring autocorrelation", *parch(e)), ("Autocorrelation, ignoring ARCH", *par(e))]
    B["ab"] = None
    try:
        R.append((f"ARCH, allowing for AR({ar}) errors", *parch(ar_fit(m.y, Z, ar)[2])))
        _, ga, u, h = arch_fit(m.y, Z, 0, archq)
        R.append((f"Autocorrelation, allowing for ARCH({archq})", *par(u / np.sqrt(h))))
        f, ga, u, h = arch_fit(m.y, Z, ar, archq)
        C = np.zeros((ar, ar))
        C[0] = f
        C[range(1, ar), range(ar - 1)] = 1
        mx = float(np.max(np.abs(np.linalg.eigvals(C))))
        wph = float(np.linalg.solve(np.eye(ar * ar) - np.kron(C, C), np.eye(ar * ar)[:, 0])[0]) if mx < 1 else np.inf
        B["ab"] = dict(phi=f, gamma=ga, root=mx, w=wph, cond=wph * ga.sum())
    except (np.linalg.LinAlgError, ValueError):
        pass
    R.append(("Both together, one after the other", R[0][1] + R[1][1], R[0][2] + R[1][2]))
    B["arch"] = [dict(Test=a, Statistic=float(s), df=int(d), p=float(stats.chi2.sf(s, d))) for a, s, d in R]

    # ---------------------------------------------- bilinear terms and scores
    b2 = np.column_stack([_lagc(e, i) * _lagc(e, i) for i in (1,)])
    ta, tb = parch(e), _nr2(e[1:], b2[1:])
    R = [("Bilinear terms", *tb), ("ARCH and bilinear terms", ta[0] + tb[0], ta[1] + tb[1])]
    rho = float(e[1:] @ e[:-1] / m.ssr)
    S1 = (n * rho) ** 2 / (n - 1)
    z = yv - yv.mean()
    V = e ** 2 / s2
    S2 = .5 * float(z @ V) ** 2 / float(z @ z)
    R += [("First-order autocorrelation, score (Tsai 1986)", S1, 1), ("Variance that follows the fitted values, score", S2, 1), ("Both scores together", S1 + S2, 2)]
    t = _nr2(e[lags:], np.column_stack([_lagc(e, j) for j in range(1, lags + 1)] + [_lagc(e, 1) ** 2])[lags:])
    R += [("Autocorrelation and bilinear terms", *t), ("Autocorrelation, bilinear terms and variance", t[0] + S2, t[1] + 1)]
    B["score"] = [dict(Test=a, Statistic=float(s), df=int(d), p=float(stats.chi2.sf(s, d))) for a, s, d in R]
    return B


def imhof(l, pts=6000):
    """Probability that a weighted sum of independent chi-squares with one degree of freedom is negative (Imhof 1961)."""
    l = l[np.abs(l) > 1e-12]
    if not len(l):
        return np.nan
    U = 1 / np.abs(l).max()
    while .25 * np.log1p((l * U) ** 2).sum() < 40 and U < 1e12:
        U *= 1.6
    v = np.linspace(0, math.sqrt(U), pts + 1)                # finer steps near zero
    u, h = ((v[1:] + v[:-1]) / 2), v[1] - v[0]
    s = 0.
    for a in np.array_split(u, max(1, len(l) * pts // 2_000_000 + 1)):
        x = np.outer(a ** 2, l)
        s += float(np.sum(np.sin(.5 * np.arctan(x).sum(1)) * np.exp(-np.minimum(.25 * np.log1p(x * x).sum(1), 700)) * 2 / a) * h)
    return float(np.clip(.5 - s / np.pi, 0, 1))


def kingevans(m, rho=.5, z=None):
    """Most powerful invariant test of King and Evans (1984): AR(1) errors and changing variance at once. Small values reject. Exact with normal errors."""
    n = m.n
    z = np.ones(n) if z is None else np.asarray(z, float)
    X = np.linalg.qr(m.Z / np.sqrt((m.Z ** 2).sum(0)))[0]
    R = np.diag(1 / np.sqrt(z))
    R[0, 0] *= math.sqrt(1 - rho * rho)
    R[np.arange(1, n), np.arange(n - 1)] = -rho / np.sqrt(z[1:])
    Q = np.linalg.qr(R @ X)[0]
    A = R - Q @ (Q.T @ R)
    A = A - (A @ X) @ X.T                                    # A'A = M R'M*R M
    r = float(np.sum((A @ m.y) ** 2)) / m.ssr
    l = np.linalg.eigvalsh(A @ A.T)[m.k:]
    p = imhof(l - r)
    lo, hi = l.min(), l.max()
    for _ in range(22):
        c = (lo + hi) / 2
        lo, hi = (lo, c) if imhof(l - c, 1500) > .05 else (c, hi)
    return dict(stat=r, cv=(lo + hi) / 2, p=p, mean=float(l.mean()))


def formjoint(y, X, z=None, l0=1., extra=None):
    """Box-Cox power, AR(1) errors and changing variance estimated together (Savin and White 1978; Lahiri and Egy 1981; Ghali and Snow 1987).
    z: positive variable of the variance z^d. extra: omitted terms. Tests: G, the others free; C, the others at their null values."""
    from scipy import optimize
    n = len(y)
    ly = np.log(y)
    lz = np.log(z) if z is not None else np.zeros(n)
    X = X / np.sqrt((X ** 2).mean(0))
    W = X if extra is None else np.column_stack([X, extra / np.sqrt((extra ** 2).mean(0))])

    def ll(l, r, d, X):
        v = ly if abs(l) < 1e-9 else np.expm1(l * ly) / l
        A = np.column_stack([X, v])
        A = np.vstack([math.sqrt(1 - r * r) * A[:1], A[1:] - r * A[:-1]]) * np.exp(-d / 2 * lz)[:, None]
        R = np.linalg.qr(A, mode="r")
        s = R[-1, -1] ** 2 / n
        return -n / 2 * (math.log(2 * math.pi * s) + 1) + .5 * math.log(1 - r * r) + (l - 1) * ly.sum() - d / 2 * lz.sum() if s > 0 else -1e300

    def best(fl, fr, fd, X):
        k = [i for i, a in enumerate((fl, fr, fd)) if a]
        if not k:
            return np.array([l0, 0., 0.]), ll(l0, 0., 0., X)

        def th(v):
            t = [l0, 0., 0.]
            for i, a in zip(k, v):
                t[i] = math.tanh(a) * .999 if i == 1 else a
            return t
        b = None
        for s in ((l0, 0., 0.), (0. if l0 else 1., .8, 0.), (l0, 1.2, .5)):
            o = optimize.minimize(lambda v: -ll(*th(v), X) if abs(v).max() < 12 else 1e300, [s[i] for i in k], method="Nelder-Mead", options=dict(xatol=1e-5, fatol=1e-7, maxiter=700))
            if b is None or o.fun < b.fun:
                b = o
        return np.array(th(b.x)), -b.fun
    hz = z is not None
    U, LU = best(1, 1, hz, W)
    L0 = ll(l0, 0., 0., X)
    G = lambda a: max(2 * (LU - best(*a)[1]), 0)
    out = [("Power, the rest free", G((0, 1, hz, W)), 1), ("Autocorrelation, the rest free", G((1, 0, hz, W)), 1)]
    if hz:
        out.append(("Changing variance, the rest free", G((1, 1, 0, W)), 1))
    if extra is not None:
        out.append(("Omitted terms, the rest free", G((1, 1, hz, X)), extra.shape[1]))
    out += [("Power, if nothing else is wrong", max(2 * (best(1, 0, 0, X)[1] - L0), 0), 1), ("Autocorrelation, if nothing else is wrong", max(2 * (best(0, 1, 0, X)[1] - L0), 0), 1)]
    out.append(("All together", max(2 * (LU - L0), 0), 2 + hz + (extra.shape[1] if extra is not None else 0)))
    return dict(th=U, ll=LU, rows=[dict(Test=a, Statistic=s, df=d, p=float(stats.chi2.sf(s, d))) for a, s, d in out])


def _nr2_nocentre(y, X):
    """n times the uncentred R²: tests that y has no mean and no relation to X."""
    s = np.abs(X).max(0)
    X = X / np.where(s > 0, s, 1)
    r1, _ = rss(y, X)
    return len(y) * (1 - r1 / (y @ y)), int(np.linalg.matrix_rank(X))


def portmanteau(m, M=0, L0=1):
    """Autocorrelations of the residuals and of their squares, together: Wong and Ling (2005), Velasco and Wang (2015), Mahdi (2024)."""
    n = m.n
    M = int(M) or min(int(np.sqrt(n)), 20)
    g = m.e / np.sqrt(m.ssr / n)
    acf = lambda a, b: np.array([(a[l:] - a.mean()) @ (b[:n - l] - b.mean()) / n for l in range(1, M + 1)]) / (a.std() * b.std())
    r, r2, c12, c21 = acf(g, g), acf(g ** 2, g ** 2), acf(g, g ** 2), acf(g ** 2, g)
    w = n * (n + 2) / (n - np.arange(1, M + 1))
    lb, ml, a, b = (float(w @ x ** 2) for x in (r, r2, c12, c21))
    Q = np.linalg.qr(m.Z / np.abs(m.Z).max(0))[0]
    Xq = np.array([Q[l:].T @ g[:n - l] for l in range(1, M + 1)]) / np.sqrt(n)     # the effect of estimation is Xq Xq'
    O = np.eye(M) - Xq @ Xq.T
    v = np.maximum(np.linalg.eigvalsh(O), 0)
    qm = float(n * r @ np.linalg.pinv(O, rcond=1e-6) @ r)
    rk = int((v > 1e-6).sum())
    R = [("Mean: Ljung-Box", lb, M), ("Variance: McLeod and Li", ml, M), ("Mean and variance, sum", lb + ml, 2 * M), ("Mean and variance, corrected for estimation (Wong and Ling 2005)", qm + n * float(r2 @ r2), rk + M)]
    q = np.linalg.matrix_rank(Xq, tol=1e-8)
    if M - q >= 2:                                           # recursive projection of Velasco and Wang
        U = np.linalg.svd(Xq.T, full_matrices=False)
        C = (U[2].T * U[1])[:, :q]
        nu = []
        for i in range(M - q):
            C1 = C[i + 1:]
            G = np.linalg.pinv(C1.T @ C1)
            x = np.sqrt(n) * (r[i] - C[i] @ G @ (C1.T @ r[i + 1:]))
            nu.append(x / np.sqrt(1 + C[i] @ G @ C[i]))
        nu = np.array(nu)
        R += [("Mean, estimation effect removed (Velasco and Wang 2015)", float(nu @ nu), len(nu)), ("Mean and variance, estimation effect removed", float(nu @ nu + n * r2[:len(nu)] @ r2[:len(nu)]), 2 * len(nu))]
    R += [("With residuals × later squares (Mahdi 2024)", lb + ml + b, 3 * M), ("With squares × later residuals (Mahdi 2024)", lb + ml + a, 3 * M)]
    return dict(rows=[dict(Test=t, Statistic=s, df=int(d), p=float(stats.chi2.sf(s, d))) for t, s, d in R], M=M, r=r, r2=r2, n=n)


def spectral(m, B=299, seed=1):
    """Generalised spectral tests of the conditional mean and variance (Escanciano 2008), with the regression fitted again in every sample.

    The mean test uses wild draws, the tests of the constant variance use residuals drawn at random."""
    n, y = m.n, m.y
    if n > 2500:
        return None
    ys = (y - y.mean()) / y.std()
    Q = np.linalg.qr(m.Z / np.abs(m.Z).max(0))[0]
    o = np.argsort(np.argsort(y, kind="stable"))
    K = {"weights exp(ixY)": np.exp(-.5 * (ys[:, None] - ys[None]) ** 2), "indicators": (n - np.maximum(o[:, None], o[None])) / n}
    rng = np.random.default_rng(seed)
    s5 = np.sqrt(5)
    V = np.where(rng.random((n, B)) < (s5 + 1) / (2 * s5), .5 * (1 - s5), .5 * (1 + s5))
    r = m.e / np.sqrt(np.maximum(1 - m.h, 1e-6))
    fit = lambda U: U - Q @ (Q.T @ U)                        # the fitted values drop out
    E1 = np.column_stack([m.e, fit(m.e[:, None] * V), fit((r - r.mean())[rng.integers(0, n, (n, B))])])
    s2 = (E1 ** 2).mean(0)
    E2 = E1 ** 2 - s2
    out = []
    for nm, k in K.items():
        T = np.zeros((2, 2 * B + 1))
        for j in range(1, min(n - 2, 25) + 1):
            f = 1 / ((n - j + 1) * (j * np.pi) ** 2)
            for a, X in enumerate((E1, E2)):
                T[a] += f * np.einsum("ij,ij->j", X[j:], k[:n - j, :n - j] @ X[j:])
        T /= np.array([s2, (E2 ** 2).mean(0)])
        T = np.vstack([T, T.sum(0)])
        for a, t in ((2, "Mean and variance"), (0, "Mean"), (1, "Variance")):
            d = T[a, 1:B + 1] if a == 0 else T[a, B + 1:]
            out.append(dict(Test=f"{t}, {nm}", Statistic=float(T[a, 0]), p=float((1 + (d >= T[a, 0]).sum()) / (B + 1))))
    return out


# ================================================================ more classical tests
def classical(m, lags=4, tt=None):
    """Tests that `lsq.diagnostics` does not have."""
    n, e, Z, S = m.n, m.e, m.Z, []
    X = Z[:, np.ptp(Z, 0) > 0]
    X = X / np.abs(X).max(0)
    q, s2, u2 = X.shape[1], m.ssr / n, e ** 2
    h0 = "no serial correlation"
    lg = f"{lags} lag{'s' * (lags > 1)}"
    E = np.column_stack([_lagc(e, j) for j in range(1, lags + 1)])
    try:
        r = LS(e, np.column_stack([Z, E]))
        w = r.wald(r.pick(list(range(m.k, m.k + lags))))
        S.append(_row("Serial correlation", f"Durbin's alternative, {lg}", w["F"], f"F({lags}, {r.df})", w["p"], h0))
        r = LS(e, np.column_stack([Z, E]), vce="hc1")
        w = r.wald(r.pick(list(range(m.k, m.k + lags))))
        S.append(_row("Serial correlation", f"The same, robust to changing variance, {lg}", w["F"], f"F({lags}, {r.df})", w["p"], h0))
    except ModelError:
        pass
    a = np.array([e[j:] @ e[:n - j] for j in range(1, lags + 1)]) / m.ssr
    S.append(_row("Serial correlation", f"Box-Pierce, {lg}", n * a @ a, f"χ²({lags})", stats.chi2.sf(n * a @ a, lags), h0))
    sg = e > np.median(e)
    n1, n2, rn = sg.sum(), (~sg).sum(), 1 + np.sum(sg[1:] != sg[:-1])
    mu = 1 + 2 * n1 * n2 / (n1 + n2)
    zr = (rn - mu) / np.sqrt((mu - 1) * (mu - 2) / (n1 + n2 - 1))
    S.append(_row("Serial correlation", f"Runs test ({rn} runs)", zr, "N(0, 1)", 2 * stats.norm.sf(abs(zr)), "random order"))
    v0 = "constant variance"
    if q:
        G, d = auxr2(np.log(np.maximum(u2, 1e-300)), X)
        l2 = np.log(np.maximum(u2, 1e-300))
        ess = G * np.sum((l2 - l2.mean()) ** 2) / 4.9348
        S.append(_row("Heteroskedasticity", "Harvey", ess, f"χ²({d})", stats.chi2.sf(ess, d), v0))
        G, d = auxr2(np.abs(e), X)
        F = G / d / ((1 - G) / (n - d - 1))
        S.append(_row("Heteroskedasticity", "Glejser", F, f"F({d}, {n - d - 1})", stats.f.sf(F, d, n - d - 1), v0))
        G, d = auxr2(u2, X)
        bp = G * np.sum((u2 - s2) ** 2) / (2 * s2 ** 2)
        S.append(_row("Heteroskedasticity", "Breusch-Pagan, all regressors, normal errors", bp, f"χ²({d})", stats.chi2.sf(bp, d), v0))
    c = int(3 * n / 8)
    if c > m.k + 3:
        try:
            r1, r3 = rss(m.y[:c], Z[:c])[0], rss(m.y[-c:], Z[-c:])[0]
            k1, k3 = np.linalg.matrix_rank(Z[:c] / np.abs(Z).max(0)), np.linalg.matrix_rank(Z[-c:] / np.abs(Z).max(0))
            F = (r3 / (c - k3)) / (r1 / (c - k1))
            S.append(_row("Heteroskedasticity", "Goldfeld-Quandt, last against first periods", F, f"F({c - k3}, {c - k1})", 2 * min(stats.f.sf(F, c - k3, c - k1), stats.f.cdf(F, c - k3, c - k1)), v0))
        except np.linalg.LinAlgError:
            pass
    t = np.arange(1., n + 1)
    z = np.sqrt(6 * n / (n * n - 1)) * (t @ u2 / m.ssr - (n + 1) / 2)
    S.append(_row("Heteroskedasticity", "Szroeter, variance that rises over time", z, "N(0, 1)", stats.norm.sf(z), v0))
    a2 = u2 - s2
    r2 = np.array([a2[j:] @ a2[:n - j] for j in range(1, lags + 1)]) / (a2 @ a2)
    Q = n * (n + 2) * np.sum(r2 ** 2 / (n - np.arange(1, lags + 1)))
    S.append(_row("Heteroskedasticity", f"McLeod-Li, squares, {lg}", Q, f"χ²({lags})", stats.chi2.sf(Q, lags), "no ARCH effects"))
    n0 = "normal errors"
    if n >= 20:
        w = stats.normaltest(e)
        S.append(_row("Normality", "D'Agostino-Pearson", w.statistic, "χ²(2)", w.pvalue, n0))
        S.append(_row("Normality", "Doornik-Hansen", *_dh(e), n0))
    u = np.sort((e - e.mean()) / e.std(ddof=1))
    F = np.clip(stats.norm.cdf(u), 1e-12, 1 - 1e-12)
    i = np.arange(1, n + 1)
    A = -n - np.mean((2 * i - 1) * (np.log(F) + np.log(1 - F[::-1])))
    As = A * (1 + .75 / n + 2.25 / n ** 2)
    p = np.exp(1.2937 - 5.709 * As + .0186 * As ** 2) if As >= .6 else np.exp(.9177 - 4.279 * As - 1.38 * As ** 2) if As > .34 else 1 - np.exp(-8.318 + 42.796 * As - 59.938 * As ** 2) if As > .2 else 1 - np.exp(-13.436 + 101.14 * As - 223.73 * As ** 2)
    S.append(_row("Normality", "Anderson-Darling", A, "Stephens", min(max(p, 0), 1), n0))
    W = 1 / (12 * n) + np.sum((F - (2 * i - 1) / (2 * n)) ** 2)
    Ws = W * (1 + .5 / n)
    p = 1 - np.exp(-13.953 + 775.5 * Ws - 12542.61 * Ws ** 2) if Ws < .0275 else 1 - np.exp(-5.903 + 179.546 * Ws - 1515.29 * Ws ** 2) if Ws < .051 else np.exp(.886 - 31.62 * Ws + 10.897 * Ws ** 2) if Ws < .092 else np.exp(1.111 - 34.242 * Ws + 12.832 * Ws ** 2)
    S.append(_row("Normality", "Cramér-von Mises", W, "Stephens", min(max(p, 0), 1), n0))
    from statsmodels.stats.diagnostic import lilliefors
    w = lilliefors(e, dist="norm")
    S.append(_row("Normality", "Lilliefors", w[0], "table, p from 0.001 to 0.99", w[1], n0))
    f = m.fit / np.abs(m.fit).max()
    r = LS(m.y / np.abs(m.y).max(), np.column_stack([np.ones(n), f, f ** 2])) if np.ptp(f) > 1e-9 and len(np.unique(np.round(f / np.abs(f).max(), 9))) > 2 else None
    if r:
        S.append(_row("Functional form", "Link test: square of the fitted values", r.t[2], f"t({r.df})", r.p[2], "the functional form is right"))
    if q and m.k + q < n - 5:
        P = np.column_stack([Z, X ** 2])
        k = np.linalg.matrix_rank(P / np.abs(P).max(0)) - m.k
        if k > 0:
            r1, _ = rss(m.y, P / np.abs(P).max(0))
            F = (m.ssr - r1) / k / (r1 / (n - m.k - k))
            S.append(_row("Functional form", "Squares of the regressors (Thursby and Schmidt)", F, f"F({k}, {n - m.k - k})", stats.f.sf(F, k, n - m.k - k), "the functional form is right"))
    from statsmodels.tsa.stattools import bds
    if 50 <= n <= 1500:
        b, p = bds(e, max_dim=3)
        for k, (x, y) in enumerate(zip(np.atleast_1d(b), np.atleast_1d(p))):
            S.append(_row("Functional form", f"BDS, dimension {k + 2}", x, "N(0, 1)", y, "independent errors"))
    return S


def _dh(x):
    """Doornik and Hansen (2008) for one series: transformed skewness and kurtosis."""
    n = len(x)
    z = (x - x.mean()) / x.std()
    b1, b2 = np.mean(z ** 3), np.mean(z ** 4)
    be = 3 * (n * n + 27 * n - 70) * (n + 1) * (n + 3) / ((n - 2) * (n + 5) * (n + 7) * (n + 9.))
    w2 = -1 + np.sqrt(2 * (be - 1))
    y = b1 * np.sqrt((w2 - 1) / 2 * (n + 1) * (n + 3) / (6 * (n - 2.)))
    z1 = np.log(y + np.sqrt(y * y + 1)) / np.sqrt(np.log(np.sqrt(w2)))
    d = (n - 3) * (n + 1) * (n * n + 15 * n - 4.)
    a = (n - 2) * (n + 5) * (n + 7) * (n * n + 27 * n - 70) / (6 * d)
    c = (n - 7) * (n + 5) * (n + 7) * (n * n + 2 * n - 5) / (6 * d)
    k = (n + 5) * (n + 7) * (n ** 3 + 37 * n * n + 11 * n - 313.) / (12 * d)
    al = a + b1 ** 2 * c
    ch = max((b2 - 1 - b1 ** 2) * 2 * k, 1e-12)
    z2 = ((ch / (2 * al)) ** (1 / 3) - 1 + 1 / (9 * al)) * np.sqrt(9 * al)
    s = z1 ** 2 + z2 ** 2
    return s, "χ²(2)", stats.chi2.sf(s, 2)


# ================================================================ influence and collinearity
def influence(m):
    """Leverage, studentised residuals, DFFITS, Cook's distance and COVRATIO of every period, with the usual limits."""
    n, k, h = m.n, m.k, np.minimum(m.h, 1 - 1e-10)
    r = m.e / np.sqrt(m.s2 * (1 - h))
    s = np.sqrt(np.maximum((m.ssr - m.e ** 2 / (1 - h)) / max(n - k - 1, 1), 1e-300))
    t = m.e / (s * np.sqrt(1 - h))
    D = t * np.sqrt(h / (1 - h))
    C = r ** 2 * h / (1 - h) / k
    V = (s ** 2 / m.s2) ** k / (1 - h)
    p = np.minimum(1, n * 2 * stats.t.sf(abs(t), max(n - k - 1, 1)))
    return dict(h=h, t=t, dffits=D, cook=C, cov=V, p=p, lim=dict(h=2 * k / n, t=2., dffits=2 * np.sqrt(k / n), cook=4 / n, cov=3 * k / n))


def collinear(m):
    """Variance inflation factors, and condition indices with their shares of each variance (Belsley, Kuh and Welsch 1980)."""
    c = np.ptp(m.Z, 0) == 0
    J = np.flatnonzero(~c)
    X = m.Z[:, J] - (m.Z[:, J].mean(0) if c.any() else 0)
    X = X / np.sqrt((X ** 2).sum(0))
    v = np.diag(np.linalg.pinv(X.T @ X))
    S = m.Z / np.sqrt((m.Z ** 2).sum(0))
    U, d, Vt = np.linalg.svd(S, full_matrices=False)
    ph = (Vt.T / np.maximum(d, 1e-300)) ** 2
    return dict(names=[m.names[j] for j in J], vif=v, cond=d[0] / np.maximum(d, 1e-300), share=ph / ph.sum(1)[:, None])
