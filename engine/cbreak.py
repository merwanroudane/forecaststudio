"""Residual-based cointegration tests with sharp breaks: Gregory-Hansen, Hatemi-J, Maki, Carrion-Sanso, small samples.

Developed by Dr Merwan Roudane (merwanroudane920@gmail.com, https://github.com/merwanroudane).
Break dates are the last period of the old regime, counted from 1.
"""
import json
import os
import numpy as np
from .base import ModelError
from .nbx import jit
from .ur import IC, lagsel, lrv, bw, out
try:
    from numba import prange, njit
    pjit = njit(cache=True, parallel=True)
except ImportError:                                             # slower, same numbers
    prange, pjit = range, (lambda f: f)

HERE = os.path.dirname(os.path.abspath(__file__))
NC = "no cointegration"
MODELS = {"C": "Level shift", "CT": "Level shift with trend", "CS": "Regime shift", "CST": "Regime and trend shift"}


# ================================================================ kernels
@jit
def base(X, trend):
    """Constant, trend if asked, regressors."""
    T, k = X.shape
    Z = np.zeros((T, 1 + trend + k))
    for t in range(T):
        Z[t, 0] = 1.
        if trend:
            Z[t, 1] = (t + 1.) / T
        for j in range(k):
            Z[t, 1 + trend + j] = X[t, j]
    return Z


@jit
def shifted(Z, trend, slope):
    """Columns whose coefficients change at a break: the constant always, trend and slopes on request."""
    T, q = Z.shape
    n = 1 + (1 if trend == 2 else 0) + ((q - 1 - (1 if trend else 0)) if slope else 0)
    W = np.zeros((T, n))
    for t in range(T):
        W[t, 0] = 1.
        c = 1
        if trend == 2:
            W[t, c] = Z[t, 1]
            c += 1
        if slope:
            for j in range(1 + (1 if trend else 0), q):
                W[t, c] = Z[t, j]
                c += 1
    return W


@jit
def solve(A, b, L):
    """Cholesky solution of A x = b written in b; false when A is singular."""
    m = len(b)
    for i in range(m):
        s = A[i, i]
        for h in range(i):
            s -= L[i, h] * L[i, h]
        if s <= 1e-11 * A[i, i] or A[i, i] <= 0:
            return False
        L[i, i] = np.sqrt(s)
        for j in range(i + 1, m):
            v = A[j, i]
            for h in range(i):
                v -= L[j, h] * L[i, h]
            L[j, i] = v / L[i, i]
    for i in range(m):
        v = b[i]
        for h in range(i):
            v -= L[i, h] * b[h]
        b[i] = v / L[i, i]
    for i in range(m - 1, -1, -1):
        v = b[i]
        for h in range(i + 1, m):
            v -= L[h, i] * b[h]
        b[i] = v / L[i, i]
    return True


@jit
def tails(A, B):
    """S[t] = sum over s >= t of A_s' B_s, for t = 0..T."""
    T, a, b = len(A), A.shape[1], B.shape[1]
    S = np.zeros((T + 1, a, b))
    for t in range(T - 1, -1, -1):
        for i in range(a):
            for j in range(b):
                S[t, i, j] = S[t + 1, i, j] + A[t, i] * B[t, j]
    return S


@jit
def resid(y, Z, W, Szz, Szw, Sww, Szy, Swy, tb, nb, e, G, g, L):
    """Residuals of y on Z and, after each break, W. Cross products come from the running sums. Returns the sum of squares."""
    T, q, n = len(y), Z.shape[1], W.shape[1]
    m = q + n * nb
    for i in range(q):
        g[i] = Szy[0, i, 0]
        for j in range(q):
            G[i, j] = Szz[0, i, j]
    for a in range(nb):
        for i in range(n):
            g[q + a * n + i] = Swy[tb[a], i, 0]
            for j in range(q):
                G[q + a * n + i, j] = G[j, q + a * n + i] = Szw[tb[a], j, i]
        for b in range(nb):
            c = max(tb[a], tb[b])
            for i in range(n):
                for j in range(n):
                    G[q + a * n + i, q + b * n + j] = Sww[c, i, j]
    if not solve(G[:m, :m], g[:m], L[:m, :m]):
        return np.inf
    r = 0.
    for t in range(T):
        v = y[t]
        for i in range(q):
            v -= Z[t, i] * g[i]
        for a in range(nb):
            if t >= tb[a]:
                for i in range(n):
                    v -= W[t, i] * g[q + a * n + i]
        e[t] = v
        r += v * v
    return r


@jit
def df0(e):
    """Dickey-Fuller t and T(rho - 1) without lags, and the sum of squared errors."""
    a = b = c = 0.
    T = len(e)
    for t in range(1, T):
        d = e[t] - e[t - 1]
        a += e[t - 1] * e[t - 1]
        b += e[t - 1] * d
        c += d * d
    r = b / a
    s = c - b * r
    return r / np.sqrt(s / (T - 2) / a), (T - 1) * r, s


@jit
def ppz(e, kind, l):
    """Phillips Zt and Z-alpha of residuals: kind 0 iid, 1 Bartlett, 2 quadratic spectral."""
    T = len(e)
    a = b = c = 0.
    for t in range(1, T):
        d = e[t] - e[t - 1]
        a += e[t - 1] * e[t - 1]
        b += e[t - 1] * d
        c += d * d
    r = b / a
    n = T - 1
    u = np.empty(n)
    for t in range(n):
        u[t] = e[t + 1] - e[t] - r * e[t]
    g0 = (u * u).sum() / n
    lam = g0
    if kind and l > 0:
        for j in range(1, (l if kind == 1 else n - 1) + 1):
            g = 0.
            for t in range(j, n):
                g += u[t] * u[t - j]
            if kind == 1:
                w = 1 - j / (l + 1.)
            else:
                x = 6 * np.pi * j / (5. * l)
                w = 3 / x ** 2 * (np.sin(x) / x - np.cos(x))
            lam += 2 * w * g / n
    s2 = g0 * n / (n - 1)
    se = np.sqrt(s2 / a)
    zt = (r / se) * np.sqrt(g0 / lam) - .5 * (lam - g0) * n * se / np.sqrt(lam * s2)
    return zt, n * r - .5 * (lam - g0) * (n * se) ** 2 / s2


@jit
def adfe(e, pmax, ic, common):
    """ADF t of residuals, no deterministic terms, lags chosen on a common sample."""
    T = len(e)
    if pmax == 0:
        t, r, s = df0(e)
        return t, 0, s
    dy, y1 = np.zeros((T, 1)), np.zeros(T)
    for t in range(1, T):
        dy[t, 0] = e[t] - e[t - 1]
        y1[t] = e[t - 1]
    r = lagsel(dy[:, 0].copy(), y1, np.zeros((T, 0)), dy, 1, pmax, ic, common)
    return r[0], int(r[1]), r[3]


@pjit
def scan1(y, Z, W, lo, hi, pmax, ic, kind, l, fix, gap, common):
    """One more break at every date from lo to hi, next to the dates already in fix.
    Columns: ADF t, its lag, Zt, Z-alpha, SSR of the relation, SSR of the ADF regression."""
    T, nb = len(y), len(fix) + 1
    Y = y.reshape(T, 1)
    Szz, Szw, Sww, Szy, Swy = tails(Z, Z), tails(Z, W), tails(W, W), tails(Z, Y), tails(W, Y)
    M = Z.shape[1] + W.shape[1] * nb
    R = np.full((hi - lo + 1, 6), np.nan)
    for i in prange(hi - lo + 1):
        tb = np.zeros(nb, np.int64)
        tb[0] = lo + i
        ok = True
        for j in range(nb - 1):
            tb[j + 1] = fix[j]
            if abs(fix[j] - tb[0]) < gap:
                ok = False
        if not ok:
            continue
        e = np.empty(T)
        s = resid(y, Z, W, Szz, Szw, Sww, Szy, Swy, tb, nb, e, np.empty((M, M)), np.empty(M), np.zeros((M, M)))
        if not np.isfinite(s):
            continue
        a, p, sa = adfe(e, pmax, ic, common)
        zt, za = ppz(e, kind, l)
        R[i] = np.array([a, p, zt, za, s, sa])
    return R


@pjit
def scan2(y, Z, W, lo, hi1, hi2, gap, pmax, ic, kind, l, step, common):
    """Two breaks: every pair at least gap periods apart. Same columns as scan1 on the last axis."""
    T = len(y)
    Y = y.reshape(T, 1)
    Szz, Szw, Sww, Szy, Swy = tails(Z, Z), tails(Z, W), tails(W, W), tails(Z, Y), tails(W, Y)
    M = Z.shape[1] + W.shape[1] * 2
    R = np.full((hi1 - lo + 1, hi2 - lo + 1, 6), np.nan)
    for i in prange((hi1 - lo) // step + 1):
        a1 = lo + i * step
        tb, e, G, g, L = np.zeros(2, np.int64), np.empty(T), np.empty((M, M)), np.empty(M), np.zeros((M, M))
        for a2 in range(a1 + gap, hi2 + 1, step):
            tb[0], tb[1] = a1, a2
            s = resid(y, Z, W, Szz, Szw, Sww, Szy, Swy, tb, 2, e, G, g, L)
            if not np.isfinite(s):
                continue
            a, p, sa = adfe(e, pmax, ic, common)
            zt, za = ppz(e, kind, l)
            R[a1 - lo, a2 - lo, 0] = a
            R[a1 - lo, a2 - lo, 1] = p
            R[a1 - lo, a2 - lo, 2] = zt
            R[a1 - lo, a2 - lo, 3] = za
            R[a1 - lo, a2 - lo, 4] = s
            R[a1 - lo, a2 - lo, 5] = sa
    return R


@jit
def seqmin(y, Z, W, m, gap, byadf):
    """Maki statistic after 1..m breaks without lags (for the simulated distribution)."""
    T = len(y)
    Y = y.reshape(T, 1)
    Szz, Szw, Sww, Szy, Swy = tails(Z, Z), tails(Z, W), tails(W, W), tails(Z, Y), tails(W, Y)
    M = Z.shape[1] + W.shape[1] * m
    G, g, L, e = np.empty((M, M)), np.empty(M), np.zeros((M, M)), np.empty(T)
    tb, r, best = np.zeros(m, np.int64), np.full(m, np.nan), np.inf
    for b in range(m):
        s0, at = np.inf, -1
        for i in range(gap + 1, T - gap + 1):
            ok = True
            for j in range(b):
                if -gap < i - tb[j] <= gap:
                    ok = False
            if not ok:
                continue
            tb[b] = i
            s = resid(y, Z, W, Szz, Szw, Sww, Szy, Swy, tb, b + 1, e, G, g, L)
            t, _, sa = df0(e)
            if byadf:
                s = sa
            if t < best:
                best = t
            if s < s0:
                s0, at = s, i
        if at < 0:
            break
        tb[b] = at
        r[b] = best
    return r


@pjit
def simbr(T, k, trend, slope, nb, lo, hi1, hi2, gap, step, B, seed):
    """Null distribution of the smallest t and Z-alpha with nb breaks (0, 1 or 2): independent random walks."""
    out = np.empty((B, 2))
    for b in prange(B):
        np.random.seed(seed + b)
        y, X = np.empty(T), np.empty((T, k))
        a = 0.
        for t in range(T):
            a += np.random.randn()
            y[t] = a
        for j in range(k):
            a = 0.
            for t in range(T):
                a += np.random.randn()
                X[t, j] = a
        Z = base(X, 1 if trend else 0)
        W = shifted(Z, trend, slope)
        Y = y.reshape(T, 1)
        Szz, Szw, Sww, Szy, Swy = tails(Z, Z), tails(Z, W), tails(W, W), tails(Z, Y), tails(W, Y)
        M = Z.shape[1] + W.shape[1] * max(nb, 1)
        G, g, L, e, tb = np.empty((M, M)), np.empty(M), np.zeros((M, M)), np.empty(T), np.zeros(2, np.int64)
        t0 = z0 = np.inf
        if nb == 0:
            resid(y, Z, W, Szz, Szw, Sww, Szy, Swy, tb, 0, e, G, g, L)
            t0, z0, _ = df0(e)
        elif nb == 1:
            for i in range(lo, hi2 + 1, step):
                tb[0] = i
                if np.isfinite(resid(y, Z, W, Szz, Szw, Sww, Szy, Swy, tb, 1, e, G, g, L)):
                    q, z, _ = df0(e)
                    t0, z0 = min(t0, q), min(z0, z)
        else:
            for i in range(lo, hi1 + 1, step):
                for h in range(i + gap, hi2 + 1, step):
                    tb[0], tb[1] = i, h
                    if np.isfinite(resid(y, Z, W, Szz, Szw, Sww, Szy, Swy, tb, 2, e, G, g, L)):
                        q, z, _ = df0(e)
                        t0, z0 = min(t0, q), min(z0, z)
        out[b, 0], out[b, 1] = t0, z0
    return out


@pjit
def simmaki(T, k, trend, slope, m, gap, byadf, B, seed):
    out = np.empty((B, m))
    for b in prange(B):
        np.random.seed(seed + b)
        y, X = np.empty(T), np.empty((T, k))
        a = 0.
        for t in range(T):
            a += np.random.randn()
            y[t] = a
        for j in range(k):
            a = 0.
            for t in range(T):
                a += np.random.randn()
                X[t, j] = a
        Z = base(X, 1 if trend else 0)
        out[b] = seqmin(y, Z, shifted(Z, trend, slope), m, gap, byadf)
    return out


# ================================================================ published critical values (1, 5, 10%)
def _t(s):
    return [[float(v) for v in r.split()] for r in s.strip().split("\n")]


GH = {m: _t(s) for m, s in {
    "C": "-5.13 -4.61 -4.34 -50.07 -40.48 -36.19\n-5.44 -4.92 -4.69 -57.01 -46.98 -42.49\n-5.77 -5.28 -5.02 -63.64 -53.58 -48.65\n-6.05 -5.56 -5.31 -70.18 -59.40 -54.38",
    "CT": "-5.45 -4.99 -4.72 -57.28 -47.96 -43.22\n-5.80 -5.29 -5.03 -64.77 -53.92 -48.94\n-6.05 -5.57 -5.33 -70.27 -59.76 -54.94\n-6.36 -5.83 -5.59 -76.95 -65.44 -60.12",
    "CS": "-5.47 -4.95 -4.68 -57.17 -47.04 -41.85\n-5.97 -5.50 -5.23 -68.21 -58.33 -52.85\n-6.51 -6.00 -5.75 -80.15 -68.94 -63.42\n-6.92 -6.41 -6.17 -90.35 -78.52 -72.56",
    "CST": "-6.02 -5.50 -5.24 -69.37 -58.58 -53.31\n-6.45 -5.96 -5.72 -79.65 -68.43 -63.10\n-6.89 -6.32 -6.16 -90.84 -78.87 -72.75\n-7.31 -6.84 -6.58 -100.69 -88.47 -82.30"}.items()}
HJ = _t("-6.503 -6.015 -5.653 -90.794 -76.003 -52.232\n-6.928 -6.458 -6.224 -99.458 -83.644 -76.806\n-7.833 -7.352 -7.118 -118.577 -104.860 -97.749\n-8.353 -7.903 -7.705 -140.135 -123.870 -116.169")
TRINH = {'o01': [-3.33, -16.88, 798.01, -30818.4, 460634.58, -2279397.87, 0.0],
         'o02': [-3.75, -10.25, 80.17, -13337.52, 302551.21, -1848305.35, 0.0],
         'o03': [-4.1, -12.16, -321.05, 7197.98, -40759.64, 0.0, 0.0],
         'c11': [-4.62, -13.05, -1399.49, 76213.27, -1939275.51, 23030362.35, -99593635.82],
         'c12': [-4.97, -28.28, 112.01, -3338.3, 48647.86, 0.0, 0.0],
         'c13': [-5.3, -40.62, 1759.22, -94294.31, 2287166.84, -25326822.4, 106995759.84],
         'c21': [-5.21, -279.74, 35643.95, -1963265.34, 49133408.78, -564440298.77, 2411884754.22],
         'c22': [-5.53, -287.06, 36360.62, -2001591.63, 50089808.47, -575604522.5, 2460441619.22],
         'c23': [-5.88, -272.48, 34788.63, -1938696.3, 48860977.69, -564638501.27, 2425723155.38],
         'cs11': [-4.96, -20.19, -64.18, -1901.05, 45903.2, 0.0, 0.0],
         'cs12': [-5.55, -29.61, 205.17, -7483.02, 84068.24, 0.0, 0.0],
         'cs13': [-6.09, -13.81, -2439.38, 125430.43, -2972990.17, 32209309.76, -126768011.4],
         'cs21': [-5.94, -207.45, 26499.94, -1492615.06, 37796851.87, -437913647.9, 1884665034.5],
         'cs22': [-6.9, -57.52, 5352.61, -403380.76, 12234074.42, -164125034.32, 802737634.37],
         'cs23': [-7.67, 65.2, -18638.41, 1263981.0, -41398810.0, 639118600.0, -3757791000.0]}                                    # 5% critical values, response surfaces in 1/T
MAKI = json.load(open(os.path.join(HERE, "tables", "maki.json")))
CS = {"C": """.1932 .1583 .1395 .1281 .1256 .2582 .2087 .1855 .1632 .1553 .4546 .3543 .2948 .2503 .2287
.1336 .1157 .1079 .1020 .1029 .1796 .1557 .1400 .1306 .1292 .3116 .2631 .2259 .2035 .1903
.1007 .0907 .0856 .0847 .0840 .1319 .1179 .1094 .1063 .1051 .2238 .1989 .1773 .1602 .1594
.0799 .0738 .0712 .0704 .0706 .1037 .0924 .0873 .0878 .0874 .1754 .1502 .1385 .1365 .1350""",
      "CT": """.0827 .0736 .0747 .0821 .0840 .1028 .0855 .0907 .1021 .1060 .1537 .1305 .1251 .1508 .1642
.0700 .0630 .0650 .0690 .0693 .0865 .0759 .0774 .0852 .0858 .1273 .1095 .1083 .1254 .1348
.0594 .0554 .0571 .0581 .0584 .0728 .0670 .0692 .0712 .0725 .1064 .0941 .0971 .1035 .1103
.0507 .0490 .0501 .0509 .0510 .0616 .0588 .0606 .0617 .0621 .0898 .0846 .0864 .0886 .0938""",
      "CS": """.1908 .1547 .1265 .1098 .1044 .2560 .2067 .1670 .1395 .1309 .4463 .3449 .2669 .2224 .1941
.1319 .1087 .0885 .0760 .0735 .1759 .1459 .1163 .0969 .0922 .3068 .2510 .1942 .1578 .1419
.0983 .0803 .0664 .0572 .0542 .1286 .1049 .0851 .0721 .0672 .2307 .1816 .1425 .1145 .1039
.0772 .0616 .0512 .0451 .0423 .0981 .0791 .0648 .0548 .0514 .1579 .1312 .1048 .0852 .0766""",
      "CST": """.0808 .0654 .0538 .0463 .0436 .1004 .0804 .0659 .0552 .0512 .1480 .1223 .0960 .0763 .0681
.0671 .0540 .0448 .0387 .0363 .0832 .0661 .0544 .0462 .0423 .1218 .0980 .0795 .0641 .0574
.0561 .0457 .0375 .0323 .0309 .0696 .0559 .0454 .0379 .0360 .1040 .0821 .0660 .0529 .0474
.0484 .0391 .0326 .0282 .0266 .0597 .0476 .0393 .0329 .0308 .0899 .0703 .0570 .0454 .0411"""}
CS = {m: [np.array(r).reshape(3, 5)[::-1] for r in _t(v)] for m, v in CS.items()}


# ================================================================ tests
def design(X, model):
    """Fixed columns and columns that shift. model: C, CT, CS, CST."""
    tr = {"C": 0, "CT": 1, "CS": 0, "CST": 2}[model]
    Z = base(np.ascontiguousarray(X), 1 if tr else 0)
    return Z, shifted(Z, tr, model in ("CS", "CST")), tr, model in ("CS", "CST")


KD = {"iid": 0, "bartlett": 1, "qs": 2}


def _pv(D, s, side="left"):
    D = D[np.isfinite(D)]
    if len(D) < 50 or not np.isfinite(s):
        return None, None
    n = (D <= s).sum() if side == "left" else (D >= s).sum()
    return (n + 1) / (len(D) + 1), np.quantile(D, [.01, .05, .1] if side == "left" else [.99, .95, .9])


def _need(T, k, lo, nb):
    if lo < 3 or T - 2 * lo < nb * 2 or T < 6 + (nb + 1) * (k + 2):
        raise ModelError(f"Only {T} periods: too few for {nb} break{'s' if nb > 1 else ''} with {k} regressors. Use a larger trimming, a simpler model or fewer regressors.")


def _trio(y, R, at, cvt, cvz, sim, names, src, ref, nobs):
    """ADF, Zt and Z-alpha at their own minima."""
    r = []
    for c, n, cv in ((0, "ADF", cvt), (2, "Zt", cvt), (3, "Zα", cvz)):
        A = R[..., c]
        if not np.isfinite(A).any():
            raise ModelError("The regressions with breaks could not be computed: the regressors are collinear.")
        i = np.unravel_index(np.nanargmin(A), A.shape)
        p, sc = _pv(sim[:, 1 if c == 3 else 0], A[i]) if sim is not None else (None, None)
        r.append(out(f"{names} {n}", A[i], int(R[i][1]) if c == 0 else None, cv if cv is not None else sc, p, null=NC, src=src if cv is not None else "Simulated", ref=ref, breaks=[at(j, a) for j, a in enumerate(i)], path=A, scv=sc))
    return r


def ghansen(y, X, model="CS", pmax=8, ic="tsig", kind="bartlett", l=None, trim=.15, B=999, seed=1, common=True):
    """Gregory and Hansen (1996): one break at an unknown date."""
    T, k = X.shape
    Z, W, tr, sl = design(X, model)
    lo, hi = int(round(trim * T)), int(round((1 - trim) * T))
    _need(T, k, lo, 1)
    R = scan1(y, Z, W, lo, hi, pmax, IC[ic], KD[kind], bw(T) if l is None else l, np.zeros(0, np.int64), 0, common)
    sim = simbr(T, k, tr, sl, 1, lo, hi, hi, lo, 1, B, seed) if B else None
    c = GH[model][k - 1] if k <= 4 else None
    r = _trio(y, R, lambda j, a: lo + a, c and c[:3], c and c[3:], sim, "Gregory-Hansen", "Gregory and Hansen (1996)", "Gregory and Hansen (1996)", T)
    for q in r:
        q["extra"].update(grid=np.arange(lo, hi + 1), model=model, ssr=R[:, 4])
    return r, sim


def hatemi(y, X, model="CS", pmax=8, ic="tsig", kind="iid", l=None, trim=.15, step=1, B=499, seed=1, common=True, tsim=200):
    """Hatemi-J (2008): two breaks at unknown dates."""
    T, k = X.shape
    Z, W, tr, sl = design(X, model)
    lo, h1, h2 = int(round(trim * T)), int(round((1 - 2 * trim) * T)), int(round((1 - trim) * T))
    _need(T, k, lo, 2)
    R = scan2(y, Z, W, lo, h1, h2, lo, pmax, IC[ic], KD[kind], bw(T) if l is None else l, step, common)
    sim = None
    if B:
        n = min(T, tsim)
        a = int(round(trim * n))
        sim = simbr(n, k, tr, sl, 2, a, int(round((1 - 2 * trim) * n)), int(round((1 - trim) * n)), a, 1, B, seed)
    c = HJ[k - 1] if k <= 4 and model == "CS" else None
    r = _trio(y, R, lambda j, a: lo + a, c and c[:3], c and c[3:], sim, "Hatemi-J", "Hatemi-J (2008)", "Hatemi-J (2008)", T)
    for q in r:
        q["extra"].update(g1=np.arange(lo, h1 + 1), g2=np.arange(lo, h2 + 1), model=model)
    return r, sim


def maki(y, X, m=3, model="CS", pmax=8, ic="tsig", trim=.1, rule="gauss", B=499, seed=1, common=True, tsim=300):
    """Maki (2012): up to m breaks, found one after another. rule: gauss (date with the smallest SSR of the test
    regression, in the segment of the smallest t; the published values belong to it) or paper (smallest SSR of the relation)."""
    T, k = X.shape
    Z, W, tr, sl = design(X, model)
    gap = max(int(round(trim * T)), 1)
    _need(T, k, gap, m)
    if (m + 1) * gap >= T:
        raise ModelError("The trimming leaves no room for so many breaks.")
    fix, best, steps = [], np.inf, []
    for j in range(m):
        R = scan1(y, Z, W, gap + 1, T - gap, pmax, IC[ic], 0, 0, np.array(fix, np.int64), 0, common)
        g = np.arange(gap + 1, T - gap + 1)
        e = [0] + fix + [T]
        seg = np.full(len(g), -1)
        for i in range(len(e) - 1):
            seg[(g >= e[i] + gap + 1) & (g <= e[i + 1] - gap)] = i
        R[seg < 0] = np.nan
        if not np.isfinite(R[:, 0]).any():
            break
        i = int(np.nanargmin(R[:, 0]))
        S = R[:, 4 if rule == "paper" else 5].copy()
        if rule != "paper":
            S[seg != seg[i]] = np.nan
        b = int(g[np.nanargmin(S)])
        best = min(best, R[i, 0])
        steps.append(dict(t=float(R[i, 0]), at=int(g[i]), lag=int(R[i, 1]), run=float(best), new=b, path=R[:, 0], ssr=R[:, 4], grid=g))
        fix = sorted(fix + [b])
    if not steps:
        raise ModelError("No break date could be examined. Use a smaller trimming.")
    n, sim = min(T, tsim), None
    if B:
        sim = simmaki(n, k, tr, sl, len(steps), max(int(round(trim * n)), 1), rule != "paper", B, seed)
    out_ = []
    for j, s in enumerate(steps):
        c = MAKI[model][k - 1][j] if k <= 4 and j < 5 and (rule != "paper" or j == 0) else None
        p, sc = _pv(sim[:, j], s["run"]) if sim is not None else (None, None)
        out_.append(out(f"Maki, up to {j + 1} break{'s' if j else ''}", s["run"], s["lag"], c if c is not None else sc, p, null=NC, src="Maki (2012)" if c is not None else "Simulated", ref="Maki (2012)", breaks=sorted(q["new"] for q in steps[:j + 1]), scv=sc, step=s, model=model))
    return out_, sim


def small(y, X, model="CS", nb=1, crit="adf", pmax=None, ic="tsig", trim=.15, B=999, seed=1, common=True):
    """Trinh (2022): tests for very short samples, response-surface critical values. model O (no break), C, CS; crit adf or ssr."""
    T, k = X.shape
    pmax = int(12 * (T / 100) ** .25) if pmax is None else pmax
    nb = 0 if model == "O" else nb
    Z, W, tr, sl = design(X, "C" if model == "O" else model)
    lo = max(int(np.ceil(trim * T)), 3)
    _need(T, k, lo, nb)
    pmax = min(pmax, max((T - (nb + 1) * (k + 1)) // 3, 0))
    if nb == 0:
        e = np.empty(T)
        from .ur import ols
        e = ols(y, Z)[0]
        t, p, _ = adfe(e, pmax, IC[ic], common)
        br, sim = [], simbr(T, k, tr, sl, 0, lo, lo, lo, lo, 1, B, seed)[:, 0] if B else None
    else:
        if nb == 1:
            R = scan1(y, Z, W, lo, T - lo, pmax, IC[ic], 0, 0, np.zeros(0, np.int64), 0, common)
        else:
            R = scan2(y, Z, W, lo, T - 2 * lo, T - lo, lo, pmax, IC[ic], 0, 0, 1, common)
        A = R[..., 0 if crit == "adf" else 4]
        if not np.isfinite(A).any():
            raise ModelError("The regressions with breaks could not be computed on so few periods.")
        i = np.unravel_index(np.nanargmin(A), A.shape)
        t, p, br = R[i][0], R[i][1], [lo + a for a in i]
        sim = simbr(T, k, tr, sl, nb, lo, T - 2 * lo, T - lo, lo, 1, B, seed)[:, 0] if B and crit == "adf" else None
    c = TRINH.get(f"{model.lower()}{nb}{k}")
    cv = None if c is None else sum(a / T ** i for i, a in enumerate(c))
    q, sc = _pv(sim, t) if sim is not None else (None, None)
    nm = {"O": "No break", "C": "Break in the level", "CS": "Break in the level and slopes"}[model] + (f", {nb} date{'s' if nb > 1 else ''}" if nb else "")
    r = out(nm, t, int(p), None, q, null=NC, src="Trinh (2022)", ref="Trinh (2022)", breaks=br, cv5=cv, scv=sc, model=model)
    return r


# ---------------------------------------------------------------- null of cointegration
def dols_cols(X, q):
    """Current change, leads and lags of each regressor; rows q+1 .. T-q-1 are complete."""
    T, k = X.shape
    d = np.vstack([np.full(k, np.nan), np.diff(X, axis=0)])
    c = [d]
    for j in range(1, q + 1):
        a, b = np.full((T, k), np.nan), np.full((T, k), np.nan)
        a[:-j], b[j:] = d[j:], d[:-j]
        c += [a, b]
    return np.column_stack(c)


@pjit
def simsc(T, k, trend, slope, tb, B, seed):
    """Null distribution of the cumulated-sum statistic with a known break (0: none)."""
    out = np.empty(B)
    for b in prange(B):
        np.random.seed(seed + b)
        y, X = np.empty(T), np.empty((T, k))
        for t in range(T):
            y[t] = np.random.randn()
        for j in range(k):
            a = 0.
            for t in range(T):
                a += np.random.randn()
                X[t, j] = a
        Z = base(X, 1 if trend else 0)
        W = shifted(Z, trend, slope)
        Y = y.reshape(T, 1)
        nb = 1 if tb else 0
        M = Z.shape[1] + W.shape[1]
        e, d = np.empty(T), np.full(1, tb)
        s = resid(y, Z, W, tails(Z, Z), tails(Z, W), tails(W, W), tails(Z, Y), tails(W, Y), d, nb, e, np.empty((M, M)), np.empty(M), np.zeros((M, M)))
        a = c = 0.
        for t in range(T):
            a += e[t]
            c += a * a
        out[b] = c / T ** 2 / (s / T)
    return out


def cissanso(y, X, model="CS", q=None, kind="bartlett", l=None, trim=.1, B=999, seed=1):
    """Carrion-i-Silvestre and Sanso (2006): cointegration with one break is the null. Least squares and leads-and-lags versions."""
    from .ur import ols
    T, k = X.shape
    Z, W, tr, sl = design(X, model)
    lo, hi = int(round(trim * T)), int(round((1 - trim) * T))
    _need(T, k, lo, 1)
    q = int(4 * (T / 100) ** (2 / 9)) if q is None else q
    l = bw(T) if l is None else l
    D = dols_cols(X, q)
    a, b = q + 1, T - q
    if b - a < Z.shape[1] + W.shape[1] + D.shape[1] + 5:
        raise ModelError("Too few periods for so many leads and lags.")
    G = np.arange(lo, hi + 1)
    S = np.full((len(G), 2), np.inf)
    P = [None, None]
    for i, tb in enumerate(G):
        H = np.column_stack([Z, W * (np.arange(T) >= tb)[:, None]])
        for j in range(2):
            e, _, s = ols(y, H) if j == 0 else ols(y[a:b], np.ascontiguousarray(np.column_stack([H, D])[a:b]))
            if s < S[:, j].min():
                P[j] = tb, e
            S[i, j] = s
    r = []
    for j, n in enumerate(("least squares", "leads and lags")):
        tb, e = P[j]
        st_ = float((np.cumsum(e) ** 2).sum() / T ** 2 / lrv(e, kind, l))
        lam = tb / T
        c = int(round(10 * lam))
        c = min(max(10 - c if c > 5 else c, 1), 5)
        cv = CS[model][k - 1][:, c - 1] if k <= 4 else None
        p, sc = _pv(simsc(T, k, tr, sl, int(tb), B, seed), st_, "right") if B else (None, None)
        r.append(out(f"Carrion-Sanso, {n}", st_, None, cv if cv is not None else sc, p, "right", "cointegration", "Carrion-i-Silvestre and Sansó (2006)" if cv is not None else "Simulated", "Carrion-i-Silvestre and Sansó (2006)", breaks=[int(tb)], path=S[:, j], grid=G, scv=sc, model=model, lags=q))
    return r


# ---------------------------------------------------------------- the relation in each regime
def regimes(y, X, names, model, tb, q=1, l=None):
    """Long-run coefficients of each regime by dynamic least squares with Newey-West standard errors, and the test that each one did not change."""
    from .base import CHI2, syminv
    T, k = X.shape
    Z, W, tr, sl = design(X, model)
    H = np.column_stack([Z] + [W * (np.arange(T) >= b)[:, None] for b in tb])
    D = dols_cols(X, q) if q is not None else np.zeros((T, 0))
    a, b = (q + 1, T - q) if q is not None else (0, T)
    A = np.column_stack([H, D])[a:b]
    if len(A) < A.shape[1] + 5:
        return regimes(y, X, names, model, tb, None, l) if q is not None else None
    XX = syminv(A.T @ A)
    c = XX @ A.T @ y[a:b]
    e = y[a:b] - A @ c
    u = A * e[:, None]
    m = bw(T) if l is None else l
    S = u.T @ u
    for j in range(1, m + 1):
        g = u[j:].T @ u[:-j]
        S += (1 - j / (m + 1)) * (g + g.T)
    V = XX @ S @ XX * len(A) / (len(A) - A.shape[1])
    n0, nw, nb = Z.shape[1], W.shape[1], len(tb)
    zn = ["Constant"] + (["Trend"] if tr else []) + list(names)
    wn = ["Constant"] + (["Trend"] if tr == 2 else []) + (list(names) if sl else [])
    rows = []
    for i, n in enumerate(zn):
        co, se = [], []
        for r in range(nb + 1):
            R = np.zeros(A.shape[1])
            R[i] = 1
            if n in wn:
                for h in range(r):
                    R[n0 + h * nw + wn.index(n)] = 1
            f = T if n == "Trend" else 1
            co.append(R @ c / f)
            se.append(np.sqrt(max(R @ V @ R, 0)) / f)
        p = None
        if n in wn:
            ix = [n0 + h * nw + wn.index(n) for h in range(nb)]
            w = c[ix] @ syminv(V[np.ix_(ix, ix)]) @ c[ix]
            p = float(CHI2.sf(w, nb))
        rows.append(dict(name=n, b=co, se=se, p=p))
    fit = H @ c[:H.shape[1]]
    return dict(rows=rows, fit=fit, dev=y - fit, r2=1 - e.var() / y[a:b].var(), q=q)
