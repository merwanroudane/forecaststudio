"""Explosive roots and bubbles: recursive tests, tests robust to a changing variance, other statistics, dates, monitoring, several series.

Developed by Dr Merwan Roudane (merwanroudane920@gmail.com, https://github.com/merwanroudane).
Dates are positions in the series, from zero. A path has one value per period, NaN before the smallest window is complete.
"""
from functools import lru_cache
import numpy as np
from scipy import optimize, stats
from .base import ModelError
from .nbx import jit
from .ur import POOL, out
from .urmore import _bsadf

RW = "random walk"
NM = {"psy": "Phillips-Shi-Yu", "wls": "Weighted least squares", "kp": "Volatility removed", "tt": "Time transformed", "sign": "Signs", "sdm": "Signs, demeaned"}
FULL = {"psy": "Phillips-Shi-Yu, ordinary least squares", "wls": "Weighted least squares (Harvey, Leybourne, Zu 2019)", "kp": "Volatility removed by a kernel (Harvey et al. 2025)",
        "tt": "Time transformed (Kurozumi, Skrobotov, Tsarev 2023)", "sign": "Cumulated signs (Harvey, Leybourne, Zu 2020)", "sdm": "Cumulated signs, demeaned (Harvey, Leybourne, Zu 2020)"}
KIND = {"psy": 0, "kp": 0, "wls": 2, "tt": 1, "sign": 1, "sdm": 1}
MULT = {"norm": "Normal", "rad": "Rademacher", "skew": "Skewed (Hafner 2020)"}


def minw(T):
    return max(int(np.floor(T * (.01 + 1.8 / np.sqrt(T)))), 4)


# ================================================================ recursive statistics
@jit
def scan(y, kind, w, m):
    """t of the lagged level in every window with m or more pairs. kind 0: constant; 1: no constant, level from the first value; 2: as 1, weighted, variance known.
    Returns the path from the first value, the largest over all starts, and the best start."""
    T = len(y)
    f, g, st = np.full(T, np.nan), np.full(T, -np.inf), np.zeros(T, np.int64)
    for j in range(1, T - m + 1):
        n = 0
        sx = sd = xx = xd = dd = 0.0
        for e in range(j, T):
            x = y[e - 1] - y[0]
            d = y[e] - y[e - 1]
            q = w[e] if kind == 2 else 1.0
            n += 1
            sx += x
            sd += d
            xx += q * x * x
            xd += q * x * d
            dd += d * d
            if n < m:
                continue
            if kind == 2:
                t = xd / np.sqrt(xx) if xx > 0 else np.nan
            else:
                a, b, c, k = xx, xd, dd, 1
                if kind == 0:
                    a, b, c, k = xx - sx * sx / n, xd - sx * sd / n, dd - sd * sd / n, 2
                if a <= 1e-12 * xx or a <= 0:
                    continue
                s = (c - b * b / a) / (n - k)
                if s <= 1e-13 * dd:
                    continue
                t = b / np.sqrt(s * a)
            if not np.isfinite(t):
                continue
            if j == 1:
                f[e] = t
            if t > g[e]:
                g[e] = t
                st[e] = j - 1
    for e in range(T):
        if g[e] == -np.inf:
            g[e] = np.nan
    return f, g, st


def path(y, kind, m, p=0, w=None):
    y = np.asarray(y, float)
    if p and kind == 0:
        g, f, st = _bsadf(y - y[0], p, m, False, False)
        return f, g, st
    return scan(y, kind, np.ones(len(y)) if w is None else np.asarray(w, float), m)


def _heads(f, g):
    return f[-1], np.nanmax(f), np.nanmax(g)


# ================================================================ volatility
def spotvol(e, h=None, kern="gaussian"):
    """Kernel estimate of the variance at each date from the squares of e; the bandwidth by leave-one-out when h is None (Harvey, Leybourne and Zu 2019)."""
    T = len(e)
    s, t, e2 = np.arange(2, T + 1) / T, np.arange(1, T + 1) / T, np.asarray(e[1:], float) ** 2
    D = np.abs(s[None] - t[:, None])

    def at(h, out_):
        W = np.exp(-.5 * (D / h) ** 2) if kern == "gaussian" else (D <= h * (1 + 1e-12)).astype(float)
        if out_:
            W[np.arange(1, T), np.arange(T - 1)] = 0
        n = W.sum(1)
        return np.where(n > 0, W @ e2 / np.where(n > 0, n, 1), e2.mean())
    if not h:
        G = np.exp(np.linspace(np.log(1 / (2 * T)), np.log(1 / 6), 10))
        h = G[int(np.argmin([np.mean((e2 - at(b, True)[1:]) ** 2) for b in G]))]
    v = at(h, False)
    if (v <= 0).any():
        raise ModelError("The variance estimate is zero in some periods, because the series does not move there. Use a larger bandwidth.")
    return v, float(h)


def profile(y, h=None, kern="uniform"):
    """Share of the variance accumulated up to each date (Kurozumi, Skrobotov and Tsarev 2023)."""
    x = y - y[0]
    T = len(x) - 1
    d, l = np.diff(x), x[:-1]
    h = h or T ** -.4
    D = (np.arange(T)[None] - np.arange(T)[:, None]) / (T * h)
    W = (np.abs(D) <= 1).astype(float) if kern == "uniform" else np.exp(-.5 * D * D)
    a = W @ (l * l)
    e = d - np.where(a > 0, W @ (l * d) / np.where(a > 0, a, 1), 0) * l
    n = max(2, round(.1 * T))
    c = max(np.std(e[i:i + n + 1], ddof=1) for i in range(max(1, round(.9 * T))) if len(e[i:i + n + 1]) > 1)
    q = np.cumsum(np.where(np.abs(e) >= c * T ** (1 / 7), 0, e) ** 2)
    if q[-1] <= 0:
        raise ModelError("The variance cannot be estimated.")
    return np.r_[0, q / q[-1]], float(h)


def warp(y, h=None, kern="uniform"):
    """The series on the clock of its own variance; position of each new period, and the last new period seen at each date."""
    e, h = profile(y, h, kern)
    T = len(y) - 1
    g = np.interp(np.arange(T + 1) / T, e, np.arange(T + 1) / T)
    i = np.clip(np.round(g * T).astype(int), 0, T)
    return y[i], i, np.searchsorted(i, np.arange(T + 1), side="right") - 1, e, h


def signs(y, dm=False):
    s = np.sign(np.diff(y))
    return np.r_[0, np.cumsum(s - np.cumsum(s) / np.arange(1, len(s) + 1) if dm else s)]


# ================================================================ generated series
def g_walk(T, seed):
    R = np.random.default_rng(seed)
    while True:
        yield np.r_[0, np.cumsum(R.standard_normal(T - 1))]


def g_wild(y, seed, mult="norm"):
    """Harvey, Leybourne, Sollis and Taylor (2016): each change keeps its date and is multiplied by a random draw."""
    R, d = np.random.default_rng(seed), np.diff(y)
    n = len(d)
    while True:
        w = R.standard_normal(n) if mult == "norm" else R.choice([-1., 1.], n) if mult == "rad" else R.standard_normal(n) / np.sqrt(2) + (R.standard_normal(n) ** 2 - 1) / 2
        yield np.r_[0, np.cumsum(w * d)]


def arnull(y, q):
    d = np.diff(y)
    X = np.column_stack([np.ones(len(d) - q)] + [d[q - j:len(d) - j] for j in range(1, q + 1)])
    b = np.linalg.lstsq(X, d[q:], rcond=None)[0]
    return b, d[q:] - X @ b


def arorder(y, mx, ic):
    """Lags of the changes in the regression with a constant and the lagged level, each on its own sample."""
    d, best = np.diff(y), (np.inf, 0)
    for q in range(mx + 1):
        X = np.column_stack([np.ones(len(d) - q), y[q:-1]] + [d[q - j:len(d) - j] for j in range(1, q + 1)])
        e = d[q:] - X @ np.linalg.lstsq(X, d[q:], rcond=None)[0]
        n, k = len(e), X.shape[1] + 1
        v = n * (np.log(2 * np.pi) + np.log(e @ e / n) + 1) + k * (2 if ic == "aic" else np.log(n))
        best = min(best, (v, q))
    return best[1]


def g_ar(y, seed, q=0, T=None):
    """Phillips and Shi (2020): an autoregression of the changes, residuals drawn at random dates times normal draws."""
    b, e = arnull(y, q)
    R, d, n = np.random.default_rng(seed), np.diff(y), (T or len(y)) - 1
    while True:
        u = R.choice(e, n) * R.standard_normal(n)
        if q:
            u[:q] = d[:q]
            for t in range(q, n):
                u[t] += b[1:] @ u[t - q:t][::-1]
        yield np.r_[0, np.cumsum(u)]


def draws(fs, gen, B, cb=None):
    """Every function of the list on the same generated series; one array per function."""
    A, k = [[] for _ in fs], 0
    while k < B:
        L = [next(gen) for _ in range(min(64, B - k))]
        for a, r in zip(A, zip(*POOL.map(lambda z: [f(z) for f in fs], L))):
            a += r
        k += len(L)
        if cb:
            cb(k / B)
    return [np.array(a) for a in A]


def _row(kind, m, p=0, w=None, sg=0):
    def f(z):
        if sg:
            z = signs(z, sg == 2)
        a, g, _ = path(z, kind, m, p, w)
        return np.r_[_heads(a, g), a, g]
    return f


@lru_cache(12)
def mc(kind, T, m, p, B, seed, sg=0):
    return draws([_row(kind, m, p, None, sg)], g_walk(T, seed), B)[0]


def pval(D, s):
    return float((1 + np.sum(D >= s)) / (len(D) + 1))


def cvs(D):
    return np.quantile(D, [.99, .95, .9])


# ================================================================ dates
def episodes(x, c, y, mind):
    """Runs of at least mind periods with the statistic at or above its limit: start, peak of the statistic, peak of the series, end, largest statistic, direction, still open."""
    T = len(x)
    b = np.nan_to_num(x, nan=-np.inf) >= np.nan_to_num(c, nan=np.inf)
    o, i = [], 0
    while i < T:
        if not b[i]:
            i += 1
            continue
        j = i
        while j + 1 < T and b[j + 1]:
            j += 1
        if j - i + 1 >= mind:
            k = i + int(np.nanargmax(x[i:j + 1]))
            o.append(dict(a=i, k=k, peak=i + int(np.argmax(y[i:j + 1])), b=j, stat=float(x[k]), up=bool(y[k] >= y[max(i - 1, 0)]), open=j == T - 1))
        i = j + 1
    return o


def svadf(f, y, mind):
    """Sarkar and Wells (2026): one episode; it starts when the statistic passes log(t)/10 and ends, at least log(T) periods later, when it falls below log(t)/2."""
    T = len(f)
    n = np.arange(1, T + 1)
    lo, hi = np.log(n) / 10, np.log(n) / 2
    r = episodes(f, lo, y, mind)
    if not r:
        return [], lo, hi
    a = r[0]["a"]
    z = [i for i in range(a + int(np.ceil(np.log(T))), T) if f[i] < hi[i]]
    b = z[0] - 1 if z else T - 1
    k = a + int(np.nanargmax(f[a:b + 1]))
    return [dict(a=a, k=k, peak=a + int(np.argmax(y[a:b + 1])), b=b, stat=float(f[k]), up=bool(y[k] >= y[max(a - 1, 0)]), open=not z)], lo, hi


# ================================================================ the family of SADF tests
def family(y, kinds, crit="wild", p=0, m=None, B=499, seed=1, level=95, mind=None, gate=True, mult="norm", q=0, qic="fixed", h=None, union=False, cb=None):
    """Right-tailed ADF, SADF and GSADF for each kind of statistic, with critical values, dates and, for two of them, the union of rejections."""
    y = np.asarray(y, float)
    T = len(y)
    m = m or minw(T)
    if T - p - 1 < m + 3:
        raise ModelError("The smallest window is too long for this series.")
    mind = mind or max(int(round(np.log(T))), 1)
    if union:
        kinds = list(dict.fromkeys(list(kinds) + ["psy", "wls"]))
    O, X, boot = {}, {}, []
    for k in kinds:
        z, w, mm, inf = y, None, m, {}
        if k == "kp":
            v, b = spotvol(np.diff(y), .1 * (T - 1) ** -.25 if not h else h)
            z, mm, inf = np.cumsum(np.diff(y) / np.sqrt(v)), minw(T - 1) if m == minw(T) else m, dict(vol=np.r_[np.nan, v], h=b, series=np.r_[np.nan, np.cumsum(np.diff(y) / np.sqrt(v))])
        if k == "wls":
            v, b = spotvol(np.diff(y), h)
            w, inf = np.r_[1, 1 / v], dict(vol=np.r_[np.nan, v], h=b)
        if k == "tt":
            z, pos, last, eta, b = warp(y, h)
            inf = dict(eta=eta, h=b, pos=pos)
        if k in ("sign", "sdm"):
            z = signs(y, k == "sdm")
            inf = dict(series=z)
        X[k] = (z, w, mm, inf)
        if k == "wls" or k == "psy" and crit != "mc":
            boot.append(k)
    D = {}
    n = len(kinds)
    if boot:
        G = g_wild(y, seed, mult)
        sets = [(boot, G)] if crit != "ar" else [([k for k in boot if k == "wls"], G), (["psy"] if "psy" in boot else [], None)]
        for i, (ks, g) in enumerate(s for s in sets if s[0]):
            if g is None:
                q = q if qic == "fixed" else arorder(y, q, qic)
                g = g_ar(y, seed, q)
            S = [s for s in sets if s[0]]
            for k, a in zip(ks, draws([_row(KIND[k], X[k][2], p if k == "psy" else 0, X[k][1]) for k in ks], g, B, (lambda u, i=i: cb((i + u) / len(S) * .9)) if cb else None)):
                D[k] = a
    for k in kinds:
        z, w, mm, inf = X[k]
        pp = p if k == "psy" else 0
        if k not in D:
            D[k] = mc(KIND[k], len(z), mm, pp, B, seed, {"sign": 1, "sdm": 2}.get(k, 0))
        f, g, st = path(z, KIND[k], mm, pp, w)
        V, d, N = _heads(f, g), D[k], len(z)
        with np.errstate(all="ignore"):
            cf, cg = (np.r_[np.full(mm + pp, np.nan), np.quantile(d[:, 3 + s + mm + pp:3 + s + N], level / 100, axis=0)] for s in (0, N))
        src = "Simulated random walks" if k not in boot else "Bootstrap with an autoregression" if k == "psy" and crit == "ar" else "Wild bootstrap"
        R = [out(f"{a}, {NM[k].lower() if k != 'psy' else 'Phillips-Shi-Yu'}", V[i], pp, cvs(d[:, i]), pval(d[:, i], V[i]), "right", RW, src, draws=d[:, i]) for i, a in enumerate(("Right-tailed ADF", "SADF", "GSADF"))]
        if k == "kp":
            f, g, cf, cg = (np.r_[np.nan, a] for a in (f, g, cf, cg))
            st = np.r_[0, st + 1]
        if k == "tt":
            f, g, cf, cg = (np.where(last >= 0, a[last], np.nan) for a in (f, g, cf, cg))
            st = pos[st[last]]
        q5 = lambda i: V[i] >= np.quantile(d[:, i], level / 100)
        O[k] = dict(tests=R, badf=f, bsadf=g, cf=cf, cg=cg, start=st, m=mm, lag=pp, info=inf, ok=(q5(1), q5(2)), dates_s=episodes(f, cf, y, mind) if q5(1) or not gate else [], dates=episodes(g, cg, y, mind) if q5(2) or not gate else [])
    U = []
    if union:
        for i, a in ((1, "SADF"), (2, "GSADF")):
            x, z = D["psy"][:, i], D["wls"][:, i]
            r = np.quantile(x, .95) / np.quantile(z, .95)
            u, s = np.maximum(x, r * z), max(O["psy"]["tests"][i]["stat"], r * O["wls"]["tests"][i]["stat"])
            U.append(out(f"Union of rejections, {a}", s, None, cvs(u), pval(u, s), "right", RW, "Wild bootstrap, both statistics on the same draws", draws=u, ratio=r))
    return dict(kinds=O, union=U, m=m, mind=mind, B=B, q=q if crit == "ar" else None, level=level)


# ================================================================ other tests
KN = dict(ssu=(2.90, 3.30, 4.20), gssu=(4.83, 5.37, 6.81), ur=(1.16, 1.13, 1.09), gur=(1.11, 1.10, 1.08), cs=(1.62, 1.93, 2.57), gcs=(1.90, 2.20, 2.78),   # Kurozumi and Nishi (2025), 10, 5, 1%
          cssq=(1.19, 1.32, 1.59), cssqi=(-1.21, -1.34, -1.60), gcssq=(1.60, 1.72, 1.98), gcssqi=(-1.62, -1.72, -1.97))
OTH = {"cs": "CUSUM", "gcs": "CUSUM, all starts", "cssq": "CUSUM of squares", "gcssq": "CUSUM of squares, all starts", "ssu": "SSU, stochastic root", "gssu": "GSSU, stochastic root, all starts",
       "ur": "Union of SADF and SSU", "gur": "Union of GSADF and GSSU", "lbi": "Locally best invariant", "qt": "Quantile unit root"}


def cusums(y):
    """Paths of the four statistics; the two on squares have an upper and a lower path."""
    d = np.diff(y)
    n = len(d)
    a = np.r_[0, np.cumsum(d)] / np.sqrt(np.sum(d * d))
    s = d * d
    b = np.r_[0, np.cumsum(s) - np.arange(1, n + 1) / n * s.sum()] / np.sqrt(np.sum(s * s) - n * s.mean() ** 2)
    lo, hi = np.minimum.accumulate, np.maximum.accumulate
    N = np.r_[np.nan]
    return {"cs": (np.r_[N, a[1:]], None), "gcs": (np.r_[N, a[1:] - lo(a)[:-1]], None), "cssq": (np.r_[N, b[1:]], np.r_[N, b[1:]]), "gcssq": (np.r_[N, b[1:] - lo(b)[:-1]], np.r_[N, b[1:] - hi(b)[:-1]])}


@jit
def ssupath(y, m, dbl):
    """Kurozumi and Nishi (2025): squared changes on the squared lagged level, corrected for the correlation with the ADF regression. dbl: largest over all starts."""
    T = len(y)
    o = np.full(T, np.nan)
    for j in range(1, (T - m if dbl else 1) + 1):
        S = np.zeros(12)
        n = 0
        for e in range(j, T):
            x = y[e - 1]
            d = y[e] - x
            n += 1
            S[0] += x; S[1] += x * x; S[2] += x ** 3; S[3] += x ** 4
            S[4] += d; S[5] += d * d; S[6] += d ** 3; S[7] += d ** 4
            S[8] += d * x; S[9] += d * d * x * x; S[10] += d * x * x; S[11] += x * d * d
            if n < m:
                continue
            a, b = S[1] - S[0] * S[0] / n, S[3] - S[1] * S[1] / n                    # variation of x and of its square
            if a <= 0 or b <= 0:
                continue
            de = (S[8] - S[0] * S[4] / n) / a
            om = (S[9] - S[1] * S[5] / n) / b
            m1, m2 = (S[4] - de * S[0]) / n, (S[5] - om * S[1]) / n
            v1 = (S[5] - m1 * S[4] - de * S[8]) / (n - 2)
            v2 = (S[7] - m2 * S[5] - om * S[9]) / (n - 2)
            if v1 <= 0 or v2 <= 0:
                continue
            c = (S[6] - m2 * S[4] - om * S[10] - m1 * S[5] + n * m1 * m2 + m1 * om * S[1] - de * S[11] + de * m2 * S[0] + de * om * S[2]) / (n - 2)
            r = c / np.sqrt(v1 * v2)
            if abs(r) >= 1:
                continue
            t = (om * np.sqrt(b / v2) - r / np.sqrt(v1) * (S[10] - S[1] / n * S[4]) / np.sqrt(b)) / np.sqrt(1 - r * r)
            if not o[e] >= t:
                o[e] = t
    return o


def gmin(T):
    return max(int(np.floor(T * (-.004 + 2.24 / np.sqrt(T)))), 5)


@jit
def qline(x, z, tau, k):
    """Quantile regression of z on a constant and x: the line turns around one of its points until no turn helps. Returns constant, slope, a point on the line."""
    n = len(x)
    u, w = np.empty(n), np.empty(n)
    a = b = 0.0
    same = 0
    for it in range(200):
        g = tot = 0.0
        c = 0
        for i in range(n):
            v = x[i] - x[k]
            if v == 0:
                continue
            u[c] = (z[i] - z[k]) / v
            w[c] = abs(v)
            g += (tau if v > 0 else 1 - tau) * w[c]
            c += 1
        if c == 0:
            return z[k], 0.0, k
        o = np.argsort(u[:c])
        for i in range(c):
            tot += w[o[i]]
            if tot >= g * (1 - 1e-14):
                break
        nb = u[o[i]]
        same = same + 1 if it and nb == b else 0
        b = nb
        a = z[k] - b * x[k]
        if same == 2:
            break
        r, l = np.inf, k                                                              # the other point of the line becomes the pivot
        for i in range(n):
            if i != k and x[i] != x[k]:
                q = abs(z[i] - a - b * x[i])
                if q < r:
                    r, l = q, i
        k = l
    return a, b, k


@jit
def _qt7(s, q):
    h = (len(s) - 1) * q
    i = int(h)
    return s[i] + (h - i) * (s[min(i + 1, len(s) - 1)] - s[i])


@jit
def qstat(x, z, tau, k):
    """t ratio of the quantile autoregression (Koenker and Xiao 2004), density from a normal kernel at the quantile of the changes."""
    n = len(z)
    s = np.sort(z)
    sd = np.sqrt(np.sum((z - z.mean()) ** 2) / (n - 1))
    iq = (_qt7(s, .75) - _qt7(s, .25)) / 1.34
    h = .9 * (min(sd, iq) if iq > 0 else sd) * n ** -.2
    if h <= 0:
        return np.nan, k
    c, f = _qt7(s, tau), 0.0
    for i in range(n):
        f += np.exp(-.5 * ((c - z[i]) / h) ** 2)
    f /= n * h * np.sqrt(2 * np.pi)
    a, b, k = qline(x, z, tau, k)
    return f / np.sqrt(tau * (1 - tau)) * np.sqrt(np.sum((x - x.mean()) ** 2)) * b, k


@jit
def qpath(y, tau, m, dbl):
    """The statistic on windows of m or more pairs ending at each date; dbl: largest over all starts."""
    T = len(y)
    x, z = y[:-1] - y[0], y[1:] - y[:-1]
    o = np.full(T, np.nan)
    for j in range(0, (T - 1 - m if dbl else 0) + 1):
        k = 0
        for e in range(j + m, T):
            t, k = qstat(x[j:e], z[j:e], tau, k)
            if not o[e] >= t:
                o[e] = t
    return o


def qdelta(y, tau):
    d = np.diff(y)
    return float(np.clip(np.corrcoef(d, tau - (d < np.quantile(d, tau)))[0, 1], -1, 1))


def qbest(y, grid=np.arange(.2, .801, .05)):
    """Quantile with the smallest asymptotic variance."""
    d = np.diff(y)
    n = len(d)
    iq = np.subtract(*np.quantile(d, [.75, .25])) / 1.34
    h = .9 * (min(np.std(d, ddof=1), iq) if iq > 0 else np.std(d, ddof=1)) * n ** -.2
    f = [stats.norm.pdf((np.quantile(d, t) - d) / h).mean() / h for t in grid]
    return float(np.round(grid[int(np.argmin(grid * (1 - grid) / np.square(f)))], 4))


def qcurve(y, t, Q, seed):
    """Statistic and its 1, 5 and 10% critical values at one quantile."""
    d = qdelta(y, t)
    U = d * Q + np.sqrt(1 - d * d) * np.random.default_rng(seed + 1).standard_normal(len(Q))
    return (float(t), qstat(y[:-1] - y[0], np.diff(y), t, 0)[0], *cvs(U), pval(U, qstat(y[:-1] - y[0], np.diff(y), t, 0)[0]))


@jit
def qlimit(e, v, dl, m, dbl):
    """Largest value along the path of the limit of the statistic, built from two independent walks."""
    n = len(e)
    x = np.zeros(n)
    for t in range(1, n):
        x[t] = x[t - 1] + e[t - 1]
    best = -np.inf
    for j in range(0, (n - m if dbl else 0) + 1):
        sx = se = sv = xx = xe = xv = 0.0
        for t in range(j, n):
            sx += x[t]; se += e[t]; sv += v[t]
            xx += x[t] * x[t]; xe += x[t] * e[t]; xv += x[t] * v[t]
            c = t - j + 1
            if c >= m:
                a = xx - sx * sx / c
                best = max(best, (dl * (xe - sx * se / c) + np.sqrt(1 - dl * dl) * (xv - sx * sv / c)) / np.sqrt(a))
    return best


_KEEP = {}


def _null(T, ms, mg, m, B, seed, cb=None):
    k = (T, ms, mg, m, B, seed)
    if k in _KEEP:
        return _KEEP[k]

    def f(z):
        c = cusums(z)
        a, g, _ = path(z, 0, m)
        return np.array([np.nanmax(c["cs"][0]), np.nanmax(c["gcs"][0]), np.nanmax(c["cssq"][0]), np.nanmin(c["cssq"][1]), np.nanmax(c["gcssq"][0]), np.nanmin(c["gcssq"][1]),
                         np.nanmax(ssupath(z, ms, False)), np.nanmax(ssupath(z, mg, True)), np.nanmax(a), np.nanmax(g)])
    r = draws([f], g_walk(T, seed), B, cb)[0]
    while len(_KEEP) > 7:
        _KEEP.pop(next(iter(_KEEP)), None)
    _KEEP[k] = r
    return r


def others(y, which, src="pub", zero=True, tau=None, B=999, seed=1, cb=None):
    """CUSUM statistics, tests with a stochastic root, unions, locally best invariant and quantile tests. zero: the level is measured from the first value."""
    y = np.asarray(y, float)
    T, m, ms, mg = len(y), minw(len(y)), minw(len(y)), gmin(len(y))
    x = y - y[0] if zero else y
    R, P = {}, {}
    N = _null(T, ms, mg, m, B, seed, (lambda u: cb(.9 * u)) if cb else None) if src == "sim" or set(which) & {"ur", "gur"} else None
    if cb:
        cb(.9)
    col = {"cs": 0, "gcs": 1, "ssu": 6, "gssu": 7}
    if set(which) & {"cs", "gcs", "cssq", "gcssq"}:
        P |= {k: v for k, v in cusums(y).items() if k in which}
    if set(which) & {"ssu", "ur"}:
        P["ssu"] = (ssupath(x, ms, False), None)
    if set(which) & {"gssu", "gur"}:
        P["gssu"] = (ssupath(x, mg, True), None)
    pub = "Published, Kurozumi and Nishi (2025)"
    sim = "Simulated for this sample size"
    H = {k: float(np.nanmax(P[k][0])) for k in col if k in P}
    for k in which:
        if k in col:
            d = N[:, col[k]] if src == "sim" else None
            R[k] = out(OTH[k], H[k], None, KN[k][::-1] if d is None else cvs(d), None if d is None else pval(d, H[k]), "right", RW, pub if d is None else sim, **({} if d is None else dict(draws=d)))
        elif k in ("cssq", "gcssq"):
            a, b = float(np.nanmax(P[k][0])), float(np.nanmin(P[k][1]))
            j = 2 if k == "cssq" else 4
            up = KN[k] if src == "pub" else np.quantile(N[:, j], [.95, .975, .995])
            lo = KN[k + "i"] if src == "pub" else np.quantile(N[:, j + 1], [.05, .025, .005])
            pv = None if src == "pub" else min(1., 2 * min(pval(N[:, j], a), pval(-N[:, j + 1], -b)))
            i = a / up[1] >= b / lo[1]                                                     # the side that is closer to its limit, or further beyond it
            R[k] = out(OTH[k] + (", rise" if i else ", fall"), a if i else b, None, np.array(up if i else lo)[::-1], pv, "right" if i else "left", RW + " with constant variance", (pub if src == "pub" else sim) + ", two sides", up=up, lo=lo)
        elif k in ("ur", "gur"):
            f, g, _ = path(y, 0, m)
            a, i, b = (float(np.nanmax(f)), 8, "ssu") if k == "ur" else (float(np.nanmax(g)), 9, "gssu")
            c1, c2 = cvs(N[:, i]), np.array(KN[b][::-1]) if src == "pub" else cvs(N[:, col[b]])
            s = np.maximum(a / c1, H[b] / c2)                                              # one statistic per level, compared with its own constant
            sc = np.array(KN[k][::-1]) if src == "pub" else np.array([np.quantile(np.maximum(N[:, i] / c1[j], N[:, col[b]] / c2[j]), q) for j, q in enumerate((.99, .95, .9))])
            pv = None if src == "pub" else pval(np.maximum(N[:, i] / c1[1], N[:, col[b]] / c2[1]), s[1])
            R[k] = out(OTH[k], s[1], None, np.where(s > 0, sc * s[1] / np.where(s > 0, s, 1), sc), pv, "right", RW, pub if src == "pub" else sim, first=a, c1=c1)
        elif k == "lbi":
            d = np.diff(y)
            s = (y[-1] - y[0]) / np.sqrt(np.sum(d * d))
            R[k] = out(OTH[k], s, None, stats.norm.ppf([.99, .95, .9]), stats.norm.sf(s), "right", RW, "Standard normal")
        elif k == "qt":
            t = tau or qbest(y)
            s, dl = qstat(y[:-1] - y[0], np.diff(y), t, 0)[0], qdelta(y, t)
            Q = mc(0, T, T - 2, 0, max(B, 999), seed)[:, 0]
            U = dl * Q + np.sqrt(1 - dl ** 2) * np.random.default_rng(seed + 1).standard_normal(len(Q))
            R[k] = out(f"{OTH[k]}, τ = {t:g}", s, None, cvs(U), pval(U, s), "right", RW, "Simulated limit", tau=t, delta=dl, draws=U, curve=[qcurve(y, v, Q, seed) for v in np.round(np.arange(.1, .91, .1), 1)])
    if cb:
        cb(1.)
    return dict(tests=R, paths=P, null=N)


# ================================================================ dates from models of the regimes
@jit
def _sums(y, w):
    n = len(y) - 1
    C = np.zeros((n + 1, 6))
    for i in range(n):
        x, d = y[i], y[i + 1] - y[i]
        C[i + 1] = C[i] + w[i] * np.array([1.0, x, x * x, d, d * d, x * d])
    return C


@jit
def _ssr(C, a, b, fit):
    """Pairs a+1..b. fit 0: change equal to an error; 1: constant and lagged level; 2: lagged level only."""
    S = C[b] - C[a]
    if fit == 0:
        return S[4]
    if fit == 2:
        return S[4] - S[5] ** 2 / S[2] if S[2] > 0 else S[4]
    xx = S[2] - S[1] ** 2 / S[0]
    dd = S[4] - S[3] ** 2 / S[0]
    return dd - (S[5] - S[1] * S[3] / S[0]) ** 2 / xx if xx > 0 else dd


@jit
def _hls(y, C, k, model):
    """Smallest sum of squares of one of the four models of Harvey, Leybourne and Sollis (2017)."""
    n = len(y) - 1
    best, B = np.inf, np.zeros(3, np.int64)
    if model == 1:
        for a in range(k, n - k + 1):
            if y[n] > y[a]:
                s = _ssr(C, 0, a, 0) + _ssr(C, a, n, 1)
                if s < best:
                    best = s
                    B[0] = a
    elif model < 4:
        for a in range(k, n - 2 * k + 1):
            for b in range(a + k, n - k + 1):
                if y[b] > y[a] and (model == 2 or y[b] > y[n]):
                    s = _ssr(C, 0, a, 0) + _ssr(C, a, b, 1) + _ssr(C, b, n, 1 if model == 3 else 0)
                    if s < best:
                        best = s
                        B[0], B[1] = a, b
    else:
        for a in range(k, n - 3 * k + 1):
            for b in range(a + k, n - 2 * k + 1):
                if y[b] <= y[a]:
                    continue
                s0 = _ssr(C, 0, a, 0) + _ssr(C, a, b, 1)
                if s0 >= best:
                    continue
                for c in range(b + k, n - k + 1):
                    if y[b] > y[c]:
                        s = s0 + _ssr(C, b, c, 1) + _ssr(C, c, n, 0)
                        if s < best:
                            best = s
                            B[0], B[1], B[2] = a, b, c
    return best, B


HLS = {1: "Random walk, bubble to the end", 2: "Random walk, bubble, random walk", 3: "Random walk, bubble, collapse to the end", 4: "Random walk, bubble, collapse, random walk"}


def hls(y, trim=.05, models=(1, 2, 3, 4)):
    """Model with the smallest BIC and its dates."""
    y = np.asarray(y, float) - y[0]
    n = len(y)
    C, k = _sums(y, np.ones(n - 1)), max(2, int(np.ceil(trim * (n - 1) - 1e-9)))
    F = {}
    for i in models:
        s, b = _hls(y, C, k, i)
        if np.isfinite(s) and s > 0:
            F[i] = (n * np.log(s / n) + (0, 3, 4, 6, 7)[i] * np.log(n), s, [int(v) for v in b[:(0, 1, 2, 2, 3)[i]]])
    if not F:
        return None
    j = min(F, key=lambda i: F[i][0])
    return dict(model=j, breaks=F[j][2], bic={i: v[0] for i, v in F.items()}, ssr={i: v[1] for i, v in F.items()}, all={i: v[2] for i, v in F.items()})


def join(E, gap, ln):
    """Runs that a few quiet periods separate become one, when each is long enough. E: (start, first period after the end)."""
    o = []
    for a, b in E:
        if o and a - o[-1][1] <= gap and o[-1][1] - o[-1][0] >= ln and b - a >= ln and gap:
            o[-1][1] = b
        else:
            o.append([a, b])
    return o


def hlw(y, E, trim=.1, gap=3):
    """Harvey, Leybourne and Whitehouse (2020): the sample is cut between the episodes of a first step, and each part is dated by the models."""
    n = len(y)
    E = join([(e["a"], e["b"] + 1) for e in E], gap, np.log(n))
    o, s = [], 0
    for i, (a, b) in enumerate(E):
        last = i == len(E) - 1
        e = n if last else b + 1 + (E[i + 1][0] - b) // 2                                # length of the part of the series that is used
        if e - s < 12:
            continue
        r = hls(y[s:e], trim, (1, 2, 3, 4) if last else (2, 4))
        if r is None:
            continue
        o.append(dict(model=r["model"], breaks=[s + v for v in r["breaks"]], span=(s, e - 1)))
        s += r["breaks"][-1] if not last else 0
    return o


@jit
def _split(y, w, k):
    n = len(y) - 1
    C = _sums(y, w)
    best, b = np.inf, k
    for i in range(k, n - k + 1):
        s = _ssr(C, 0, i, 2) + _ssr(C, i, n, 2)
        if s < best:
            best = s
            b = i
    return b


def pdc(y, regimes=3, trim=.05, wls=False, h=None, zero=False):
    """Pang, Du and Chong (2021), Kurozumi and Skrobotov (2023): one split after the other, the collapse first. Regressions without a constant."""
    y = np.asarray(y, float) - (y[0] if zero else 0)

    def one(a, b, w):
        n = b - a - 1
        k = max(2, int(np.ceil(trim * n - 1e-9)))
        if n - k <= k:
            raise ModelError("A regime is too short for this trimming.")
        return a + _split(y[a:b], w[a:b - 1], k)

    def fit(w):
        c = one(0, len(y), w)                                                            # number of pairs of the left part
        a = one(0, c, w)
        return [a, c] + ([one(c, len(y), w)] if regimes == 4 else [])
    w = np.ones(len(y) - 1)
    b = fit(w)
    v = None
    if wls:
        e = np.zeros(len(y) - 1)
        for i, j in zip([0] + b, b + [len(y) - 1]):
            x, z = y[i:j], y[i + 1:j + 1]
            e[i:j] = z - x @ z / (x @ x) * x
        v, h = spotvol(e, h)
        b = fit(1 / v)
    return dict(breaks=[i - 1 for i in b], vol=v, h=h)


@jit
def _knp(C, m, k, omit):
    n = len(C) - 1
    V = np.full((m + 2, n + 1), np.inf)
    A = np.zeros((m + 2, n + 1), np.int64)
    for b in range(k, n + 1):
        V[1, b] = _ssr(C, 0, b, 0)
    for j in range(2, m + 2):
        for b in range(n if j == m + 1 else j * k, n + 1):
            for a in range((j - 1) * k, b - k + 1):
                s = V[j - 1, a] + (_ssr(C, a, b, 1) if j % 2 == 0 else _ssr(C, a, b, 0) - (C[a + 1, 4] - C[a, 4] if omit else 0.0))
                if s < V[j, b]:
                    V[j, b] = s
                    A[j, b] = a
    o = np.zeros(m, np.int64)
    b = n
    for j in range(m + 1, 1, -1):
        b = A[j, b]
        o[j - 2] = b
    return o, V[m + 1, n]


def knp(y, m=2, trim=.05, omit=True):
    """Kejriwal, Nguyen and Perron (2025): m dates found together; the first residual after each collapse is left out."""
    y = np.asarray(y, float) - y[0]
    n = len(y) - 1
    k = max(2, int(np.ceil(trim * n - 1e-9)))
    if (m + 1) * k > n:
        raise ModelError("Too many dates for this trimming.")
    b, s = _knp(_sums(y, np.ones(n)), m, k, omit)
    return dict(breaks=[int(v) for v in b], ssr=float(s))


def recovery(y, m, p, B, seed, level, mind):
    """Phillips and Shi (2018): the tests on the series read backwards. Returns the start of the collapse and the return to normal."""
    y = np.asarray(y, float)
    T = len(y)
    f, g, _ = path(y[::-1], 0, m, p)
    D = mc(0, T, m, p, B, seed)
    c = np.r_[np.full(m + p, np.nan), np.quantile(D[:, 3 + T + m + p:], level / 100, axis=0)]
    s = np.nanmax(g)
    t = out("GSADF of the reversed series", s, p, cvs(D[:, 2]), pval(D[:, 2], s), "right", RW, "Simulated random walks")
    r = episodes(g, c, y[::-1], mind) if s >= np.quantile(D[:, 2], level / 100) else []
    if r:
        r = dict(rec=T - 1 - r[0]["a"], col=None if r[0]["open"] else T - 2 - r[0]["b"])
    return dict(test=t, date=r or None, stat=g[::-1], cv=c[::-1])


def root(y, level=95, kind="normal", const=False):
    """Explosive root of one episode with its interval, and the time to double."""
    y = np.asarray(y, float)
    x, z = y[:-1], y[1:]
    n, k = len(x), 1 + const
    if n < k + 3:
        return None
    if const:
        x, z = x - x.mean(), z - z.mean()
    d = z - x
    r = 1 + x @ d / (x @ x)
    e = z - r * x
    se = np.sqrt(e @ e / (n - k) / (x @ x))
    a = 1 - (1 - level / 100) / 2
    w = stats.norm.ppf(a) * se if kind == "normal" else stats.cauchy.ppf(a) * (r * r - 1) / r ** n if r > 1 else np.nan
    dt = lambda v: np.log(2) / np.log(v) if v > 1 else np.inf
    return dict(rho=r, se=se, t=(r - 1) / se, lo=r - w, hi=r + w, n=n, dt=dt(r), dlo=dt(r + w), dhi=dt(r - w))


# ================================================================ monitoring
KZ = {1: ((.6946, 1.0381, 1.6474), (1.3969, 1.8081, 2.5927), (1.9369, 2.3330, 3.0941)), 3: ((1.0299, 1.3330, 1.8978), (1.7088, 2.0737, 2.7677), (2.1315, 2.4944, 3.2136)),
      5: ((1.1308, 1.4255, 1.9735), (1.7988, 2.1480, 2.8276), (2.1794, 2.5369, 3.2616))}               # Kurozumi (2020), table 1: horizon over training; no, 40%, 80% of the starts; 10, 5, 1%
HK = (2, 3, 4, 5, 6, 8, 10)                                                                           # Homm and Breitung (2012), tables 7 and 8: (training, level), whole sample over training
HF = {(100, 90): (3.05, 3.60, 3.93, 4.15, 4.31, 4.48, 4.57), (100, 95): (4.50, 5.14, 5.55, 5.69, 5.89, 6.05, 6.26), (100, 99): (7.76, 8.59, 9.06, 9.48, 9.62, 9.79, 9.99),
      (50, 90): (2.80, 3.33, 3.62, 3.80, 3.96, 4.14, 4.27), (50, 95): (4.19, 4.80, 5.11, 5.34, 5.50, 5.72, 5.81), (50, 99): (7.30, 8.11, 8.43, 8.82, 8.86, 9.25, 9.49),
      (20, 90): (2.49, 3.12, 3.44, 3.65, 3.78, 3.99, 4.12), (20, 95): (3.88, 4.56, 4.86, 5.06, 5.19, 5.38, 5.52), (20, 99): (7.00, 7.84, 8.26, 8.49, 8.66, 9.12, 9.19)}
HC = {(100, 90): (.92, 1.39, 1.62, 1.80, 1.92, 2.08, 2.19), (100, 95): (1.51, 2.14, 2.47, 2.73, 2.88, 3.20, 3.36), (100, 99): (2.86, 3.92, 4.57, 4.94, 5.30, 5.72, 6.02),
      (50, 90): (.87, 1.31, 1.55, 1.70, 1.82, 1.97, 2.06), (50, 95): (1.43, 2.03, 2.34, 2.62, 2.80, 3.03, 3.12), (50, 99): (2.85, 3.87, 4.25, 4.77, 5.03, 5.47, 5.94),
      (20, 90): (.81, 1.18, 1.43, 1.61, 1.75, 1.91, 2.02), (20, 95): (1.27, 1.96, 2.35, 2.53, 2.72, 3.00, 3.13), (20, 99): (2.61, 3.91, 4.49, 4.97, 5.16, 5.52, 5.74)}
BD = {90: 1.64, 95: 1.95, 99: 2.57}                                                                    # Breitung and Diegel (2025), table 1
MON = {"ps": "Phillips-Shi (2020), bootstrap", "k0": "Kurozumi (2020), SADF", "k4": "Kurozumi (2020), GSADF, starts in the first 40%", "k8": "Kurozumi (2020), GSADF, starts in the first 80%", "fluc": "Homm-Breitung (2012), FLUC",
       "cu": "Homm-Breitung (2012), CUSUM", "cuv": "Astill et al. (2023), CUSUM robust to volatility", "lbi": "Breitung-Diegel (2025), LBI", "qw": "Wu, Shi, Wu (2025), quantile, one start", "qs": "Wu, Shi, Wu (2025), quantile, all starts"}


def _near(v, g):
    return min(g, key=lambda a: abs(a - v))


def _onesided(d, N, kern="gaussian"):
    """Variance at each date from the last N + 1 squared changes."""
    w = np.exp(-.5 * (np.arange(N + 1) / N) ** 2) if kern == "gaussian" else np.ones(N + 1)
    v = np.convolve(d * d, w / w.sum())[:len(d)]
    v[:N] = 1
    return v


@jit
def _band(y, n, k):
    """Largest ADF t, with a constant, over the first k starts, for the windows that end after period n."""
    T = len(y)
    o = np.full(T, np.nan)
    for j in range(1, k + 1):
        c = 0
        sx = sd = xx = xd = dd = 0.0
        for e in range(j, T):
            x, d = y[e - 1] - y[0], y[e] - y[e - 1]
            c += 1
            sx += x; sd += d; xx += x * x; xd += x * d; dd += d * d
            if e < n:
                continue
            a, b = xx - sx * sx / c, xd - sx * sd / c
            t = b / np.sqrt((dd - sd * sd / c - b * b / a) / (c - 2) * a)
            if not o[e] >= t:
                o[e] = t
    return o


def monitor(y, n, which, level=95, m=None, p=0, B=499, seed=1, q=0, qic="fixed", fin=True, N=20, kern="gaussian", cbar=0., tau=.5, qb="boot", cb=None):
    """Statistics after the first n periods against limits that hold for the whole period of monitoring. Returns statistic, limit, first alarm for each."""
    y = np.asarray(y, float)
    T = len(y)
    m, i = m or minw(T), {90: 0, 95: 1, 99: 2}[level]
    if n < m + p + 3 or T - n < 3:
        raise ModelError("The training part must be longer than the smallest window, and at least three periods must follow it.")
    t = np.arange(1, T + 1)
    after = t > n
    s1, d, R = _near((T - n) / n, (1, 3, 5)), np.diff(y), {}
    look = lambda A: A[(_near(n, (20, 50, 100)), level)][HK.index(_near(T / n, HK))]
    for j, k in enumerate(which):
        if cb:
            cb(j / len(which))
        c2 = (lambda u, j=j: cb((j + u) / len(which))) if cb else None
        a, note = after, ""
        if k == "ps":
            x = y[:n]
            q_ = q if qic == "fixed" else arorder(x, q, qic)
            D = draws([lambda z: np.array([np.nanmax(path(z, 0, m, p)[1])])], g_ar(x, seed, q_), B, c2)[0]
            s, c = path(y, 0, m, p)[1], np.full(T, np.quantile(D, level / 100))
            note = f"Bootstrap of the training part, {B} draws, {q_} lags"
        elif k == "k0":
            s, c = path(y, 0, m, p)[0], np.full(T, KZ[s1][0][i])
            note = f"Table 1, horizon {s1} times the training"
        elif k in ("k4", "k8"):
            z, (u, v, w), r = (.4, (.76, .02, .34), 1) if k == "k4" else (.8, (.73, .03, .90), 2)
            s = _band(y, n, max(int(np.floor(n * z)), 1))
            c = KZ[s1][r][i] * (u + v * np.log(w + np.maximum(t - n, 0) / n))
            note = f"Table 1, horizon {s1} times the training"
        elif k in ("fluc", "cu", "cuv"):
            b = look(HF) if k == "fluc" else look(HC) if fin else {90: None, 95: 4.6, 99: None}[level]
            if b is None:
                b = _csw(level)
            with np.errstate(all="ignore"):
                c = np.sqrt(b + np.log(t / n))
            if k == "fluc":
                s = path(y, 1, max(m, 4))[0]                                              # no constant, level measured from the first value
            else:
                c = c * np.sqrt(t)
                if k == "cu":
                    s = np.r_[np.nan, (y[1:] - y[n - 1]) / np.sqrt(np.cumsum(d * d) / t[:-1])]
                else:
                    if n <= N:
                        raise ModelError("The training part must be longer than the window of the variance.")
                    x = np.r_[0, np.cumsum(d / np.sqrt(_onesided(d, N, kern)))]
                    s = x - x[n - 1]
            note = f"Constant {b:.2f}, " + ("finite-sample table" if fin or k == "fluc" else "asymptotic bound")
        elif k == "lbi":
            M = T - n
            r = np.arange(1, M + 1) / M
            w = np.full(M, M ** -.5) if not cbar else np.sqrt(2 * cbar / M) / np.sqrt(np.exp(2 * cbar) - 1) * np.exp(cbar * r)
            s = np.r_[np.full(n, np.nan), np.cumsum(w * d[n - 1:]) / np.sqrt(np.mean(d[:n - 1] ** 2))]
            c, note = np.full(T, BD[level]), "Table 1"
        else:
            dbl = k == "qs"
            if dbl and T > 700:
                raise ModelError("The quantile statistic with all starts needs too long beyond 700 periods. Restrict the periods on the data page, or use the version with one start.")
            s, dl = qpath(y, tau, m, dbl), qdelta(y[:n], tau)
            G = np.random.default_rng(seed)
            if qb == "boot":
                e = d[:n - 1] - d[:n - 1].mean()
                D = np.concatenate(draws([lambda z: np.array([np.nanmax(qpath(z, tau, m, dbl)[n:])])], (np.r_[0, np.cumsum(G.choice(e, T - 1))] for _ in iter(int, 1)), B, c2)[0])
                note = f"Bootstrap of the changes of the training part, {B} draws"
            else:
                D = np.array(list(POOL.map(lambda z: qlimit(z[0], z[1], dl, m, dbl), [G.standard_normal((2, T - 1)) for _ in range(max(B, 499))])))
                note = f"Simulated limit, correlation {dl:.2f}"
            c = np.full(T, np.quantile(D, level / 100))
        z = np.where(a & (s > c))[0]
        R[k] = dict(stat=s, cv=np.where(after, c, np.nan), alarm=int(z[0]) if len(z) else None, share=float(np.mean((s > c)[after])), note=note)
    return R


def _csw(level):
    """Constant of the asymptotic bound of Chu, Stinchcombe and White (1996), one side: 4.6 at 5%."""
    return {90: 3.2189, 99: 7.8240}[level]


# ================================================================ several series
def panel(Y, m, p, ic, mx, B, seed, level, mind, cb=None):
    """Mean over the series of the backward statistics (Pavlidis et al. 2016); the sieve bootstrap draws the residuals of all the series at the same dates."""
    T, N = Y.shape
    if ic != "fixed":
        p = max(arorder(Y[:, j], mx, ic) for j in range(N))
    G = np.column_stack([path(Y[:, j], 0, m, p)[1] for j in range(N)])
    g = G.mean(1)
    F = [arnull(Y[:, j], p + 1) for j in range(N)]
    b, E, d0, n, k = np.array([f[0] for f in F]), np.column_stack([f[1] for f in F]), np.diff(Y, axis=0), T - 1, p + 1
    R = np.random.default_rng(seed)

    def gen():
        while True:
            u = np.empty((n, N))
            u[:k] = d0[:k]
            e = E[R.integers(0, len(E), n - k)]
            for t in range(k, n):
                u[t] = b[:, 0] + e[t - k]
                for j in range(1, k + 1):
                    u[t] += b[:, j] * u[t - j]
            yield np.vstack([np.zeros(N), np.cumsum(u, 0)])
    D = draws([lambda z: np.mean([path(np.ascontiguousarray(z[:, j]), 0, m, p)[1] for j in range(N)], 0)], gen(), B, cb)[0]
    x = np.nanmax(D[:, m + p:], 1)
    c = np.r_[np.full(m + p, np.nan), np.quantile(D[:, m + p:], level / 100, axis=0)]
    s = float(np.nanmax(g))
    ok = s >= np.quantile(x, level / 100)
    return dict(test=out("Panel GSADF", s, p, cvs(x), pval(x, s), "right", "random walks in all the series", "Sieve bootstrap", draws=x), stat=g, each=G, cv=c, dates=episodes(g, c, Y.mean(1), mind) if ok else [], lag=p)


def pc1(Y, std=False):
    X = Y - Y.mean(0)
    if std:
        X = X / X.std(0, ddof=1)
    U, S, V = np.linalg.svd(X, full_matrices=False)
    g = np.sign(V[0].sum()) or 1.
    return X @ V[0] * g, V[0] * g, S ** 2 / np.sum(S ** 2)


@lru_cache(8)
def _pcnull(T, N, m, B, seed, std):
    R = np.random.default_rng(seed)
    return draws([lambda z: _row(0, m)(pc1(z, std)[0])], (np.vstack([np.zeros(N), np.cumsum(R.standard_normal((T - 1, N)), 0)]) for _ in iter(int, 1)), B)[0]


def common(Y, m, B, seed, level, mind, std=False):
    """Chen, Phillips and Shi (2023): the tests on the first principal component; critical values from panels of independent random walks with the same number of series."""
    T, N = Y.shape
    z, L, sh = pc1(Y, std)
    f, g, _ = path(z, 0, m)
    D = _pcnull(T, N, m, B, seed, std)
    c = np.r_[np.full(m, np.nan), np.quantile(D[:, 3 + T + m:], level / 100, axis=0)]
    V = _heads(f, g)
    R = [out(a + ", first component", V[i], 0, cvs(D[:, i]), pval(D[:, i], V[i]), "right", "no common bubble", f"Simulated, {N} independent random walks", draws=D[:, i]) for i, a in enumerate(("Right-tailed ADF", "SADF", "GSADF"))]
    return dict(tests=R, factor=z, load=L, share=sh, stat=g, cv=c, dates=episodes(g, c, z, mind) if V[2] >= np.quantile(D[:, 2], level / 100) else [])


def coexp(y, x, lag=None, K=6, B=999, seed=1):
    """Evripidou, Harvey, Leybourne and Sollis (2022): is y less a multiple of x stationary? The null hypothesis is a common explosive episode."""
    def data(i):
        a, b = max(i, 0), len(y) + min(i, 0)
        return y[a:b], x[a - i:b - i]

    def fit(u, v):
        v = v - v.mean()
        b = v @ (u - u.mean()) / (v @ v)
        e = u - u.mean() - b * v
        return b, e, np.sum(np.cumsum(e) ** 2) / (e @ e) / len(e)
    V = {i: np.mean(fit(*data(i))[1] ** 2) for i in range(-K, K + 1)}
    i = min(V, key=V.get) if lag is None else lag
    u, v = data(i)
    b, e, S = fit(u, v)
    G = np.random.default_rng(seed)
    v0, n = v - v.mean(), len(e)
    Z = G.standard_normal((B, n)) * e
    Z -= Z.mean(1, keepdims=True)
    Z -= np.outer(Z @ v0 / (v0 @ v0), v0)
    D = np.sum(np.cumsum(Z, 1) ** 2, 1) / np.sum(Z * Z, 1) / n
    return dict(test=out("Co-explosive behaviour", S, None, cvs(D), pval(D, S), "right", "common explosive episode", "Wild bootstrap", draws=D), lag=i, b=b, a=u.mean() - b * v.mean(), resid=e, at=max(i, 0), var=V)


def rollar(y, S):
    """Slope of the level on its lag in windows of S periods; the value sits at the last period of the window."""
    o = np.full(len(y), np.nan)
    for e in range(S - 1, len(y)):
        a = y[e - S + 1:e + 1]
        x = a[:-1] - a[:-1].mean()
        o[e] = x @ a[1:] / (x @ x)
    return o


def contagion(y, core, S, d=0, h=None, grid=100):
    """Greenaway-McGrevy and Phillips (2016): kernel regression of the rolling root of y on that of the core series d periods earlier. d None: the delay, 0 to 12, with the smallest mean squared error."""
    T = len(y)
    bj, bc = rollar(y, S), rollar(core, S)
    u, v = bj - np.nanmean(bj), bc - np.nanmean(bc)
    pos = np.arange(1, T + 1)

    def data(d):
        z = np.r_[np.full(d, np.nan), v[:T - d]]
        ok = np.isfinite(u) & np.isfinite(z)
        return u[ok], z[ok], pos[ok]

    def sse(h, a, z, s, full=False):
        W = np.exp(-.5 * ((s[:, None] / T - s[None] / len(s)) / h) ** 2)
        np.fill_diagonal(W, 0)
        with np.errstate(all="ignore"):
            r = a - (a * z) @ W / (z * z @ W) * z
        return np.nansum(r * r) if np.isfinite(r).any() else np.inf

    def one(d):
        a, z, s = data(d)
        M = T - S + 1
        b = h or optimize.minimize_scalar(sse, bounds=(M ** -.5, M ** -.1), args=(a, z, s), method="bounded").x
        return b, sse(b, a, z, s) / len(a)
    C = {i: one(i) for i in (range(min(13, (T - S) // 2)) if d is None else [d])}
    d = min(C, key=lambda i: C[i][1])
    a, z, s = data(d)
    r = np.linspace(0, 1, grid)
    W = np.exp(-.5 * ((s[:, None] / T - r[None]) / C[d][0]) ** 2)
    with np.errstate(all="ignore"):
        D = (a * z) @ W / (z * z @ W)
    return dict(delta=D, r=r, h=float(C[d][0]), d=d, crit={i: c[1] for i, c in C.items()}, by=bj, bc=bc, S=S, first=(s[0] - 1) / (T - 1))
