"""What a series is like before it is forecast: features, predictability, season, chaos, leading series.

Developed by Dr Merwan Roudane (merwanroudane920@gmail.com, https://github.com/merwanroudane).
"""
import numpy as np
import pandas as pd
from numba import njit
from scipy import stats
from . import arima as am, desc
from .base import ModelError
from .decomp import perm
from .fc import guerrero, seastest, strength
from .pretest import entropy, stationary


def _acf(x, m):
    x = x - x.mean()
    v = x @ x
    return np.array([x[k:] @ x[:len(x) - k] / v for k in range(1, m + 1)]) if v > 0 else np.zeros(m)


def features(y, s=1):
    """About thirty numbers that describe a series (Kang, Hyndman and Smith-Miles 2017; Montero-Manso et al. 2020)."""
    y = np.asarray(y, float)
    n = len(y)
    z = (y - y.mean()) / (y.std() or 1)
    d1, d2 = np.diff(z), np.diff(z, 2)
    ft, fs = strength(y, s)
    a, b, c = _acf(z, 10), _acf(d1, 10), _acf(d2, 10)
    t = np.arange(n)
    P = np.column_stack([np.ones(n), (t - t.mean()) / t.std(), ((t - t.mean()) / t.std()) ** 2])
    P[:, 2] -= P[:, 2].mean()
    be = np.linalg.lstsq(P, z, rcond=None)[0]
    w = max(s, 10)
    k = n // w
    B = z[:k * w].reshape(k, w) if k >= 2 else z[None]
    r = np.array([z[i:i + w].mean() for i in range(n - w + 1)])
    v = np.array([z[i:i + w].var() for i in range(n - w + 1)])
    pac = am_pacf(z, 5)
    e = z[1:] - a[0] * z[:-1]
    ar = _acf(e ** 2, min(12, n // 5))
    return {"Length": n, "Strength of the trend": ft, "Strength of the season": fs, "Linearity": be[1] * np.sqrt(n), "Curvature": be[2] * np.sqrt(n), "Predictability from the spectrum, %": entropy(stationary(y, s)[0]),
            "Permutation entropy": perm(y), "First autocorrelation": a[0], "Sum of 10 squared autocorrelations": (a ** 2).sum(), "First autocorrelation of the changes": b[0], "Same sum for the changes": (b ** 2).sum(), "Same sum for the second changes": (c ** 2).sum(),
            "Seasonal autocorrelation": _acf(z, s)[-1] if s > 1 and n > 2 * s else 0., "Sum of 5 squared partial autocorrelations": (pac ** 2).sum(), "Differences needed": am.ndiffs(y)[0], "Seasonal differences needed": am.nsdiffs(y, s)[0] if s > 1 and n > 3 * s else 0,
            "Scaling exponent (0.5: random walk)": hurst(y), "Stability (variance of the block means)": B.mean(1).var(), "Lumpiness (variance of the block variances)": B.var(1).var(), "Largest shift of the level": np.abs(r[w:] - r[:-w]).max() if len(r) > w else 0., "Largest shift of the variance": np.abs(v[w:] - v[:-w]).max() if len(v) > w else 0.,
            "Flat spots": flat(z), "Crossings of the median": int((np.diff((z > np.median(z)).astype(int)) != 0).sum()), "ARCH effect (R² of squared errors)": arch(e), "Sum of autocorrelations of squared errors": (ar ** 2).sum(), "Nonlinearity (Teräsvirta, per period)": nonl(z), "Skewness": stats.skew(y), "Kurtosis": stats.kurtosis(y, fisher=False), "Spikiness (influence of single values)": spike(z), "λ of Box and Cox": guerrero(y, s) if (y > 0).all() else np.nan, "Zeros, share": float((y == 0).mean())}


def am_pacf(z, m):
    r = np.r_[1., _acf(z, m)]
    out = []
    for k in range(1, m + 1):
        R = r[np.abs(np.subtract.outer(np.arange(k), np.arange(k)))]
        out.append(np.linalg.lstsq(R, r[1:k + 1], rcond=None)[0][-1])
    return np.array(out)


def hurst(y):
    """Detrended fluctuation analysis of the changes: 0.5 for a random walk, near 0 when the level returns quickly."""
    from .wave import dfa
    try:
        r = dfa(np.diff(y))
        s_, F = np.asarray(r[0], float).ravel(), np.asarray(r[1], float)
        F = F.reshape(len(s_), -1)[:, 0] if F.size >= len(s_) else F.ravel()
        return float(np.polyfit(np.log(s_), np.log(F), 1)[0])
    except Exception:
        return np.nan


def flat(z):
    q = np.digitize(z, np.quantile(z, np.arange(.1, 1, .1)))
    c = np.flatnonzero(np.diff(q) != 0)
    return int(np.diff(np.r_[-1, c, len(q) - 1]).max())


def arch(e, m=4):
    v = e ** 2
    if len(v) < 20:
        return np.nan
    X = np.column_stack([np.ones(len(v) - m)] + [v[m - i:-i] for i in range(1, m + 1)])
    r = v[m:] - X @ np.linalg.lstsq(X, v[m:], rcond=None)[0]
    return float(1 - r.var() / v[m:].var())


def nonl(z):
    try:
        for r in desc.linearity(z, 1)[0]:
            if r["name"].startswith("Ter"):
                return float(r["stat"]) / len(z)
    except Exception:
        pass
    return np.nan


def spike(z):
    n, m, v = len(z), z.mean(), z.var(ddof=1)
    d = (z - m) ** 2
    return float(np.var((v * (n - 1) - d * n / (n - 1)) / (n - 2)))


# ==================================================================== predictability
@njit(cache=True)
def _match(x, m, r):
    n = len(x)
    A = B = 0
    C = np.zeros(n - m + 1)
    D = np.zeros(n - m)
    for i in range(n - m + 1):
        for j in range(n - m + 1):
            ok = True
            for k in range(m):
                if abs(x[i + k] - x[j + k]) > r:
                    ok = False
                    break
            if ok:
                C[i] += 1
                if i < n - m and j < n - m:
                    if j > i:
                        B += 1
                    if abs(x[i + m] - x[j + m]) <= r:
                        D[i] += 1
                        if j > i:
                            A += 1
    return A, B, C, D


def sampen(x, m=2, r=.2):
    """Sample entropy and approximate entropy."""
    x = np.asarray(x, float)[-3000:]
    A, B, C, D = _match(x, m, r * x.std())
    n = len(x)
    ap = np.log(C / (n - m + 1)).mean() - np.log(np.maximum(D, 1) / (n - m)).mean()
    return (float(-np.log(A / B)) if A and B else np.nan), float(ap)


def variance_ratio(y, ks=(2, 4, 8, 16), log=False):
    """Lo and MacKinlay (1988), robust to a changing variance; and the joint test of Chow and Denning (1993)."""
    y = np.asarray(y, float)
    x = np.diff(np.log(y) if log else y)
    n, m = len(x), x.mean()
    s1 = ((x - m) ** 2).sum() / (n - 1)
    R = []
    p = np.r_[0, np.cumsum(x)]
    for k in ks:
        if k >= n / 2:
            continue
        w = p[k:] - p[:-k] - k * m
        vr = (w ** 2).sum() / (k * (n - k + 1) * (1 - k / n)) / s1
        d = (x - m) ** 2
        th = sum((2 * (k - j) / k) ** 2 * (d[j:] @ d[:-j]) / d.sum() ** 2 for j in range(1, k))
        z = (vr - 1) / np.sqrt(th)
        R.append((k, vr, z, 2 * stats.norm.sf(abs(z))))
    if R:
        mx = max(abs(r[2]) for r in R)
        R.append(("all", np.nan, mx, 1 - (1 - 2 * stats.norm.sf(mx)) ** len(R)))
    return R


def content(y, s=1, H=12, first=None):
    """Forecast content: gain of a direct autoregression over the mean, by horizon (Galbraith 2003), in the sample and on past dates."""
    z, done, _, _ = stationary(y, s)
    n = len(z)
    H = min(H, max(1, n // 5))
    p = max(1, am.arlag(z)) if hasattr(am, "arlag") else _aicp(z)
    out = []
    for h in range(1, H + 1):
        X = np.column_stack([np.ones(n - p - h + 1)] + [z[p - 1 - i:n - h - i] for i in range(p)])
        Y = z[p + h - 1:]
        b = np.linalg.lstsq(X, Y, rcond=None)[0]
        r2 = 1 - ((Y - X @ b) ** 2).sum() / ((Y - Y.mean()) ** 2).sum()
        k = int(.6 * len(Y))
        a1 = a0 = 0.
        for i in range(k, len(Y), max(1, (len(Y) - k) // 60)):
            j = i - h + 1
            if j < p + 5:
                continue
            c = np.linalg.lstsq(X[:j], Y[:j], rcond=None)[0]
            a1 += (Y[i] - X[i] @ c) ** 2
            a0 += (Y[i] - Y[:j].mean()) ** 2
        out.append((h, r2, 1 - a1 / a0 if a0 > 0 else np.nan))
    return out, p, done


def _aicp(z, mx=12):
    mx = min(mx, len(z) // 6)
    best = (np.inf, 1)
    Y = z[mx:]
    for p in range(1, mx + 1):
        X = np.column_stack([np.ones(len(Y))] + [z[mx - i:-i] for i in range(1, p + 1)])
        e = Y - X @ np.linalg.lstsq(X, Y, rcond=None)[0]
        best = min(best, (len(Y) * np.log(e @ e / len(Y)) + 2 * (p + 1), p))
    return best[1]


# ==================================================================== season
def season_tests(y, s):
    """Is there a season? Rows: test, null, statistic, distribution, p."""
    y = np.asarray(y, float)
    n = len(y)
    z = np.diff(y)
    g = (np.arange(1, n)) % s
    G = [z[g == j] for j in range(s)]
    R = []
    k = stats.kruskal(*G)
    R.append(("Kruskal and Wallis, on the changes", "All seasons alike", k[0], f"χ²({s - 1})", k[1]))
    Y = z[len(z) % s:].reshape(-1, s) if len(z) >= 2 * s else None
    if Y is not None and len(Y) > 1 and s > 2:
        k = stats.friedmanchisquare(*Y.T)
        R.append(("Friedman, on the changes", "All seasons alike", k[0], f"χ²({s - 1})", k[1]))
    try:
        w = np.array([len(v) / v.var(ddof=1) for v in G])
        m = np.array([v.mean() for v in G])
        M = (w * m).sum() / w.sum()
        a = (w * (m - M) ** 2).sum() / (s - 1)
        b = ((1 - w / w.sum()) ** 2 / np.array([len(v) - 1 for v in G])).sum()
        F = a / (1 + 2 * (s - 2) / (s * s - 1) * b)
        d2 = (s * s - 1) / (3 * b)
        R.append(("Welch, on the changes", "Equal means of all seasons", F, f"F({s - 1}, {d2:.0f})", stats.f.sf(F, s - 1, d2)))
    except (ZeroDivisionError, FloatingPointError, ValueError):
        pass
    from .pretest import arres
    D = (g[:, None] == np.arange(1, s)).astype(float)                       # dummies with autoregressive errors
    p = min(3, len(z) // 20 + 1)
    L = np.column_stack([np.ones(len(z) - p)] + [z[p - i:-i] for i in range(1, p + 1)])
    X = np.column_stack([L, D[p:]])
    e0, e1 = (z[p:] - Q @ np.linalg.lstsq(Q, z[p:], rcond=None)[0] for Q in (L, X))
    f = (e0 @ e0 - e1 @ e1) / (s - 1) / (e1 @ e1 / (len(e1) - X.shape[1]))
    R.append((f"F test of seasonal dummies, with {p} lags", "No fixed season", f, f"F({s - 1}, {len(e1) - X.shape[1]})", stats.f.sf(f, s - 1, len(e1) - X.shape[1])))
    r = _acf(z, min(2 * s, len(z) - 2))
    if len(r) >= 2 * s:
        q = 0. if r[s - 1] <= 0 else len(z) * (len(z) + 2) * (r[s - 1] ** 2 / (len(z) - s) + max(r[2 * s - 1], 0) ** 2 / (len(z) - 2 * s))
        R.append(("QS of the seasonal autocorrelations", "No season", q, "χ²(2)", stats.chi2.sf(q, 2)))
    return R


def periods(y, top=6):
    """Candidate season lengths: peaks of the periodogram of the detrended series that are also peaks of the autocorrelations (idea of AUTOPERIOD)."""
    y = np.asarray(y, float)
    n = len(y)
    z = np.diff(y)
    z = z - z.mean()
    N = len(z)
    f = np.fft.rfftfreq(N)[1:]
    I = np.abs(np.fft.rfft(z * np.hanning(N))[1:]) ** 2
    g = I.max() / I.sum()
    m = len(I)
    pg = min(1., m * (1 - g) ** (m - 1))                                     # Fisher's test of the largest peak
    a = _acf(z, N // 2)
    lim = 1.96 / np.sqrt(N)
    C, seen = [], set()
    for i in np.argsort(-I)[:60]:
        p = 1 / f[i]
        if p < 1.8 or p > N / 2.5:
            continue
        lo, hi = max(2, int(p * .9)), min(len(a), int(np.ceil(p * 1.1)) + 1)
        if hi < lo:
            continue
        k = lo + int(np.argmax(a[lo - 1:hi]))
        if a[k - 1] > lim and k not in seen and not any(abs(k - q) <= 1 for q in seen):
            seen.add(k)
            C.append((k, a[k - 1], 100 * I[max(0, i - 1):i + 2].sum() / I.sum()))
    C.sort(key=lambda q: -q[1])
    return C[:top], g, pg, 1 / f, I


# ==================================================================== chaos
@njit(cache=True)
def _corsum(E, r):
    n = len(E)
    c = np.zeros(len(r))
    k = 0
    for i in range(n):
        for j in range(i + 5, n):
            d = 0.
            for m in range(E.shape[1]):
                d = max(d, abs(E[i, m] - E[j, m]))
            k += 1
            for q in range(len(r)):
                if d < r[q]:
                    c[q] += 1
    return c / k


def chaos(x, seed=1):
    """0-1 test of Gottwald and Melbourne, correlation dimension, recurrence measures."""
    x = np.asarray(x, float)[-1500:]
    n = len(x)
    z = (x - x.mean()) / x.std()
    rg = np.random.default_rng(seed)
    N = n // 10
    t = np.arange(1, n + 1)
    K = []
    for c in rg.uniform(np.pi / 5, 4 * np.pi / 5, 100):
        p, q = np.cumsum(z * np.cos(c * t)), np.cumsum(z * np.sin(c * t))
        M = np.array([((p[k:n - N + k] - p[:n - N]) ** 2 + (q[k:n - N + k] - q[:n - N]) ** 2).mean() for k in range(1, N + 1)])
        D = M - z.mean() ** 2 * (1 - np.cos(np.arange(1, N + 1) * c)) / (1 - np.cos(c))
        K.append(np.corrcoef(np.arange(1, N + 1), D)[0, 1])
    K0 = float(np.median(K))
    r = np.geomspace(.1, 2, 14)
    dim, S = [], {}
    for m in range(1, 9):
        E = np.column_stack([z[i:n - 8 + i] for i in range(m)])
        c = _corsum(E, r)
        S[f"{m}"] = c
        i = (c > 1e-3) & (c < .5)
        dim.append(np.polyfit(np.log(r[i]), np.log(c[i]), 1)[0] if i.sum() > 2 else np.nan)
    E = np.column_stack([z[i:n - 2 + i] for i in range(3)])[-600:]
    D = np.abs(E[:, None] - E).max(-1)
    ep = np.quantile(D, .1)
    Rm = D < ep
    L = []
    for k in range(1, len(Rm)):
        d = np.diagonal(Rm, k).astype(int)
        b = np.flatnonzero(np.diff(np.r_[0, d, 0]))
        L += list(b[1::2] - b[::2])
    L = np.array(L) if L else np.array([0])
    lg = L[L >= 2]
    return dict(K=K0, Ks=K, dim=dim, sums=S, r=r, RP=Rm, det=lg.sum() / max(L.sum(), 1), lmax=int(L.max()), lmean=float(lg.mean()) if len(lg) else 0.)


# ==================================================================== leading series
def lead(y, X, names, s=1, m=12, H=1, seed=1):
    """For each candidate: prewhitened cross-correlations, Granger test, mutual information, gain on past dates."""
    n = len(y)
    z, done, _, _ = stationary(y, s)
    c = n - len(z)
    from .acorr import prewhiten
    R, CC, MI = [], {}, {}
    m = min(m, len(z) // 5)
    p = _aicp(z, min(6, len(z) // 10 + 1))
    for j, nm in enumerate(names):
        x0 = X[:, j]
        if np.ptp(x0) < 1e-14:
            continue
        d = am.ndiffs(x0)[0] if len(np.unique(x0)) > 3 else 0
        x = np.diff(x0, d) if d else x0
        k = min(len(z), len(x))
        u, v = x[-k:], z[-k:]
        px = _aicp(u, 6) if np.ptp(u) > 0 else 1                               # the filter of x is applied to both
        P = np.column_stack([np.ones(k - px)] + [u[px - i:-i] for i in range(1, px + 1)])
        b = np.linalg.lstsq(P, u[px:], rcond=None)[0]
        a = u[px:] - P @ b
        V = np.column_stack([v[px - i:-i] for i in range(1, px + 1)])
        w = v[px:] - V @ b[1:]
        w = w - w.mean()
        N = len(a)
        cc = np.array([(a[max(0, -l):N - max(0, l)] @ w[max(0, l):N - max(0, -l)]) / (N * a.std() * w.std() + 1e-300) for l in range(-m, m + 1)])
        CC[nm] = cc
        pos = cc[m + 1:]
        best = int(np.argmax(np.abs(pos))) + 1
        q = max(1, min(p, 4))
        i0 = max(p, q, best)
        Y = v[i0:]
        A = np.column_stack([np.ones(len(Y))] + [v[i0 - i:-i] for i in range(1, p + 1)])
        G = np.column_stack([u[i0 - i:-i] for i in range(1, q + 1)])
        e0 = Y - A @ np.linalg.lstsq(A, Y, rcond=None)[0]
        B_ = np.column_stack([A, G])
        e1 = Y - B_ @ np.linalg.lstsq(B_, Y, rcond=None)[0]
        df = len(Y) - B_.shape[1]
        F = (e0 @ e0 - e1 @ e1) / q / (e1 @ e1 / df)
        lg = max(H, 1)
        if best < lg:
            best2 = lg + int(np.argmax(np.abs(cc[m + lg:]))) if m + lg < len(cc) else lg
        else:
            best2 = best
        i1 = max(p + H - 1, best2)
        Y2 = v[i1:]
        A2 = np.column_stack([np.ones(len(Y2))] + [v[i1 - H + 1 - i:len(v) - H + 1 - i] for i in range(1, p + 1)])
        C2 = np.column_stack([A2, u[i1 - best2:len(u) - best2]])
        k0, s0, s1, f1, f0 = int(.6 * len(Y2)), 0., 0., [], []
        for i in range(k0, len(Y2)):
            t = i - H + 1
            if t < C2.shape[1] + 5:
                continue
            f0.append(Y2[i] - A2[i] @ np.linalg.lstsq(A2[:t], Y2[:t], rcond=None)[0])
            f1.append(Y2[i] - C2[i] @ np.linalg.lstsq(C2[:t], Y2[:t], rcond=None)[0])
        f0, f1 = np.array(f0), np.array(f1)
        g = f0 ** 2 - (f1 ** 2 - (f0 - f1) ** 2)                               # Clark and West
        cw = g.mean() / (g.std(ddof=1) / np.sqrt(len(g))) if len(g) > 5 and g.std() > 0 else np.nan
        mi = [minfo(u[:k - l], v[l:]) for l in range(1, m + 1)]
        MI[nm] = np.array(mi)
        R.append({"Series": nm, "Differences taken": d, "Strongest lead, periods": best, "Correlation there": pos[best - 1], "95% limit": 1.96 / np.sqrt(N), "Granger F": F, "p-value, Granger": float(stats.f.sf(F, q, df)), "Mutual information, largest": max(mi), "Gain in RMSE on past dates, %": 100 * (1 - np.sqrt((f1 ** 2).mean() / (f0 ** 2).mean())) if len(f0) else np.nan, "Clark and West": cw, "p-value, Clark and West": float(stats.norm.sf(cw)) if np.isfinite(cw) else np.nan})
    return pd.DataFrame(R), CC, MI, m, done


def minfo(a, b, k=None):
    k = k or max(3, int(len(a) ** (1 / 3)))
    qa, qb = (np.searchsorted(np.quantile(v, np.linspace(0, 1, k + 1)[1:-1]), v) for v in (a, b))
    J = np.zeros((k, k))
    np.add.at(J, (qa, qb), 1)
    J /= J.sum()
    e = np.outer(J.sum(1), J.sum(0))
    i = J > 0
    return max(0., float((J[i] * np.log(J[i] / e[i])).sum()) - (k - 1) ** 2 / (2 * len(a)))
