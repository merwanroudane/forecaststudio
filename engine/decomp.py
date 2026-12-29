"""Decompositions of a series into parts: classical, STL, several seasons, SSA, empirical modes, variational modes, wavelets, filters.

Developed by Dr Merwan Roudane (merwanroudane920@gmail.com, https://github.com/merwanroudane).
"""
import numpy as np
import pandas as pd
from numba import njit
from .base import ModelError

KINDS = {"classic": "Classical, moving averages", "stl": "STL (loess)", "mstl": "Several seasons (MSTL)", "ssa": "Singular spectrum analysis (SSA)", "emd": "Empirical modes (EMD)", "eemd": "Ensemble EMD (EEMD)", "ceemdan": "CEEMDAN", "vmd": "Variational modes (VMD)", "ewt": "Empirical wavelets (EWT)", "modwt": "Wavelets, multiresolution (MODWT)", "hp": "Trend and cycle (HP filter)", "ham": "Trend and cycle (Hamilton)"}


def classical(y, s, mult=False):
    from statsmodels.tsa.seasonal import seasonal_decompose
    r = seasonal_decompose(y, model="multiplicative" if mult else "additive", period=s, extrapolate_trend="freq")
    return {"Trend": np.asarray(r.trend), "Season": np.asarray(r.seasonal), "Rest": np.asarray(r.resid)}


def stl(y, s, robust=True, win=None):
    from statsmodels.tsa.seasonal import STL
    w = win or 7
    w += w % 2 == 0
    r = STL(y, period=s, seasonal=max(w, 7), robust=robust).fit()
    return {"Trend": np.asarray(r.trend), "Season": np.asarray(r.seasonal), "Rest": np.asarray(r.resid)}


def mstl(y, ps):
    from statsmodels.tsa.seasonal import MSTL
    ps = sorted({int(p) for p in ps if 1 < p < len(y) / 2})
    if not ps:
        raise ModelError("Several seasons need at least two full cycles of each.")
    r = MSTL(y, periods=ps).fit()
    S = np.asarray(r.seasonal).reshape(len(y), -1)
    return {"Trend": np.asarray(r.trend)} | {f"Season of length {p}": S[:, j] for j, p in enumerate(ps)} | {"Rest": np.asarray(r.resid)}


def ssa(y, L=None, k=6, group=True):
    """Leading components of the trajectory matrix; pairs with the same frequency are joined."""
    n = len(y)
    L = L or min(n // 2, 200)
    L = max(2, min(L, n // 2))
    X = np.lib.stride_tricks.sliding_window_view(y, L)
    w, U = np.linalg.eigh(X.T @ X)
    o = np.argsort(-w)[:k]
    w0 = w.sum()
    C = []
    for j in o:
        A = np.outer(X @ U[:, j], U[:, j])
        s_, c = np.zeros(n), np.zeros(n)
        for i in range(L):
            s_[i:i + len(A)] += A[:, i]
            c[i:i + len(A)] += 1
        C.append(s_ / c)
    shares = w[o] / w0
    names, out, used = [], {}, set()
    for a in range(len(C)):
        if a in used:
            continue
        v = C[a].copy()
        t = [a]
        if group:
            for b in range(a + 1, min(a + 2, len(C))):
                if b not in used and abs(shares[a] - shares[b]) < .15 * shares[a] and abs(freq(C[a]) - freq(C[b])) < .01 and freq(C[a]) > .5 / n * 2:
                    v += C[b]
                    t.append(b)
                    used.add(b)
        out["Component " + " + ".join(str(q + 1) for q in t)] = v
    out["Rest"] = y - sum(out.values())
    return out


def freq(x):
    """Main frequency, cycles per period."""
    x = x - x.mean()
    f = np.abs(np.fft.rfft(x * np.hanning(len(x)))) ** 2
    return float(np.sum(np.fft.rfftfreq(len(x)) * f) / max(f.sum(), 1e-300))


@njit(cache=True)
def _spl(x, y, n):
    """Natural cubic spline through (x, y), read at 0..n-1."""
    m = len(x)
    if m < 3:
        s = (y[-1] - y[0]) / (x[-1] - x[0]) if m == 2 else 0.
        return y[0] + s * (np.arange(n) - x[0])
    h = np.diff(x)
    c, d, M = np.zeros(m), np.zeros(m), np.zeros(m)
    for i in range(1, m - 1):
        a = h[i - 1]
        b = 2 * (h[i - 1] + h[i]) - a * c[i - 1]
        c[i] = h[i] / b
        d[i] = (6 * ((y[i + 1] - y[i]) / h[i] - (y[i] - y[i - 1]) / h[i - 1]) - a * d[i - 1]) / b
    for i in range(m - 2, 0, -1):
        M[i] = d[i] - c[i] * M[i + 1]
    out = np.empty(n)
    k = 0
    for t in range(n):
        while k < m - 2 and t > x[k + 1]:
            k += 1
        u, v = x[k + 1] - t, t - x[k]
        out[t] = M[k] * u ** 3 / (6 * h[k]) + M[k + 1] * v ** 3 / (6 * h[k]) + (y[k] / h[k] - M[k] * h[k] / 6) * u + (y[k + 1] / h[k] - M[k + 1] * h[k] / 6) * v
    return out


@njit(cache=True)
def _env(z, sg):
    """Envelope of the maxima of sg*z, with the two outer extremes mirrored at each end (Rilling et al. 2003)."""
    n = len(z)
    p = [q for q in range(0)]
    t = 1
    while t < n - 1:
        if sg * z[t] > sg * z[t - 1]:
            e = t
            while e < n - 1 and z[e + 1] == z[t]:
                e += 1
            if e < n - 1 and sg * z[e + 1] < sg * z[t]:
                p.append((t + e) // 2)
            t = e + 1
        else:
            t += 1
    m = len(p)
    if m < 2:
        return m, z
    X, Y = np.empty(m + 4), np.empty(m + 4)
    for i in range(m):
        X[i + 2], Y[i + 2] = p[i], z[p[i]]
    X[1], Y[1], X[0], Y[0] = -p[0], z[p[0]], -p[1], z[p[1]]
    e = 2 * (n - 1)
    X[m + 2], Y[m + 2], X[m + 3], Y[m + 3] = e - p[-1], z[p[-1]], e - p[-2], z[p[-2]]
    return m, _spl(X, Y, n)


@njit(cache=True)
def _sift(x, it=10, tol=.05):
    """First mode of x; False when x has too few extremes."""
    h = x.copy()
    for q in range(it):
        a, u = _env(h, 1.)
        b, l = _env(h, -1.)
        if a < 2 or b < 2:
            return q > 0, h
        m = (u + l) / 2
        h = h - m
        if (m @ m) < tol * tol * (h @ h):
            break
    return True, h


@njit(cache=True)
def _emd(x, mx):
    M = np.zeros((mx, len(x)))
    r = x.copy()
    k = 0
    while k < mx:
        ok, h = _sift(r)
        if not ok:
            break
        M[k] = h
        r = r - h
        k += 1
    return k, M, r


@njit(cache=True)
def _eemd(z, W, eps, mx):
    A = np.zeros((mx, len(z)))
    for i in range(len(W)):
        k, M, r = _emd(z + eps * W[i], mx)
        A += M
    return A / len(W)


@njit(cache=True)
def _ceemdan(z, W, eps, mx):
    """Improved complete ensemble EMD with adaptive noise (Colominas, Schlotthauer and Torres 2014)."""
    I, n = W.shape
    N = np.zeros((I, mx, n))
    for i in range(I):
        k, M, r = _emd(W[i], mx)
        N[i] = M
        N[i] /= max(M[0].std(), 1e-12)
    out = np.zeros((mx, n))
    r = z.copy()
    j = 0
    while j < mx:
        a, u = _env(r, 1.)
        b, l = _env(r, -1.)
        if a < 2 or b < 2:
            break
        g = np.zeros(n)
        s = eps * r.std()
        for i in range(I):
            w = r + s * N[i, j]
            ok, h = _sift(w)
            g += w - h if ok else w
        g /= I
        out[j] = r - g
        r = g
        j += 1
    return j, out, r


def emd(y, kind="ceemdan", trials=60, eps=.2, mx=8, seed=1):
    """Empirical mode decomposition of Huang et al. (1998); ensemble (Wu and Huang 2009); complete ensemble with adaptive noise."""
    y = np.asarray(y, float)
    s = y.std() or 1.
    z = (y - y.mean()) / s
    W = np.random.default_rng(seed).standard_normal((trials, len(z)))
    if kind == "emd":
        k, M, r = _emd(z, mx)
        M = M[:k]
    elif kind == "eemd":
        M = _eemd(z, W, eps, mx)
        M = M[np.abs(M).max(1) > 1e-10]
        r = z - M.sum(0)
    else:
        k, M, r = _ceemdan(z, W, eps, mx)
        M = M[:k]
    return {f"Mode {j + 1}": M[j] * s for j in range(len(M))} | {"Rest": r * s + y.mean()}


def vmd(y, K=5, alpha=2000., tau=0., tol=1e-7, it=500):
    """Variational mode decomposition of Dragomiretskiy and Zosso (2014)."""
    f = np.asarray(y, float)
    m0 = f.mean()
    f = f - m0
    n = len(f)
    g = np.concatenate([f[:n // 2][::-1], f, f[-(n - n // 2):][::-1]])
    T = len(g)
    w = np.arange(T) / T - .5
    F = np.fft.fftshift(np.fft.fft(g))
    F[:T // 2] = 0
    u = np.zeros((K, T), complex)
    om = .5 / K * np.arange(K)
    lam = np.zeros(T, complex)
    tot = np.zeros(T, complex)
    h = T // 2
    for _ in range(it):
        ch = 0.
        for k in range(K):
            tot -= u[k]
            v = (F - tot - lam / 2) / (1 + alpha * (w - om[k]) ** 2)
            ch += (np.abs(v - u[k]) ** 2).sum() / T
            u[k] = v
            tot += v
            p = np.abs(v[h:]) ** 2
            om[k] = (w[h:] @ p) / max(p.sum(), 1e-300)
        lam += tau * (tot - F)
        if ch < tol * (np.abs(F) ** 2).sum() / T:
            break
    out = {}
    for j, k in enumerate(np.argsort(om)):
        U = np.zeros(T, complex)
        U[h:] = u[k][h:]
        U[1:h + 1][::-1] = np.conj(u[k][h:]) if T % 2 == 0 else np.conj(u[k][h:][:h])
        U[0] = np.conj(U[-1])
        out[f"Mode {j + 1}"] = np.real(np.fft.ifft(np.fft.ifftshift(U)))[n // 2:n // 2 + n]
    out["Mode 1"] = out["Mode 1"] + m0
    r = f + m0 - sum(out.values())
    if r.std() > 1e-8 * max(f.std(), 1e-300):
        out["Rest"] = r
    return out


def ewt(y, K=5):
    """Empirical wavelets of Gilles (2013): borders at the lowest points between the largest peaks of the spectrum."""
    f = np.asarray(y, float)
    m0, n = f.mean(), len(f)
    z = np.concatenate([(f - m0)[::-1], f - m0, (f - m0)[::-1]])                     # mirror
    N = len(z)
    F = np.fft.rfft(z)
    a = np.abs(F)
    a = np.convolve(np.pad(a, 3, mode="edge"), np.ones(7) / 7, "valid")
    pk = [i for i in range(1, len(a) - 1) if a[i] >= a[i - 1] and a[i] > a[i + 1]]
    keep = []
    for i in sorted(pk, key=lambda i: -a[i]):                                # peaks of one cycle that the mirror splits count once
        if len(keep) < K and all(abs(i - j) > max(6, .02 * len(a)) for j in keep):
            keep.append(i)
    pk = sorted(keep)
    b = [p + int(np.argmin(a[p:q])) for p, q in zip(pk[:-1], pk[1:])]
    w = np.arange(len(a)) / (len(a) - 1) * np.pi
    B = [w[i] for i in b]
    if not B:
        return {"Mode 1": f}
    ed = np.r_[0, B, np.pi]
    gm = min((ed[i + 1] - ed[i]) / (ed[i + 1] + ed[i]) for i in range(1, len(ed) - 1)) * .9 if len(ed) > 2 else .5
    gm = float(np.clip(gm, 1e-3, .9))
    be = lambda x: np.where(x <= 0, 0, np.where(x >= 1, 1, x ** 4 * (35 - 84 * x + 70 * x ** 2 - 20 * x ** 3)))
    low = lambda c: np.where(w <= (1 - gm) * c, 1., np.where(w >= (1 + gm) * c, 0., np.cos(np.pi / 2 * be((w - (1 - gm) * c) / (2 * gm * c)))))
    H = [low(B[0])]
    for i in range(len(B)):
        up = np.sqrt(np.maximum(1 - low(B[i]) ** 2, 0))
        H.append(up * (low(B[i + 1]) if i + 1 < len(B) else 1.))
    out = {f"Mode {j + 1}": np.fft.irfft(F * h * h, N)[n:2 * n] for j, h in enumerate(H)}
    out["Mode 1"] = out["Mode 1"] + m0
    r = f - sum(out.values())
    if r.std() > 1e-8 * max(f.std(), 1e-300):
        out["Rest"] = r
    return out


def modwt(y, w="sym4", J=4):
    from . import wave
    J = min(J, wave.maxlevel(len(y), w)) or 1
    M = np.asarray(wave.mra(wave.modwt(np.asarray(y, float)[:, None], w, J), w))
    M = M.reshape(M.shape[0], -1) if M.ndim == 3 and M.shape[-1] == 1 else np.squeeze(M)
    if M.shape[0] == len(y):
        M = M.T
    return {f"Detail {j + 1}, cycles of {2 ** (j + 1)} to {2 ** (j + 2)} periods": M[j] for j in range(J)} | {f"Smooth, longer than {2 ** (J + 1)} periods": M[J]}


def run(y, kind, s=1, k=5, seed=1, trials=60, mult=False, extra=()):
    y = np.asarray(y, float)
    n = len(y)
    if kind in ("classic", "stl") and (s < 2 or n < 2 * s + 1):
        raise ModelError("This decomposition needs a season and at least two full cycles.")
    if kind == "classic":
        return classical(y, s, mult)
    if kind == "stl":
        return stl(y, s)
    if kind == "mstl":
        return mstl(y, [s, *extra])
    if kind == "ssa":
        return ssa(y, None, k)
    if kind in ("emd", "eemd", "ceemdan"):
        return emd(y, kind, trials, seed=seed, mx=max(k, 2))
    if kind == "vmd":
        return vmd(y, k)
    if kind == "ewt":
        return ewt(y, k)
    if kind == "modwt":
        return modwt(y, "sym4", k)
    from . import desc
    if kind == "hp":
        t = desc.hp(y, 1600 * (max(s, 1) / 4) ** 4 if s > 1 else 100)
        t = t[0] if isinstance(t, tuple) else t
        return {"Trend": t, "Cycle": y - t}
    c = desc.hamilton(y, 2 * max(s, 1), max(s, 1))
    c = c[0] if isinstance(c, tuple) else c
    c = np.r_[np.full(n - len(c), np.nan), c] if len(c) < n else c
    if np.nanmean(np.abs(c)) > .5 * np.nanmean(np.abs(y)):
        c = y - c
    return {"Trend": y - c, "Cycle": c}


def table(y, C):
    """Share of the variance, main period, disorder and link with the series, component by component."""
    from .pretest import entropy
    v = np.nanvar(y)
    R = []
    for n, x in C.items():
        i = np.isfinite(x)
        f = freq(x[i])
        R.append({"Component": n, "Std. deviation": np.std(x[i]), "Variance, % of the series": 100 * np.var(x[i]) / v, "Correlation with the series": np.corrcoef(x[i], y[i])[0, 1] if np.std(x[i]) > 0 else np.nan, "Mean period length": 1 / f if f > 0 else np.nan, "Predictability from the spectrum, %": entropy(x[i]) if np.std(x[i]) > 0 else np.nan, "Permutation entropy, 0 to 1": perm(x[i])})
    return pd.DataFrame(R)


def perm(x, m=4, tau=1):
    """Permutation entropy of Bandt and Pompe (2002), between 0 and 1."""
    from math import factorial, log
    n = len(x) - (m - 1) * tau
    if n < 10:
        return np.nan
    P = np.argsort(np.column_stack([x[i * tau:i * tau + n] for i in range(m)]), 1, kind="stable")
    _, c = np.unique(P @ m ** np.arange(m), return_counts=True)
    p = c / n
    return float(-(p * np.log(p)).sum() / log(factorial(m)))
