"""The wavelet quantile family: multiresolution analysis (maximal overlap transform), regressions, quantile-on-quantile, correlation, mediation, kernel regression, quantile density.

References: Percival and Walden (2000), Kumar and Padakandla (2022), Adebayo and Ozkan (2024), Chesneau, Dewan and Doosti (2016).
"""
import numpy as np
import pywt
from scipy import stats
from .base import ModelError
from .nbx import ca
from .qq import KRLS
from .qr import QR, rqs, wrq

WAVES = {"la8": "Least asymmetric, 8 (LA8)", "haar": "Haar", "d4": "Daubechies, 4", "d6": "Daubechies, 6", "d8": "Daubechies, 8", "la16": "Least asymmetric, 16", "la20": "Least asymmetric, 20", "c6": "Coiflet, 6", "c12": "Coiflet, 12"}
_MAP = {"la8": "sym4", "la16": "sym8", "la20": "sym10", "d4": "db2", "d6": "db3", "d8": "db4", "haar": "haar", "c6": "coif1", "c12": "coif2"}


def _filters(w):
    g = np.asarray(pywt.Wavelet(_MAP[w]).dec_lo)[::-1] / np.sqrt(2)
    L = len(g)
    return g, np.array([(-1) ** l * g[L - 1 - l] for l in range(L)])


def maxlevel(n, w="la8"):
    """Largest level whose filter is not longer than the series."""
    L = pywt.Wavelet(_MAP[w]).dec_len
    return max(1, int(np.floor(np.log2((n - 1) / (L - 1) + 1))))


def mra(x, w="la8", J=5, boundary="periodic"):
    """Details D1..DJ and smooth SJ; they add up to the series."""
    x = np.asarray(x, float)
    n = len(x)
    v = np.concatenate([x, x[::-1]]) if boundary == "reflection" else x
    m, (g, h) = len(v), _filters(w)
    L, W, V, t = len(g), [], v, np.arange(len(v))
    ix = [(t[:, None] - 2 ** j * np.arange(L)) % m for j in range(J)]
    iy = [(t[:, None] + 2 ** j * np.arange(L)) % m for j in range(J)]
    for j in range(J):
        W.append(V[ix[j]] @ h)
        V = V[ix[j]] @ g
    out = []
    for j in range(J):
        z = W[j][iy[j]] @ h
        for l in range(j - 1, -1, -1):
            z = z[iy[l]] @ g
        out.append(z[:n])
    for l in range(J - 1, -1, -1):
        V = V[iy[l]] @ g
    return np.array(out), V[:n]


def spec(J):
    """Levels in the short, medium and long bands."""
    if J <= 3:
        return dict(list(zip(("Short", "Medium", "Long"), ([0], [1], [2])))[:J])
    if J == 4:
        return {"Short": [0, 1], "Medium": [2], "Long": [3]}
    return {"Short": [0, 1], "Medium": [2, 3], "Long": list(range(4, J))}


def bands(X, w="la8", J=5, how="bands", smooth=False, boundary="periodic"):
    """Columns of X at each scale: list of (name, lowest and highest period, array)."""
    n = len(X)
    if J > maxlevel(n, w):
        raise ModelError(f"With {n} periods and this filter at most {maxlevel(n, w)} levels make sense.")
    M = [mra(X[:, j], w, J, boundary) for j in range(X.shape[1])]
    out = []
    S = spec(J) if how == "bands" else {f"D{j + 1}": [j] for j in range(J)}
    for k, ix in S.items():
        out.append((k, (2 ** (ix[0] + 1), 2 ** (ix[-1] + 2)), np.column_stack([m[0][ix].sum(0) for m in M])))
    if smooth:
        out.append((f"Trend S{J}", (2 ** (J + 1), None), np.column_stack([m[1] for m in M])))
    return out, M


def span(p, unit):
    return f"{p[0]} to {p[1]} {unit}" if p[1] else f"more than {p[0]} {unit}"


def wqr(D, taus, names, se="iid", B=200, seed=1, L=None):
    """D: list from bands with the response in the first column. One quantile regression at each scale."""
    return [QR(X[:, 0], np.column_stack([np.ones(len(X)), X[:, 1:]]), taus, ["Constant"] + list(names), se, B, seed, L) for _, _, X in D]


def wqqr(y, x, taus, m=None, width=1., se="iid"):
    """Local linear quantile regressions at equally spaced values of x, a Gaussian window of fixed width (Adebayo and Ozkan 2024)."""
    n, m = len(y), m or len(taus)
    xx = np.linspace(x.min(), x.max(), m)
    C, P = np.full((len(taus), m), np.nan), np.full((len(taus), m), np.nan)
    for i, a in enumerate(xx):
        w = stats.norm.pdf((x - a) / width)
        w = w * n / w.sum()
        X = np.column_stack([np.ones(n), x - a])
        for k, t in enumerate(taus):
            C[k, i] = wrq(X, y, t, w)[1]
        q = QR(y * w, X * w[:, None], taus, ["Constant", "x"], se)       # the weighted problem, tested like an ordinary one
        P[:, i] = q.p[:, 1]
    return dict(b=C, p=P, at=xx)


def _hitcor(a, b, taus):
    """Correlation of the two hit sequences at the same quantile, for columns of a and b."""
    out = np.empty((len(taus), a.shape[1]))
    for i, t in enumerate(taus):
        u, v = (a <= np.quantile(a, t, axis=0)) - t, (b <= np.quantile(b, t, axis=0)) - t
        out[i] = (u * v).mean(0) / np.sqrt((u ** 2).mean(0) * (v ** 2).mean(0))
    return out


def _licor(P, x, taus):
    """Quantile correlation of Li, Li and Tsai (2015). P: tau minus the hits of y (periods x quantiles); x: series in columns."""
    z = x - x.mean(0)
    s = np.sqrt((z ** 2).mean(0))
    return (P.T @ z) / len(z) / (np.sqrt(taus * (1 - taus))[:, None] * np.where(s > 0, s, np.nan))


def wqc(D, taus, sims=1000, seed=1, how="normal", measure="li", cb=None):
    """Wavelet quantile correlation band by band, with limits from series that are unrelated by construction (normal draws, or blocks drawn separately).
    Columns: y, x, controls. measure "li": is the quantile of y related to x (Li, Li and Tsai 2015); "hits": do both series lie below their own quantile together.
    With controls, the part of x and of the quantile of y explained by them is taken out first."""
    g, out, taus = np.random.default_rng(seed), [], np.asarray(taus, float)
    for i, (n, p, X) in enumerate(D):
        y, x, T = X[:, 0], X[:, 1], len(X)
        L = min(max(2, int(p[1] or p[0])), T // 3)                         # blocks as long as the cycle of the band
        r = lambda: np.concatenate([g.integers(0, T, (1, sims)) + np.arange(L)[:, None] for _ in range(int(np.ceil(T / L)))])[:T] % T
        N = lambda v: g.normal(v.mean(), v.std(ddof=1), (T, sims))
        if X.shape[1] > 2:
            Z = ca(np.column_stack([np.ones(T), X[:, 2:]]))
            res = lambda v: v - Z @ np.linalg.lstsq(Z, v, rcond=None)[0]
            q = lambda v: v[:, None] - Z @ rqs(Z, ca(v), taus).T
            u, x = q(y), (res(x) if measure == "li" else q(x))
        else:
            u = y[:, None] - np.quantile(y, taus)[None]
            x = x if measure == "li" else x[:, None] - np.quantile(x, taus)[None]
        tol = 1e-9 * np.abs(y).max()
        if measure == "li":
            P = taus - (u < -tol)
            e = _licor(P, x[:, None], taus)[:, 0]
            if how == "normal" and X.shape[1] == 2:
                S = np.empty((len(taus), sims))
                V, W = N(y), N(x)
                W = (W - W.mean(0)) / W.std(0)
                for k, t in enumerate(taus):
                    S[k] = ((t - (V < np.quantile(V, t, axis=0))) * W).mean(0) / np.sqrt(t * (1 - t))
            else:
                S = _licor(P, N(x) if how == "normal" else x[r()], taus)
        else:
            H, G = (u <= tol) - taus, (x <= 1e-9 * np.abs(X[:, 1]).max()) - taus
            c = lambda a, b: (a * b).mean(0) / np.sqrt((a ** 2).mean(0) * (b ** 2).mean(0))
            e = c(H, G)
            if how == "normal":
                S = _hitcor(N(y), N(X[:, 1]), taus)
            else:
                R = r()
                S = np.array([c(H[:, [k]], G[R, k]) for k in range(len(taus))])
        lo, hi = np.quantile(S, [.025, .975], axis=1)
        out.append(dict(est=e, lo=lo, hi=hi, p=(1 + (np.abs(S) >= np.abs(e)[:, None]).sum(1)) / (sims + 1)))
        if cb:
            cb((i + 1) / len(D))
    return out


def mediation(D, taus, se="iid", B=200, seed=1, L=None):
    """Response, regressor, mediator in the columns. Direct, moderated and mediated effects at each scale and quantile."""
    out = []
    for _, _, X in D:
        y, x, z = X.T
        o = np.ones(len(y))
        f = lambda v, *W: QR(v, np.column_stack([o, *W]), taus, range(1 + len(W)), se, B, seed, L)
        t, i, a, b = f(y, x), f(y, x, z, x * z), f(z, x), f(y, x, z)
        r = dict(total=(t.B[:, 1], t.s[:, 1], t.p[:, 1]), inter=(i.B[:, 3], i.s[:, 3], i.p[:, 3]), modx=(i.B[:, 1], i.s[:, 1], i.p[:, 1]), modz=(i.B[:, 2], i.s[:, 2], i.p[:, 2]),
                 a=(a.B[:, 1], a.s[:, 1], a.p[:, 1]), b=(b.B[:, 2], b.s[:, 2], b.p[:, 2]), direct=(b.B[:, 1], b.s[:, 1], b.p[:, 1]))
        A, C = r["a"], r["b"]
        s = np.sqrt(A[0] ** 2 * C[1] ** 2 + C[0] ** 2 * A[1] ** 2)
        with np.errstate(all="ignore"):
            r["indirect"] = (A[0] * C[0], s, np.maximum(A[2], C[2]))
            r["sobel"] = 2 * stats.norm.sf(np.abs(A[0] * C[0] / s))
        if B and se in ("pairs", "block"):                                 # the product has a skewed distribution: percentile interval
            d = a.draws[:, :, 1] * b.draws[:, :, 2]
            r["ci"] = np.nanquantile(d, [.025, .975], axis=0)
            r["bootp"] = np.minimum(1, 2 * np.minimum((1 + (d <= 0).sum(0)), (1 + (d >= 0).sum(0))) / (1 + len(d)))
        q = np.quantile(z, [.1, .5, .9])
        r["at"] = (q, i.B[:, [1]] + i.B[:, [3]] * q, np.sqrt(np.maximum(np.array([[_v(i, t_, 1, 1) + 2 * c * _v(i, t_, 1, 3) + c * c * _v(i, t_, 3, 3) for c in q] for t_ in range(len(taus))]), 0)))
        out.append(r)
    return out


def _v(q, t, i, j):
    return q.V[t * q.k + i, t * q.k + j]


def wkrls(D, names, multi=True, lam=None, sigma=None):
    """Kernel regression at each scale with pointwise effects."""
    out = []
    for n, p, X in D:
        if multi:
            m = KRLS(X[:, 0], X[:, 1:], lam, sigma)
            out.append(dict(dx=m.dx, ame=m.ame, se=m.se, p=m.p, R2=[m.R2], lam=[m.lam], edf=[m.edf], fit=m.fit))
        else:
            M = [KRLS(X[:, 0], X[:, [j]], lam, sigma) for j in range(1, X.shape[1])]
            out.append(dict(dx=np.column_stack([m.dx for m in M]), ame=np.array([m.ame[0] for m in M]), se=np.array([m.se[0] for m in M]), p=np.array([m.p[0] for m in M]), R2=[m.R2 for m in M], lam=[m.lam for m in M], edf=[m.edf for m in M], fit=M[0].fit))
    return out


def qdensity(y, j0=5, h=.15, wave="coif1"):
    """Quantile density Q'(p) with a Haar basis: raw, hard-thresholded and smoothed; and a kernel estimate for comparison."""
    n, m = len(y), 2 ** j0
    s = np.sort(y)
    e = np.zeros(m)
    np.add.at(e, np.minimum((np.arange(1, n) * m / n).astype(int), m - 1), np.diff(s))      # increments of the quantile function in each cell
    lin = e * m
    g = (np.arange(m) + .5) / m
    c = pywt.wavedec(lin, wave, mode="periodization", level=max(1, min(3, j0 - 1, pywt.dwt_max_level(m, wave))))
    sg = np.median(np.abs(c[-1])) / .6745
    k = [c[0]] + [np.where(np.abs(d) > sg * np.sqrt(2 * np.log(m)), d, 0) for d in c[1:]]
    thr = np.maximum(pywt.waverec(k, wave, mode="periodization")[:m], 0)
    p = np.linspace(.01, .99, 197)

    def smooth(v):
        o = np.empty(len(p))
        for i, a in enumerate(p):
            z = g - a
            w = np.exp(-.5 * (z / h) ** 2)
            o[i] = wls(w, z, v)
        return np.maximum(o, 0)
    return dict(p=p, grid=g, linear=lin, thr=thr, smooth=smooth(lin), smooththr=smooth(thr), density=1 / np.maximum(smooth(lin), 1e-300), q=np.quantile(y, p))


def wls(w, z, v):
    s0, s1, s2, t0, t1 = w.sum(), (w * z).sum(), (w * z * z).sum(), (w * v).sum(), (w * z * v).sum()
    return (s2 * t0 - s1 * t1) / (s0 * s2 - s1 * s1)
