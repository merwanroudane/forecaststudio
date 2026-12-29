"""Causality between time series: Granger, Toda-Yamamoto, Fourier, asymmetric, time-varying, extreme, by frequency,
robust to instability, nonlinear, in variance.

Developed by Dr Merwan Roudane (merwanroudane920@gmail.com, https://github.com/merwanroudane).
Granger (1969); Geweke (1982); Toda and Yamamoto (1995); Hacker and Hatemi-J (2006); Enders and Jones (2016); Nazlioglu,
Gormus and Soytas (2016); Hatemi-J (2012); Shi, Phillips and Hurn (2018); Shi, Hurn and Phillips (2020); Hong, Guo and Zhao
(2025); Breitung and Candelon (2006); Hosoya (1991, 2001); Rossi and Wang (2019); Chang (2000); Hiemstra and Jones (1994);
Diks and Panchenko (2006); Cheung and Ng (1996); Hong (2001); Hafner and Herwartz (2006).
"""
import functools
import numpy as np
from scipy import stats
from .base import ModelError
from .cbreak import prange, pjit
from .nbx import jit

TAU = 2 * np.pi
IC = {"aic": "Akaike", "aicc": "Akaike, corrected", "sbc": "Schwarz", "hqc": "Hannan-Quinn", "hjc": "Hatemi-J"}


# ================================================================ design, lags
@jit
def _des(Z, i, J, p, d, D):
    """Columns that stay under the null, then the p tested columns of every cause in J, then the dependent variable.
    Changes of the lags are used instead of the lags themselves: same space, better conditioned."""
    T, n = Z.shape
    m = p + d
    N = T - m
    nd = D.shape[1]
    k = nd + n * m + 1
    X = np.empty((N, k))
    X[:, :nd] = D[m:]
    a, b = nd, nd + n * m - p * len(J)
    for v in range(n):
        c = False
        for q in J:
            c = c or q == v
        for l in range(1, m + 1):
            t = a
            if c and l <= p:
                t = b
                b += 1
            else:
                a += 1
            for r in range(N):
                X[r, t] = Z[m + r - l, v] - (Z[m + r - l - 1, v] if l < m else 0.)
    X[:, k - 1] = Z[m:, i]
    for c in range(nd, k):
        u = X[:, c].mean() if nd else 0.
        s = 0.
        for r in range(N):
            X[r, c] -= u
            s += X[r, c] ** 2
        s = np.sqrt(s / N)
        if s > 0:
            X[:, c] /= s
    return X


@jit
def _chol(M):
    k = len(M)
    L = np.zeros((k, k))
    for i in range(k):
        for j in range(i + 1):
            s = M[i, j]
            for q in range(j):
                s -= L[i, q] * L[j, q]
            if i == j:
                if s <= 1e-13 * (M[i, i] + 1e-300):
                    if i < k - 1:
                        L[i, i] = 1e150                      # redundant column
                        continue
                    s = 1e-300
                L[i, i] = np.sqrt(s)
            else:
                L[i, j] = s / L[j, j]
    return L


@jit
def _w(M, nt, n, X, a, b, robust):
    """Wald statistic of the last nt regressors from the cross products of rows a..b-1. Error variance: sum of squares over n."""
    k = len(M)
    L = _chol(M)
    y = k - 1
    if L[y, y] ** 2 <= 1e-12 * M[y, y]:
        return np.nan
    if not robust:
        s = 0.
        for c in range(y - nt, y):
            s += L[y, c] ** 2
        return n * s / L[y, y] ** 2
    S = np.zeros((nt, nt))
    z = np.empty(k)
    for t in range(a, b):
        for i in range(k):
            s = X[t, i]
            for q in range(i):
                s -= L[i, q] * z[q]
            z[i] = s / L[i, i]
        e2 = (z[y] * L[y, y]) ** 2
        for i in range(nt):
            for j in range(nt):
                S[i, j] += z[y - nt + i] * z[y - nt + j] * e2
    g = L[y, y - nt:y].copy()
    tr = np.trace(S)
    if tr <= 0:
        return np.nan
    for i in range(nt):
        S[i, i] += 1e-12 * tr
    return (g * np.linalg.solve(S, g)).sum()


@jit
def _full(Z, i, J, p, d, D, robust):
    """Whole-sample statistic with the degrees-of-freedom correction."""
    X = _des(Z, i, J, p, d, D)
    n, k = X.shape
    w = _w(X.T @ X, p * len(J), n, X, 0, n, robust)
    return w * (n - k + 1) / n


def dets(T, det="c", k=0., cum=False):
    """Constant (c), trend (ct), Fourier terms of frequency k (all frequencies up to k when cum)."""
    t = np.arange(1, T + 1)
    C = [np.ones(T)] if det != "n" else []
    if det == "ct":
        C.append(t / T)
    for f in (range(1, int(k) + 1) if cum else [k] if k else []):
        C += [np.sin(TAU * f * t / T), np.cos(TAU * f * t / T)]
    return np.ascontiguousarray(np.column_stack(C)) if C else np.zeros((T, 0))


def lagmat(Z, p):
    T = len(Z)
    return np.column_stack([Z[p - j:T - j] for j in range(1, p + 1)]) if p else np.zeros((T, 0))


def ictab(Z, pmax, D):
    """Criteria of the vector autoregression on one sample, for lags 1 to pmax."""
    T, n = Z.shape
    N = T - pmax
    if N < n * pmax + D.shape[1] + 3:
        raise ModelError(f"Too few periods for {pmax} lags. Lower the maximum lag.")
    L, Y = lagmat(Z, pmax), Z[pmax:]
    R = []
    for p in range(1, pmax + 1):
        X = np.column_stack([D[pmax:], L[:, :n * p]])
        E = Y - X @ np.linalg.lstsq(X, Y, rcond=None)[0]
        l = np.linalg.slogdet(E.T @ E / N)[1]
        q = n * n * p + n * D.shape[1]
        m = X.shape[1]
        s, h = l + q * np.log(N) / N, l + 2 * q * np.log(np.log(N)) / N
        R.append([l + 2 * q / N, l + (N + m) * n / max(N - m - n - 1, 1e-6), s, h, (s + h) / 2])
    return np.array(R)


def lagsel(Z, pmax, D, ic="aic"):
    return int(ictab(Z, pmax, D)[:, list(IC).index(ic)].argmin()) + 1


def fourier(Z, pmax, ic, det, fmax, step=1., cum=False, d=0):
    """Frequency and lags by the information criterion. Returns lag, frequency, table of the criterion."""
    fs = np.arange(1, int(fmax) + 1) if cum else np.arange(step, fmax + 1e-9, step)
    c = list(IC).index(ic)
    G = np.array([ictab(Z, pmax, dets(len(Z), det, f, cum))[:, c] for f in fs])
    i, j = np.unravel_index(np.nanargmin(G), G.shape)
    return int(j) + 1, float(fs[i]), (fs, G)


# ================================================================ bootstrap under no causality
def _null(Z, i, J, P, p, D, lev):
    """Autoregression of order P in which the lags 1..p of the causes J are left out of equation i."""
    n = Z.shape[1]
    X = np.column_stack([D[P:], lagmat(Z, P)])
    Y = Z[P:]
    nd = D.shape[1]
    s = np.abs(X).max(0)
    s[s == 0] = 1
    A = np.linalg.lstsq(X / s, Y, rcond=None)[0] / s[:, None]
    keep = np.ones(X.shape[1], bool)
    for l in range(p):
        keep[[nd + l * n + j for j in J]] = False
    A[:, i] = 0
    A[keep, i] = np.linalg.lstsq(X[:, keep] / s[keep], Y[:, i], rcond=None)[0] / s[keep]
    E = Y - X @ A
    if lev:
        for v in range(n):
            Q = np.linalg.qr((X / s)[:, keep] if v == i else X / s)[0]
            E[:, v] /= np.sqrt(np.clip(1 - (Q ** 2).sum(1), .05, 1))
    return np.ascontiguousarray(A), np.ascontiguousarray(E - E.mean(0))


@jit
def _gen(A, E, Z0, D, P, T, mode):
    """mode 0: whole rows drawn together, 1: each equation apart, 2: signs changed, size of each shock kept."""
    n, N, nd = E.shape[1], len(E), D.shape[1]
    Z = np.empty((T, n))
    Z[:P] = Z0[:P]
    for t in range(P, T):
        r = np.random.randint(N)
        w = 1. if np.random.random() < .5 else -1.
        for v in range(n):
            if mode == 1:
                r = np.random.randint(N)
            s = E[(t - P) % N, v] * w if mode == 2 else E[r, v]
            for c in range(nd):
                s += D[t, c] * A[c, v]
            for l in range(1, P + 1):
                for u in range(n):
                    s += Z[t - l, u] * A[nd + (l - 1) * n + u, v]
            Z[t, v] = s
    return Z


@pjit
def _bfull(A, E, Z0, D, Dt, P, T, i, J, p, d, robust, mode, B, seed):
    R = np.empty(B)
    for b in prange(B):
        np.random.seed(seed + b)
        R[b] = _full(_gen(A, E, Z0, D, P, T, mode), i, J, p, d, Dt, robust)
    return R


MODE = {"joint": 0, "indep": 1, "wild": 2}


def test(Z, i, J, p, d, D, robust=False, B=499, mode="joint", lev=True, seed=1):
    """Lags 1..p of the causes J do not help to predict series i. d: extra lags that are not tested."""
    J = np.atleast_1d(np.asarray(J, np.int64))
    T, n = Z.shape
    if T - p - d - n * (p + d) - D.shape[1] < 3:
        raise ModelError("Too few periods for this number of lags.")
    w = float(_full(Z, i, J, p, d, D, robust))
    q = p * len(J)
    df = T - p - d - n * (p + d) - D.shape[1]
    r = dict(i=i, J=list(J), stat=w, df=q, p=float(stats.chi2.sf(w, q)), pf=float(stats.f.sf(w / q, q, df)), pb=np.nan, cv=None, lags=p, d=d)
    if B:
        A, E = _null(Z, i, J, p + d, p, D, lev)
        g = _bfull(A, E, np.ascontiguousarray(Z[:p + d]), D, D, p + d, T, i, J, p, d, robust, MODE[mode], B, seed * 99991)
        g = g[np.isfinite(g)]
        r |= dict(pb=float((1 + (g >= w).sum()) / (1 + len(g))), cv=np.quantile(g, [.9, .95, .99]) if len(g) else None, draws=g)
    # sum of the coefficients of the causes: direction of the effect
    X = np.column_stack([D[p + d:], lagmat(Z, p + d)])
    b = np.linalg.lstsq(X, Z[p + d:, i], rcond=None)[0]
    nd = D.shape[1]
    r["sum"] = float(sum(b[nd + l * n + j] for l in range(p) for j in J))
    return r


def var(Z, p, D):
    """Autoregression: residuals, coefficients, roots, covariance."""
    X = np.column_stack([D[p:], lagmat(Z, p)])
    A = np.linalg.lstsq(X, Z[p:], rcond=None)[0]
    E = Z[p:] - X @ A
    n, nd = Z.shape[1], D.shape[1]
    C = np.zeros((n * p, n * p))
    C[:n] = A[nd:].T
    C[n:, :-n] = np.eye(n * (p - 1))
    return dict(A=A, E=E, X=X, roots=np.linalg.eigvals(C), S=E.T @ E / len(E), nd=nd, p=p)


def geweke(Z, p, D):
    """Linear dependence between every two series given the others: each direction, same period, total (Geweke 1982)."""
    n = Z.shape[1]
    X = np.column_stack([D[p:], lagmat(Z, p)])
    Y = Z[p:]
    N = len(Y)
    nd = D.shape[1]
    e = lambda c, v: Y[:, v] - X[:, c] @ np.linalg.lstsq(X[:, c], Y[:, v], rcond=None)[0]
    al = np.arange(X.shape[1])
    R = []
    for i in range(n):
        for j in range(i + 1, n):
            u, v = e(al, i), e(al, j)
            a = e([c for c in al if c < nd or (c - nd) % n != j], i)
            b = e([c for c in al if c < nd or (c - nd) % n != i], j)
            S = np.array([[u @ u, u @ v], [u @ v, v @ v]]) / N
            q = [np.log(a @ a / N / S[0, 0]), np.log(b @ b / N / S[1, 1]), np.log(S[0, 0] * S[1, 1] / np.linalg.det(S))]
            q.append(sum(q))
            f = (p, p, 1, 2 * p + 1)
            R.append(dict(i=i, j=j, F=q, stat=[N * z for z in q], df=f, p=[float(stats.chi2.sf(N * z, g)) for z, g in zip(q, f)]))
    return R


# ================================================================ fully modified VAR (Chang 2000)
def rbfm(Y0, p, kern="bartlett", bw=None, first=True, tests=True, ver="chang"):
    """Fully modified VAR. ver "chang": residual-based, unit roots of order one or two need no test before; "phillips": Phillips (1995,
    equation 34'), series I(0) or I(1), only the lagged levels are corrected, with the lagged changes. Wald statistics of causality
    between every pair: with the error variance (rejects too rarely at most), with the conditional long-run variance (too often at
    most), and by least squares."""
    n = Y0.shape[1]
    if first:
        Y0 = Y0 - Y0[0]
    dY = np.vstack([np.full(n, np.nan), np.diff(Y0, axis=0)])
    d2 = np.vstack([np.full(n, np.nan), np.diff(dY, axis=0)])
    s = max(p, 2)
    T0 = len(Y0)
    ix = np.arange(s, T0)
    if len(ix) < n * p + 10:
        raise ModelError("Too few periods for these lags.")
    Y = Y0[ix]
    Zc = [d2[ix - j] for j in range(1, p - 1)]
    Zc = np.column_stack(Zc) if Zc else np.zeros((len(ix), 0))
    Zc = np.nan_to_num(Zc)
    W = np.column_stack([dY[ix - 1], Y0[ix - 1]] if p > 1 else [Y0[ix - 1]])
    X = np.column_stack([Zc, W])
    T = len(ix)
    G = np.linalg.pinv(X.T @ X)
    F = Y.T @ X @ G
    E = Y - X @ F.T
    d1, dl = dY[ix - 1], np.nan_to_num(dY[ix - 2])
    N = d1.T @ dl @ np.linalg.pinv(dl.T @ dl)
    V = np.column_stack([np.nan_to_num(d2[ix - 1]), d1 - dl @ N.T]) if ver == "chang" else d1
    if ver != "chang":
        W = Y0[ix - 1]
    if not bw:
        r = np.array([np.clip((v[:-1] @ v[1:]) / (v[:-1] @ v[:-1]), -.97, .97) for v in V.T])
        a = np.mean(4 * r ** 2 / ((1 - r) * (1 + r)) ** (2 if kern == "bartlett" else 4))
        bw = float(np.clip({"bartlett": 1.1447, "parzen": 2.6614, "tukey": 1.7462, "qs": 1.3221}[kern] * (a * T) ** (1 / 3 if kern == "bartlett" else 1 / 5), 1, T / 3))

    def k(x):
        if kern == "bartlett":
            return max(1 - x, 0)
        if kern == "parzen":
            return 1 - 6 * x ** 2 + 6 * x ** 3 if x <= .5 else 2 * (1 - x) ** 3 if x <= 1 else 0
        if kern == "tukey":
            return (1 + np.cos(np.pi * x)) / 2 if x <= 1 else 0
        z = 6 * np.pi * x / 5
        return 25 / (12 * np.pi ** 2 * x ** 2) * (np.sin(z) / z - np.cos(z))
    dW = np.vstack([np.zeros(W.shape[1]), np.diff(W, axis=0)])
    Oe, Ov, Dl = E.T @ V / T, V.T @ V / T, V.T @ dW / T
    for j in range(1, int(bw if kern != "qs" else min(3 * bw, T - 1)) + 1):
        c = k(j / bw)
        g = V[j:].T @ V[:-j] / T
        Oe = Oe + c * (E[j:].T @ V[:-j] + E[:-j].T @ V[j:]) / T
        Ov = Ov + c * (g + g.T)
        Dl = Dl + c * V[j:].T @ dW[:-j] / T
    H = Oe @ np.linalg.pinv(Ov)
    Yp = Y - V @ H.T
    A = np.column_stack([Y.T @ X[:, :X.shape[1] - W.shape[1]], Yp.T @ W + T * H @ Dl]) @ G      # the changes are regressors, so Phillips' form is the same model
    S = E.T @ E / T
    S2 = S - H @ Oe.T
    nz, nw = Zc.shape[1], X.shape[1] - Zc.shape[1]
    R = []
    for i in range(n if tests else 0):
        for c in range(n):
            if i == c:
                continue
            ix_ = [j * n + c for j in range(nz // n)] + [nz + j * n + c for j in range(nw // n)]
            I = np.linalg.pinv(G[np.ix_(ix_, ix_)]) / S[i, i]
            w = [float(B[i, ix_] @ I @ B[i, ix_]) for B in (A, F)]
            l = w[0] * S[i, i] / max(S2[i, i], 1e-6 * S[i, i])
            R.append(dict(i=i, j=c, stat=w[0], ols=w[1], lib=l, plib=float(stats.chi2.sf(l, len(ix_))), df=len(ix_), p=float(stats.chi2.sf(w[0], len(ix_))), pols=float(stats.chi2.sf(w[1], len(ix_)))))
    return dict(tab=R, F=A, ols=F, S=S, bw=bw, nz=nz, n=n, T=T, G=G, X=X, Y=Y, E=E, N=N, Oe=Oe, Ov=Ov, Dl=Dl, S2=(S2 + S2.T) / 2)


# ================================================================ statistics over windows
@jit
def _cum(X):
    n, k = X.shape
    C = np.zeros((n + 1, k, k))
    for t in range(n):
        for i in range(k):
            for j in range(k):
                C[t + 1, i, j] = C[t, i, j] + X[t, i] * X[t, j]
    return C


@jit
def _seq(X, nt, h, robust, G):
    """Forward, rolling and recursive evolving statistics, windows of at least h rows; start of the largest one. G: all windows (or empty)."""
    n = len(X)
    C = _cum(X)
    R = np.full((n, 4), np.nan)
    for e in range(h, n + 1):
        best, a = -1., -1
        for s in range(e - h + 1):
            w = _w(C[e] - C[s], nt, e - s, X, s, e, robust)
            if len(G):
                G[s, e - 1] = w
            if s == 0:
                R[e - 1, 0] = w
            if s == e - h:
                R[e - 1, 1] = w
            if w > best:
                best, a = w, s
        if a >= 0:
            R[e - 1, 2], R[e - 1, 3] = best, a
    return R


@pjit
def _seqp(X, nt, h, robust, G):
    n = len(X)
    C = _cum(X)
    R = np.full((n, 4), np.nan)
    for q in prange(n - h + 1):
        e = n - q
        best, a = -1., -1
        for s in range(e - h + 1):
            w = _w(C[e] - C[s], nt, e - s, X, s, e, robust)
            if len(G):
                G[s, e - 1] = w
            if s == 0:
                R[e - 1, 0] = w
            if s == e - h:
                R[e - 1, 1] = w
            if w > best:
                best, a = w, s
        if a >= 0:
            R[e - 1, 2], R[e - 1, 3] = best, a
    return R


@pjit
def _bseq(A, E, Z0, D, Dt, P, T, i, J, p, d, h, robust, mode, B, seed):
    R = np.empty((B, 3))
    for b in prange(B):
        np.random.seed(seed + b)
        X = _des(_gen(A, E, Z0, D, P, T, mode), i, J, p, d, Dt)
        S = _seq(X, p * len(J), h, robust, np.empty((0, 0)))
        for c in range(3):
            m = -1.
            for t in range(h - 1, len(S)):
                if S[t, c] > m:
                    m = S[t, c]
            R[b, c] = m if m >= 0 else np.nan
    return R


ALGO = {"fwd": "Forward expanding", "rol": "Rolling", "rec": "Recursive evolving"}


def tv(Z, i, J, p, d, trend=False, h=None, control=12, robust=False, B=499, mode="joint", seed=1, grid=False):
    """Causality through time (Shi, Phillips and Hurn). h: rows of the smallest window; control: number of dates over which the
    size of the bootstrap critical values is controlled."""
    J = np.atleast_1d(np.asarray(J, np.int64))
    T, n = Z.shape
    Z = np.ascontiguousarray(Z)
    m = p + d
    D = dets(T, "ct" if trend else "c")
    k = D.shape[1] + n * m
    N = T - m
    h = int(h or .2 * T)
    if h < k + 2:
        raise ModelError(f"The window must hold at least {k + 2 + m} periods with these lags.")
    if h > N:
        raise ModelError("The window is longer than the sample.")
    X = _des(Z, i, J, p, d, D)
    G = np.full((N, N), np.nan) if grid and N <= 700 else np.empty((0, 0))
    S = _seqp(X, p * len(J), h, robust, G)
    out = np.full((T, 4), np.nan)
    out[m:] = S
    out[m:, 3] += m
    r = dict(S=out, p=p, d=d, h=h, G=G, m=m, i=i, J=list(J), cv=None, draws=None)
    if B:
        D0 = np.ones((T, 1))
        A, E = _null(Z, i, J, p, p, D0, False)
        Tb = m + h + control - 1
        Db, Dtb = np.ones((Tb, 1)), dets(Tb, "ct" if trend else "c")
        g = _bseq(A, E, np.ascontiguousarray(Z[:p]), Db, Dtb, p, Tb, i, J, p, d, h, robust, MODE[mode], B, seed * 99991)
        g = g[np.isfinite(g).all(1)]
        r["cv"], r["draws"] = np.quantile(g, [.9, .95, .99], axis=0), g
    return r


def episodes(s, cv, mn=1):
    """Spells above the critical value of at least mn periods: first, last, length, highest value and its date."""
    on = np.nan_to_num(s, nan=-1) > cv
    R, a = [], None
    for t in range(len(s) + 1):
        if t < len(s) and on[t]:
            a = t if a is None else a
        elif a is not None:
            if t - a >= mn:
                R.append((a, t - 1, t - a, float(np.max(s[a:t])), a + int(np.argmax(s[a:t]))))
            a = None
    return R


# ================================================================ shocks
def quant(x, p):
    s = np.sort(x)
    n = len(s)
    h = n * p + .5
    if h <= 1 or h >= n:
        return float(s[0] if h <= 1 else s[-1])
    l = int(h)
    return float(s[l - 1] + (h - l) * (s[l] - s[l - 1]))


def thresholds(E, theta=.1, how="common"):
    """Upper and lower limits of the normal shocks: one pair for all series, one per series, or zero."""
    if how == "zero":
        return np.zeros((2, E.shape[1]))
    Q = np.array([[quant(e, 1 - theta) for e in E.T], [quant(e, theta) for e in E.T]])
    if how == "common":
        Q[0], Q[1] = Q[0].max(), Q[1].min()
    return Q


def component(e, hi, lo, kind, cum=True):
    """kind: all, pos (above hi), neg (below lo), nor (between)."""
    k = {"all": np.ones(len(e)), "pos": e > hi, "neg": e < lo, "nor": (e >= lo) & (e <= hi)}[kind]
    return np.cumsum(e * k) if cum else e * k


def signed(x, pos, trend=0):
    """Cumulated positive or negative changes. trend 1: drift, 2: drift and trend taken out first and shared between the two
    parts (Hatemi-J and El-Khatib 2016)."""
    d = np.diff(x)
    if not trend:
        return np.cumsum(np.where(d > 0 if pos else d < 0, d, 0.))
    t = np.arange(1, len(d) + 1.)
    X = np.column_stack([t ** j for j in range(trend)])
    b = np.linalg.lstsq(X, d, rcond=None)[0]
    e = d - X @ b
    return (b[0] * t + (b[1] * t * (t + 1) / 2 if trend > 1 else 0) + x[0]) / 2 + np.cumsum(np.where(e > 0 if pos else e < 0, e, 0.))


def efficient(P, N, p, d, i=0, j=1):
    """Both signs estimated together as a system: causality of each sign, of both, and equality of the two (Hatemi-J 2024)."""
    n, m = 2, p + d
    D = np.ones((len(P), 1))
    X = [np.column_stack([D[m:], lagmat(Z, m)]) for Z in (P, N)]
    Y = np.column_stack([P[m:], N[m:]])
    q = X[0].shape[1]
    T = len(Y)
    if T < q + 5:
        raise ModelError("Too few periods for the joint system.")
    sc = [np.abs(x).max(0) for x in X]
    X = [x / s for x, s in zip(X, sc)]
    E = np.column_stack([Y[:, a] - X[a // 2] @ np.linalg.lstsq(X[a // 2], Y[:, a], rcond=None)[0] for a in range(4)])
    I = np.linalg.pinv(E.T @ E / T)
    A = np.block([[I[a, b] * X[a // 2].T @ X[b // 2] for b in range(4)] for a in range(4)])
    g = np.concatenate([X[a // 2].T @ (Y @ I[a]) for a in range(4)])
    V = np.linalg.pinv(A, hermitian=True)
    b = V @ g

    def rows(eq):
        R = np.zeros((p, 4 * q))
        for l in range(p):
            c = 1 + l * n + j
            R[l, eq * q + c] = 1 / sc[eq // 2][c]
        return R
    Rp, Rn = rows(i), rows(i + 2)
    o = {}
    for k, R in (("pos", Rp), ("neg", Rn), ("both", np.vstack([Rp, Rn])), ("equal", Rp - Rn)):
        w = float((R @ b) @ np.linalg.pinv(R @ V @ R.T, hermitian=True) @ (R @ b))
        o[k] = (w, len(R), float(stats.chi2.sf(w, len(R))))
    return o


@pjit
def _roll(Z, i, J, p, d, w0, step, how, B, seed, As, Es, Ds, m):
    K = len(As)
    R = np.full((K, 4), np.nan)
    for q in prange(K):
        e = w0 + q * step
        s = e - w0 if how == 0 else 0
        z = Z[s:e].copy()
        R[q, 0] = _full(z, i, J, p, d, Ds[s:e], False)
        if B:
            np.random.seed(seed + q)
            g = np.empty(B)
            n = e - s
            for b in range(B):
                g[b] = _full(_gen(As[q], Es[q, :n - m], z, Ds[s:e], m, n, 0), i, J, p, d, Ds[s:e], False)
            g.sort()
            R[q, 1], R[q, 2], R[q, 3] = g[int(.9 * B)], g[int(.95 * B)], g[min(int(.99 * B), B - 1)]
    return R


def dynamic(Z, i, J, p, d, w0, step=1, how="rolling", B=199, seed=1):
    """Whole-sample test repeated on windows, each with its own bootstrap critical values."""
    J = np.atleast_1d(np.asarray(J, np.int64))
    Z = np.ascontiguousarray(Z)
    T, n = Z.shape
    m = p + d
    if w0 < m + n * m + 5 or w0 > T:
        raise ModelError(f"The window must hold between {m + n * m + 5} and {T} periods.")
    D = np.ones((T, 1))
    K = (T - w0) // step + 1
    As, Es = [], np.zeros((K, T, n))
    for q in range(K):
        e = w0 + q * step
        s = e - w0 if how == "rolling" else 0
        A, E = _null(Z[s:e], i, J, m, p, D[s:e], True)
        As.append(A)
        Es[q, :len(E)] = E
    R = _roll(Z, i, J, p, d, w0, step, 0 if how == "rolling" else 1, B, seed * 7919, np.array(As), Es, D, m)
    return np.array([w0 + q * step - 1 for q in range(K)]), R


# ================================================================ frequencies
@jit
def _bc(Z, i, j, p, d, D, C):
    """Breitung-Candelon statistics at the frequencies whose cosines and sines are in C (frequencies x 2 x p)."""
    n = Z.shape[1]
    m = p + d
    N = len(Z) - m
    nd = D.shape[1]
    k = nd + n * m
    X = np.empty((N, k))
    X[:, :nd] = D[m:]
    for l in range(1, m + 1):
        for v in range(n):
            X[:, nd + (l - 1) * n + v] = Z[m - l:m - l + N, v]
    s = np.empty(k)
    for c in range(k):
        s[c] = np.abs(X[:, c]).max() + 1e-300
        X[:, c] /= s[c]
    G = X.T @ X
    for c in range(k):
        G[c, c] += 1e-11 * N
    G = np.linalg.inv(G)
    y = Z[m:, i].copy()
    b = G @ (X.T @ y)
    e = y - X @ b
    s2 = (e ** 2).sum() / (N - k)
    a = np.empty(p)
    V = np.empty((p, p))
    for l in range(p):
        q = nd + l * n + j
        a[l] = b[q] / s[q]
        for h in range(p):
            r = nd + h * n + j
            V[l, h] = s2 * G[q, r] / (s[q] * s[r])
    W = np.empty(len(C))
    for f in range(len(C)):
        u = C[f] @ a
        Q = C[f] @ V @ C[f].T
        dt = Q[0, 0] * Q[1, 1] - Q[0, 1] ** 2
        if dt > 1e-10 * Q[0, 0] * Q[1, 1]:
            W[f] = (u[0] ** 2 * Q[1, 1] - 2 * u[0] * u[1] * Q[0, 1] + u[1] ** 2 * Q[0, 0]) / dt
        else:
            W[f] = u[0] ** 2 / Q[0, 0]
    return W


@pjit
def _bbc(A, E, Z0, D, P, T, i, j, p, d, C, B, seed):
    R = np.empty((B, len(C)))
    for b in prange(B):
        np.random.seed(seed + b)
        R[b] = _bc(_gen(A, E, Z0, D, P, T, 0), i, j, p, d, D, C)
    return R


def spectral(Z, i, j, p, d=0, det="c", nf=100, cond="geweke", B=0, seed=1, om=None):
    """No causality at each frequency (Breitung and Candelon). cond: how the other series enter, their lags (geweke) or their
    lagged and present innovations (hosoya)."""
    T, n = Z.shape
    Z = np.ascontiguousarray(Z)
    D = dets(T, det)
    if cond == "hosoya" and n > 2:
        o = [v for v in range(n) if v not in (i, j)]
        L = lagmat(Z, p)
        X = np.column_stack([D[p:], L, Z[p:, [i, j]]])
        U = Z[p:, o] - X @ np.linalg.lstsq(X, Z[p:, o], rcond=None)[0]
        m = p + d
        K = [D[p + m:]] + [lagmat(U, m), U[m:]]
        D = np.ascontiguousarray(np.vstack([np.zeros((m, sum(k.shape[1] for k in K))), np.column_stack(K)]))
        Z = np.ascontiguousarray(Z[p:, [i, j]])
        i, j, n, B = 0, 1, 2, 0
    if len(Z) - p - d - n * (p + d) - D.shape[1] < 5:
        raise ModelError("Too few periods for these lags.")
    om = np.linspace(.01, np.pi, nf) if om is None else om
    C = np.array([[np.cos(w * np.arange(1, p + 1)), np.sin(w * np.arange(1, p + 1))] for w in om])
    W = _bc(Z, i, j, p, d, D, C)
    r = dict(om=om, W=W, df=np.where(np.abs(np.sin(om)) < 1e-8, 1, 2) if p > 1 else np.ones(len(om), int))
    r["p"] = stats.chi2.sf(W, r["df"])
    if B:
        A, E = _null(Z, i, [j], p + d, p, D, True)
        g = _bbc(A, E, np.ascontiguousarray(Z[:p + d]), D, p + d, len(Z), i, j, p, d, C, B, seed * 99991)
        g = g[np.isfinite(g).all(1)]
        r |= dict(pb=(1 + (g >= W).sum(0)) / (1 + len(g)), cv=np.quantile(g, [.9, .95, .99], axis=0), sup=(float(W.max()), float((1 + (g.max(1) >= W.max()).sum()) / (1 + len(g)))))
    return r


def _partial(A, S, io, i3, om, m, Jt):
    """Causality by frequency between two series once the effects of the others are taken out (Hosoya 2001)."""
    K = len(S)
    p = A.shape[1] // K
    M = S
    if len(i3):
        P = np.zeros((len(i3), K))
        Q = np.linalg.solve(S[np.ix_(io, io)], S[np.ix_(io, i3)])
        P[:, io] = -Q.T
        P[:, i3] = np.eye(len(i3))
        M = S - S @ P.T @ np.linalg.solve(S[np.ix_(i3, i3)] - S[np.ix_(i3, io)] @ Q, P @ S)
    e = np.exp(-1j * np.outer(om, np.arange(1, p + 1)))
    Ab = np.eye(K) - np.einsum("fk,ijk->fij", e, A.reshape(K, p, K).transpose(0, 2, 1))
    H = np.linalg.inv(Ab)[:, io]
    g = H @ M @ H.conj().transpose(0, 2, 1) / TAU
    if len(i3):
        C = np.zeros((K * p, K * p))
        C[:K] = A
        C[K:, :-K] = np.eye(K * (p - 1))
        Ps = np.empty((Jt + m + 1, 2, K))
        X = np.zeros((K * p, K))
        X[:K] = np.eye(K)
        for t in range(Jt + m + 1):
            Ps[t] = X[io]
            X = C @ X
        R = np.array([np.einsum("tij,jk,tlk->il", Ps[h:h + Jt + 1], M, Ps[:Jt + 1], optimize=True) for h in range(m + 1)])
        G = np.block([[R[c - a] if c >= a else R[a - c].T for c in range(m)] for a in range(m)])
        r = np.concatenate(R[1:], 1)
        Bc = np.linalg.solve(G.T, r.T).T
        Su = R[0] - Bc @ r.T
        em = np.exp(-1j * np.outer(om, np.arange(1, m + 1)))
        Bb = np.eye(2) - np.einsum("fk,ijk->fij", em, Bc.reshape(2, m, 2).transpose(0, 2, 1))
    else:
        Su, Bb = S[np.ix_(io, io)], Ab[:, io][:, :, io]
    Q1 = np.array([-Su[1, 0] / Su[0, 0], 1])
    Q2 = np.array([1, -Su[0, 1] / Su[1, 1]])
    s1, s2 = Su[1, 1] - Su[0, 1] ** 2 / Su[0, 0], Su[0, 0] - Su[0, 1] ** 2 / Su[1, 1]
    t1 = np.einsum("i,fij,fj->f", Q1, Bb, g[:, :, 0])
    t2 = np.einsum("i,fij,fj->f", Q2, Bb, g[:, :, 1])
    a, b = g[:, 0, 0].real, g[:, 1, 1].real
    f = lambda x, y: np.maximum(np.log(x / np.maximum(x - y, 1e-12 * x)), 0)
    yx, xy = f(a, TAU * np.abs(t1) ** 2 / s1), f(b, TAU * np.abs(t2) ** 2 / s2)
    tot = np.maximum(np.log(a * b / np.maximum(np.linalg.det(g).real, 1e-300)), 0)
    return np.array([yx, xy, tot - yx - xy, tot])


def hosoya(Z, i, j, p, nf=100, m=20, B=199, seed=1, lev=.95, band=(0, np.pi)):
    """Measures of the one-way effect of j on i, of i on j, of reciprocity and of association at each frequency, with bands
    around the estimate and the distribution under no causality."""
    Z = Z - Z.mean(0)
    T, n = Z.shape
    D = np.zeros((T, 0))
    V = var(Z, p, D)
    if np.abs(V["roots"]).max() >= .999:
        raise ModelError("The autoregression is not stationary, so the spectra do not exist. Use the changes of the series.")
    om = np.linspace(0, np.pi, nf)
    io = [i, j]
    i3 = [v for v in range(n) if v not in io]
    rho = np.abs(V["roots"]).max()
    Jt = int(min(1200, max(60, np.log(1e-8) / np.log(max(rho, .1)))))
    A = V["A"].T
    M = _partial(A, V["S"], io, i3, om, m, Jt)
    k = (om >= band[0] - 1e-9) & (om <= band[1] + 1e-9)
    ov = lambda q: np.trapezoid(q[:, k], om[k], axis=1) / np.pi
    r = dict(om=om, M=M, band=ov(M), total=np.trapezoid(M, om, axis=1) / np.pi)
    if B:
        rng = np.random.default_rng(seed)
        E = V["E"] - V["E"].mean(0)
        G, N1, N2 = [], [], []
        nul = [_null(Z, a, [b], p, p, D, False) for a, b in ((i, j), (j, i))]
        for b in range(B):
            for a, (C, U) in enumerate([(V["A"], E)] + nul):
                z = np.vstack([Z[:p], np.empty((T - p, n))])
                u = U[rng.integers(0, len(U), T - p)]
                for t in range(p, T):
                    z[t] = z[t - p:t][::-1].ravel() @ C + u[t - p]
                v = var(z - z.mean(0), p, D)
                if np.abs(v["roots"]).max() >= .999:
                    continue
                q = _partial(v["A"].T, v["S"], io, i3, om, m, Jt)
                (G, N1, N2)[a].append(q if a == 0 else q[a - 1])
        a = (1 - lev) / 2
        if len(G) > 20 and min(len(N1), len(N2)) > 20:
            G, N1, N2 = np.array(G), np.array(N1), np.array(N2)
            r["ci"] = np.quantile(G, [a, 1 - a], axis=0)
            r["cv"] = np.array([np.quantile(N1, .95, axis=0), np.quantile(N2, .95, axis=0)])
            s = [np.trapezoid(q[:, k], om[k], axis=1) / np.pi for q in (N1, N2)]
            r["pband"] = [float((1 + (q >= o).sum()) / (1 + len(q))) for q, o in zip(s, r["band"][:2])]
            r["cib"] = np.quantile(np.trapezoid(G[:, :, k], om[k], axis=2) / np.pi, [a, 1 - a], axis=0)
    return r


# ================================================================ instabilities (Rossi and Wang 2019)
@functools.lru_cache(None)
def instnull(q, trim, reps=6000, n=600, seed=11):
    """Simulated limits of the four statistics with q restrictions."""
    rng = np.random.default_rng(seed)
    a, b = int(round(trim * n)), int(round((1 - trim) * n))
    r = np.arange(a, b + 1) / n
    O = np.empty((reps, 4))
    for s in range(0, reps, 500):
        W = np.cumsum(rng.standard_normal((500, n, q)), 1) / np.sqrt(n)
        W1 = W[:, -1:]
        F = ((W[:, a - 1:b] - r[:, None] * W1) ** 2).sum(2) / (r * (1 - r)) + (W1 ** 2).sum(2)
        O[s:s + 500] = np.column_stack([np.log(np.exp(F / 2 - F.max(1, keepdims=True) / 2).sum(1) / n / (1 - 2 * trim)) + F.max(1) / 2, F.sum(1) / n / (1 - 2 * trim), (W ** 2).sum(2).mean(1), F.max(1)])
    return O


INST = ("Exponential Wald", "Mean Wald", "Nyblom", "Largest Wald")


def robust(Z, i, J, lags, trim=.15, cov="iid", bw=None, h=0, const=True):
    """No causality at any date: tests that keep their power when the effect appears, disappears or changes. lags: list;
    h: horizon of the local projection beyond the next period; cov: iid, hc, hac."""
    T, n = Z.shape
    m = max(lags)
    J = list(np.atleast_1d(J))
    L = np.column_stack([Z[m - l:T - l] for l in lags])           # by lag, then series
    Y = Z[m + h:, i]
    L = L[:len(Y)]
    k = np.array([(c % n) in J for c in range(L.shape[1])])
    X = L[:, k]
    U = np.column_stack(([np.ones(len(Y))] if const else []) + [L[:, ~k]])
    N, q = X.shape
    if N < 2 * q + U.shape[1] + 10:
        raise ModelError("Too few periods for these lags.")
    s = lambda a: a / np.maximum(np.abs(a).max(0), 1e-300)
    sx = np.abs(X).max(0)
    X, U = X / sx, s(U)
    if cov == "hac" and not bw:
        bw = max(h, int(4 * (N / 100) ** (2 / 9)))
    t0, t1 = int(round(N * trim)), int(round(N * (1 - trim)))
    W = np.full(N, np.nan)
    Pm = lambda a, b: a - b @ np.linalg.lstsq(b, a, rcond=None)[0]
    b12 = np.full((N, 2), np.nan)

    def wald(X, k0):
        Xt = Pm(X, U)
        G = np.linalg.pinv(Xt.T @ Xt)
        b = G @ (Xt.T @ Y)
        e = Pm(Y, np.column_stack([X, U]))
        if cov == "iid":
            V = G * (e @ e) / N
        else:
            g = Xt * e[:, None]
            S = g.T @ g
            for l in range(1, bw + 1 if cov == "hac" else 1):
                c = (1 - l / (bw + 1)) * g[l:].T @ g[:-l]
                S = S + c + c.T
            V = G @ S @ G
        return float(b @ np.linalg.pinv(V) @ b), b
    for t in range(t0, t1 + 1):
        d = (np.arange(N) < t)[:, None]
        W[t - 1], b = wald(np.column_stack([X * d, X * ~d]), t)
        b12[t - 1] = (b[:q] / sx).sum(), (b[q:] / sx).sum()
    w = W[t0 - 1:t1]
    # Nyblom
    e = Pm(Y, U)
    Xt = Pm(X, U)
    g = Xt * e[:, None]
    O = Xt.T @ Xt / N * (e @ e) / (N - q)
    if cov != "iid":
        O = g.T @ g / N
        for l in range(1, bw + 1 if cov == "hac" else 1):
            c = (1 - l / (bw + 1)) * g[l:].T @ g[:-l] / N
            O = O + c + c.T
    C = np.cumsum(g, 0) / np.sqrt(N)
    ny = float(np.einsum("ti,ij,tj->", C, np.linalg.pinv(O), C) / N)
    S = [float(np.log(np.exp((w - w.max()) / 2).sum() / N / (1 - 2 * trim)) + w.max() / 2), float(w.sum() / N / (1 - 2 * trim)), ny, float(w.max())]
    M = instnull(q, round(trim, 3))
    p = [float((M[:, c] >= S[c]).mean()) for c in range(4)]
    w0, _ = wald(X, 0)
    off = m + h
    path = np.full(T, np.nan)
    path[off:] = W
    co = np.full((T, 2), np.nan)
    co[off:] = b12
    return dict(stat=S, p=p, cv=np.quantile(M, [.9, .95, .99], axis=0), path=path, coef=co, at=off + int(np.nanargmax(W)), full=w0, pfull=float(stats.chi2.sf(w0, q)), q=q, bw=bw, N=N)


# ================================================================ nonlinear causality
@pjit
def _corr(x, y, l, eps):
    """For each date, shares of close dates: past of y; past of x and y; past of y and present y; all three."""
    n = len(y) - l
    C = np.zeros((n, 4))
    I = np.zeros((n, n), np.uint8)
    for i in prange(n):
        for j in range(n):
            if i == j:
                continue
            a = b = True
            for s in range(l):
                a = a and abs(y[i + s] - y[j + s]) <= eps
                b = b and abs(x[i + s] - x[j + s]) <= eps
            if not a:
                continue
            z = abs(y[i + l] - y[j + l]) <= eps
            C[i, 0] += 1
            C[i, 1] += b
            C[i, 2] += z
            C[i, 3] += b and z
            I[i, j] = 1 + 2 * b + 4 * z
    return C / (n - 1), I


@pjit
def _proj(I, C):
    n = len(C)
    h = np.zeros(n)
    for i in prange(n):
        for j in range(n):
            v = I[i, j]
            if v:
                b, z = (v & 2) > 0, (v & 4) > 0
                h[i] += C[j, 3] + (C[j, 0] if b and z else 0.) - (C[j, 2] if b else 0.) - (C[j, 1] if z else 0.)
    return h / (n - 1)


def _hac(g):
    g = g - g.mean(0)
    n = len(g)
    K = int(n ** .25)
    S = g.T @ g / n
    for l in range(1, K + 1):
        c = g[l:].T @ g[:-l] / n
        S = S + (1 - l / (K + 1)) * (c + c.T)
    return S


def nonlinear(x, y, l=1, eps=1.5):
    """x does not cause y in any form: Hiemstra-Jones and Diks-Panchenko, on standardised series. One-sided normal statistics."""
    x, y = (np.ascontiguousarray((a - a.mean()) / a.std()) for a in (x, y))
    C, I = _corr(x, y, l, eps)
    n = len(C)
    A = C[:, 3] * C[:, 0] - C[:, 1] * C[:, 2]
    v = _hac((A + _proj(I, C))[:, None])[0, 0]
    dp = float(np.sqrt(n) * A.mean() / np.sqrt(v)) if v > 0 else np.nan
    m = C.mean(0)
    if m.min() * n * (n - 1) / 2 < 30:      # too few pairs of similar periods for the normal distribution
        return dict(dp=np.nan, pdp=np.nan, hj=np.nan, phj=np.nan, n=n)
    g = np.array([m[3] / m[1], m[2] / m[0]]) if m[1] > 0 and m[0] > 0 else np.array([np.nan, np.nan])
    J = np.array([m[2] / m[0] ** 2, -m[3] / m[1] ** 2, -1 / m[0], 1 / m[1]])
    s = 4 * J @ _hac(C) @ J
    hj = float(np.sqrt(n) * (g[0] - g[1]) / np.sqrt(s)) if s > 0 else np.nan
    return dict(dp=dp, pdp=float(stats.norm.sf(dp)), hj=hj, phj=float(stats.norm.sf(hj)), n=n)


# ================================================================ causality in variance
def _garchseries(e):
    from .cvol import garch
    g = garch(e)
    h = g["h"]
    u = e - e.mean()
    # derivatives of the variance
    G = np.zeros((len(u), 3))
    for t in range(1, len(u)):
        G[t] = np.array([1, u[t - 1] ** 2, h[t - 1]]) + g["b"] * G[t - 1]
    return g, h, u, G / h[:, None]


def invariance(x, y, M=5):
    """x does not cause y in mean or in variance, from residuals of GARCH(1,1): cross correlations (Cheung-Ng, Hong) and the
    score test of Hafner and Herwartz."""
    (gx, hx, ux, _), (gy, hy, uy, Dy) = _garchseries(x), _garchseries(y)
    zx, zy = ux / np.sqrt(hx), uy / np.sqrt(hy)
    n = len(x)
    o = {}
    for k, (a, b) in dict(mean=(zx, zy), var=(zx ** 2, zy ** 2)).items():
        a, b = (a - a.mean()) / a.std(), (b - b.mean()) / b.std()
        r = np.array([(b[l:] @ a[:n - l]) / n for l in range(0, M + 1)])
        s = n * (r[1:] ** 2).sum()
        l = np.arange(1, n)
        w = np.where(l <= M, 1 - l / (M + 1), 0) ** 2
        r2 = np.concatenate([r[1:] ** 2, np.zeros(n - 1 - M)])
        c, d = ((1 - l / n) * w).sum(), ((1 - l / n) * (1 - (l + 1) / n) * w ** 2).sum()
        q = (n * (w * r2).sum() - c) / np.sqrt(2 * d)
        o[k] = dict(r=r, cn=float(s), pcn=float(stats.chi2.sf(s, M)), hong=float(q), ph=float(stats.norm.sf(q)))
    v = (zy ** 2 - 1)[1:]
    Zj = np.column_stack([ux[:-1] ** 2, hx[:-1]])
    Zj = Zj / Zj.mean(0)
    X = Dy[1:]
    X = X / np.maximum(np.abs(X).max(0), 1e-300)
    s = Zj.T @ v
    V = (v ** 2).mean() * (Zj.T @ Zj - Zj.T @ X @ np.linalg.pinv(X.T @ X) @ X.T @ Zj)
    lm = float(s @ np.linalg.pinv(V) @ s)
    o["lm"] = (lm, float(stats.chi2.sf(lm, 2)))
    o["garch"] = (gx, gy)
    return o
