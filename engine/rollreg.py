"""Rolling, recursive and discounted regression: paths of the coefficients, tests that they do not move, residual tests in every window, forecasts."""
import math
import numpy as np
from scipy import stats
from .base import ModelError
from .lsq import LS, recursive

TESTS = {"reccus": "Recursive CUSUM", "olscus": "Least-squares CUSUM", "recmos": "Recursive MOSUM", "olsmos": "Least-squares MOSUM", "re": "Recursive estimates", "me": "Moving estimates", "score": "Score CUSUM, coefficients and variance"}


def _pinv(A):
    """Inverse of symmetric matrices, safe when a term does not vary in a window."""
    w, U = np.linalg.eigh(A)
    c = w > 1e-10 * w[..., -1:]
    return (U * np.where(c, 1 / np.where(c, w, 1), 0.)[..., None, :]) @ np.swapaxes(U, -1, -2)


def _scale(Z):
    s = np.sqrt((Z ** 2).mean(0))
    return Z / s, s


def bounds(n, k, how, w, step=1, start=None):
    """First and last+1 rows of every window."""
    a = max(k + 2, start or w)
    e = np.arange(a if how != "roll" else w, n + 1)
    e = e[::-1][::step][::-1]
    if how == "back":                                        # the end stays, the start moves
        return np.array([(n - i, n) for i in e[::-1]])
    return np.array([(i - w if how == "roll" else 0, i) for i in e])


def paths(y, Z, W, vce="ols", bw=None, lam=None, groups=None, al=None):
    """Regression in every window. lam: weight of the period before relative to a period (discounted least squares). groups, al: columns for the long run."""
    n, k = Z.shape
    X, s = _scale(Z)
    m = len(W)
    B, SE = np.full((m, k), np.nan), np.full((m, k), np.nan)
    r = {a: np.full(m, np.nan) for a in ("r2", "ar2", "s", "F", "pF", "dw", "n", "aic", "bic")}
    LR = {g: np.full((m, 2), np.nan) for g in (groups or {})}
    const = np.ptp(Z, axis=0) < 1e-12
    for i, (a, b) in enumerate(W):
        x, v = X[a:b], y[a:b]
        N = b - a
        g = None if lam is None else lam ** np.arange(N - 1, -1, -1.)
        q = x if g is None else x * g[:, None]
        P = _pinv(q.T @ x)
        be = P @ (q.T @ v)
        e = v - x @ be
        neff = N if g is None else g.sum()
        df = max(neff - k, 1)
        s2 = float(e @ e if g is None else g @ e ** 2) / df
        if vce == "ols":
            V = P * s2 if g is None else s2 * P @ (q.T @ q) @ P
        else:
            h = np.einsum("ij,jk,ik->i", q, P, x) if vce == "hc3" else 0.
            u = q * (e / np.maximum(1 - h, 1e-6) if vce == "hc3" else e)[:, None]
            S = u.T @ u
            if vce == "hac":
                L = min(int(bw if bw is not None else 4 * (N / 100) ** (2 / 9)), N - 2)
                for j in range(1, L + 1):
                    c = u[j:].T @ u[:-j]
                    S += (1 - j / (L + 1)) * (c + c.T)
            V = P @ S @ P * (1. if vce == "hc3" else neff / df)
        d = np.sqrt(np.maximum(np.diag(V), 0))
        ok = np.diag(P) > 1e-12
        B[i], SE[i] = np.where(ok, be / s, np.nan), np.where(ok & (d > 0), d / s, np.nan)
        c = v.mean() if g is None else g @ v / g.sum()
        tss = float(((v - c) ** 2).sum() if g is None else g @ (v - c) ** 2)
        ssr = s2 * df
        r["r2"][i] = 1 - ssr / tss if tss > 0 else np.nan
        r["ar2"][i] = 1 - (1 - r["r2"][i]) * (neff - 1) / df
        r["s"][i], r["n"][i] = math.sqrt(s2), N
        r["dw"][i] = float(np.sum(np.diff(e) ** 2) / (e @ e)) if e @ e > 0 else np.nan
        r["aic"][i] = math.log(max(ssr / neff, 1e-300)) + 2 * k / neff
        r["bic"][i] = math.log(max(ssr / neff, 1e-300)) + k * math.log(neff) / neff
        j = np.flatnonzero(ok & ~const)
        if len(j):
            r["F"][i] = float(be[j] @ _pinv(V[np.ix_(j, j)]) @ be[j]) / len(j)
            r["pF"][i] = stats.f.sf(r["F"][i], len(j), df)
        for g_, ix in (groups or {}).items():                # long run
            D = 1 - (be[al] / s[al]).sum()
            t = (be[ix] / s[ix]).sum() / D
            w = np.zeros(k)
            w[ix] = 1 / D
            w[al] += t / D
            w = w / s
            LR[g_][i] = t, math.sqrt(max(w @ V @ w, 0))
    r.update(B=B, SE=SE, LR=LR, W=np.asarray(W), df=np.maximum(r["n"] - k, 1))
    return r


def sizes(y, Z, ws):
    """Coefficients of rolling windows of every length: list of (length, coefficients by end)."""
    n, k = Z.shape
    X, s = _scale(Z)
    C = np.concatenate([np.zeros((1, k, k)), np.cumsum(X[:, :, None] * X[:, None, :], 0)])
    c = np.concatenate([np.zeros((1, k)), np.cumsum(X * y[:, None], 0)])
    out = []
    for w in ws:
        B = np.full((n, k), np.nan)
        B[w - 1:] = (_pinv(C[w:] - C[:-w]) @ (c[w:] - c[:-w])[:, :, None])[:, :, 0] / s
        out.append(B)
    return out


def _draws(e, B, rng, how, l):
    n = len(e)
    if how == "block":                                       # moving blocks keep the autocorrelation
        l = l or max(2, int(round(1.75 * n ** (1 / 3))))
        i = rng.integers(0, n - l + 1, (B, -(-n // l)))
        x = e[(i[:, :, None] + np.arange(l)).reshape(B, -1)[:, :n]]
        return (x - x.mean(1)[:, None]).T
    return e[:, None] * rng.choice([-1., 1.], (n, B))


def _stats(Y, X, h, a, lite=True):
    """The seven processes for every column of Y (n x B). X: scaled regressors."""
    n, k = X.shape
    A = X.T @ X
    P = _pinv(A)
    c = np.cumsum(X[:, :, None] * Y[:, None, :], 0)          # n x k x B
    S = np.cumsum(X[:, :, None] * X[:, None, :], 0)
    b = P @ c[-1]
    E = Y - X @ b
    ssr = (E ** 2).sum(0)
    sg = np.sqrt(ssr / (n - k))

    def root(M):                                             # regressors of the window itself, Kuan and Chen (1994)
        w, U = np.linalg.eigh(M)
        return (U * np.sqrt(np.maximum(w, 0))[..., None, :]) @ np.swapaxes(U, -1, -2)
    Pt = _pinv(S[a - 1:-1])                                  # known one period before
    bt = Pt @ c[a - 1:-1]
    x = X[a:]
    f = np.sqrt(1 + np.einsum("ti,tij,tj->t", x, Pt, x))
    v = (Y[a:] - np.einsum("ti,tib->tb", x, bt)) / f[:, None]
    m = len(v)
    sr = v.std(0, ddof=1)
    j = np.arange(1, m + 1) / m
    out = {}
    W = np.cumsum(v, 0) / (sr * math.sqrt(m))
    out["reccus"] = W, 1 + 2 * j
    O = np.cumsum(E, 0) / (sg * math.sqrt(n))
    out["olscus"] = O, np.ones(n)
    q = max(int(m * h), 2)
    z = np.vstack([np.zeros(W.shape[1]), W])
    out["recmos"] = z[q:] - z[:-q], np.ones(m - q + 1)
    q = max(int(n * h), k + 2)
    z = np.vstack([np.zeros(O.shape[1]), O])
    out["olsmos"] = z[q:] - z[:-q], np.ones(n - q + 1)
    D = root(S[a - 1:] / np.arange(a, n + 1)[:, None, None]) @ (np.concatenate([bt, b[None]]) - b) * (np.arange(a, n + 1)[:, None, None] / (sg * math.sqrt(n)))
    out["re"] = D, np.ones(len(D))
    z = np.concatenate([np.zeros((1, k, Y.shape[1])), c])
    zz = np.concatenate([np.zeros((1, k, k)), S])
    bw = _pinv(zz[q:] - zz[:-q]) @ (z[q:] - z[:-q])
    out["me"] = root((zz[q:] - zz[:-q]) / q) @ (bw - b) * (q / (sg * math.sqrt(n))), np.ones(len(bw))
    s2 = ssr / n
    g = np.concatenate([X[:, :, None] * E[:, None, :], (E ** 2 - s2)[:, None, :]], 1)
    J = np.einsum("tib,tjb->bij", g, g) / n
    w, U = np.linalg.eigh(J)
    H = np.einsum("bij,bj,bkj->bik", U, 1 / np.sqrt(np.maximum(w, 1e-10 * w[:, -1:])), U)
    out["score"] = np.einsum("bij,tjb->tib", H, np.cumsum(g, 0)) / math.sqrt(n), np.ones(n)
    sup = {i: (np.abs(p) / (l[:, None] if p.ndim == 2 else l[:, None, None])).max(tuple(range(p.ndim - 1))) for i, (p, l) in out.items()}
    d = np.sqrt(np.maximum(np.diag(P), 1e-300))              # each coefficient by itself, in units of its error in a window
    dev = (bw - b) / (d[:, None] * sg * math.sqrt(n / q))
    each = np.abs(dev).max(0), dev.std(0)
    dr = np.concatenate([bt, b[None]]) - b
    each2 = (np.abs(dr) * np.sqrt(np.arange(a, n + 1) / n)[:, None, None] / (d[:, None] * sg)).max(0)
    return (sup, each, each2) if lite else (sup, each, each2, out, dict(q=q, a=a, m=m, qr=max(int(m * h), 2)))


def fluct(y, Z, w, B=499, seed=1, how="wild", l=0, cb=None):
    """Generalized fluctuation tests (Kuan and Hornik 1995; Zeileis 2005). p-values and 5% limits from samples with constant coefficients and the same regressors."""
    n, k = Z.shape
    X = _scale(Z)[0]
    a = k
    while a < n - 5 and np.linalg.cond(X[:a]) > 1e5:
        a += 1
    h = w / n
    s, each, each2, pr, inf = _stats(y[:, None], X, h, a, False)
    e = y - X @ (_pinv(X.T @ X) @ (X.T @ y))
    lev = np.einsum("ij,jk,ik->i", X, _pinv(X.T @ X), X)
    e = e / np.sqrt(np.maximum(1 - lev, .05))
    rng = np.random.default_rng(seed)
    c = max(10, min(100, int(4e7 / (n * k * max(k, 4)))))
    G = []
    for i in range(0, B, c):
        G.append(_stats(_draws(e, min(c, B - i), rng, how, l), X, h, a))
        if cb:
            cb(min(1., (i + c) / B))
    D = {i: np.concatenate([g[0][i] for g in G]) for i in s}
    p = lambda d, v: float((1 + (d >= v).sum()) / (len(d) + 1))
    E1, E2, E3 = (np.concatenate(v, 1) for v in ([g[1][0] for g in G], [g[1][1] for g in G], [g[2] for g in G]))
    return dict(tests=[(i, float(s[i][0]), p(D[i], s[i][0]), float(np.quantile(D[i], .95))) for i in TESTS], proc={i: (np.asarray(v[0])[..., 0], v[1]) for i, v in pr.items()}, info=inf,
                each=[dict(sup=float(each[0][j, 0]), psup=p(E1[j], each[0][j, 0]), sd=float(each[1][j, 0]), psd=p(E2[j], each[1][j, 0]), rec=float(each2[j, 0]), prec=p(E3[j], each2[j, 0]), cv=float(np.quantile(E1[j], .95))) for j in range(k)])


def chows(m, level=.05, M=None):
    """Recursive Chow tests: one step, break point (against the end) and forecast (against the start), each divided by its critical value."""
    w, a = recursive(m)[2:]
    n, k = m.n, m.k
    r0 = float(np.sum((m.y[:a] - m.Z[:a] @ np.linalg.lstsq(m.Z[:a], m.y[:a], rcond=None)[0]) ** 2))
    r = np.full(n + 1, np.nan)
    r[a] = r0
    for t in range(a, n):
        r[t + 1] = r[t] + w[t] ** 2
    M = max(M or 0, a + 2, k + 3)
    T = np.arange(M, n)                                      # row t is the first period that is tested
    d = T - k
    F1 = (r[T + 1] - r[T]) / (r[T] / d)
    N = n - T
    Fd = (r[n] - r[T]) / N / (r[T] / d)
    q = T - M + 1
    Fu = (r[T + 1] - r[M]) / q / (r[M] / (M - k))
    out = dict(at=T, one=F1, down=Fd, up=Fu)
    out["p1"], out["pd"], out["pu"] = stats.f.sf(F1, 1, d), stats.f.sf(Fd, N, d), stats.f.sf(Fu, q, M - k)
    out["r1"], out["rd"], out["ru"] = F1 / stats.f.isf(level, 1, d), Fd / stats.f.isf(level, N, d), Fu / stats.f.isf(level, q, M - k)
    return out


DG = ("Autocorrelation", "ARCH", "Constant variance", "Normality", "Functional form")


def diagwin(y, Z, W, L=1):
    """p-values of five residual tests in every window: Breusch-Godfrey, Engle, Breusch-Pagan (Koenker), Jarque-Bera, RESET."""
    out = np.full((len(W), 5), np.nan)
    X = _scale(Z)[0]

    def r2(u, A):
        e = u - A @ np.linalg.lstsq(A, u, rcond=1e-10)[0]
        t = u - u.mean()
        return 1 - float(e @ e) / float(t @ t) if t @ t > 0 else 0.
    for i, (a, b) in enumerate(W):
        x, v = X[a:b], y[a:b]
        n = b - a
        f = x @ np.linalg.lstsq(x, v, rcond=1e-10)[0]
        e = v - f
        if e @ e <= 1e-20 * (v @ v) or n < x.shape[1] + L + 3:
            continue
        lag = lambda u: np.column_stack([np.r_[np.zeros(j), u[:-j]] for j in range(1, L + 1)])
        A = np.column_stack([x, lag(e)])
        g = e - A @ np.linalg.lstsq(A, e, rcond=1e-10)[0]
        out[i, 0] = stats.chi2.sf(max(n * (1 - float(g @ g) / float(e @ e)), 0), L)
        s = e ** 2
        out[i, 1] = stats.chi2.sf(max((n - L) * r2(s[L:], np.column_stack([np.ones(n - L)] + [s[L - j:-j] for j in range(1, L + 1)])), 0), L)
        c = np.column_stack([np.ones(n), x])
        q = np.linalg.matrix_rank(c) - 1
        out[i, 2] = stats.chi2.sf(max(n * r2(s, c), 0), q) if q else np.nan
        out[i, 3] = stats.jarque_bera(e)[1]
        u = (f - f.mean()) / (f.std() + 1e-300)
        A = np.column_stack([x, u ** 2, u ** 3])
        g = v - A @ np.linalg.lstsq(A, v, rcond=1e-10)[0]
        d = n - x.shape[1] - 2
        out[i, 4] = stats.f.sf(max((float(e @ e) - float(g @ g)) / 2 / (float(g @ g) / d), 0), 2, d) if d > 1 else np.nan
    return out


def forecasts(y, Z, first, w, lam, ws, h=1):
    """Forecasts h periods ahead with observed regressors; coefficients from the data known h periods before."""
    n, k = Z.shape
    X, s = _scale(Z)
    A, c = np.cumsum(X[:, :, None] * X[:, None, :], 0), np.cumsum(X * y[:, None], 0)
    T = np.arange(first + h - 1, n)
    e = T - h                                                # last period of the estimation
    A0, c0 = np.concatenate([np.zeros((1, k, k)), A]), np.concatenate([np.zeros((1, k)), c])

    def go(lo):
        return np.einsum("ti,ti->t", X[T], (_pinv(A0[e + 1] - A0[lo]) @ (c0[e + 1] - c0[lo])[:, :, None])[:, :, 0])
    F = {"Rolling": go(np.maximum(e + 1 - w, 0)), "Recursive": go(np.zeros(len(T), int))}
    G, g, r = np.zeros((k, k)), np.zeros(k), []
    H = {}
    for t in range(n):
        G, g = lam * G + np.outer(X[t], X[t]), lam * g + X[t] * y[t]
        if t >= e[0] and t <= e[-1]:
            H[t] = _pinv(G[None])[0] @ g
    F["Discounted"] = np.array([X[a] @ H[b] for a, b in zip(T, e)])
    b = _pinv(A0[e[0] + 1][None])[0] @ c0[e[0] + 1]
    F["Fixed coefficients"] = X[T] @ b
    V = [go(np.maximum(e + 1 - v, 0)) for v in ws if v <= first]
    if len(V) > 1:
        F["Average over window lengths"] = np.mean(V, 0)
    F["Last value"] = y[e]
    return T, F


def bestwindow(y, Z, ws, first):
    """Mean squared error of forecasts one period ahead for every window length on the same periods (Pesaran and Timmermann 2007)."""
    k = Z.shape[1]
    X, s = _scale(Z)
    A, c = np.concatenate([np.zeros((1, k, k)), np.cumsum(X[:, :, None] * X[:, None, :], 0)]), np.concatenate([np.zeros((1, k)), np.cumsum(X * y[:, None], 0)])
    T = np.arange(first, len(y))
    out = []
    for w in list(ws) + [None]:
        lo = np.zeros(len(T), int) if w is None else T - w
        f = np.einsum("ti,ti->t", X[T], (_pinv(A[T] - A[lo]) @ (c[T] - c[lo])[:, :, None])[:, :, 0])
        out.append(float(np.mean((y[T] - f) ** 2)))
    return out


def gr(d, mu=.3, B=4000, seed=1):
    """Fluctuation test of Giacomini and Rossi (2010): is one forecast better than the other in some part of the sample? The 5% limit is simulated for this length."""
    P = len(d)
    m = max(int(mu * P), 4)
    L = int(P ** (1 / 3))
    u = d - d.mean()
    v = float(u @ u) / P + 2 * sum((1 - j / (L + 1)) * float(u[j:] @ u[:-j]) / P for j in range(1, L + 1))
    s = math.sqrt(max(v, 1e-300))
    c = np.r_[0, np.cumsum(d)]
    F = (c[m:] - c[:-m]) / (s * math.sqrt(m))
    Z = np.random.default_rng(seed).standard_normal((B, P))
    C = np.hstack([np.zeros((B, 1)), np.cumsum(Z, 1)])
    M = np.abs(C[:, m:] - C[:, :-m]).max(1) / math.sqrt(m)
    x = float(np.abs(F).max())
    return dict(F=F, m=m, cv=float(np.quantile(M, .95)), stat=x, p=float((1 + (M >= x).sum()) / (B + 1)))


def halves(y, Z, w, vce, bw, names):
    """First window against the last window that does not overlap with it."""
    n = len(y)
    if 2 * w > n:
        return None
    r = paths(y, Z, [(0, w), (n - w, n)], vce, bw)
    d = r["B"][1] - r["B"][0]
    s = np.sqrt((r["SE"] ** 2).sum(0))
    with np.errstate(all="ignore"):
        z = d / s
    return [(a, r["B"][0][j], r["SE"][0][j], r["B"][1][j], r["SE"][1][j], z[j], float(2 * stats.norm.sf(abs(z[j])))) for j, a in enumerate(names)]


def episodes(sig):
    """Runs of True: (first, last)."""
    x = np.flatnonzero(np.diff(np.r_[False, sig, False].astype(int)))
    return list(zip(x[::2], x[1::2] - 1))
