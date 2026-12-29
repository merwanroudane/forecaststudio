"""Quantile-on-quantile regressions: one regressor, additive, moderated, causal, split-sample; kernel-regularised versions.

References: Sim and Zhou (2015), Sinha et al. (2023), Adebayo et al. (2024), Hainmueller and Hazlett (2014).
"""
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from scipy import stats
from .base import ModelError
from .nbx import ca
from .qr import QR, bw, boots, loss, rqs, wquant, wrq


def ecdf(x):
    return stats.rankdata(x) / (len(x) + 1)


def silverman(x):
    s = min(np.std(x, ddof=1), stats.iqr(x) / 1.349) or np.std(x, ddof=1)
    return .9 * s * len(x) ** -.2


def weights(x, tau, h, how="cdf"):
    """Gaussian weights around the quantile tau of x, on the scale of the distribution function or of the values."""
    if how == "cdf":
        w = stats.norm.pdf((ecdf(x) - tau) / h)
    else:
        w = stats.norm.pdf((x - np.quantile(x, tau)) / (h * np.std(x, ddof=1)))
    return w * len(x) / w.sum()


def _asym(y, D, w, th, b):
    """Sandwich standard errors of a locally weighted quantile regression."""
    n, S = len(y), np.empty((len(th), D.shape[1]))
    ne = w.sum() ** 2 / (w ** 2).sum()
    for i, t in enumerate(th):
        h = bw(t, max(ne, 10))
        d = D @ (wrq(D, y, t + h, w) - wrq(D, y, t - h, w))
        f = np.maximum(0, 2 * h / np.where(np.abs(d) < 1e-12, 1e-12, d))
        f = np.minimum(f, np.quantile(f, .99))
        H = np.linalg.pinv((D * (w * f)[:, None]).T @ D)
        S[i] = np.sqrt(np.maximum(np.diag(H @ ((D * (w ** 2)[:, None]).T @ D) @ H) * t * (1 - t), 0))
    return S


def build(y, x, Z=None, ylag=1, xlag=0, how="none"):
    """Aligned rows: response, focal regressor, own lags, other regressors. xlag > 0: a causal version, the other regressors are lagged as well."""
    n, p = len(y), max(ylag, xlag)
    Yl = np.column_stack([y[p - l:n - l] for l in range(1, ylag + 1)]) if ylag else np.empty((n - p, 0))
    Zz = np.empty((n - p, 0)) if Z is None or how == "none" else Z[p - xlag:n - xlag]
    return y[p:], x[p - xlag:n - xlag], Yl, Zz


def design(x, Yl, Z, tau, how, i=None):
    """Regressors centred at their own quantile tau; interactions centred at the product of the quantiles."""
    n = len(x)
    q, zq = np.quantile(x, tau), np.quantile(Z, tau, axis=0) if Z.shape[1] else np.zeros(0)
    P = [np.ones(n), x - q] + [Yl[:, j] for j in range(Yl.shape[1])] + [Z[:, j] - zq[j] for j in range(Z.shape[1])]
    if how == "inter":
        P += [x * Z[:, j] - q * zq[j] for j in range(Z.shape[1])]
    return ca(np.column_stack(P))


def grid(y, x, th, ta, Z=None, how="none", ylag=1, xlag=0, h=.05, kern="cdf", method="kernel", se="pairs", B=200, seed=1, L=None, minobs=20, names=None, cb=None, workers=2):
    """Slopes for every pair (quantile of y, quantile of x). how: none, add (other regressors) or inter (with interactions). method: kernel or subset."""
    Y, X, Yl, Zz = build(y, x, Z, ylag, xlag, how)
    n = len(Y)
    if n < 20:
        raise ModelError(f"Only {n} periods can be used. Quantile-on-quantile regressions need at least 20.")
    th, ta = np.asarray(th, float), np.asarray(ta, float)
    if h == "auto":
        h = silverman(ecdf(X) if kern == "cdf" else X / np.std(X, ddof=1))
    L = L or max(2, int(np.ceil(n ** (1 / 3))))
    k = 2 + Yl.shape[1] + Zz.shape[1] * (2 if how == "inter" else 1)
    C, S, R1, ne = np.full((len(th), len(ta), k), np.nan), np.full((len(th), len(ta), k), np.nan), np.full((len(th), len(ta)), np.nan), np.empty(len(ta))
    D = np.full((B, len(th), len(ta)), np.nan) if se in ("pairs", "block") else None
    done = [0]

    def one(j):
        A = design(X, Yl, Zz, ta[j], how)
        if method == "subset":
            s = X <= np.quantile(X, ta[j])
            if s.sum() < max(minobs, k + 5):
                return
            A, v = ca(A[s]), Y[s]
            A[:, 1] = X[s]
            w = np.ones(len(v))
        else:
            v, w = Y, weights(X, ta[j], h, kern)
        ne[j] = w.sum() ** 2 / (w ** 2).sum()
        b = np.array([wrq(A, v, t, w) for t in th])
        C[:, j] = b
        for i, t in enumerate(th):
            l0 = loss(v - wquant(v, t, w), t, w)
            R1[i, j] = max(0., 1 - loss(v - A @ b[i], t, w) / l0) if l0 > 0 else np.nan
        if D is not None:
            d = boots(A, v, w, th, B, seed, 1 if se == "pairs" else min(L, len(v) // 3))
            S[:, j] = np.nanstd(d, 0, ddof=1)
            D[:, :, j] = d[:, :, 1]
        elif se == "asym":
            S[:, j] = _asym(v, A, w, th, b)
        done[0] += 1
        if cb:
            cb(done[0] / len(ta))
    if workers > 1:
        with ThreadPoolExecutor(workers) as ex:
            f = [ex.submit(one, j) for j in range(len(ta))]
            for a in f:
                a.result()
    else:
        for j in range(len(ta)):
            one(j)
    with np.errstate(all="ignore"):
        P = 2 * stats.t.sf(np.abs(C / S), max(n - k, 1))
    zn = list(names or [f"z{i + 1}" for i in range(Zz.shape[1])])
    nm = ["Constant", "Slope"] + [f"Own lag {l}" for l in range(1, ylag + 1)] + zn + ([f"x × {a}" for a in zn] if how == "inter" else [])
    return dict(th=th, ta=ta, b=C[:, :, 1], se=S[:, :, 1], p=P[:, :, 1], C=C, S=S, P=P, R1=R1, D=D, names=nm, n=n, h=h, L=L, k=k, eff=ne, y=Y, x=X, xq=np.quantile(X, ta), method=method, kern=kern)


def gridtests(G):
    """Bootstrap tests about the whole surface: sup and mean of squared studentised deviations."""
    D, b, th, ta = G["D"], G["b"], G["th"], G["ta"]
    ok = np.isfinite(b).all(0)
    b, D, ta = b[:, ok], D[:, :, ok], ta[ok]
    D = D[np.isfinite(D).all((1, 2))]
    if len(D) < 20 or not ok.any():
        return []
    T = np.round(th, 6)
    i1 = [i for i, t in enumerate(T) if t < .5 and (T == round(1 - t, 6)).any()]
    i2 = [int(np.flatnonzero(T == round(1 - T[i], 6))[0]) for i in i1]
    F = [("The slope is zero for every pair", lambda v: v)]
    if i1:
        F.append(("Low and high quantiles of the response have the same slope", lambda v: v[..., i1, :] - v[..., i2, :]))
    F += [("The slope does not change with the quantile of the response", lambda v: v - v.mean(-2, keepdims=True)), ("The slope does not change with the quantile of the regressor", lambda v: v - v.mean(-1, keepdims=True))]
    out = []
    for n, f in F:
        z = f(D) - f(b)
        s = z.std(0, ddof=1)
        a, z = np.abs(f(b) / s), np.abs(z / s)
        ks, cv = z.max((1, 2)), (z ** 2).mean((1, 2))
        i = np.unravel_index(a.argmax(), a.shape)
        out.append((n, float(a.max()), float((1 + (ks >= a.max()).sum()) / (1 + len(z))), float((a ** 2).mean()), float((1 + (cv >= (a ** 2).mean()).sum()) / (1 + len(z))), i))
    return out


def difference(G):
    """Slope at quantile t of the response minus slope at 1 - t."""
    th = np.round(G["th"], 6)
    I = [(i, int(np.flatnonzero(th == round(1 - t, 6))[0])) for i, t in enumerate(th) if t < .5 and (th == round(1 - t, 6)).any()]
    if not I or G["D"] is None:
        return None
    a, c = [i for i, _ in I], [j for _, j in I]
    d = G["b"][a] - G["b"][c]
    s = np.nanstd(G["D"][:, a] - G["D"][:, c], 0, ddof=1)
    return dict(th=G["th"][a], d=d, se=s, p=2 * stats.norm.sf(np.abs(d / s)))


def compare(G, se="nid"):
    """Ordinary quantile regression against the slopes averaged over the quantiles of the regressor."""
    X = np.column_stack([np.ones(G["n"]), G["x"]])
    q = QR(G["y"], X, G["th"], ["Constant", "x"], se)
    a = np.nanmean(G["b"], 1)
    s = np.nanstd(np.nanmean(G["D"], 2), 0, ddof=1) if G["D"] is not None else np.full(len(a), np.nan)
    return dict(qr=q.B[:, 1], qrse=q.s[:, 1], qrp=q.p[:, 1], avg=a, se=s)


# ================================================================ kernel-regularised least squares
class KRLS:
    """Gaussian kernel ridge regression with pointwise marginal effects; the penalty is chosen by leave-one-out errors."""

    def __init__(self, y, X, lam=None, sigma=None, var=True):
        self.y, self.X = y, X
        n, d = X.shape
        self.n, self.d = n, d
        self.xm, self.xs, self.ym, self.ys = X.mean(0), X.std(0, ddof=1), y.mean(), y.std(ddof=1)
        if (self.xs == 0).any() or self.ys == 0:
            raise ModelError("A series does not vary in this part of the sample.")
        self.Z, v = (X - self.xm) / self.xs, (y - self.ym) / self.ys
        self.v, self.sigma = v, sigma or float(d)
        self.K = self._kern(self.Z)
        w, U = np.linalg.eigh(self.K)
        w, U = np.maximum(w[::-1], 0), U[:, ::-1]
        self.w, self.U, self.Uy, self.U2 = w, U, U.T @ v, U ** 2
        self.lam = lam or self._search()
        self.c = U @ (self.Uy / (w + self.lam))
        f = self.K @ self.c
        self.fit = f * self.ys + self.ym
        self.u = y - self.fit
        self.R2, self.edf = 1 - self.u.var() / y.var(), float((w / (w + self.lam)).sum())
        self.dx = -2 / self.sigma * (self.Z * f[:, None] - self.K @ (self.c[:, None] * self.Z)) * self.ys / self.xs
        self.ame = self.dx.mean(0)
        self.loo = self._loss(self.lam) * self.ys
        if var:
            s2 = float((v - f) @ (v - f)) / n
            g = np.array([self.K @ self.Z[:, j] - self.Z[:, j] * self.K.sum(0) for j in range(d)])      # sums over i of (z_i - z_l) K_il
            q = (g @ U) ** 2 / (w + self.lam) ** 2
            self.se = np.sqrt(s2 * (2 / self.sigma) ** 2 * q.sum(1)) / n * self.ys / self.xs
            self.p = 2 * stats.t.sf(np.abs(self.ame / self.se), n - d)

    def _kern(self, A, B=None):
        B = self.Z if B is None else B
        q = (A ** 2).sum(1)[:, None] + (B ** 2).sum(1) - 2 * A @ B.T
        return np.exp(-np.maximum(q, 0) / self.sigma)

    def _loss(self, l):
        a = 1 / (self.w + l)
        return float((((self.U @ (self.Uy * a)) / (self.U2 @ a)) ** 2).sum())

    def _search(self):
        n, w = self.n, self.w
        tol, U = 1e-3 * n, float(n)
        while (w / (w + U)).sum() < 1:
            U -= 1
        q, L = int(np.argmin(np.abs(w - w[0] / 1000))) + 1, np.finfo(float).eps
        while (w / (w + L)).sum() > q:
            L += .05
        g = .381966
        a, b = L + g * (U - L), U - g * (U - L)
        A, C = self._loss(a), self._loss(b)
        while abs(A - C) > tol:
            if A < C:
                U, b, C = b, a, A
                a = L + g * (U - L)
                A = self._loss(a)
            else:
                L, a, A = a, b, C
                b = U - g * (U - L)
                C = self._loss(b)
        return a if A < C else b

    def predict(self, X):
        return self._kern((X - self.xm) / self.xs) @ self.c * self.ys + self.ym


def _fast(y, X, lam, sigma, j):
    """Pointwise effects of regressor j for a given penalty."""
    xs, ys = X.std(0, ddof=1), y.std(ddof=1)
    if (xs == 0).any() or ys == 0:
        return None
    Z, v = (X - X.mean(0)) / xs, (y - y.mean()) / ys
    q = (Z ** 2).sum(1)
    K = np.exp(-np.maximum(q[:, None] + q - 2 * Z @ Z.T, 0) / sigma)
    A = K.copy()
    A[np.diag_indices(len(y))] += lam
    c = np.linalg.solve(A, v)
    return -2 / sigma * (Z[:, j] * (K @ c) - K @ (c * Z[:, j])) * ys / xs[j]


def qqkrls(y, X, j, th, ta, lam=None, sigma=None, minobs=20, B=100, seed=1, side="low", h=.15, cb=None, workers=2):
    """Kernel regression on the periods where the regressor is at most (or at least, or near) its quantile; quantiles of the marginal effects."""
    n, d = X.shape
    x, F = X[:, j], ecdf(X[:, j])
    E, S, N, R2 = np.full((len(th), len(ta)), np.nan), np.full((len(th), len(ta)), np.nan), np.zeros(len(ta), int), np.full(len(ta), np.nan)
    D = np.full((B, len(th), len(ta)), np.nan)
    done = [0]

    def one(i):
        q = np.quantile(x, ta[i])
        s = x <= q if side == "low" else x >= q if side == "high" else np.abs(F - ta[i]) <= h
        N[i] = s.sum()
        if N[i] >= minobs and (X[s].std(0) > 0).all():
            m = KRLS(y[s], X[s], lam, sigma, var=False)
            R2[i], E[:, i] = m.R2, np.quantile(m.dx[:, j], th)
            g = np.random.default_rng([seed, i])
            for b in range(B):
                r = g.integers(0, N[i], N[i])
                e = _fast(m.y[r], m.X[r], m.lam, m.sigma, j)
                if e is not None:
                    D[b, :, i] = np.quantile(e, th)
            if B:
                S[:, i] = np.nanstd(D[:, :, i], 0, ddof=1)
        done[0] += 1
        if cb:
            cb(done[0] / len(ta))
    with ThreadPoolExecutor(workers) as ex:
        for f in [ex.submit(one, i) for i in range(len(ta))]:
            f.result()
    if np.isnan(E).all():
        raise ModelError("No quantile of the regressor leaves enough periods. Lower the smallest number of periods.")
    with np.errstate(all="ignore"):
        p = 2 * stats.norm.sf(np.abs(E / S))
    return dict(th=np.asarray(th, float), ta=np.asarray(ta, float), b=E, se=S, p=p, D=D if B else None, N=N, R2=R2)
