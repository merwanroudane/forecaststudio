"""Seasonal ARIMA models with regressors: exact and conditional likelihood, automatic choice of the orders (Hyndman and Khandakar 2008), forecasts, evaluation."""
import numpy as np
from numba import njit
from scipy import optimize, stats
from .base import ModelError

METHOD = {"CSS-ML": "Exact maximum likelihood, started from least squares", "ML": "Exact maximum likelihood, started from zero", "CSS": "Conditional least squares"}
SE = {"hess": "From the second derivatives", "opg": "From the outer product of the scores", "qml": "Robust to the distribution (sandwich)"}
IC = {"aicc": "Corrected Akaike, AICc", "aic": "Akaike, AIC", "bic": "Bayesian, BIC"}


# ============================================================ polynomials
@njit(cache=True)
def expand(phi, theta, Phi, Theta, s):
    """Coefficients of phi(B)Phi(B^s) as lags of the series, and of theta(B)Theta(B^s)."""
    p, q, P, Q = len(phi), len(theta), len(Phi), len(Theta)
    a, b = np.zeros(p + s * P), np.zeros(q + s * Q)
    a[:p] = phi
    b[:q] = theta
    for i in range(P):
        a[(i + 1) * s - 1] += Phi[i]
        for j in range(p):
            a[(i + 1) * s + j] -= Phi[i] * phi[j]
    for i in range(Q):
        b[(i + 1) * s - 1] += Theta[i]
        for j in range(q):
            b[(i + 1) * s + j] += Theta[i] * theta[j]
    return a, b


@njit(cache=True)
def _pac(z):
    """Unrestricted numbers to a stationary autoregression, through partial autocorrelations."""
    n = len(z)
    a, w = np.tanh(z), np.zeros(n)
    f = a.copy()
    for j in range(1, n):
        for k in range(j):
            w[k] = f[k] - a[j] * f[j - k - 1]
        f[:j] = w[:j]
        f[j] = a[j]
    return f


def _unpac(phi):
    a, n = np.array(phi, float), len(phi)
    r = np.zeros(n)
    for j in range(n - 1, -1, -1):
        r[j] = a[j]
        if abs(r[j]) >= 1:
            return None
        if j:
            a = (a[:j] + r[j] * a[:j][::-1]) / (1 - r[j] ** 2)
    return np.arctanh(np.clip(r, -.9999, .9999))


def roots(c):
    """Roots of 1 - c1 z - c2 z^2 - ..."""
    c = np.asarray(c, float)
    k = np.flatnonzero(np.abs(c) > 1e-8)
    return np.roots(np.r_[-c[:k[-1] + 1][::-1], 1.]) if len(k) else np.zeros(0, complex)


def _invert(th):
    """The invertible moving average with the same autocovariances."""
    th = np.asarray(th, float)
    k = np.flatnonzero(np.abs(th) > 1e-10)
    if not len(k):
        return th
    r = np.roots(np.r_[th[:k[-1] + 1][::-1], 1.])
    if (np.abs(r) >= 1).all():
        return th
    r = np.where(np.abs(r) < 1, 1 / r, r)
    c = np.ones(1, complex)
    for a in r:
        c = np.convolve(c, [1, -1 / a])
    return np.r_[c.real[1:], np.zeros(len(th) - k[-1] - 1)]


def difpoly(d, D, s):
    """Lags of the series in (1-B)^d (1-B^s)^D y = w: y = sum delta y(-i) + w."""
    c = np.ones(1)
    for _ in range(d):
        c = np.convolve(c, [1, -1])
    for _ in range(D):
        c = np.convolve(c, np.r_[1, np.zeros(s - 1), -1])
    return -c[1:]


def difference(y, d, D, s):
    for _ in range(D):
        y = y[s:] - y[:-s]
    for _ in range(d):
        y = np.diff(y, axis=0)
    return y


# ============================================================ filters
@njit(cache=True)
def _css(W, a, b):
    n, k = W.shape
    E, p, q = np.zeros((n, k)), len(a), len(b)
    for t in range(p, n):
        for c in range(k):
            e = W[t, c]
            for i in range(p):
                e -= a[i] * W[t - 1 - i, c]
            for j in range(min(t - p, q)):
                e -= b[j] * E[t - 1 - j, c]
            E[t, c] = e
    return E


@njit(cache=True)
def _p0(a, R):
    """State variance of a stationary ARMA process, by doubling."""
    r = len(R)
    T, P = np.zeros((r, r)), np.outer(R, R)
    for i in range(len(a)):
        T[i, 0] = a[i]
    for i in range(r - 1):
        T[i, i + 1] = 1
    for _ in range(40):
        A = T @ P @ T.T
        P = P + A
        if np.abs(A).max() < 1e-13 * np.abs(P).max():
            break
        T = T @ T
    return P


@njit(cache=True)
def _kf(W, a, b):
    """One-step errors of every column of W for an ARMA model with unit variance, and their variances."""
    n, k = W.shape
    r = max(len(a), len(b) + 1)
    R, A = np.zeros(r), np.zeros(r)
    R[0] = 1
    R[1:1 + len(b)] = b
    A[:len(a)] = a
    P = _p0(A, R)
    S, E, F = np.zeros((r, k)), np.empty((n, k)), np.ones(n)
    M = np.empty(r)
    steady = False
    for t in range(n):
        if not steady:
            F[t] = P[0, 0]
            for i in range(r):
                M[i] = P[i, 0] / F[t]
        for c in range(k):
            v = W[t, c] - S[0, c]
            E[t, c] = v
            for i in range(r):
                S[i, c] = A[i] * W[t, c] + (S[i + 1, c] + M[i + 1] * v if i + 1 < r else 0.)
        if not steady:
            big = 0.
            for i in range(r):
                for j in range(i, r):
                    x = R[i] * R[j]
                    if j + 1 < r:
                        x += P[i + 1, j + 1] - M[i + 1] * M[j + 1] * F[t]
                    if abs(x - P[i, j]) > big:
                        big = abs(x - P[i, j])
                    P[i, j] = x
            for i in range(r):
                for j in range(i):
                    P[i, j] = P[j, i]
            if big < 1e-13:
                steady = True
                for i in range(r):
                    M[i] = P[i, 0] / P[0, 0]
                F[t + 1:] = P[0, 0]
    return E, F, S


# ============================================================ estimation
def _hess(f, x, h):
    k = len(x)
    H = np.zeros((k, k))
    I = np.diag(h)
    for i in range(k):
        for j in range(i, k):
            H[i, j] = H[j, i] = (f(x + I[i] + I[j]) - f(x + I[i] - I[j]) - f(x - I[i] + I[j]) + f(x - I[i] - I[j])) / (4 * h[i] * h[j])
    return H


class Arima:
    """ARIMA(p,d,q)(P,D,Q)[s] with regressors. const: a mean without differencing, a drift with one difference."""

    def __init__(self, y, order=(1, 0, 0), seas=(0, 0, 0), s=1, X=None, names=(), const=True, method="CSS-ML", arlags=None, malags=None):
        self.y, self.order, self.s, self.method = np.asarray(y, float), tuple(int(a) for a in order), int(s), method
        self.seas = tuple(int(a) for a in seas) if s > 1 else (0, 0, 0)
        (p, d, q), (P, D, Q) = self.order, self.seas
        n = len(self.y)
        X = np.zeros((n, 0)) if X is None else np.asarray(X, float).reshape(n, -1)
        self.ndif = d + D * self.s
        self.trend = "mean" if const and d + D == 0 else "drift" if const and d + D == 1 else ""
        self.x0 = np.column_stack([np.ones(n) if self.trend == "mean" else np.arange(1., n + 1), X]) if self.trend else X
        self.xn = ([self.trend.capitalize()] if self.trend else []) + list(names)
        self.w = difference(np.column_stack([self.y, self.x0]), d, D, self.s)
        self.n, self.k = len(self.w), self.x0.shape[1]
        self.fa = np.array([arlags is None or i + 1 in arlags for i in range(p)], bool)
        self.fb = np.array([malags is None or i + 1 in malags for i in range(q)], bool)
        self.full = self.fa.all() and self.fb.all()
        self.cut = [int(a) for a in np.cumsum([0, p, q, P, Q])]
        self.free = np.r_[self.fa, self.fb, np.ones(P + Q, bool)]
        self.cn = [f"AR {i + 1}" for i in range(p)] + [f"MA {i + 1}" for i in range(q)] + [f"Seasonal AR {(i + 1) * self.s}" for i in range(P)] + [f"Seasonal MA {(i + 1) * self.s}" for i in range(Q)]
        self.npar = int(self.free.sum()) + self.k + 1
        if self.n - len(self.free) - self.k < 3 or self.n <= p + self.s * P + 1:
            raise ModelError("Too few periods for a model of this order.")
        if self.k:
            x = self.w[:, 1:]
            sc = np.sqrt((x ** 2).sum(0))
            if (sc < 1e-10).any():
                raise ModelError(f"{self.xn[int(np.argmin(sc))]} vanishes after differencing. Leave it out or use fewer differences.")
            if np.linalg.matrix_rank(x / sc, tol=1e-8) < self.k:
                raise ModelError("The regressors are collinear after differencing.")

    # ---- the four polynomials of the coefficient vector
    def poly(self, c):
        i = self.cut
        c = np.asarray(c, float)
        return expand(c[i[0]:i[1]], c[i[1]:i[2]], c[i[2]:i[3]], c[i[3]:i[4]], self.s)

    def _gls(self, E, sw):
        """Regression coefficients that minimise the weighted errors, and the errors."""
        z = E * sw[:, None]
        if not self.k:
            return np.zeros(0), z[:, 0]
        b = np.linalg.lstsq(z[:, 1:], z[:, 0], rcond=None)[0]
        return b, z[:, 0] - z[:, 1:] @ b

    def cssval(self, c):
        a, b = self.poly(c)
        E = _css(self.w, a, b)[len(a):]
        if not np.isfinite(E).all() or np.abs(E).max() > 1e150:
            return 1e10
        e = self._gls(E, np.ones(len(E)))[1]
        return .5 * np.log(max(e @ e / len(e), 1e-300))

    def ll(self, c, full=False):
        """Exact log-likelihood with the variance and the regression coefficients at their best values."""
        a, b = self.poly(c)
        E, F, S = _kf(self.w, a, b)
        if not (np.isfinite(F).all() and (F > 0).all() and np.isfinite(E).all()):
            return (-1e10, None, None, None, None, None) if full else -1e10
        be, z = self._gls(E, 1 / np.sqrt(F))
        s2 = max(z @ z / self.n, 1e-300)
        L = -.5 * self.n * (np.log(2 * np.pi * s2) + 1) - .5 * np.log(F).sum()
        return (L, be, s2, z, F, S) if full else L

    def _tr(self, z):
        """Unrestricted numbers to coefficients inside the stationary and invertible region."""
        i = self.cut
        return np.r_[_pac(z[i[0]:i[1]]), -_pac(z[i[1]:i[2]]), _pac(z[i[2]:i[3]]), -_pac(z[i[3]:i[4]])]

    def _stable(self, c):
        i = self.cut
        return all(not len(r) or np.abs(r).min() > 1.0001 for r in (roots(c[i[0]:i[1]]), roots(c[i[2]:i[3]]), roots(-c[i[1]:i[2]]), roots(-c[i[3]:i[4]])))

    def fit(self, start=None):
        m, fr = len(self.free), self.free
        c = np.zeros(m)
        if start is not None:
            c[:] = start
        full = lambda u: np.put(v := np.zeros(m), np.flatnonzero(fr), u) or v
        if fr.any() and self.method != "ML" and start is None:
            r = optimize.minimize(lambda u: self.cssval(full(u)), c[fr], method="BFGS", options=dict(gtol=1e-6, maxiter=200))
            c = full(r.x)
        if self.method == "CSS":
            self.c = c
            a, b = self.poly(c)
            E = _css(self.w, a, b)
            self.b, e = self._gls(E[len(a):], np.ones(self.n - len(a)))
            self.s2ml = float(e @ e / len(e))
            self.loglik = float(-.5 * self.n * (np.log(2 * np.pi * self.s2ml) + 1))
            self.z = np.r_[np.zeros(len(a)), e]
            self.F = np.ones(self.n)
        else:
            i = self.cut
            if fr.any():
                for u, v in ((1, 2), (3, 4)):
                    if self.full:
                        c[i[u]:i[v]] = _invert(c[i[u]:i[v]])
                best = None
                if self.full:
                    q = [_unpac(c[i[0]:i[1]]), _unpac(-c[i[1]:i[2]]), _unpac(c[i[2]:i[3]]), _unpac(-c[i[3]:i[4]])]
                    S0 = [np.concatenate(q)] if all(x is not None for x in q) else [np.zeros(m)]
                    for z0 in S0:
                        r = optimize.minimize(lambda z: -self.ll(self._tr(z)) / self.n, np.clip(z0, -3, 3), method="BFGS", options=dict(gtol=1e-6, maxiter=300))
                        if best is None or r.fun < best[0]:
                            best = r.fun, self._tr(r.x)
                else:
                    g = lambda u: -self.ll(full(u)) / self.n if self._stable(full(u)) else 1e6
                    for u0 in (c[fr] if self._stable(c) else 0 * c[fr],):
                        r = optimize.minimize(g, u0, method="Nelder-Mead", options=dict(xatol=1e-7, fatol=1e-11, maxiter=4000))
                        best = r.fun, full(r.x)
                c = best[1]
            self.c = c
            self.loglik, self.b, self.s2ml, self.z, self.F, self.S = self.ll(c, True)
            if self.b is None:
                raise ModelError("The likelihood could not be computed for this model.")
        self._finish()
        return self

    def _finish(self):
        n, k = self.n, self.npar
        self.phi, self.theta = self.poly(self.c)
        self.sigma2 = float(self.z @ self.z / max(n - k + 1, 1))
        self.aic = -2 * self.loglik + 2 * k
        self.bic = self.aic + k * (np.log(n) - 2)
        self.aicc = self.aic + 2 * k * (k + 1) / (n - k - 1) if n - k > 1 else np.inf
        self.e = self.z * np.sqrt(self.F) if self.method == "CSS" else self.z
        i = self.cut
        self.names = self.cn + self.xn
        self.minroot = min([2.] + [float(np.abs(r).min()) for r in (roots(self.phi), roots(-self.theta)) if len(r)])

    # ---- covariance
    def coef(self):
        return np.r_[self.c, self.b]

    def _obs(self, x):
        """Log-density of every period at the coefficients and the variance."""
        m = len(self.free)
        c, b, s2 = x[:m], x[m:-1], x[-1]
        a, th = self.poly(c)
        if self.method == "CSS":
            E = _css(self.w, a, th)
            F = np.ones(self.n)
            u = E[:, 0] - E[:, 1:] @ b
            r = -.5 * (np.log(2 * np.pi * s2) + u ** 2 / s2)
            r[:len(a)] = 0
            return r
        E, F, _ = _kf(self.w, a, th)
        u = E[:, 0] - E[:, 1:] @ b
        return -.5 * (np.log(2 * np.pi * s2 * F) + u ** 2 / (s2 * F))

    def _vec(self):
        """Coefficients with the variance last, which of them are free, and steps for the derivatives."""
        m = len(self.free)
        if self.k:
            v = self.w[:, 1:]
            sb = np.sqrt(self.s2ml / np.maximum((v ** 2).sum(0), 1e-300))
        else:
            sb = np.zeros(0)
        return np.r_[self.c, self.b, self.s2ml], np.r_[self.free, np.ones(self.k + 1, bool)], np.r_[np.full(m, 1e-3), np.maximum(.1 * sb, 1e-9 * np.maximum(np.abs(self.b), 1e-12)), 1e-3 * self.s2ml]

    def cov(self, kind="hess"):
        x, ok, h = self._vec()
        i = np.flatnonzero(ok)

        def g(u):
            v = x.copy()
            v[i] = u
            return v
        H = -_hess(lambda u: float(self._obs(g(u)).sum()), x[i], h[i])
        sc = 1 / np.maximum(np.sqrt(np.abs(np.diag(H))), 1e-300)
        try:
            Hi = np.linalg.inv(H * np.outer(sc, sc)) * np.outer(sc, sc)
        except np.linalg.LinAlgError:
            Hi = np.full_like(H, np.nan)
        if kind != "hess":
            I = np.eye(len(i))
            G = np.column_stack([(self._obs(g(x[i] + I[j] * h[i][j])) - self._obs(g(x[i] - I[j] * h[i][j]))) / (2 * h[i][j]) for j in range(len(i))])
            B = G.T @ G
            Hi = np.linalg.pinv(B * np.outer(sc, sc)) * np.outer(sc, sc) if kind == "opg" else Hi @ B @ Hi
        V = np.zeros((len(x) - 1,) * 2)
        V[np.ix_(i[:-1], i[:-1])] = Hi[:-1, :-1]
        return V

    def scores(self):
        """Derivatives of the log-density of every period, one column per free coefficient and one for the variance."""
        x, ok, h = self._vec()
        I = np.diag(h)
        return np.column_stack([(self._obs(x + I[j]) - self._obs(x - I[j])) / (2 * h[j]) for j in np.flatnonzero(ok)])

    # ---- forecasts
    def psi(self, H):
        """Responses of the level to a shock, 0 to H - 1."""
        return psi(self.phi, self.theta, difpoly(self.order[1], self.seas[1], self.s), H)

    def fitted(self):
        """One-step forecasts of the series; the first periods used by the differences have none."""
        e = np.r_[np.full(self.ndif, np.nan), self.z * np.sqrt(self.F)]
        if self.method == "CSS":
            e[:self.ndif + len(self.phi)] = np.nan
        return self.y - e

    def forecast(self, H, Xf=None):
        """Point forecasts and standard errors. Xf: future regressors without the constant."""
        n = len(self.y)
        Xf = np.zeros((H, self.k - bool(self.trend))) if Xf is None else np.asarray(Xf, float).reshape(H, -1)
        if self.trend:
            Xf = np.column_stack([np.ones(H) if self.trend == "mean" else np.arange(n + 1., n + H + 1), Xf])
        u = self.y - self.x0 @ self.b
        return Xf @ self.b + ahead(u, self.phi, self.theta, self.order[1], self.seas[1], self.s, H), np.sqrt(self.sigma2 * np.cumsum(self.psi(H) ** 2))

    def label(self):
        return label(self.order, self.seas, self.s, self.trend)


def ahead(u, a, b, d, D, s, H):
    """Forecasts of a series without regressors from the state at its end."""
    w = difference(u, d, D, s)
    S = _kf(w[:, None], a, b)[2][:, 0]
    A = np.zeros(len(S))
    A[:len(a)] = a
    f = np.empty(H)
    for h in range(H):
        f[h] = S[0]
        S = A * S[0] + np.r_[S[1:], 0]
    dl = difpoly(d, D, s)
    z = np.r_[u, np.zeros(H)]
    for h in range(H):
        t = len(u) + h
        z[t] = f[h] + sum(c * z[t - 1 - j] for j, c in enumerate(dl) if c)
    return z[len(u):]


@njit(cache=True)
def _psi(c, b, H):
    r = np.zeros(H)
    for h in range(H):
        v = 1. if h == 0 else b[h - 1] if h <= len(b) else 0.
        for j in range(min(h, len(c))):
            if c[j] != 0:
                v += c[j] * r[h - 1 - j]
        r[h] = v
    return r


def psi(a, b, dl, H):
    return _psi(-np.convolve(np.r_[1., -a], np.r_[1., -dl])[1:] if len(dl) else np.asarray(a, float), np.asarray(b, float), H)


def label(order, seas=(0, 0, 0), s=1, trend=""):
    return f"ARIMA({order[0]},{order[1]},{order[2]})" + (f"({seas[0]},{seas[1]},{seas[2]})[{s}]" if s > 1 and any(seas) else "") + (f" with {trend}" if trend else "")


# ============================================================ how many differences
UR = {"kpss": "KPSS", "adf": "Augmented Dickey-Fuller", "pp": "Phillips-Perron"}
SR = {"seas": "Strength of the season", "ocsb": "Osborn, Chui, Smith and Birchenhall"}
_DF = {"c": [[-3.75, -3.00, -2.63], [-3.58, -2.93, -2.60], [-3.51, -2.89, -2.58], [-3.46, -2.88, -2.57], [-3.44, -2.87, -2.57], [-3.43, -2.86, -2.57]],
       "ct": [[-4.38, -3.60, -3.24], [-4.15, -3.50, -3.18], [-4.04, -3.45, -3.15], [-3.99, -3.43, -3.13], [-3.98, -3.42, -3.13], [-3.96, -3.41, -3.12]]}


def urtest(x, test="kpss", trend=False):
    """Statistic, 5% critical value and p-value between .01 and .10, as in the automatic algorithm."""
    n = len(x)
    t = np.arange(1., n + 1)
    if test == "kpss":
        l = int(3 * np.sqrt(n) / 13)
        e = x - (np.polyval(np.polyfit(t, x, 1), t) if trend else x.mean())
        v = e @ e / n + 2 / n * sum((1 - j / (l + 1)) * (e[j:] @ e[:-j]) for j in range(1, l + 1))
        st = float((np.cumsum(e) ** 2).sum() / n ** 2 / v)
        cv, pr = ([.119, .146, .176, .216] if trend else [.347, .463, .574, .739]), [.10, .05, .025, .01]
        return st, cv[1], float(np.interp(st, cv, pr)), st > np.interp(-.05, [-.10, -.05, -.025, -.01], cv)
    dx = np.diff(x)
    if test == "adf":
        Z = np.column_stack([x[1:-1], np.ones(n - 2), dx[:-1]] + ([t[1:-1]] if trend else []))
        yy = dx[1:]
        m = len(dx)
        cv = _DF["ct" if trend else "c"][int(np.searchsorted([25, 50, 100, 250, 500], m, side="right"))]
    else:
        Z = np.column_stack([x[:-1], np.ones(n - 1)] + ([t[:-1] - (n - 1) / 2] if trend else []))
        yy = x[1:]
        m = n - 1
        cv = [-3.9638 - 8.353 / m - 47.44 / m ** 2, -3.4126 - 4.039 / m - 17.83 / m ** 2, -3.1279 - 2.418 / m - 7.58 / m ** 2] if trend else [-3.4335 - 5.999 / m - 29.25 / m ** 2, -2.8621 - 2.738 / m - 8.36 / m ** 2, -2.5671 - 1.438 / m - 4.48 / m ** 2]
    G = np.linalg.pinv(Z.T @ Z)
    b = G @ Z.T @ yy
    e = yy - Z @ b
    if test == "adf":
        st = b[0] / np.sqrt(e @ e / (len(yy) - Z.shape[1]) * G[0, 0])
    else:
        se = np.sqrt(e @ e / (m - Z.shape[1]) * G[0, 0])
        l = int(4 * (m / 100) ** .25)
        s0 = e @ e / m
        sl = s0 + 2 / m * sum((1 - j / (l + 1)) * (e[j:] @ e[:-j]) for j in range(1, l + 1))
        z = x[:-1]
        tr = t[:-1]
        my = ((z - z.mean()) ** 2).sum() / m ** 2 if not trend else None
        if trend:
            my = float(np.sum((z - np.polyval(np.polyfit(tr, z, 1), tr)) ** 2) / m ** 2)
        st = np.sqrt(s0 / sl) * (b[0] - 1) / se - .5 * (sl - s0) / np.sqrt(sl * my)
    return float(st), cv[1], float(np.interp(st, cv, [.01, .05, .10])), None


def ndiffs(x, test="kpss", trend=False, alpha=.05, mx=2):
    """Number of first differences, with the test at each step."""
    d, T = 0, []
    while True:
        if np.ptp(x) < 1e-12 * (1 + np.abs(x).max()) or len(x) < 6:
            return d, T
        st, cv, p, _ = urtest(x, test, trend)
        go = p < alpha if test == "kpss" else p > alpha
        T.append((d, st, cv, p, bool(go)))
        if not go or d >= mx:
            return d, T
        d += 1
        x = np.diff(x)


def seasonal_strength(x, s):
    from statsmodels.tsa.seasonal import STL
    odd = lambda a: int(np.ceil(a)) + (int(np.ceil(a)) % 2 == 0)
    tw, lw = odd(1.5 * s / (1 - 1.5 / 11)), odd(s)
    lw += 2 * (lw <= s)                                     # the smoother of statsmodels must be longer than the period
    r = STL(x, period=s, seasonal=11, trend=tw, low_pass=lw, seasonal_deg=0, trend_deg=1, low_pass_deg=1, robust=False, seasonal_jump=2, trend_jump=int(np.ceil(tw / 10)), low_pass_jump=int(np.ceil(lw / 10))).fit(inner_iter=2, outer_iter=0)
    return float(np.clip(1 - np.var(r.resid, ddof=1) / max(np.var(r.resid + r.seasonal, ddof=1), 1e-300), 0, 1))


def ocsb(x, s, maxlag=3):
    """Osborn, Chui, Smith and Birchenhall (1988), lags by the Akaike criterion."""
    def go(L, ml):
        n = len(x)
        y = np.full(n, np.nan)
        y[s + 1:] = np.diff(x[s:] - x[:-s])
        lg = lambda v, j: np.r_[np.full(j, np.nan), v[:n - j]] if j else v
        a = np.full(n, np.nan)
        a[s:] = x[s:] - x[:-s]
        b = np.full(n, np.nan)
        b[1:] = np.diff(x)
        if L:
            y0 = y.copy()
            y0[:s + 1 + ml] = np.nan                      # the first periods are kept for the longest lag
            Y = np.column_stack([y0] + [lg(y, j) for j in range(1, L + 1)])
            M = Y[np.isfinite(Y).all(1)]
            r = np.linalg.lstsq(M[:, 1:], M[:, 0], rcond=None)[0]
            z4 = a - sum(r[j - 1] * lg(a, j) for j in range(1, L + 1))
            z5 = b - sum(r[j - 1] * lg(b, j) for j in range(1, L + 1))
        else:
            Y, z4, z5 = y[:, None].copy(), a, b
            Y[:s + 1 + ml, 0] = np.nan
        A = np.column_stack([Y, lg(z4, 1), lg(z5, s)])
        A = A[np.isfinite(A).all(1)]
        Z, v = A[:, 1:], A[:, 0]
        c = np.linalg.lstsq(Z, v, rcond=None)[0]
        e = v - Z @ c
        m, k = Z.shape
        V = np.linalg.pinv(Z.T @ Z) * (e @ e) / (m - k)
        return c[-1] / np.sqrt(V[-1, -1]), m * (np.log(2 * np.pi * (e @ e) / m) + 1) + 2 * (k + 1)
    q = [go(l, maxlag)[1] for l in range(1, maxlag + 1)]
    L = int(np.argmin(q))
    st = go(L, L)[0]
    ls = np.log(s)
    return float(st), float(-.2937411 * np.exp(-.2850853 * (ls - .7656451) - .05983644 * (ls - .7656451) ** 2) - 1.652202)


def nsdiffs(x, s, test="seas", mx=1):
    D, T = 0, []
    while D <= mx:
        if s < 2 or s >= len(x) or len(x) < 2 * s + (test == "ocsb") * 6 or np.ptp(x) < 1e-12 * (1 + np.abs(x).max()):
            break
        if test == "seas":
            st, cv = seasonal_strength(x, s), .64
        else:
            st, cv = ocsb(x, s)
        T.append((D, st, cv, None, st > cv))
        if not st > cv or D >= mx:
            break
        D += 1
        x = x[s:] - x[:-s]
    return D, T


# ============================================================ automatic orders
def auto(y, s=1, X=None, names=(), d=None, D=None, mxp=5, mxq=5, mxP=2, mxQ=2, mxo=5, mxd=2, mxD=1, start=(2, 2, 1, 1), ic="aicc", stepwise=True, approx=None, test="kpss", trend=False,
         seastest="seas", alpha=.05, stationary=False, allowdrift=True, allowmean=True, nmodels=94, method="CSS-ML", path="r", fitter=None, cb=None):
    """Hyndman and Khandakar (2008). Returns the model and the whole search.

    path: "r" keeps the constant in the neighbours after the first five models, as the R package forecast does; "best" always moves from the best model.
    fitter: another estimator, called with the arguments of Arima."""
    y = np.asarray(y, float)
    n = len(y)
    X = np.zeros((n, 0)) if X is None else np.asarray(X, float).reshape(n, -1)
    s = s if s > 1 else 1
    mxp, mxq = min(mxp, n // 3), min(mxq, n // 3)
    mxP, mxQ = (min(mxP, n // 3 // s), min(mxQ, n // 3 // s)) if s > 1 else (0, 0)
    approx = False if fitter else (n > 150 or s > 12) if approx is None else approx
    xx, info = y, dict(ur=[], sr=[], test=test, seastest=seastest)
    vary = X[:, np.ptp(X, axis=0) > 1e-12] if X.shape[1] else X
    const = lambda A: A.shape[1] and (np.ptp(A, axis=0) < 1e-10 * (1 + np.abs(A).max(0))).any()
    if vary.shape[1]:
        Z = np.column_stack([np.ones(n), vary])
        xx = y - Z @ np.linalg.lstsq(Z, y, rcond=None)[0]
    if stationary:
        d = D = 0
    if s == 1:
        D = 0
    elif D is None:
        if n <= 2 * s:
            D = 0
        else:
            D, info["sr"] = nsdiffs(xx, s, seastest, mxD)
            if D and const(difference(vary, 0, D, s)):
                D -= 1
    dx, xd = difference(xx, 0, D, s), difference(vary, 0, D, s)
    if d is None:
        d, info["ur"] = ndiffs(dx, test, trend, alpha, mxd)
        if d and const(difference(xd, d, 0, 1)):
            d -= 1
    dx = difference(dx, d, 0, 1)
    if len(dx) < 5:
        raise ModelError("Too few periods are left after differencing.")
    if np.ptp(dx) < 1e-10 * (1 + np.abs(y).max()):
        raise ModelError("The series follows its trend and season exactly. There is nothing left for an ARIMA model.")
    if s > 1:
        mxp, mxq = min(mxp, s - 1) if mxP else mxp, min(mxq, s - 1) if mxQ else mxq
    off = 0.
    if approx:
        try:
            f0 = Arima(y, (0, d, 0), (0, D, 0), s, X, names, d + D == 0).fit()
            off = -2 * f0.loglik - n * np.log(f0.s2ml)
        except ModelError:
            pass
    c0 = (allowdrift and d + D == 1) or (allowmean and d + D == 0)
    seen, trace = {}, []
    best = [np.inf, None, None]

    def one(p, q, P, Q, c, ap):
        try:
            m = fitter(y, (p, d, q), (P, D, Q), s, X, names, bool(c)) if fitter else Arima(y, (p, d, q), (P, D, Q), s, X, names, bool(c), "CSS" if ap else method).fit()
            if ap:
                nn, k = m.n, m.npar
                aic = off + nn * np.log(m.s2ml) + 2 * k
                v = {"aic": aic, "bic": aic + k * (np.log(nn) - 2), "aicc": aic + 2 * k * (k + 1) / (nn - k - 1) if nn - k > 1 else np.inf}[ic]
            else:
                v = getattr(m, ic)
            if m.minroot < 1.01 or not np.isfinite(v):
                v = np.inf
            return m, v
        except (ModelError, np.linalg.LinAlgError, ValueError, FloatingPointError, ZeroDivisionError):
            return None, np.inf

    def ok(m):
        if fitter:
            return True
        v = np.diag(m.cov())
        return bool((v[np.r_[m.free, np.ones(m.k, bool)]] > 0).all())

    def tryit(p, q, P, Q, c, ap=approx):
        key = (p, q, P, Q, bool(c))
        if key in seen:
            return False
        m, v = one(*key, ap)
        if v < best[0] and not ok(m):
            v = np.inf
        seen[key] = v
        won = v < best[0]
        trace.append(dict(key=key, d=d, D=D, ic=v, best=won))
        if cb:
            cb(min(.9, .9 * len(trace) / (40 if stepwise else total)))
        if won:
            best[:] = v, key, m
        return won
    if not stepwise:
        G = [(p, q, P, Q, c) for p in range(mxp + 1) for q in range(mxq + 1) for P in range(mxP + 1) for Q in range(mxQ + 1) if p + q + P + Q <= mxo for c in range(c0 + 1)]
        total = len(G)
        for g in G:
            tryit(*g)
    else:
        p, q, P, Q = min(start[0], mxp), min(start[1], mxq), min(start[2], mxP), min(start[3], mxQ)
        if n < 10:
            p, q, P, Q = min(p, 1), min(q, 1), 0, 0
        tryit(p, q, P, Q, c0)
        tryit(0, 0, 0, 0, c0)
        if mxp or mxP:
            tryit(int(mxp > 0), 0, int(mxP > 0), 0, c0)
        if mxq or mxQ:
            tryit(0, int(mxq > 0), 0, int(mxQ > 0), c0)
        if c0:
            tryit(0, 0, 0, 0, False)
        if best[1] is None:
            best[1] = (p, q, P, Q, c0)
        MOVE = [(0, 0, -1, 0), (0, 0, 0, -1), (0, 0, 1, 0), (0, 0, 0, 1), (0, 0, -1, -1), (0, 0, -1, 1), (0, 0, 1, -1), (0, 0, 1, 1),
                (-1, 0, 0, 0), (0, -1, 0, 0), (1, 0, 0, 0), (0, 1, 0, 0), (-1, -1, 0, 0), (-1, 1, 0, 0), (1, -1, 0, 0), (1, 1, 0, 0)]
        go, keep = True, path == "r" and c0
        while go and len(seen) < nmodels:
            go = False
            p, q, P, Q, c = best[1]
            c = c or keep
            for a in MOVE:
                z = p + a[0], q + a[1], P + a[2], Q + a[3]
                if min(z) >= 0 and z[0] <= mxp and z[1] <= mxq and z[2] <= mxP and z[3] <= mxQ and len(seen) < nmodels and tryit(*z, c):
                    go = True
                    break
            else:
                if c0 and len(seen) < nmodels and tryit(p, q, P, Q, not c):
                    go, keep = True, False
    m = best[2]
    if approx:                                               # the best models again, with the exact likelihood
        m = None
        for key in sorted((k for k in seen if np.isfinite(seen[k])), key=lambda k: seen[k]):
            f, v = one(*key, False)
            if np.isfinite(v) and ok(f):
                m = f
                next(t for t in trace if t["key"] == key)["exact"] = v
                break
    if m is None:
        raise ModelError("No suitable ARIMA model was found. Allow other orders, or change the number of differences.")
    info.update(d=d, D=D, trace=trace, approx=approx, ic=ic, key=(m.order[0], m.order[2], m.seas[0], m.seas[2], bool(m.trend)))
    return m, info


# ============================================================ simulated futures
def paths(m, H, Xf=None, how="norm", B=4000, seed=1):
    """Simulated futures of the level: normal shocks, or shocks drawn from the residuals."""
    rng = np.random.default_rng(seed)
    mu, _ = m.forecast(H, Xf)
    s = np.sqrt(m.sigma2)
    if how == "norm":
        E = s * rng.standard_normal((B, H))
    else:
        e = m.resid()
        e = e[np.isfinite(e)]
        E = rng.choice(e - e.mean(), (B, H))
    p = m.psi(H)
    return mu + np.column_stack([E[:, :h + 1] @ p[:h + 1][::-1] for h in range(H)])


def rolling(y, build, first, every, H, moving, X=None, cb=None):
    """Forecasts 1 to H steps from every origin; the model is estimated again every so many periods, in between its coefficients stay. build(y, X) returns a fitted model."""
    n = len(y)
    X = np.zeros((n, 0)) if X is None else X
    O = np.arange(first, n)
    F, S = np.full((len(O), H), np.nan), np.full((len(O), H), np.nan)
    m, a0 = None, 0
    for i, t in enumerate(O):
        a = max(0, t - first) if moving else 0
        if i % every == 0:
            try:
                m, a0 = build(y[a:t], X[a:t]), a
            except (ModelError, np.linalg.LinAlgError, ValueError):
                pass
            if cb:
                cb((i + 1) / len(O))
        if m is None:
            continue
        h = min(H, n - t)
        if h == 0:
            continue
        f, s = m.renew(y[a:t], X[a:t], a - a0).forecast(h, X[t:t + h])
        F[i, :h], S[i, :h] = f, s
    A = np.full((len(O), H), np.nan)
    for i, t in enumerate(O):
        h = min(H, n - t)
        A[i, :h] = y[t:t + h]
    return O, F, S, A


def _renew(self, y, X, shift=0):
    """The same coefficients on other data; shift: how many periods later the data begin."""
    import copy
    m = copy.copy(self)
    m.y = np.asarray(y, float)
    k = bool(self.trend)
    m.x0 = np.column_stack([np.ones(len(y)) if self.trend == "mean" else np.arange(1., len(y) + 1), X]) if k else np.asarray(X, float).reshape(len(y), -1)
    return m


Arima.renew = _renew
Arima.resid = lambda self: self.z * np.sqrt(self.F) if self.method == "CSS" else self.z
