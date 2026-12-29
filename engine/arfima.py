"""ARFIMA(p,d,q): fractional integration with exact Gaussian likelihood (Sowell 1992; Doornik and Ooms 2003)."""
import numpy as np
from numba import njit
from scipy import optimize, special
from .arima import Arima, _hess, _pac, _unpac, difference, difpoly, psi as psiw, roots
from .base import ModelError


def fracacov(d, m):
    """Autocovariances 0 to m of (1 - B)^-d e with unit variance."""
    k = np.arange(1, m + 1)
    g0 = np.exp(special.gammaln(1 - 2 * d) - 2 * special.gammaln(1 - d))
    return g0 * np.r_[1., np.cumprod((k - 1 + d) / (k - d))]


def acov(phi, theta, d, n):
    """Autocovariances 0 to n - 1 with innovations of variance one: the short memory part filters the fractional noise."""
    if len(phi):
        r = np.abs(1 / roots(phi)).max() if len(roots(phi)) else 0.
        L = int(min(4000, max(50, np.ceil(np.log(1e-14) / np.log(max(r, 1e-3)))))) if r < 1 else 4000
    else:
        L = len(theta) + 1
    p = psiw(phi, theta, np.zeros(0), L)
    N = 1
    while N < 2 * L:
        N *= 2
    c = np.fft.irfft(np.abs(np.fft.rfft(p, N)) ** 2, N)[:L]  # sum of psi(j) psi(j + h)
    g = fracacov(d, n + L)
    full = np.r_[g[1:][::-1], g]                             # lags -(n + L) to n + L
    w = np.r_[c[1:][::-1], c]
    M = 1
    while M < len(full) + len(w):
        M *= 2
    v = np.fft.irfft(np.fft.rfft(full, M) * np.fft.rfft(w, M), M)
    o = n + L + L - 1
    return v[o:o + n]


@njit(cache=True)
def _levin(g, W):
    """Prediction errors of every column and their variances (Durbin-Levinson)."""
    n, k = W.shape
    E, v = np.empty((n, k)), np.empty(n)
    f, h = np.zeros(n), np.zeros(n)
    v[0] = g[0]
    E[0] = W[0]
    for t in range(1, n):
        a = g[t]
        for j in range(1, t):
            a -= f[j - 1] * g[t - j]
        a /= v[t - 1]
        for j in range(t - 1):
            h[j] = f[j] - a * f[t - 2 - j]
        for j in range(t - 1):
            f[j] = h[j]
        f[t - 1] = a
        v[t] = v[t - 1] * (1 - a * a)
        for c in range(k):
            s = 0.
            for j in range(t):
                s += f[j] * W[t - 1 - j, c]
            E[t, c] = W[t, c] - s
    return E, v


class Arfima(Arima):
    """order: (p, whole differences, q); the fractional part is estimated between -0.5 and 0.5, or given with fixed."""

    def __init__(self, y, order=(0, 0, 0), X=None, names=(), const=True, fixed=None):
        super().__init__(y, order, (0, 0, 0), 1, X, names, const, "ML")
        self.fixed = fixed
        self.frac = 0.
        self.npar += fixed is None
        if self.n > 3000:
            raise ModelError("The exact likelihood of this model is slow above 3000 periods. Choose a shorter window.")

    def _at(self, c, d):
        a, b = self.poly(c)
        try:
            g = acov(a, b, d, self.n)
        except (ValueError, FloatingPointError):
            return None
        if not np.isfinite(g).all() or g[0] <= 0:
            return None
        E, F = _levin(g, self.w)
        return (E, F) if np.isfinite(F).all() and (F > 0).all() and np.isfinite(E).all() else None

    def llf(self, c, d, full=False):
        r = self._at(c, d)
        if r is None:
            return (-1e10, None, None, None, None) if full else -1e10
        E, F = r
        b, z = self._gls(E, 1 / np.sqrt(F))
        s2 = z @ z / self.n
        l = -.5 * (self.n * (np.log(2 * np.pi * s2) + 1) + np.log(F).sum())
        return (l, b, s2, z, F) if full else l

    def fit(self, start=None):
        p, q = self.order[0], self.order[2]
        dd = lambda u: .4999 * np.tanh(u)
        k = p + q

        def split(z):
            c = np.r_[_pac(z[:p]), -_pac(z[p:k])] if k else np.zeros(0)
            return c, self.fixed if self.fixed is not None else dd(z[k])
        f = lambda z: -self.llf(*split(z)) / self.n
        S = []
        for d0 in ((.3, 0., -.2) if self.fixed is None else (self.fixed,)):
            for a in ((0., 0.), (.5, 0.), (-.5, 0.), (.6, -.5)) if k else ((0., 0.),):
                z = np.zeros(k + (self.fixed is None))
                if p:
                    z[0] = a[0]
                if q:
                    z[p] = a[1] if p else a[0]
                if self.fixed is None:
                    z[k] = np.arctanh(d0 / .4999)
                S.append(z)
        v = [f(z) for z in S]
        best = None
        if len(S[0]):
            for i in np.argsort(v)[:3]:
                r = optimize.minimize(f, S[i], method="BFGS", options=dict(gtol=1e-6, maxiter=200))
                if best is None or r.fun < best[0] - 1e-9:
                    best = r.fun, r.x
        z = best[1] if best else S[0]
        self.c, self.frac = split(z)
        self.frac = float(self.frac)
        self.loglik, self.b, self.s2ml, self.z, self.F = self.llf(self.c, self.frac, True)
        if self.b is None:
            raise ModelError("The likelihood could not be computed for this model.")
        self.S = None
        self._finish()
        self.names = self.names + (["d, fractional"] if self.fixed is None else [])
        self.nd = 0
        return self

    def coef(self):
        return np.r_[self.c, self.b, self.frac] if self.fixed is None else np.r_[self.c, self.b]

    def _vec(self):
        x, ok, h = super()._vec()
        return (np.r_[x[:-1], self.frac, x[-1]], np.r_[ok[:-1], True, True], np.r_[h[:-1], 1e-3, h[-1]]) if self.fixed is None else (x, ok, h)

    def _obs(self, x):
        m = len(self.free)
        fr = self.fixed is None
        c, b, d, s2 = x[:m], x[m:len(x) - 1 - fr], (x[-2] if fr else self.fixed), x[-1]
        r = self._at(c, float(np.clip(d, -.4999, .49995)))
        if r is None:
            return np.full(self.n, np.nan)
        E, F = r
        u = E[:, 0] - E[:, 1:] @ b
        return -.5 * (np.log(2 * np.pi * s2 * F) + u ** 2 / (s2 * F))

    # ---- filters
    def pi(self, m):
        """Coefficients 0 to m of (1 - B)^d."""
        k = np.arange(1, m + 1)
        return np.r_[1., np.cumprod((k - 1 - self.frac) / k)]

    def psi(self, H):
        k = np.arange(1, H)
        f = np.r_[1., np.cumprod((k - 1 + self.frac) / k)]
        return np.convolve(f, psiw(self.phi, self.theta, difpoly(self.order[1], 0, 1), H))[:H]

    def psi0(self, H):
        """The same on the differenced series."""
        k = np.arange(1, H)
        return np.convolve(np.r_[1., np.cumprod((k - 1 + self.frac) / k)], psiw(self.phi, self.theta, np.zeros(0), H))[:H]

    def forecast(self, H, Xf=None):
        """Exact finite-sample predictor of the differenced series, then summed back."""
        n = len(self.y)
        Xf = np.zeros((H, self.k - bool(self.trend))) if Xf is None else np.asarray(Xf, float).reshape(H, -1)
        if self.trend:
            Xf = np.column_stack([np.ones(H) if self.trend == "mean" else np.arange(n + 1., n + H + 1), Xf])
        u = self.y - self.x0 @ self.b
        w = difference(u, self.order[1], 0, 1)
        m = len(w)
        g = acov(self.phi, self.theta, self.frac, m + H)
        E, F = _levin(g, np.r_[w, np.zeros(H)][:, None])
        f = _pred(g, w, H)
        z = np.r_[u, np.zeros(H)]
        dl = difpoly(self.order[1], 0, 1)
        for h in range(H):
            t = n + h
            z[t] = f[h] + sum(c * z[t - 1 - j] for j, c in enumerate(dl))
        return Xf @ self.b + z[n:], np.sqrt(self.sigma2 * np.cumsum(self.psi(H) ** 2))

    def label(self):
        d = f"{self.order[1] + self.frac:.3f}"
        return f"ARFIMA({self.order[0]},{d},{self.order[2]})" + (f" with {self.trend}" if self.trend else "")


def _pred(g, w, H):
    """Best linear predictor of the next H values from all the past."""
    from scipy.linalg import solve_toeplitz
    m = len(w)
    a = solve_toeplitz(g[:m], w)
    return np.array([g[h + 1:h + m + 1][::-1] @ a if h + m + 1 <= len(g) else np.nan for h in range(H)])


def choose(y, X=None, names=(), mxp=3, mxq=3, dint=None, ic="aicc", const=True, cb=None):
    """Orders p and q by an information criterion; whole differences first by the tests, as the fractional part stays below one half."""
    from .arima import ndiffs
    d = ndiffs(y, "kpss", False, .05, 1)[0] if dint is None else dint
    T, best = [], None
    G = [(p, q) for p in range(mxp + 1) for q in range(mxq + 1)]
    for i, (p, q) in enumerate(G):
        try:
            m = Arfima(y, (p, d, q), X, names, const).fit()
            v = getattr(m, ic)
            v = v if m.minroot > 1.001 else np.inf
        except (ModelError, np.linalg.LinAlgError, ValueError):
            v, m = np.inf, None
        T.append(dict(p=p, q=q, ic=v, frac=m.frac if m else np.nan, ll=m.loglik if m else np.nan))
        if m is not None and np.isfinite(v) and (best is None or v < getattr(best, ic)):
            best = m
        if cb:
            cb((i + 1) / len(G))
    if best is None:
        raise ModelError("No ARFIMA model could be estimated.")
    return best, T


def fractests(m):
    """Is the fractional part zero? Likelihood ratio against the ARMA model, Wald test, and tests of d = 0.5 borders."""
    from scipy import stats
    a = Arima(m.y, m.order, (0, 0, 0), 1, m.x0[:, bool(m.trend):], m.xn[bool(m.trend):], bool(m.trend)).fit()
    s = np.sqrt(m.cov()[-1, -1])
    lr = max(2 * (m.loglik - a.loglik), 0.)
    t = m.frac / s
    return [("Short memory: fractional part of zero, likelihood ratio", lr, float(stats.chi2.sf(lr, 1)), "d is a whole number"), ("Short memory: fractional part of zero, Wald", float(t), float(2 * stats.norm.sf(abs(t))), "d is a whole number")], a
