"""Robust ARIMA models: bounded innovations, filtered tau estimates, Student-t errors, detected outliers as regressors."""
import numpy as np
from numba import njit
from scipy import optimize, signal, special
from .arima import Arima, _kf, _p0, _pac, _unpac, _invert, ahead, auto, difference, difpoly, expand, label, psi as psiw, roots
from .base import ModelError

KIND = {"bip": "Bounded innovation propagation, MM (Muler, Peña and Yohai 2009)", "flt": "Filtered τ estimates (Bianco, García Ben, Martínez and Yohai 1996)",
        "t": "Student-t errors, conditional maximum likelihood", "tso": "Maximum likelihood with the detected outliers as regressors (Chen and Liu 1993)"}
OUT = {"AO": "Additive: one period", "LS": "Level shift: permanent", "TC": "Transitory change: fades away", "IO": "Innovational: through the dynamics", "SLS": "Seasonal level shift: one season moves for good"}


# ============================================================ loss functions
@njit(cache=True)
def rho2(x):
    a = abs(x)
    if a <= 2:
        return .5 * x * x
    if a <= 3:
        z = x * x
        return .002 * z ** 4 - .052 * z ** 3 + .432 * z ** 2 - .972 * z + 1.792
    return 3.25


@njit(cache=True)
def eta(x):
    a = abs(x)
    if a <= 2:
        return x
    if a <= 3:
        return x * (.016 * x ** 6 - .312 * x ** 4 + 1.728 * x ** 2 - 1.944)
    return 0.


@njit(cache=True)
def _deta(x):
    a = abs(x)
    if a <= 2:
        return 1.
    if a <= 3:
        return .112 * x ** 6 - 1.56 * x ** 4 + 5.184 * x ** 2 - 1.944
    return 0.


_g = np.linspace(-9, 9, 36001)
_f = np.exp(-_g ** 2 / 2) / np.sqrt(2 * np.pi) * (_g[1] - _g[0])
KAP2 = float(sum(eta(a) ** 2 * b for a, b in zip(_g, _f)))                    # variance of a bounded normal innovation
C1 = .40475
B1 = float(sum(rho2(a / C1) * b for a, b in zip(_g, _f)))
B2 = float(sum(rho2(a) * b for a, b in zip(_g, _f)))


@njit(cache=True)
def mscale(e, b1, c1):
    """Scale with breakdown point one half."""
    a = np.sort(np.abs(e))
    n = len(a)
    s = a[n // 2] / .6745
    if s <= 1e-300:
        return 1e-150
    for _ in range(200):
        r = 0.
        for x in a:
            r += rho2(x / s / c1)
        q = np.sqrt(r / n / b1)
        s *= q
        if abs(q - 1) < 1e-10:
            break
    return s


@njit(cache=True)
def tau(e, b1, b2, c1):
    """Efficient scale with the same breakdown point (Yohai and Zamar 1988)."""
    s = mscale(e, b1, c1)
    r = 0.
    for x in e:
        r += rho2(x / s)
    return s * np.sqrt(r / len(e) / b2)


# ============================================================ filters
@njit(cache=True)
def _bip(w, a, b, s, c):
    """Innovations of the model with bounded propagation; s = 0 gives the ordinary ones."""
    n, p, q = len(w), len(a), len(b)
    r = max(p, q)
    e, h = np.zeros(n), np.zeros(n)
    for t in range(p, n):
        x = w[t]
        for i in range(p):
            x -= a[i] * w[t - 1 - i]
        if s <= 0:
            for j in range(min(t - p, q)):
                x -= b[j] * e[t - 1 - j]
            e[t] = x
        else:
            for i in range(min(t - p, r)):
                f, g = (a[i] if i < p else 0.), (b[i] if i < q else 0.)
                if f != 0 or g != 0:
                    x += f * e[t - 1 - i] - (f + g) * h[t - 1 - i]
            e[t] = x
            h[t] = s * c * eta(x / s / c)
        if abs(x) > 1e100:
            e[t:] = 1e100
            break
    return e


@njit(cache=True)
def _rkf(y, A, b, S0, P0, m, s, c):
    """Robust filter of a level that starts after m given periods (Martin and Thomson 1982; Bianco et al. 1996). c <= 0 switches the bounding off."""
    n, r = len(y), len(A)
    R = np.zeros(r)
    R[0] = 1
    R[1:1 + len(b)] = b
    S, P = S0.copy(), P0.copy()
    E, F, W, C = np.zeros(n), np.ones(n), np.ones(n), y.copy()
    K = np.empty(r)
    for t in range(m, n):
        F[t] = P[0, 0]
        v = y[t] - S[0]
        E[t] = v
        u = v / (s * np.sqrt(F[t]))
        w = 1. if c <= 0 or u == 0 else eta(u / c) / (u / c)
        W[t] = w
        x = S[0] + w * v
        C[t] = x
        for i in range(r):
            K[i] = P[i, 0] / F[t]
        for i in range(r):
            S[i] = A[i] * x + (S[i + 1] + K[i + 1] * w * v if i + 1 < r else 0.)
        # updated variance, then one step ahead
        for i in range(r):
            for j in range(i + 1):
                P[i, j] -= w * K[i] * K[j] * F[t]
                P[j, i] = P[i, j]
        c0, z = P[0, 0], P[:, 0].copy()
        for i in range(r):
            for j in range(i, r):
                x = R[i] * R[j] + A[i] * A[j] * c0
                if j + 1 < r:
                    x += A[i] * z[j + 1]
                if i + 1 < r:
                    x += A[j] * z[i + 1]
                    if j + 1 < r:
                        x += P[i + 1, j + 1]
                P[i, j] = x
        for i in range(r):
            for j in range(i):
                P[i, j] = P[j, i]
        if not np.isfinite(P[0, 0]) or P[0, 0] > 1e100:
            F[t:] = 1e100
            break
    return E, F, W, C, S


@njit(cache=True)
def _state(a, b, dl, A, y0):
    m, r, p = len(dl), len(A), len(a)
    R, a0, S = np.zeros(r), np.zeros(r), np.zeros(r)
    R[0] = 1
    R[1:1 + len(b)] = b
    a0[:p] = a
    for i in range(r):
        for k in range(m):                                   # y0[-1-k] is the level k + 1 periods ago
            x = dl[k + i] if k + i < m else 0.
            for l in range(1, min(i, p) + 1):
                j = k + i - l
                if 0 <= j < m:
                    x -= a0[l - 1] * dl[j]
            S[i] += x * y0[m - 1 - k]
    return S, _p0(a0, R)


def _start(a, b, dl, y0):
    """Autoregression of the level and the state after the first periods."""
    m = len(dl)
    A = -np.convolve(np.r_[1., -a], np.r_[1., -dl])[1:] if m else a
    r = max(len(A), len(b) + 1)
    A = np.r_[A, np.zeros(r - len(A))]
    S, P = _state(a, b, dl, A, y0[:m].copy())
    return A, S, P


def lfilt(y, a, b, dl, s, c=1., first=None):
    m = len(dl)
    A, S, P = _start(a, b, dl, (y if first is None else first)[:m])
    return _rkf(y, A, b, S, P, m, s, c)


def preclean(y, dl, c=3.5):
    """Levels at the start with isolated spikes replaced, so that the filter has a sound beginning."""
    x, n = y.copy(), len(y)
    m = min(len(dl) + 6, n)
    if len(dl) >= 4:                                         # compare with the same season of the next years
        s = len(dl) if dl[-1] > 0 else len(dl) - 1
        d = y[s:] - y[:-s]
        g = np.median(d)
        sd = 1.4826 * np.median(np.abs(d - g))
        k = [j for j in (1, 2, 3) if m + j * s <= n]
        if len(k) and sd > 0:
            z = np.median(np.array([y[j * s:j * s + m] - g * j for j in k]), 0)
            bad = np.abs(y[:m] - z) > 1.5 * c * sd
            x[:m][bad] = z[bad]
        return x
    d = np.diff(y)
    q = 1.4826 * np.median(np.abs(d - np.median(d)))
    for t in range(m):
        z = np.r_[y[max(0, t - 5):t], y[t + 1:t + 6]]
        e = np.median(z)
        if abs(y[t] - e) > 1.5 * c * (1.4826 * np.median(np.abs(z - e)) + q) > 0:
            x[t] = e
    return x


@njit(cache=True)
def _logf(n, a, b):
    """Half the mean log variance of the exact one-step errors: keeps a moving average away from the unit circle in short samples."""
    if not len(b):
        return 0.
    return .5 * np.log(_kf(np.zeros((n, 0)), a, b)[1]).mean()


# ============================================================ outliers
@njit(cache=True)
def _scan(e, G, s, m, used):
    """Largest standardised effect over the dates and the types."""
    n, k = len(e), G.shape[0]
    best, bt, bk, bw = 0., -1, -1, 0.
    for t in range(m, n):
        if used[t]:
            continue
        for j in range(k):
            xy = xx = 0.
            for i in range(n - t):
                xy += G[j, i] * e[t + i]
                xx += G[j, i] * G[j, i]
            q = xy / np.sqrt(xx) / s
            if abs(q) > abs(best) and not (t == n - 1 and j > 0):
                best, bt, bk, bw = q, t, j, xy / xx
    return best, bt, bk, bw


def patterns(a, b, dl, n, delta=.7, season=1):
    """What each outlier type leaves in the innovations, and its shape in the level."""
    ar = np.convolve(np.r_[1., -a], np.r_[1., -dl])
    i = np.r_[1., np.zeros(n - 1)]
    shape = {"AO": i, "LS": np.ones(n), "TC": delta ** np.arange(n), "IO": psiw(a, b, dl, n)}
    if season > 1:
        shape["SLS"] = np.where(np.arange(n) % season == 0, 1., -1 / (season - 1))
    return {k: signal.lfilter(ar, np.r_[1., b], v) if k != "IO" else i for k, v in shape.items()}, shape


def critv(n, rule="R"):
    """Limit of the t value: steps of the R package robustarima, or the line of tsoutliers from 3 to 4."""
    return (3. if n < 200 else 3.5 if n <= 500 else 4.) if rule == "R" else 3. if n <= 50 else 4. if n >= 450 else 3 + .0025 * (n - 50)


def detect(u, a, b, dl, s, cv, kinds, delta=.7, mx=None, season=1):
    """One by one from the innovations of the series u. Returns dates, types, sizes, t values."""
    n, m = len(u), len(dl) + len(a)
    e = signal.lfilter(np.convolve(np.r_[1., -a], np.r_[1., -dl]), np.r_[1., b], u)
    if m:                                                    # start the moving average after the lags
        ar = np.convolve(np.r_[1., -a], np.r_[1., -dl])
        v = np.convolve(ar, u)[:n]
        v[:m] = 0
        e = signal.lfilter([1.], np.r_[1., b], v)
    G, _ = patterns(a, b, dl, n, delta, season)
    kinds = [k for k in kinds if k in G]
    M = np.array([G[k] for k in kinds])
    used, L = np.zeros(n, bool), []
    for _ in range(mx or max(1, n // 10)):
        s1 = min(s, 1.4826 * np.median(np.abs(e[m:]))) if L else s
        t, d, j, w = _scan(e, M, s1, m, used)
        if d < 0 or abs(t) < cv:
            break
        e[d:] -= w * M[j][:n - d]
        used[d] = True
        L.append((int(d), kinds[j], float(w), float(t)))
    return sorted(L)


def shapes(L, n, a, b, dl, delta=.7, season=1):
    """Regressors of a list of (date, type, ...)."""
    _, S = patterns(a, b, dl, n, delta, season)
    X = np.zeros((n, len(L)))
    for j, o in enumerate(L):
        X[o[0]:, j] = S[o[1]][:n - o[0]]
    return X


# ============================================================ estimation
class Robust(Arima):
    """Same fields as Arima, plus weights wt, cleaned level clean and outliers out."""

    def __init__(self, y, order, seas=(0, 0, 0), s=1, X=None, names=(), const=True, kind="bip", tune=None, cv=None, kinds=("AO", "LS", "TC"), delta=.7, discard="one", quick=False, warm=None):
        super().__init__(y, order, seas, s, X, names, const, "CSS")
        self.kind, self.tune, self.kinds, self.delta = kind, tune or (1.25 if kind == "flt" else 1.), tuple(kinds), delta
        self.cv, self.discard, self.quick = cv or critv(len(self.y)), discard, quick or warm is not None
        self.warm = warm                                     # coefficients of the same model on almost the same data
        self.dl = difpoly(self.order[1], self.seas[1], self.s)

    # ---- starting values
    def _rreg(self):
        """Regression coefficients with bounded influence, from the differenced data."""
        w = self.w
        if not self.k:
            return np.zeros(0)
        X, y = w[:, 1:], w[:, 0]
        if self.k == 1 and np.ptp(X[:, 0]) < 1e-12:
            return np.array([np.median(y) / X[0, 0]])
        b = np.linalg.lstsq(X, y, rcond=None)[0]
        for i in range(60):
            r = y - X @ b
            s = max(1.4826 * np.median(np.abs(r - np.median(r) * (self.trend == ""))), 1e-300)
            u = np.abs(r / s)
            v = 1 / np.maximum(u, 1e-6) if i < 25 else np.where(u < 4.685, (1 - (u / 4.685) ** 2) ** 2, 0)
            q = np.sqrt(v)
            n = np.linalg.lstsq(X * q[:, None], y * q, rcond=None)[0]
            if np.abs(n - b).max() < 1e-9 * (1 + np.abs(b).max()):
                break
            b = n
        return b

    def _starts(self, b0):
        """Several beginnings: least squares on the data, on the data with extreme values replaced, on the filtered data, and zero."""
        if self.warm is not None and len(self.warm) == len(self.free):
            q = self._z(self.warm)
            if q is not None:
                return [q, np.zeros(len(self.free))]
        u = self.w[:, 0] - self.w[:, 1:] @ b0
        md = np.median(u)
        s = 1.4826 * np.median(np.abs(u - md))
        z = md + np.clip(u - md, -2 * s, 2 * s)
        L = []
        o, S = (self.order[0], 0, self.order[2]), (self.seas[0], 0, self.seas[2])
        y0 = self.y - self.x0 @ b0
        cl = lfilt(preclean(y0, self.dl), np.zeros(0), np.zeros(0), self.dl, max(s, 1e-300))[3] if self.ndif else z
        for v in (z, difference(cl, self.order[1], self.seas[1], self.s) if self.ndif else u, u):
            try:
                c = Arima(v, o, S, self.s, const=False, method="CSS").fit().c
                q = self._z(c)
                if q is not None:
                    L.append(q)
            except (ModelError, np.linalg.LinAlgError, ValueError):
                pass
        return L + [np.zeros(len(self.free))]

    def _z(self, c):
        i = self.cut
        c = np.asarray(c, float).copy()
        for f, l in ((1, 2), (3, 4)):
            c[i[f]:i[l]] = _invert(c[i[f]:i[l]])
        q = [_unpac(c[i[0]:i[1]]), _unpac(-c[i[1]:i[2]]), _unpac(c[i[2]:i[3]]), _unpac(-c[i[3]:i[4]])]
        return np.clip(np.concatenate(q), -2.5, 2.5) if all(x is not None for x in q) else None

    def _min(self, f, S, n1=3):
        """Compare the starts, then polish the best ones."""
        v = [f(x) for x in S]
        best = None
        for i in np.argsort(v)[:1 if self.quick else n1]:
            if not np.isfinite(v[i]):
                continue
            r = optimize.minimize(f, S[i], method="BFGS", options=dict(gtol=1e-6, maxiter=150))
            x, g = r.x, r.fun
            if len(x) and len(x) <= 8 and not self.quick:
                r = optimize.minimize(f, x, method="Nelder-Mead", options=dict(xatol=1e-5, fatol=1e-9, maxiter=150 * len(x), initial_simplex=np.vstack([x, x + .05 * np.eye(len(x))])))
                x, g = (r.x, r.fun) if r.fun < g else (x, g)
            if best is None or g < best[0] - 1e-10:
                best = g, x
        if best is None:
            raise ModelError("The robust estimator found no solution for this model.")
        return best

    # ---- the estimators
    def fit(self):
        return {"bip": self._mm, "flt": self._tau, "t": self._t, "tso": self._tso}[self.kind]()

    def _split(self, x):
        m = len(self.free)
        return self._tr(x[:m]), self.b0 + x[m:] * self.sb

    def _prep(self):
        self.b0 = self._rreg()
        u = self.w[:, 0] - self.w[:, 1:] @ self.b0
        self.s0 = mscale(u, B1, C1)
        if self.s0 < 1e-12 * (1 + np.abs(self.y).max()):
            raise ModelError("More than half of the differenced values are the same, so a robust scale does not exist.")
        self.sb = self.s0 / np.sqrt(np.maximum((self.w[:, 1:] ** 2).sum(0), 1e-300))
        self.sb = np.where(np.isfinite(self.sb), self.sb, 1)
        return [np.r_[z, np.zeros(self.k)] for z in self._starts(self.b0)]

    def _sbip(self, a, b, u):
        """Innovation scale implied by a robust scale of the series."""
        q = psiw(a, b, np.zeros(0), min(200, max(40, 4 * (len(a) + len(b)))))
        v = KAP2 * (q[1:] ** 2).sum()
        return mscale(u - np.median(u) * 0, B1, C1) / np.sqrt(1 + v)

    def _mm(self):
        S = self._prep()
        y, X = self.w[:, 0], self.w[:, 1:]

        def err(x, bip, s=None):
            c, be = self._split(x)
            a, b = self.poly(c)
            u = y - X @ be
            s = (s or self._sbip(a, b, u)) if bip else 0.
            return _bip(u, a, b, s, self.tune)[len(a):]
        lf = lambda x: _logf(self.n, *self.poly(self._tr(x[:len(self.free)])))
        R = [self._min(lambda x: np.log(mscale(err(x, j), B1, C1)) + lf(x), S) for j in (0, 1)]
        j = int(np.argmin([r[0] for r in R]))
        s = float(np.exp(R[j][0] - lf(R[j][1])))
        g = lambda x, k: _mrho(err(x, k, s), s * self.tune) + lf(x)
        Q = [self._min(lambda x: g(x, k), [R[k][1], R[j][1]], 2) for k in (0, 1)]
        self.bounded = Q[1][0] <= Q[0][0]
        x = Q[int(self.bounded)][1]
        self.c, self.b = self._split(x)
        a, b = self.poly(self.c)
        u = y - X @ self.b
        e = _bip(u, a, b, s if self.bounded else 0., self.tune)
        t = tau(e[len(a):], B1, B2, C1)
        self.sc, self.z, self.F = s, np.r_[np.zeros(len(a)), e[len(a):]], np.ones(self.n)
        self.s2ml = t ** 2
        self.obj = Q[int(self.bounded)][0]
        return self._end()

    def _tau(self):
        S = self._prep()
        m = self.ndif

        def run(x, s):
            c, be = self._split(x)
            a, b = self.poly(c)
            u = self.y - self.x0 @ be
            A, S0, P = _start(a, b, self.dl, preclean(u, self.dl) if m else u)
            for _ in range(3):
                E, F, W, C, _s = _rkf(u, A, b, S0, P, m, s, self.tune)
                z = E[m:] / np.sqrt(F[m:])
                q = mscale(z, B1, C1)
                if abs(q / s - 1) < 1e-4:
                    break
                s = q
            return s, z, F[m:], W, C

        def f(x, s):
            s, z, F, _, _ = run(x, s)
            t = tau(z, B1, B2, C1)
            return np.log(t) + .5 * np.log(F).mean() if np.isfinite(t) and t < 1e100 else 1e6
        s = self.s0
        for _ in range(2):
            v, x = self._min(lambda q: f(q, s), S, 2)
            s = run(x, s)[0]
            S = [x]
        self.c, self.b = self._split(x)
        self.sc, z, self.F, _, _ = run(x, s)
        self.z, self.obj = z, v
        self.s2ml = tau(z, B1, B2, C1) ** 2
        return self._end()

    def _t(self):
        S = self._prep()
        y, X, m = self.w[:, 0], self.w[:, 1:], len(self.free)

        def dens(c, be, ls, nu):
            a, b = self.poly(c)
            e = _bip(y - X @ be, a, b, 0., 1.)[len(a):]
            return e, special.gammaln((nu + 1) / 2) - special.gammaln(nu / 2) - .5 * np.log(nu * np.pi) - (nu + 1) / 2 * np.log1p(e ** 2 * np.exp(-2 * ls) / nu) - ls

        def f(x):
            c, be = self._split(x[:-2])
            v = dens(c, be, x[-2] + np.log(self.s0), 2.05 + np.exp(np.clip(x[-1], -8, 6)))[1].mean() - _logf(self.n, *self.poly(c))
            return -v if np.isfinite(v) else 1e6
        v, x = self._min(f, [np.r_[z, 0., np.log(3.)] for z in S])
        self.c, self.b = self._split(x[:-2])
        self.nu, self.st = float(2.05 + np.exp(np.clip(x[-1], -8, 6))), float(np.exp(x[-2]) * self.s0)
        e, l = dens(self.c, self.b, np.log(self.st), self.nu)
        self.z, self.F = np.r_[np.zeros(self.n - len(e)), e], np.ones(self.n)
        self.sc = self.st
        self.s2ml = self.st ** 2 * self.nu / (self.nu - 2)
        self.loglik = float(l.mean() * self.n)
        self.obj, self.npar = v, self.npar + 1
        self._dens = dens
        return self._end()

    def _tso(self):
        X0, xn = self.x0[:, bool(self.trend):], self.xn[bool(self.trend):]
        L, n = [], len(self.y)
        new = lambda X, nm: Arima(self.y, self.order, self.seas, self.s, X, nm, bool(self.trend), "CSS-ML").fit()
        m = m0 = new(X0, xn)
        lab = lambda L: [f"{o[1]} {o[0]}" for o in L]
        for _ in range(6):
            u = self.y - m.x0 @ m.b
            s = 1.4826 * np.median(np.abs(m.z - np.median(m.z)))
            add = [o for o in detect(u, m.phi, m.theta, self.dl, s, self.cv, self.kinds, self.delta, None, self.s) if o[0] not in {a[0] for a in L}]
            if not add:
                break
            old = {(o[0], o[1]) for o in L}
            L = sorted(L + add)
            while L:
                w = 0
                try:
                    f = new(np.column_stack([X0, shapes(L, n, m.phi, m.theta, self.dl, self.delta, self.s)]), xn + lab(L))
                    t = f.b[-len(L):] / np.sqrt(np.maximum(np.diag(f.cov()), 1e-300))[-len(L):]
                    w = np.abs(t)
                    if w.min() >= self.cv:
                        m = f
                        L = [(o[0], o[1], float(a), float(b)) for o, a, b in zip(L, f.b[-len(L):], t)]
                        break
                except ModelError:                           # two outliers with the same pattern after differencing
                    w = np.array([abs(o[3]) for o in L])
                    L.pop(int(np.argmin(w)))
                    continue
                if self.discard == "all":
                    L = [o for o, v in zip(L, w) if v >= self.cv]
                else:
                    L.pop(int(np.argmin(w)))
            if not L:
                m = m0
            if {(o[0], o[1]) for o in L} == old:
                break
        m.__class__ = Tso
        m.kind, m.out, m.dl, m.sc, m.sf, m.cv = "tso", L, self.dl, np.sqrt(m.s2ml), np.sqrt(m.s2ml), self.cv
        k = m.k - len(L)
        m.wt = np.ones(n)
        for o in L:
            m.wt[o[0]] = 0
        m.clean = self.y - m.x0[:, k:] @ m.b[k:]
        m.tune, m.kinds, m.delta, m.nout, m.shift = self.tune, self.kinds, self.delta, len(L), 0
        return m

    # ---- what every estimator shares
    def _end(self):
        n, k = self.n, self.npar
        self.phi, self.theta = self.poly(self.c)
        self.sigma2 = float(self.s2ml * n / max(n - k + 1, 1))
        if self.kind != "t":
            self.loglik = float(-.5 * n * (np.log(2 * np.pi * self.s2ml) + 1) - .5 * np.log(self.F).sum())
        self.aic = -2 * self.loglik + 2 * k
        self.bic = self.aic + k * (np.log(n) - 2)
        self.aicc = self.aic + 2 * k * (k + 1) / (n - k - 1) if n - k > 1 else np.inf
        self.sf = mscale(self.z[len(self.phi):], B1, C1) if self.kind == "t" else np.sqrt(self.s2ml)      # scale of the clean innovations
        self.names = self.cn + self.xn
        self.minroot = min([2.] + [float(np.abs(r).min()) for r in (roots(self.phi), roots(-self.theta)) if len(r)])
        u = self.y - self.x0 @ self.b
        first = preclean(u, self.dl) if self.ndif else u
        E, F, W, C, _ = lfilt(u, self.phi, self.theta, self.dl, self.sf, self.tune, first)
        C[:self.ndif] = first[:self.ndif]
        self.wt, self.clean, self.prede, self.predf = W, C + self.x0 @ self.b, E, F
        self.out = detect(u, self.phi, self.theta, self.dl, self.sf, self.cv, self.kinds, self.delta, None, self.s)
        return self

    def resid(self):
        return self.z

    def fitted(self):
        return self.y - np.r_[np.full(self.ndif, np.nan), self.prede[self.ndif:]]

    def forecast(self, H, Xf=None):
        n = len(self.y)
        Xf = np.zeros((H, self.k - bool(self.trend))) if Xf is None else np.asarray(Xf, float).reshape(H, -1)
        if self.trend:
            Xf = np.column_stack([np.ones(H) if self.trend == "mean" else np.arange(n + 1., n + H + 1), Xf])
        u = self.y - self.x0 @ self.b
        A, S0, P = _start(self.phi, self.theta, self.dl, preclean(u, self.dl) if self.ndif else u)
        S = _rkf(u, A, self.theta, S0, P, self.ndif, self.sf, self.tune)[4]
        f = np.empty(H)
        for h in range(H):
            f[h] = S[0]
            S = A * S[0] + np.r_[S[1:], 0]
        return Xf @ self.b + f, np.sqrt(self.sigma2 * np.cumsum(self.psi(H) ** 2))

    def cov(self, kind="hess"):
        """Sandwich form of the M-estimators, from the derivatives of the innovations."""
        w, m = self.w, len(self.free)
        x = np.r_[self.c, self.b]
        h = np.r_[np.full(m, 1e-4), 1e-2 * self.sb]
        a0 = len(self.phi)

        def err(v):
            a, b = self.poly(v[:m])
            return _bip(w[:, 0] - w[:, 1:] @ v[m:], a, b, np.sqrt(self.s2ml) if self.kind != "t" else 0., self.tune)[a0:]
        I = np.diag(h)
        D = np.column_stack([(err(x + I[j]) - err(x - I[j])) / (2 * h[j]) for j in range(len(x))]) if len(x) else np.zeros((self.n - a0, 0))
        e = err(x)
        if self.kind == "t":
            nu, s = self.nu, self.st
            z = e / s
            p, dp = (nu + 1) * z / (nu + z ** 2), (nu + 1) * (nu - z ** 2) / (nu + z ** 2) ** 2
        else:
            s = np.sqrt(self.s2ml) * self.tune
            z = e / s
            p, dp = np.array([eta(v) for v in z]), np.array([_deta(v) for v in z])
        g = np.where(np.abs(z) > 1e-8, p / np.where(np.abs(z) > 1e-8, z, 1), 1)
        n, k = len(e), len(x)
        G = (D * g[:, None]).T @ D
        if not np.isfinite(G).all() or np.abs(G).max(initial=0) > 1e120:
            return np.full((k, k), np.nan)
        q = 1 / np.maximum(np.sqrt(np.diag(G)), 1e-300)
        return s ** 2 * (p @ p) / (n - k) / max(dp.mean(), .1) ** 2 * g.mean() * np.linalg.pinv(G * np.outer(q, q)) * np.outer(q, q)


class Tso(Arima):
    """Exact likelihood with outlier regressors at the end."""

    def _extra(self, n):
        """Outlier regressors of periods 1 to n of the present data."""
        return shapes(self.out, n + self.shift, self.phi, self.theta, self.dl, self.delta, self.s)[self.shift:]

    def forecast(self, H, Xf=None):
        n = len(self.y)
        Xf = np.zeros((H, self.k - bool(self.trend) - self.nout)) if Xf is None else np.asarray(Xf, float).reshape(H, -1)
        if self.nout:
            Xf = np.column_stack([Xf, self._extra(n + H)[n:]])
        return super().forecast(H, Xf)

    def renew(self, y, X, shift=0):
        import copy
        m = copy.copy(self)
        m.shift = self.shift + shift
        n = len(y)
        t = [np.ones(n) if self.trend == "mean" else np.arange(1., n + 1)] if self.trend else []
        m.y, m.x0 = np.asarray(y, float), np.column_stack(t + [np.asarray(X, float).reshape(n, -1)] + ([m._extra(n)] if self.nout else []))
        return m


@njit(cache=True)
def _mrho(e, s):
    r = 0.
    for x in e:
        r += rho2(x / s)
    return r / len(e)


def rauto(y, s=1, X=None, names=(), kind="bip", tune=None, cv=None, kinds=("AO", "LS", "TC"), delta=.7, clean=True, cb=None, **kw):
    """The search of Hyndman and Khandakar with a robust fit, and robust criteria, at every step. The numbers of differences come from the cleaned series."""
    z = precl(y, s) if clean else y
    n = len(y)
    X = np.zeros((n, 0)) if X is None else X
    from .arima import ndiffs, nsdiffs
    d, D, info = kw.pop("d", None), kw.pop("D", None), dict(ur=[], sr=[])
    mxd, mxD, st = kw.get("mxd", 2), kw.get("mxD", 1), kw.get("stationary", False)
    v = z
    if X.shape[1] and np.ptp(X, axis=0).max() > 1e-12:
        Z = np.column_stack([np.ones(n), X])
        v = z - Z @ np.linalg.lstsq(Z, z, rcond=None)[0]
    if st:
        d = D = 0
    if s < 2:
        D = 0
    elif D is None:
        D, info["sr"] = nsdiffs(v, s, kw.get("seastest", "seas"), mxD) if n > 2 * s else (0, [])
    if d is None:
        d, info["ur"] = ndiffs(difference(v, 0, D, s), kw.get("test", "kpss"), kw.get("trend", False), kw.get("alpha", .05), mxd)
    f = lambda y, o, S, s, X, nm, c: Robust(y, o, S, s, X, nm, c, "bip" if kind == "flt" and s > 1 else kind, tune, cv, kinds, delta, quick=True).fit()      # the filter is slow with long seasons
    m, i = auto(y, s, X, names, d=d, D=D, fitter=f, cb=cb, **kw)
    m = Robust(y, m.order, m.seas, s, X, names, bool(m.trend), kind, tune, cv, kinds, delta).fit()
    i.update(info)
    return m, i


def precl(y, s=1, c=3.):
    """Series with values far from a robust trend and season replaced, as before the automatic choice (Hyndman 2021)."""
    from .desc import stl_parts
    t, se, r = stl_parts(y, s if s > 1 and len(y) >= 2 * s + 1 else 1)
    q1, q3 = np.quantile(r, [.25, .75])
    bad = (r < q1 - c * (q3 - q1)) | (r > q3 + c * (q3 - q1))
    if not bad.any() or bad.mean() > .3:
        return y.copy()
    i = np.arange(len(y))
    x = y - se
    x[bad] = np.interp(i[bad], i[~bad], x[~bad])
    return x + se


def tsoauto(y, s=1, X=None, names=(), cv=None, kinds=("AO", "LS", "TC"), delta=.7, discard="one", cb=None, **kw):
    """The procedure of the R package tsoutliers: automatic model, outliers, automatic model again with the outliers as regressors, until the orders stay."""
    n = len(y)
    X = np.zeros((n, 0)) if X is None else X
    m, i = auto(y, s, X, names, **kw)
    best = None
    seen = set()
    for r in range(4):
        r1 = Robust(y, m.order, m.seas, s, X, names, bool(m.trend), "tso", None, cv, kinds, delta, discard).fit()
        if best is None or r1.aicc < best[0].aicc:
            best = r1, i
        key = m.order, m.seas, bool(m.trend)
        if cb:
            cb(.3 + .15 * (r + 1))
        if key in seen or not r1.out:
            break
        seen.add(key)
        Z = np.column_stack([X, shapes(r1.out, n, r1.phi, r1.theta, r1.dl, delta, s)])
        try:
            m, i = auto(y, s, Z, list(names) + [f"{o[1]} {o[0]}" for o in r1.out], **kw)
        except ModelError:
            break
        if (m.order, m.seas, bool(m.trend)) in seen:
            i = i if (m.order, m.seas, bool(m.trend)) == key else best[1]
            break
    return best


# ============================================================ a date that is not known
@njit(cache=True)
def _tpath(e, G, s, m):
    n, k = len(e), G.shape[0]
    T, W = np.full((k, n), np.nan), np.full((k, n), np.nan)
    for t in range(m, n - 1):
        for j in range(k):
            xy = xx = 0.
            for i in range(n - t):
                xy += G[j, i] * e[t + i]
                xx += G[j, i] * G[j, i]
            T[j, t], W[j, t] = xy / np.sqrt(xx) / s, xy / xx
    return T, W


def scan(m, kinds=("LS", "AO", "TC", "IO"), delta=.7, B=499, seed=1, cb=None):
    """t value of every outlier type at every date for a fitted model, with the distribution of the largest one when nothing happened."""
    dl = difpoly(m.order[1], m.seas[1], m.s)
    n = len(m.y)
    k0 = len(dl) + len(m.phi)
    ar = np.convolve(np.r_[1., -m.phi], np.r_[1., -dl])
    v = np.convolve(ar, m.y - m.x0 @ m.b)[:n]
    v[:k0] = 0
    e = signal.lfilter([1.], np.r_[1., m.theta], v)
    G, _ = patterns(m.phi, m.theta, dl, n, delta, m.s)
    kinds = [k for k in kinds if k in G]
    M = np.array([G[k] for k in kinds])
    s = 1.4826 * np.median(np.abs(e[k0:] - np.median(e[k0:])))
    T, W = _tpath(e, M, s, k0)
    rng = np.random.default_rng(seed)
    X = np.empty((B, len(kinds)))
    for i in range(B):
        z = rng.standard_normal(n)
        z[:k0] = 0
        X[i] = np.nanmax(np.abs(_tpath(z, M, 1.4826 * np.median(np.abs(z[k0:] - np.median(z[k0:]))), k0)[0]), 1)
        if cb and i % 20 == 0:
            cb((i + 1) / B)
    o = []
    for j, k in enumerate(kinds):
        t = int(np.nanargmax(np.abs(T[j])))
        o.append(dict(kind=k, date=t, t=float(T[j, t]), w=float(W[j, t]), p=float((1 + (X[:, j] >= abs(T[j, t])).sum()) / (B + 1)), cv=float(np.quantile(X[:, j], .95))))
    return dict(kinds=kinds, T=T, W=W, top=o, cv=float(np.quantile(X.max(1), .95)))
