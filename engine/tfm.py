"""Intervention analysis (Box and Tiao 1975) and transfer functions (Box and Jenkins 1970): effects that build up or fade through a rational lag, with ARIMA noise."""
import numpy as np
from scipy import optimize, signal
from .arima import Arima, _kf, _pac, _invert, _unpac, difference, roots
from .base import ModelError

SHAPE = {"step": "Step: from the date to the end", "pulse": "Pulse: the date only", "range": "Between two dates", "ramp": "Ramp: grows by one each period", "var": "A series of the data, transfer function"}
FORM = {(0, 0): "Whole effect at once", (0, 1): "Gradual, first-order decay", (0, 2): "Second-order dynamics, may oscillate"}


def build(kind, n, a=0, b=0, x=None):
    """Input series of length n; a, b: positions of the dates."""
    t = np.arange(n)
    if kind == "step":
        return (t >= a).astype(float)
    if kind == "pulse":
        return (t == a).astype(float)
    if kind == "range":
        return ((t >= a) & (t <= b)).astype(float)
    if kind == "ramp":
        return np.maximum(t - a + 1., 0)
    return np.asarray(x, float)


def cols(inp, dl, n=None):
    """Regressors u(t-b-i) / delta(B) of one input, i = 0 to s. Before the sample the input keeps its first value."""
    u = inp["u"] if n is None else inp["u"][:n]
    n = len(u)
    C = []
    for i in range(inp["s"] + 1):
        k = inp["b"] + i
        v = np.r_[np.full(min(k, n), u[0]), u[:max(n - k, 0)]]
        if len(dl):
            v = signal.lfilter([1.], np.r_[1., -dl], v - u[0]) + u[0] / (1 - dl.sum())
        C.append(v)
    return np.column_stack(C)


class Transfer(Arima):
    """inputs: list of dicts u, b (delay), s (numerator order), r (denominator order), name."""

    def __init__(self, y, order, seas=(0, 0, 0), s=1, inputs=(), X=None, names=(), const=True, future=None):
        self.inputs, n = list(inputs), len(y)
        X = np.zeros((n, 0)) if X is None else np.asarray(X, float).reshape(n, -1)
        self.X, self.nx = X, X.shape[1]
        self.dcut = [int(v) for v in np.cumsum([0] + [i["r"] for i in self.inputs])]
        self.nd = self.dcut[-1]
        self.delta = np.zeros(self.nd)
        nm = [f"{i['name']}: effect{'' if i['s'] == 0 and i['b'] == 0 else f' after {i[chr(98)] + j}'}" for i in self.inputs for j in range(i["s"] + 1)]
        super().__init__(y, order, seas, s, np.column_stack([X] + [cols(i, np.r_[.5, np.zeros(i["r"] - 1)] if i["r"] else np.zeros(0)) for i in self.inputs]), list(names) + nm, const, "CSS-ML")
        self.dn = [f"{i['name']}: δ{j + 1}" for i in self.inputs for j in range(i["r"])]
        self.npar += self.nd
        self.full = True

    def _put(self, dl):
        """Regressors for given denominators."""
        k = bool(self.trend) + self.nx
        Z = np.column_stack([cols(i, dl[a:b]) for i, a, b in zip(self.inputs, self.dcut[:-1], self.dcut[1:])])
        self.x0[:, k:] = Z
        self.w[:, 1 + k:] = difference(Z, self.order[1], self.seas[1], self.s)

    def _dl(self, z):
        return np.concatenate([_pac(z[a:b]) for a, b in zip(self.dcut[:-1], self.dcut[1:])]) if self.nd else np.zeros(0)

    def fit(self, start=None):
        m = len(self.free)
        noise = Arima(self.y, self.order, self.seas, self.s, self.x0[:, bool(self.trend):], self.xn[bool(self.trend):], bool(self.trend)).fit()
        if not self.nd:
            z0 = noise.c
        q = self._zc(noise.c)

        def f(z):
            self._put(self._dl(z[m:]))
            return -self.ll(self._tr(z[:m])) / self.n
        best = None
        for d in ((.6, -.3, .95) if self.nd else (0,)):
            z = np.r_[q, np.concatenate([np.r_[np.arctanh(d), np.zeros(i["r"] - 1)] if i["r"] else np.zeros(0) for i in self.inputs]) if self.nd else np.zeros(0)]
            if len(z):
                r = optimize.minimize(f, z, method="BFGS", options=dict(gtol=1e-6, maxiter=300))
                z, v = r.x, r.fun
            else:
                v = f(z)
            if best is None or v < best[0] - 1e-9:
                best = v, z
        z = best[1]
        self.delta = self._dl(z[m:])
        self._put(self.delta)
        self.c = self._tr(z[:m])
        self.loglik, self.b, self.s2ml, self.z, self.F, self.S = self.ll(self.c, True)
        if self.b is None:
            raise ModelError("The likelihood could not be computed for this model.")
        self._finish()
        self.names = self.names + self.dn
        return self

    def _zc(self, c):
        i = self.cut
        c = np.asarray(c, float).copy()
        for u, v in ((1, 2), (3, 4)):
            c[i[u]:i[v]] = _invert(c[i[u]:i[v]])
        q = [_unpac(c[i[0]:i[1]]), _unpac(-c[i[1]:i[2]]), _unpac(c[i[2]:i[3]]), _unpac(-c[i[3]:i[4]])]
        return np.clip(np.concatenate(q), -2.5, 2.5) if all(v is not None for v in q) else np.zeros(len(c))

    def coef(self):
        return np.r_[self.c, self.b, self.delta]

    def _vec(self):
        x, ok, h = super()._vec()
        return np.r_[x[:-1], self.delta, x[-1]], np.r_[ok[:-1], np.ones(self.nd, bool), True], np.r_[h[:-1], np.full(self.nd, 1e-3), h[-1]]

    def _obs(self, x):
        k = len(x) - 1 - self.nd
        if self.nd:
            self._put(x[k:-1])
        try:
            return super()._obs(np.r_[x[:k], x[-1]])
        finally:
            if self.nd:
                self._put(self.delta)

    # ---- effects
    def _of(self, j):
        """Positions of input j in the coefficient vector: numerator and denominator."""
        a = len(self.free) + bool(self.trend) + self.nx + sum(i["s"] + 1 for i in self.inputs[:j])
        n = len(self.free) + self.k
        return np.arange(a, a + self.inputs[j]["s"] + 1), np.arange(n + self.dcut[j], n + self.dcut[j + 1])

    def effect(self, j, V, n=None):
        """Effect of input j on the level at every period, with standard errors."""
        i = self.inputs[j]
        base = i["u"][0] if i.get("kind") == "var" else 0.
        return self._delta(j, V, lambda w, d: cols(dict(i, u=i["u"] - base), d, n) @ w)

    def response(self, j, V, H, step=True):
        """Response of the level to a step or a pulse of size one after 0 to H periods."""
        i = self.inputs[j]
        u = np.r_[0., np.ones(H + 1) if step else np.r_[1., np.zeros(H)]]
        return self._delta(j, V, lambda w, d: (cols(dict(i, u=u), d) @ w)[1:])

    def gain(self, j, V):
        """Sum of the numerator over one less the denominator: total effect in the long run."""
        a, s = self._delta(j, V, lambda w, d: np.array([w.sum() / (1 - d.sum())]))
        return float(a[0]), float(s[0])

    def total(self, V, n=None):
        """Effect of all the inputs together at every period, with standard errors that allow for their covariance."""
        J = range(len(self.inputs))
        P = [self._of(j) for j in J]
        p = np.concatenate([np.r_[a, b] for a, b in P]).astype(int)
        c = self.coef()

        def g(x):
            v = c.copy()
            v[p] = x
            return sum(cols(dict(i, u=i["u"] - (i["u"][0] if i.get("kind") == "var" else 0.)), v[b.astype(int)], n) @ v[a] for i, (a, b) in zip(self.inputs, P))
        x = c[p]
        h = np.maximum(1e-5 * np.abs(x), 1e-7)
        D = np.column_stack([(g(x + e) - g(x - e)) / (2 * e.sum()) for e in np.diag(h)])
        return g(x), np.sqrt(np.maximum(np.einsum("ij,jk,ik->i", D, V[np.ix_(p, p)], D), 0))

    def _delta(self, j, V, f):
        a, b = self._of(j)
        c = self.coef()
        g = lambda v: f(v[:len(a)], v[len(a):])
        p = np.r_[a, b].astype(int)
        x = c[p]
        h = np.maximum(1e-5 * np.abs(x), 1e-7)
        J = np.column_stack([(g(x + e) - g(x - e)) / (2 * e.sum()) for e in np.diag(h)])
        W = V[np.ix_(p, p)]
        return g(x), np.sqrt(np.maximum(np.einsum("ij,jk,ik->i", J, W, J), 0))

    def forecast(self, H, Xf=None, Uf=None):
        """Uf: future values of each input (H rows)."""
        n = len(self.y)
        Xf = np.zeros((H, self.nx)) if Xf is None else np.asarray(Xf, float).reshape(H, -1)
        Z = [cols(dict(i, u=np.r_[i["u"], Uf[:, j]]), self.delta[a:b])[n:] for j, (i, a, b) in enumerate(zip(self.inputs, self.dcut[:-1], self.dcut[1:]))]
        return super().forecast(H, np.column_stack([Xf] + Z))


def noise_orders(y, pre, s, X, inputs, names, **kw):
    """Orders of the noise: from the periods before the first date, or from the whole sample with the inputs as regressors."""
    from .arima import auto
    if pre is not None and pre >= max(25, 3 * s):
        k = np.ptp(X[:pre], axis=0) > 1e-12 if X.shape[1] else np.zeros(0, bool)
        return auto(y[:pre], s, X[:pre][:, k], [n for n, v in zip(names, k) if v], **kw)
    Z = np.column_stack([X] + [cols(i, np.zeros(0)) for i in inputs])
    nm, k, c = list(names) + [f"u{j}" for j in range(Z.shape[1] - X.shape[1])], [], np.ones((len(y), 1))
    for j in range(Z.shape[1]):                               # two events with the same date and shape are one regressor here
        if np.linalg.matrix_rank(np.column_stack([c, Z[:, j]])) > c.shape[1]:
            c = np.column_stack([c, Z[:, j]])
            k.append(j)
    return auto(y, s, Z[:, k], [nm[j] for j in k], **kw)


def expost(y, pre, m, X, H=None):
    """Forecast of the periods after the date by a model estimated only on the periods before it."""
    k = np.ptp(X[:pre], axis=0) > 1e-12 if X.shape[1] else np.zeros(0, bool)
    a = Arima(y[:pre], m.order, m.seas, m.s, X[:pre][:, k], [f"x{i}" for i in range(int(k.sum()))], bool(m.trend)).fit()
    f, s = a.forecast(len(y) - pre, X[pre:][:, k])
    e = y[pre:] - f
    P = a.psi(len(e))
    L = np.zeros((len(e),) * 2)
    for j in range(len(e)):
        L[j:, j] = P[:len(e) - j]
    z = np.linalg.solve(L, e)                                # innovations after the date
    n = np.arange(1, len(e) + 1)
    from scipy import stats
    q = np.cumsum(z ** 2) / a.sigma2                         # Box and Tiao (1976)
    return dict(f=f, s=s, e=e, q=q, p=stats.f.sf(q / n, n, max(a.n - a.npar, 1)), model=a)
