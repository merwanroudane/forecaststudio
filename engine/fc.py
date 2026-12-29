"""The common language of every forecasting method: data, result, options, transformations, rolling evaluation, intervals.

A method is a function (y, H, d, o) -> Fc. It sees a series without gaps on the scale chosen by the reader.
Developed by Dr Merwan Roudane (merwanroudane920@gmail.com, https://github.com/merwanroudane).
"""
import numpy as np
import pandas as pd
from scipy import stats
from .base import ModelError

TAUS = np.array([.005, .01, .025, .05, .1, .15, .2, .25, .3, .35, .4, .45, .5, .55, .6, .65, .7, .75, .8, .85, .9, .95, .975, .99, .995])


class Fc:
    """Result of a method. mean: H values. paths: simulated futures (B x H). sd: standard deviations. fit: one-step values inside the sample (nan where none).
    parts: what the page shows about the model. state: what is needed to forecast again without estimating."""

    def __init__(self, mean, paths=None, sd=None, fit=None, k=None, label="", parts=None, state=None, q=None, ll=None):
        self.mean, self.paths, self.sd, self.fit = np.asarray(mean, float).ravel(), paths, sd, fit
        self.k, self.label, self.parts, self.state, self.q, self.ll = k, label, parts or [], state, q, ll

    def quant(self, taus=TAUS):
        """Quantiles (H x taus) of the method itself, or None."""
        if self.q is not None:
            return np.array([np.interp(taus, TAUS, r) for r in self.q])
        if self.paths is not None:
            return np.quantile(self.paths, taus, axis=0).T
        if self.sd is not None:
            return self.mean[:, None] + np.asarray(self.sd, float)[:, None] * stats.norm.ppf(taus)[None]
        return None


class Data:
    """What a method knows besides the series: season, predictors now and later, dates, seed."""

    def __init__(self, s=1, X=None, Xf=None, xn=(), t=None, tf=None, seed=1, cb=None, state=None, show=False, freq="n"):
        self.s, self.X, self.Xf, self.xn, self.t, self.tf = max(int(s), 1), X, Xf, list(xn), t, tf
        self.seed, self.cb, self.state, self.show, self.freq = seed, cb or (lambda a: None), state, show, freq

    past = False                                                               # True: only past values of the predictors are known

    def rng(self):
        return np.random.default_rng(self.seed)


# ==================================================================== methods
METHODS = {}
FAMS = {}


class Opt:
    """One option: name, kind (int, num, sel, tog, multi, text), label, value, limits or choices, help, values under the quick and the thorough setting."""

    def __init__(self, n, kind, label, v, a=None, b=None, help=None, quick=None, deep=None, step=None):
        self.n, self.kind, self.label, self.v, self.a, self.b, self.help, self.quick, self.deep, self.step = n, kind, label, v, a, b, help, quick, deep, step

    def value(self, preset):
        if preset == "quick" and self.quick is not None:
            return self.quick
        if preset == "deep" and self.deep is not None:
            return self.deep
        return self.v


def I(n, label, v, lo=0, hi=1000, help=None, quick=None, deep=None, step=1):
    return Opt(n, "int", label, v, lo, hi, help, quick, deep, step)


def F(n, label, v, lo=None, hi=None, help=None, quick=None, deep=None, step=None):
    return Opt(n, "num", label, v, lo, hi, help, quick, deep, step)


def S(n, label, opts, v=None, help=None, quick=None, deep=None):
    o = opts if isinstance(opts, dict) else {a: str(a) for a in opts}
    return Opt(n, "sel", label, v if v is not None else next(iter(o)), o, None, help, quick, deep)


def B(n, label, v=False, help=None, quick=None, deep=None):
    return Opt(n, "tog", label, v, None, None, help, quick, deep)


def L(n, label, v, help=None):
    return Opt(n, "text", label, v, None, None, help)


CAN = dict(trend=1, season=0, nonlin=0, vol=0, breaks=0, short=1, zero=0)


class Method:
    def __init__(self, key, name, fam, fn, opts, ref, pk, desc, when, steps, eq, can, x, minn, slow, sens, pos, tags):
        self.key, self.name, self.fam, self.fn, self.opts, self.ref, self.pk, self.desc = key, name, fam, fn, list(opts), ref, pk, desc
        self.when, self.steps, self.eq, self.can, self.x, self.minn, self.slow, self.sens, self.pos, self.tags = when, steps, eq, CAN | (can or {}), x, minn, slow, sens, pos, tags

    def defaults(self, preset="mid"):
        return {o.n: o.value(preset) for o in self.opts}

    def __call__(self, y, H, d=None, /, **o):
        return self.fn(np.asarray(y, float), int(H), d or Data(), self.defaults() | o)


def method(key, name, fam, opts=(), ref="", pk="", desc="", when="", steps=(), eq="", can=None, x=0, minn=8, slow=0, sens=None, pos=False, tags=""):
    """x: 0 no predictors, 1 allowed, 2 required. slow: 1 seconds, 2 many seconds. sens: option and values to compare."""
    def w(fn):
        METHODS[key] = Method(key, name, fam, fn, opts, ref, pk, desc or name, when, list(steps), eq, can, x, minn, slow, sens, pos, tags)
        return fn
    return w


# ==================================================================== transformations
def guerrero(y, s):
    s = max(s, 4 if len(y) < 40 else s, 2)
    m = len(y) // s
    if m < 3 or (y <= 0).any():
        return 1.
    Z = y[len(y) - m * s:].reshape(m, s)
    mu, sd = Z.mean(1), Z.std(1, ddof=1)
    from scipy.optimize import minimize_scalar
    f = lambda l: (lambda r: r.std(ddof=1) / r.mean() if r.mean() > 0 else 9.)(sd / mu ** (1 - l))
    return float(minimize_scalar(f, bounds=(-1, 2), method="bounded").x)


class Trans:
    """Box-Cox family with its inverse. Medians go back to medians; the mean can be corrected."""

    def __init__(self, how, y, s=1):
        self.how = how
        self.l = {"log": 0., "sqrt": .5, "bc": None}.get(how, 1.)
        if how in ("log", "sqrt", "bc") and (y <= 0).any():
            raise ModelError("This transformation needs positive values. Choose 'None' or the inverse hyperbolic sine.")
        if how == "bc":
            self.l = guerrero(y, s)
        if how == "auto":
            l = guerrero(y, s) if (y > 0).all() else 1.
            self.l, self.how = (0. if l < .5 else 1.), "log" if l < .5 else "none"

    def go(self, y):
        if self.how == "ihs":
            return np.arcsinh(y)
        return y if self.how in ("none", None) else np.log(y) if abs(self.l) < 1e-6 else (y ** self.l - 1) / self.l

    def back(self, z):
        if self.how == "ihs":
            return np.sinh(z)
        if self.how in ("none", None):
            return z
        if abs(self.l) < 1e-6:
            return np.exp(np.clip(z, -700, 700))
        return np.maximum(self.l * z + 1, 1e-12) ** (1 / self.l)

    def say(self):
        return "None" if self.how in ("none", None) else "Logarithm" if abs(self.l) < 1e-6 and self.how != "ihs" else "Inverse hyperbolic sine" if self.how == "ihs" else f"Box-Cox, λ = {self.l:.2f}"


def strength(y, s):
    """Strength of trend and season of Wang, Smith and Hyndman, from an STL decomposition."""
    if s < 2 or len(y) < 2 * s + 1:
        return np.nan, 0.
    from statsmodels.tsa.seasonal import STL
    r = STL(y, period=s, seasonal=max(7, 2 * (len(y) // s // 2) + 1 if len(y) // s > 7 else 7), robust=False).fit()
    v = np.var(r.resid)
    return max(0., 1 - v / max(np.var(r.trend + r.resid), 1e-300)), max(0., 1 - v / max(np.var(r.seasonal + r.resid), 1e-300))


def seastest(y, s, crit=1.645):
    """The test of the M3 and M4 benchmarks: is the autocorrelation at the seasonal lag beyond its band?"""
    n = len(y)
    if s < 2 or n < 3 * s:
        return False
    x = y - y.mean()
    c = x @ x
    if c <= 0:
        return False
    r = np.array([x[k:] @ x[:-k] / c for k in range(1, s + 1)])
    return bool(abs(r[-1]) > crit / np.sqrt(n) * np.sqrt(1 + 2 * (r[:-1] ** 2).sum()))


def classical(y, s, mult=True):
    """Seasonal indices by ratios (or differences) to a centred moving average, as decompose() of R."""
    n = len(y)
    w = np.r_[.5, np.ones(s - 1), .5] / s if s % 2 == 0 else np.ones(s) / s
    c = np.convolve(y, w, "valid")
    o = (n - len(c)) // 2
    d = y[o:o + len(c)] / c if mult else y[o:o + len(c)] - c
    q = (np.arange(len(c)) + o) % s
    S = np.array([d[q == j].mean() if (q == j).any() else (1. if mult else 0.) for j in range(s)])
    return S / S.mean() if mult else S - S.mean()


class Season:
    """Takes the season out before a method that cannot model it, and puts it back into the forecasts."""

    def __init__(self, y, s, how):
        n = len(y)
        self.s, self.kind = s, "none"
        self.S = np.zeros(max(s, 1))
        if how == "none" or s < 2 or n < 2 * s + 2:
            return
        if how == "auto":
            how = ("mult" if (y > 0).all() else "add") if seastest(y, s) else "none"
        if how == "stl":
            from statsmodels.tsa.seasonal import STL
            r = STL(y, period=s, robust=True).fit()
            self.kind, self.all = "stl", np.asarray(r.seasonal)
            self.S = np.empty(s)
            self.S[(np.arange(n - s, n)) % s] = self.all[-s:]
            return
        if how == "mult" and (y <= 0).any():
            how = "add"
        self.kind = how
        if how != "none":
            self.S = classical(y, s, how == "mult")

    def go(self, y):
        i = np.arange(len(y)) % self.s
        return y if self.kind == "none" else y - self.all if self.kind == "stl" else y / self.S[i] if self.kind == "mult" else y - self.S[i]

    def back(self, z, n0):
        """n0: position of the first value of z on the calendar of the sample."""
        i = (n0 + np.arange(z.shape[-1])) % self.s
        if self.kind == "stl" and n0 == 0:
            return z + self.all[:z.shape[-1]]
        return z if self.kind == "none" else z * self.S[i] if self.kind == "mult" else z + self.S[i]

    def say(self):
        return {"none": "Not adjusted", "mult": "Multiplicative indices", "add": "Additive indices", "stl": "STL"}[self.kind]


# ==================================================================== one forecast on the original scale
def once(m, y, H, d, o, trans="none", seas="none"):
    """Runs a method behind a transformation and a seasonal adjustment."""
    y = np.asarray(y, float)
    if len(y) < m.minn:
        raise ModelError(f"{m.name} needs at least {m.minn} periods; the sample has {len(y)}.")
    if m.pos and (y <= 0).any():
        raise ModelError(f"{m.name} needs positive values.")
    T = Trans(trans, y, d.s)
    z = T.go(y)
    if seas == "auto" and T.how not in ("none", None):
        seas = "add" if seastest(z, d.s) else "none"
    A = Season(z, d.s, seas)
    z = A.go(z)
    r = m.fn(z, H, d, m.defaults() | o)
    n = len(y)
    if not np.isfinite(r.mean).all():
        raise ModelError(f"{m.name} gave no usable forecast with these options.")
    b = lambda v: T.back(A.back(np.asarray(v, float), n))
    r.raw = r.mean
    if r.paths is not None:
        r.paths = b(r.paths)
    elif r.sd is not None and (T.how not in ("none", None) or A.kind == "mult"):
        r.q = np.array([b(r.mean + r.sd * k) for k in stats.norm.ppf(TAUS)]).T
        r.sd = None
    elif r.q is not None:
        r.q = np.array([b(c) for c in np.asarray(r.q).T]).T
    r.mean = b(r.mean)
    if r.fit is not None:
        r.fit = T.back(A.back(np.asarray(r.fit, float), 0))
    r.T, r.A = T, A
    return r


def future(X, xn, H, how, s, given=None):
    """Values of the predictors after the end of the sample."""
    if X is None or not X.shape[1]:
        return None
    if how == "known" and given is not None and len(given) >= H and np.isfinite(given[:H]).all():
        return given[:H]
    if how == "last" or how == "known":
        return np.repeat(X[-1:], H, 0)
    from .fceval import theta
    F = np.empty((H, X.shape[1]))
    for j in range(X.shape[1]):
        x = X[:, j]
        F[:, j] = x[-1] if np.ptp(x) == 0 or len(np.unique(x)) < 4 else theta(x, s if len(x) > 3 * s and seastest(x, s) else 1, H)
    return F


# ==================================================================== rolling evaluation
class Track:
    """Forecasts made again and again from earlier dates. F: origins x horizons; A: what happened; Q: quantiles; last: value at the origin."""

    def __init__(self, ends, F, A, Q, last, secs=0., own=False):
        self.ends, self.F, self.A, self.Q, self.last, self.secs, self.own = ends, F, A, Q, last, secs, own

    @property
    def E(self):
        return self.A - self.F


def origins(n, H, k, step, minn, full=False):
    """k origins, as many of them as possible with all H values observed."""
    hi = n - H if full or n - H - (k - 1) * step >= minn else n - 1
    e = np.arange(hi, 0, -step)
    e = e[e >= minn][:k][::-1]
    if len(e) < 2:
        e = np.arange(n - 1, 0, -step)
        e = e[e >= minn][:k][::-1]
    if len(e) < 2:
        raise ModelError("The series is too short for a test period. Lower the number of forecast origins, the horizon or the lags.")
    return e


def backtest(m, y, H, d, o, trans="none", seas="none", k=12, step=1, moving=0, refit=True, xhow="fc", cb=None, at=None):
    """Rolling origin. moving: length of a moving window, 0 for all the past. refit False: the model of the first origin is kept (only for methods with a state)."""
    import time
    n = len(y)
    E = origins(n, H, k, step, max(m.minn, moving, 3)) if at is None else np.asarray(at)
    F, A = np.full((len(E), H), np.nan), np.full((len(E), H), np.nan)
    Q, st, t0 = np.full((len(E), H, len(TAUS)), np.nan), None, time.time()
    for i, e in enumerate(E):
        a = max(0, e - moving) if moving else 0
        X = None if d.X is None else d.X[a:e]
        given = None if d.X is None else (d.X[e:e + H] if e + H <= n else None if d.Xf is None else np.vstack([d.X[e:], d.Xf])[:H])
        q = Data(d.s, X, future(X, d.xn, H, xhow, d.s, given), d.xn, None if d.t is None else d.t[a:e], None if d.t is None else np.r_[d.t[e:], [] if d.tf is None else d.tf][:H], d.seed, None, st if not refit else None, False, d.freq)
        try:
            r = once(m, y[a:e], H, q, o, trans, seas)
        except ModelError:
            if i == 0 and len(E) < 3:
                raise
            continue
        if not refit and st is None:
            st = r.state
        F[i] = r.mean
        g = y[e:e + H]
        A[i, :len(g)] = g
        w = r.quant()
        if w is not None:
            Q[i] = w
        if cb:
            cb((i + 1) / len(E))
    if not np.isfinite(F).any():
        raise ModelError(f"{m.name} could not be estimated in the test period. Give it more periods, fewer lags or fewer origins.")
    ok = np.isfinite(F[:, 0])
    return Track(E[ok], F[ok], A[ok], Q[ok] if np.isfinite(Q[ok]).all() else None, y[E[ok] - 1], time.time() - t0, np.isfinite(Q[ok]).all())


BENCH = {"naive": "Naive: last value", "snaive": "Seasonal naive", "drift": "Random walk with drift", "mean": "Mean of the past", "theta": "Theta method", "ses": "Simple exponential smoothing"}


def simple(kind, y, s, H):
    n = len(y)
    if kind == "snaive" and s > 1 and n >= s:
        return y[n - s + np.arange(H) % s]
    if kind == "drift":
        return y[-1] + (y[-1] - y[0]) / (n - 1) * np.arange(1, H + 1)
    if kind == "mean":
        return np.full(H, y.mean())
    if kind == "theta":
        from .fceval import theta
        return theta(y, s if seastest(y, s) else 1, H)
    if kind == "ses":
        from .smooth import sesopt
        return np.full(H, sesopt(y)[1])
    return np.full(H, y[-1])


def rivals(tr, y, s, kinds):
    """The simple methods from the same origins."""
    H = tr.F.shape[1]
    return {k: np.array([simple(k, y[:e], s, H) for e in tr.ends]) for k in kinds if not (k == "snaive" and s < 2)}


# ==================================================================== distribution of the forecast
def scales(E):
    """Size of the errors by horizon, smooth and not decreasing."""
    H = E.shape[1]
    s = np.array([np.sqrt(np.nanmean(E[:, h] ** 2)) if np.isfinite(E[:, h]).sum() > 1 else np.nan for h in range(H)])
    i = np.flatnonzero(np.isfinite(s) & (s > 0))
    if not len(i):
        return np.full(H, 1e-12)
    b = np.polyfit(np.log(i + 1.), np.log(s[i]), 1) if len(i) > 2 else (.5, np.log(s[i[0]]))
    fitted = np.exp(b[1] + np.clip(b[0], 0, 1) * np.log(np.arange(1, H + 1)))
    s = np.where(np.isfinite(s), s, fitted)
    s = np.sqrt(s * fitted)
    return np.maximum.accumulate(s)


def conformal(mean, E, taus=TAUS, sym=True):
    """Quantiles from the errors of the test period: errors divided by their size at each horizon, pooled, with the finite-sample correction."""
    s = scales(E)
    z = (E / s).ravel()
    z = np.sort(z[np.isfinite(z)])
    n = len(z)
    if sym:
        a = np.sort(np.abs(z))
        lv = np.minimum(np.ceil((n + 1) * np.abs(2 * taus - 1)) / n, 1)
        w = np.where(taus == .5, 0, np.sign(taus - .5) * np.quantile(a, lv))
    else:
        w = np.quantile(z, np.where(taus > .5, np.minimum((n + 1) * taus / n, 1), np.maximum(((n + 1) * taus - 1) / n, 0)))
    return mean[:, None] + s[:, None] * w[None]


def interval(Q, level):
    a = (1 - level / 100) / 2
    return np.array([np.interp(a, TAUS, q) for q in Q]), np.array([np.interp(1 - a, TAUS, q) for q in Q])


def pastq(tr, first=6):
    """For methods without a distribution: at each origin the quantiles use only errors known at that date."""
    H = tr.F.shape[1]
    Q = np.full(tr.F.shape + (len(TAUS),), np.nan)
    for i, e in enumerate(tr.ends):
        E = tr.E[:i].copy()
        for j in range(i):
            E[j, np.arange(H) >= e - tr.ends[j]] = np.nan
        if np.isfinite(E).sum() >= first:
            Q[i] = conformal(tr.F[i], E)
    return Q
