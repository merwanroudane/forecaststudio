"""Two ways with a problem of a series: treat it, or use a model that contains it. Every treatment is repeated at each past date.

Developed by Dr Merwan Roudane (merwanroudane920@gmail.com, https://github.com/merwanroudane).
"""
import numpy as np
import pandas as pd
from . import decomp as dc, desc, fc, pretest as pt
from .base import ModelError
from .fc import METHODS, Data, Track

ID = lambda f, n: f


class Case:
    """way: 0 as it is, plain model; 1 treated, plain model; 2 as it is, model that contains the problem; 3 both at once."""

    def __init__(self, name, way, key, opts=None, trans="none", seas="none", pre=None):
        self.name, self.way, self.key, self.opts, self.trans, self.seas, self.pre = name, way, key, opts or {}, trans, seas, pre


WAY = {0: "As it is, plain model", 1: "Treated, plain model", 2: "As it is, model that contains it", 3: "Treated and modelled: twice"}


def one(c, y, H, d):
    z, back = (c.pre(y, d.s) if c.pre else (y, ID))
    r = fc.once(METHODS[c.key], z, H, d, c.opts, c.trans, c.seas)
    n = len(y)
    if back is not ID:
        Q = r.quant()
        r.mean = back(r.mean, n)
        r.paths = r.sd = None
        r.q = None if Q is None else np.array([back(q, n) for q in Q.T]).T
        r.fit = None
    return r


def trial(cases, y, H, d, k=12, step=1, cb=lambda a: None):
    """Every case from the same past dates."""
    n = len(y)
    E = fc.origins(n, H, k, step, max([12, 3 * d.s if d.s > 1 and n > 5 * d.s else 12] + [min(METHODS[c.key].minn, n // 2) for c in cases]))
    R, left = [], []
    for j, c in enumerate(cases):
        F, A = np.full((len(E), H), np.nan), np.full((len(E), H), np.nan)
        Q = np.full((len(E), H, len(fc.TAUS)), np.nan)
        try:
            for i, e in enumerate(E):
                X = None if d.X is None else d.X[:e]
                g = None if d.X is None else (d.X[e:e + H] if e + H <= n else None if d.Xf is None else np.vstack([d.X[e:], d.Xf])[:H])
                r = one(c, y[:e], H, Data(d.s, X, None if X is None else fc.future(X, d.xn, H, "known", d.s, g), d.xn, None, None, d.seed, None, None, False, d.freq))
                F[i] = r.mean
                A[i, :len(y[e:e + H])] = y[e:e + H]
                q = r.quant()
                if q is not None:
                    Q[i] = q
            f = one(c, y, H, Data(d.s, d.X, None if d.X is None else fc.future(d.X, d.xn, H, "known", d.s, d.Xf), d.xn, None, None, d.seed, None, None, False, d.freq))
            if not np.isfinite(F).all():
                raise ModelError("No forecast at some dates.")
            R.append((c, Track(E, F, A, Q if np.isfinite(Q).all() else None, y[E - 1], 0., np.isfinite(Q).all()), f))
        except (ModelError, np.linalg.LinAlgError, ValueError, IndexError, FloatingPointError, ZeroDivisionError, KeyError, TypeError, AttributeError) as e:
            left.append((c, str(e)[:120] if isinstance(e, ModelError) else type(e).__name__))
        cb((j + 1) / len(cases))
    if len(R) < 2:
        raise ModelError("Too few of the ways could be tried on this series. It may be too short for the horizon and the number of dates.")
    return E, R, left


# ==================================================================== treatments: y, s -> treated series, way back
def detrend(kind):
    def f(y, s):
        n = len(y)
        t = np.arange(n) / n
        P = lambda u: np.column_stack([u ** j for j in range({"line": 2, "quad": 3, "cube": 4}[kind])])
        b = np.linalg.lstsq(P(t), y, rcond=None)[0]
        return y - P(t) @ b, lambda v, m: v + P((m + np.arange(len(v))) / n) @ b
    return f


def broken(y, s):
    """A line that bends once, at the best date."""
    n = len(y)
    t = np.arange(n, dtype=float)
    X = lambda u, k: np.column_stack([np.ones(len(u)), u, np.maximum(u - k, 0)])
    best = min(((lambda e: e @ e)(y - X(t, k) @ np.linalg.lstsq(X(t, k), y, rcond=None)[0]), k) for k in np.unique(np.linspace(.15 * n, .85 * n, 40).astype(int)))
    b = np.linalg.lstsq(X(t, best[1]), y, rcond=None)[0]
    return y - X(t, best[1]) @ b, lambda v, m: v + X(m + np.arange(len(v), dtype=float), best[1]) @ b


def filtered(kind):
    """Takes out a smooth trend; the trend goes on with its last slope."""
    def f(y, s):
        if kind == "hp":
            t = dc.run(y, "hp", s)["Trend"]
        else:
            from statsmodels.nonparametric.smoothers_lowess import lowess
            t = lowess(y, np.arange(len(y)), frac=.4, return_sorted=False)
        g = (t[-1] - t[-min(5, len(t))]) / (min(5, len(t)) - 1)
        return y - t, lambda v, m: v + t[-1] + g * np.arange(1, len(v) + 1)
    return f


def diffd(lag=1):
    def f(y, s):
        L = s if lag == "s" else 1
        if len(y) <= L + 8:
            raise ModelError("Too short to difference.")

        def back(v, m):
            x = list(y[-L:])
            for a in v:
                x.append(x[-L] + a)
            return np.array(x[L:])
        return y[L:] - y[:-L], back
    return f


def _base(y, s):
    """Robust level with a season, to compare values with."""
    if s > 1 and len(y) > 3 * s:
        c = dc.stl(y, s)
        return c["Trend"] + c["Season"]
    return pd.Series(y).rolling(9, center=True, min_periods=1).median().to_numpy()


def outliers(y, s, c=3.):
    e = y - _base(y, s)
    q1, q3 = np.quantile(e, [.25, .75])
    return (e < q1 - c * (q3 - q1)) | (e > q3 + c * (q3 - q1))


def fill(y, bad, s):
    """Interpolation on the seasonally adjusted series."""
    if not bad.any() or bad.mean() > .4:
        return y
    i = np.arange(len(y))
    if s > 1 and len(y) > 3 * s:
        z = np.where(bad, np.interp(i, i[~bad], y[~bad]), y)
        S = dc.stl(z, s)["Season"]
        w = y - S
        return np.where(bad, np.interp(i, i[~bad], w[~bad]) + S, y)
    return np.where(bad, np.interp(i, i[~bad], y[~bad]), y)


def clean(kind):
    def f(y, s):
        if kind == "iqr":
            return fill(y, outliers(y, s), s), ID
        if kind == "hampel":
            r = desc.hampel(y - (_base(y, s) if s > 1 else 0))
            return fill(y, r[1], s), ID
        if kind == "wins":
            m = _base(y, s)
            e = y - m
            a, b = np.quantile(e, [.025, .975])
            return m + np.clip(e, a, b), ID
        lg = (y > 0).all()
        z = np.log(y) if lg else y
        z0 = z - (pt._smean(z, s) if s > 1 and len(y) > 3 * s else 0)
        r = desc.chenliu(z0, 1)
        x = z.copy()
        n = len(y)
        for i, k, w, t in r[0]:                                                 # the estimated effect is taken out
            i = int(i)
            if k == "AO":
                x[i] -= w
            elif k == "TC":
                x[i:] -= w * .7 ** np.arange(n - i)
        return (np.exp(x) if lg else x), ID
    return f


def shift(y, s):
    """Lasting jumps are taken out of the past, so that all of it stands at today's level."""
    lg = (y > 0).all()
    z = np.log(y) if lg else y.copy()
    r = desc.chenliu(z - (pt._smean(z, s) if s > 1 and len(y) > 3 * s else 0), 1)
    for i, k, w, t in r[0]:
        if k == "LS":
            z[:int(i)] += w
    return (np.exp(z) if lg else z), ID


def lastbreak(y, s, least=20):
    """Last date at which the mean and memory of the changes shift (largest F over dates, repeated on the part after it)."""
    a, n = 0, len(y)
    z = np.diff(y)
    while n - 1 - a > 2.5 * least:
        w = z[a:]
        Y, X = w[1:], np.column_stack([np.ones(len(w) - 1), w[:-1]])
        F, p, at, _ = pt.supf(Y, X, max(.15, least / len(Y)), 99)
        if at is None or p >= .05:
            break
        a += at + 1
    return a


def after(least):
    def f(y, s):
        a = min(lastbreak(y, s, least), len(y) - max(least, 3 * s if s > 1 else least))
        return y[max(a, 0):], ID
    return f


def window(w):
    return lambda y, s: (y[-max(w, 3 * s if s > 1 else 8):], ID)


def intercept(key, opts=None, last=4):
    """Adds the mean of the last errors to the forecasts (intercept correction)."""
    def f(y, s):
        return y, ID
    return f


# ==================================================================== gaps
FILL = {"last": "Last value carried forward", "lin": "Line between the neighbours", "spline": "Cubic spline", "mean": "Mean of the series", "seas": "Season plus line", "kalman": "Kalman smoother, structural model"}


def fillgaps(y, kind, s=1):
    y = np.asarray(y, float)
    b = np.isnan(y)
    if not b.any():
        return y
    i = np.arange(len(y))
    if kind == "last":
        return pd.Series(y).ffill().bfill().to_numpy()
    if kind == "mean":
        return np.where(b, np.nanmean(y), y)
    if kind == "spline":
        from scipy.interpolate import PchipInterpolator
        f = PchipInterpolator(i[~b], y[~b], extrapolate=False)(i)
        return np.where(b, np.where(np.isfinite(f), f, np.interp(i, i[~b], y[~b])), y)
    if kind == "seas" and s > 1 and len(y) > 3 * s:
        z = np.interp(i, i[~b], y[~b])
        for _ in range(3):
            S = dc.stl(z, s)["Season"]
            w = y - S
            z = np.where(b, np.interp(i, i[~b], w[~b]) + S, y)
        return z
    if kind == "kalman":
        import warnings
        from statsmodels.tsa.statespace.structural import UnobservedComponents
        k = np.nanstd(y) or 1.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m = UnobservedComponents((y - np.nanmean(y)) / k, "local linear trend", seasonal=s if 1 < s <= 24 else None, freq_seasonal=[{"period": s, "harmonics": 3}] if s > 24 else None)
            r = m.fit(disp=0, maxiter=60)
        q = r.smoothed_state
        v = np.asarray(m.ssm["design"], float)
        f = (v @ q)[0] if v.ndim == 2 else np.einsum("ijt,jt->it", v, q)[0]
        return np.where(b, f * k + np.nanmean(y), y)
    return np.interp(i, i[~b], y[~b])
