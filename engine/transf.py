"""Transformations of a time series. Every function receives the series on its complete calendar (missing periods are nan) and returns a series of the same length."""
import numpy as np
import pandas as pd
from scipy import optimize, special, stats
from .base import ModelError

RT = {"c": "A constant mean", "ct": "A linear trend", "rw": "A random walk with drift"}


# ============================================================== small tools
def lag(x, l=1):
    y = np.full(len(x), np.nan)
    if l >= 0:
        y[l:] = x[:len(x) - l]
    else:
        y[:l] = x[-l:]
    return y


def _run(x):
    """First and last position of the longest stretch without gaps."""
    i = np.flatnonzero(np.isfinite(x))
    if not len(i):
        raise ModelError("The series is empty.")
    g = max(np.split(i, np.flatnonzero(np.diff(i) > 1) + 1), key=len)
    return g[0], g[-1] + 1


def _on(x, k, f, mn=8):
    """f on the longest stretch without gaps inside the periods in use."""
    z = np.where(k["w"], x, np.nan)
    a, b = _run(z)
    if b - a < mn:
        raise ModelError(f"This transformation needs at least {mn} periods in a row.")
    y = np.full(len(x), np.nan)
    y[a:b] = f(z[a:b])
    return y


def _in(x, k):
    """Observed values of the periods in use: means, variances and parameters are estimated with them."""
    z = x[k["w"]]
    z = z[np.isfinite(z)]
    if len(z) < 3:
        raise ModelError("Too few observed periods.")
    return z


def _roll(x, l, f, center=False):
    y = np.full(len(x), np.nan)
    if l <= len(x):
        y[l - 1:] = f(np.lib.stride_tricks.sliding_window_view(x, l))
    return lag(y, -(l // 2)) if center else y


def frac(x, d):
    """(1-L)^d with all the past of the stretch: Granger and Joyeux (1980), Hosking (1981)."""
    n = len(x)
    w = np.r_[1., np.cumprod((np.arange(1, n) - 1 - d) / np.arange(1, n))]
    return np.convolve(x, w)[:n]


# ===================================================== families with a parameter
def bc(x, lam):
    with np.errstate(all="ignore"):
        return np.log(x) if abs(lam) < 1e-10 else (np.power(x, lam) - 1) / lam


def yj(x, lam):
    x = np.asarray(x, float)
    with np.errstate(all="ignore"):
        a = np.log1p(x) if abs(lam) < 1e-10 else (np.power(1 + x, lam) - 1) / lam
        b = -np.log1p(-x) if abs(lam - 2) < 1e-10 else -(np.power(1 - x, 2 - lam) - 1) / (2 - lam)
    return np.where(np.isnan(x), np.nan, np.where(x >= 0, a, b))


def ihs(x, th):
    return x if th < 1e-12 else np.arcsinh(th * x) / th


def _s2(z, m):
    """Variance of the errors when z has a constant mean, a linear trend, or is a random walk with drift."""
    if m == "rw":
        return np.diff(z).var()
    X = np.ones((len(z), 1)) if m == "c" else np.column_stack([np.ones(len(z)), np.linspace(-1, 1, len(z))])
    return ((z - X @ np.linalg.lstsq(X, z, rcond=None)[0]) ** 2).mean()


def loglik(x, a, fam="bc", m="rw"):
    """Concentrated normal log-likelihood of the parameter a, with the Jacobian of the transformation."""
    if fam == "ihs":
        z, J = ihs(x, a), -.5 * np.log1p((a * x) ** 2)
    elif fam == "yj":
        z, J = yj(x, a), (a - 1) * np.sign(x) * np.log1p(np.abs(x))
    else:
        z, J = bc(x, a), (a - 1) * np.log(x)
    J = J[1:] if m == "rw" else J
    s = _s2(z, m)
    return -len(J) / 2 * np.log(s) + J.sum() if np.isfinite(s) and s > 0 else -np.inf


def fitpar(x, fam="bc", m="rw", lo=-3., hi=4., grid=False):
    """Maximum likelihood, 95% interval and likelihood-ratio tests of the usual values."""
    s = np.abs(x).mean() if fam == "ihs" else 1.
    if fam == "bc":
        if (x <= 0).any():
            raise ModelError("The Box-Cox transformation needs positive values. Use Yeo-Johnson or the inverse hyperbolic sine.")
        gm = np.exp(np.log(x).mean())
        x = x / gm                                                       # the estimate of the power does not depend on the unit
    if fam == "ihs":                                                     # the logarithm of the scale is searched
        g, back = np.linspace(-7, 7, 141), lambda q: np.exp(q) / s
    else:
        g, back = np.linspace(lo, hi, 141), lambda q: q
    f = lambda q: loglik(x, back(q), fam, m)
    v = np.array([f(q) for q in g])
    i = int(np.argmax(v))
    r = optimize.minimize_scalar(lambda q: -f(q), bounds=(g[max(i - 1, 0)], g[min(i + 1, len(g) - 1)]), method="bounded", options=dict(xatol=1e-9))
    q, top = (r.x, -r.fun) if -r.fun >= v[i] else (g[i], v[i])
    c = top - stats.chi2.ppf(.95, 1) / 2
    end = []
    for a, b in ((g[0], q), (q, g[-1])):
        e = a if a != q else b
        try:
            end.append(back(optimize.brentq(lambda z: f(z) - c, a, b)) if np.isfinite(f(e)) and f(e) < c else (0. if fam == "ihs" and e == g[0] else np.inf if fam == "ihs" else back(e)))
        except ValueError:
            end.append(back(e))
    T = [(a, 2 * (top - loglik(x, a, fam, m))) for a in ((1., .5, 0., -1.) if fam != "ihs" else (0.,))]
    return dict(par=float(back(q)), ll=top, lo=end[0], hi=end[1], tests=[(a, max(s_, 0.), float(stats.chi2.sf(max(s_, 0.), 1))) for a, s_ in T],
                edge=i in (0, len(g) - 1), grid=np.array([back(a) for a in g]), path=v - top)


def guerrero(x, per, lo=-1., hi=2.):
    """Guerrero (1993): the power that makes the spread of the seasons unrelated to their level."""
    if (x <= 0).any():
        raise ModelError("Guerrero's method needs positive values.")
    s = max(2, int(per))
    n = len(x) // s
    if n < 3:
        raise ModelError(f"Guerrero's method needs at least three blocks of {s} periods.")
    M = x[len(x) - n * s:].reshape(n, s)
    a, b = M.mean(1), M.std(1, ddof=1)

    def cv(q):
        r = b / a ** (1 - q)
        return r.std(ddof=1) / r.mean()
    g = np.linspace(lo, hi, 61)
    v = np.array([cv(q) for q in g])
    i = int(np.argmin(v))
    r = optimize.minimize_scalar(cv, bounds=(g[max(i - 1, 0)], g[min(i + 1, 60)]), method="bounded", options=dict(xatol=1e-9))
    return dict(par=float(r.x if r.fun <= v[i] else g[i]), cv=float(min(r.fun, v[i])), grid=g, path=v)


def _best(x, k, fam):
    a, b = _run(np.where(k["w"], x, np.nan))
    r = fitpar(x[a:b], fam, k["m"])
    k["say"] = ("θ" if fam == "ihs" else "λ") + f" = {r['par']:.4g}"
    return r["par"]


def _guer(x, k):
    a, b = _run(np.where(k["w"], x, np.nan))
    r = guerrero(x[a:b], k["per"])["par"]
    k["say"] = f"λ = {r:.4g}"
    return r


def _trend(x, k, q):
    t = np.arange(len(x)) / len(x)
    ok = np.isfinite(x) & k["w"]
    return x - np.polyval(np.polyfit(t[ok], x[ok], q), t)


def _filter(which):
    def f(x, k):
        from . import desc
        s = k["per"]
        lam = 6.25 if s == 1 else 1600 * (s / 4) ** 4                    # Ravn and Uhlig (2002)
        if which == "ham":
            h = 2 * max(s, 1)
            return _on(x, k, lambda z: desc.hamilton(z, h, max(s, 1) if s <= 12 else 4)[1], h + max(s, 4) + 8)
        return _on(x, k, lambda z: desc.hp(z, lam)[0 if which == "hpt" else 1])
    return f


def _season(x, k, stl):
    s = k["per"]
    if s < 2:
        raise ModelError("The data have no seasons: the number of periods in a year is one.")
    if stl:
        from . import desc
        return _on(x, k, lambda z: z - desc.stl_parts(z, s)[1], 2 * s + 1)
    y, j = x.copy(), k["t"] % s
    g = _in(x, k).mean()
    for a in range(s):
        z = x[(j == a) & k["w"]]
        z = z[np.isfinite(z)]
        y[j == a] = x[j == a] - (z.mean() if len(z) else np.nan) + g
    return y


def _rank(x, k, normal):
    z = np.sort(_in(x, k))
    r = np.where(np.isfinite(x), (np.searchsorted(z, x, "left") + np.searchsorted(z, x, "right") + 1) / 2, np.nan)
    r = np.clip(r, 1, len(z))
    return stats.norm.ppf((r - .375) / (len(z) + .25)) if normal else 100 * (r - .5) / len(z)


def _wins(x, k):
    a, b = np.quantile(_in(x, k), [k["q"] / 100, 1 - k["q"] / 100])
    k["say"] = f"limits {a:.4g} and {b:.4g}"
    return np.where(np.isfinite(x), np.clip(x, a, b), np.nan)


def _hampel(x, k):
    y = x.copy()
    h = max(3, k["l"])
    for i in np.flatnonzero(np.isfinite(x)):
        z = x[max(0, i - h):i + h + 1]
        z = z[np.isfinite(z)]
        m = np.median(z)
        s = 1.4826 * np.median(np.abs(z - m))
        if s > 0 and abs(x[i] - m) > 3 * s:
            y[i] = m
    k["say"] = f"{int((y != x)[np.isfinite(x)].sum())} values replaced"
    return y


def _cum(x):
    return np.where(np.isfinite(x), np.nancumsum(x), np.nan)


def _base(x, k):
    b = x[k["b"]] if k["b"] is not None and 0 <= k["b"] < len(x) else np.nan
    if not np.isfinite(b) or b == 0:
        raise ModelError("The series has no value different from zero in the base period.")
    return 100 * x / b


def _dd(x):
    y = np.where(np.isfinite(x), np.fmax.accumulate(np.where(np.isfinite(x), x, -np.inf)), np.nan)
    return 100 * (x / y - 1)


def _safe(a, b):
    return np.where(b == 0, np.nan, a / np.where(b == 0, 1, b))


E = np.exp
U = lambda x, k: x / k["u"]
# =============================================================== the catalogue
# key: group, label, name of the new variable, parameters, values that it accepts, function, formula, way back, how to read a coefficient
def _sc(a, b, na, nb):
    """(x - centre)/scale with the values of the periods in use; the remark keeps both numbers, so the way back is exact."""
    C = {"mean": np.mean, "median": np.median, "min": np.min, "mid": lambda z: (z.min() + z.max()) / 2}
    iqr = lambda z: np.subtract(*np.percentile(z, [75, 25]))
    S = {"sd": lambda z: z.std(ddof=1), "sdn": np.std, "sd2": lambda z: 2 * z.std(ddof=1), "iqr": iqr, "iqrn": lambda z: iqr(z) / stats_iqr, "mad": lambda z: 1.482602218505602 * np.median(np.abs(z - np.median(z))),
         "range": np.ptp, "half": lambda z: np.ptp(z) / 2, "maxabs": lambda z: np.abs(z).max(), "l2": lambda z: np.sqrt((z ** 2).sum()), "l1": lambda z: np.abs(z).sum(), "dec": _ten}

    def f(x, k):
        z = _in(x, k)
        c, d = C[a](z) if a else 0., float(S[b](z)) if b else 1.
        if not d > 1e-13 * np.abs(z).max():
            raise ModelError(f"The scale ({nb}) is zero, because " + ("at least half of the values are equal. Use the z-score instead." if b in ("iqr", "iqrn", "mad") else "the series does not vary." if a else "every value is zero."))
        k["say"] = ", ".join(([f"{na} = {c:.6g}"] if a else []) + ([f"{nb} = {d:.6g}"] if b else []))
        return (x - c) / d
    return f


stats_iqr = 1.3489795003921634                              # interquartile range of the standard normal distribution


def _ten(z):
    m = np.abs(z).max()
    return 10. ** np.ceil(np.log10(m) - 1e-12) if m > 0 else 0.


def _rq(x, k):
    z = _in(x, k)
    a, m, b = np.percentile(z, [k["q"], 50, 100 - k["q"]])
    if not b > a:
        raise ModelError("The scale is zero: these two quantiles are equal. Choose a smaller share.")
    k["say"] = f"median = {m:.6g}, range of the quantiles = {b - a:.6g}"
    return (x - m) / (b - a)


def _safe(a, b):
    return np.where(b > 1e-13 * np.maximum(np.abs(a), 1e-300), a / np.where(b > 0, b, 1), np.nan)


def _mz(a):
    return _safe(a[:, -1] - a.mean(1), a.std(1, ddof=1))


def _mrs(a):
    q = np.percentile(a, [25, 50, 75], axis=1)
    return _safe(a[:, -1] - q[1], q[2] - q[0])


def _mmm(a):
    return _safe(a[:, -1] - a.min(1), np.ptp(a, 1))


def _expz(x, k):
    z = pd.Series(x).expanding(max(int(k["l"]), 3))
    d = z.std().to_numpy()
    return np.where(np.isfinite(x), _safe(x - z.mean().to_numpy(), d), np.nan)


def _sz(x, k):
    if k["per"] < 2:
        raise ModelError("The data have no season.")
    y, s = np.full(len(x), np.nan), k["t"] % k["per"]
    for i in range(k["per"]):
        z = x[(s == i) & k["w"] & np.isfinite(x)]
        if len(z) < 3 or z.std() == 0:
            raise ModelError("Every season needs at least three periods with different values.")
        y[s == i] = (x[s == i] - z.mean()) / z.std(ddof=1)
    return y


G = ["Logarithms", "Hyperbolic and trigonometric", "Shares, rates and correlations", "Powers and Box-Cox", "Changes and growth", "Lags, sums and moving values", "Scale, index and ranks", "Two series", "Trend, season and outliers", "Normalization and standardization"]
ORDER = [0, 4, 9, 1, 2, 3, 5, 6, 7, 8]                  # order in the menus
LNR = "Regressor: 1% more of x changes y by β/100. Dependent: one unit more of x changes y by about 100β%. Both: β is an elasticity."
OPS = {
    "ln": (0, "Natural logarithm", "ln_{v}", "", "pos", lambda x, k: np.log(x), "ln x", "exp(z)", LNR),
    "ln100": (0, "Natural logarithm × 100", "ln100_{v}", "", "pos", lambda x, k: 100 * np.log(x), "100 ln x", "exp(z/100)", "Differences read directly as per cent, for small changes."),
    "log10": (0, "Decimal logarithm", "log10_{v}", "", "pos", lambda x, k: np.log10(x), "log₁₀ x", "10^z", "One unit means ten times more. The elasticity between two decimal logarithms equals that of natural logarithms."),
    "log2": (0, "Logarithm to base 2", "log2_{v}", "", "pos", lambda x, k: np.log2(x), "log₂ x", "2^z", "One unit means that x doubles."),
    "log1p": (0, "ln(1 + x), when there are zeros", "ln1p_{v}", "", "gm1", lambda x, k: np.log1p(x), "ln(1 + x)", "exp(z) − 1", "Close to a logarithm only when x is much larger than one. The result depends on the unit of x."),
    "lnc": (0, "ln(x + c), with a constant that you choose", "ln{c:+g}_{v}", "c", "plusc", lambda x, k: np.log(x + k["c"]), "ln(x + c)", "exp(z) − c", "The elasticity is β·x/(x + c). Report the constant: the estimates depend on it."),
    "slog": (0, "Signed logarithm, also for negative values", "slog_{v}", "", "", lambda x, k: np.sign(x) * np.log1p(np.abs(x)), "sign(x)·ln(1 + |x|)", "sign(z)·(exp|z| − 1)", "Like ln(1 + x) on each side of zero."),
    "asinh": (1, "Inverse hyperbolic sine", "asinh{th}_{v}", "th", "", lambda x, k: ihs(x, k["th"]), "asinh(θx)/θ = ln(θx + √(θ²x² + 1))/θ", "sinh(θz)/θ", "Read like a logarithm when |θx| is above about 10. In general the elasticity of y to x is β·√(y² + 1)/y · x/√(x² + 1) for θ = 1 (Bellemare and Wichman 2020)."),
    "asinhml": (1, "Inverse hyperbolic sine, scale θ estimated", "asinhml_{v}", "m", "", lambda x, k: ihs(x, _best(x, k, "ihs")), "asinh(θx)/θ, θ by maximum likelihood", "sinh(θz)/θ", "Linear near zero, logarithmic far from it. θ says where the bend lies."),
    "asin": (1, "Arcsine", "asin_{v}", "", "corr", lambda x, k: np.arcsin(x), "arcsin x", "sin z", "For values between −1 and 1. The effect on x is β·√(1 − x²)."),
    "sinh": (1, "Hyperbolic sine", "sinh_{v}", "", "", lambda x, k: np.sinh(x), "sinh x", "asinh z", "Undoes the inverse hyperbolic sine."),
    "tanh": (1, "Hyperbolic tangent, squeezes between −1 and 1", "tanh_{v}", "", "", lambda x, k: np.tanh((x - _in(x, k).mean()) / _in(x, k).std(ddof=1)), "tanh((x − mean)/s.d.)", "mean + s.d.·atanh z", "Large values count little: it limits the influence of extreme periods."),
    "asqrt": (2, "Arcsine of the square root (proportions)", "asinsqrt_{v}", "u", "share", lambda x, k: np.arcsin(np.sqrt(U(x, k))), "arcsin √p", "sin²(z)", "Steadies the variance of proportions. The effect on p is β·2√(p(1 − p)). The logit is easier to read (Warton and Hui 2011)."),
    "logit": (2, "Logit", "logit_{v}", "u", "open", lambda x, k: special.logit(U(x, k)), "ln(p/(1 − p))", "1/(1 + exp(−z))", "exp(β) multiplies the odds. The effect on p is β·p(1 − p). Forecasts stay between 0 and 1."),
    "probit": (2, "Probit", "probit_{v}", "u", "open", lambda x, k: special.ndtri(U(x, k)), "Φ⁻¹(p)", "Φ(z)", "The effect on p is β times the normal density at z."),
    "cloglog": (2, "Complementary log-log", "cloglog_{v}", "u", "open", lambda x, k: np.log(-np.log1p(-U(x, k))), "ln(−ln(1 − p))", "1 − exp(−exp z)", "For rare events; it is not symmetric."),
    "fisher": (2, "Fisher z (correlations)", "fisherz_{v}", "", "ocorr", lambda x, k: np.arctanh(x), "½ ln((1 + r)/(1 − r)) = atanh r", "tanh z", "For correlations between −1 and 1. The effect on r is β·(1 − r²)."),
    "sqrt": (3, "Square root", "sqrt_{v}", "", "nonneg", lambda x, k: np.sqrt(x), "√x", "z²", "Milder than a logarithm and accepts zeros. Used for counts."),
    "cbrt": (3, "Cube root, also for negative values", "cbrt_{v}", "", "", lambda x, k: np.cbrt(x), "∛x", "z³", "Accepts zeros and negative values."),
    "sq": (3, "Square", "sq_{v}", "", "", lambda x, k: x ** 2, "x²", "", "With x in the same model: turning point at −β₁/(2β₂)."),
    "cu": (3, "Cube", "cu_{v}", "", "", lambda x, k: x ** 3, "x³", "∛z", "Used with x and x² for N shapes."),
    "inv": (3, "Reciprocal", "inv_{v}", "", "nonzero", lambda x, k: 1 / x, "1/x", "1/z", "The sign of the effect turns round. The effect of x fades as x grows."),
    "pow": (3, "Power that you type", "pow{c:g}_{v}", "c", "pos", lambda x, k: x ** k["c"], "x^c", "z^(1/c)", "The elasticity of the new variable to x is c."),
    "abs": (3, "Absolute value", "abs_{v}", "", "", lambda x, k: np.abs(x), "|x|", "", "Size without sign, for example a simple measure of volatility."),
    "exp": (3, "Exponential, undoes a logarithm", "exp_{v}", "", "", lambda x, k: E(x), "exp x", "ln z", "Turns logarithms back into the original unit."),
    "bc": (3, "Box-Cox with a λ that you type", "bc{c:g}_{v}", "c", "pos", lambda x, k: bc(x, k["c"]), "(x^λ − 1)/λ, and ln x for λ = 0", "(λz + 1)^(1/λ)", "λ = 1 keeps the level, 0.5 is a square root, 0 a logarithm, −1 a reciprocal."),
    "bcml": (3, "Box-Cox, λ by maximum likelihood", "bcml_{v}", "m", "pos", lambda x, k: bc(x, _best(x, k, "bc")), "(x^λ − 1)/λ", "(λz + 1)^(1/λ)", "The elasticity of y to x is β·x^λ/y when only x is transformed. When the interval of λ holds 0 or 1, use the logarithm or the level: they are easier to read."),
    "bcg": (3, "Box-Cox, λ by Guerrero's method", "bcg_{v}", "", "pos", lambda x, k: bc(x, _guer(x, k)), "(x^λ − 1)/λ", "(λz + 1)^(1/λ)", "λ is the value for which the spread of each year does not follow its level."),
    "yjml": (3, "Yeo-Johnson, λ by maximum likelihood", "yj_{v}", "m", "", lambda x, k: yj(x, _best(x, k, "yj")), "((1 + x)^λ − 1)/λ, reflected for x < 0", "inverse of each branch", "A Box-Cox transformation that accepts zeros and negative values. λ = 1 keeps the level."),
    "d": (4, "First difference", "d_{v}", "", "", lambda x, k: x - lag(x), "xₜ − xₜ₋₁", "starting value plus the sum of z", "Effects of a change on a change, in the units of the series."),
    "dl": (4, "Difference over l periods (seasonal difference)", "d{l}_{v}", "l", "", lambda x, k: x - lag(x, k["l"]), "xₜ − xₜ₋ₗ", "xₜ₋ₗ + z", "Change over a year when l is the number of periods in a year."),
    "d2": (4, "Second difference", "d2_{v}", "", "", lambda x, k: x - 2 * lag(x) + lag(x, 2), "Δ²xₜ", "two sums", "Change of the change, for series of order two."),
    "ddl": (4, "First and seasonal difference together", "dd{l}_{v}", "l", "", lambda x, k: (x - lag(x)) - lag(x - lag(x), k["l"]), "(1 − L)(1 − Lˡ)xₜ", "xₜ₋₁ + xₜ₋ₗ − xₜ₋ₗ₋₁ + z", "Removes a trend and a season that both wander."),
    "fd": (4, "Fractional difference", "fd{c:g}_{v}", "c", "", lambda x, k: _on(x, k, lambda z: frac(z, k["c"])), "(1 − L)^d xₜ", "fractional difference of order −d", "Between the level (d = 0) and the first difference (d = 1), for long memory. The first periods use a short past."),
    "dln": (4, "Growth rate: 100 × change in logs", "dln_{v}", "", "pos", lambda x, k: 100 * (np.log(x) - lag(np.log(x))), "100 (ln xₜ − ln xₜ₋₁)", "exp of the sum of z/100", "Per cent per period, continuously compounded; adds up over time. For prices of assets: the log return."),
    "dlnl": (4, "Log growth over l periods, × 100", "dln{l}_{v}", "l", "pos", lambda x, k: 100 * (np.log(x) - lag(np.log(x), k["l"])), "100 (ln xₜ − ln xₜ₋ₗ)", "xₜ₋ₗ·exp(z/100)", "Growth over a year when l is the number of periods in a year."),
    "pct": (4, "Percentage change", "pct_{v}", "", "", lambda x, k: 100 * _safe(x - lag(x), np.abs(lag(x))), "100 (xₜ − xₜ₋₁)/|xₜ₋₁|", "xₜ₋₁(1 + z/100)", "Per cent per period. A rise and a fall of the same size do not cancel."),
    "yoy": (4, "Percentage change over l periods", "g{l}_{v}", "l", "", lambda x, k: 100 * _safe(x - lag(x, k["l"]), np.abs(lag(x, k["l"]))), "100 (xₜ − xₜ₋ₗ)/|xₜ₋ₗ|", "xₜ₋ₗ(1 + z/100)", "Year-on-year growth when l is the number of periods in a year. Overlapping periods create autocorrelation."),
    "ann": (4, "Growth at an annual rate, compounded", "ann_{v}", "", "pos", lambda x, k: 100 * ((x / lag(x)) ** k["per"] - 1), "100 ((xₜ/xₜ₋₁)^s − 1)", "xₜ₋₁(1 + z/100)^(1/s)", "What the growth of one period would be after a whole year. s: periods in a year."),
    "annln": (4, "Growth at an annual rate, logs", "annln_{v}", "", "pos", lambda x, k: 100 * k["per"] * (np.log(x) - lag(np.log(x))), "100·s·(ln xₜ − ln xₜ₋₁)", "exp of the sum of z/(100s)", "Usual form of inflation in quarterly models: 400 × change in logs."),
    "spc": (4, "Symmetric percentage change", "spc_{v}", "", "nonneg", lambda x, k: 200 * _safe(x - lag(x), x + lag(x)), "200 (xₜ − xₜ₋₁)/(xₜ + xₜ₋₁)", "xₜ₋₁(200 + z)/(200 − z)", "Between −200 and 200. A rise and the fall that undoes it have the same size. Accepts zeros."),
    "dasinh": (4, "Change of the inverse hyperbolic sine, × 100", "dasinh_{v}", "", "", lambda x, k: 100 * (np.arcsinh(x) - lag(np.arcsinh(x))), "100 (asinh xₜ − asinh xₜ₋₁)", "sinh of the sum of z/100", "Close to a growth rate for large |x|, and defined at zero and below."),
    "lag": (5, "Lag", "L{l}_{v}", "l", "", lambda x, k: lag(x, k["l"]), "xₜ₋ₗ", "", "Effect after l periods."),
    "lead": (5, "Lead", "F{l}_{v}", "l", "", lambda x, k: lag(x, -k["l"]), "xₜ₊ₗ", "", "For leads and lags estimators and tests of anticipation."),
    "cum": (5, "Cumulative sum", "cum_{v}", "", "", lambda x, k: _cum(x), "x₁ + … + xₜ", "first difference", "Turns flows into a stock."),
    "chain": (5, "Index built from growth rates in %", "chain_{v}", "", "", lambda x, k: np.where(np.isfinite(x), 100 * np.cumprod(1 + np.nan_to_num(x) / 100), np.nan), "100 ∏(1 + xₛ/100)", "percentage change", "Turns percentage growth back into a level."),
    "cumpos": (5, "Accumulated rises", "pos_{v}", "", "", lambda x, k: np.where(np.isfinite(x), np.nancumsum(np.maximum(x - lag(x), 0)), np.nan), "Σ max(Δxₛ, 0)", "", "Partial sum of the rises, as in the nonlinear ARDL model."),
    "cumneg": (5, "Accumulated falls", "neg_{v}", "", "", lambda x, k: np.where(np.isfinite(x), np.nancumsum(np.minimum(x - lag(x), 0)), np.nan), "Σ min(Δxₛ, 0)", "", "Partial sum of the falls. The change of x is the sum of both."),
    "msum": (5, "Sum of the last l periods", "sum{l}_{v}", "l", "", lambda x, k: _roll(x, k["l"], lambda a: a.sum(1)), "xₜ + … + xₜ₋ₗ₊₁", "", "Annual total of a monthly or quarterly flow."),
    "ma": (5, "Moving average of the last l periods", "ma{l}_{v}", "l", "", lambda x, k: _roll(x, k["l"], lambda a: a.mean(1)), "mean of xₜ, …, xₜ₋ₗ₊₁", "", "Smooths the series and creates autocorrelation. It uses the past only."),
    "cma": (5, "Centred moving average", "cma{l}_{v}", "l", "", lambda x, k: _roll(x, k["l"], lambda a: a.mean(1), True) if k["l"] % 2 else _roll(x, k["l"] + 1, lambda a: (a[:, 1:-1].sum(1) + (a[:, 0] + a[:, -1]) / 2) / k["l"], True), "mean around t; the ends count half when l is even", "", "Shows the trend. It uses future periods: do not use it to forecast."),
    "ewm": (5, "Exponential smoothing", "ewm{c:g}_{v}", "c", "", lambda x, k: _on(x, k, lambda z: _ewm(z, k["c"])), "sₜ = αxₜ + (1 − α)sₜ₋₁", "(sₜ − (1 − α)sₜ₋₁)/α", "α close to one follows the series, close to zero smooths strongly."),
    "rsd": (5, "Moving standard deviation (volatility)", "sd{l}_{v}", "l", "", lambda x, k: _roll(x, max(k["l"], 2), lambda a: a.std(1, ddof=1)), "s.d. of xₜ, …, xₜ₋ₗ₊₁", "", "A simple measure of volatility. Apply it to returns or changes, not to levels."),
    "dd": (5, "Fall from the last peak, %", "dd_{v}", "", "pos", lambda x, k: _dd(x), "100 (xₜ/maxₛ≤ₜ xₛ − 1)", "", "Zero at a new peak and negative below it."),
    "index": (6, "Index, base period = 100", "ix_{v}", "b", "", _base, "100 xₜ/x_base", "z·x_base/100", "Only the unit changes. It makes several series comparable on one figure."),
    "pdm": (6, "Deviation from the mean, %", "pdm_{v}", "", "", lambda x, k: 100 * (x / _in(x, k).mean() - 1), "100 (x/mean − 1)", "mean·(1 + z/100)", "Per cent of the mean of the periods in use."),
    "mul": (6, "Multiply by a constant", "x{c:g}_{v}", "c", "", lambda x, k: k["c"] * x, "c·x", "z/c", "Changes the unit, for example millions into billions."),
    "rank": (6, "Percentile rank", "rank_{v}", "", "", lambda x, k: _rank(x, k, False), "100 (rank − ½)/n", "", "Position of each period among all of them, 0 to 100."),
    "nscore": (6, "Normal scores of the ranks", "ns_{v}", "", "", lambda x, k: _rank(x, k, True), "Φ⁻¹((rank − ⅜)/(n + ¼))", "", "Normal by construction; keeps only the order of the values."),
    "ratio": (7, "100 × x ÷ second series (share, or real value)", "{v}_per_{o}", "o", "", lambda x, k: 100 * _safe(x, k["o"]), "100 x/w", "z·w/100", "Share in % of the second series, or value at constant prices when that is a price index of base 100."),
    "quot": (7, "x ÷ second series", "{v}_over_{o}", "o", "", lambda x, k: _safe(x, k["o"]), "x/w", "z·w", "Per head, per worker, relative price."),
    "lnq": (7, "Logarithm of the ratio", "ln_{v}_over_{o}", "o", "posboth", lambda x, k: np.log(x) - np.log(k["o"]), "ln x − ln w", "w·exp z", "Symmetric: exchanging the two series only changes the sign."),
    "spread": (7, "x − second series (spread)", "{v}_minus_{o}", "o", "", lambda x, k: x - k["o"], "x − w", "z + w", "Interest spread, real interest rate, balance."),
    "plus": (7, "x + second series", "{v}_plus_{o}", "o", "", lambda x, k: x + k["o"], "x + w", "z − w", "Total of two parts."),
    "prod": (7, "x × second series (interaction)", "{v}_x_{o}", "o", "", lambda x, k: x * k["o"], "x·w", "z/w", "The effect of x then depends on w: β₁ + β₃w."),
    "det": (8, "Remove a linear trend", "dt_{v}", "", "", lambda x, k: _trend(x, k, 1), "x − a − bt", "add the trend", "Right for a series that is stationary around a trend, wrong for a unit root."),
    "det2": (8, "Remove a quadratic trend", "dt2_{v}", "", "", lambda x, k: _trend(x, k, 2), "x − a − bt − ct²", "add the trend", "As above, with a trend that bends."),
    "hpc": (8, "Cycle, Hodrick-Prescott", "hpc_{v}", "", "", _filter("hpc"), "x − trend, λ = 1600(s/4)⁴", "add the trend", "Deviation from a smooth trend. It uses future periods and can create cycles."),
    "hpt": (8, "Trend, Hodrick-Prescott", "hpt_{v}", "", "", _filter("hpt"), "smooth trend, λ = 1600(s/4)⁴", "", "The smooth part of the series."),
    "ham": (8, "Cycle, Hamilton's regression", "ham_{v}", "", "", _filter("ham"), "residual of xₜ₊ₕ on xₜ, xₜ₋₁, … (h: two years)", "", "What could not be foreseen two years earlier. The first periods are lost."),
    "sdm": (8, "Remove the mean of each season", "sdm_{v}", "", "", lambda x, k: _season(x, k, False), "x − mean of the season + mean", "", "For a season that does not change over time."),
    "sa": (8, "Seasonally adjust (STL)", "sa_{v}", "", "", lambda x, k: _season(x, k, True), "x − seasonal part of STL", "", "For a season that changes slowly. Take logarithms first when the season grows with the level."),
    "wins": (8, "Limit extreme values (winsorise)", "w{q:g}_{v}", "q", "", _wins, "values beyond the quantiles q and 1 − q take the value of the quantile", "", "Reduces the weight of extreme periods. Report the limits and the results without it."),
    "hampel": (8, "Replace isolated outliers by the local median", "hampel{l}_{v}", "l", "", _hampel, "median of l periods on each side when |x − median| > 3·1.4826·MAD", "", "Changes only isolated points. See also the page on outliers."),
    "std": (9, "Standardization: z-score", "z_{v}", "", "", _sc("mean", "sd", "mean", "s.d."), "(x − mean)/s.d., s.d. with n − 1", "mean + s.d.·z", "Mean 0, variance 1. Effects in standard deviations: the sizes of different regressors can be compared."),
    "stdp": (9, "Standardization: z-score, s.d. with n", "zp_{v}", "", "", _sc("mean", "sdn", "mean", "s.d."), "(x − mean)/s.d., s.d. with n", "mean + s.d.·z", "The version of machine-learning software (StandardScaler). Almost equal to the usual z-score in long samples."),
    "std2": (9, "Standardization: two standard deviations", "z2_{v}", "", "", _sc("mean", "sd2", "mean", "2 s.d."), "(x − mean)/(2·s.d.)", "mean + 2·s.d.·z", "Coefficients become comparable with those of dummy variables (Gelman 2008)."),
    "sdo": (9, "Divide by the standard deviation", "s_{v}", "", "", _sc(None, "sd", "", "s.d."), "x/s.d.", "s.d.·z", "Variance 1, and the zero stays where it was."),
    "rs": (9, "Robust standardization: median and interquartile range", "rs_{v}", "", "", _sc("median", "iqr", "median", "IQR"), "(x − median)/(Q₃ − Q₁)", "median + (Q₃ − Q₁)·z", "Outliers change neither the centre nor the scale (RobustScaler). One unit is the width of the middle half of the values."),
    "rsn": (9, "Robust standardization: IQR in units of a standard deviation", "rsn_{v}", "", "", _sc("median", "iqrn", "median", "IQR/1.349"), "(x − median)/((Q₃ − Q₁)/1.349)", "median + (Q₃ − Q₁)/1.349·z", "As above; for normal data one unit equals a standard deviation."),
    "rz": (9, "Robust standardization: median and MAD", "rz_{v}", "", "", _sc("median", "mad", "median", "1.4826·MAD"), "(x − median)/(1.4826·MAD)", "median + 1.4826·MAD·z", "The most resistant one: it bears up to half of the values being outliers. Values beyond ±3.5 are usually taken as outliers."),
    "rq": (9, "Robust standardization: quantile range that you choose", "rq{q:g}_{v}", "q", "", _rq, "(x − median)/(Q(1 − q) − Q(q))", "median + (Q(1 − q) − Q(q))·z", "The scale leaves out the share q of the values at each end."),
    "mm": (9, "Normalization: between 0 and 1", "mm_{v}", "", "", _sc("min", "range", "min", "range"), "(x − min)/(max − min)", "min + z·(max − min)", "Effect of moving from the smallest to the largest value. A single outlier sets the scale."),
    "mm1": (9, "Normalization: between −1 and 1", "mm1_{v}", "", "", _sc("mid", "half", "middle", "half range"), "2(x − min)/(max − min) − 1", "min + (z + 1)(max − min)/2", "As above, centred at the middle of the range."),
    "mmc": (9, "Normalization: between 0 and a number that you choose", "mm{c:g}_{v}", "c", "", lambda x, k: k["c"] * _sc("min", "range", "min", "range")(x, k), "c(x − min)/(max − min)", "min + z(max − min)/c", "For example 0 to 100, as in many published indexes."),
    "mmr": (9, "Normalization, reversed: 1 for the smallest value", "mmr_{v}", "", "", lambda x, k: 1 - _sc("min", "range", "min", "range")(x, k), "(max − x)/(max − min)", "max − z(max − min)", "For composite indexes, when a low value is the good one."),
    "mnn": (9, "Normalization: mean and range", "mn_{v}", "", "", _sc("mean", "range", "mean", "range"), "(x − mean)/(max − min)", "mean + z·(max − min)", "Mean 0, and all values lie between −1 and 1."),
    "mabs": (9, "Normalization: largest absolute value", "ma_{v}", "", "", _sc(None, "maxabs", "", "max |x|"), "x/max|x|", "z·max|x|", "Between −1 and 1; signs and zeros stay (MaxAbsScaler)."),
    "deci": (9, "Normalization: decimal scaling", "dec_{v}", "", "", _sc(None, "dec", "", "power of ten"), "x/10ʲ, the smallest j with |z| ≤ 1", "10ʲ·z", "Only the decimal point moves."),
    "l2": (9, "Normalization: unit length", "l2_{v}", "", "", _sc(None, "l2", "", "length"), "x/√Σx²", "z·√Σx²", "The squares sum to one."),
    "l1": (9, "Normalization: share of the sum of absolute values", "l1_{v}", "", "", _sc(None, "l1", "", "sum"), "x/Σ|x|", "z·Σ|x|", "The share of each period in the total."),
    "sig": (9, "Normalization: logistic curve of the z-score", "sig_{v}", "", "", lambda x, k: 1 / (1 + np.exp(-_sc("mean", "sd", "mean", "s.d.")(x, k))), "1/(1 + exp(−(x − mean)/s.d.))", "mean + s.d.·ln(z/(1 − z))", "Between 0 and 1 without the ends; outliers are drawn in."),
    "dm": (9, "Centring: subtract the mean", "dm_{v}", "", "", _sc("mean", None, "mean", ""), "x − mean", "z + mean", "Useful before products of regressors: the coefficients then hold at the mean."),
    "dmed": (9, "Centring: subtract the median", "dmed_{v}", "", "", _sc("median", None, "median", ""), "x − median", "z + median", "As above, for series with outliers."),
    "rollz": (9, "Moving standardization: last l periods", "z{l}_{v}", "l", "", lambda x, k: _roll(x, max(k["l"], 3), _mz), "(xₜ − moving mean)/moving s.d.", "", "It uses the past and the present only, so it suits forecasts and models that change over time. The first l − 1 periods are lost."),
    "rollrs": (9, "Moving robust standardization: last l periods", "rs{l}_{v}", "l", "", lambda x, k: _roll(x, max(k["l"], 5), _mrs), "(xₜ − moving median)/moving IQR", "", "As above, and outliers do not change the scale."),
    "rollmm": (9, "Moving normalization between 0 and 1: last l periods", "mm{l}p_{v}", "l", "", lambda x, k: _roll(x, max(k["l"], 3), _mmm), "(xₜ − moving min)/(moving max − moving min)", "", "Place of the present value in its recent range, as in the stochastic oscillator."),
    "expz": (9, "Recursive standardization: every period so far", "zr{l}_{v}", "l", "", _expz, "(xₜ − mean of x₁, …, xₜ)/s.d. of x₁, …, xₜ", "", "No information from the future enters: use it before out-of-sample forecasts. It starts after l periods."),
    "sz": (9, "Standardization within each season", "sz_{v}", "", "", _sz, "(x − mean of the season)/s.d. of the season", "", "Removes a fixed season from the mean and from the variance."),
}
OPS["res"] = (99, "Result of a page", "{v}", "", "", lambda x, k: x, "Computed by a model", "", "")      # not in the menus
DOM = {"pos": (lambda x, k: x > 0, "must be positive"), "nonneg": (lambda x, k: x >= 0, "must not be negative"), "nonzero": (lambda x, k: x != 0, "must not be zero"), "gm1": (lambda x, k: x > -1, "must be above −1"),
       "plusc": (lambda x, k: x + k["c"] > 0, "must be positive after the constant is added"), "corr": (lambda x, k: np.abs(x) <= 1, "must lie between −1 and 1"), "ocorr": (lambda x, k: np.abs(x) < 1, "must lie between −1 and 1, without the ends"),
       "share": (lambda x, k: (x >= 0) & (x <= k["u"]), "must lie between 0 and 1, or 0 and 100 when the data are in per cent"), "open": (lambda x, k: (x > 0) & (x < k["u"]), "must lie between 0 and 1, or 0 and 100 when the data are in per cent, without the ends"),
       "posboth": (lambda x, k: (x > 0) & (k["o"] > 0), "must be positive in both series")}
LEVEL = ["lev", "ln", "log1p", "slog", "asinh", "asinhml", "sqrt", "cbrt", "bcml", "bcg", "yjml", "inv", "nscore", "std", "rs", "rz", "mm", "mm1"]          # forms of the level that need no choice
CHANGE = ["d", "dln", "pct", "spc", "dasinh", "d2", "dl", "yoy", "ann", "ddl"]


def _ewm(z, a):
    if not 0 < a <= 1:
        raise ModelError("The weight of exponential smoothing must lie between 0 and 1.")
    s = z.copy()
    for i in range(1, len(z)):
        s[i] = a * z[i] + (1 - a) * s[i - 1]
    return s


def allowed(x, op, u=1., c=0., o=None):
    """How many observed values the transformation cannot take."""
    if op == "lev" or not OPS[op][4]:
        return 0
    ok = np.isfinite(x)
    with np.errstate(all="ignore"):
        return int((ok & ~DOM[OPS[op][4]][0](x, dict(u=u, c=c, o=o if o is not None else np.ones(len(x))))).sum())


def name(op, v, k):
    th = k.get("th", 1)
    return OPS[op][2].format(v=v, l=k.get("l", 1), c=k.get("c", 0), q=k.get("q", 0), o=k.get("on", ""), th="" if th == 1 else f"{th:g}").replace("-", "m").replace("+", "p") if not k.get("name") else k["name"]


def apply(op, x, t=None, per=1, w=None, **prm):
    """New series and a remark. t: positions of the periods on the calendar; w: periods in use; prm: l, c, th, q, u, m, b, o."""
    x = np.asarray(x, float)
    k = dict(l=1, c=0., th=1., q=1., u=1., m="rw", b=None, o=None) | prm
    k |= dict(t=np.arange(len(x)) if t is None else np.asarray(t), per=max(int(per), 1), w=np.ones(len(x), bool) if w is None else w, say="")
    if op == "lev":
        return x.copy(), ""
    dom, f = OPS[op][4], OPS[op][5]
    bad = 0
    if dom:
        ok = np.isfinite(x)
        with np.errstate(all="ignore"):
            no = ok & ~DOM[dom][0](x, k)
        bad = int(no.sum())
        if bad == ok.sum():
            raise ModelError(f"No value can be transformed: the series {DOM[dom][1]}.")
        if bad and ("m" in OPS[op][3] or op == "bcg"):
            raise ModelError(f"{bad} values cannot be transformed: the series {DOM[dom][1]}.")
        x = np.where(no, np.nan, x)
    with np.errstate(all="ignore"):
        y = np.asarray(f(x, k), float)
    y = np.where(np.isfinite(y), y, np.nan)
    if not np.isfinite(y).any():
        raise ModelError("The new series would be empty.")
    say = [k["say"]] if k["say"] else []
    if bad:
        say.append(f"{bad} value{'s' if bad > 1 else ''} became missing: the series {DOM[dom][1]}")
    return y, "; ".join(say)


# ===================================================== spread against the level
def spread(x, y, per, change):
    """Blocks of periods: mean of the original series and standard deviation of the changes of the transformed one. Spearman correlation and its p-value."""
    z = y if change else y - lag(y)
    n = int(np.isfinite(z).sum())
    s = per if per >= 4 and n >= 6 * per else max(4, n // 15)
    a = np.arange(len(x)) // s
    M = [(x[a == i].mean(), z[a == i].std(ddof=1)) for i in range(a[-1] + 1) if np.isfinite(z[a == i]).sum() == s and np.isfinite(x[a == i]).all()]
    if len(M) < 5:
        return None
    M = np.array(M)
    r = stats.spearmanr(M[:, 0], M[:, 1])
    return dict(level=M[:, 0], sd=M[:, 1], rho=float(r[0]), p=float(r[1]), s=s, ratio=float(M[:, 1].max() / M[:, 1].min()) if M[:, 1].min() > 0 else np.inf)
