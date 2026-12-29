"""Theta models, the Card family, and the methods that did best in the forecasting competitions M1 to M6.

Developed by Dr Merwan Roudane (merwanroudane920@gmail.com, https://github.com/merwanroudane).
"""
import numpy as np
import pandas as pd
from numba import njit
from scipy import optimize, stats
from .base import ModelError
from .fc import B, F, Fc, I, L, METHODS, S, classical, method, seastest
from .smooth import Ets, _sd, _tab, etsall

FNS = "Fiorucci, Pellegrini, Louzada, Petropoulos and Koehler (2016)"


# ==================================================================== theta as a state space model
@njit(cache=True)
def _theta(y, a, th, l0, dyn, H):
    n = len(y)
    f = np.empty(n)
    k = np.arange(1., n + 1)
    m = y.mean()
    Bs = ((k - k.mean()) * (y - m)).sum() / ((k - k.mean()) ** 2).sum()
    As = m - Bs * (n + 1) / 2
    A, Bt = (y[0], 0.) if dyn else (As, Bs)
    l, my = l0, 0.
    w = 1 - 1 / th
    out = np.empty(H)
    q = 1.                                                   # (1 - a)^(t - 1)
    for i in range(n + H):
        t = i + 1
        q1 = q * (1 - a)
        mu = l + w * (q * A + (1 - q1) / a * Bt) if not (dyn and i == 0) else y[0]
        if i < n:
            f[i] = mu
            v = y[i]
        else:
            out[i - n] = mu
            v = mu
        l = a * v + (1 - a) * l
        if dyn:
            if t > 1:
                Bt = ((t - 2) * Bt + 6 / t * (v - my)) / (t + 1)
            my = ((t - 1) * my + v) / t
            A = my - (t + 1) / 2 * Bt
        q = q1
    return f, out, A, Bt, l


def thetafit(y, H, th=None, dyn=False, crit="mse", skip=3):
    s = np.std(y) + 1e-12

    def par(v):
        return .001 + .998 / (1 + np.exp(-v[0])), (th if th else 1 + np.exp(min(v[2], 7))), y[0] / 2 + s * v[1] if dyn else y[0] + s * v[1]

    def obj(v):
        f = _theta(y, *par(v), dyn, 0)[0]
        e = (y - f)[skip if dyn else 0:]
        r = np.mean(e ** 2) if crit == "mse" else np.mean(np.abs(e))
        return r if np.isfinite(r) else 1e300
    best = None
    for a0 in (-1., 1.):
        r = optimize.minimize(obj, np.r_[a0, 0, [] if th else 0.], method="Nelder-Mead", options=dict(maxiter=600, xatol=1e-4, fatol=1e-9 * max(s * s, 1e-12)))
        if best is None or r.fun < best.fun:
            best = r
    a, t, l0 = par(best.x)
    f, out, A, B_, l = _theta(y, a, t, l0, dyn, H)
    return f, out, a, t, l0, A, B_, l


def unseason(y, s, how="auto"):
    if s < 2 or len(y) < 2 * s + 2 or how == "none" or (how == "auto" and not seastest(y, s)):
        return y, None, "none"
    mult = (how in ("auto", "mult")) and (y > 0).all()
    S = classical(y, s, mult)
    i = np.arange(len(y)) % s
    return (y / S[i] if mult else y - S[i]), S, "mult" if mult else "add"


def reseason(z, S, kind, n0):
    if S is None:
        return z
    i = (n0 + np.arange(z.shape[-1])) % len(S)
    return z * S[i] if kind == "mult" else z + S[i]


THO = [S("sea", "Season", {"auto": "Automatic test, multiplicative", "mult": "Multiplicative", "add": "Additive", "none": "Do not adjust"}), S("crit", "Estimation", {"mse": "Squared error", "mae": "Absolute error"}), I("sim", "Simulated futures", 500, 100, 10000, quick=200, deep=2000, step=100)]


def thetaout(y, H, d, o, th, dyn):
    z, S_, kd = unseason(y, d.s, o["sea"])
    f, out, a, t, l0, A, B_, l = thetafit(z, H, th, dyn, o["crit"])
    e = (z - f)[3 if dyn else 1:]
    sg = _sd(e, 3 if th is None else 2)
    r = d.rng()
    N = int(o["sim"])
    P = np.empty((N, H))
    Z = r.normal(0, sg, (N, H))
    n = len(z)
    # the future of the state with shocks
    w = 1 - 1 / t
    lv, my = np.full(N, l), np.full(N, z.mean())
    At, Bt = np.full(N, A), np.full(N, B_)
    q = (1 - a) ** n
    for h in range(H):
        k = n + h + 1
        q1 = q * (1 - a)
        v = lv + w * (q * At + (1 - q1) / a * Bt) + Z[:, h]
        P[:, h] = v
        lv = a * v + (1 - a) * lv
        if dyn:
            Bt = ((k - 2) * Bt + 6 / k * (v - my)) / (k + 1)
            my = ((k - 1) * my + v) / k
            At = my - (k + 1) / 2 * Bt
        q = q1
    fit = reseason(f, S_, kd, 0)
    p = []
    if d.show:
        x = np.arange(1., n + 1)
        b1, b0 = np.polyfit(x, z, 1)
        tr = b0 + b1 * x
        p = [_tab(["α, smoothing", "θ", "First level", "Slope of the line", "Intercept of the line", "Standard deviation of the error"], [a, t, l0, B_, A, sg], "Parameters", {"none": "No seasonal adjustment.", "mult": "Multiplicative seasonal indices were taken out first.", "add": "Additive seasonal indices were taken out first."}[kd]),
             ("lines", {"Adjusted series": z, "Theta line 0 (trend)": tr, f"Theta line {t:.2f}": t * z + (1 - t) * tr}, "Theta lines", "The first line keeps the long run, the second one exaggerates the short run; the forecast joins them.")]
        if S_ is not None:
            p.append(("bar", [f"Season {i + 1}" for i in range(d.s)], S_, "Seasonal indices", ""))
    return Fc(reseason(out, S_, kd, n), paths=reseason(P, S_, kd, n), fit=np.r_[[np.nan] * (3 if dyn else 1), fit[3 if dyn else 1:]], k=3 if th is None else 2, parts=p, label=f"θ = {t:.2f}, α = {a:.2f}")


_TC = dict(season=1)
_TS = ["Test the season; divide by the indices when it is significant.", "Split the series into theta lines: a line through all the data, and a line with exaggerated curvature.", "Extrapolate the first one, smooth the second one.", "Join both and put the season back."]


@method("theta", "Theta method", "adv1", [F("th", "θ", 2., 1.01, 50., step=.5)] + THO, ref="Assimakopoulos and Nikolopoulos (2000); " + FNS, pk="forecast::thetaf, forecTheta::stm; statsforecast::Theta", desc="Winner of the M3 competition: smoothing with half of the trend", tags="comp",
        when="Monthly, quarterly and yearly business and economic series; very hard to beat.", steps=_TS, eq="ŷ = ½·(θ-line 0) + ½·(θ-line 2)", can=_TC, sens=("th", [1.5, 2, 3, 5]))
def f_theta(y, H, d, o):
    return thetaout(y, H, d, o, o["th"], False)


@method("otm", "Optimised Theta", "adv1", THO, ref=FNS, pk="forecTheta::otm; statsforecast::OptimizedTheta", desc="θ is estimated together with the smoothing weight", when="As the Theta method, when the strength of the trend is not standard.", steps=_TS[:1] + ["Estimate α, θ and the first level by the one-step errors.", "Forecast with the fixed line of the whole sample.", "Put the season back."], eq="ŷ = ℓ + (1 − 1/θ)[(1−α)^{h−1}A + (1−(1−α)^h)/α · B]", can=_TC, tags="comp")
def f_otm(y, H, d, o):
    return thetaout(y, H, d, o, None, False)


@method("dstm", "Dynamic Theta", "adv1", [F("th", "θ", 2., 1.01, 50., step=.5)] + THO, ref=FNS, pk="forecTheta::dstm; statsforecast::DynamicTheta", desc="The line is updated with every new value", when="The trend has changed during the sample.", steps=_TS[:1] + ["The line through the data is computed again after every value.", "α is estimated, θ is fixed.", "Put the season back."], eq="A_t and B_t follow the data", can=_TC | dict(breaks=1))
def f_dstm(y, H, d, o):
    return thetaout(y, H, d, o, o["th"], True)


@method("dotm", "Dynamic optimised Theta", "adv1", THO, ref=FNS, pk="forecTheta::dotm; statsforecast::DynamicOptimizedTheta", desc="Line updated through time and θ estimated: the strongest of the Theta models in the M3 data", when="First choice of the Theta family.", steps=_TS[:1] + ["The line through the data is computed again after every value.", "α, θ and the first level are estimated.", "Put the season back."], eq="ŷ = ℓ_t + (1 − 1/θ)[(1−α)^t A_t + (1−(1−α)^{t+1})/α · B_t]", can=_TC | dict(breaks=1), tags="comp")
def f_dotm(y, H, d, o):
    return thetaout(y, H, d, o, None, True)


# ==================================================================== 4Theta
def _ses2(x, H=0):
    from .fceval import _ses
    f = lambda a: np.mean((x[1:] - _ses(x, a)[0][:-1]) ** 2)
    a = optimize.minimize_scalar(f, bounds=(.0001, .9999), method="bounded").x
    l = _ses(x, a)[0]
    return np.r_[x[0], l[:-1]], l[-1], a


def _4fit(x, H, th, mod, cur):
    n = len(x)
    t = np.arange(1., n + H + 1)
    if x.min() <= 0:
        mod, cur = "A", "Lrl"
    if cur == "Exp":
        b = np.polyfit(t[:n], np.log(x), 1)
        z = np.exp(np.polyval(b, t))
    else:
        z = np.polyval(np.polyfit(t[:n], x, 1), t)
    if mod == "M" and not (z > 0).all():
        mod = "A"
    w = 1 / th
    if mod == "M":
        f, l, a = _ses2(x ** th * z[:n] ** (1 - th))
        if (f > 0).all() and l > 0:
            return f ** w * z[:n] ** (1 - w), l ** w * z[n:] ** (1 - w), a, mod, cur
    f, l, a = _ses2(th * x + (1 - th) * z[:n])
    return f * w + z[:n] * (1 - w), l * w + z[n:] * (1 - w), a, "A", cur


@method("theta4", "4Theta", "comp", [S("sea", "Season", {"auto": "Automatic", "mult": "Multiplicative", "add": "Additive", "none": "None"}), S("mod", "Lines joined", {"auto": "Best of both", "A": "By sums", "M": "By products"}), S("cur", "Trend", {"auto": "Best of both", "Lrl": "Straight", "Exp": "Exponential"})],
        ref="Spiliotis, Assimakopoulos and Makridakis (2020)", pk="M4-methods: 4Theta method.R", desc="Eight Theta models with additive or multiplicative joins and straight or exponential trends; fifth in the M4 competition", when="Positive business series with exponential growth or a multiplicative season.",
        steps=["Scale the series by its mean and test the season.", "For each combination of season, join and trend, find the θ between 1 and 3 with the smallest absolute error.", "Keep the best combination.", "Forecasts are not allowed below zero for positive series."], eq="ŷ = (θ-line)^{1/θ} · (trend)^{1−1/θ}  or the sum", can=_TC, tags="comp", slow=1)
def f_theta4(y, H, d, o):
    m = np.mean(y)
    if m <= 0:
        m = 1.
    x, n, s = y / m, len(y), d.s
    sea = o["sea"]
    if sea == "auto":
        sea = ["mult", "add"] if seastest(x, s, 1.645) else ["none"]
    else:
        sea = [sea if s > 1 and n > 2 * s + 2 else "none"]
    if (x <= 0).any():
        sea = ["add" if q == "mult" else q for q in sea]
    R = []
    for q in dict.fromkeys(sea):
        z, S_, kd = unseason(x, s, q)
        for mo in (["M", "A"] if o["mod"] == "auto" else [o["mod"]]):
            for cu in (["Lrl", "Exp"] if o["cur"] == "auto" else [o["cur"]]):
                g = lambda t: np.mean(np.abs(reseason(_4fit(z, 0, t, mo, cu)[0], S_, kd, 0) - x))
                th = optimize.minimize_scalar(g, bounds=(1, 3), method="bounded", options=dict(xatol=1e-2 if not d.show else 1e-4)).x
                f, p, a, m1, c1 = _4fit(z, H, th, mo, cu)
                f, p = reseason(f, S_, kd, 0), reseason(p, S_, kd, n)
                R.append((np.mean(np.abs(f - x)), f, p, dict(Season={"none": "None", "mult": "Multiplicative", "add": "Additive"}[kd], Join={"M": "Products", "A": "Sums"}[m1], Trend={"Lrl": "Straight", "Exp": "Exponential"}[c1], θ=th, α=a)))
    R.sort(key=lambda r: r[0])
    e, f, p, q = R[0]
    if (y >= 0).all():
        p = np.maximum(p, 0)
    T = pd.DataFrame([r[3] | {"One-step MAE": r[0] * m} for r in R])
    return Fc(p * m, fit=np.r_[np.nan, f[1:] * m], k=3, label=f"{q['Season'].lower()} season, {q['Join'].lower()}, {q['Trend'].lower()} trend, θ = {q['θ']:.2f}", parts=[("table", T, "The combinations that were compared", "The first row is used.")])


# ==================================================================== Card, Cardt, Delta, Rho, THIMA
def _amin(a, b):
    return 0. if a * b <= 0 else a if abs(a) <= abs(b) else b


def _info(x, s):
    """Difference and season indicators of Card."""
    n = len(x)
    dx = np.diff(x)
    ld = np.var(dx, ddof=1) <= 1.2 * np.var(x, ddof=1)
    z = dx if ld else x
    ia = False
    p = np.nan
    if s > 1 and n >= 3 * s:
        q = np.arange(len(z)) % s
        G = [z[q == j] for j in range(s)]
        if min(len(g) for g in G) > 1:
            p = float(stats.f_oneway(*G).pvalue)
            ia = p < .1
    return ld, ia, p


def _smooth35(v):
    """Moving average 3 x 5 with shorter ends."""
    k = np.array([1, 2, 3, 3, 3, 2, 1]) / 15
    n = len(v)
    o = np.empty(n)
    for i in range(n):
        a = np.arange(i - 3, i + 4)
        ok = (a >= 0) & (a < n)
        o[i] = v[a[ok]] @ k[ok] / k[ok].sum()
    return o


def cdelta(x, s, H, ld, ia):
    n = len(x)
    if not ld:                                               # level: mean by season, pulled to the recent mean
        q = np.arange(n) % s
        S_ = np.array([_smooth35(x[q == j])[-1] for j in range(s)]) if ia else np.zeros(s)
        S_ = S_ - S_.mean() if ia else S_
        z = x - S_[q] if ia else x
        return z[-min(n, max(6, 2 * s)):].mean() + S_[(n + np.arange(H)) % s]
    dx = np.diff(x)
    T = len(dx)
    sy = np.zeros(max(s, 1))
    z = dx
    if ia:
        q = np.arange(1, n) % s
        for j in range(s):
            sy[j] = _smooth35(dx[q == j])[-1]
        sy -= sy.mean()
        m = T // s
        z = dx[T - m * s:].reshape(m, s).mean(1)             # yearly means of the changes
    k = len(z)
    w = z[np.argsort(np.abs(z))]
    d1 = w[:max(k - 1, 1)].mean()
    d2 = w[:k - 3].mean() if k > 6 else d1
    dr = z[-6:].mean() if k > 6 else d1
    dm = z.mean()
    if T > 2 * s + 1:
        dm = _amin(dm, (x[-1] - x[-1 - s]) / s)
    dr = _amin(dr, dm)
    g = np.r_[_amin(dr, d1), np.full(H - 1, _amin(dr, d2))]
    return x[-1] + np.cumsum(g + (sy[(n + np.arange(H)) % s] if ia else 0))


def _ols(X, y):
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    e = y - X @ b
    s2 = e @ e / max(len(y) - X.shape[1], 1)
    return b, np.sqrt(np.maximum(s2 * np.diag(np.linalg.pinv(X.T @ X)), 0)), e, np.sqrt(s2)


def crho(x, s, H, ld, ia):
    n = len(x)
    D_ = lambda t: np.array([[float(a % s == j) - 1 / s for j in range(1, s)] for a in t]) if ia and s > 1 else np.zeros((len(t), 0))
    lag = s if ia and s > 1 and n > 4 * s else 0
    unit, tr = False, False

    def est(ar, tr, unit):
        t = np.arange(max(1, lag) if ar else 0, n)
        X = [np.ones(len(t))]
        Y = x[t].copy()
        if ar and not unit:
            X.append(x[t - 1])
        if ar and lag and lag > 1 and not unit:
            X.append(x[t - lag])
        if unit:
            Y = Y - x[t - 1]
        if tr:
            X.append(t / max(s, 1))
        X = np.column_stack(X + [D_(t)])
        return (*_ols(X, Y), X, Y)
    ar = True
    b, se, e, sg, X, Y = est(ar, tr, unit)
    r = b[1]
    if r > .5 and r + 2 * se[1] > .9:
        unit = True
        b, se, e, sg, X, Y = est(ar, tr, True)
    elif r < 0:
        ar = False
        b, se, e, sg, X, Y = est(False, tr, False)
    if not unit and len(Y) - X.shape[1] > 10:
        c = np.cumsum(e)
        if abs(c.mean()) / (c.std(ddof=1) / np.sqrt(len(c)) + 1e-300) > stats.t.ppf(.995, len(c) - 1):
            q = est(ar, True, False)
            if not (ar and q[0][1] < -.5):
                tr, (b, se, e, sg, X, Y) = True, q
    if unit:
        w = 1.645 * (max(len(x) - 1, 1)) ** -.5 * sg
        b = b.copy()
        b[0] = max(0, b[0] - w) if b[0] > 0 else min(0, b[0] + w)
    z = list(x)
    for h in range(H):
        t = n + h
        v = [1.]
        if ar and not unit:
            v.append(z[t - 1])
        if ar and lag and lag > 1 and not unit:
            v.append(z[t - lag])
        if tr:
            v.append(t / max(s, 1))
        z.append(np.r_[v, D_([t])[0]] @ b + (z[t - 1] if unit else 0))
    return np.array(z[n:]), dict(unit=unit, rho=1. if unit else float(b[1]) if ar else 0., trend=tr, mu=float(b[0]))


def cthima(x, s, H, ld, ia):
    """Integrated moving average of order one with half of the estimated trend."""
    n = len(x)
    q = np.arange(n) % max(s, 1)
    S_ = classical(x, s, False) if ia and s > 1 and n >= 2 * s + 2 else np.zeros(max(s, 1))
    z = x - S_[q]
    dz = np.diff(z)

    def res(v):
        e, u = np.empty(len(dz)), 0.
        for i, w in enumerate(dz):
            u = w - v[1] - v[0] * u
            e[i] = u
        return e
    r = optimize.minimize(lambda v: np.mean(res(v) ** 2), [-.2, np.median(dz)], method="Nelder-Mead", options=dict(maxiter=200))
    th, mu = np.clip(r.x[0], -.98, .98), r.x[1]
    u = res([th, mu])[-1]
    return z[-1] + th * u + mu / 2 * np.arange(1, H + 1) + S_[(n + np.arange(H)) % max(s, 1)], th, mu


def calibrate(x, f, s, ld, ia):
    """The averaged forecasts are taken as if observed; a richer autoregression gives the final values."""
    n, H = len(x), len(f)
    z = np.r_[x, f]
    T = len(z)
    lag = s if s > 1 and n > 4 * s and s != 24 else 0
    t0 = max(1, lag + 1 if lag else 1)
    t = np.arange(t0, T)
    X = [np.ones(len(t)), z[t - 1]]
    nm = ["Constant", "Lag 1"]
    if lag:
        X += [z[t - lag], z[t - lag - 1]]
        nm += [f"Lag {lag}", f"Lag {lag + 1}"]
    if s > 1 and ia:
        X += [(t % s == j) - 1 / s for j in range(1, s)]
        nm += [f"Season {j + 1}" for j in range(1, s)]
    elif s > 1:
        X += [np.sin(2 * np.pi * t / s), np.cos(2 * np.pi * t / s)]
        nm += ["sin", "cos"]
    if T - H > 3 * s and len(t) - len(X) > 10:               # change of level and slope in the middle of the sample
        k = T // 2
        X += [(t >= k) * 1., (t >= k) * (t - k) / 100]
        nm += ["Second half", "Trend in the second half"]
    X = np.column_stack(X)
    if X.shape[1] >= len(t) - 3:
        return f, None, None, None, None
    b, se, e, sg = _ols(X, z[t])
    g = X @ b
    return g[-H:], np.r_[np.full(t0, np.nan), g[:n - t0]], b, se, (nm, sg)


def card(y, H, d, o, which):
    n, s = len(y), d.s
    lg = o["log"] and (y > 0).all()
    x = np.log(y) if lg else y
    cap = o["cap"] * max(s, 1)
    x = x[-cap:] if cap and n > cap else x
    off = n - len(x)
    if off % max(s, 1):                                      # keep the calendar
        k = off % s
        x = np.r_[(np.log(y) if lg else y)[off - k:off], x]
        off -= k
    ld, ia, p = _info(x, s)
    P, info = {}, {}
    if "delta" in which:
        P["Delta"] = cdelta(x, s, H, ld, ia)
    if "rho" in which:
        P["Rho"], info = crho(x, s, H, ld, ia)
    if "thima" in which:
        P["THIMA"], th, mu = cthima(x, s, H, ld, ia)
        info |= dict(theta=th, drift=mu)
    f = np.mean(list(P.values()), 0)
    fit = b = None
    if o["cal"]:
        f2, fit, b, se, more = calibrate(x, f, s, ld, ia)
        P["Average"], P["Calibrated"] = f, f2
        f = f2
    if fit is None:
        fit = np.r_[np.nan, x[:-1] + np.diff(x).mean()] if s < 2 else np.r_[np.full(s, np.nan), x[:-s] + (x[-1] - x[0]) / (len(x) - 1) * s]
    bk = np.exp if lg else (lambda v: v)
    parts = []
    if d.show:
        t = {"Changes used (I)": "yes" if ld else "no", "Additive season (F test)": f"{'yes' if ia else 'no'}" + (f", p = {p:.3f}" if np.isfinite(p) else ""), "Logarithms": "yes" if lg else "no"}
        if "rho" in info:
            t |= {"ρ, first lag": f"{info['rho']:.3f}" + (" (unit root imposed)" if info["unit"] else ""), "Trend in Rho": "yes" if info["trend"] else "no"}
        if "theta" in info:
            t |= {"Moving average in THIMA": f"{info['theta']:.3f}", "Drift, halved in the forecast": f"{info['drift']:.4f}"}
        parts = [("table", pd.DataFrame(t.items(), columns=["Decision", "Value"]), "Decisions of the method", ""), ("fan", {k: bk(v) for k, v in P.items()}, "Steps from the simple forecasts to the final one", "")]
        if b is not None:
            parts.append(("coef", more[0], b, se, "Calibration regression", "The averaged forecasts enter as if they had been observed."))
    return Fc(bk(f), fit=np.r_[np.full(off, np.nan), bk(fit)], k=4, parts=parts)


CO = [B("log", "Logarithms", True, "Used when all values are positive"), B("cal", "Calibration step", True), I("cap", "Most recent years used", 40, 0, 200, "0 uses all")]
_CR = "Doornik, Castle and Hendry (2020)"
_CC = dict(season=1, breaks=1)


@method("card", "Card", "comp", CO, ref=_CR, pk="M4-methods: 238 doornik (Ox)", desc="Calibrated average of Rho and Delta: among the best simple methods of M4", when="Many short economic series, where a quick robust forecast is needed. Large breaks do little harm.", tags="comp",
        steps=["Take logarithms; difference when that does not raise the variance; test the season.", "Delta: a cautious growth rate without the largest changes.", "Rho: a simple autoregression; a unit root is imposed when ρ is near one, and the drift is then reduced.", "Average both.", "Calibration: add the averages to the sample as if observed, and fit a richer autoregression; its fitted values are the forecasts."], eq="ŷ = calibrate(½ Delta + ½ Rho)", can=_CC, minn=8)
def f_card(y, H, d, o):
    return card(y, H, d, o, ("delta", "rho"))


@method("cardt", "Cardt", "comp", CO, ref="Castle, Doornik and Hendry (2021)", pk="CATS, OxMetrics", desc="Card with a third method, a moving average model with half of the trend", when="As Card; the third part steadies the average, as in the forecasts of the pandemic.", tags="comp",
        steps=["As Card, and in addition THIMA: an integrated moving average with half of its drift.", "Average the three.", "Calibration."], eq="ŷ = calibrate(⅓ Delta + ⅓ Rho + ⅓ THIMA)", can=_CC, minn=8)
def f_cardt(y, H, d, o):
    return card(y, H, d, o, ("delta", "rho", "thima"))


@method("delta", "Delta", "comp", [CO[0], B("cal", "Calibration step", False), CO[2]], ref=_CR, pk="part of Card", desc="Cautious growth rates that ignore up to three breaks", when="Trending series with a few jumps.", tags="comp", steps=["Mean growth without the largest, and without the three largest changes.", "Compare with recent growth; keep the smaller one, or zero when the signs differ.", "Add the season of the changes."], eq="Δŷ = amin(d_recent, d)", can=_CC, minn=8)
def f_delta(y, H, d, o):
    return card(y, H, d, o, ("delta",))


@method("rho", "Rho", "comp", [CO[0], B("cal", "Calibration step", False), CO[2]], ref=_CR, pk="part of Card", desc="Adaptive first-order autoregression with a unit root when the data are close to one", when="Persistent series with a possible season.", tags="comp", steps=["Estimate an autoregression with season.", "Impose a unit root when ρ + 2 s.e. is above 0.9.", "Reduce the drift to the edge of its interval."], eq="y_t = μ + ρ y_{t−1} + season", can=_CC, minn=8)
def f_rho(y, H, d, o):
    return card(y, H, d, o, ("rho",))


# ==================================================================== combinations of the competitions
def run(k, y, H, d, **o):
    from .fc import Data
    q = Data(d.s, None, None, (), None, None, d.seed)
    return METHODS[k](y, H, q, **o)


def pool(y, H, d, keys, how, weights=None, extra=None):
    """Forecasts and fits of several methods, joined by the mean or the median."""
    R, bad = {}, []
    for i, (n, k, o) in enumerate(keys):
        try:
            R[n] = run(k, y, H, d, **o)
        except (ModelError, np.linalg.LinAlgError, ValueError):
            bad.append(n)
        d.cb((i + 1) / len(keys))
    if not R:
        raise ModelError("None of the parts could be estimated.")
    M = np.array([r.mean for r in R.values()])
    G = np.array([r.fit if r.fit is not None else np.full(len(y), np.nan) for r in R.values()])
    if how == "median":
        f, fit = np.median(M, 0), np.nanmedian(G, 0) if np.isfinite(G).any() else None
    else:
        w = np.ones(len(M)) if weights is None else np.array([weights[n] for n in R])
        w = w / w.sum()
        f, fit = w @ M, w @ np.where(np.isfinite(G), G, 0)
        fit = np.where(np.isfinite(G).all(0), fit, np.nan)
    sd = None
    if all(r.quant() is not None for r in R.values()):       # joint band: mean of the quantiles
        Q = np.mean([r.quant() for r in R.values()], 0)
        Q = Q - Q[:, [12]] + f[:, None]
    else:
        Q = None
    p = [("fan", {n: r.mean for n, r in R.items()} | {"Combination": f}, "Forecasts of the parts", "Not available for this series: " + ", ".join(bad) + "." if bad else ""),
         ("table", pd.DataFrame([{"Part": n, "Model": r.label or "–", "One-step RMSE": np.sqrt(np.nanmean((y - r.fit) ** 2)) if r.fit is not None else np.nan, "First forecast": r.mean[0], "Last forecast": r.mean[-1]} for n, r in R.items()]), "The parts", "")]
    return Fc(f, q=Q, fit=fit, parts=p, k=len(R))


@method("comb", "Comb: smoothing, Holt and damped", "comp", [S("how", "Join by", {"mean": "Mean", "median": "Median"})], ref="Makridakis and Hibon (2000)", pk="M4 benchmark Comb", desc="Average of three smoothing methods on the seasonally adjusted series; a benchmark since M1", tags="comp", when="A quick, safe benchmark that beat most entries of M3 and M4.",
        steps=["Adjust the season when it is significant.", "Forecast with simple, Holt and damped smoothing.", "Take the mean; put the season back."], eq="ŷ = (SES + Holt + Damped)/3", can=_TC)
def f_comb(y, H, d, o):
    z, S_, kd = unseason(y, d.s)
    r = pool(z, H, d, [("Simple smoothing", "ses", {}), ("Holt", "holt", dict(dm="lin")), ("Damped", "holt", dict(dm="damp"))], o["how"])
    n = len(y)
    r.mean, r.fit = reseason(r.mean, S_, kd, n), reseason(r.fit, S_, kd, 0)
    r.q = None if r.q is None else np.array([reseason(c, S_, kd, n) for c in np.asarray(r.q).T]).T
    r.parts = [("fan", {k: reseason(v, S_, kd, n) for k, v in r.parts[0][1].items()}, *r.parts[0][2:]), r.parts[1]]
    return r


@method("scum", "SCUM: median of four univariate models", "comp", [S("how", "Join by", {"median": "Median", "mean": "Mean"})], ref="Petropoulos and Svetunkov (2020)", pk="M4-methods; greybox, smooth", desc="Median of ETS, complex smoothing, ARIMA and dynamic optimised Theta; sixth in M4", tags="comp", slow=2, when="The most reliable simple combination for monthly, quarterly and yearly data.",
        steps=["Estimate ETS, complex exponential smoothing, automatic ARIMA and dynamic optimised Theta.", "Take the median at each horizon, and of each quantile."], eq="ŷ = median(ETS, CES, ARIMA, DOTM)", can=_TC)
def f_scum(y, H, d, o):
    return pool(y, H, d, [("ETS", "ets", {}), ("Complex smoothing", "ces", {}), ("ARIMA", "autoarima", {}), ("Dynamic optimised Theta", "dotm", {})], o["how"])


@method("m4wma", "Median of nine statistical methods", "comp", [S("how", "Join by", {"median": "Median", "mean": "Mean", "trim": "Mean without the extremes"})], ref="Jaganathan and Prakash (2020)", pk="M4-methods; forecastHybrid", desc="A broad pool of simple methods with a robust average, as several leading entries of M4", tags="comp", slow=2, when="When no single model can be trusted.",
        steps=["Nine methods: naive with season, drift, smoothing, Holt, damped, ETS, Theta, ARIMA, STL.", "The median at each horizon."], eq="ŷ = median of nine", can=_TC)
def f_m4wma(y, H, d, o):
    K = [("Seasonal naive", "snaive" if d.s > 1 else "naive", {}), ("Drift", "drift", {}), ("ETS", "ets", {}), ("Theta", "theta", {}), ("Dynamic Theta", "dotm", {}), ("ARIMA", "autoarima", {}), ("Card", "card", {}), ("Comb", "comb", {}), ("STL with ETS", "stlf", {}) if d.s > 1 else ("Holt damped", "holt", dict(dm="damp"))]
    r = pool(y, H, d, K, "median" if o["how"] == "median" else "mean")
    if o["how"] == "trim":
        M = np.array([v for k, v in r.parts[0][1].items() if k != "Combination"])
        r.mean = stats.trim_mean(M, .15, axis=0)
        r.q = None
        r.parts[0][1]["Combination"] = r.mean
    return r


@method("groec", "Weights by rolling accuracy (GROEC)", "comp", [I("p", "Origins for the weights", 6, 2, 36, quick=3, deep=12), S("wt", "Weights", {"inv": "Inverse error", "inv2": "Inverse squared error", "exp": "Exponential"})], ref="Fiorucci and Louzada (2020)", pk="M4-methods: 069 jafiorucci", desc="Generalised rolling origin evaluation decides the weights of ARIMA, ETS and Theta; fourth in M4", tags="comp", slow=2, when="Enough data to keep several test origins inside the sample.",
        steps=["Hold several origins inside the sample.", "Compute the scaled error of each method over all of them.", "Weights are the inverse of these errors.", "Combine the forecasts of the whole sample."], eq="w_i ∝ 1/ error_i", can=_TC, minn=20)
def f_groec(y, H, d, o):
    K = [("ETS", "ets", {}), ("ARIMA", "autoarima", {}), ("Dynamic Theta", "dotm", {}), ("Optimised Theta", "otm", {}), ("Drift" if d.s < 2 else "Seasonal naive", "drift" if d.s < 2 else "snaive", {})]
    n, h = len(y), min(H, max(2, len(y) // 4))
    P = min(o["p"], max(2, (n - h) // 4))
    E = {k[0]: [] for k in K}
    for i, e in enumerate(np.unique(np.linspace(max(n - h - P * max(1, h // 3), 2 * d.s + 5, 8), n - h, P).astype(int))):
        for nm, k, a in K:
            try:
                f = run(k, y[:e], h, d, **a).mean
                E[nm].append(np.mean(2 * np.abs(f - y[e:e + h]) / (np.abs(f) + np.abs(y[e:e + h]) + 1e-300)))
            except (ModelError, np.linalg.LinAlgError, ValueError):
                E[nm].append(np.nan)
    e = {k: np.nanmean(v) if np.isfinite(v).any() else np.inf for k, v in E.items()}
    g = {"inv": lambda x: 1 / max(x, 1e-9), "inv2": lambda x: 1 / max(x, 1e-9) ** 2, "exp": lambda x: np.exp(-x / min(e.values()))}[o["wt"]]
    w = {k: g(v) if np.isfinite(v) else 0. for k, v in e.items()}
    t = sum(w.values())
    r = pool(y, H, d, [k for k in K if w[k[0]] > 0], "mean", w)
    r.parts.insert(0, ("table", pd.DataFrame([{"Part": k, "Symmetric error inside the sample, %": 100 * e[k], "Weight": w[k] / t} for k in w]), "Weights from the rolling origins", ""))
    r.parts.insert(1, ("bar", list(w), [v / t for v in w.values()], "Weights", ""))
    return r
