"""Averages, exponential smoothing in every form, Theta models, regressions on time, growth curves, grey models, intermittent demand.

Developed by Dr Merwan Roudane (merwanroudane920@gmail.com, https://github.com/merwanroudane).
"""
import numpy as np
import pandas as pd
from numba import njit
from scipy import optimize, special, stats
from .base import ModelError
from .fc import B, F, Fc, I, L, S, classical, method, seastest

PH = "Hyndman and Athanasopoulos (2021), Forecasting: principles and practice"


def _sd(e, k=1):
    e = e[np.isfinite(e)]
    return float(np.sqrt(e @ e / max(len(e) - k, 1))) if len(e) else np.nan


def _tab(names, vals, title="Parameters", note=""):
    return ("table", pd.DataFrame({"Parameter": names, "Value": np.asarray(vals, float)}), title, note)


# ==================================================================== averages
@method("mean", "Mean of the past", "lin1", ref="Hyndman and Athanasopoulos (2021)", pk="forecast, statsforecast", desc="The average of all past values; the right answer for a series without memory or trend",
        when="A series that moves around a constant level. Every richer method should beat it when the series has memory.", steps=["Compute the mean of all observed values.", "Use it for every horizon.", "The band adds the uncertainty of the mean to the spread of the series."],
        eq="ŷ(T+h) = (y₁ + … + y_T) / T", can=dict(trend=0), minn=3)
def f_mean(y, H, d, o):
    n = len(y)
    c = np.r_[np.nan, np.cumsum(y)[:-1] / np.arange(1, n)]
    s = y.std(ddof=1)
    return Fc(np.full(H, y.mean()), sd=np.full(H, s * np.sqrt(1 + 1 / n)), fit=c, k=1, parts=[_tab(["Mean", "Standard deviation"], [y.mean(), s])])


@method("naive", "Naive: last value", "lin1", ref="Hyndman and Athanasopoulos (2021)", pk="forecast::rwf, statsforecast", desc="Tomorrow equals today: the benchmark of every forecasting study",
        when="Prices, exchange rates and other series close to a random walk.", steps=["Take the last value.", "Repeat it for every horizon.", "The band grows with the square root of the horizon."], eq="ŷ(T+h) = y_T,  sd(h) = σ√h", minn=3)
def f_naive(y, H, d, o):
    e = np.diff(y)
    return Fc(np.full(H, y[-1]), sd=_sd(e, 0) * np.sqrt(np.arange(1, H + 1)), fit=np.r_[np.nan, y[:-1]], k=0, parts=[_tab(["Last value", "Standard deviation of the change"], [y[-1], _sd(e, 0)])])


@method("snaive", "Seasonal naive", "lin1", ref="Hyndman and Athanasopoulos (2021)", pk="forecast::snaive, statsforecast", desc="The value of the same season of last year",
        when="Strong season, little trend. The benchmark for monthly and quarterly data.", steps=["Take the last full season.", "Repeat it.", "The band widens once a year."], eq="ŷ(T+h) = y(T+h−s·k)", can=dict(season=1, trend=0), minn=5)
def f_snaive(y, H, d, o):
    s, n = d.s, len(y)
    if n <= s:
        raise ModelError("The seasonal naive method needs more than one full season.")
    e = y[s:] - y[:-s]
    h = np.arange(H)
    return Fc(y[n - s + h % s], sd=_sd(e, 0) * np.sqrt(h // s + 1), fit=np.r_[np.full(s, np.nan), y[:-s]], k=0, parts=[_tab(["Season length", "Standard deviation of the change over a year"], [s, _sd(e, 0)])])


@method("drift", "Random walk with drift", "lin1", ref="Hyndman and Athanasopoulos (2021)", pk="forecast::rwf(drift = TRUE)", desc="The last value plus the average change of the past", when="Series that grow by a steady amount with permanent shocks.",
        steps=["Average change = (last − first) / (T − 1).", "Add it once for every step ahead.", "The band includes the uncertainty of the drift."], eq="ŷ(T+h) = y_T + h (y_T − y₁)/(T − 1)", minn=4)
def f_drift(y, H, d, o):
    n = len(y)
    b = (y[-1] - y[0]) / (n - 1)
    e = np.diff(y) - b
    h = np.arange(1, H + 1)
    s = _sd(e)
    return Fc(y[-1] + b * h, sd=s * np.sqrt(h * (1 + h / (n - 1))), fit=np.r_[np.nan, y[:-1] + b], k=1, parts=[_tab(["Drift", "Standard error of the drift", "Standard deviation of the change"], [b, s / np.sqrt(n - 1), s])])


@method("window", "Moving average", "lin1", [I("w", "Periods in the average", 0, 0, 500, "0 chooses the length with the smallest one-step error"), S("wt", "Weights", {"eq": "Equal", "lin": "Rising to the present", "exp": "Exponential", "tri": "Triangular"}), B("sea", "Average of the same season", False, "Seasonal window average")],
        ref="Brown (1959)", pk="statsforecast::WindowAverage, SeasonalWindowAverage; smooth::sma", desc="The mean of the last periods, with equal or rising weights, or of the same season", when="A level that moves slowly, without trend.",
        steps=["For each length, forecast every past value from the values before it.", "Keep the length with the smallest squared error.", "The forecast is the last average."], eq="ŷ(T+h) = Σ w_j y(T−j)", can=dict(trend=0, season=1), sens=("w", [2, 4, 8, 12]), minn=6)
def f_window(y, H, d, o):
    n, s = len(y), d.s if o["sea"] and d.s > 1 else 1

    def wt(w):
        k = np.arange(1, w + 1.)
        v = {"eq": np.ones(w), "lin": k, "exp": np.exp(k / max(w / 3, 1)), "tri": np.minimum(k, k[::-1])}[o["wt"]]
        return v / v.sum()

    def fit(w):
        v = wt(w)
        f = np.full(n, np.nan)
        for t in range(w * s, n):
            f[t] = v @ y[t - w * s:t:s]
        return f
    W = [o["w"]] if o["w"] else list(range(1, max(2, min((n // s) // 2, 36)) + 1))
    m = max(W)
    if m * s >= n - 1:
        raise ModelError("The average is longer than the sample.")
    L_ = [np.nanmean((y[m * s:] - fit(w)[m * s:]) ** 2) for w in W]
    w = W[int(np.argmin(L_))]
    f = fit(w)
    z = np.r_[y, np.zeros(H)]
    for h in range(H):
        z[n + h] = wt(w) @ z[n + h - w * s:n + h:s]
    p = [_tab(["Periods in the average", "Root mean squared error, one step"], [w, _sd(y - f, 0)])]
    if len(W) > 1:
        p.append(("line", W, np.sqrt(L_), "One-step error by length of the average", "Periods in the average", "RMSE"))
    return Fc(z[n:], fit=f, k=1, parts=p, label=f"window of {w}")


# ==================================================================== regressions on time
def timex(n0, n1, s, deg, sea, K, knots=(), mod="seg"):
    t = np.arange(n0, n1, dtype=float)
    X = [np.ones(len(t))] + [(t / 100) ** k for k in range(1, deg + 1)]
    nm = ["Constant"] + [f"Trend{'' if k == 1 else f' to the power {k}'} (per 100 periods)" for k in range(1, deg + 1)]
    for k in knots:
        X.append(np.maximum(t - k, 0) / 100)
        nm.append(f"Change of slope at period {int(k) + 1}")
    if sea == "dum" and s > 1:
        for j in range(1, s):
            X.append((t % s == j).astype(float))
            nm.append(f"Season {j + 1}")
    if sea == "four" and s > 1:
        for k in range(1, min(K, s // 2) + 1):
            X.append(np.cos(2 * np.pi * k * t / s))
            nm.append(f"cos {k}")
            if 2 * k != s:
                X.append(np.sin(2 * np.pi * k * t / s))
                nm.append(f"sin {k}")
    return np.column_stack(X), nm


@method("tslm", "Regression on trend and season", "lin1", [I("deg", "Degree of the trend", 1, 0, 4), S("sea", "Season", {"dum": "Dummy variables", "four": "Fourier terms", "no": "None"}), I("K", "Fourier pairs", 2, 1, 26), I("kn", "Changes of slope", 0, 0, 5, "Dates chosen by the smallest squared error"), B("arerr", "Autoregressive error", False, "Generalised least squares with an AR(1) error (Prais-Winsten)")],
        ref="Hyndman and Athanasopoulos (2021), chapter 7", pk="forecast::tslm; statsmodels", desc="Trend of any degree, seasonal dummies or Fourier terms, changes of slope, autocorrelated errors", x=1,
        when="Stable trend and season, and the reader wants coefficients that can be explained.", steps=["Build the time variables.", "Least squares, or generalised least squares with AR(1) errors.", "Extend the time variables into the future."], eq="y_t = β₀ + β₁t + Σ γ_j D_jt + x_t'δ + u_t",
        can=dict(season=1, breaks=1), sens=("deg", [0, 1, 2, 3]), minn=12)
def f_tslm(y, H, d, o):
    n = len(y)
    sea = o["sea"] if d.s > 1 and n > 2 * d.s else "no"
    kn = []
    for _ in range(o["kn"]):
        c = [t for t in range(int(.1 * n) + 2, int(.9 * n)) if all(abs(t - k) > .1 * n for k in kn)]
        r = [(lambda X: ((y - X @ np.linalg.lstsq(X, y, rcond=None)[0]) ** 2).sum())(timex(0, n, d.s, o["deg"], sea, o["K"], sorted(kn + [k]))[0]) for k in c]
        if not c:
            break
        kn = sorted(kn + [c[int(np.argmin(r))]])
    X, nm = timex(0, n, d.s, o["deg"], sea, o["K"], kn)
    Xf = timex(n, n + H, d.s, o["deg"], sea, o["K"], kn)[0]
    if d.X is not None and d.X.shape[1]:
        X, Xf, nm = np.column_stack([X, d.X]), np.column_stack([Xf, d.Xf]), nm + d.xn
    if X.shape[1] >= n - 2:
        raise ModelError("There are more terms than the sample can carry. Lower the degree, the season terms or the predictors.")
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    rho, Xs, ys = 0., X, y
    if o["arerr"]:
        for _ in range(30):
            u = y - X @ b
            r = float(np.clip(u[1:] @ u[:-1] / (u[:-1] @ u[:-1]), -.98, .98))
            q = np.sqrt(1 - r * r)
            Xs, ys = np.vstack([q * X[:1], X[1:] - r * X[:-1]]), np.r_[q * y[0], y[1:] - r * y[:-1]]
            b = np.linalg.lstsq(Xs, ys, rcond=None)[0]
            if abs(r - rho) < 1e-7:
                break
            rho = r
    e = ys - Xs @ b
    s2 = e @ e / (n - X.shape[1])
    G = np.linalg.pinv(Xs.T @ Xs)
    u = y - X @ b
    f = Xf @ b + rho ** np.arange(1, H + 1) * u[-1] * (rho != 0)
    v = s2 * (np.cumsum(rho ** (2 * np.arange(H))) if rho else 1) + s2 * np.einsum("ij,jk,ik->i", Xf, G, Xf)
    fit = X @ b + (np.r_[np.nan, rho * u[:-1]] if rho else 0)
    p = [("coef", nm + (["AR(1) of the error"] if rho else []), np.r_[b, [rho] if rho else []], np.r_[np.sqrt(s2 * np.diag(G)), [np.sqrt((1 - rho ** 2) / n)] if rho else []], "Coefficients", f"R² = {1 - (u @ u) / ((y - y.mean()) @ (y - y.mean())):.3f}.")]
    tr = X[:, :1 + o["deg"] + len(kn)] @ b[:1 + o["deg"] + len(kn)]
    if sea != "no":
        q = 1 + o["deg"] + len(kn)
        e_ = q + (d.s - 1 if sea == "dum" else len([a for a in nm if a[:3] in ("cos", "sin")]))
        se = X[:, q:e_] @ b[q:e_]
        p.append(("comp", {"Trend": tr + se.mean(), "Season": se - se.mean(), "Rest": u}, "Parts of the series"))
    return Fc(f, sd=np.sqrt(v), fit=fit, k=X.shape[1] + 1, parts=p)


# ==================================================================== exponential smoothing: all state space models
@njit(cache=True)
def _ets(y, s, E, T, S_, a, b, g, ph, l, t, S0, H):
    """E, T, S_: 0 none, 1 additive, 2 multiplicative. Returns fit, errors, log of the multiplicative factor, last states, and forecasts."""
    n = len(y)
    f, e = np.empty(n), np.empty(n)
    S = S0.copy()
    lg = 0.
    ok = True
    for i in range(n):
        k = i % s
        q = l if T == 0 else l + ph * t if T == 1 else l * t ** ph if t > 0 else np.nan
        r = 0. if T == 0 else ph * t if T == 1 else t ** ph if t > 0 else np.nan
        m = q if S_ == 0 else q + S[k] if S_ == 1 else q * S[k]
        f[i] = m
        if not np.isfinite(m) or (E == 2 and m <= 0) or abs(m) > 1e250:
            ok = False
            break
        e[i] = y[i] - m if E == 1 else (y[i] - m) / m
        if E == 2:
            lg += np.log(abs(m))
        p = y[i] if S_ == 0 else y[i] - S[k] if S_ == 1 else y[i] / S[k] if S[k] != 0 else np.nan
        nl = q + a * (p - q)
        if T == 1:
            t = r + b / a * (nl - l - r) if a > 0 else r
        elif T == 2:
            t = r + b / a * (nl / l - r) if a > 0 and l != 0 else r
        if S_ == 1:
            S[k] = S[k] + g * (y[i] - q - S[k])
        elif S_ == 2:
            S[k] = S[k] + g * (y[i] / q - S[k]) if q != 0 else S[k]
        l = nl
    out = np.empty(H)
    c = 0.
    for h in range(H):
        c += ph ** (h + 1)
        q = l if T == 0 else l + c * t if T == 1 else l * t ** c if t > 0 else np.nan
        k = (n + h) % s
        out[h] = q if S_ == 0 else q + S[k] if S_ == 1 else q * S[k]
    return f, e, lg, l, t, S, out, ok


@njit(cache=True)
def _sim(E, T, S_, a, b, g, ph, l0, t0, S0, s, n, H, Z):
    M = np.empty(Z.shape)
    for j in range(Z.shape[0]):
        l, t, S = l0, t0, S0.copy()
        for h in range(H):
            k = (n + h) % s
            q = l if T == 0 else l + ph * t if T == 1 else l * max(t, 1e-10) ** ph
            r = 0. if T == 0 else ph * t if T == 1 else max(t, 1e-10) ** ph
            m = q if S_ == 0 else q + S[k] if S_ == 1 else q * S[k]
            v = m + Z[j, h] if E == 1 else m * (1 + max(Z[j, h], -.99))
            M[j, h] = v
            p = v if S_ == 0 else v - S[k] if S_ == 1 else v / S[k]
            nl = q + a * (p - q)
            if T == 1:
                t = r + b / a * (nl - l - r) if a > 0 else r
            elif T == 2:
                t = r + b / a * (nl / l - r) if a > 0 and l != 0 else r
            if S_ == 1:
                S[k] += g * (v - q - S[k])
            elif S_ == 2:
                S[k] += g * (v / q - S[k]) if q != 0 else 0.
            l = nl
    return M


def _start(y, s, T, S_):
    """Heuristic first states of Hyndman et al. (2002)."""
    n = len(y)
    if s > 1 and S_:
        c = classical(y, s, S_ == 2)
        z = y / c[np.arange(n) % s] if S_ == 2 else y - c[np.arange(n) % s]
    else:
        c, z = np.zeros(max(s, 1)), y
    m = min(max(10, 2 * s), n)
    b1, b0 = np.polyfit(np.arange(1, m + 1), z[:m], 1)
    if T == 0:
        return b0 + b1 if False else z[:m].mean() if m < 6 else b0, 0., c
    if T == 1:
        return b0, b1, c
    l = b0 + b1
    if abs(l) < 1e-8:
        l = 1e-7
    t = (b0 + 2 * b1) / l
    l = l / t if t else l
    return l, t if t > 0 else 1., c


LET = {0: "N", 1: "A", 2: "M"}


class Ets:
    def __init__(self, y, s, E, T, S_, damp, fix=None, crit="lik", bounds=True):
        self.y, self.s, self.E, self.T, self.S_, self.damp = y, max(s, 1), E, T, S_, damp
        n = len(y)
        s = self.s
        l0, t0, c0 = _start(y, s, T, S_)
        fix = fix or {}
        use = ["a"] + (["b"] if T else []) + (["g"] if S_ else []) + (["p"] if damp else [])
        fr = [u for u in use if u not in fix]
        z0 = dict(a=.3 if n > 30 else .5, b=.1, g=.1, p=.95)
        sc = np.std(y) + 1e-12
        ns = s - 1 if S_ else 0
        ss = 1. if S_ == 2 else sc

        def par(v):
            q = dict(a=0., b=0., g=0., p=1.) | fix
            for i, u in enumerate(fr):
                x = special.expit(v[i])
                q[u] = 1e-4 + .9998 * x if u == "a" else x if u != "p" else .8 + .18 * x
            a = q["a"]
            if "b" in fr:
                q["b"] = 1e-4 + (a - 1e-4) * q["b"]
            if "g" in fr:
                q["g"] = 1e-4 + max(1 - a - 1e-4, 0) * q["g"]
            j = len(fr)
            l = l0 + sc * v[j]
            t = 0. if not T else (t0 + sc * v[j + 1] * .1 if T == 1 else t0 + .1 * v[j + 1])
            j += 1 + (T > 0)
            S = c0.copy()
            if ns:
                S[:ns] = c0[:ns] + ss * v[j:j + ns]
                S[-1] = (s if S_ == 2 else 0.) - S[:-1].sum()
            return q["a"], q["b"], q["g"], q["p"], l, t, S

        def obj(v):
            p = par(v)
            if S_ == 2 and p[6].min() <= 0:
                return 1e10
            f, e, lg, *_, ok = _ets(y, s, E, T, S_, *p, 0)
            if not ok:
                return 1e10
            m = e @ e
            if not np.isfinite(m) or m <= 0:
                return 1e10
            if crit == "mse":
                return np.log(np.mean((y - f) ** 2))
            if crit == "mae":
                return np.log(np.mean(np.abs(y - f)))
            return (n * np.log(m) + 2 * lg) / n
        z = {"a": special.logit(z0["a"]), "b": -2., "g": -2., "p": special.logit((z0["p"] - .8) / .18)}
        v0 = np.r_[[z[u] for u in fr], np.zeros(1 + (T > 0) + ns)]
        r = optimize.minimize(obj, v0, method="L-BFGS-B", bounds=[(-9, 9)] * len(v0), options=dict(maxiter=150, maxfun=6000))
        if "g" in fr and r.x[fr.index("g")] > -7:                              # a fixed season is often a second, better optimum
            v1 = r.x.copy()
            v1[fr.index("g")] = -8.5
            r2 = optimize.minimize(obj, v1, method="L-BFGS-B", bounds=[(-9, 9)] * len(v0), options=dict(maxiter=150, maxfun=6000))
            r = r2 if r2.fun < r.fun else r
        if len(v0) <= 6:
            r2 = optimize.minimize(obj, r.x, method="Nelder-Mead", options=dict(maxiter=300, fatol=1e-7, xatol=1e-4))
            r = r2 if r2.fun < r.fun else r
        if r.fun >= 1e9:
            raise ModelError("This form of exponential smoothing does not suit the series.")
        self.par = par(r.x)
        self.S0, self.l0, self.t0 = self.par[6], self.par[4], self.par[5]
        self.f, self.e, self.lg, self.l, self.t, self.S, _, _ = _ets(y, s, E, T, S_, *self.par, 0)
        k = len(use) - len(fix) + 1 + (T > 0) + ns + 1
        self.k = k
        self.L = n * np.log(self.e @ self.e) + 2 * self.lg
        self.aic = self.L + 2 * k
        self.aicc = self.aic + 2 * k * (k + 1) / (n - k - 1) if n > k + 1 else np.inf
        self.bic = self.L + k * np.log(n)
        self.s2 = self.e @ self.e / max(n - k, 1)
        self.loglik = -.5 * n * (np.log(2 * np.pi * (self.e @ self.e) / n) + 1) - self.lg

    @property
    def name(self):
        return f"ETS({LET[self.E]},{LET[self.T]}{'d' if self.damp else ''},{LET[self.S_]})"

    def ahead(self, H):
        return _ets(self.y, self.s, self.E, self.T, self.S_, *self.par, H)[6]

    def states(self):
        """Level, slope and season through time."""
        n = len(self.y)
        a, b, g, ph, l, t, S = self.par
        S = S.copy()
        L_, T_, C = np.empty(n), np.empty(n), np.empty(n)
        for i in range(n):
            r = _ets(self.y[i:i + 1], 1, self.E, self.T, self.S_, a, b, g, ph, l, t, S[i % self.s:i % self.s + 1], 0)
            l, t = r[3], r[4]
            S[i % self.s] = r[5][0]
            L_[i], T_[i], C[i] = l, t, S[i % self.s]
        return L_, T_, C

    def sim(self, H, N=2000, seed=1, boot=False):
        r = np.random.default_rng(seed)
        Z = r.choice(self.e, (N, H)) if boot else r.standard_normal((N, H)) * np.sqrt(self.s2)
        a, b, g, ph = self.par[:4]
        return _sim(self.E, self.T, self.S_, a, b, g, ph, self.l, self.t, self.S, self.s, len(self.y), H, Z)


def etsall(y, s, E="Z", T="Z", S_="Z", damp=None, ic="aicc", multT=False, restrict=True, crit="lik", cb=None):
    """Every admissible model; the best by the criterion and the table of all."""
    n, pos = len(y), (y > 0).all()
    sok = s > 1 and n > 2 * s + 2 and s <= 24
    G = []
    for e in ([1, 2] if E == "Z" else [int(E)]):
        for t in ([0, 1] + ([2] if multT else []) if T == "Z" else [int(T)]):
            for c in (([0, 1, 2] if sok else [0]) if S_ == "Z" else [int(S_) if sok else 0]):
                for dm in ([False, True] if damp is None else [damp]):
                    if (dm and t == 0) or (not pos and 2 in (e, t, c)):
                        continue
                    if restrict and ((e == 1 and (t == 2 or c == 2)) or (e == 2 and t == 2 and c == 1)):
                        continue
                    G.append((e, t, c, dm))
    if not G:
        raise ModelError("Multiplicative parts need positive values. Choose additive parts.")
    R = []
    for i, q in enumerate(G):
        try:
            R.append(Ets(y, s if q[2] else 1, *q, crit=crit))
        except (ModelError, ValueError, np.linalg.LinAlgError):
            pass
        if cb:
            cb((i + 1) / len(G))
    R = [r for r in R if np.isfinite(getattr(r, ic))] or R
    if not R:
        raise ModelError("No exponential smoothing model could be estimated.")
    R.sort(key=lambda r: getattr(r, ic))
    return R[0], R


def etsout(m, H, o, d, R=None, ic="aicc"):
    a, b, g, ph, l0, t0, S0 = m.par
    nm, v = ["α, level"], [a]
    if m.T:
        nm, v = nm + ["β, trend"], v + [b]
    if m.S_:
        nm, v = nm + ["γ, season"], v + [g]
    if m.damp:
        nm, v = nm + ["φ, damping"], v + [ph]
    nm, v = nm + ["First level"] + (["First slope"] if m.T else []), v + [l0] + ([t0] if m.T else [])
    p = []
    if d.show:
        L_, T_, C = m.states()
        c = {"Level": L_}
        if m.T:
            c["Slope" if m.T == 1 else "Growth factor"] = T_
        if m.S_:
            c["Season"] = C
        c["Error" if m.E == 1 else "Relative error"] = m.e
        p = [_tab(nm, v, f"{m.name}: parameters", f"Log likelihood {m.loglik:.2f}; σ = {np.sqrt(m.s2):.4g}."), ("comp", c, "States of the model")]
        if m.S_:
            p.append(("bar", [f"Season {i + 1}" for i in range(m.s)], np.r_[m.S], "Seasonal factors at the end of the sample", ""))
        if R and len(R) > 1:
            p.append(("table", pd.DataFrame([{"Model": r.name, "AICc": r.aicc, "AIC": r.aic, "BIC": r.bic, "One-step RMSE": np.sqrt(np.mean((y_ := r.y - r.f) ** 2)), "One-step MAE": np.mean(np.abs(y_))} for r in R]), "Models that were tried", "The first row is the chosen one. Each letter: error, trend, season; N none, A additive, M multiplicative, d damped."))
    f = m.ahead(H)
    P = m.sim(H, int(o.get("sim", 1000)), d.seed, o.get("boot", False))
    if not np.isfinite(f).all():
        f = np.median(P, 0)
    return Fc(f, paths=P, fit=m.f, k=m.k, label=m.name, parts=p, ll=m.loglik)


SIMO = [I("sim", "Simulated futures", 1000, 200, 20000, "Used for the bands", quick=300, deep=5000, step=500), B("boot", "Draw the shocks from the residuals", False, "Otherwise normal shocks")]


@method("ses", "Simple exponential smoothing", "lin1", [F("a", "α (0: estimated)", 0., 0., 1., step=.05)] + SIMO, ref="Brown (1959); Hyndman et al. (2008)", pk="forecast::ses; statsforecast; Stata tssmooth exponential", desc="A level that follows the series; recent values weigh more",
        when="No trend and no season. The benchmark for short and noisy series.", steps=["Start from a first level.", "Move the level by a share α of each forecast error.", "α and the first level maximise the likelihood.", "The last level is the forecast for every horizon."], eq="ℓ_t = ℓ_{t−1} + α(y_t − ℓ_{t−1}),  ŷ(T+h) = ℓ_T", can=dict(trend=0), sens=("a", [.1, .3, .5, .7, .9]))
def f_ses(y, H, d, o):
    return etsout(Ets(y, 1, 1, 0, 0, False, dict(a=o["a"]) if o["a"] > 0 else None), H, o, d)


def sesopt(y):
    from .fceval import _ses
    f = lambda a: np.mean((y[1:] - _ses(y, a)[0][:-1]) ** 2)
    a = optimize.minimize_scalar(f, bounds=(.001, .999), method="bounded").x
    return a, _ses(y, a)[0][-1]


@method("holt", "Holt linear trend, damped or not", "lin1", [S("dm", "Trend", {"lin": "Linear", "damp": "Damped", "mult": "Exponential"}), S("err", "Error", {1: "Additive", 2: "Multiplicative"})] + SIMO, ref="Holt (1957); Gardner and McKenzie (1985)", pk="forecast::holt; statsforecast; Stata tssmooth hwinters", desc="Level and slope that adapt; the damped form is hard to beat at longer horizons",
        when="A trend without season. Damping protects long horizons.", steps=["Level and slope start from a line through the first values.", "Each error moves the level by α and the slope by β.", "With damping, the slope shrinks by φ each period."], eq="ŷ(T+h) = ℓ_T + (φ + … + φ^h) b_T", sens=("dm", ["lin", "damp"]))
def f_holt(y, H, d, o):
    E = int(o["err"])
    if (E == 2 or o["dm"] == "mult") and (y <= 0).any():
        raise ModelError("Multiplicative errors and exponential trends need positive values.")
    return etsout(Ets(y, 1, E, 2 if o["dm"] == "mult" else 1, 0, o["dm"] == "damp"), H, o, d)


@method("hw", "Holt-Winters", "lin1", [S("sea", "Season", {1: "Additive", 2: "Multiplicative"}), S("dm", "Trend", {"lin": "Linear", "damp": "Damped"}), S("err", "Error", {1: "Additive", 2: "Multiplicative"})] + SIMO, ref="Winters (1960); Hyndman et al. (2008)", pk="forecast::hw; statsforecast; Stata tssmooth shwinters", desc="Level, slope and season, additive or multiplicative, damped or not",
        when="Trend and season. Multiplicative season when the swings grow with the level.", steps=["Seasonal indices from a classical decomposition.", "Each error updates level, slope and the index of its season.", "The smoothing weights maximise the likelihood."], eq="ŷ(T+h) = (ℓ_T + φ_h b_T) · s or + s", can=dict(season=1), minn=10, sens=("sea", [1, 2]))
def f_hw(y, H, d, o):
    if d.s < 2 or len(y) < 2 * d.s + 2:
        raise ModelError("Holt-Winters needs a season and at least two full years.")
    E, c = int(o["err"]), int(o["sea"])
    if 2 in (E, c) and (y <= 0).any():
        raise ModelError("Multiplicative parts need positive values.")
    return etsout(Ets(y, d.s, E, 1, c, o["dm"] == "damp"), H, o, d)


@method("ets", "ETS: all exponential smoothing models", "adv1", [S("E", "Error", {"Z": "Automatic", "1": "Additive", "2": "Multiplicative"}), S("T", "Trend", {"Z": "Automatic", "0": "None", "1": "Additive", "2": "Multiplicative"}), S("S", "Season", {"Z": "Automatic", "0": "None", "1": "Additive", "2": "Multiplicative"}), S("dmp", "Damped trend", {"Z": "Automatic", "y": "Yes", "n": "No"}),
        S("ic", "Criterion", {"aicc": "AICc", "aic": "AIC", "bic": "BIC"}), B("mt", "Multiplicative trends too", False, deep=True), S("crit", "Estimation", {"lik": "Maximum likelihood", "mse": "Squared error", "mae": "Absolute error"})] + SIMO, ref="Hyndman, Koehler, Snyder and Grose (2002); Hyndman et al. (2008)", pk="forecast::ets; smooth::es; statsforecast::AutoETS; statsmodels",
        desc="Thirty state space models of error, trend and season; the best one is chosen by an information criterion", when="The first automatic choice for monthly, quarterly and yearly series.", steps=["List the admissible combinations of error, trend and season.", "Estimate weights and first states of each one by maximum likelihood.", "Keep the smallest criterion.", "Simulate the future for the bands."], eq="y_t = w(x_{t−1}) + r(x_{t−1}) ε_t,  x_t = f(x_{t−1}) + g(x_{t−1}) ε_t", can=dict(season=1), slow=1, sens=("dmp", ["y", "n"]))
def f_ets(y, H, d, o):
    if o["T"] == "2":
        o = o | dict(mt=True)
    m, R = etsall(y, d.s, o["E"], o["T"], o["S"], {"Z": None, "y": True, "n": False}[o["dmp"]] if o["T"] != "0" else False, o["ic"], o["mt"], crit=o["crit"], cb=d.cb)
    return etsout(m, H, o, d, R)
