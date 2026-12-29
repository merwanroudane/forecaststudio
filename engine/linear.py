"""Linear models for one series and for a series with others: AR, ARMA, ARIMA, SARIMA, regression with ARMA errors, transfer functions, distributed lags, VAR, error correction, decomposition.

Developed by Dr Merwan Roudane (merwanroudane920@gmail.com, https://github.com/merwanroudane).
"""
import numpy as np
import pandas as pd
from numba import njit
from . import arima as am
from .base import ModelError
from .fc import B, F, Fc, I, L, METHODS, S, method
from .smooth import _sd, _tab, timex

BJ = "Box and Jenkins (1970)"
IC = {"aicc": "AICc", "aic": "AIC", "bic": "BIC"}


def ints(t, name="Lags"):
    try:
        r = []
        for a in str(t).replace(";", ",").split(","):
            a = a.strip()
            if a:
                u = a.split("-")
                r += list(range(int(u[0]), int(u[-1]) + 1))
        return sorted(set(r))
    except ValueError:
        raise ModelError(f"{name}: write whole numbers with commas, for example 1, 2, 12 or 1-4, 12.")


# ==================================================================== ARIMA family
def arout(m, H, d, o, info=None, Xf=None, label=None):
    mu, se = m.forecast(H, Xf)
    P = am.paths(m, H, Xf, "boot", int(o.get("sim", 1000)), d.seed) if o.get("boot") else None
    p = []
    if d.show:
        b = m.coef()
        v = np.sqrt(np.maximum(np.diag(m.cov()), 0))
        p = [("coef", m.names, b, v, "Coefficients", f"Log likelihood {m.loglik:.2f}, σ² = {m.sigma2:.4g}, AICc {m.aicc:.2f}, BIC {m.bic:.2f}.")]
        if info and info.get("trace"):
            q = sorted(info["trace"], key=lambda t: t.get("exact", t["ic"]))
            T = pd.DataFrame([{"Model": am.label((t["key"][0], t["d"], t["key"][1]), (t["key"][2], t["D"], t["key"][3]), m.s, "constant" if t["key"][4] else ""), info["ic"].upper().replace("AICC", "AICc"): t["ic"]} for t in q if np.isfinite(t["ic"])][:15])
            p.append(("table", T, "Models that were tried", "Smaller is better." + (" The search used a fast criterion; the best models were estimated again by exact likelihood." if info["approx"] else "")))
        p.append(("roots", am.roots(m.phi), am.roots(-m.theta), "Inverse roots of the AR and MA parts"))
        w = m.psi(max(H, 24))
        p.append(("bar", list(range(len(w))), w, "Response of the series to a shock of one", "Periods after the shock"))
        A, C = am.psi(m.phi, np.zeros(0), np.zeros(0), 1), m
        if m.s > 1 or len(m.phi) or len(m.theta):
            p.append(("spec", *spectrum(m.phi, m.theta, m.sigma2), "Spectrum implied by the model"))
    f = m.fitted()
    return Fc(mu, paths=P, sd=None if P is not None else se, fit=f, k=m.npar, label=label or m.label(), parts=p, ll=m.loglik)


def spectrum(phi, th, s2, N=200):
    w = np.linspace(.01, np.pi, N)
    k = lambda c, g: 1 + g * sum(c[j] * np.exp(-1j * w * (j + 1)) for j in range(len(c)))
    return w / (2 * np.pi), s2 / (2 * np.pi) * np.abs(k(th, 1)) ** 2 / np.abs(k(phi, -1)) ** 2


BOOT = [B("boot", "Bands from drawn residuals", False, "Otherwise normal bands"), I("sim", "Simulated futures", 1000, 200, 20000, quick=300, deep=5000, step=500)]
_ST = ["Difference until the series is stationary.", "Choose the orders from the autocorrelations or by a criterion.", "Estimate by conditional least squares, then by exact maximum likelihood.", "Forecast from the state at the end of the sample; the variance adds the squared responses."]


def pq(y, d, o, seas=False, X=None, D=None):
    s = d.s if seas else 1
    P, Q, DD = (o["P"], o["Q"], o["D"]) if seas else (0, 0, 0)
    if len(y) < 3 * s * bool(P + Q + DD) + o["p"] + o["q"] + 5:
        raise ModelError("The sample is too short for these orders.")
    return am.Arima(y, (o["p"], o.get("d", 0), o["q"]), (P, DD, Q), s, X, d.xn if X is not None else (), o["c"]).fit()


@method("arma", "ARMA", "lin1", [I("p", "AR order p", 1, 0, 24), I("q", "MA order q", 1, 0, 24), B("c", "Constant", True)] + BOOT, ref=BJ, pk="stats::arima; statsmodels; Stata arima", desc="Autoregressive moving average of a stationary series", when="A stationary series with short memory: growth rates, returns, spreads.",
        steps=_ST[1:], eq="y_t = c + Σφ_i y_{t−i} + ε_t + Σθ_j ε_{t−j}", can=dict(trend=0), sens=("p", [0, 1, 2, 3, 4]), minn=12)
def f_arma(y, H, d, o):
    return arout(pq(y, d, o), H, d, o)


@method("arima", "ARIMA with chosen orders", "lin1", [I("p", "AR order p", 1, 0, 24), I("d", "Differences d", 1, 0, 2), I("q", "MA order q", 1, 0, 24), B("c", "Constant or drift", True)] + BOOT, ref=BJ, pk="stats::arima, forecast::Arima; statsmodels; Stata arima", desc="Differences, autoregression and moving average, orders set by the reader",
        when="A series with a stochastic trend and no season.", steps=_ST, eq="φ(L)(1−L)^d y_t = c + θ(L) ε_t", sens=("d", [0, 1, 2]), minn=12)
def f_arima(y, H, d, o):
    return arout(pq(y, d, o), H, d, o)


@method("sarima", "Seasonal ARIMA with chosen orders", "lin1", [I("p", "AR order p", 1, 0, 12), I("d", "Differences d", 1, 0, 2), I("q", "MA order q", 1, 0, 12), I("P", "Seasonal AR P", 0, 0, 3), I("D", "Seasonal differences D", 1, 0, 1), I("Q", "Seasonal MA Q", 1, 0, 3), B("c", "Constant or drift", False)] + BOOT, ref=BJ, pk="forecast::Arima; statsmodels SARIMAX; Stata arima, sarima()", desc="The airline model and all its relatives",
        when="Season that changes slowly, with trend.", steps=_ST, eq="φ(L)Φ(L^s)(1−L)^d(1−L^s)^D y_t = θ(L)Θ(L^s) ε_t", can=dict(season=1), sens=("D", [0, 1]), minn=20)
def f_sarima(y, H, d, o):
    return arout(pq(y, d, o, d.s > 1) if d.s > 1 else pq(y, d, o), H, d, o)


AUTO = [S("ic", "Criterion", IC), S("test", "Unit root test for d", am.UR), S("st", "Rule for the seasonal difference", am.SR), I("mxp", "Largest p and q", 5, 1, 12, quick=3), B("full", "Search all combinations", False, "Otherwise the stepwise search", deep=False), S("dset", "Differences d", {"auto": "By the test", "0": "0", "1": "1", "2": "2"})]


def auto(y, d, o, X=None, s=None):
    s = d.s if s is None else s
    if s > 24:
        s = 1
    return am.auto(y, s, X, d.xn if X is not None else (), d=None if o["dset"] == "auto" else int(o["dset"]), mxp=o["mxp"], mxq=o["mxp"], ic=o["ic"], test=o["test"], seastest=o["st"], stepwise=not o["full"], cb=d.cb)


@method("autoarima", "Automatic ARIMA", "lin1", AUTO + BOOT, ref="Hyndman and Khandakar (2008)", pk="forecast::auto.arima; pmdarima; statsforecast::AutoARIMA", desc="Unit root tests choose the differences, an information criterion chooses the orders", when="The first ARIMA to try. Works for series with and without season.", slow=1,
        steps=["Test for seasonal and ordinary unit roots.", "Estimate a few starting models and move to better neighbours.", "Estimate the best models again by exact likelihood.", "Forecast with the chosen one."], eq="min AICc over (p, q, P, Q, constant)", can=dict(season=1), minn=12, sens=("ic", ["aicc", "aic", "bic"]))
def f_autoarima(y, H, d, o):
    if np.ptp(y) == 0:
        return Fc(np.full(H, y[-1]), sd=np.zeros(H), fit=y.copy(), k=1, label="constant")
    m, info = auto(y, d, o)
    return arout(m, H, d, o, info)


@method("subset", "Subset ARIMA", "lin1", [L("ar", "AR lags kept", "1, 12"), L("ma", "MA lags kept", ""), I("d", "Differences d", 1, 0, 2), I("D", "Seasonal differences D", 0, 0, 1), B("c", "Constant or drift", True)] + BOOT, ref="Box and Jenkins (1970); McLeod and Zhang (2006)", pk="stats::arima(fixed); FitAR; Stata arima, ar(1 12)", desc="Only the lags that matter", when="Isolated lags are significant, for example 1 and 12.",
        steps=_ST, eq="y_t = c + Σ_{i∈A} φ_i y_{t−i} + ε_t + Σ_{j∈M} θ_j ε_{t−j}", can=dict(season=1), minn=20)
def f_subset(y, H, d, o):
    a, b = ints(o["ar"], "AR lags"), ints(o["ma"], "MA lags")
    if max(a + b + [0]) > len(y) // 3:
        raise ModelError("A lag is too long for the sample.")
    m = am.Arima(y, (max(a or [0]), o["d"], max(b or [0])), (0, o["D"], 0), d.s, None, (), o["c"], arlags=a, malags=b).fit()
    return arout(m, H, d, o, label=f"AR lags {o['ar'] or 'none'}; MA lags {o['ma'] or 'none'}; d = {o['d']}")


@method("arimax", "Regression with ARIMA errors (ARIMAX)", "lin1", AUTO + BOOT, ref="Pankratz (1991); Hyndman and Athanasopoulos (2021), chapter 10", pk="forecast::auto.arima(xreg); statsmodels SARIMAX; Stata arima", desc="Predictors with an ARIMA model for what they leave", x=2, slow=1,
        when="Predictors with known or well forecast future values.", steps=["Regress the series on the predictors.", "Choose an ARIMA model for the errors.", "Estimate both together.", "Forecast the predictors, or enter their future, and add the forecast of the errors."], eq="y_t = x_t'β + u_t,  u_t ~ ARIMA", can=dict(season=1), minn=20)
def f_arimax(y, H, d, o):
    m, info = auto(y, d, o, d.X)
    return arout(m, H, d, o, info, d.Xf)


@method("dhr", "Dynamic harmonic regression", "lin1", [I("K", "Fourier pairs", 0, 0, 26, "0 chooses the number by the criterion"), L("per", "Season lengths", "", "Empty uses the season above; for several seasons write for example 7, 365.25")] + AUTO[:2] + [AUTO[3]] + BOOT, ref="Young, Pedregal and Tych (1999); Hyndman and Athanasopoulos (2021)", pk="forecast::auto.arima(xreg = fourier())", desc="Fourier terms for one or several long seasons, ARIMA for the rest", x=1, slow=1,
        when="Long seasons (weekly, daily, hourly data), where seasonal ARIMA is not possible.", steps=["Build sine and cosine terms for each season.", "Choose their number by the criterion.", "ARIMA errors without seasonal part.", "Extend the waves into the future."], eq="y_t = Σ_k [a_k sin(2πkt/s) + b_k cos(2πkt/s)] + u_t", can=dict(season=1), minn=24, sens=("K", [1, 2, 3, 4]))
def f_dhr(y, H, d, o):
    try:
        S_ = [float(a) for a in o["per"].split(",") if a.strip()] or [float(d.s)]
    except ValueError:
        raise ModelError("Season lengths: write numbers with commas.")
    S_ = [s for s in S_ if s > 1 and s < len(y) / 1.5]
    n = len(y)
    if not S_:
        raise ModelError("Choose a season length above one that is shorter than the sample.")

    def fx(K, a, b):
        t = np.arange(a, b, dtype=float)
        C, nm = [], []
        for s in S_:
            for k in range(1, min(K, int(s // 2)) + 1):
                C.append(np.sin(2 * np.pi * k * t / s))
                nm.append(f"sin {k}, period {s:g}")
                if 2 * k != s:
                    C.append(np.cos(2 * np.pi * k * t / s))
                    nm.append(f"cos {k}, period {s:g}")
        return np.column_stack(C), nm
    top = int(max(S_) // 2)
    Ks = [o["K"]] if o["K"] else list(range(1, min(top, 6 if n < 150 else 8, max(1, n // 12)) + 1))
    best, R = None, []
    a = dict(dset="auto", st="seas", full=False) | o
    for i, K in enumerate(Ks):
        X, nm = fx(K, 0, n)
        Xf = fx(K, n, n + H)[0]
        if d.X is not None and d.X.shape[1]:
            X, Xf, nm = np.column_stack([X, d.X]), np.column_stack([Xf, d.Xf]), nm + d.xn
        try:
            m, info = am.auto(y, 1, X, nm, mxp=o["mxp"], mxq=o["mxp"], ic=o["ic"], test=o["test"])
        except (ModelError, np.linalg.LinAlgError):
            continue
        v = getattr(m, o["ic"]) + (0 if best is None or m.order[1] == best[1].order[1] else 0)
        R.append((K, v, m.label()))
        if best is None or v < best[0]:
            best = (v, m, info, Xf, K)
        d.cb((i + 1) / len(Ks))
    if best is None:
        raise ModelError("No model could be estimated with these waves.")
    r = arout(best[1], H, d, o, best[2], best[3], f"{best[4]} Fourier pairs, {best[1].label()}")
    if d.show and len(R) > 1:
        r.parts.insert(0, ("table", pd.DataFrame(R, columns=["Fourier pairs", IC[o["ic"]], "Model of the errors"]), "How many waves", "Smaller is better."))
    return r


# ==================================================================== autoregressions and distributed lags by regression
@njit(cache=True)
def _rec(y, lg, ph, det, Z):
    n, H = len(y), Z.shape[1]
    out = np.empty(Z.shape)
    m = lg.max() if len(lg) else 0
    for b in range(Z.shape[0]):
        for h in range(H):
            v = det[h] + Z[b, h]
            for j in range(len(lg)):
                k = h - lg[j]
                v += ph[j] * (out[b, k] if k >= 0 else y[n + k])
            out[b, h] = v
    return out


def recur(y, lags, phi, det, H, N=0, e=None, sd=None, rng=None):
    lg, ph = np.asarray(lags, np.int64), np.asarray(phi, float)
    f = _rec(y, lg, ph, det, np.zeros((1, H)))[0]
    if not N:
        return f, None
    Z = rng.choice(e, (N, H)) if e is not None else rng.normal(0, sd, (N, H))
    return f, _rec(y, lg, ph, det, Z)


def burg(x, p):
    f, b, a = x[1:].copy(), x[:-1].copy(), np.zeros(0)
    for m in range(p):
        k = 2 * (f @ b) / (f @ f + b @ b)
        a = np.r_[a - k * a[::-1], k]
        f, b = (f - k * b)[1:], (b - k * f)[:-1]
    return a


def arfit(y, p, how, det):
    """Coefficients of an autoregression: deterministic terms first, then lags."""
    n = len(y)
    Q = np.column_stack([det[p:n]] + [y[p - i:n - i] for i in range(1, p + 1)])
    b = np.linalg.lstsq(Q, y[p:], rcond=None)[0]
    k = det.shape[1]
    if how in ("yw", "burg") and p:
        g = np.linalg.lstsq(det[:n], y, rcond=None)[0]
        x = y - det[:n] @ g
        if how == "yw":
            from scipy.linalg import solve_toeplitz
            r = np.array([x[j:] @ x[:n - j] for j in range(p + 1)]) / n
            a = solve_toeplitz(r[:-1], r[1:])
        else:
            a = burg(x, p)
        Y = y[p:] - Q[:, k:] @ a
        b = np.r_[np.linalg.lstsq(det[p:n], Y, rcond=None)[0], a]
    elif how in ("huber", "lad"):
        for _ in range(60):
            e = y[p:] - Q @ b
            s = np.median(np.abs(e)) / .6745 + 1e-12
            w = np.minimum(1, 1.345 * s / np.maximum(np.abs(e), 1e-12)) if how == "huber" else 1 / np.maximum(np.abs(e), 1e-4 * s)
            b1 = np.linalg.lstsq(Q * np.sqrt(w)[:, None], y[p:] * np.sqrt(w), rcond=None)[0]
            if np.abs(b1 - b).max() < 1e-8 * (1 + np.abs(b).max()):
                break
            b = b1
    return b, Q


def dets(n0, n1, s, trend, sea):
    X, nm = timex(n0, n1, s, int(trend), "dum" if sea and s > 1 else "no", 1)
    return X, nm


@method("ar", "Autoregression AR(p)", "lin1", [I("p", "Lags", 0, 0, 60, "0 chooses the number by the criterion"), S("ic", "Criterion", IC), S("est", "Estimation", {"ols": "Least squares", "yw": "Yule-Walker", "burg": "Burg", "huber": "Robust (Huber)", "lad": "Least absolute deviations", "bc": "Least squares with bootstrap bias correction"}), S("d", "Differences", {"auto": "By a unit root test", "0": "None", "1": "First"}), B("tr", "Linear trend", False), B("sea", "Seasonal dummies", False)] + BOOT,
        ref="Yule (1927); Burg (1975); Kilian (1998)", pk="stats::ar; statsmodels AutoReg; FitAR", desc="Own lags only, with six ways to estimate them", when="The standard benchmark in macroeconomic forecasting.", steps=["Difference if a unit root is found.", "Choose the lags by the criterion on a common sample.", "Estimate; correct the bias of small samples if asked.", "Forecast step by step."],
        eq="y_t = c + φ₁y_{t−1} + … + φ_p y_{t−p} + ε_t", can=dict(season=1), sens=("p", [1, 2, 3, 4, 6]), minn=12)
def f_ar(y, H, d, o):
    dd = am.ndiffs(y, "kpss", False, .05, 1)[0] if o["d"] == "auto" else int(o["d"])
    z = np.diff(y) if dd else y
    n = len(z)
    D, nm = dets(dd, dd + n + H, d.s, o["tr"], o["sea"])
    mx = o["p"] or max(1, min(int(10 * np.log10(n)), n // 4, 24))
    if n - 2 * mx - D.shape[1] < 3:
        raise ModelError("Too many lags for this sample.")
    p = o["p"]
    T = []
    if not p:
        for q in range(0, mx + 1):
            Q = np.column_stack([D[mx:n]] + [z[mx - i:n - i] for i in range(1, q + 1)])
            e = z[mx:] - Q @ np.linalg.lstsq(Q, z[mx:], rcond=None)[0]
            N, k = len(e), Q.shape[1] + 1
            a = N * np.log(e @ e / N) + 2 * k
            T.append((q, {"aic": a, "aicc": a + 2 * k * (k + 1) / max(N - k - 1, 1), "bic": a + k * (np.log(N) - 2)}[o["ic"]]))
        p = min(T, key=lambda r: r[1])[0]
    est = "ols" if o["est"] == "bc" else o["est"]
    b, Q = arfit(z, p, est, D[:n])
    k = D.shape[1]
    e = z[p:] - Q @ b
    r = d.rng()
    if o["est"] == "bc" and p:
        S_ = np.zeros(len(b))
        for _ in range(200):
            zz = recur(z[:p], range(1, p + 1), b[k:], D[p:n] @ b[:k], n - p, 1, e - e.mean(), rng=r)[1][0]
            S_ += arfit(np.r_[z[:p], zz], p, "ols", D[:n])[0]
        bias = S_ / 200 - b
        g = 1.
        while g > 0:                                         # the corrected model must stay stationary
            c = b[k:] - g * bias[k:]
            if np.abs(np.roots(np.r_[1, -c])).max(initial=0) < 1:
                break
            g -= .02
        Y = z[p:] - Q[:, k:] @ c
        b = np.r_[np.linalg.lstsq(D[p:n], Y, rcond=None)[0], c]
        e = z[p:] - Q @ b
    s = np.sqrt(e @ e / max(len(e) - len(b), 1))
    f, P = recur(z, range(1, p + 1), b[k:], D[n:] @ b[:k], H, int(o["sim"]), e - e.mean() if o["boot"] else None, s, r)
    fit = np.r_[np.full(p, np.nan), Q @ b]
    if dd:
        f, P, fit = y[-1] + np.cumsum(f), y[-1] + np.cumsum(P, 1), np.r_[np.nan, y[:-1] + fit]
    V = np.sqrt(np.maximum(np.diag(np.linalg.pinv(Q.T @ Q)) * s * s, 0))
    pt = [("coef", nm + [f"Lag {i}" for i in range(1, p + 1)], b, V, "Coefficients", ("In first differences. " if dd else "") + f"σ = {s:.4g}.")]
    if T:
        pt.append(("line", [t[0] for t in T], [t[1] for t in T], "Criterion by number of lags", "Lags", IC[o["ic"]]))
    if p:
        pt.append(("roots", am.roots(b[k:]), np.zeros(0), "Inverse roots"))
    return Fc(f, paths=P, fit=fit, k=len(b) + 1, label=f"AR({p}){' in differences' if dd else ''}", parts=pt)


class Adl:
    """Regression on deterministic terms, own lags and lags of the predictors."""

    def __init__(self, y, X, D, own, xl, extra=None):
        n = len(y)
        self.m = m = max([max(own or [0])] + [max(l or [0]) for l in xl])
        self.own, self.xl, self.kd = own, xl, D.shape[1]
        C = [D[m:n]] + [y[m - i:n - i] for i in own] + [X[m - i:n - i, j] for j, l in enumerate(xl) for i in l]
        self.Q = np.column_stack(C)
        if self.Q.shape[1] >= n - m - 2:
            raise ModelError("More coefficients than the sample allows. Use fewer lags or predictors.")
        self.Y = y[m:]
        self.b = np.linalg.lstsq(self.Q, self.Y, rcond=None)[0]
        self.e = self.Y - self.Q @ self.b
        N, k = len(self.e), self.Q.shape[1]
        self.s = np.sqrt(self.e @ self.e / max(N - k, 1))
        a = N * np.log(max(self.e @ self.e / N, 1e-300)) + 2 * (k + 1)
        self.ic = dict(aic=a, aicc=a + 2 * (k + 1) * (k + 2) / max(N - k - 2, 1), bic=a + (k + 1) * (np.log(N) - 2))
        self.n, self.X = n, X

    def det(self, D, Xf, H):
        """Everything except the own lags, for the future."""
        Z = np.vstack([self.X, Xf]) if self.X.shape[1] else np.zeros((self.n + H, 0))
        v = D[self.n:self.n + H] @ self.b[:self.kd]
        k = self.kd + len(self.own)
        for j, l in enumerate(self.xl):
            for i in l:
                v = v + self.b[k] * Z[self.n - i:self.n - i + H, j]
                k += 1
        return v


@method("adl", "Autoregressive distributed lags for forecasting", "lin1", [I("p", "Largest own lag", 4, 0, 24, quick=2), I("q", "Largest lag of the predictors", 4, 0, 24, quick=2), S("ic", "Criterion", IC, "bic"), S("cur", "Predictors enter", {"lag": "With past values only", "now": "With the current value too"}), S("d", "Differences", {"0": "Levels", "1": "First differences", "g": "Series only"}), B("tr", "Linear trend", False), B("sea", "Seasonal dummies", False)] + BOOT,
        ref="Pesaran and Shin (1999); Stock and Watson (2003)", pk="dynlm, ARDL; statsmodels ARDL; Stata ardl", desc="Own lags and lags of other series; each lag length chosen by the criterion", x=2, when="A few leading indicators for one target.", steps=["Choose the lag of every variable by the criterion, one after the other, until nothing changes.", "Least squares.", "Forecast step by step; the future of the predictors is entered or forecast."],
        eq="y_t = c + Σφ_i y_{t−i} + Σ_j Σ_k β_{jk} x_{j,t−k} + ε_t", can=dict(season=1), minn=20, sens=("cur", ["lag", "now"]))
def f_adl(y, H, d, o):
    dd = o["d"]
    z = np.diff(y) if dd != "0" else y
    X, Xf = d.X, d.Xf
    if dd == "1":
        A = np.vstack([X, Xf])
        A = np.diff(A, axis=0)
        X, Xf = A[:len(z)], A[len(z):]
    elif dd == "g":
        X = X[1:]
    off = int(dd != "0")
    n, K = len(z), X.shape[1]
    D, nm = dets(off, off + n + H, d.s, o["tr"], o["sea"])
    lo = 0 if o["cur"] == "now" else 1
    mxl = max(o["p"], o["q"])
    w = [min(1, o["p"])] + [min(max(lo, 1), o["q"])] * K
    mk = lambda w, cut=0: Adl(z[cut:], X[cut:], D[cut:], list(range(1, w[0] + 1)), [list(range(lo, q + 1)) for q in w[1:]])

    def val(w):
        try:
            return mk(w, mxl - max([w[0]] + [q for q in w[1:]] + [0])).ic[o["ic"]]
        except ModelError:
            return np.inf
    best = val(w)
    for _ in range(8):
        w0 = list(w)
        for j in range(K + 1):
            c = [(val(w[:j] + [q] + w[j + 1:]), q) for q in range(0 if j == 0 else lo - 1, (o["p"] if j == 0 else o["q"]) + 1)]
            w[j] = min(c)[1]
        if w == w0:
            break
    m = mk(w)
    r = d.rng()
    f, P = recur(z, m.own, m.b[m.kd:m.kd + len(m.own)], m.det(D, Xf, H), H, int(o["sim"]), m.e - m.e.mean() if o["boot"] else None, m.s, r)
    fit = np.r_[np.full(m.m, np.nan), m.Y - m.e]
    if off:
        f, P, fit = y[-1] + np.cumsum(f), y[-1] + np.cumsum(P, 1), np.r_[np.nan, y[:-1] + fit]
    pre = "Change of " if dd == "1" else ""
    nn = nm + [f"Own lag {i}" for i in m.own] + [f"{pre}{x}, lag {i}" if i else f"{pre}{x}" for x, l in zip(d.xn, m.xl) for i in l]
    V = np.sqrt(np.maximum(np.diag(np.linalg.pinv(m.Q.T @ m.Q)), 0)) * m.s
    pt = [("coef", nn, m.b, V, "Coefficients", f"σ = {m.s:.4g}; R² = {1 - m.e @ m.e / ((m.Y - m.Y.mean()) @ (m.Y - m.Y.mean())):.3f}."),
          ("table", pd.DataFrame({"Variable": ["Own lags"] + d.xn, "Lags chosen": [str(w[0])] + [f"{lo} to {q}" if q >= lo else "none" for q in w[1:]]}), "Lag lengths", "")]
    a = 1 - m.b[m.kd:m.kd + len(m.own)].sum()
    if K and abs(a) > .02:
        k, L_ = m.kd + len(m.own), []
        for x, l in zip(d.xn, m.xl):
            L_.append((x, m.b[k:k + len(l)].sum() / a))
            k += len(l)
        pt.append(("bar", [q[0] for q in L_], [q[1] for q in L_], "Long-run effect of one unit of each predictor", ""))
    return Fc(f, paths=P, fit=fit, k=len(m.b) + 1, label=f"ADL({', '.join(map(str, w))}){' in differences' if off else ''}", parts=pt)


def almon(q, g):
    k = np.arange(q + 1.) / max(q, 1)
    return np.column_stack([k ** j for j in range(g + 1)])


@method("dlag", "Distributed lags: free, Almon, Koyck", "lin1", [I("q", "Largest lag", 6, 1, 36, quick=4), S("sh", "Shape of the lags", {"free": "Free", "almon": "Almon polynomial", "koyck": "Koyck (geometric)"}), I("g", "Degree of the polynomial", 2, 1, 4), B("ar", "Autoregressive error", True), B("tr", "Linear trend", False), B("sea", "Seasonal dummies", False)], ref="Koyck (1954); Almon (1965)", pk="dLagM; Stata", desc="The effect of a predictor spread over several periods", x=2, when="The series follows a predictor with delay and has little memory of its own.",
        steps=["Build the lags of every predictor.", "Restrict their shape: free, polynomial or geometric.", "Least squares, with an AR(1) error if asked.", "Forecast from the past and future of the predictors."], eq="y_t = c + Σ_k β_k x_{t−k} + u_t", minn=20)
def f_dlag(y, H, d, o):
    n, q = len(y), o["q"]
    Z = np.vstack([d.X, d.Xf])
    K = Z.shape[1]
    D, nm = dets(0, n + H, d.s, o["tr"], o["sea"])
    LG = [np.column_stack([np.r_[np.full(i, np.nan), Z[:n + H - i, j]] for i in range(q + 1)]) for j in range(K)]

    def build(lam=None):
        if o["sh"] == "free":
            return LG, [np.eye(q + 1)] * K
        M = almon(q, min(o["g"], q)) if o["sh"] == "almon" else (lam ** np.arange(q + 1.))[:, None]
        return [l @ M for l in LG], [M] * K

    def fit(lam=None):
        G, M = build(lam)
        A = np.column_stack([D] + G)
        if A.shape[1] >= n - q - 3:
            raise ModelError("Too many lags for this sample. Choose fewer lags or a polynomial shape.")
        rho, b = 0., None
        t = np.arange(q, n)
        for _ in range(25 if o["ar"] else 1):
            Yt, At = y[t[1:]] - rho * y[t[:-1]], A[t[1:]] - rho * A[t[:-1]]
            b = np.linalg.lstsq(At, Yt, rcond=None)[0]
            u = y[t] - A[t] @ b
            r = float(np.clip(u[1:] @ u[:-1] / max(u[:-1] @ u[:-1], 1e-300), -.98, .98)) if o["ar"] else 0.
            if abs(r - rho) < 1e-6:
                break
            rho = r
        e = Yt - At @ b
        return e @ e, b, rho, u, e, A, M, At
    lam = None
    if o["sh"] == "koyck":
        g = np.linspace(.05, .97, 47)
        lam = g[int(np.argmin([fit(l)[0] for l in g]))]
    ss, b, rho, u, e, A, M, At = fit(lam)
    h = np.arange(1, H + 1)
    f = A[n:] @ b + rho ** h * u[-1]
    s2 = ss / max(len(e) - len(b), 1)
    fit_ = np.r_[np.full(q, np.nan), y[q:] - u]
    if rho:
        fit_[q + 1:] += rho * u[:-1]
        fit_[q] = np.nan
    pt, k = [], D.shape[1]
    W = {}
    for j in range(K):
        g = M[j].shape[1]
        W[d.xn[j]] = M[j] @ b[k:k + g]
        k += g
    pt.append(("lines0", W, "Weights by lag", "Lag", "The sum is the effect in the long run."))
    pt.append(("table", pd.DataFrame([{"Predictor": x, "Effect at once": w[0], "Effect in the long run": w.sum(), "Mean lag": (np.arange(q + 1) @ w) / w.sum() if abs(w.sum()) > 1e-12 else np.nan} for x, w in W.items()]), "Effects of the predictors", (f"λ = {lam:.2f}. " if lam else "") + f"ρ of the error = {rho:.3f}."))
    return Fc(f, sd=np.sqrt(s2 * (np.cumsum(rho ** (2 * np.arange(H))) if rho else np.ones(H))), fit=fit_, k=len(b) + 1 + bool(rho), parts=pt, label={"free": "Free lags", "almon": "Almon lags", "koyck": "Koyck lags"}[o["sh"]])


@method("tfn", "Transfer function (Box-Jenkins)", "lin1", [I("b", "Delay b", 0, 0, 24), I("sn", "Numerator order", 1, 0, 6), I("rn", "Denominator order", 1, 0, 2), I("p", "Noise: p", 1, 0, 5), I("dn", "Noise: d", 0, 0, 1), I("q", "Noise: q", 0, 0, 5)], ref=BJ, pk="TSA::arimax, MTS::tfm; SAS ARIMA; EViews", desc="Dynamic response with few coefficients, ARIMA noise", x=2, slow=1, when="One or two inputs whose effect builds up and fades.", steps=["Set the delay and the orders of the response.", "Estimate the response with the noise model.", "Forecast the inputs and the noise."],
        eq="y_t = c + ω(L)/δ(L) x_{t−b} + n_t,  n_t ~ ARIMA", minn=30)
def f_tfn(y, H, d, o):
    from .tfm import Transfer
    if d.X.shape[1] > 3:
        raise ModelError("Choose at most three inputs for a transfer function.")
    inp = [dict(u=d.X[:, j], b=o["b"], s=o["sn"], r=o["rn"], name=d.xn[j]) for j in range(d.X.shape[1])]
    m = Transfer(y, (o["p"], o["dn"], o["q"]), (0, 0, 0), 1, inp).fit()
    f, se = m.forecast(H, None, d.Xf)
    c = m.coef()
    pt = []
    if d.show:
        V = np.sqrt(np.maximum(np.diag(m.cov()), 0))
        nm = m.names + ([] if len(m.names) == len(c) else m.dn)
        pt = [("coef", nm, c, V[:len(c)], "Coefficients", f"AICc {m.aicc:.2f}; σ² = {m.sigma2:.4g}.")]
    return Fc(f, sd=se, fit=m.fitted(), k=m.npar, label=f"b = {o['b']}, s = {o['sn']}, r = {o['rn']}; noise ({o['p']},{o['dn']},{o['q']})", parts=pt, ll=m.loglik)


# ==================================================================== systems
def varfit(Y, p, D, lam=None):
    n, K = Y.shape
    Q = np.column_stack([D[p:n]] + [Y[p - i:n - i] for i in range(1, p + 1)])
    if Q.shape[1] >= n - p - 1:
        raise ModelError("Too many coefficients for the sample. Use fewer lags or series.")
    B_ = np.linalg.lstsq(Q, Y[p:], rcond=None)[0]
    E = Y[p:] - Q @ B_
    return B_, E, Q


def varpaths(Y, p, B_, Df, H, C, N, rng, E=None):
    """Simulated futures (N x H x K) and the path without shocks."""
    K, k = Y.shape[1], Df.shape[1]

    def go(Z):
        P = np.empty(Z.shape)
        h0 = [np.repeat(Y[-i][None], len(Z), 0) for i in range(1, p + 1)]
        for h in range(H):
            v = Df[h] @ B_[:k] + sum(h0[i] @ B_[k + i * K:k + (i + 1) * K] for i in range(p)) + Z[:, h]
            P[:, h] = v
            h0 = [v] + h0[:-1]
        return P
    f = go(np.zeros((1, H, K)))[0]
    if not N:
        return f, None
    Z = rng.standard_normal((N, H, K)) @ C.T if E is None else E[rng.integers(0, len(E), (N, H))]
    return f, go(Z)


def varic(Y, mx, D, ic):
    T = []
    n, K = Y.shape
    for p in range(1, mx + 1):
        try:
            Q = np.column_stack([D[mx:n]] + [Y[mx - i:n - i] for i in range(1, p + 1)])
            if Q.shape[1] >= n - mx - K:
                break
            E = Y[mx:] - Q @ np.linalg.lstsq(Q, Y[mx:], rcond=None)[0]
        except np.linalg.LinAlgError:
            break
        N, k = len(E), Q.shape[1] * K
        l = np.linalg.slogdet(E.T @ E / N)[1]
        T.append((p, l + 2 * k / N, l + np.log(N) * k / N, l + 2 * np.log(np.log(N)) * k / N, l + (2 * k / N if N - Q.shape[1] - K - 1 <= 0 else 2 * k / max(N - Q.shape[1] - K - 1, 1))))
    if not T:
        raise ModelError("The sample is too short for a system of this size.")
    j = {"aic": 1, "bic": 2, "hq": 3, "aicc": 4}[ic]
    return min(T, key=lambda t: t[j])[0], T


VO = [I("p", "Lags", 0, 0, 24, "0 chooses the number by the criterion"), S("ic", "Criterion", {"bic": "BIC", "aicc": "AICc", "aic": "AIC", "hq": "Hannan-Quinn"}), S("d", "Series enter", {"0": "In levels", "1": "In first differences", "auto": "By unit root tests"}), B("tr", "Linear trend", False), B("sea", "Seasonal dummies", False)] + BOOT


def system(y, d, o):
    """Target first, then the companions; differences for all when asked."""
    Y = np.column_stack([y, d.X])
    if o["d"] == "auto":
        df = sum(am.ndiffs(Y[:, j], "kpss", False, .05, 1)[0] for j in range(Y.shape[1])) * 2 > Y.shape[1]
    else:
        df = o["d"] == "1"
    return Y, np.diff(Y, axis=0) if df else Y, df


@method("var", "Vector autoregression", "lin1", VO, ref="Sims (1980)", pk="vars; statsmodels VAR; Stata var", desc="Every series explains every other one; all are forecast together", x=2, tags="sys", when="A small group of related series, all of which must be forecast.", steps=["Choose levels or differences and the number of lags.", "Least squares, equation by equation.", "Forecast all series step by step.", "Simulated joint shocks give the bands."], eq="Y_t = c + A₁Y_{t−1} + … + A_pY_{t−p} + ε_t", can=dict(season=1), minn=20, sens=("p", [1, 2, 3, 4]))
def f_var(y, H, d, o):
    Y0, Y, df = system(y, d, o)
    n, K = Y.shape
    D, nm = dets(int(df), int(df) + n + H, d.s, o["tr"], o["sea"])
    T = None
    p = o["p"]
    if not p:
        p, T = varic(Y, max(1, min(12 if n > 100 else 8, (n - 5) // (K + 3) // 2)), D, o["ic"])
    B_, E, Q = varfit(Y, p, D[:n])
    k = D.shape[1]
    Sg = E.T @ E / max(len(E) - Q.shape[1], 1)
    C = np.linalg.cholesky(Sg + 1e-12 * np.trace(Sg) * np.eye(K))
    f, P = varpaths(Y, p, B_, D[n:], H, C, int(o["sim"]), d.rng(), E - E.mean(0) if o["boot"] else None)
    fit = np.r_[np.full(p, np.nan), (Q @ B_)[:, 0]]
    allf = Y0[-1] + np.cumsum(f, 0) if df else f
    Pa = Y0[-1] + np.cumsum(P, 1) if df else P
    if df:
        fit = np.r_[np.nan, y[:-1] + fit]
    pt = []
    if d.show:
        names = ["Target"] + d.xn
        V = np.sqrt(np.outer(np.diag(np.linalg.pinv(Q.T @ Q)), np.diag(Sg)))
        pt.append(("coef", nm + [f"{v}, lag {i}" for i in range(1, p + 1) for v in names], B_[:, 0], V[:, 0], "Equation of the target", "In first differences." if df else "In levels."))
        if T:
            pt.append(("table", pd.DataFrame(T, columns=["Lags", "AIC", "BIC", "Hannan-Quinn", "AICc"]), "Number of lags", "Smaller is better."))
        A = np.zeros((K * p, K * p))
        A[:K] = np.hstack([B_[k + i * K:k + (i + 1) * K].T for i in range(p)])
        if p > 1:
            A[K:, :-K] = np.eye(K * (p - 1))
        pt.append(("roots", np.linalg.eigvals(A), np.zeros(0), "Roots of the system"))
        # what the variance of the forecast error is made of
        M, W, Ph = np.eye(K * p), np.zeros((H, K)), []
        for h in range(H):
            W[h] = (M[:K, :K] @ C)[0] ** 2
            M = M @ A
        if not df:
            W = np.cumsum(W, 0)
        else:
            M, R = np.eye(K * p), np.zeros((K, K))
            for h in range(H):
                R = R + M[:K, :K]
                W[h] = (R @ C)[0] ** 2
                M = M @ A
            W = np.cumsum(W, 0)
        pt.append(("stack", names, 100 * W / W.sum(1, keepdims=True), "Where the forecast error of the target comes from, %", "Shocks in the order of the list."))
        pt.append(("others", names[1:], Y0[:, 1:], allf[:, 1:], np.quantile(Pa[:, :, 1:], [.025, .975], axis=0), "Forecasts of the companion series"))
    return Fc(allf[:, 0], paths=Pa[:, :, 0], fit=fit, k=Q.shape[1] + 1, label=f"VAR({p}), {K} series{', differences' if df else ''}", parts=pt)


@method("ecm", "Error correction, single equation", "lin1", [I("p", "Lagged changes", 1, 0, 8), S("est", "Long run by", {"eg": "Engle-Granger, least squares", "dols": "Dynamic least squares", "one": "One step"}), B("tr", "Trend in the long run", False), B("sea", "Seasonal dummies", False)] + BOOT, ref="Engle and Granger (1987); Stock and Watson (1993)", pk="ecm; statsmodels; Stata", desc="Short-run changes with a pull to the long-run relation", x=2, when="The series and its predictors are cointegrated.",
        steps=["Estimate the long-run relation.", "Regress the change on lagged changes and on the past gap.", "Forecast with the future of the predictors; the gap closes over time."], eq="Δy_t = c + α(y_{t−1} − β'x_{t−1}) + Σγ_iΔy_{t−i} + Σδ_i'Δx_{t−i} + ε_t", minn=25)
def f_ecm(y, H, d, o):
    n, K, p = len(y), d.X.shape[1], o["p"]
    Z = np.vstack([d.X, d.Xf])
    D, nm = dets(0, n + H, d.s, False, o["sea"])
    LR = np.column_stack([np.ones(n + H), Z] + ([np.arange(n + H) / 100.] if o["tr"] else []))
    dx = np.vstack([np.zeros((1, K)), np.diff(Z, axis=0)])
    dy = np.r_[0, np.diff(y)]
    if o["est"] == "one":
        t = np.arange(p + 1, n)
        A = np.column_stack([D[t], y[t - 1], LR[t - 1, 1:]] + [dy[t - i] for i in range(1, p + 1)] + [dx[t - i] for i in range(0, p + 1)])
        g = np.linalg.lstsq(A, dy[t], rcond=None)[0]
        a = g[D.shape[1]]
        if a >= -1e-3:
            raise ModelError("The one-step equation shows no pull to a long-run relation. Use another estimator or a model in differences.")
        be = np.r_[0, -g[D.shape[1] + 1:D.shape[1] + LR.shape[1]] / a]
    else:
        W = LR[:n]
        t = np.arange(n)
        if o["est"] == "dols":
            t = np.arange(3, n - 2)
            W = np.column_stack([LR[t]] + [dx[t + i] for i in range(-2, 3)])
        be = np.linalg.lstsq(W[:] if o["est"] == "eg" else W, y[t], rcond=None)[0][:LR.shape[1]]
    eq = LR @ be
    gap = y - eq[:n]
    if o["est"] == "one":
        be[0] = gap.mean()
        eq, gap = eq + be[0], gap - be[0]
    t = np.arange(p + 1, n)
    A = np.column_stack([D[t], gap[t - 1]] + [dy[t - i] for i in range(1, p + 1)] + [dx[t - i] for i in range(0, p + 1)])
    if A.shape[1] >= len(t) - 2:
        raise ModelError("Too many coefficients for the sample.")
    b = np.linalg.lstsq(A, dy[t], rcond=None)[0]
    e = dy[t] - A @ b
    s = np.sqrt(e @ e / (len(t) - len(b)))
    kd = D.shape[1]
    r = d.rng()
    N = int(o["sim"])
    E = np.vstack([np.zeros((1, H)), r.choice(e - e.mean(), (N, H)) if o["boot"] else r.normal(0, s, (N, H))])
    v = np.repeat(y[-1], N + 1)
    H_ = [np.repeat(dy[n - i], N + 1) for i in range(1, p + 1)]
    out = np.empty((N + 1, H))
    for h in range(H):
        u = n + h
        g = D[u] @ b[:kd] + b[kd] * (v - eq[u - 1]) + sum(b[kd + 1 + i] * H_[i] for i in range(p)) + sum(dx[u - i] @ b[kd + 1 + p + i * K:kd + 1 + p + (i + 1) * K] for i in range(p + 1)) + E[:, h]
        v = v + g
        H_ = [g] + H_[:-1] if p else []
        out[:, h] = v
    V = s * np.sqrt(np.maximum(np.diag(np.linalg.pinv(A.T @ A)), 0))
    pt = [_tab(["Constant"] + d.xn + (["Trend (per 100 periods)"] if o["tr"] else []), be, "Long-run relation"),
          ("coef", nm + ["Pull to the long run"] + [f"Own change, lag {i}" for i in range(1, p + 1)] + [f"Change of {x}" + (f", lag {i}" if i else "") for i in range(p + 1) for x in d.xn], b, V, "Short-run equation", f"A gap is halved in {np.log(.5) / np.log(1 + b[kd]):.1f} periods." if -1 < b[kd] < 0 else "The gap does not close: a model in differences may be safer."),
          ("lines", {"Gap to the long run": gap}, "Distance from the long-run relation", "")]
    return Fc(out[0], paths=out[1:], fit=np.r_[np.full(p + 1, np.nan), y[t - 1] + A @ b], k=len(b) + len(be) + 1, label=f"pull {b[kd]:.3f} per period", parts=pt)


# ==================================================================== decomposition, then forecast
def decompose(y, how, S_, robust=True, win=0):
    """Trend, dict of seasons, rest. how: add, mult, stl, mstl, x11."""
    n = len(y)
    s = S_[0]
    if how in ("add", "mult"):
        from .fc import classical
        if how == "mult" and (y <= 0).any():
            raise ModelError("The multiplicative decomposition needs positive values.")
        c = classical(y, s, how == "mult")[np.arange(n) % s]
        a = y / c if how == "mult" else y - c
        w = np.r_[.5, np.ones(s - 1), .5] / s if s % 2 == 0 else np.ones(s) / s
        k = len(w) // 2
        z = np.pad(a, k, mode="reflect", reflect_type="odd")
        tr = np.convolve(z, w, "valid")
        return tr, {s: c}, a / tr if how == "mult" else a - tr
    if how == "x11":
        from .smooth2 import x11
        return x11(y, s, (y > 0).all())
    from statsmodels.tsa.seasonal import MSTL, STL
    if how == "stl" or len(S_) == 1:
        r = STL(y, period=s, seasonal=win if win else 13, robust=robust, seasonal_deg=0).fit()
        return np.asarray(r.trend), {s: np.asarray(r.seasonal)}, np.asarray(r.resid)
    r = MSTL(y, periods=tuple(S_), stl_kwargs=dict(robust=robust, seasonal_deg=0)).fit()
    q = np.asarray(r.seasonal).reshape(n, -1)
    return np.asarray(r.trend), {a: q[:, i] for i, a in enumerate(sorted(S_))}, np.asarray(r.resid)


INNER = {"ets": "Exponential smoothing (ETS)", "autoarima": "ARIMA", "dotm": "Dynamic optimised Theta", "drift": "Random walk with drift", "holtd": "Damped Holt", "naive": "Naive", "ar": "Autoregression"}


@method("stlf", "Decomposition, then forecast", "lin1", [S("dec", "Decomposition", {"stl": "STL", "mstl": "MSTL, several seasons", "add": "Classical additive", "mult": "Classical multiplicative", "x11": "X-11 type"}), S("inn", "Model of the adjusted series", INNER), L("per", "Season lengths for MSTL", "", "Empty uses the season above; for example 24, 168"), I("win", "Seasonal window of STL", 13, 7, 99, "Larger is smoother; odd number", step=2), B("rob", "Robust to outliers", True)],
        ref="Cleveland et al. (1990); Bandara, Hyndman and Bergmeir (2022)", pk="forecast::stlf, mstl; statsmodels; statsforecast::MSTL", desc="Take the season out, forecast the rest with any model, repeat the last season", when="Strong season, also long or multiple seasons.", steps=["Split the series into trend, season(s) and rest.", "Forecast the seasonally adjusted series with the chosen model.", "Add the last year of the season."], eq="ŷ = forecast(trend + rest) + season of last year",
        can=dict(season=1), minn=12, slow=1, sens=("dec", ["stl", "add"]))
def f_stlf(y, H, d, o):
    from .theta import run
    S_ = [int(a) for a in ints(o["per"], "Season lengths") if 1 < int(a) <= len(y) // 2] if o["per"].strip() and o["dec"] == "mstl" else []
    S_ = S_ or [d.s]
    if S_[0] < 2 or len(y) < 2 * S_[0] + 2:
        raise ModelError("A decomposition needs a season and at least two full years.")
    tr, se, re = decompose(y, o["dec"], S_, o["rob"], o["win"])
    mult = o["dec"] == "mult" or (o["dec"] == "x11" and (y > 0).all())
    a = y.copy()
    for c in se.values():
        a = a / c if mult else a - c
    from .fc import Data
    q = Data(1, seed=d.seed)
    k, kw = ("holt", dict(dm="damp")) if o["inn"] == "holtd" else (o["inn"], {})
    r = METHODS[k](a, H, q, **kw)
    n = len(y)
    Q = r.quant()
    f, fit = r.mean, r.fit
    for s, c in se.items():
        g = c[n - s + np.arange(H) % s]
        f, fit, Q = (f * g, fit * c, None if Q is None else Q * g[:, None]) if mult else (f + g, fit + c, None if Q is None else Q + g[:, None])
    pt = [("comp", {"Trend": tr} | {f"Season of {s} periods" if len(se) > 1 else "Season": c for s, c in se.items()} | {"Rest": re}, "Parts of the series")]
    v = np.var(re)
    L_ = np.log if mult else (lambda x: x)
    v = np.var(L_(re))
    pt.append(("table", pd.DataFrame([{"Part": "Trend", "Strength (0 to 1)": max(0, 1 - v / np.var(L_(tr) + L_(re)))}] + [{"Part": f"Season of {s}", "Strength (0 to 1)": max(0, 1 - v / np.var(L_(c) + L_(re)))} for s, c in se.items()]), "Strength of the parts", ""))
    return Fc(f, q=Q, fit=fit, k=(r.k or 0) + 1, label=f"{o['dec'].upper()} + {r.label or INNER[o['inn']]}", parts=pt)
