"""Prophet, volatility (HAR, EWMA, stochastic volatility, switching GARCH), log-periodic power law.

Developed by Dr Merwan Roudane (merwanroudane920@gmail.com, https://github.com/merwanroudane).
"""
import math
import numpy as np
import pandas as pd
from numba import njit
from scipy import optimize, special, stats
from .base import ModelError
from .fc import B, F, Fc, I, L, S, method, seastest
from .smooth import _tab


# ==================================================================== Prophet
def _fou(t, per, K):
    a = 2 * np.pi * np.outer(t, np.arange(1, K + 1)) / per
    return np.column_stack([np.sin(a), np.cos(a)])


class Prophet:
    """Decomposable model of Taylor and Letham (2018), posterior mode, with analytic gradients.
    y = g(t) (1 + s_m(t)) + s_a(t) + e; g: linear, logistic or flat, with changes of the slope that have a Laplace prior."""

    def __init__(self, growth="linear", ncp=25, crange=.8, cps=.05, sps=10., mult=False, seas=(), cap=None, floor=0.):
        self.growth, self.ncp, self.crange, self.cps, self.sps, self.mult, self.seas, self.cap, self.floor = growth, ncp, crange, cps, sps, mult, list(seas), cap, floor

    def fit(self, y, X=None, xpr=10.):
        n = len(y)
        self.n = n
        self.fl = self.floor if self.growth == "logistic" else 0.
        self.sc = np.abs(y - self.fl).max() or 1.
        z = (y - self.fl) / self.sc
        t = np.arange(n) / (n - 1)
        S_ = min(self.ncp, max(int(self.crange * n) - 1, 0)) if self.growth != "flat" else 0
        self.cp = np.linspace(0, self.crange * n - 1, S_ + 1).round()[1:] / (n - 1) if S_ else np.zeros(0)
        S_ = len(self.cp)
        self.A = (t[:, None] >= self.cp).astype(float)
        blocks = [_fou(np.arange(n), p, K) for p, K in self.seas]
        self.xs = None
        if X is not None and X.shape[1]:
            m, s = X.mean(0), X.std(0)
            two = np.array([len(np.unique(c)) <= 2 for c in X.T])
            self.xs = np.where(two, 0, m), np.where(two | (s == 0), 1, s)
            blocks.append((X - self.xs[0]) / self.xs[1])
        self.D = D = np.column_stack(blocks) if blocks else np.zeros((n, 0))
        K = D.shape[1]
        sp = np.full(K, self.sps)
        if self.xs is not None:
            sp[-X.shape[1]:] = xpr
        C = (self.cap - self.fl) / self.sc if self.growth == "logistic" else None

        def model(p, grad=True):
            k, m, ls = p[:3]
            dl = p[3:3 + S_] - p[3 + S_:3 + 2 * S_]
            be = p[3 + 2 * S_:]
            r = k + self.A @ dl
            if self.growth == "logistic":
                ga = np.zeros(S_)
                kk, mm = k, m
                for j in range(S_):
                    k2 = kk + dl[j]
                    ga[j] = (self.cp[j] - mm) * (1 - kk / k2) if abs(k2) > 1e-12 else 0.
                    kk, mm = k2, mm + ga[j]
                g = C / (1 + np.exp(-np.clip(r * (t - m - self.A @ ga), -500, 500)))
            else:
                g = r * t + m - self.A @ (self.cp * dl) if self.growth == "linear" else np.full(n, m)
            s = D @ be
            return g, s, dl, be, (g * (1 + s) if self.mult else g + s)

        def obj(p):
            g, s, dl, be, f = model(p)
            k, m, ls = p[:3]
            s2 = np.exp(2 * ls)
            e = z - f
            v = .5 * e @ e / s2 + n * ls + k ** 2 / 50 + m ** 2 / 50 + (p[3:3 + 2 * S_].sum()) / self.cps + .5 * ((be / sp) ** 2).sum() + .5 * s2 / .25 - ls
            if self.growth == "logistic":
                return v
            q = -e / s2
            qg = q * (1 + s) if self.mult else q
            G = np.empty_like(p)
            G[0] = (qg @ t if self.growth == "linear" else 0) + k / 25
            G[1] = qg.sum() + m / 25
            G[2] = -e @ e / s2 + n + s2 / .25 - 1
            if S_:
                gd = self.A.T @ (qg * t) - self.cp * (self.A.T @ qg)
                G[3:3 + S_], G[3 + S_:3 + 2 * S_] = gd + 1 / self.cps, -gd + 1 / self.cps
            G[3 + 2 * S_:] = D.T @ (q * g if self.mult else q) + be / sp ** 2
            return v, G
        if self.growth == "logistic":
            r0, r1 = np.clip(z[0] / C, .01, .99), np.clip(z[-1] / C, .01, .99)
            l0, l1 = np.log(r0 / (1 - r0)), np.log(r1 / (1 - r1))
            k0 = l1 - l0 if abs(l1 - l0) > .01 else .01
            m0 = -l0 / k0
        else:
            k0, m0 = (z[-1] - z[0], z[0]) if self.growth == "linear" else (0., z.mean())
        p0 = np.r_[k0, m0, np.log(max(z.std() * .3, 1e-3)), np.full(2 * S_, 1e-4), np.zeros(K)]
        bd = [(None, None), (None, None), (np.log(1e-5), 2)] + [(0, None)] * (2 * S_) + [(None, None)] * K
        r = optimize.minimize(obj, p0, jac=self.growth != "logistic", method="L-BFGS-B", bounds=bd, options=dict(maxiter=3000, maxfun=200000, ftol=1e-11, gtol=1e-7))
        self.p, self.model = r.x, model
        g, s, dl, be, f = model(r.x)
        self.g, self.s, self.dl, self.be, self.f, self.sig = g, s, dl, be, f, float(np.exp(r.x[2]))
        self.k, self.m = r.x[0], r.x[1]
        return self

    def trend(self, u, dl, cp):
        """Trend at times u with changes dl at cp."""
        A = (u[:, None] >= cp).astype(float)
        r = self.k + A @ dl
        if self.growth == "flat":
            return np.full(len(u), self.m)
        if self.growth == "linear":
            return r * u + self.m - A @ (cp * dl)
        ga, kk, mm = np.zeros(len(cp)), self.k, self.m
        for j in range(len(cp)):
            k2 = kk + dl[j]
            ga[j] = (cp[j] - mm) * (1 - kk / k2) if abs(k2) > 1e-12 else 0.
            kk, mm = k2, mm + ga[j]
        return (self.cap - self.fl) / self.sc / (1 + np.exp(-np.clip(r * (u - self.m - A @ ga), -500, 500)))

    def forecast(self, H, Xf=None, N=1000, rng=None):
        n = self.n
        i = np.arange(n, n + H)
        u = i / (n - 1)
        bl = [_fou(i, p, K) for p, K in self.seas]
        if self.xs is not None:
            bl.append((Xf - self.xs[0]) / self.xs[1])
        s = (np.column_stack(bl) if bl else np.zeros((H, 0))) @ self.be
        g = self.trend(u, self.dl, self.cp)
        mix = lambda g: g * (1 + s) if self.mult else g + s
        P = np.empty((N, H))
        S_ = len(self.cp)
        lam = np.mean(np.abs(self.dl)) + 1e-8 if S_ else 0
        span = u[-1] - 1
        for j in range(N):
            if S_:
                k = rng.poisson(S_ * span)
                c = np.sort(1 + rng.random(k) * span)
                q = self.trend(u, np.r_[self.dl, rng.laplace(0, lam, k)], np.r_[self.cp, c]) if k else g
            else:
                q = g
            P[j] = mix(q)
        P += rng.normal(0, self.sig, P.shape)
        b = lambda v: v * self.sc + self.fl
        return b(mix(g)), b(P), b(g), s


@method("prophet", "Prophet", "adv1", [S("growth", "Trend", {"linear": "Linear, with changes", "logistic": "Logistic, with a ceiling", "flat": "Flat"}), I("ncp", "Possible changes of the trend", 25, 0, 200), F("cps", "Flexibility of the trend", .05, .001, 2., "Prior scale of the changes. Larger values follow the data more closely.", step=.01), F("crange", "Share of the sample with changes", .8, .1, .98, step=.05),
                                      S("mode", "Season", {"add": "Additive", "mult": "Multiplicative", "no": "None"}), I("K", "Fourier terms of the season", 0, 0, 30, "0: 10 for long seasons, half the season for short ones"), F("sps", "Flexibility of the season", 10., .01, 100., step=1.), L("s2", "More seasons (length:terms)", "", "For hourly data 168:10 adds a weekly season."),
                                      F("cap", "Ceiling", 0., help="For the logistic trend. 0: 20% above the largest value."), F("floor", "Floor", 0.), I("sim", "Simulated futures", 1000, 200, 10000, quick=400, step=200)],
        ref="Taylor and Letham (2018)", pk="prophet (Python and R)", x=1, slow=0, desc="The model of Facebook: a trend that changes direction, seasons as Fourier terms, events and predictors", when="Business series with several seasons, holidays, gaps and trends that bend; daily data above all.",
        steps=["Place possible changes of the slope in the first part of the sample.", "Shrink them with a Laplace prior; seasons as Fourier terms with a normal prior.", "Find the posterior mode.", "Simulate new changes of the trend in the future at the past rate and size."], eq="y_t = g(t) + s(t) + h(t) + x_t'β + ε_t", can=dict(season=1, breaks=1), minn=10, sens=("cps", [.005, .05, .2, .5]))
def f_prophet(y, H, d, o):
    n, s = len(y), d.s
    seas = []
    if s > 1 and o["mode"] != "no" and n >= 1.5 * s:
        seas.append((s, min(o["K"] or (10 if s >= 24 else max(s // 2, 1)), max(s // 2, 1))))
    for q in filter(None, o["s2"].replace(";", " ").replace(",", " ").split()):
        try:
            a, b = q.split(":")
            seas.append((float(a), int(b)))
        except ValueError:
            raise ModelError("Write more seasons as length:terms, for example 168:10.")
    cap = o["cap"] or (y.max() + .2 * (y.max() - min(o["floor"], y.min())))
    if o["growth"] == "logistic" and cap <= y.max():
        raise ModelError("The ceiling must be above the largest value.")
    mk = lambda cps: Prophet(o["growth"], o["ncp"], o["crange"], cps, o["sps"], o["mode"] == "mult", seas, cap, o["floor"]).fit(y, d.X)
    m = mk(o["cps"])
    f, P, g, sf = m.forecast(H, d.Xf, int(o.get("sim", 1000)), d.rng())
    pt = []
    if d.show:
        b = lambda v: v * m.sc + m.fl
        C = {"Trend": b(m.g)}
        j = 0
        sc = 100 if m.mult else m.sc
        for p, K in seas:
            C[f"Season of length {p:g}" + (", % of the trend" if m.mult else "")] = sc * (m.D[:, j:j + 2 * K] @ m.be[j:j + 2 * K])
            j += 2 * K
        if d.X is not None and d.X.shape[1]:
            C["Predictors" + (", % of the trend" if m.mult else "")] = sc * (m.D[:, j:] @ m.be[j:])
        pt = [("comp", C, "Parts of the series")]
        if len(m.cp):
            at = np.round(m.cp * (n - 1)).astype(int)
            big = np.argsort(-np.abs(m.dl))
            tl = d.t
            pt.append(("bar", [f"period {i + 1}" for i in at], m.dl * m.sc / (n - 1), "Changes of the slope at the possible dates", "Change of the slope for each period"))
            pt.append(("table", pd.DataFrame([{"Period number": int(at[i]) + 1, "Slope before": (m.k + m.dl[:i].sum()) * m.sc / (n - 1), "Slope after": (m.k + m.dl[:i + 1].sum()) * m.sc / (n - 1), "Change": m.dl[i] * m.sc / (n - 1)} for i in sorted(big[:8]) if abs(m.dl[i]) > 1e-4]), "Largest changes of the trend", "For the linear trend, in units of the series for each period."))
        if d.X is not None and d.X.shape[1]:
            q = m.be[-d.X.shape[1]:] * (100 if m.mult else m.sc) / m.xs[1]
            pt.append(("table", pd.DataFrame({"Predictor": d.xn, "Effect of one unit" + (", % of the trend" if m.mult else ""): q}), "Effects of the predictors", ""))
        pt.append(("table", pd.DataFrame([["Std. deviation of the errors", m.sig * m.sc], ["Mean size of a change of the slope", np.abs(m.dl).mean() * m.sc / (n - 1) if len(m.cp) else 0.], ["Changes above 1% of the range", int((np.abs(m.dl) > .01).sum())]], columns=["Item", "Value"]), "Summary of the fit", ""))
    return Fc(f, paths=P, fit=m.f * m.sc + m.fl, k=3 + int((np.abs(m.dl) > 1e-3).sum()) + len(m.be), label=f"{o['growth']} trend{'' if not seas else ', ' + ('multiplicative' if m.mult else 'additive') + ' season'}", parts=pt)


# ==================================================================== volatility
@method("har", "HAR: heterogeneous autoregression of volatility", "vol", [S("scale", "Model for", {"log": "Logarithm", "lev": "The measure itself", "sqrt": "Square root"}), S("lags", "Averages over", {"5 22": "1, 5 and 22 periods", "4 12": "1, 4 and 12 periods", "5 22 66": "1, 5, 22 and 66 periods", "7 30": "1, 7 and 30 periods"}), B("q", "Errors of measurement (HARQ style)", False, "Adds the product of the last value and its own size, so that extreme days count less."), S("how", "Several periods ahead", {"direct": "One regression for each horizon", "iter": "Step by step"}), B("wls", "Weighted least squares", False)], ref="Corsi (2009); Bollerslev, Patton and Quaedvlieg (2016); Clements and Preve (2021)", pk="HARModel, highfrequency; arch", x=1, minn=80,
        desc="Realised variance explained by its daily, weekly and monthly averages", when="A measure of volatility is observed: realised variance, range, implied volatility.", steps=["Averages of the last day, week and month.", "Least squares, for each horizon.", "Return to the scale of the measure, with a correction of the mean."], eq="RV_{t+h} = β₀ + β_d RV_t + β_w RV^{(w)}_t + β_m RV^{(m)}_t + u", can=dict(vol=0), sens=("scale", ["log", "lev", "sqrt"]), tags="raw")
def f_har(y, H, d, o):
    if o["scale"] != "lev" and (y <= 0).any():
        raise ModelError("Logarithms and square roots need positive values: use a measure of volatility such as realised variance.")
    go = {"log": np.log, "sqrt": np.sqrt, "lev": lambda v: v}[o["scale"]]
    z = go(y)
    W = [1] + [int(v) for v in o["lags"].split()]
    n, m = len(z), W[-1]
    c = np.r_[0, np.cumsum(z)]

    def feats(z):
        c = np.r_[0, np.cumsum(z)]
        t = np.arange(m - 1, len(z))
        Q = [np.ones(len(t))] + [(c[t + 1] - c[t + 1 - w]) / w for w in W]
        if o["q"]:
            Q.append(z[t] * np.abs(z[t] - z.mean()))
        return np.column_stack(Q)
    Q = feats(z)
    nm = ["Constant"] + ["Last period"] + [f"Mean of {w} periods" for w in W[1:]] + (["Last period × its distance from the mean"] if o["q"] else [])
    if d.X is not None and d.X.shape[1]:
        Q, nm = np.column_stack([Q, d.X[m - 1:]]), nm + d.xn
    if n - m - H < Q.shape[1] + 5:
        raise ModelError("The sample is too short for these averages and this horizon.")

    def ols(X, Y):
        w = 1 / np.maximum(np.abs(X @ np.linalg.lstsq(X, Y, rcond=None)[0]), 1e-3 * np.abs(Y).mean()) if o["wls"] else np.ones(len(Y))
        b = np.linalg.lstsq(X * np.sqrt(w)[:, None], Y * np.sqrt(w), rcond=None)[0]
        return b, Y - X @ b
    f, sd, E, B0 = np.empty(H), np.empty(H), [], []
    for h in range(1, (H if o["how"] == "direct" else 1) + 1):
        b, e = ols(Q[:-h], z[m - 1 + h:])
        B0.append(b)
        f[h - 1], sd[h - 1] = Q[-1] @ b, e.std(ddof=len(b))
        E.append(e)
    if o["how"] == "iter":
        zz, xl = z.copy(), Q[-1, len(nm) - (0 if d.X is None else d.X.shape[1]):]
        psi = np.zeros(H)
        psi[0] = 1
        phi = np.zeros(m)
        for w, v in zip(W, B0[0][1:]):
            phi[:w] += v / w
        for h in range(H):
            if h:
                psi[h] = phi[:min(h, m)] @ psi[h - 1::-1][:min(h, m)]
            f[h] = np.r_[feats(zz[-m:])[-1], xl] @ B0[0]
            zz = np.r_[zz, f[h]]
        sd = E[0].std(ddof=len(B0[0])) * np.sqrt(np.cumsum(psi ** 2))
    from .fc import TAUS
    k = stats.norm.ppf(TAUS)
    e0 = E[0]
    G = f[:, None] + sd[:, None] * k
    back = {"log": np.exp, "sqrt": lambda v: np.maximum(v, 0) ** 2, "lev": lambda v: np.maximum(v, 0)}[o["scale"]]
    mean = {"log": np.exp(f + sd ** 2 / 2), "sqrt": f ** 2 + sd ** 2, "lev": np.maximum(f, y.min() * .5)}[o["scale"]]
    fit = np.r_[np.full(m, np.nan), back(z[m:] - e0)]
    X1, u = Q[:-1], e0
    L_ = max(1, int(4 * (len(u) / 100) ** (2 / 9)))
    A = np.linalg.pinv(X1.T @ X1)
    U = X1 * u[:, None]
    M = U.T @ U
    for l in range(1, L_ + 1):
        g = U[l:].T @ U[:-l]
        M += (1 - l / (L_ + 1)) * (g + g.T)
    pt = [("coef", nm, B0[0], np.sqrt(np.maximum(np.diag(A @ M @ A), 0)), "Regression for one period ahead", f"Newey-West standard errors, {L_} lags. R² {1 - u.var() / z[m:].var():.3f}.")]
    if len(B0) > 1:
        pt.append(("curves", np.arange(1, H + 1), {a: np.array([b[i + 1] for b in B0]) for i, a in enumerate(nm[1:])}, "Weights by horizon", "Horizon", "Coefficient"))
    pt.append(("line", np.arange(1, H + 1), np.sqrt(mean), "Forecast of the volatility (root of the measure)", "Horizon", "Volatility"))
    return Fc(mean, q=back(G), fit=fit, k=len(nm) + 1, label=f"{ {'log': 'logarithms', 'lev': 'levels', 'sqrt': 'square roots'}[o['scale']]}", parts=pt)


RET = S("ret", "The series enters as", {"log": "Growth rates (changes of logs)", "dif": "Changes", "lev": "It is"})


def returns(y, k):
    if k == "log" and (y <= 0).any():
        raise ModelError("Growth rates need positive values. Choose changes, or the series as it is.")
    return 100 * np.diff(np.log(y)) if k == "log" else np.diff(y) if k == "dif" else y


def level(y, k, P, fr):
    """Futures and fitted values of returns, back to the series."""
    if k == "log":
        return y[-1] * np.exp(np.cumsum(P, 1) / 100), np.r_[np.nan, y[:-1] * np.exp(fr / 100)]
    if k == "dif":
        return y[-1] + np.cumsum(P, 1), np.r_[np.nan, y[:-1] + fr]
    return P, fr


@method("ewma", "EWMA volatility (RiskMetrics)", "vol", [F("lam", "λ", 0., 0., .999, "0 chooses it by likelihood; RiskMetrics uses 0.94 for days and 0.97 for months", step=.01), RET, S("shock", "Shocks", {"boot": "Drawn from the past", "norm": "Normal"}), I("sim", "Simulated futures", 2000, 500, 20000, quick=1000, deep=10000, step=500)], ref="J.P. Morgan (1996)", pk="rugarch (iGARCH), qrmtools", desc="The variance is an average of past squares with weights that fade", when="A quick benchmark for every volatility model.", steps=["Average the squares with weights λ.", "Hold the last variance and simulate."], eq="σ²_t = λσ²_{t−1} + (1−λ)r²_{t−1}", can=dict(vol=1), minn=40, sens=("lam", [.9, .94, .97]))
def f_ewma(y, H, d, o):
    r = returns(y, o["ret"])
    mu = r.mean()
    e = r - mu
    v0 = (e[:min(50, len(e))] ** 2).mean()

    path = lambda l: _ew(e, l, v0)
    ll = lambda l: .5 * np.sum(np.log(path(l)[10:]) + e[10:] ** 2 / path(l)[10:])
    lam = o["lam"] or float(optimize.minimize_scalar(ll, bounds=(.7, .999), method="bounded").x)
    v = path(lam)
    s2 = lam * v[-1] + (1 - lam) * e[-1] ** 2
    g = d.rng()
    N = int(o["sim"])
    z = e / np.sqrt(v)
    U = (g.choice((z - z.mean()) / z.std(), (N, H)) if o["shock"] == "boot" else g.standard_normal((N, H)))
    P = np.empty((N, H))
    q = np.full(N, s2)
    for h in range(H):
        x = np.sqrt(q) * U[:, h]
        P[:, h] = mu + x
        q = lam * q + (1 - lam) * x ** 2
    P, fit = level(y, o["ret"], P, np.full(len(r), mu))
    pt = [("lines", {"Volatility": np.sqrt(v)}, "Volatility through time", ""), _tab(["λ", "Volatility for the next period", "Half-life of a shock, periods"], [lam, np.sqrt(s2), np.log(.5) / np.log(lam)], "Model")]
    if not o["lam"]:
        G = np.linspace(.8, .995, 40)
        pt.append(("line", G, np.array([ll(a) for a in G]), "Fit by λ", "λ", "Minus log likelihood"))
    return Fc(P.mean(0), paths=P, fit=fit, k=2, label=f"λ = {lam:.3f}", parts=pt)


@njit(cache=True)
def _ew(e, l, v0):
    v = np.empty(len(e))
    v[0] = v0
    for t in range(1, len(e)):
        v[t] = l * v[t - 1] + (1 - l) * e[t - 1] ** 2
    return v


@njit(cache=True)
def _sv(ys, burn, keep, a0, seed, S0, nu):
    """Stochastic volatility with the mixture of Omori, Chib, Shephard and Nakajima (2007); forward filter, backward sampler."""
    np.random.seed(seed)
    pi = np.array([.00609, .04775, .13057, .20674, .22715, .18842, .12047, .05591, .01575, .00115])
    mm = np.array([1.92677, 1.34744, .73504, .02266, -.85173, -1.97278, -3.46788, -5.55246, -8.68384, -14.65])
    vv = np.array([.11265, .17788, .26768, .40611, .62699, .98583, 1.57469, 2.54498, 4.16591, 7.33342])
    n = len(ys)
    h = np.full(n, a0)
    mu, ph, s2 = a0, .95, .05
    out = np.empty((keep, 3))
    Hk = np.empty((keep, n))
    lam = np.ones(n)
    nus = np.empty(keep)
    m, P = np.empty(n), np.empty(n)
    nug = np.array([4., 5, 6, 7, 8, 10, 12, 15, 20, 30, 50])
    nv = 10.
    for it in range(burn + keep):
        z = np.log(ys * ys / lam + 1e-9 * 1)
        # indicators
        yy, vr = np.empty(n), np.empty(n)
        for t in range(n):
            w = np.empty(10)
            mx = -1e300
            for j in range(10):
                w[j] = np.log(pi[j]) - .5 * np.log(vv[j]) - .5 * (z[t] - h[t] - mm[j]) ** 2 / vv[j]
                if w[j] > mx:
                    mx = w[j]
            w = np.exp(w - mx)
            u = np.random.random() * w.sum()
            j = 0
            c = w[0]
            while c < u and j < 9:
                j += 1
                c += w[j]
            yy[t], vr[t] = z[t] - mm[j], vv[j]
        # states
        a, R = mu, s2 / (1 - ph * ph)
        for t in range(n):
            if t:
                a = mu + ph * (m[t - 1] - mu)
                R = ph * ph * P[t - 1] + s2
            K = R / (R + vr[t])
            m[t] = a + K * (yy[t] - a)
            P[t] = R * (1 - K)
        h[n - 1] = m[n - 1] + np.sqrt(P[n - 1]) * np.random.standard_normal()
        for t in range(n - 2, -1, -1):
            R = ph * ph * P[t] + s2
            G = ph * P[t] / R
            h[t] = m[t] + G * (h[t + 1] - mu - ph * (m[t] - mu)) + np.sqrt(max(P[t] - G * G * R, 1e-300)) * np.random.standard_normal()
        # parameters
        x = h - mu
        sse = x[0] ** 2 * (1 - ph * ph)
        for t in range(1, n):
            sse += (x[t] - ph * x[t - 1]) ** 2
        s2 = (S0 * 5 / 2 + sse / 2) / np.random.gamma((5 + n) / 2, 1.)
        d2 = (x[:-1] ** 2).sum()
        b = (x[:-1] * x[1:]).sum() / d2
        q = b + np.sqrt(s2 / d2) * np.random.standard_normal()
        if abs(q) < .9999:
            la = 19 * np.log((1 + q) / 2) + .5 * np.log((1 - q) / 2) + .5 * np.log(1 - q * q) - .5 * x[0] ** 2 * (1 - q * q) / s2 - (19 * np.log((1 + ph) / 2) + .5 * np.log((1 - ph) / 2) + .5 * np.log(1 - ph * ph) - .5 * x[0] ** 2 * (1 - ph * ph) / s2)
            if np.log(np.random.random()) < la:
                ph = q
        V = 1 / (1 / 100 + ((n - 1) * (1 - ph) ** 2 + (1 - ph * ph)) / s2)
        mu = V * ((1 - ph * ph) / s2 * h[0] + (1 - ph) / s2 * (h[1:] - ph * h[:-1]).sum()) + np.sqrt(V) * np.random.standard_normal()
        if nu:                                              # Student t shocks as a mixture of normals
            for t in range(n):
                lam[t] = (nv / 2 + .5 * ys[t] ** 2 * np.exp(-h[t])) / np.random.gamma((nv + 1) / 2, 1.)
            sl = 0.
            for t in range(n):
                sl += np.log(lam[t]) + 1 / lam[t]
            w = np.empty(len(nug))
            for j in range(len(nug)):
                g = nug[j] / 2
                w[j] = n * (g * np.log(g) - _lg(g)) - g * sl
            w = np.exp(w - w.max())
            u = np.random.random() * w.sum()
            j = 0
            c = w[0]
            while c < u and j < len(nug) - 1:
                j += 1
                c += w[j]
            nv = nug[j]
        if it >= burn:
            out[it - burn] = np.array([mu, ph, np.sqrt(s2)])
            Hk[it - burn] = h
            nus[it - burn] = nv
    return out, Hk, nus


@njit(cache=True)
def _lg(x):
    return math.lgamma(x)


@method("svol", "Stochastic volatility", "vol", [RET, I("ar", "AR lags in the mean", 1, 0, 6), S("dist", "Shocks", {"t": "Student t", "n": "Normal"}), I("draws", "Draws", 2000, 500, 20000, quick=800, deep=8000, step=500)], ref="Taylor (1986); Kim, Shephard and Chib (1998); Omori et al. (2007)", pk="stochvol", desc="The log variance is an autoregression with its own shocks", when="Returns and other series whose volatility has news of its own.",
        steps=["Take the mean out with an autoregression.", "Gibbs sampler: mixture indicators, log variances, parameters.", "Simulate volatility and shocks from every draw."], eq="r_t = exp(h_t/2)ε_t,  h_t = μ + φ(h_{t−1} − μ) + σ_η η_t", can=dict(vol=1, nonlin=1), minn=80, slow=1, sens=("dist", ["t", "n"]))
def f_svol(y, H, d, o):
    r = returns(y, o["ret"])
    p, n = o["ar"], len(r)
    Q = np.column_stack([np.ones(n - p)] + [r[p - i:n - i] for i in range(1, p + 1)])
    b = np.linalg.lstsq(Q, r[p:], rcond=None)[0]
    e = r[p:] - Q @ b
    sc = e.std() or 1.
    N = int(o["draws"])
    th, Hk, nu = _sv(e / sc, N // 2, N, 0., d.seed, .05, o["dist"] == "t")
    g = d.rng()
    h = Hk[:, -1]
    P = np.empty((N, H))
    Lg = np.repeat(r[::-1][:max(p, 1)][None], N, 0)
    V = np.empty((N, H))
    for j in range(H):
        h = th[:, 0] + th[:, 1] * (h - th[:, 0]) + th[:, 2] * g.standard_normal(N)
        V[:, j] = np.exp(np.clip(h, -30, 30) / 2) * sc
        z = g.standard_normal(N)
        if o["dist"] == "t":
            z = z / np.sqrt(g.chisquare(nu) / nu)
        v = b[0] + Lg[:, :p] @ b[1:] + V[:, j] * z
        P[:, j] = v
        Lg = np.column_stack([v, Lg[:, :-1]])
    P, fit = level(y, o["ret"], P, np.r_[np.full(p, np.nan), Q @ b])
    s = np.exp(Hk / 2) * sc
    nm = ["μ, mean of the log variance", "φ, persistence", "σ of the volatility shocks"] + (["Degrees of freedom of the shocks"] if o["dist"] == "t" else [])
    M = np.column_stack([th, nu]) if o["dist"] == "t" else th
    pt = [("table", pd.DataFrame({"Parameter": nm, "Mean": M.mean(0), "Std. deviation": M.std(0), "2.5%": np.quantile(M, .025, 0), "97.5%": np.quantile(M, .975, 0)}), "Posterior", "For the standardised returns."),
          ("band", np.median(s, 0), np.quantile(s, .05, 0), np.quantile(s, .95, 0), "Volatility through time, with its 90% band"),
          ("curves", np.arange(1, H + 1), {"Median": np.median(V, 0), "5%": np.quantile(V, .05, 0), "95%": np.quantile(V, .95, 0)}, "Forecast of the volatility", "Horizon", "Volatility")]
    return Fc(np.median(P, 0) if o["ret"] != "lev" else P.mean(0), paths=P, fit=fit, k=p + 4, label="t shocks" if o["dist"] == "t" else "normal shocks", parts=pt)


@njit(cache=True)
def _msg(e, om, al, be, P, nu, c):
    """Switching GARCH of Haas, Mittnik and Paolella (2004): each regime has its own variance equation."""
    n = len(e)
    h = om / np.maximum(1 - al - be, .02)
    pr = np.array([P[1, 0], P[0, 1]]) / (P[0, 1] + P[1, 0])
    ll = 0.
    Pr, V = np.empty((n, 2)), np.empty((n, 2))
    for t in range(n):
        if t:
            h = om + al * e[t - 1] ** 2 + be * h
            pr = pr @ P
        V[t] = h
        f = np.empty(2)
        for j in range(2):
            if nu > 100:
                f[j] = np.exp(-.5 * e[t] ** 2 / h[j]) / np.sqrt(2 * np.pi * h[j])
            else:
                f[j] = c / np.sqrt(h[j]) * (1 + e[t] ** 2 / ((nu - 2) * h[j])) ** (-(nu + 1) / 2)
        q = pr * f
        s = q.sum()
        if not s > 1e-300:
            return -1e10, Pr, V, h, pr
        ll += np.log(s)
        pr = q / s
        Pr[t] = pr
    return ll, Pr, V, h, pr


@method("msgarch", "Switching GARCH, two regimes", "vol", [RET, S("dist", "Shocks", {"t": "Student t", "n": "Normal"}), I("starts", "Starting points", 4, 1, 20, quick=2, deep=10), I("sim", "Simulated futures", 2000, 500, 20000, quick=1000, deep=10000, step=500)], ref="Haas, Mittnik and Paolella (2004); Ardia et al. (2019)", pk="MSGARCH", desc="A calm and a turbulent regime, each with its own GARCH", when="Volatility that jumps to another level and stays there.",
        steps=["Two GARCH equations and a Markov chain.", "Maximum likelihood from several starting points.", "Simulate regimes, variances and returns."], eq="σ²_{k,t} = ω_k + α_k ε²_{t−1} + β_k σ²_{k,t−1},  s_t Markov", can=dict(vol=1, nonlin=1, breaks=1), minn=150, slow=1)
def f_msgarch(y, H, d, o):
    r = returns(y, o["ret"])
    mu = r.mean()
    sc = r.std() or 1.
    e = (r - mu) / sc
    ex = special.expit

    def un(p):
        a = ex(p[2:4]) * .5
        b = ex(p[4:6]) * (.999 - a)
        q = ex(p[6:8]) * .998 + .001
        nu = 2.1 + np.exp(min(p[8], 5)) if o["dist"] == "t" else 1e3
        c = np.exp(special.gammaln((nu + 1) / 2) - special.gammaln(nu / 2)) / np.sqrt(np.pi * (nu - 2)) if nu < 100 else 1.
        return np.exp(np.clip(p[:2], -20, 5)), a, b, np.array([[q[0], 1 - q[0]], [1 - q[1], q[1]]]), nu, c
    f = lambda p: -_msg(e, *un(p))[0]
    g = d.rng()
    best = None
    for i in range(int(o["starts"])):
        p0 = np.r_[np.log(.05), np.log(.4), -1.5, -1.5, 1.5, 1., 3., 2.5, 1.5] + (g.normal(0, .5, 9) if i else 0)
        p0 = p0 if o["dist"] == "t" else p0[:8]
        q = optimize.minimize(f, p0, method="L-BFGS-B", options=dict(maxiter=300))
        q = optimize.minimize(f, q.x, method="Nelder-Mead", options=dict(maxiter=600, fatol=1e-6, xatol=1e-4)) if i == 0 else q
        if best is None or q.fun < best.fun:
            best = q
        d.cb((i + 1) / o["starts"])
    om, a, b, P_, nu, c = un(best.x)
    ll, Pr, V, h, pr = _msg(e, om, a, b, P_, nu, c)
    j = np.argsort(om / (1 - a - b))
    N = int(o["sim"])
    s = (g.random(N) < pr[1]).astype(int)
    hs, le = np.repeat(h[None], N, 0), np.full(N, e[-1])
    out, vol = np.empty((N, H)), np.empty((N, H))
    for t in range(H):
        s = np.where(g.random(N) < P_[s, 1], 1, 0)
        hs = om + a * le[:, None] ** 2 + b * hs
        v = hs[np.arange(N), s]
        z = g.standard_normal(N) if nu > 100 else g.standard_t(nu, N) * np.sqrt((nu - 2) / nu)
        le = np.sqrt(v) * z
        out[:, t], vol[:, t] = mu + sc * le, sc * np.sqrt(v)
    P, fit = level(y, o["ret"], out, np.full(len(r), mu))
    k = len(best.x) + 1
    pt = [("table", pd.DataFrame([{"Regime": n_, "ω": om[i], "α": a[i], "β": b[i], "α + β": a[i] + b[i], "Long-run volatility": sc * np.sqrt(om[i] / (1 - a[i] - b[i])), "Stays, %": 100 * P_[i, i], "Mean duration, periods": 1 / (1 - P_[i, i])} for n_, i in zip(("Calm", "Turbulent"), j)]), "Two variance equations", f"Log likelihood {ll:.2f}, AIC {2 * k - 2 * ll:.2f}, BIC {np.log(len(e)) * k - 2 * ll:.2f}." + (f" Degrees of freedom {nu:.1f}." if nu < 100 else "")),
          ("prob", Pr[:, j], ["Calm", "Turbulent"], "Probability of each regime"), ("lines", {"Volatility": sc * np.sqrt((Pr * V).sum(1))}, "Volatility through time", ""), ("curves", np.arange(1, H + 1), {"Median": np.median(vol, 0), "5%": np.quantile(vol, .05, 0), "95%": np.quantile(vol, .95, 0)}, "Forecast of the volatility", "Horizon", "Volatility")]
    return Fc(P.mean(0), paths=P, fit=fit, k=k, label="t shocks" if o["dist"] == "t" else "normal shocks", parts=pt, ll=float(ll))


# ==================================================================== bubbles
@njit(cache=True)
def _lpfit(lp, tc, m, w):
    n = len(lp)
    X = np.empty((n, 4))
    for t in range(n):
        d = max(tc - t, 1e-3)
        a = d ** m
        X[t, 0], X[t, 1], X[t, 2], X[t, 3] = 1., a, a * np.cos(w * np.log(d)), a * np.sin(w * np.log(d))
    A = X.T @ X
    for i in range(4):
        A[i, i] *= 1 + 1e-10
    b = np.linalg.solve(A, X.T @ lp)
    e = lp - X @ b
    return e @ e, b


@method("lppls", "Log-periodic power law (LPPLS)", "adv2", [I("win", "Window, periods", 0, 0, 5000, "0 uses at most the last 500 periods"), I("ahead", "Latest critical time, periods ahead", 0, 0, 1000, "0: a third of the window"), I("starts", "Starting points", 40, 5, 500, quick=15, deep=150)], ref="Sornette (2003); Filimonov and Sornette (2013)", pk="lppls (Python), bubble", desc="Growth faster than exponential with oscillations that accelerate towards a critical time", when="Prices suspected of a bubble. It dates the end of a regime; it does not describe calm periods.",
        steps=["Take logarithms of the price in a window.", "For each critical time, power and frequency, solve the linear part.", "Keep the best fits that satisfy the conditions of a bubble.", "Extend the curve until the critical time."], eq="ln p_t = A + (t_c−t)^m [B + C₁cos(ω ln(t_c−t)) + C₂sin(ω ln(t_c−t))]", can=dict(nonlin=1), minn=60, slow=1, pos=True, tags="raw")
def f_lppls(y, H, d, o):
    n = min(len(y), o["win"] or 500)
    lp = np.log(y[-n:])
    top = o["ahead"] or max(H, n // 3)
    g = d.rng()
    R = []
    for i in range(int(o["starts"])):
        x0 = [n - 1 + g.uniform(1, top), g.uniform(.1, .9), g.uniform(6, 13)]
        f = lambda q: _lpfit(lp, q[0], q[1], q[2])[0] if n - 1 < q[0] <= n - 1 + top and .01 < q[1] < 1.2 and 2 < q[2] < 25 else 1e9
        q = optimize.minimize(f, x0, method="Nelder-Mead", options=dict(maxiter=250, xatol=1e-2, fatol=1e-8))
        if q.fun < 1e8:
            R.append((q.fun, *q.x))
        d.cb((i + 1) / o["starts"])
    if not R:
        raise ModelError("No log-periodic curve could be fitted to this window.")
    R.sort()

    def ok(q):
        b = _lpfit(lp, *q[1:])[1]
        c = np.hypot(b[2], b[3])
        return .1 <= q[2] <= .9 and 6 <= q[3] <= 13 and b[1] < 0 and q[2] * abs(b[1]) >= q[3] * c * .8
    good = [q for q in R if ok(q)]
    q = good[0] if good else R[0]
    b = _lpfit(lp, *q[1:])[1]
    cur = lambda t: (lambda a: b[0] + a ** q[2] * (b[1] + b[2] * np.cos(q[3] * np.log(a)) + b[3] * np.sin(q[3] * np.log(a))))(np.maximum(q[1] - t, 1e-3))
    t = np.arange(n)
    f0 = cur(t)
    e = lp - f0
    u = e - e.mean()
    ph = float(np.clip((u[1:] @ u[:-1]) / (u[:-1] @ u[:-1]), 0, .999))
    h = np.arange(1, H + 1)
    fut = cur(np.minimum(n - 1 + h, q[1] - .5)) + u[-1] * ph ** h
    s = np.std(u[1:] - ph * u[:-1])
    sd = s * np.sqrt(np.cumsum(ph ** (2 * (h - 1))))
    P = np.exp(fut + sd * 0 + np.cumsum(d.rng().normal(0, 1, (2000, H)), 1) / np.sqrt(h) * sd)
    tcs = np.array([r[1] for r in (good or R)[:max(5, len(R) // 2)]]) - (n - 1)
    pt = [("table", pd.DataFrame([["Critical time, periods after the last one", q[1] - n + 1], ["m, power", q[2]], ["ω, frequency", q[3]], ["B, size of the growth", b[1]], ["C, size of the oscillations", np.hypot(b[2], b[3])], ["Damping, m|B| / (ω|C|)", q[2] * abs(b[1]) / max(q[3] * np.hypot(b[2], b[3]), 1e-12)], ["R²", 1 - e.var() / lp.var()], ["Fits that satisfy the bubble conditions, %", 100 * len(good) / len(R)]], columns=["Feature", "Value"]), "Best curve", "Conditions: 0.1 ≤ m ≤ 0.9, 6 ≤ ω ≤ 13, B < 0, damping of at least 0.8."),
          ("note", "The conditions of a bubble hold for the best fit." if good else "No fit satisfies the conditions of a bubble: read the curve as a description, not as a warning.", "warning" if good else "info"),
          ("comp", {"Logarithm of the price": lp, "Fitted curve": f0, "Distance": e}, "Fitted curve"), ("table", pd.DataFrame([{"Critical time, periods ahead": r[1] - n + 1, "m": r[2], "ω": r[3], "Sum of squares": r[0], "Conditions": "yes" if ok(r) else "no"} for r in R[:12]]), "Best fits", ""),
          ("bar", [f"fit {i + 1}" for i in range(len(tcs[:20]))], tcs[:20], "Critical time of the best fits", "Periods ahead")]
    return Fc(np.median(P, 0), paths=P, fit=np.r_[np.full(len(y) - n, np.nan), np.exp(f0)], k=7, label=f"critical time {q[1] - n + 1:.0f} periods ahead", parts=pt)
