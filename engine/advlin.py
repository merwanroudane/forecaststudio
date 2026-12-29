"""Advanced linear models: structural and Bayesian structural, long memory, changing coefficients, model averaging, Bayesian VAR, VAR with changing coefficients and volatility, VECM, factors, threshold VAR.

Developed by Dr Merwan Roudane (merwanroudane920@gmail.com, https://github.com/merwanroudane).
"""
import numpy as np
import pandas as pd
from numba import njit
from scipy import optimize, special, stats
from . import arima as am
from .base import ModelError
from .fc import B, F, Fc, I, L, S, method, seastest
from .linear import BOOT, IC, VO, dets, recur, system, varfit, varic, varpaths
from .nlar import DF, PL, SIM, arlag, finish, lagm, prep
from .smooth import _sd, _tab


# ==================================================================== structural models
LV = {"auto": "Best by the criterion", "ll": "Local level", "llt": "Local linear trend", "smooth": "Smooth trend", "rwd": "Random walk with drift", "det": "Fixed trend", "damp": "Damped trend"}


@method("ucm", "Structural time series (unobserved components)", "adv1", [S("lv", "Trend", LV), S("se", "Season", {"auto": "Changing, when present", "sto": "Changing", "det": "Fixed", "trig": "Trigonometric, changing", "no": "None"}), B("cy", "Cycle", False), I("ar", "Autoregressive part", 0, 0, 4), S("ic", "Criterion", IC)], ref="Harvey (1989); Durbin and Koopman (2012)", pk="stats::StructTS, KFAS; statsmodels UnobservedComponents; Stata ucm; STAMP", x=1, slow=1,
        desc="Trend, season, cycle and predictors that change through time, by the Kalman filter", when="The parts of the series are of interest, and there are gaps or changes in them.", steps=["Write level, slope, season and cycle as states.", "Estimate their variances by maximum likelihood.", "Filter, smooth and forecast with the Kalman filter."], eq="y_t = μ_t + γ_t + ψ_t + x_t'β + ε_t", can=dict(season=1, breaks=1), sens=("lv", ["ll", "llt", "smooth", "rwd"]), minn=16)
def f_ucm(y, H, d, o):
    from statsmodels.tsa.statespace.structural import UnobservedComponents as U
    c, sc = y.mean(), y.std() or 1.
    z = (y - c) / sc
    s = d.s if d.s > 1 and len(y) > 2 * d.s + 4 and d.s <= 60 else 1
    X = Xf = None
    if d.X is not None and d.X.shape[1]:
        mx, sx = d.X.mean(0), d.X.std(0) + 1e-12
        X, Xf = (d.X - mx) / sx, (d.Xf - mx) / sx
    TR = {"ll": "local level", "llt": "local linear trend", "smooth": "smooth trend", "rwd": "random walk with drift", "det": "deterministic trend"}
    lv = [o["lv"]] if o["lv"] != "auto" else ["ll", "llt", "smooth", "rwd"]
    se = o["se"] if s > 1 else "no"
    if se == "auto":
        se = "sto" if seastest(z - np.polyval(np.polyfit(np.arange(len(z)), z, 1), np.arange(len(z))), s) else "no"
    kw = {}
    if se in ("sto", "det"):
        kw = dict(seasonal=s, stochastic_seasonal=se == "sto")
    if se == "trig":
        kw = dict(freq_seasonal=[dict(period=s, harmonics=min(s // 2, 6))], stochastic_freq_seasonal=[True])
    if o["cy"]:
        kw |= dict(cycle=True, stochastic_cycle=True, damped_cycle=True)
    if o["ar"]:
        kw["autoregressive"] = o["ar"]
    R = []
    for i, l in enumerate(lv):
        try:
            m = U(z, "local linear trend", exog=X, **kw) if l == "damp" else U(z, TR[l], exog=X, **kw)
            r = m.fit(disp=0, maxiter=200, method="lbfgs")
            if np.isfinite(r.llf):
                R.append((getattr(r, o["ic"]), l, r))
        except (ValueError, np.linalg.LinAlgError):
            pass
        d.cb((i + 1) / len(lv))
    if not R:
        raise ModelError("The structural model could not be estimated.")
    v, l, r = min(R, key=lambda q: q[0])
    f = r.get_forecast(H, exog=Xf)
    mean, sd = np.asarray(f.predicted_mean), np.sqrt(np.asarray(f.var_pred_mean))
    k = r.loglikelihood_burn
    fit = np.asarray(r.fittedvalues).copy()
    fit[:max(k, 1)] = np.nan
    pt = []
    if d.show:
        se_ = np.asarray(r.bse)
        pt = [("coef", [n.replace("sigma2.", "Variance: ").replace("beta.x", "Predictor ").replace("ar.L", "AR ") for n in r.model.param_names], np.asarray(r.params), se_, "Estimates for the standardised series", f"{IC[o['ic']]} {v:.2f}. A variance of zero means that the part is fixed.")]
        C = {"Trend": c + sc * r.level.smoothed}
        if "trend" in LV[l].lower() and hasattr(r, "trend") and r.trend is not None and l in ("llt", "smooth"):
            C["Slope"] = sc * r.trend.smoothed
        if kw.get("seasonal"):
            C["Season"] = sc * r.seasonal.smoothed
        if se == "trig":
            C["Season"] = sc * r.freq_seasonal[0].smoothed
        if o["cy"]:
            C["Cycle"] = sc * r.cycle.smoothed
        if o["ar"]:
            C["Autoregressive part"] = sc * r.autoregressive.smoothed
        pt.append(("comp", C, "Parts of the series, using the whole sample"))
        if len(R) > 1:
            pt.append(("table", pd.DataFrame([{"Trend": LV[q[1]], IC[o["ic"]]: q[0]} for q in sorted(R, key=lambda q: q[0])]), "Trends compared", ""))
        if o["cy"]:
            j = [i for i, n in enumerate(r.model.param_names) if "frequency.cycle" in n]
            if j:
                pt.append(("table", pd.DataFrame([["Length of the cycle, periods", 2 * np.pi / np.asarray(r.params)[j[0]]]], columns=["Feature", "Value"]), "Cycle", ""))
    return Fc(c + sc * mean, sd=sc * sd, fit=c + sc * fit, k=len(r.params), label=f"{LV[l].lower()}{'' if se == 'no' else ', season'}{', cycle' if o['cy'] else ''}", parts=pt, ll=float(r.llf))


@method("bsts", "Bayesian structural time series", "adv1", [S("tr", "Trend", {"level": "Local level", "trend": "Local linear trend", "semi": "Semilocal trend (slope returns to a mean)"}), B("sea", "Season", True), F("ms", "Expected number of predictors", 3., .5, 20., step=.5), I("draws", "Draws", 1000, 200, 10000, quick=300, deep=4000, step=200)], ref="Scott and Varian (2014)", pk="bsts, CausalImpact; TensorFlow Probability", x=1, slow=2,
        desc="Structural model with spike-and-slab choice among many predictors", when="Many candidate predictors, little theory.", steps=["Gibbs sampler: states, variances, and which predictors enter.", "Average over all models drawn.", "Simulate the future from every draw."], eq="y_t = μ_t + γ_t + x_t'β + ε_t,  β spike and slab", can=dict(season=1, breaks=1), minn=20, sens=("tr", ["level", "semi"]))
def f_bsts(y, H, d, o):
    from .bsts import Bsts
    n = len(y)
    s = d.s if o["sea"] and 1 < d.s <= 24 and n > 2 * d.s + 4 else 1
    X = np.vstack([d.X, d.Xf]) if d.X is not None and d.X.shape[1] else None
    m = Bsts(np.r_[y, np.zeros(H)], X, d.xn if X is not None else [], np.arange(n + H) < n, trend=o["tr"], season=s, draws=int(o["draws"]), msize=min(o["ms"], X.shape[1]) if X is not None else 1., seed=d.seed)
    P = m.draws[:, n:]
    pt = [("comp", {"Trend": m.level[:, :n].mean(0)} | ({"Season": m.season[:, :n].mean(0)} if s > 1 else {}) | ({"Predictors": m.reg[:, :n].mean(0)} if X is not None else {}), "Parts of the series, posterior means")]
    if X is not None:
        inc = np.mean(m.G != 0, 0) if m.G.shape[1] == X.shape[1] else np.mean(m.B != 0, 0)
        pt.append(("bar", d.xn, inc, "Probability that a predictor enters", ""))
        pt.append(("table", pd.DataFrame({"Predictor": d.xn, "Probability": inc, "Mean effect": m.B.mean(0), "2.5%": np.quantile(m.B, .025, 0), "97.5%": np.quantile(m.B, .975, 0)}), "Predictors", "Effects include the draws in which the predictor is out."))
    pe = np.asarray(m.pe, float)
    fit = y - pe[:n] if len(pe) >= n else np.full(n, np.nan)
    return Fc(P.mean(0), paths=P, fit=np.r_[[np.nan] * 3, fit[3:]], k=4, label=f"{ {'level': 'local level', 'trend': 'local trend', 'semi': 'semilocal trend'}[o['tr']]}{', season' if s > 1 else ''}", parts=pt)


@method("arfima", "ARFIMA: long memory", "adv1", [I("p", "AR order (-1: chosen)", -1, -1, 5), I("q", "MA order (-1: chosen)", -1, -1, 5), S("ic", "Criterion", IC), S("di", "Whole differences", {"auto": "By a test", "0": "0", "1": "1"})], ref="Granger and Joyeux (1980); Hosking (1981); Sowell (1992)", pk="forecast::arfima, arfima, fracdiff; Stata arfima", slow=1,
        desc="Fractional differences: shocks die out slowly", when="Autocorrelations that fall slowly without a unit root: inflation, volatility, river flows.", steps=["Choose whole differences by a test.", "Estimate the fractional part and the ARMA part by exact maximum likelihood.", "Forecast with the whole past."], eq="(1 − L)^d φ(L)(y_t − μ) = θ(L) ε_t", minn=30)
def f_arfima(y, H, d, o):
    from .arfima import Arfima, choose
    di = None if o["di"] == "auto" else int(o["di"])
    if len(y) > 2000:
        raise ModelError("The exact likelihood of this model is slow above 2000 periods. Choose a shorter sample.")
    T = None
    if o["p"] < 0 or o["q"] < 0:
        m, T = choose(y, mxp=2 if o["p"] < 0 else o["p"], mxq=2 if o["q"] < 0 else o["q"], dint=di, ic=o["ic"], cb=d.cb)
    else:
        m = Arfima(y, (o["p"], di if di is not None else am.ndiffs(y, "kpss", False, .05, 1)[0], o["q"])).fit()
    f, se = m.forecast(H)
    pt = []
    if d.show:
        v = np.sqrt(np.maximum(np.diag(m.cov()), 0))
        c = np.asarray(m.coef(), float)
        nm = list(m.names)
        nm = nm + [f"Coefficient {i}" for i in range(len(nm) + 1, len(c) + 1)]
        pt = [("coef", nm[:len(c)], c, v[:len(c)] if len(v) >= len(c) else np.r_[v, np.full(len(c) - len(v), np.nan)], "Coefficients", f"Fractional part {m.frac:.3f}; whole differences {m.order[1]}.")]
        if T:
            pt.append(("table", pd.DataFrame([{"p": t["p"], "q": t["q"], "d": t["frac"], IC[o["ic"]]: t["ic"]} for t in sorted(T, key=lambda t: t["ic"]) if np.isfinite(t["ic"])]), "Models that were tried", "The first row is used."))
    return Fc(f, sd=se, fit=m.fitted(), k=m.npar, label=m.label(), parts=pt, ll=m.loglik)


# ==================================================================== coefficients that change
@njit(cache=True)
def _tvp(Y, X, b0, P0, lam, kap, s0):
    """Kalman filter with forgetting of coefficients (lam) and of the error variance (kap)."""
    n, k = X.shape
    b, P, s2 = b0.copy(), P0.copy(), s0
    f, v, Bt, S = np.empty(n), np.empty(n), np.empty((n, k)), np.empty(n)
    for t in range(n):
        R = P / lam
        x = X[t]
        Rx = R @ x
        q = x @ Rx
        f[t] = x @ b
        v[t] = s2 + q
        e = Y[t] - f[t]
        s2 = kap * s2 + (1 - kap) * max(e * e * s2 / (s2 + q), 1e-300) if kap < 1 else s2 * (t + 5) / (t + 6) + e * e * s2 / (s2 + q) / (t + 6)
        K = Rx / v[t]
        b = b + K * e
        P = R - np.outer(K, Rx)
        Bt[t] = b
        S[t] = s2
    return f, v, Bt, S, b, P, s2


def tvfilter(Y, X, lam, kap):
    v = Y.var() + 1e-12
    P0 = np.diag(np.r_[v * 4, 4 * v / (X[:, 1:].var(0) + 1e-12)]) if X.shape[1] > 1 else np.array([[4 * v]])
    r = _tvp(Y, X, np.zeros(X.shape[1]), P0, lam, kap, v / 4)
    t0 = min(X.shape[1] + 5, len(Y) // 3)
    e = Y - r[0]
    return r, float(-.5 * (np.log(2 * np.pi * r[1][t0:]) + e[t0:] ** 2 / r[1][t0:]).sum())


@method("tvpar", "Regression with changing coefficients (TVP)", "adv1", PL + [S("lam", "Forgetting of the coefficients", {"0": "Chosen by the predictive likelihood", "0.99": "0.99", "0.98": "0.98", "0.95": "0.95", "0.9": "0.90", "1": "1 (constant)"}), S("kap", "Forgetting of the variance", {"0.97": "0.97", "0.94": "0.94", "1": "1 (constant)", "0": "Chosen"})] + SIM, ref="Cooley and Prescott (1976); West and Harrison (1997); Koop and Korobilis (2013)", pk="tvReg, dlm, bvarsv; dma", x=1,
        desc="Every coefficient is a random walk; the variance follows too", when="Relations that shift slowly: inflation dynamics, exchange rates.", steps=["Own lags and predictors.", "Kalman filter; recent errors move the coefficients.", "Choose the speed of change by the predictive likelihood.", "Simulate with the last coefficients moving on."], eq="y_t = x_t'β_t + ε_t,  β_t = β_{t−1} + η_t", can=dict(breaks=1, vol=1), sens=("lam", ["1", "0.99", "0.95"]), minn=25)
def f_tvpar(y, H, d, o):
    z, k = prep(y, o)
    p = o["p"] or min(arlag(z, o["ic"]), 6)
    n = len(z)
    X, Xf, xn = None, None, []
    if d.X is not None and d.X.shape[1]:
        A = np.vstack([d.X, d.Xf])
        A = np.diff(A, axis=0) if k else A
        X, Xf, xn = A[:n], A[n:], d.xn
    Q = np.column_stack([np.ones(n - p), lagm(z, p)] + ([X[p:]] if X is not None else []))
    Y = z[p:]
    G = [(l, a) for l in ([.9, .95, .97, .98, .99, .995, 1.] if o["lam"] == "0" else [float(o["lam"])]) for a in ([.94, .97, 1.] if o["kap"] == "0" else [float(o["kap"])])]
    R = [(tvfilter(Y, Q, *g), g) for g in G]
    ((f, v, Bt, St, b, P, s2), ll), g = max(R, key=lambda r: r[0][1])
    N, rg = int(o["sim"]), d.rng()
    C = np.linalg.cholesky(P + 1e-12 * np.trace(P) * np.eye(len(b)))
    bs = b + rg.standard_normal((N, len(b))) @ C.T
    dr = np.sqrt(max(1 / g[0] - 1, 0)) * C
    e = (Y - f) / np.sqrt(v)
    e = e[len(e) // 5:]
    Lg = np.repeat(z[::-1][:max(p, 1)][None], N, 0)
    out = np.empty((N, H))
    for h in range(H):
        bs = bs + rg.standard_normal((N, len(b))) @ dr.T
        q = np.column_stack([np.ones(N), Lg[:, :p]] + ([np.repeat(Xf[h][None], N, 0)] if X is not None else []))
        w = (q * bs).sum(1) + np.sqrt(s2) * (rg.choice(e, N) if o["shock"] == "boot" else rg.standard_normal(N))
        w = np.clip(w, z.mean() - 12 * z.std() - abs(z[-1] - z.mean()), z.mean() + 12 * z.std() + abs(z[-1] - z.mean()))
        out[:, h] = w
        Lg = np.column_stack([w, Lg[:, :-1]])
    nm = ["Constant"] + [f"Lag {i}" for i in range(1, p + 1)] + xn
    pad = np.full(p + k, np.nan)
    pt = [("lines", {nm[j]: np.r_[pad, Bt[:, j]] for j in range(1, min(len(nm), 9))}, "Coefficients through time", "The first values still depend on the start."), ("lines", {"Standard deviation of the error": np.r_[pad, np.sqrt(St)]}, "Volatility through time", ""), ("table", pd.DataFrame({"Coefficient": nm, "First quarter of the sample": Bt[:max(len(Bt) // 4, 1)].mean(0), "Last": b, "Std. error": np.sqrt(np.diag(P))}), "Coefficients", f"Forgetting: coefficients {g[0]:g}, variance {g[1]:g}.")]
    if len(R) > 1:
        pt.append(("table", pd.DataFrame([{"Coefficients": q[0], "Variance": q[1], "Log predictive likelihood": r[1]} for r, q in sorted(R, key=lambda r: -r[0][1])]), "Forgetting factors", "The first row is used."))
    r = finish(y, k, out, np.r_[np.full(len(Q) // 10, np.nan), f[len(Q) // 10:]], k=len(b) + 1, label=f"{p} lags, forgetting {g[0]:g}", parts=pt)
    r.mean = np.median(r.paths, 0)
    return r


@method("dma", "Dynamic model averaging and selection", "adv1", PL + [S("how", "Use", {"dma": "Average of the models (DMA)", "dms": "Best model at each date (DMS)"}), F("lam", "Forgetting of the coefficients", .99, .9, 1., step=.01), F("al", "Forgetting of the model weights", .99, .9, 1., step=.01), F("kap", "Forgetting of the variance", .97, .9, 1., step=.01)] + SIM, ref="Raftery, Kárný and Ettler (2010); Koop and Korobilis (2012)", pk="eDMA, fDMA", x=2, slow=1,
        desc="All combinations of predictors, each with changing coefficients, and weights that change through time", when="The set of useful predictors changes over time.", steps=["List every combination of predictors.", "Filter each one.", "Update the weights by the predictive likelihood, with forgetting.", "Average or select."], eq="ŷ_t = Σ_k π_{t|t−1,k} x^{(k)}_t'β^{(k)}_t", can=dict(breaks=1, vol=1), minn=30)
def f_dma(y, H, d, o):
    z, k = prep(y, o)
    p = o["p"] or min(arlag(z, o["ic"]), 3)
    n, K = len(z), d.X.shape[1]
    if K > 10:
        raise ModelError("Choose at most ten predictors: every combination of them is estimated.")
    A = np.vstack([d.X, d.Xf])
    A = np.diff(A, axis=0) if k else A
    X, Xf = A[:n], A[n:]
    base = np.column_stack([np.ones(n - p), lagm(z, p)])
    Y = z[p:]
    M = [np.flatnonzero([(i >> j) & 1 for j in range(K)]) for i in range(2 ** K)]
    J = len(M)
    Fm, Lk, last = np.empty((J, len(Y))), np.empty((J, len(Y))), []
    for j, s in enumerate(M):
        r, _ = tvfilter(Y, np.column_stack([base, X[p:, s]]), o["lam"], o["kap"])
        Fm[j] = r[0]
        Lk[j] = -.5 * (np.log(2 * np.pi * r[1]) + (Y - r[0]) ** 2 / r[1])
        last.append(r[4:])
        if j % 32 == 0:
            d.cb(j / J)
    W = np.empty((J, len(Y) + 1))
    w = np.full(J, 1 / J)
    for t in range(len(Y)):
        g = w ** o["al"] + 1e-9 / J
        W[:, t] = g / g.sum()
        u = np.log(W[:, t]) + Lk[:, t]
        w = np.exp(u - u.max())
        w /= w.sum()
    g = w ** o["al"] + 1e-9 / J
    W[:, -1] = g / g.sum()
    fit = (W[:, :-1] * Fm).sum(0) if o["how"] == "dma" else Fm[W[:, :-1].argmax(0), np.arange(len(Y))]
    N, rg = int(o["sim"]), d.rng()
    pick = rg.choice(J, N, p=W[:, -1]) if o["how"] == "dma" else np.full(N, W[:, -1].argmax())
    out = np.empty((N, H))
    for j in np.unique(pick):
        i = np.flatnonzero(pick == j)
        b, P, s2 = last[j]
        C = np.linalg.cholesky(P + 1e-12 * np.trace(P) * np.eye(len(b)))
        bs = b + rg.standard_normal((len(i), len(b))) @ C.T
        Lg = np.repeat(z[::-1][:max(p, 1)][None], len(i), 0)
        for h in range(H):
            v = (np.column_stack([np.ones(len(i)), Lg[:, :p], np.repeat(Xf[h, M[j]][None], len(i), 0)]) * bs).sum(1) + rg.normal(0, np.sqrt(s2), len(i))
            v = np.clip(v, z.mean() - 15 * z.std(), z.mean() + 15 * z.std())
            out[i, h] = v
            Lg = np.column_stack([v, Lg[:, :-1]])
    inc = np.array([[W[q, t] for t in range(len(Y) + 1)] for q in range(J)])
    PI = {d.xn[j]: np.r_[np.full(p + k, np.nan), inc[[q for q in range(J) if j in M[q]]].sum(0)[:-1]] for j in range(K)}
    sz = np.array([len(m) for m in M]) @ W
    od = np.argsort(-W[:, -1])[:10]
    pt = [("lines", PI, "Probability that each predictor is useful, through time", ""), ("lines", {"Expected number of predictors": np.r_[np.full(p + k, np.nan), sz[:-1]]}, "Size of the model through time", ""), ("table", pd.DataFrame([{"Predictors": ", ".join(d.xn[i] for i in M[j]) or "none", "Weight for the next period": W[j, -1]} for j in od]), "Models with the largest weight today", f"{J} models.")]
    return finish(y, k, out, fit, k=p + 2, label=f"{J} models", parts=pt)


# ==================================================================== Bayesian VAR
def _mlike(Y, X, b, Oi, S0, v0):
    """Log marginal likelihood of the conjugate model."""
    n, K = Y.shape
    A = Oi + X.T @ X
    C = np.linalg.cholesky(A)
    B_ = np.linalg.solve(A, Oi @ b + X.T @ Y)
    S1 = S0 + Y.T @ Y + b.T @ Oi @ b - B_.T @ A @ B_
    S1 = (S1 + S1.T) / 2
    v1 = v0 + n
    g = lambda v: sum(special.gammaln((v - j) / 2) for j in range(K))
    return -.5 * n * K * np.log(np.pi) + .5 * K * (np.log(np.diag(Oi)).sum() - 2 * np.log(np.diag(C)).sum()) + .5 * v0 * np.linalg.slogdet(S0)[1] - .5 * v1 * np.linalg.slogdet(S1)[1] + g(v1) - g(v0), B_, A, S1, v1


@method("bvar", "Bayesian VAR", "adv1", [I("p", "Lags", 0, 0, 13, "0: 4 for quarterly, 6 for monthly data, 2 otherwise"), S("d", "Series enter", {"0": "In levels", "1": "In first differences"}), F("lam", "Overall tightness λ", 0., 0., 5., "0 chooses it by the marginal likelihood", step=.05), F("dec", "Decay of the lags", 2., 1., 4., step=.5), B("soc", "Sum-of-coefficients prior", True, "Pulls towards unit roots"), B("dio", "Dummy initial observation prior", True, "Allows cointegration"), I("sim", "Draws", 2000, 200, 20000, quick=500, deep=5000, step=500)], ref="Litterman (1986); Doan, Litterman and Sims (1984); Bańbura, Giannone and Reichlin (2010); Giannone, Lenza and Primiceri (2015)", pk="BVAR, bvartools, BVARverse; Stata bayes: var", x=2, tags="sys", slow=1,
        desc="VAR with a Minnesota prior whose strength is learned from the data; allows many series", when="More than three series or short samples, where an ordinary VAR overfits.", steps=["Prior: each series is a random walk (or white noise in differences).", "Choose the tightness by the marginal likelihood.", "Draw coefficients and covariances from the posterior.", "Simulate the future from every draw."], eq="vec(A) ~ N(a₀, Σ ⊗ Ω),  Ω_{ij,l} = λ²/(l^{2α} σ²_j)", can=dict(season=0), sens=("lam", [.05, .1, .2, .5]), minn=20)
def f_bvar(y, H, d, o):
    Y0, Y, df = system(y, d, o)
    n, K = Y.shape
    p = o["p"] or {4: 4, 12: 6}.get(d.s, 2)
    p = min(p, max(1, (n - 8) // 3))
    ar = lambda x: (lambda b, Q: (x[1:] - Q @ b).std(ddof=2))(np.linalg.lstsq(np.column_stack([np.ones(n - 1), x[:-1]]), x[1:], rcond=None)[0], np.column_stack([np.ones(n - 1), x[:-1]]))
    sg = np.array([ar(Y[:, j]) for j in range(K)]) + 1e-12
    unit = 0. if df else 1.
    m0 = Y[:p].mean(0)

    def setup(lam, mu, de):
        Q = np.column_stack([np.ones(n - p)] + [Y[p - i:n - i] for i in range(1, p + 1)])
        W = Y[p:]
        Oi = np.r_[1e-6 / np.mean(sg) ** 0, np.concatenate([(l ** o["dec"] / lam) ** 2 * sg ** 2 for l in range(1, p + 1)])]
        b0 = np.zeros((1 + K * p, K))
        b0[1:K + 1] = np.eye(K) * unit
        Yd, Xd = [], []
        if o["soc"]:
            Yd.append(np.diag(m0) * unit / mu)
            Xd.append(np.column_stack([np.zeros(K)] + [np.diag(m0) / mu] * p))
        if o["dio"]:
            Yd.append(m0[None] * unit / de if df else m0[None] / de)
            Xd.append(np.r_[1 / de, np.tile(m0, p) / de][None])
        return Q, W, np.diag(Oi), b0, (np.vstack(Yd), np.vstack(Xd)) if Yd else None

    def val(v, full=False):
        lam, mu, de = o["lam"] or np.exp(v[0]), np.exp(v[1]), np.exp(v[2])
        Q, W, Oi, b0, D = setup(lam, mu, de)
        S0, v0 = np.diag(sg ** 2) , K + 2
        pr = 0.
        for x, (md, s) in ((lam, (.2, .4)), (mu, (1, 1)), (de, (1, 1))):      # gamma hyperpriors of Giannone, Lenza and Primiceri
            kk = (2 + md ** 2 / s ** 2 + np.sqrt((4 + md ** 2 / s ** 2) * md ** 2 / s ** 2)) / 2
            th = np.sqrt(s ** 2 / kk)
            pr += (kk - 1) * np.log(x) - x / th
        try:
            if D is not None:
                a = _mlike(np.vstack([W, D[0]]), np.vstack([Q, D[1]]), b0, Oi, S0, v0)
                c = _mlike(D[0], D[1], b0, Oi, S0, v0)
                ll = a[0] - c[0]
            else:
                a = _mlike(W, Q, b0, Oi, S0, v0)
                ll = a[0]
        except np.linalg.LinAlgError:
            return 1e10
        return (ll, a, lam, mu, de, Q, W) if full else -(ll + pr)
    r = optimize.minimize(val, [np.log(.2), 0., 0.], method="Nelder-Mead", options=dict(maxiter=150, xatol=1e-2, fatol=1e-2))
    ll, (_, B_, A, S1, v1), lam, mu, de, Q, W = val(r.x, True)
    N, rg = int(o["sim"]), d.rng()
    Ca = np.linalg.cholesky(np.linalg.inv(A))
    Si = np.linalg.cholesky(np.linalg.inv(S1))
    P = np.empty((N, H, K))
    L0 = np.concatenate([Y[-i] for i in range(1, p + 1)])
    G = np.tril(rg.standard_normal((N, K, K)), -1)
    for j in range(K):
        G[:, j, j] = np.sqrt(rg.chisquare(v1 - j, N))
    T_ = np.linalg.inv(np.einsum("ij,njk->nik", Si, G))      # Sigma = T'T
    x = np.repeat(np.r_[1., L0][None], N, 0)
    Bd = B_ + np.einsum("ij,njk,nkl->nil", Ca, rg.standard_normal((N, len(B_), K)), T_)
    for h in range(H):
        v = np.einsum("ni,nij->nj", x, Bd) + np.einsum("nk,nkl->nl", rg.standard_normal((N, K)), T_)
        P[:, h] = v
        x = np.column_stack([np.ones(N), v, x[:, 1:1 + K * (p - 1)]])
    if df:
        P = Y0[-1] + np.cumsum(P, 1)
    med = np.median(P, 0)
    fit = np.r_[np.full(p, np.nan), (Q @ B_)[:, 0]]
    if df:
        fit = np.r_[np.nan, y[:-1] + fit]
    nm = ["Target"] + d.xn
    sdb = np.sqrt(np.diag(np.linalg.inv(A)) * S1[0, 0] / (v1 - K - 1))
    pt = [_tab(["λ, overall tightness", "μ, sum of coefficients", "δ, initial observation", "Log marginal likelihood"], [lam, mu, de, ll], "Prior", "Smaller λ pulls more towards the prior."),
          ("coef", ["Constant"] + [f"{v}, lag {l}" for l in range(1, p + 1) for v in nm], B_[:, 0], sdb, "Equation of the target, posterior mean", "In first differences." if df else "In levels."),
          ("others", nm[1:], Y0[:, 1:], med[:, 1:], np.quantile(P[:, :, 1:], [.025, .975], axis=0), "Forecasts of the companion series")]
    if d.show and not o["lam"]:
        G_ = np.exp(np.linspace(np.log(.02), np.log(2), 25))
        pt.insert(1, ("line", G_, [-val([np.log(g), r.x[1], r.x[2]]) for g in G_], "Marginal likelihood by tightness", "λ", "Log posterior"))
    return Fc(P[:, :, 0].mean(0), paths=P[:, :, 0], fit=fit, k=len(B_) + 1, label=f"{K} series, {p} lags, λ = {lam:.2f}", parts=pt)


@method("tvpvar", "VAR with changing coefficients and stochastic volatility", "adv2", [I("p", "Lags", 1, 1, 4), S("d", "Series enter", {"1": "In first differences", "0": "In levels"}), S("tv", "What changes", {"all": "Coefficients and volatility (TVP-VAR-SV)", "sv": "Volatility only (VAR-SV)", "b": "Coefficients only"}), F("kQ", "Speed of the coefficients", .01, .001, .1, step=.005), I("draws", "Draws", 1000, 200, 5000, quick=300, deep=3000, step=100)], ref="Cogley and Sargent (2005); Primiceri (2005); D'Agostino, Gambetti and Giannone (2013)", pk="bvarsv, shrinkTVP; MATLAB codes of Primiceri", x=2, tags="sys", slow=2,
        desc="All coefficients, links and volatilities drift", when="Two to four macroeconomic series over a period with crises and changes of policy.", steps=["Prior from least squares.", "Gibbs sampler for coefficients, links and log volatilities.", "Simulate the future with drifting coefficients."], eq="Y_t = X_t'B_t + A_t^{-1}Σ_t ε_t", can=dict(breaks=1, vol=1, nonlin=1), minn=50)
def f_tvpvar(y, H, d, o):
    from . import tvvar as tv
    Y0, Y, df = system(y, d, o)
    if Y.shape[1] > 5:
        raise ModelError("Choose at most four companion series: the sampler grows quickly with their number.")
    p, n, K = o["p"], len(Y), Y.shape[1]
    m, s = Y.mean(0), Y.std(0) + 1e-12
    Z = (Y - m) / s
    X = np.column_stack([np.ones(n - p)] + [Z[p - i:n - i] for i in range(1, p + 1)])
    W = Z[p:]
    pri = tv.prior(X, W, 4., 4., 1., d.seed, max(1., n / 40))
    r = tv.bayes(X, W, p, pri, kQ=o["kQ"], tv={"all": (True, True, True), "sv": (False, False, True), "b": (True, True, False)}[o["tv"]], burn=max(300, o["draws"] // 2), keep=o["draws"], thin=1, chains=2, H=H, seed=d.seed, cb=None)
    P = np.asarray(r["y"], float) * s + m
    if df:
        P = Y0[-1] + np.cumsum(P, 1)
    B_, S_ = np.asarray(r["B"], float), np.asarray(r["S"], float)
    med = B_.mean(0)
    fit = (np.r_[med[:1], med[:-1]][:, :, 0] * X).sum(1) if med.shape[1] == X.shape[1] else (np.r_[med[:1], med[:-1]][:, 0] * X).sum(1)
    fit = np.r_[np.full(p, np.nan), fit * s[0] + m[0]]
    if df:
        fit = np.r_[np.nan, y[:-1] + fit]
    vol = np.sqrt(S_[:, :, 0, 0]) * s[0]
    pad = np.full(p + int(df), np.nan)
    nm = ["Target"] + d.xn
    bb = med[:, :, 0] if med.shape[1] == X.shape[1] else med[:, 0]
    pt = [("band", np.r_[pad, vol.mean(0)], np.r_[pad, np.quantile(vol, .16, 0)], np.r_[pad, np.quantile(vol, .84, 0)], "Volatility of the shocks to the target"),
          ("lines", {f"{v}, lag 1": np.r_[pad, bb[:, 1 + j]] for j, v in enumerate(nm)}, "Coefficients of the target equation through time", "For standardised series.")]
    return Fc(np.median(P[:, :, 0], 0), paths=np.clip(P[:, :, 0], *np.quantile(P[:, :, 0], [.0005, .9995])), fit=fit, k=X.shape[1] + 1, label=f"{K} series, {p} lag(s)", parts=pt)


# ==================================================================== VECM, factors, threshold systems
@method("vecm", "Vector error correction", "adv1", [I("p", "Lags in levels", 0, 0, 12, "0 chooses the number by BIC"), I("r", "Cointegrating relations", -1, -1, 6, "-1: by the trace test"), S("case", "Deterministic terms", {3: "Constant outside the relations", 2: "Constant inside", 4: "Trend inside", 1: "None"}), B("sea", "Seasonal dummies", False)] + BOOT, ref="Johansen (1995); Engle and Yoo (1987)", pk="vars, tsDyn, urca; statsmodels VECM; Stata vec", x=2, tags="sys", desc="Short-run dynamics with long-run relations that hold", when="Series that share common trends: rates of several maturities, prices of related goods, income and consumption.",
        steps=["Choose the lags of the VAR in levels.", "Trace test for the number of relations.", "Reduced rank regression.", "Forecast through the VAR in levels."], eq="ΔY_t = αβ'Y_{t−1} + ΣΓ_iΔY_{t−i} + μ + ε_t", minn=30, sens=("r", [0, 1, 2]))
def f_vecm(y, H, d, o):
    from . import joh
    Y = np.column_stack([y, d.X])
    n, K = Y.shape
    if K > 7:
        raise ModelError("Choose at most six companion series.")
    case = int(o["case"])
    D1 = np.ones((n, 1))
    p = o["p"] or max(varic(Y, max(2, min(8, (n - 10) // (2 * K + 2))), D1, "bic")[0], 1)
    sc = Y.std(0) + 1e-12
    Z = Y / sc
    dum = lambda a, b: np.column_stack([(np.arange(a, b) % d.s == j) - 1 / d.s for j in range(1, d.s)]) if o["sea"] and d.s > 1 else None
    F0 = dum(0, n)
    R0_, R1_, Z2 = joh.parts(Z, p, case, F0)
    r0, r1 = joh.purge(R0_, Z2), joh.purge(R1_, Z2)
    ev, V, *_ = joh.rrr(r0, r1)
    T = len(R0_)
    tr = np.array([-T * np.log(1 - ev[j:K]).sum() for j in range(K)])
    cv = [joh.MHM[case][K - j - 1] if K - j <= 6 else np.nan for j in range(K)]
    r = o["r"]
    if r < 0:
        r = next((j for j in range(K) if tr[j] < (cv[j] if np.isfinite(cv[j]) else np.inf)), K)
        r = min(r, K - 1) if r == K else r
    r = min(r, K)
    be = V[:, :r]
    if r:
        be = be / np.where(np.abs(be[0]) > 1e-8, be[0], 1)
    X = np.column_stack([R1_ @ be, Z2]) if r else Z2
    if X.shape[1] == 0:
        C_, E = np.zeros((0, K)), R0_
    else:
        C_ = np.linalg.lstsq(X, R0_, rcond=None)[0]
        E = R0_ - X @ C_
    al = C_[:r]
    N, rg = int(o["sim"]), d.rng()
    Sg = E.T @ E / max(T - X.shape[1], 1)
    Ch = np.linalg.cholesky(Sg + 1e-12 * np.eye(K))
    Ff = dum(n, n + H)

    def go(U):
        M = len(U)
        lv, dl = np.repeat(Z[-1][None], M, 0), [np.repeat((Z[-i] - Z[-i - 1])[None], M, 0) for i in range(1, p)]
        out = np.empty((M, H, K))
        for h in range(H):
            t = n + h + 1
            L1 = np.column_stack([lv] + ([np.ones(M)] if case == 2 else [np.full(M, t - 1. if False else t)] if case == 4 else []))
            u = [np.ones((M, 1))] * (case >= 3) + [np.full((M, 1), float(t))] * (case == 5) + ([np.repeat(Ff[h][None], M, 0)] if Ff is not None else []) + dl
            x = np.column_stack(([L1 @ be] if r else []) + u) if (r or u) else np.zeros((M, 0))
            g = x @ C_ + U[:, h]
            lv = lv + g
            dl = [g] + dl[:-1] if p > 1 else []
            out[:, h] = lv
        return out * sc
    f = go(np.zeros((1, H, K)))[0]
    P = go(E[rg.integers(0, T, (N, H))] - E.mean(0) if o["boot"] else rg.standard_normal((N, H, K)) @ Ch.T)
    nm = ["Target"] + d.xn
    fit = np.r_[np.full(n - T, np.nan), (Z[n - T - 1:-1, 0] + (R0_ - E)[:, 0]) * sc[0]]
    pt = [("table", pd.DataFrame([{"Relations at most": j, "Eigenvalue": ev[j], "Trace statistic": tr[j], "5% critical value": cv[j]} for j in range(K)]), "Trace test", f"{r} relation(s) used, {p} lag(s) in levels.")]
    if r:
        w = be[:K] / sc[:, None]
        w = w / np.where(np.abs(w[0]) > 0, w[0], 1)
        pt.append(("table", pd.DataFrame(w, columns=[f"Relation {j + 1}" for j in range(r)]).assign(Series=nm)[["Series"] + [f"Relation {j + 1}" for j in range(r)]], "Long-run relations", "The coefficient of the target is set to one."))
        pt.append(("table", pd.DataFrame((al * sc / sc[0]).T, columns=[f"Relation {j + 1}" for j in range(r)]).assign(Series=nm)[["Series"] + [f"Relation {j + 1}" for j in range(r)]], "Speed of adjustment", "A negative value for the target means that it returns to the relation."))
        G = R1_ @ be
        pt.append(("lines", {f"Relation {j + 1}": np.r_[np.full(n - T, np.nan), G[:, j] - G[:, j].mean()] for j in range(r)}, "Distance from the long-run relations", ""))
    pt.append(("others", nm[1:], Y[:, 1:], f[:, 1:], np.quantile(P[:, :, 1:], [.025, .975], axis=0), "Forecasts of the companion series"))
    return Fc(f[:, 0], paths=P[:, :, 0], fit=fit, k=X.shape[1] + r + 1, label=f"{K} series, {r} relation(s), {p} lag(s)", parts=pt)


def factors(X, r=0, mx=8):
    """Principal components of standardised series and the criteria of Bai and Ng."""
    T, N = X.shape
    m, s = X.mean(0), X.std(0) + 1e-12
    Z = (X - m) / s
    U, D_, Vt = np.linalg.svd(Z, full_matrices=False)
    ev = D_ ** 2 / (T * N)
    mx = min(mx, min(T, N) - 1) or 1
    V = [ev[k:].sum() for k in range(mx + 1)]
    pen = (N + T) / (N * T) * np.log(min(N, T))
    ic = [np.log(max(V[k], 1e-12)) + k * pen for k in range(mx + 1)]
    r = r or max(1, int(np.argmin(ic[1:])) + 1)
    r = min(r, min(T, N))
    Fa = U[:, :r] * np.sqrt(T)
    return Fa, Vt[:r].T * D_[:r] / np.sqrt(T), ev, np.array(ic), r


@method("favar", "Factor models: diffusion index, FAVAR", "adv1", [S("how", "Use of the factors", {"di": "Diffusion index, direct regressions", "favar": "Factor-augmented VAR"}), I("r", "Factors", 0, 0, 10, "0 chooses the number by the criterion of Bai and Ng"), S("tg", "Predictors enter the factors", {"all": "All", "tar": "Only those related to the target (targeted)"}), S("tx", "Predictors", {"auto": "Differenced when they have a unit root", "lev": "In levels"}), I("p", "Lags", 0, 0, 8, "0 chooses the number by BIC"), DF] + BOOT, ref="Stock and Watson (2002); Bernanke, Boivin and Eliasz (2005); Bai and Ng (2002, 2008)", pk="dfms, BOJ codes; statsmodels DynamicFactor", x=2, tags="sys",
        desc="A few factors summarise many predictors", when="Many related predictors: surveys, prices, sectors.", steps=["Make the predictors stationary and standardise them.", "Extract principal components.", "Regress the future of the target on factors and own lags, for each horizon; or estimate a VAR of target and factors."], eq="x_t = Λf_t + e_t;  y_{t+h} = α_h + β_h'f_t + γ_h(L)y_t + u", minn=30, sens=("r", [1, 2, 3, 4]))
def f_favar(y, H, d, o):
    z, k = prep(y, o)
    X = d.X.copy()
    if o["tx"] == "auto":
        X = np.column_stack([np.r_[np.nan, np.diff(x)] if am.ndiffs(x, "kpss", False, .05, 1)[0] else x for x in X.T])
    cut = 1 if o["tx"] == "auto" or k else 0
    X, z, Yl = X[cut:], z[-(len(y) - cut):], y[cut:]
    keep = np.arange(X.shape[1])
    if o["tg"] == "tar" and X.shape[1] > 3:
        Q = np.column_stack([np.ones(len(z) - 1), z[:-1]])
        t = np.array([(lambda b, e, A: abs(b[-1]) / np.sqrt(e @ e / (len(e) - 3) * np.linalg.inv(A.T @ A)[-1, -1]))(*(lambda A: (lambda b: (b, z[1:] - A @ b, A))(np.linalg.lstsq(A, z[1:], rcond=None)[0]))(np.column_stack([Q, X[:-1, j]]))) for j in range(X.shape[1])])
        keep = np.flatnonzero(t > 1.65)
        keep = keep if len(keep) >= 2 else np.argsort(-t)[:2]
    ok = X[:, keep].std(0) > 0
    keep = keep[ok]
    if not len(keep):
        raise ModelError("The predictors do not vary in this sample.")
    Fa, La, ev, ic, r = factors(X[:, keep], o["r"])
    n = len(z)
    pt = [("lines", {f"Factor {j + 1}": np.r_[np.full(len(y) - n, np.nan), Fa[:, j]] for j in range(r)}, "Factors", "Standardised."),
          ("bar", [str(i + 1) for i in range(min(10, len(ev)))], 100 * ev[:10], "Variance of the predictors explained by each component, %", ""),
          ("table", pd.DataFrame(La, columns=[f"Factor {j + 1}" for j in range(r)]).assign(Predictor=[d.xn[j] for j in keep])[["Predictor"] + [f"Factor {j + 1}" for j in range(r)]], "Loadings", f"{len(keep)} predictors, {r} factor(s).")]
    N, rg = int(o["sim"]), d.rng()
    if o["how"] == "favar":
        Y = np.column_stack([z, Fa])
        D = np.ones((n + H, 1))
        p = o["p"] or varic(Y, max(1, min(6, (n - 5) // (r + 3) // 2)), D, "bic")[0]
        B_, E, Q = varfit(Y, p, D[:n])
        C = np.linalg.cholesky(E.T @ E / max(len(E) - Q.shape[1], 1) + 1e-12 * np.eye(r + 1))
        f, P = varpaths(Y, p, B_, D[n:], H, C, N, rg, E - E.mean(0) if o["boot"] else None)
        fit = np.r_[np.full(p, np.nan), (Q @ B_)[:, 0]]
        f, P = f[:, 0], P[:, :, 0]
        if k:
            f, P, fit = y[-1] + np.cumsum(f), y[-1] + np.cumsum(P, 1), Yl - z + fit
        return Fc(f, paths=P, fit=np.r_[np.full(len(y) - n, np.nan), fit], k=Q.shape[1] + 1, label=f"FAVAR, {r} factor(s), {p} lag(s)", parts=pt)
    f, sd, fit, p1, co = np.empty(H), np.empty(H), np.full(n, np.nan), None, None
    for h in range(1, H + 1):
        best = None
        for p in ([o["p"]] if o["p"] else range(0, min(4, n // 12) + 1)):
            t = np.arange(max(p - 1, 0), n - h)
            A = lambda t: np.column_stack([np.ones(len(t)), Fa[t]] + [z[t - i] for i in range(p)])
            Q, Y = A(t), Yl[t + h] - (Yl[t] if k else 0)
            if len(t) < Q.shape[1] + 5:
                continue
            b = np.linalg.lstsq(Q, Y, rcond=None)[0]
            e = Y - Q @ b
            v = len(e) * np.log(e @ e / len(e)) + np.log(len(e)) * Q.shape[1] + len(e) * 0
            if best is None or v / len(e) < best[0]:
                best = (v / len(e), p, b, e, Q, t, (A(np.array([n - 1])) @ b)[0], A(np.array([n - 1]))[0])
        if best is None:
            raise ModelError("The horizon is too long for direct regressions on this sample. Choose the factor-augmented VAR.")
        _, p, b, e, Q, t, v, x = best
        s2 = e @ e / max(len(e) - len(b), 1)
        f[h - 1] = v + (y[-1] if k else 0)
        sd[h - 1] = np.sqrt(s2 * (1 + x @ np.linalg.pinv(Q.T @ Q) @ x))
        if h == 1:
            fit[t + 1] = Q @ b + (Yl[t] if k else 0)
            co = ("coef", ["Constant"] + [f"Factor {j + 1}" for j in range(r)] + [f"Own lag {i + 1}" for i in range(p)], b, np.sqrt(np.maximum(np.diag(np.linalg.pinv(Q.T @ Q)) * s2, 0)), "Regression for one step ahead", "")
    return Fc(f, sd=np.maximum.accumulate(sd), fit=np.r_[np.full(len(y) - n, np.nan), fit], k=r + 2, label=f"diffusion index, {r} factor(s)", parts=[co] + pt)


@method("tvar", "Threshold VAR", "adv2", [I("p", "Lags", 0, 0, 6, "0 chooses the number by BIC"), S("d", "Series enter", {"0": "In levels", "1": "In first differences", "auto": "By unit root tests"}), I("tv", "Threshold series", 1, 1, 8, "1 is the target, 2 the first companion, and so on"), I("dl", "Delay", 1, 1, 6), F("trim", "Smallest share of a regime", .15, .1, .35, step=.05)] + BOOT, ref="Tsay (1998); Balke (2000)", pk="tsDyn::TVAR", x=2, tags="sys", desc="Two VARs; a threshold on one series decides which one holds", when="Different dynamics in expansion and recession, in tight and easy credit.", steps=["Search the threshold that minimises the determinant of the errors.", "Estimate a VAR in each regime.", "Simulate; the regime follows the simulated series."], eq="Y_t = A^{(j)}(L)Y_t + ε_t^{(j)},  j by q_{t−d} ≶ γ", can=dict(nonlin=1), minn=50)
def f_tvar(y, H, d, o):
    Y0, Y, df = system(y, d, o)
    n, K = Y.shape
    if o["tv"] > K:
        raise ModelError(f"There are {K} series. Choose a smaller number for the threshold series.")
    p = o["p"] or varic(Y, max(1, min(4, (n - 10) // (2 * K + 2) // 2)), np.ones((n, 1)), "bic")[0]
    m = max(p, o["dl"])
    Q = np.column_stack([np.ones(n - m)] + [Y[m - i:n - i] for i in range(1, p + 1)])
    W, q = Y[m:], Y[m - o["dl"]:n - o["dl"], o["tv"] - 1]
    lo = max(int(o["trim"] * len(q)), Q.shape[1] + K + 1)
    if 2 * lo >= len(q):
        raise ModelError("The sample is too short for two regimes with these lags and series.")
    qs = np.sort(q)
    G = np.unique(qs[lo - 1:len(q) - lo])
    G = G[np.linspace(0, len(G) - 1, min(len(G), 200)).astype(int)]

    def fit(g):
        E, Bs = np.empty_like(W), []
        for a in (q <= g, q > g):
            b = np.linalg.lstsq(Q[a], W[a], rcond=None)[0]
            E[a] = W[a] - Q[a] @ b
            Bs.append(b)
        return E, Bs
    v = [np.linalg.slogdet(fit(g)[0].T @ fit(g)[0])[1] for g in G]
    g = G[int(np.argmin(v))]
    E, Bs = fit(g)
    rgm = (q > g).astype(int)
    N, rg = int(o["sim"]), d.rng()
    Lg = [np.repeat(Y[-i][None], N, 0) for i in range(1, m + 1)]
    Es = [E[rgm == j] - E[rgm == j].mean(0) for j in (0, 1)]
    P = np.empty((N, H, K))
    for h in range(H):
        s = (Lg[o["dl"] - 1][:, o["tv"] - 1] > g).astype(int)
        x = np.column_stack([np.ones(N)] + Lg[:p])
        u = np.where(s[:, None] == 0, Es[0][rg.integers(0, len(Es[0]), N)], Es[1][rg.integers(0, len(Es[1]), N)])
        w = np.where(s[:, None] == 0, x @ Bs[0], x @ Bs[1]) + u
        w = np.clip(w, Y.mean(0) - 15 * Y.std(0), Y.mean(0) + 15 * Y.std(0))
        P[:, h] = w
        Lg = [w] + Lg[:-1]
    if df:
        P = Y0[-1] + np.cumsum(P, 1)
    fitv = np.r_[np.full(m, np.nan), (W - E)[:, 0]]
    if df:
        fitv = np.r_[np.nan, y[:-1] + fitv]
    nm = ["Target"] + d.xn
    cn = ["Constant"] + [f"{v}, lag {l}" for l in range(1, p + 1) for v in nm]
    pt = [("table", pd.DataFrame({"Coefficient": cn, f"{nm[o['tv'] - 1]} up to {g:.4g}": Bs[0][:, 0], f"Above {g:.4g}": Bs[1][:, 0]}), "Equation of the target in each regime", f"{(rgm == 0).sum()} and {(rgm == 1).sum()} periods."), ("regime", rgm, ["Low regime", "High regime"], "Regime in each period"), ("line", G, v, "Fit by threshold", "Threshold", "Log determinant of the errors"),
          ("others", nm[1:], Y0[:, 1:], P[:, :, 1:].mean(0), np.quantile(P[:, :, 1:], [.025, .975], axis=0), "Forecasts of the companion series")]
    return Fc(P[:, :, 0].mean(0), paths=P[:, :, 0], fit=fitv, k=2 * Q.shape[1] + 1, label=f"{K} series, {p} lag(s), threshold {g:.4g}", parts=pt)
