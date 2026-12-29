"""Problems of the series: find, measure, then compare treating with modelling in the test period."""
import numpy as np
import pandas as pd
import streamlit as st
from scipy import stats
from engine import arima as am, decomp as dc, desc, fc, look, pretest as pt, score as sc, ways as wy
from engine.base import ModelError
from engine.fc import METHODS, Data
from engine.ways import Case, WAY
from ui import cp, fp, plots as pl
from ui.colors import CAT
from ui.report import cell
from .frame import Box, forecast
from .page import EX, T, page, peq
from .prep import ALL, one

COL = {0: "#8a7a5c", 1: CAT[0], 2: CAT[1], 3: "#b5a88c"}


def opts(o, x, H=True, X=0, more=None, k=12):
    a = one(o, x, H, X)
    c = st.columns(4)
    a["k"] = o.int(c[0], "k", "Past forecast dates", k, 4, 200, "Each treatment and each model is estimated again at every date, with the past only.")
    a["step"] = o.int(c[1], "step", "Periods between dates", 1, 1, 60)
    a["level"] = o.sel(c[2], "level", "Interval level, %", [80, 90, 95, 99], index=2)
    a["thr"] = None
    if more:
        more(o, c[3], a, x)
    return a


def judge(out, b, a, cases, cb, crit="RMSE", what="the problem", show=True):
    """The comparison of the ways: table, tests, figures, forecast of the best."""
    d = Data(b.s, b.X, b.given, b.xn, None, None, 1, None, None, False, b.x.freq)
    E, R, left = wy.trial(cases, b.y, b.H, d, a["k"], a["step"], cb)
    rows, S = [], []
    A = R[0][1].A
    for c, tr, f in R:
        sa, sb = sc.basis(b.y, b.s, tr.ends)
        p = sc.point(tr.F, A, tr.last, sa, sb)
        Q = tr.Q if tr.Q is not None else fc.pastq(tr)
        q = sc.density(Q, A, sa, a["level"]) if np.isfinite(Q).any() else {}
        S.append({"RMSE": p["RMSE"], "CRPS": q.get("CRPS", np.nan), "p": p, "q": q})
    v = np.array([s[crit] for s in S])
    o = np.argsort(np.where(np.isfinite(v), v, np.inf))
    l0 = sc.losses(R[0][1].F, A)
    for j in o:
        c, tr, f = R[j]
        s_, p_ = sc.dm(sc.losses(tr.F, A), l0, max(1, b.H // a["step"])) if j else (np.nan, np.nan)
        rows.append({"Way": c.name, "Group": WAY[c.way], "Model": METHODS[c.key].name, "RMSE": S[j]["RMSE"], "MASE": S[j]["p"]["MASE"], "Symmetric MAPE, %": S[j]["p"].get("Symmetric MAPE, %", np.nan), "CRPS": S[j]["CRPS"], f"Coverage of {a['level']}%": S[j]["q"].get("Coverage, %", np.nan), "Mean width": S[j]["q"].get("Mean width", np.nan), "Change in RMSE, %": 100 * (S[j]["RMSE"] / S[0]["RMSE"] - 1), "p-value": p_})
    B = {w: min((v[j] for j in range(len(R)) if R[j][0].way == w), default=np.nan) for w in (0, 1, 2, 3)}
    N = {w: next((R[j][0].name for j in o if R[j][0].way == w), "") for w in (0, 1, 2, 3)}
    out.tab("Which way forecasts better?")
    out.cards({"Forecast dates": len(E), f"{crit}, as it is": B[0]} | ({f"{crit}, best treatment": B[1]} if np.isfinite(B[1]) else {}) | ({f"{crit}, best model that contains it": B[2]} if np.isfinite(B[2]) else {}))
    w = min((k for k in (0, 1, 2) if np.isfinite(B[k])), key=lambda k: B[k])
    tx = {0: f"On this series neither way beats the plain model without treatment ({crit} {cell(B[0], 3)}).", 1: f"Treating {what} does best here: {N[1]} ({crit} {cell(B[1], 3)}, against {cell(B[2], 3)} for the best model that contains it and {cell(B[0], 3)} without either).", 2: f"Leaving the series as it is and modelling {what} does best here: {N[2]} ({crit} {cell(B[2], 3)}, against {cell(B[1], 3)} for the best treatment and {cell(B[0], 3)} without either)."}[w]
    if w and np.isfinite(B[3 - w]) and B[3 - w] < B[w] * 1.03:
        tx += " The two ways are close: choose the one that is easier to explain."
    out.good(tx)
    if np.isfinite(B[3]):
        out.note(f"Treating and modelling the same feature at once gives {crit} {cell(B[3], 3)}" + (": worse than one of them alone." if B[3] > min(B[1], B[2]) else ". It is not worse here, but it counts the feature twice; do not rely on it."), "info")
    out.table(pd.DataFrame(rows), "All ways on the same past dates", "Change and p-value (Diebold and Mariano) against the first plain model without treatment. Treatments are repeated at every date with the past only.", digits=3)
    q = o[::-1]
    out.fig(lambda: cp.hbars([R[j][0].name for j in q], v[q], crit, colors=[COL[R[j][0].way] for j in q], fmt=".4g"), f"{crit} by way", "Brown: as it is. Then: treated; model that contains it. Pale: both at once.")
    t = [next(j for j in o if R[j][0].way == k) for k in (0, 1, 2) if np.isfinite(B[k])]
    if b.H > 1:
        out.fig(lambda: fp.horizons([np.sqrt(np.nanmean((A - R[j][1].F) ** 2, 0)) for j in t], [R[j][0].name for j in t]), "Errors by horizon, the best of each group")
    out.fig(lambda: fp.options(b.tm, b.y, b.xf, {R[j][0].name: R[j][2].mean for j in o[:7]}, b.name), "Forecasts of the ways")
    if left:
        out.table(pd.DataFrame([{"Way": c.name, "Reason": e} for c, e in left]), "Ways that could not be used here")
    ks = []
    for j in o:
        if R[j][0].key not in ks:
            ks.append(R[j][0].key)
    out.links(ks[:6], "Pages of these models")
    if show:
        c, tr, f = R[o[0]]
        Q = f.quant()
        src = "The intervals are those of the model."
        if Q is None:
            Q, src = fc.conformal(f.mean, tr.E), "The intervals come from the errors of the test period, horizon by horizon (conformal prediction)."
        f.label = ""
        forecast(out, b, f, np.maximum.accumulate(Q, 1), src, c.name, a, tr)
    return R, o


def prepost(out, b, D, title, note=""):
    """The series before and after each treatment."""
    out.fig(lambda: pl.lines(b.tm, [b.y] + [np.r_[np.full(len(b.y) - len(v), np.nan), v] for v in D.values()], ["As it is"] + list(D), b.name), title, note, data=pd.DataFrame({"Time": b.tl, b.name: b.y} | {k: np.r_[np.full(len(b.y) - len(v), np.nan), v] for k, v in D.items()}))


# ==================================================================== season
def _season(out, x, a, cb):
    b = Box(x, a, 24)
    y, s = b.y, b.s
    if s < 2 or len(y) < 4 * s:
        raise ModelError("This page needs a season length above 1 and at least four cycles.")
    pos = (y > 0).all()
    tr = lambda k: (lambda z, q: (z - dc.run(z, k, q)["Season"], wy.ID))
    D = {"Additive indices": fc.Season(y, s, "add").go(y), "STL": fc.Season(y, s, "stl").go(y)} | ({"Multiplicative indices": fc.Season(y, s, "mult").go(y)} if pos else {})
    R = [{"Series": "As it is"} | {r[0]: r[4] for r in look.season_tests(y, s)}] + [{"Series": k} | {r[0]: r[4] for r in look.season_tests(v, s)} for k, v in D.items()]
    z = pd.DataFrame(R)
    out.tab("The problem").table(z, "p-values of the seasonal tests, before and after", "Small: a season is there. After a good treatment all of them are large. After too much treatment a negative autocorrelation appears at the seasonal lag.", digits=3)
    out.table(pd.DataFrame([{"Series": k, "Strength of the season, 0 to 1": fc.strength(v, s)[1], "Autocorrelation of the changes at the seasonal lag": look._acf(np.diff(v), s)[-1]} for k, v in ({"As it is": y} | D).items()]), "Is anything left?", digits=3)
    out.fig(lambda: fp.season(y, s), "The season")
    prepost(out, b, D, "Before and after the treatment")
    C = [Case("Damped trend, no season", 0, "holt"), Case("Theta, no season", 0, "theta")] + [Case(f"Indices {n}, then damped trend", 1, "holt", seas=k) for k, n in ((("mult", "multiplicative"),) if pos else ()) + (("add", "additive"), ("stl", "from STL"))] + [Case("Indices, then theta", 1, "theta", seas="mult" if pos else "add"), Case("Seasonal difference, then autoregression", 1, "ar", pre=wy.diffd("s"))]
    C += [Case("Holt-Winters", 2, "hw"), Case("ETS", 2, "ets"), Case("Seasonal ARIMA", 2, "autoarima"), Case("Seasonal naive", 2, "snaive"), Case("Dummies and trend", 2, "tslm"), Case("Structural model", 2, "ucm"), Case("Prophet", 2, "prophet"), Case("Ridge with season indicators", 2, "ridge"), Case("STL, then Holt-Winters", 3, "hw", seas="stl")]
    judge(out, b, a, C, cb, what="the season")


page("pbseason", "Season: adjust or model", "calendar_month", "Indices, STL, seasonal difference against ETS, seasonal ARIMA, structural model, Prophet", "Seasonal adjustment and a plain model, or a model with a season? Both, compared on past dates.", "Nelson, Hill, Remus and O'Connor (1999); Hylleberg (1992)", "", "sales", opts, _season, "Compare the ways", ALL)


# ==================================================================== trend
def _trend(out, x, a, cb):
    b = Box(x, a, 24)
    y, s, n = b.y, b.s, len(b.y)
    se = "auto" if s > 1 else "none"
    mk = desc.mannkendall(y)
    ad, kp = pt.ur.t_adf(y, "ct"), am.ndiffs(y, "kpss")[1]
    z = np.diff(y)
    dr = z.mean() / (z.std(ddof=1) / np.sqrt(len(z)))
    R = [T("Mann and Kendall, corrected for memory", "No trend", mk["zc"], "Normal", mk["pc"], "Trend", "No trend found"), T("ADF with a trend", "Stochastic trend (unit root)", ad["stat"], "Dickey-Fuller", ad["p"], "Deterministic trend: detrend", "Stochastic trend: difference"), T("Mean of the changes", "No drift", dr, "t", 2 * stats.norm.sf(abs(dr)), "Drift", "No drift found")]
    h1, h2 = z[:len(z) // 2], z[len(z) // 2:]
    w = stats.ttest_ind(h1, h2, equal_var=False)
    R.append(T("Slope of the two halves", "Same slope", w[0], "t", w[1], "The trend bends", "No bend found"))
    out.tab("The problem").tests(R, "Which kind of trend?", "Trees, neighbours and many networks cannot forecast values beyond those they have seen: a trend must be taken out or learned as changes.")
    L = {"Straight line": wy.detrend("line"), "Quadratic": wy.detrend("quad"), "Broken line": wy.broken, "Smooth trend (HP)": wy.filtered("hp"), "Loess": wy.filtered("loess")}
    D, X = {}, {}
    h = np.arange(b.H)
    for k, f in L.items():
        v, back = f(y, s)
        D[k] = y - v
        X[k] = back(np.zeros(b.H), n)
    prepost(out, b, D, "The trends that can be taken out")
    out.fig(lambda: fp.options(b.tm, b.y, b.xf, X, b.name), "How each trend goes on", "A quadratic or cubic trend fits the past well and runs away in the future.")
    C = [Case("Simple smoothing, flat forecast", 0, "ses", seas=se), Case("Forest on the level", 0, "rf", {"mode": "lev", "trees": 60}, seas="none")]
    C += [Case(f"{k} taken out, then ARMA", 1, "arma", seas=se, pre=f) for k, f in L.items()] + [Case("Difference, then autoregression", 1, "ar", seas=se, pre=wy.diffd(1)), Case("Forest on the changes", 1, "rf", {"mode": "dif", "trees": 60}), Case("Forest on scaled windows", 1, "rf", {"mode": "win", "trees": 60})]
    C += [Case("Drift", 2, "drift", seas=se), Case("Holt, damped", 2, "holt", seas=se), Case("Theta", 2, "theta", seas=se), Case("Automatic ARIMA", 2, "autoarima"), Case("Structural model", 2, "ucm"), Case("Prophet", 2, "prophet"), Case("Model tree", 2, "mtree", {"mode": "lev"})]
    judge(out, b, a, C, cb, what="the trend")
    out.links(["urclassic", "urtrend", "cycle"], "More on the trend")


page("pbtrend", "Trend: remove or model", "trending_up", "Line, curve, broken line, filters, differences against drift, Holt, theta, ARIMA, structural model", "Take the trend out, or use a model whose trend moves? And what learners need.", "Nelson and Kang (1981); Gardner and McKenzie (1985); Hamilton (2018)", "", "sales", opts, _trend, "Compare the ways", ALL)


# ==================================================================== outliers
def _om(o, c, a, x):
    a["inj"] = o.int(c, "inj", "Artificial outliers added, %", 0, 0, 20, "Puts wrong values into the past to see how much each way suffers. The outcomes used for the comparison stay clean.")


def _out(out, x, a, cb):
    b = Box(x, a, 24)
    y0, s, n = b.y, b.s, len(b.y)
    se = "auto" if s > 1 else "none"
    if a["inj"]:
        g = np.random.default_rng(3)
        k = max(1, int(a["inj"] / 100 * n))
        i = g.choice(np.arange(3, n), k, replace=False)
        y = y0.copy()
        y[i] += g.choice([-1, 1], k) * g.uniform(4, 8, k) * np.std(np.diff(y0))
        b.y = y
        out.head().note(f"{k} artificial outliers were added to the series. All figures on this page use the changed series.", "warning")
    y = b.y
    F = {"Chen and Liu": wy.clean("cl"), "Beyond 3 IQR of the rest": wy.clean("iqr"), "Hampel filter": wy.clean("hampel"), "Winsorised rest": wy.clean("wins")}
    D = {k: f(y, s)[0] for k, f in F.items()}
    M = {k: np.abs(v - y) > 1e-9 * max(1, np.abs(y).max()) for k, v in D.items()}
    al = np.flatnonzero(sum(M[k] for k in list(M)[:3]))
    out.tab("The problem").table(pd.DataFrame([{"Rule": k, "Values changed": int(m.sum()), "Share, %": 100 * m.mean(), "Largest change": np.abs(D[k] - y).max(), "Std. deviation of the changes of the series, after": np.std(np.diff(D[k]))} for k, m in M.items()]), "What each rule finds", f"Std. deviation of the changes before: {cell(float(np.std(np.diff(y))), 3)}.", digits=3)
    if len(al):
        al = al[:60]
        out.table(pd.DataFrame({"Period": [b.tl[i] for i in al], "Value": y[al]} | {k: D[k][al] for k in list(D)[:3]}), "Unusual values and what replaces them", "Look for a reason before you correct a value: a strike or a promotion can come back.", digits=3)
        if (al >= n - 3).any():
            out.bad("One of them lies in the last three periods. It moves the forecast most, and it cannot be told from a lasting change yet. Compare both readings.")
    else:
        out.good("No rule finds an unusual value.")
    prepost(out, b, {k: D[k] for k in list(D)[:3]}, "Before and after the correction")
    base = "arima" if s < 2 else "autoarima"
    C = [Case("ARIMA, nothing done", 0, "autoarima"), Case("Damped trend, nothing done", 0, "holt", seas=se)] + [Case(f"{k}, then ARIMA", 1, "autoarima", pre=f) for k, f in F.items()] + [Case("Chen and Liu, then damped trend", 1, "holt", seas=se, pre=F["Chen and Liu"])]
    C += [Case("Score-driven t model", 2, "gas", seas=se), Case("Huber regression on lags", 2, "robreg", {"kind": "huber"}), Case("Median regression on lags", 2, "robreg", {"kind": "lad"}), Case("Boosting with absolute errors", 2, "gbm", {"loss": "absolute_error", "trees": 100}), Case("Median autoregression", 2, "qar", seas=se)]
    judge(out, b, a, C, cb, what="the outliers")
    out.links(["outliers", "sat"], "More on outliers")


page("pbout", "Outliers: correct or resist", "ads_click", "Chen-Liu, IQR, Hampel, winsorising against heavy tails, Huber and median losses; artificial outliers", "Correct unusual values, or use a model that resists them?", "Chen and Liu (1993); Ledolter (1989); Harvey (2013)", "R: tsoutliers, forecast::tsclean", "sales", lambda o, x: opts(o, x, more=_om, k=8), _out, "Compare the ways", ALL)


# ==================================================================== breaks
def _brk(out, x, a, cb):
    b = Box(x, a, 40)
    y, s, n = b.y, b.s, len(b.y)
    se = "auto" if s > 1 else "none"
    c = pt.check(y, s)
    q = c["brk"]
    a0 = wy.lastbreak(y, s, max(20, 3 * s if s > 1 else 20))
    sh = [k for k in c["outs"] if k[1] == "LS"]
    R = []
    if q:
        R.append(T("Largest F over all dates (bootstrap)", "Stable autoregression", next(r["stat"] for r in c["Q"] if r["Question"] == "Break"), "Hansen", q[1], f"Break near {b.tl[min(q[0], n - 1)]}", "Stable"))
    e = c["z"] - c["z"].mean()
    cs = np.cumsum(e) / (np.sqrt(max(np.var(e), 1e-300) * len(e)))
    lb = max(1, int(4 * (len(e) / 100) ** .25))
    lr = np.var(e) + 2 * sum((1 - k / (lb + 1)) * (e[k:] @ e[:-k]) / len(e) for k in range(1, lb + 1))
    st_ = np.abs(np.cumsum(e)).max() / np.sqrt(max(lr, 1e-12) * len(e))
    p = float(np.clip(2 * sum((-1) ** (k - 1) * np.exp(-2 * k * k * st_ ** 2) for k in range(1, 50)), 0, 1))
    R.append(T("CUSUM of the changes", "Constant mean", st_, "Kolmogorov", p, "The mean changes", "Constant"))
    v = e ** 2
    D_ = np.cumsum(v) / v.sum() - np.arange(1, len(v) + 1) / len(v)
    k4 = max(np.mean(v ** 2) / np.mean(v) ** 2 - 1, .1)
    s2 = np.sqrt(len(v) / k4) * np.abs(D_).max()
    R.append(T("CUSUM of the squares, robust to heavy tails", "Constant variance", s2, "Kolmogorov", float(np.clip(2 * sum((-1) ** (k - 1) * np.exp(-2 * k * k * s2 ** 2) for k in range(1, 50)), 0, 1)), "The variance changes", "Constant"))
    out.tab("The problem").tests(R, "Has something changed?", "Tests on the series after: " + (", ".join(c["done"]) or "no change") + ".")
    if sh:
        out.table(pd.DataFrame([{"Period": b.tl[i], "Size of the jump": w, "t": t} for i, _, w, t in sh if i < n]), "Lasting jumps of the level")
    out.note(f"The last stretch without a break starts in {b.tl[a0]}: {n - a0} of {n} periods." if a0 else "No break in the changes was found: the whole sample can be used.")
    out.fig(lambda: fp.view(b.tm, y, c["outs"], a0 if a0 else None, None, b.name), "The series and its breaks")
    out.fig(lambda: cp.curve(np.arange(len(cs)), cs, xtitle="Period", ytitle="Cumulated sum", zero=True), "Cumulated deviations of the changes", "Bends show dates at which the mean of the changes moves.")
    w = [k for k in (max(20, 3 * s), max(40, 5 * s), max(80, 8 * s)) if k < .8 * n]
    C = [Case("Autoregression, whole sample", 0, "ar", seas=se), Case("Theta, whole sample", 0, "theta", seas=se), Case("Only after the last break, autoregression", 1, "ar", seas=se, pre=wy.after(20)), Case("Jumps taken out of the past, autoregression", 1, "ar", seas=se, pre=wy.shift)] + [Case(f"Last {k} periods, autoregression", 1, "ar", seas=se, pre=wy.window(k)) for k in w] + [Case("Difference, then autoregression", 1, "ar", seas=se, pre=wy.diffd(1))]
    C += [Case("Coefficients that change (TVP)", 2, "tvpar", seas=se), Case("Structural model", 2, "ucm"), Case("Score-driven model", 2, "gas", seas=se), Case("Prophet, bending trend", 2, "prophet"), Case("Exponential smoothing", 2, "ses", seas=se)] + ([Case("Markov switching", 2, "msar", seas=se)] if n < 400 else [])
    Rr, o = judge(out, b, a, C, cb, what="the breaks")
    W = [j for j in range(len(Rr)) if "autoregression" in Rr[j][0].name and Rr[j][0].way < 2]
    if len(W) > 2:
        A = Rr[0][1].A
        F = np.mean([Rr[j][1].F for j in W], 0)
        out.tab("Which way forecasts better?").note(f"The mean of the {len(W)} autoregressions over different windows has RMSE {cell(float(np.sqrt(np.nanmean((A - F) ** 2))), 3)}. Averaging over windows avoids the choice of a break date (Pesaran and Timmermann 2007).")
    out.links(["bp", "sat", "tvpath"], "More on breaks")


page("pbbreak", "Breaks: shorten, correct or adapt", "broken_image", "Sample after the break, windows, jump correction, differences against changing coefficients, switching, averaging", "After a break the old data mislead. Forget them, correct them, or let the model change?", "Pesaran and Timmermann (2007); Clements and Hendry (1998); Rossi (2013)", "R: strucchange, breakfast", "macro", lambda o, x: opts(o, x, k=16), _brk, "Compare the ways", ALL)


# ==================================================================== variance
def _var(out, x, a, cb):
    b = Box(x, a, 60)
    y, s = b.y, b.s
    c = pt.check(y, s)
    z = c["z"]
    p, e, X, Y = pt.arres(z)
    R = []
    for m in (1, 4, 12):
        if len(e) > 5 * m + 10:
            r = look.arch(e, m)
            R.append(T(f"ARCH LM, {m} lag{'s' if m > 1 else ''}", "Constant variance", r * (len(e) - m), f"χ²({m})", stats.chi2.sf(r * (len(e) - m), m), "The variance has memory", "No memory in the variance"))
    k = len(e) // 3
    F = np.var(e[-k:]) / np.var(e[:k])
    R.append(T("Goldfeld and Quandt, last third against first", "Same variance", F, f"F({k}, {k})", 2 * min(stats.f.sf(F, k, k), stats.f.cdf(F, k, k)), "The variance has changed", "Same variance"))
    pos = (y > 0).all()
    if pos:
        l = fc.guerrero(y, s)
        out.head().cards({"λ of Box and Cox": l, "Periods": len(y)})
    out.tab("The problem").tests(R, "How does the variance change?", "Growth with the level: a transformation helps. Waves of calm and storm: a model of the variance helps. The forecast itself changes little; the intervals change a lot, so this page ranks by CRPS.")
    w = max(10, 2 * s)
    out.fig(lambda: cp.curve(np.asarray(b.tm)[-len(e):], pd.Series(e).rolling(w, min_periods=5).std().to_numpy(), ytitle="Std. deviation"), f"Moving spread of the shocks, {w} periods")
    out.fig(lambda: cp.scatter(pd.Series(y).rolling(w).mean().to_numpy()[w:], pd.Series(np.r_[0, np.diff(y)]).rolling(w).std().to_numpy()[w:], "Level", "Spread of the changes"), "Does the spread grow with the level?")
    se = "auto" if s > 1 else "none"
    C = [Case("ARIMA, constant variance", 0, "autoarima"), Case("Random walk with drift", 0, "drift", seas=se)]
    if pos:
        C += [Case("Logarithm, then ARIMA", 1, "autoarima", trans="log"), Case("Box and Cox, then ARIMA", 1, "autoarima", trans="bc"), Case("Square root, then ARIMA", 1, "autoarima", trans="sqrt"), Case("Logarithm, then drift", 1, "drift", trans="log", seas=se)]
    C += [Case("Last 100 periods only", 1, "autoarima", pre=wy.window(100))]
    lev = {"ret": "log" if pos else "dif"}
    C += [Case("GARCH", 2, "garch", seas=se), Case("EWMA volatility", 2, "ewma", lev, seas=se), Case("Stochastic volatility", 2, "svol", lev | {"draws": 500}, seas=se), Case("Score-driven t model", 2, "gas", seas=se)] + ([Case("ETS with multiplicative errors", 2, "ets")] if pos else [])
    judge(out, b, a, C, cb, "CRPS", "the changing variance")
    out.links(["garch", "svol", "msgarch", "trans"], "More on the variance")


page("pbvar", "Variance: transform or model", "candlestick_chart", "Logarithm, Box-Cox, windows against GARCH, stochastic volatility, score-driven models", "Swings that grow with the level, or waves of calm and storm: transform, or model the variance?", "Box and Cox (1964); Guerrero (1993); Engle (1982)", "", "market", lambda o, x: opts(o, x, k=16), _var, "Compare the ways", ALL)


# ==================================================================== gaps
def _gm(o, c, a, x):
    a["gap"] = o.int(c, "gap", "Values hidden for the test, %", 10, 1, 50, "These known values are hidden, filled, and compared with the truth.")


def _gap(out, x, a, cb):
    raw = x.df[a["y"]].to_numpy(float)
    i = np.flatnonzero(np.isfinite(raw))
    raw = raw[i[0]:i[-1] + 1]
    b = Box(x, a, 24)
    s = b.s
    ms = np.isnan(raw)
    n = len(raw)
    run = np.diff(np.flatnonzero(np.diff(np.r_[0, ms.astype(int), 0])))[::2] if ms.any() else np.array([0])
    out.head().cards({"Periods": n, "Missing inside the series": int(ms.sum()), "Longest gap, periods": int(run.max()), "Values hidden for the test": int(a["gap"] / 100 * len(b.y))})
    g = np.random.default_rng(5)
    y = b.y
    rows, D, M = [], {}, {}
    K = [k for k in wy.FILL if s > 1 or k != "seas"]
    for pat in ("single values", "blocks"):
        for k in K:
            e = []
            for r in range(3 if k != "kalman" else 1):
                g = np.random.default_rng(5 + r)
                m = np.zeros(len(y), bool)
                t = max(1, int(a["gap"] / 100 * len(y)))
                if pat == "blocks":
                    L = max(2, min(s if s > 1 else 5, 12))
                    while m.sum() < t:
                        j = g.integers(3, len(y) - L - 3)
                        m[j:j + L] = True
                else:
                    m[g.choice(np.arange(3, len(y) - 3), t, replace=False)] = True
                z = np.where(m, np.nan, y)
                f = wy.fillgaps(z, k, s)
                e.append(f[m] - y[m])
                if r == 0 and pat == "blocks":
                    D[wy.FILL[k]], M = f, m
            e = np.concatenate(e)
            rows.append({"Method": wy.FILL[k], "Gaps": pat, "RMSE": np.sqrt(np.mean(e ** 2)), "Relative to the spread of the changes": np.sqrt(np.mean(e ** 2)) / np.std(np.diff(y)), "Mean error": e.mean()})
        cb(.2 if pat == "single values" else .4)
    t = pd.DataFrame(rows).sort_values(["Gaps", "RMSE"])
    bk, bs = (t[t.Gaps == q].iloc[0]["Method"] for q in ("blocks", "single values"))
    out.tab("Filling").good(f"Hidden values are recovered best by: {bs.lower()} for single gaps, and {bk.lower()} for blocks.")
    out.table(t, "Error of each method on hidden values", "Known values were hidden and filled again.", digits=3)
    m = M
    out.fig(lambda: pl.lines(b.tm, [y] + [np.where(m, v, np.nan) for v in D.values()], ["The truth"] + list(D), b.name, markers=True), "Hidden blocks and what each method puts there")
    if ms.any():
        out.fig(lambda: pl.lines(np.arange(n), [raw] + [np.where(ms, wy.fillgaps(raw, k, s), np.nan) for k in K], ["Known"] + [wy.FILL[k] for k in K], b.name, markers=True), "The real gaps of the series, filled")
    # effect on the forecast
    hid = np.zeros(len(y), bool)
    g = np.random.default_rng(9)
    hid[g.choice(np.arange(3, len(y)), max(1, int(a["gap"] / 100 * len(y))), replace=False)] = True
    mask = lambda z: np.where(hid[:len(z)], np.nan, z)
    fl = lambda k: (lambda z, q: (wy.fillgaps(mask(z), k, q), wy.ID))
    cut = lambda z, q: (z[(np.flatnonzero(hid[:len(z)])[-1] + 1 if hid[:len(z)].any() and len(z) - np.flatnonzero(hid[:len(z)])[-1] > 30 else 0):][-10 ** 6:], wy.ID)
    C = [Case("No gaps, the full series", 0, "autoarima")] + [Case(f"{wy.FILL[k]}, then ARIMA", 1, "autoarima", pre=fl(k)) for k in K if k != "kalman"] + [Case("Gaps closed up, ARIMA", 1, "autoarima", pre=lambda z, q: (z[~hid[:len(z)]], wy.ID)), Case("Kalman filter, structural model", 2, "ucm", pre=fl("kalman"))]
    judge(out, b, a, C, lambda v: cb(.4 + .6 * v), what="the gaps", show=False)
    out.tab("Which way forecasts better?").note("The first row is the forecast without any gap: the distance to it is the price of the missing values. Closing the gaps up shifts the season and does harm in seasonal series.")
    out.links(["missing", "dfm", "ucm"], "More on missing values")


page("pbgap", "Missing values: fill or filter", "data_alert", "Six ways to fill, tested on hidden values, and their effect on the forecast", "Which way of filling recovers hidden values, and how much does a gap cost the forecast?", "Harvey (1989); Moritz and Bartz-Beielstein (2017)", "R: imputeTS", "sales", lambda o, x: opts(o, x, more=_gm, k=5), _gap, "Compare the ways", ALL)


# ==================================================================== zeros
def _zero(out, x, a, cb):
    b = Box(x, a, 30)
    y = b.y
    z = y == 0
    if (y < 0).any() or z.mean() < .02:
        raise ModelError("This page is for series without negative values and with zeros, such as weekly demand.")
    nz = np.flatnonzero(~z)
    adi = len(y) / max(len(nz), 1)
    cv = (y[nz].std() / y[nz].mean()) ** 2
    kd = "smooth" if adi < 1.32 and cv < .49 else "erratic" if adi < 1.32 else "intermittent" if cv < .49 else "lumpy"
    out.head().cards({"Zeros": f"{100 * z.mean():.0f}%", "Mean interval between demands": adi, "Squared variation of the sizes": cv, "Class (Syntetos and Boylan)": kd})
    gp = np.diff(nz)
    q = z.astype(int)
    r = stats.spearmanr(gp[:len(nz) - 1], y[nz[1:]]) if len(nz) > 6 else (np.nan, np.nan)
    ru = desc.runs(q - .5)
    tr = stats.spearmanr(np.arange(len(y)), q)
    out.tab("The problem").tests([T("Runs test of the zeros", "Zeros come at random", ru["stat"], "Normal", ru["p"], "Zeros cluster", "At random"), T("Interval and next size (Spearman)", "Independent, as Croston assumes", r[0], "Permutations", r[1], "They are linked", "No link found"), T("Zeros through time (Spearman)", "Their share is stable", tr[0], "t", tr[1], "Demand grows or dies out: TSB", "Stable")], "How do the zeros come?")
    out.fig(lambda: cp.curve(b.tm, y, markers=len(y) < 150), "The series")
    out.fig(lambda: cp.hist(y[nz], "Size when there is demand"), "Sizes")
    out.fig(lambda: cp.hist(gp, "Periods between two demands"), "Intervals")
    cv0 = min(cv, 3)
    out.fig(lambda: _quad(adi, cv0), "Class of the demand", "Borders at 1.32 and 0.49.")
    mt = METHODS["croston"]
    kinds = next((o.a for o in mt.opts if o.kind == "sel"), {})
    on = next((o.n for o in mt.opts if o.kind == "sel"), None)
    C = [Case("Simple smoothing", 0, "ses"), Case("Naive", 0, "naive"), Case("Mean of the past", 0, "mean")] + [Case(str(v), 2, "croston", {on: k}) for k, v in kinds.items()] + [Case("Count model (INGARCH)", 2, "ingarch"), Case("Boosting on lags", 2, "gbm", {"trees": 80, "mode": "lev"}), Case("Square root, then smoothing", 1, "ses", trans="sqrt")]
    if (y != y.round()).any():
        C = [c for c in C if c.key != "ingarch"]
    judge(out, b, a, C, cb, "RMSE", "the zeros")
    out.note("With many zeros the median is often 0, so the mean absolute error rewards a forecast of zero. Judge by the RMSE, by the cumulated demand and by the quantile that sets the stock.", "warning")


def _quad(adi, cv):
    import plotly.graph_objects as go
    f = go.Figure()
    X, Y = max(3, adi * 1.3), max(1.2, cv * 1.3)
    for x0, x1, y0, y1, t in ((1, 1.32, 0, .49, "smooth"), (1.32, X, 0, .49, "intermittent"), (1, 1.32, .49, Y, "erratic"), (1.32, X, .49, Y, "lumpy")):
        f.add_shape(type="rect", x0=x0, x1=x1, y0=y0, y1=y1, line=dict(color="#b5a88c", width=1), fillcolor="rgba(255,240,191,.35)")
        f.add_annotation(x=(x0 + x1) / 2, y=y1 - .06 * Y, text=t, showarrow=False)
    f.add_scatter(x=[adi], y=[cv], mode="markers", marker=dict(size=16, color=CAT[1]), name="This series", hovertemplate="interval %{x:.2f}, variation %{y:.2f}")
    f.update_xaxes(title_text="Mean interval between demands")
    f.update_yaxes(title_text="Squared variation of the sizes")
    return pl.finish(f, 380, False, False)


page("pbzero", "Zeros and intermittent demand", "exposure_zero", "Class of the demand, tests of the zeros, Croston family, counts, learners", "Many zeros break the usual methods. Which special method pays off?", "Croston (1972); Syntetos and Boylan (2005); Teunter, Syntetos and Babai (2011)", "R: tsintermittent, smooth", "demand", lambda o, x: opts(o, x, k=24), _zero, "Compare the ways", ALL)


# ==================================================================== short samples
def _short(out, x, a, cb):
    b = Box(x, a, 16)
    y, s, H, n = b.y, b.s, b.H, len(b.y)
    L = sorted({max(8, int(round(v))) for v in np.geomspace(max(8, 2 * s + 3 if s > 1 else 8), max(12, n - H - 4), 7)})
    if s > 1:
        L = [l for l in L if l >= 2 * s + 1] or [n - H - 4]
    K = [("naive", {}, "Naive"), ("drift", {}, "Drift"), ("theta", {}, "Theta"), ("ets", {}, "ETS"), ("autoarima", {}, "Automatic ARIMA"), ("ar", {}, "Autoregression"), ("ridge", {}, "Ridge on lags"), ("rf", {"trees": 30}, "Random forest"), ("nnar", {"nets": 2}, "Neural network")] + ([("snaive", {}, "Seasonal naive")] if s > 1 else [])
    E = fc.origins(n, H, min(a["k"], 6), a["step"], max(12, L[-1] if n - L[-1] > H + 8 else n // 2))
    V = np.full((len(K), len(L)), np.nan)
    for i, (k, o, nm) in enumerate(K):
        m = METHODS[k]
        for j, l in enumerate(L):
            if l < m.minn:
                continue
            e = []
            for t in E:
                if t < l:
                    continue
                try:
                    f = fc.once(m, y[t - l:t], H, Data(s if l > 2 * s else 1, freq=b.x.freq), o, "none", "auto" if s > 1 and l > 3 * s and not m.can["season"] else "none").mean
                    v = y[t:t + H]
                    e.append(((v - f[:len(v)]) ** 2).mean())
                except (ModelError, ValueError, np.linalg.LinAlgError, IndexError, ZeroDivisionError, FloatingPointError):
                    pass
            if len(e) >= max(2, len(E) // 2):
                V[i, j] = np.sqrt(np.mean(e))
        cb((i + 1) / len(K))
    nm = [k[2] for k in K]
    ok = np.isfinite(V)
    w = [nm[np.nanargmin(V[:, j])] if ok[:, j].any() else "–" for j in range(len(L))]
    out.head().cards({"Periods": n, "Shortest sample tried": L[0], "Best with the shortest": w[0], "Best with the longest": w[-1]})
    out.good(f"With {L[0]} periods the best method is {w[0].lower()}; with {L[-1]} periods it is {w[-1].lower()}." + (" Learners need long samples: with few periods, simple methods win." if w[0] in ("Naive", "Drift", "Theta", "ETS", "Seasonal naive") else ""))
    out.tab("Learning curves").fig(lambda: pl.lines(L, list(V), nm, "RMSE", "Periods used for the estimation", markers=True), "Error by length of the sample", "The same forecast dates for every length; only the past that the method may see is shorter.")
    out.table(pd.DataFrame({"Method": nm} | {f"{l} periods": V[:, j] for j, l in enumerate(L)}), "RMSE by length of the sample", digits=3)
    out.fig(lambda: pl.heat(V / np.nanmin(V, 0), [str(l) for l in L], nm, "Ratio", 1, 2, height=430, xtitle="Periods used"), "Error divided by the smallest error at that length")
    h = min(H, 6)
    out.tab("What to do").table(pd.DataFrame([("Fewer than 15 periods", "Naive, drift, damped trend with fixed parameters, grey models, expert judgment"), ("15 to 40", "Theta, exponential smoothing, AR(1), growth curves; combine them"), ("40 to 100", "ARIMA, ETS, Bayesian models with priors, small VAR"), ("More than 100", "Nonlinear models and learners become possible"), ("Always", "Borrow strength: priors, related series, foundation models that were trained on other series")], columns=["Periods", "Methods"]), "Short samples")
    out.links(["grey", "bvar", "fmchronos", "theta", "race"], "Methods for short samples")


page("pbshort", "Short samples", "compress", "Error of ten methods by length of the sample: which one needs how much past", "How much past does each method need on this series?", "Hyndman and Kostenko (2007); Cerqueira, Torgo and Soares (2022)", "", "sales", lambda o, x: opts(o, x, k=6), _short, "Draw the learning curves", ALL)


# ==================================================================== predictors
def _coll(out, x, a, cb):
    b = Box(x, a, 30)
    y, X = b.y, b.X
    k, n = X.shape[1], len(y)
    if k < 2:
        raise ModelError("Choose at least two predictors.")
    Z = (X - X.mean(0)) / np.where(X.std(0) > 0, X.std(0), 1)
    R = np.corrcoef(Z.T)
    try:
        vif = np.diag(np.linalg.inv(R))
    except np.linalg.LinAlgError:
        vif = np.full(k, np.inf)
    s = np.linalg.svd(np.column_stack([np.ones(n), X]) / np.linalg.norm(np.column_stack([np.ones(n), X]), axis=0), compute_uv=False)
    cn = s[0] / max(s[-1], 1e-300)
    Q = np.column_stack([np.ones(n), Z])
    e = y - Q @ np.linalg.lstsq(Q, y, rcond=None)[0]
    r2 = 1 - e.var() / y.var()
    dw = (np.diff(e) ** 2).sum() / (e @ e)
    dy, dX = np.diff(y), np.diff(Z, axis=0)
    Q1 = np.column_stack([np.ones(n - 1), dX])
    e1 = dy - Q1 @ np.linalg.lstsq(Q1, dy, rcond=None)[0]
    r1 = 1 - e1.var() / dy.var()
    I = [am.ndiffs(y)[0]] + [am.ndiffs(X[:, j])[0] if len(np.unique(X[:, j])) > 4 else 0 for j in range(k)]
    out.head().cards({"Predictors": k, "Condition number": cn, "Largest VIF": float(vif.max()), "R² in levels": r2, "R² in changes": r1, "Durbin-Watson in levels": dw})
    if dw < r2:
        out.bad(f"R² ({r2:.2f}) is larger than the Durbin-Watson statistic ({dw:.2f}): the relation in levels looks spurious (Granger and Newbold 1974). Test cointegration, or use changes.")
    if vif.max() > 10 or cn > 30:
        out.bad("The predictors carry nearly the same information: their single coefficients cannot be read. The forecast can still be good.")
    out.tab("The problem").table(pd.DataFrame({"Series": [b.name] + b.xn, "Differences needed": I, "VIF": np.r_[np.nan, vif], "Correlation with the target, levels": np.r_[1, [np.corrcoef(y, X[:, j])[0, 1] for j in range(k)]], "Correlation of the changes": np.r_[1, [np.corrcoef(dy, dX[:, j])[0, 1] if dX[:, j].std() > 0 else np.nan for j in range(k)]]}), "Predictors", "VIF above 10: the others explain more than 90% of it. A high correlation in levels and none in changes: a common trend, not a link.", digits=3)
    out.fig(lambda: pl.heat(R, b.xn, b.xn, "Correlation", -1, 1), "Correlations of the predictors")
    w, V = np.linalg.eigh(R)
    w = w[::-1]
    out.fig(lambda: cp.hbars([f"Component {j + 1}" for j in range(k)][::-1], (100 * w / k)[::-1], "% of the variation", fmt=".1f"), "How many different things do they measure?")
    C = [Case("Without predictors: ARIMA", 0, "autoarima"), Case("All predictors, free lags", 0, "adl"), Case("Principal components", 1, "plsr", {"kind": "pca", "k": min(3, k)}), Case("Partial least squares", 1, "plsr", {"kind": "pls", "k": min(2, k)}), Case("Lasso chooses", 1, "lasso"), Case("Regression with ARIMA errors", 2, "arimax"), Case("Ridge", 2, "ridge"), Case("Elastic net", 2, "lasso", {"kind": "enet"}), Case("Complete subset regressions", 2, "csr"), Case("Boosting", 2, "l2boost"), Case("Model averaging over time", 2, "dma")]
    judge(out, b, a, C, cb, what="the shared information")
    out.note("In this comparison the predictors take their true future values when the file has them. In a real forecast their own uncertainty comes on top.", "warning")
    out.links(["vsel", "imp", "ecm", "favar"], "More on predictors")


page("pbcoll", "Predictors: spurious or redundant", "link", "Common trends, collinearity, VIF, condition number; selection and components against shrinkage", "Do the predictors have a real link with the target, and do they repeat each other?", "Granger and Newbold (1974); Belsley, Kuh and Welsch (1980); Hoerl and Kennard (1970)", "", "macro", lambda o, x: opts(o, x, True, 2, k=8), _coll, "Check and compare", ALL)


# ==================================================================== all problems
def _allp(out, x, a, cb):
    b = Box(x, a, 24)
    y, s, n = b.y, b.s, len(b.y)
    c = pt.check(y, s)
    if c["flat"]:
        raise ModelError("The series does not vary.")
    cb(.2)
    raw = x.df[a["y"]].to_numpy(float)
    i = np.flatnonzero(np.isfinite(raw))
    gap = int(np.isnan(raw[i[0]:i[-1] + 1]).sum())
    F = {q["need"] for q in c["Q"] if q["found"]}
    pos = (y > 0).all()
    no = sum(k[1] != "LS" for k in c["outs"])
    P = [("Missing values", gap > 0, f"{gap} inside the series", "Season plus line, or Kalman filter", "Structural model, factor model", "pbgap"),
         ("Outliers", no > 0, f"{no} found", "Correct them with a reason", "Heavy tails, median and Huber losses", "pbout"),
         ("Breaks and jumps", "breaks" in F, next((q["text"] for q in c["Q"] if q["need"] == "breaks" and q["found"]), "none found"), "Shorter window, dummies, jump correction", "Changing coefficients, switching, averaging", "pbbreak"),
         ("Variance grows with the level", "scale" in F, f"λ = {fc.guerrero(y, s):.2f}" if pos else "–", "Logarithm, Box-Cox", "Multiplicative errors", "pbvar"),
         ("Variance in waves", "vol" in F, "ARCH effect" if "vol" in F else "none found", "–", "GARCH, stochastic volatility", "pbvar"),
         ("Season", "season" in F, f"strength {c['strength'][1]:.2f}", "Indices, STL, seasonal difference", "ETS, seasonal ARIMA, TBATS", "pbseason"),
         ("Trend or moving level", "trend" in F, f"strength {c['strength'][0]:.2f}", "Difference, detrend", "Holt, theta, ARIMA, structural model", "pbtrend"),
         ("Nonlinear dynamics", "nonlin" in F, "found" if "nonlin" in F else "none found", "–", "SETAR, STAR, learners", "setar"),
         ("Zeros", "zero" in F, f"{100 * np.mean(y == 0):.0f}%", "–", "Croston family, counts", "pbzero"),
         ("Short sample", n < 40, f"{n} periods", "–", "Simple methods, priors, foundation models", "pbshort")]
    fd = [p for p in P if p[1]]
    out.head().cards({"Periods": n, "Problems found": len(fd), "Treatments before a stationary model": ", ".join(c["done"]) or "none"})
    out.tab("What was found").table(pd.DataFrame([{"Order": j + 1, "Problem": p[0], "Here": "yes" if p[1] else "no", "Detail": p[2], "Way 1, treat it": p[3], "Way 2, a model that contains it": p[4]} for j, p in enumerate(P)]), "Problems, in the order in which they should be handled", "Gaps first, then outliers and breaks, then the variance, then the season, then the trend: each step needs the ones before it.")
    out.links(list(dict.fromkeys(p[5] for p in fd))[:6], "Compare the two ways")
    # one button: treat everything
    z, say = y.copy(), []
    if no:
        z = wy.clean("cl")(z, s)[0]
        say.append("outliers corrected")
    sh = any(k[1] == "LS" for k in c["outs"])
    if sh:
        z = wy.shift(z, s)[0]
        say.append("jumps of the level removed")
    tr = "log" if pos and "scale" in F else "none"
    u = np.log(z) if tr == "log" else z
    if tr == "log":
        say.append("logarithm")
    se = "add" if "season" in F and s > 1 else "none"
    if se != "none":
        u = fc.Season(u, s, "add").go(u)
        say.append("season removed")
    out.fig(lambda: pl.panels(b.tm, [y, u], [b.name, "After: " + (", ".join(say) or "no change")], zero=False, nc=1, h=230), "Before and after all treatments", data=pd.DataFrame({"Time": b.tl, b.name: y, "Treated": u}))
    if say:
        c2 = pt.check(u, s)
        f2 = {q["need"] for q in c2["Q"] if q["found"]}
        out.table(pd.DataFrame([{"Problem": nm, "Before": "yes" if k in F else "no", "After": "yes" if k in f2 else "no"} for k, nm in (("season", "Season"), ("scale", "Variance grows with the level"), ("vol", "Variance in waves"), ("breaks", "Breaks"), ("outliers", "Outliers"), ("nonlin", "Nonlinear dynamics"), ("trend", "Trend or moving level"))]), "Has the treatment worked?", "The trend stays: the plain model that follows handles it by differences.")

    def pre(v, q):
        if no:
            v = wy.clean("cl")(v, q)[0]
        return (wy.shift(v, q)[0] if sh else v), wy.ID
    C = [Case("Nothing done, plain ARIMA without season", 0, "arima"), Case("Everything treated, then ARIMA", 1, "arima", trans=tr, seas=se, pre=pre), Case("Everything treated, then theta", 1, "theta", trans=tr, seas=se, pre=pre)]
    ks = [k for v in ("season", "breaks", "vol", "nonlin", "zero", "trend") if v in F for k in pt.GOTO.get(v, "").split()]
    ks = [k for k in dict.fromkeys(ks) if k in METHODS and METHODS[k].slow < 1 and not ("sys" in METHODS[k].tags) and not (METHODS[k].pos and not pos) and (s > 1 or k not in ("sarima", "tbats"))]
    ks.sort(key=lambda k: -sum(bool(METHODS[k].can.get(v)) for v in F))
    C += [Case(METHODS[k].name, 2, k, seas="none" if METHODS[k].can["season"] or s < 2 else "auto") for k in ks[:5]] + [Case("Automatic ARIMA", 2, "autoarima")]
    judge(out, b, a, C, lambda v: cb(.3 + .7 * v), what="the problems")


page("pball", "All problems of the series", "healing", "What is wrong, in which order to handle it, one button to treat everything, and the comparison with models that contain it", "Lists the problems of the series, treats all of them at once, and compares with models that take them as they are.", "Box, Jenkins, Reinsel and Ljung (2015); Petropoulos et al. (2022)", "", "sales", lambda o, x: opts(o, x, k=8), _allp, "Find, treat and compare", ALL)
