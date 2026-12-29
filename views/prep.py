"""Before forecasting: the plan, all checks at once, which method, features, predictability, season, decompositions, chaos, leading series, test design."""
import numpy as np
import pandas as pd
import streamlit as st
from scipy import stats
from engine import arima as am, decomp as dc, fc, look, pretest as pt
from engine.base import ModelError
from engine.fc import METHODS
from ui import cp, fp, plots as pl
from ui.colors import CAT
from ui.report import cell
from .frame import FAMN, Box, before
from .page import EX, T, page, peq

ALL = tuple(EX)
GO = go_ = None


def one(o, x, H=False, X=0, lab="Series"):
    """The usual choices: series, season, maybe horizon and other series."""
    e = EX.get(getattr(x, "example", None), {})
    vs = list(x.vars)
    c = st.columns([2] + ([3] if X else []) + [1] * (1 + H))
    y = o.sel(c[0], "y", lab, vs, index=vs.index(e["target"]) if e.get("target") in vs else 0)
    P = []
    if X:
        r = [v for v in vs if v != y]
        d = [v for v in e.get("x", []) if v in r] or r[:6]
        P = o.multi(c[1], "x", "Candidate predictors", r, d)
        if X == 2 and not P:
            st.warning("Choose at least one candidate.")
            st.stop()
    h = o.int(c[-2], "H", "Periods ahead", e.get("h", max(4, min(12, len(x.df) // 10))), 1, 366) if H else 1
    s = o.int(c[-1], "s", "Season length", max(1, x.per), 1, 366, help="12 for months, 4 for quarters, 1 for none.")
    return dict(y=y, X=P, H=h, s=s, seed=1, xhow="fc")


# ==================================================================== plan
def _plan_o(o, x):
    a = one(o, x, True)
    c = st.columns(3)
    a["use"] = o.sel(c[0], "use", "What the forecast is for", {"stock": "Stock, staff, capacity: being short costs more", "budget": "Budget: too much income expected costs more", "sym": "Both errors cost the same", "risk": "Risk: the bad tail matters", "sign": "Direction: up or down", "policy": "Policy: the path under a decision"})
    a["cu"] = o.num(c[1], "cu", "Cost of a forecast one unit too low", 3. if a["use"] == "stock" else 1., .0001)
    a["co"] = o.num(c[2], "co", "Cost of a forecast one unit too high", 2. if a["use"] == "budget" else 1., .0001)
    c = st.columns(3)
    a["upd"] = o.int(c[0], "upd", "Periods between two forecasts", 1, 1, 366)
    a["lag"] = o.int(c[1], "lag", "Publication delay of the last value, periods", 0, 0, 60)
    a["rev"] = o.tog(c[2], "rev", "The first figures are revised later", False)
    return a


def _plan_c(out, x, a, cb):
    b = Box(x, a)
    n, H, s = len(b.y), a["H"], b.s
    q = a["cu"] / (a["cu"] + a["co"])
    k = min(max(2, int(np.sqrt(n)) if n < 60 else 24), max(2, (n - max(12, 2 * s)) // a["upd"]))
    out.head().cards({"Periods available": n, "Periods to forecast": H + a["lag"], "Best quantile to report, %": 100 * q, "Past dates for the test": k})
    lo = {"stock": "Pinball loss at the best quantile, coverage of the intervals", "budget": "Pinball loss at the best quantile, bias", "sym": "RMSE for the mean, MAE for the median, MASE", "risk": "Pinball loss at 1%, 5%, 95%, 99%; coverage tests", "sign": "Share of right directions, test of Pesaran and Timmermann", "policy": "RMSE of the conditional path, CRPS"}[a["use"]]
    R = [("Target", a["y"]), ("Last value known", b.tl[-1]), ("First period to forecast", b.xl[0] if not a["lag"] else f"{b.xl[0]}; it takes {a['lag']} more steps because of the delay"), ("Horizon to test", f"1 to {H + a['lag']} periods"), ("Number to report", f"The {100 * q:.0f}% quantile of the forecast distribution" + ("" if abs(q - .5) > .01 else ", the median") + ", with an interval"), ("Criteria", lo),
         ("Test", f"{k} past dates, one every {a['upd']} period{'s' if a['upd'] > 1 else ''}, the model estimated again at each"), ("Benchmarks", "Naive, drift" + (", seasonal naive" if s > 1 else "") + ", theta"), ("Data at each date", "Values as they were first published (vintages), not the revised ones" if a["rev"] else "The present file, cut at each date"), ("Stop rule", "Keep the simple method when the complicated one is not clearly better")]
    out.tab("Plan").table(pd.DataFrame(R, columns=["Item", "Choice"]), "Plan of the forecast", "Copy it into the article before the results are known.")
    g = np.linspace(-3, 3, 121)
    out.fig(lambda: cp.curve(g, np.where(g > 0, a["cu"] * g, -a["co"] * g), xtitle="Outcome minus forecast", ytitle="Cost", vline=0), "The cost of an error", f"With these costs the best number to report is the {100 * q:.0f}% quantile: cost of too low / (cost of too low + cost of too high).")
    W = [("Enough cycles", f"{n / s:.1f} seasons" if s > 1 else "–", "at least 3 for a season", s == 1 or n / s >= 3), ("Sample against horizon", f"{n / H:.1f} times the horizon", "at least 4 times", n / H >= 4), ("Errors for the intervals", f"{k * H} errors", "at least 20", k * H >= 20), ("Last value", b.tl[-1], "no missing values at the end", int(np.isnan(x.df[a["y"]].to_numpy(float)[-1:]).sum()) == 0 or getattr(x, "example", None) is not None)]
    out.table(pd.DataFrame([(a_, b_, c_, "yes" if d_ else "no") for a_, b_, c_, d_ in W], columns=["Condition", "Here", "Rule of thumb", "Met"]), "Is the sample large enough?")
    if n / H < 4:
        out.bad("The horizon is long for this sample. Beyond a quarter of the sample, foresight methods describe the future better than a single forecast.")
    out.links(["allchecks", "race", "design"], "Next")


page("plan", "Plan of the forecast", "assignment", "Purpose, cost of the errors, horizon, test and criteria, before any model", "Decide what the forecast is for. The cost of the errors decides which number to report and how to judge it.", "Christoffersen and Diebold (1997); Gneiting (2011); Tashman (2000)", "", "sales", _plan_o, _plan_c, "Write the plan", ALL)


# ==================================================================== all checks
def _all_c(out, x, a, cb):
    b = Box(x, a)
    c = pt.check(b.y, b.s)
    if c["flat"]:
        raise ModelError("The series does not vary.")
    F = [q for q in c["Q"] if q["found"]]
    out.head().cards({"Periods": len(b.y), "Questions with a yes": len({q["Question"] for q in F}), "Changes before a stationary model": ", ".join(c["done"]) or "none"})
    before(out, b, None, c)
    out.tab("What to do")
    do = {"trend": ("Difference it, take out a trend, or choose a model with a moving level", "pbtrend"), "season": ("Seasonal adjustment, or a model with a season", "pbseason"), "nonlin": ("Threshold and switching models, learners", "setar"), "vol": ("GARCH, stochastic volatility, intervals that change", "pbvar"), "breaks": ("Shorter window, dummies, or coefficients that change", "pbbreak"), "outliers": ("Correct them, or use heavy tails and robust losses", "pbout"), "scale": ("Logarithm or Box-Cox", "trans"), "tails": ("Intervals from simulations or past errors", "intervals"), "zero": ("Methods for intermittent demand, counts", "pbzero")}
    seen, R, L = set(), [], []
    for q in F:
        if q["need"] in do and q["need"] not in seen:
            seen.add(q["need"])
            ms = [METHODS[k].name for k in pt.GOTO.get(q["need"], "").split() if k in METHODS]
            R.append({"Found": q["Question"], "Reading": q["text"], "What helps": do[q["need"]][0], "Models that contain it": ", ".join(ms) or "–"})
            L.append(do[q["need"]][1])
    if R:
        out.table(pd.DataFrame(R), "What was found and what helps")
        out.links(L[:6], "Pages that compare treating with modelling")
    else:
        out.good("Nothing special was found: simple methods are hard to beat here.")
    out.links(["race", "which"], "Next")


page("allchecks", "All checks at once", "fact_check", "Trend, unit root, season, memory, variance, nonlinearity, breaks, outliers, distribution: found or not, and what to do", "Asks the series every question that matters for a forecast and says what follows from each answer.", "", "", "sales", lambda o, x: one(o, x), _all_c, "Check the series", ALL)


# ==================================================================== which method
def _which_o(o, x):
    a = one(o, x, True, 1)
    c = st.columns(3)
    a["why"] = o.tog(c[0], "why", "The model must be easy to explain", False)
    a["iv"] = o.tog(c[1], "iv", "Intervals matter as much as the forecast", False)
    a["fast"] = o.tog(c[2], "fast", "It must run in seconds", False)
    return a


def _which_c(out, x, a, cb):
    b = Box(x, a)
    c = pt.check(b.y, b.s)
    n = len(b.y)
    need = {q["need"] for q in c["Q"] if q["found"]} & set(pt.NEED)
    if "breaks" in need and sum(q["found"] for q in c["Q"] if q["need"] == "breaks") == 0:
        need.discard("breaks")
    easy = ("lin1", "adv1", "nl1")
    R = []
    for k, m in METHODS.items():
        if n < m.minn or (m.pos and (b.y <= 0).any()):
            continue
        z = float((b.y == 0).mean())
        if k in ("croston", "ingarch") and z < .1 or k in ("bass", "grey", "growth", "lppls") and b.s > 1 or k == "har":
            continue
        if ("sys" in m.tags or m.x == 2) and not a["X"]:
            continue
        ok = [q for q in need if m.can.get(q)]
        no = [q for q in need if not m.can.get(q)]
        p = 3. * len(ok) - 2. * len([q for q in no if q in ("season", "zero")]) - 1. * len(no)
        p += (1.5 if m.x and a["X"] else 0) + (1 if m.can.get("short") and n < 60 else 0) - (2 if m.fam in ("ml", "dl", "adv2") and n < 80 else 0) + (.7 if m.fam in ("ml", "dl") and n > 1000 else 0)
        p += (1.5 if a["why"] and m.fam in easy else -1.5 if a["why"] and m.fam in ("ml", "dl", "fm") else 0) - (2 * m.slow if a["fast"] else .3 * m.slow) + (.8 if k in ("theta", "ets", "autoarima", "comb", "scum") else 0)
        p += (.7 if a["iv"] and m.fam in ("adv1", "vol", "adv2") else 0) - max(0, sum(m.can.get(q, 0) for q in ("nonlin", "vol", "breaks")) - len(ok)) * .4
        R.append((p, k, ok, no))
    R.sort(key=lambda r: -r[0])
    out.head().cards({"Periods": n, "Season length": b.s, "Features to respect": ", ".join(pt.NEED[q].lower() for q in need) or "none"})
    out.good("Start with " + ", ".join(METHODS[r[1]].name for r in R[:3]) + ". Then compare them with the simple methods in the test period: this list comes from the features of the series, not from its errors.")
    out.links([r[1] for r in R[:6]], "Suggested pages")
    mx = max(r[0] for r in R)
    out.tab("Suggestions").table(pd.DataFrame([{"Rank": i + 1, "Method": METHODS[k].name, "Family": FAMN.get(METHODS[k].fam, ""), "Suitability, 0 to 100": 100 * max(p, 0) / mx, "It contains": ", ".join(pt.NEED[q].lower() for q in ok) or "–", "It misses": ", ".join(pt.NEED[q].lower() for q in no) or "–", "When to use it": METHODS[k].when} for i, (p, k, ok, no) in enumerate(R[:20])]), "Methods that suit this series", digits=0)
    f = {}
    for p, k, *_ in R:
        f.setdefault(FAMN.get(METHODS[k].fam, ""), []).append(p)
    v = {k: 100 * max(max(q), 0) / mx for k, q in f.items()}
    o = sorted(v, key=lambda k: v[k])
    out.fig(lambda: cp.hbars(o, [v[k] for k in o], "Suitability of the best method of the family", fmt=".0f"), "Families")
    before(out, b, None, c)
    out.links(["race"], "Let the past decide")


page("which", "Which method suits this series?", "alt_route", "Matches the features of the series, your needs and all methods", "Reads the features of the series and lists the methods that contain them.", "Kang, Hyndman and Smith-Miles (2017); Petropoulos et al. (2022)", "", "sales", _which_o, _which_c, "Suggest methods", ALL)


# ==================================================================== features
def _feat_o(o, x):
    a = one(o, x)
    a["Z"] = o.multi(st, "z", "Compare with these series", [v for v in x.vars if v != a["y"]], [v for v in x.vars if v != a["y"]][:11])
    return a


def _feat_c(out, x, a, cb):
    D, nm = [], []
    for i, v in enumerate([a["y"]] + a["Z"]):
        y = x.get([v])[0][:, 0]
        cb(i / (1 + len(a["Z"])))
        if len(y) >= 24 and np.ptp(y) > 0 and len(np.unique(y)) > 4:
            D.append(look.features(y, a["s"]))
            nm.append(v)
    if not D or nm[0] != a["y"]:
        raise ModelError("The series needs at least 24 different periods.")
    f = pd.DataFrame(D, index=nm)
    SAY = {"Strength of the trend": "near 1: the trend rules", "Strength of the season": "near 1: the season rules", "Predictability from the spectrum, %": "0: noise, 100: a clean cycle; after the usual differences", "Permutation entropy": "1: no order pattern", "First autocorrelation": "memory from one period to the next", "Lumpiness (variance of the block variances)": "large: the variance changes", "Stability (variance of the block means)": "large: the level changes", "Scaling exponent (0.5: random walk)": "below 0.5: the level returns; above: changes persist", "λ of Box and Cox": "0: logarithm, 1: no change", "Nonlinearity (Teräsvirta, per period)": "large: a nonlinear model may help", "ARCH effect (R² of squared errors)": "large: volatility comes in waves", "Flat spots": "longest stay in the same tenth of the values", "Spikiness (influence of single values)": "large: single values dominate"}
    r = f.iloc[0]
    out.head().cards({"Strength of the trend": r["Strength of the trend"], "Strength of the season": r["Strength of the season"], "Predictability from the spectrum": f"{r['Predictability from the spectrum, %']:.1f}%", "Scaling exponent": r["Scaling exponent (0.5: random walk)"]})
    out.tab("Features").table(pd.DataFrame({"Feature": f.columns, a["y"]: r.to_numpy(float), "Reading": [SAY.get(k, "") for k in f.columns]}), f"Features of {a['y']}", "Computed on the standardised series, except length, λ, skewness and kurtosis.")
    if len(f) > 1:
        out.tab("All series").table(f.T.reset_index().rename(columns={"index": "Feature"}), "Features of all series", digits=3)
        Z = f.drop(columns=["Length"]).fillna(f.median()).fillna(0)
        Z = Z.loc[:, Z.std() > 1e-9]
        Z = (Z - Z.mean()) / Z.std(ddof=0)
        out.fig(lambda: pl.heat(np.clip(Z.to_numpy().T, -2.5, 2.5), nm, list(Z.columns), "Standardised", -2.5, 2.5, text=False, height=720), "Which series are alike?", "Blue and yellow: far below and far above the mean of these series.")
        if len(f) > 3:
            U, S_, V = np.linalg.svd(Z.to_numpy(), full_matrices=False)
            P, sh = U[:, :2] * S_[:2], 100 * S_ ** 2 / (S_ ** 2).sum()
            out.fig(lambda: _map(P, nm, sh), "Map of the series", "Two principal components of the features. Neighbours behave alike, so the same methods tend to suit them.")
            w = np.argsort(-np.abs(V[0]) * S_[0] - np.abs(V[1]) * S_[1])[:12]
            out.table(pd.DataFrame({"Feature": Z.columns[w], "Horizontal axis": V[0][w], "Vertical axis": V[1][w]}), "What the axes mean", digits=2)
    m = [k for k, v in (("Strong trend: damped trend, theta, ARIMA with drift", r["Strength of the trend"] > .8), ("Strong season: ETS, seasonal ARIMA, TBATS", r["Strength of the season"] > .6), ("Hardly predictable changes: the naive forecast is hard to beat", r["Predictability from the spectrum, %"] < 5), ("Volatility in waves: GARCH and its relatives", r["ARCH effect (R² of squared errors)"] > .1), ("Many zeros: Croston, TSB", r["Zeros, share"] > .1)) if v]
    out.tab("Reading")
    for t in m or ["No feature stands out. Start with the theta method, exponential smoothing and automatic ARIMA."]:
        out.note(t + ".")


def _map(P, nm, sh):
    import plotly.graph_objects as go
    f = go.Figure()
    f.add_scatter(x=P[:, 0], y=P[:, 1], mode="markers+text", text=nm, textposition="top center", marker=dict(size=[17] + [11] * (len(nm) - 1), color=[CAT[1]] + [CAT[0]] * (len(nm) - 1)), hovertemplate="%{text}<extra></extra>")
    f.update_xaxes(title_text=f"Component 1, {sh[0]:.0f}% of the variation", zeroline=True)
    f.update_yaxes(title_text=f"Component 2, {sh[1]:.0f}%", zeroline=True)
    return pl.finish(f, 460, False, False)


page("feats", "Features of the series", "fingerprint", "Thirty numbers that describe a series, a map of all series, and what follows", "Describes a series by its features, as the winners of the M4 competition did, and shows which series are alike.", "Kang, Hyndman and Smith-Miles (2017); Montero-Manso et al. (2020); Hyndman, Wang and Laptev (2015)", "R: tsfeatures, feasts; Python: tsfresh, tsfeatures", "demo_series", _feat_o, _feat_c, "Compute the features", ALL)


# ==================================================================== predictability
def _fc_c(out, x, a, cb):
    b = Box(x, a, 40)
    y, s = b.y, b.s
    z, done, _, _ = pt.stationary(y, s)
    om = pt.entropy(z)
    C, p, _ = look.content(y, s, max(a["H"], 8))
    cb(.4)
    pos = (y > 0).all()
    V = look.variance_ratio(y, log=pos)
    se, ap = look.sampen(z)
    g = np.random.default_rng(1)
    S = [look.sampen(g.permutation(z))[0] for _ in range(39)] if len(z) <= 600 else []
    pe = dc.perm(z)
    PE = [dc.perm(g.permutation(z)) for _ in range(199)]
    lim = next((h - 1 for h, r2, o2 in C if not (np.isfinite(o2) and o2 > .02)), len(C))
    out.head().cards({"Predictability from the spectrum": f"{om:.1f}%", "R² one period ahead, past dates": C[0][2], "Useful horizon, periods": lim, "Autoregressive lags": p})
    out.good(f"After {', '.join(done) or 'no change'}, an autoregression explains {100 * max(C[0][2], 0):.0f}% of the next period on past dates. " + (f"The gain over the plain mean is gone after {lim} period{'s' if lim != 1 else ''}: beyond that, forecast the trend and the season, not the short-run movements." if lim < len(C) else "The gain lasts over all horizons that were tried."))
    out.tab("By horizon").fig(lambda: pl.lines([c[0] for c in C], [np.array([c[1] for c in C]), np.array([c[2] for c in C])], ["Inside the sample", "On past dates"], "R² against the mean", "Horizon", zero=True, markers=True), "Forecast content", "How much a direct autoregression improves on the mean. Below zero: worse than the mean.")
    out.table(pd.DataFrame(C, columns=["Horizon", "R² inside the sample", "R² on past dates"]), "Forecast content by horizon", "Galbraith (2003). Series after: " + (", ".join(done) or "no change") + ".", digits=3)
    n = len(y)
    e1 = [np.sqrt(np.mean((y[h:] - y[:-h]) ** 2)) for h in range(1, len(C) + 1)]
    out.fig(lambda: cp.curve([c[0] for c in C], np.array(e1), xtitle="Horizon", ytitle="RMSE", markers=True), "Error of the naive forecast by horizon", "The number that every method on this series has to beat.")
    out.tab("Tests")
    m = min(max(s, 10), len(z) // 4)
    r = look._acf(z, m)
    q = len(z) * (len(z) + 2) * (r ** 2 / (len(z) - np.arange(1, m + 1))).sum()
    R = [T(f"Ljung and Box, {m} lags", "The changes are noise", q, f"χ²({m})", stats.chi2.sf(q, m), "They can be forecast", "No memory found")]
    for k, vr, zt, pv in V:
        R.append(T(f"Variance ratio, {k} periods: {vr:.3f}" if k != "all" else "Variance ratios, joint (Chow and Denning)", "Random walk", zt, "Normal" if k != "all" else "Studentised maximum", pv, "Not a random walk", "Random walk not rejected"))
    pp = (1 + sum(v <= pe for v in PE)) / 200
    R.append(T("Permutation entropy against shuffled data", "No order pattern", pe, "Permutations", pp, "Order patterns exist", "No order pattern"))
    if S and np.isfinite(se):
        R.append(T("Sample entropy against shuffled data", "No repeated patterns", se, "Permutations", (1 + sum(v <= se for v in S if np.isfinite(v))) / 40, "Patterns come back", "No pattern found"))
    out.tests(R, "Can anything be forecast?", "Variance ratios of Lo and MacKinlay, robust to a changing variance" + (", on logarithms." if pos else "."))
    out.table(pd.DataFrame([("Predictability from the spectrum, % (Goerg)", om, "0 noise, 100 pure cycle"), ("Permutation entropy", pe, "1: no order"), ("Sample entropy", se, "small: regular"), ("Approximate entropy", ap, "small: regular")], columns=["Measure", "Value", "Scale"]), "Disorder of the series", "After: " + (", ".join(done) or "no change") + ".")
    f, I = np.fft.rfftfreq(len(z))[1:], np.abs(np.fft.rfft(z - z.mean())[1:]) ** 2
    w = np.convolve(np.pad(I, 3, mode="reflect"), np.ones(7) / 7, "valid")
    out.fig(lambda: cp.curve(f, w / w.mean(), xtitle="Frequency, cycles per period", ytitle="Density, mean 1", hline=1), "Spectrum of the changes", "Flat: nothing to forecast. Peaks: cycles.")


page("fcable", "Can it be forecast?", "visibility", "Predictability, useful horizon, variance ratios, entropies", "Measures how much of the future is contained in the past, and up to which horizon.", "Goerg (2013); Galbraith (2003); Lo and MacKinlay (1988); Chow and Denning (1993); Bandt and Pompe (2002)", "R: ForeCA, vrtest; Python: antropy", "sales", lambda o, x: one(o, x, True), _fc_c, "Measure", ALL)


# ==================================================================== season
def _sea_c(out, x, a, cb):
    b = Box(x, a, 24)
    y, s, n = b.y, b.s, len(b.y)
    C, g, pg, per, I = look.periods(y)
    out.head()
    if s > 1 and n >= 2 * s + 2:
        R = look.season_tests(y, s)
        k = sum(r[4] < .05 for r in R)
        ft, fs = fc.strength(y, s)
        A = am.nsdiffs(y, s)[0] if n > 3 * s else 0
        L = pd.Series(y).rolling(s, center=True).mean().to_numpy()
        d = y - L
        q = n // s
        sw = np.array([np.nanstd(d[j * s:(j + 1) * s]) for j in range(q)])
        lv = np.array([np.mean(y[j * s:(j + 1) * s]) for j in range(q)])
        i = np.isfinite(sw)
        rho, pr = stats.spearmanr(lv[i], sw[i]) if i.sum() > 4 else (np.nan, np.nan)
        out.cards({"Tests that find a season": f"{k} of {len(R)}", "Strength of the season, 0 to 1": float(fs), "Seasonal differences": int(A), "Swings and level, correlation": rho})
        out.good(f"{k} of {len(R)} tests find a season of length {s}; its strength is {fs:.2f} of 1. " + ("The swings grow with the level: use logarithms or a multiplicative season. " if np.isfinite(pr) and pr < .05 and rho > 0 else "The swings do not grow with the level: an additive season is enough. ") + ("The season drifts through time, so a fixed set of indices is not enough." if A else "The season is stable: dummies or Fourier terms can describe it."))
        out.tab("Tests").tests([T(*r[:4], r[4], "Season", "No season found") for r in R], "Is there a season?", "All tests use the changes of the series.")
        if n > 3 * s:
            oc = am.ocsb(y, s)
            if oc is not None and np.isfinite(oc[0]):
                out.table(pd.DataFrame([{"Test": "Osborn, Chui, Smith and Birchenhall", "Null hypothesis": "The season drifts (seasonal unit root)", "Statistic": oc[0], "5% critical value": oc[1], "Reading": "It drifts: seasonal difference" if oc[0] > oc[1] else "It is stable"}]), "Fixed or drifting season?", "The page on seasonal unit roots gives HEGY and Canova-Hansen by frequency.")
        out.links(["urseas"])
        out.tab("Shape")
        out.fig(lambda: fp.season(y, s), "The season")
        S = dc.stl(y, s)
        ix = np.array([S["Season"][np.arange(n) % s == j] for j in range(s)], dtype=object)
        out.table(pd.DataFrame([{"Season": j + 1, "Mean index": np.mean(v), "First third": np.mean(v[:max(1, len(v) // 3)]), "Last third": np.mean(v[-max(1, len(v) // 3):]), "Change": np.mean(v[-max(1, len(v) // 3):]) - np.mean(v[:max(1, len(v) // 3)])} for j, v in enumerate(ix)]) if s <= 60 else pd.DataFrame({"Season": np.arange(1, s + 1), "Mean index": [np.mean(v) for v in ix]}), "Seasonal indices", "From STL, in units of the series.", digits=3)
        if s <= 60 and q >= 3:
            Z = d[:q * s].reshape(q, s)
            m = np.nanmax(np.abs(Z))
            out.fig(lambda: pl.heat(Z, [str(j + 1) for j in range(s)], [str(b.tl[j * s])[:7] for j in range(q)], "Distance from the trend", -m, m, text=False, height=max(300, 20 * q + 130), xtitle="Season"), "Season by cycle", "Colours that change from top to bottom show a season that moves.")
        out.fig(lambda: cp.scatter(lv[i], sw[i], "Mean level of the cycle", "Size of the swings"), "Do the swings grow with the level?")
    else:
        out.cards({"Periods": n, "Season length": s})
        out.note("Set a season length above 1, with at least two full cycles, for the seasonal tests. The candidates below come from the data.")
    out.tab("Which lengths?")
    if C:
        out.table(pd.DataFrame(C, columns=["Season length", "Autocorrelation there", "Share of the spectrum, %"]), "Season lengths that the data suggest", "Peaks of the periodogram that are also peaks of the autocorrelations.", digits=3)
    out.tests([T("Fisher's g, largest peak of the periodogram", "No cycle at all", g, "Exact", pg, "A cycle exists", "No cycle found")], "Is there any cycle?")
    i = (per > 1.9) & (per < n / 2)
    out.fig(lambda: cp.curve(per[i], I[i] / I.mean(), xtitle="Period length", ytitle="Power, mean 1", logx=True, vline=s if s > 1 else None), "Periodogram of the changes")
    r = look._acf(np.diff(y), min(max(3 * s, 40), n // 2, 400))
    out.fig(lambda: fp.correl(r, np.asarray(look.am_pacf(np.diff(y) / np.std(np.diff(y)), min(len(r), 60))), n - 1, s), "Autocorrelations of the changes")
    out.links(["sarima", "ets", "tbats", "ucm", "pbseason", "decomp"], "Models with a season, and the comparison of treatments")


page("seasonp", "Season", "calendar_month", "Six tests, strength, additive or multiplicative, drifting or fixed, several seasons, unknown lengths", "Is there a season, of which length and shape, and does it move?", "Kruskal and Wallis (1952); Osborn et al. (1988); Wang, Smith and Hyndman (2006); Vlachos, Yu and Castelli (2005)", "R: seastests, forecast; Python: statsmodels", "sales", lambda o, x: one(o, x), _sea_c, "Study the season", ALL)


# ==================================================================== decomposition
def _dec_o(o, x):
    a = one(o, x)
    k = [q for q in dc.KINDS if a["s"] > 1 or q not in ("classic", "stl", "mstl")]
    c = st.columns([2, 1, 1, 1])
    a["kind"] = o.sel(c[0], "kind", "Decomposition", {q: dc.KINDS[q] for q in k}, index=k.index("stl") if "stl" in k else k.index("ceemdan"))
    a["K"] = o.int(c[1], "K", "Components", 5, 2, 12, "For SSA, modes and wavelets")
    a["mult"] = o.tog(c[2], "mult", "Multiplicative (classical)", False)
    a["s2"] = o.text(c[3], "s2", "More seasons", "168" if getattr(x, "example", "") == "load" else "", "For MSTL, for example 168")
    a["cmp"] = o.tog(st, "cmp", "Compare all decompositions", True)
    return a


def _dec_c(out, x, a, cb):
    b = Box(x, a, 24)
    y, n = b.y, len(b.y)
    try:
        ex = [int(float(v)) for v in a["s2"].replace(",", " ").split()]
    except ValueError:
        raise ModelError("Write season lengths as numbers.")
    C = dc.run(y, a["kind"], b.s, a["K"], 1, 60, a["mult"] and (y > 0).all(), ex)
    cb(.4)
    t = dc.table(y, C)
    tot = np.prod(list(C.values()), 0) if a["kind"] == "classic" and a["mult"] and (y > 0).all() else np.sum(list(C.values()), 0)
    er = np.nanmax(np.abs(tot - y)) / (y.std() or 1)
    j = t["Variance, % of the series"].argmax()
    out.head().cards({"Components": len(C), "Largest component": t["Component"][j], "Its share of the variance": f"{t['Variance, % of the series'][j]:.0f}%", "Largest rebuilding error, in std. deviations": float(er)})
    out.tab("Components").fig(lambda: pl.panels(b.tm, [y] + list(C.values()), [b.name] + list(C), zero=False, nc=1, h=135), dc.KINDS[a["kind"]], data=pd.DataFrame({"Time": b.tl, b.name: y} | C))
    out.table(t, "What each component carries", "Shares need not add up to 100 when components are correlated.", digits=2)
    M = np.array([v for v in C.values()])
    i = np.isfinite(M).all(0)
    R = np.corrcoef(M[:, i])
    out.fig(lambda: pl.heat(R, list(C), list(C), "Correlation", -1, 1), "Are the components separate?", "Correlations near zero: each component has its own content.")
    if a["kind"] in ("classic", "stl", "mstl"):
        e = C["Rest"][np.isfinite(C["Rest"])]
        m = min(max(b.s, 10), len(e) // 4)
        r = look._acf(e, m)
        q = len(e) * (len(e) + 2) * (r ** 2 / (len(e) - np.arange(1, m + 1))).sum()
        jb = stats.jarque_bera(e)
        sr = r[b.s - 1] if len(r) >= b.s else np.nan
        out.tab("The rest").tests([T(f"Ljung and Box, {m} lags", "The rest is noise", q, f"χ²({m})", stats.chi2.sf(q, m), "Memory is left: model it", "Nothing is left"), T("Autocorrelation at the seasonal lag", "No season is left", sr * np.sqrt(len(e)), "Normal", 2 * stats.norm.sf(abs(sr) * np.sqrt(len(e))), "Season is left or was removed twice", "The season is gone"), T("Jarque and Bera", "Normal", jb[0], "χ²(2)", jb[1], "Not normal", "Close to normal")], "Tests of the rest")
        out.fig(lambda: cp.curve(b.tm, C["Rest"], zero=True), "The rest")
        z = np.flatnonzero(np.abs(C["Rest"] - np.nanmedian(C["Rest"])) > 4 * 1.4826 * np.nanmedian(np.abs(C["Rest"] - np.nanmedian(C["Rest"]))))
        if len(z) and len(z) < n / 5:
            out.table(pd.DataFrame({"Period": [b.tl[q] for q in z], "Value": y[z], "Rest": C["Rest"][z]}), "Unusual values in the rest")
    if a["cmp"]:
        out.tab("Comparison")
        rows, Tr = [], {}
        L = [k for k in dc.KINDS if b.s > 1 or k not in ("classic", "stl", "mstl")]
        for q, k in enumerate(L):
            try:
                D = dc.run(y, k, b.s, a["K"], 1, 30, False, ex)
            except (ModelError, ValueError, np.linalg.LinAlgError, IndexError):
                continue
            w = dc.table(y, D)
            sl = [v for v, l in zip(D.values(), w["Mean period length"]) if l > max(2 * b.s, 20)] or [list(D.values())[0]]
            Tr[dc.KINDS[k]] = np.sum(sl, 0)
            rows.append({"Decomposition": dc.KINDS[k], "Components": len(D), "Slow part, % of the variance": 100 * np.nanvar(Tr[dc.KINDS[k]]) / np.var(y), "Roughness of the slow part": np.nanstd(np.diff(Tr[dc.KINDS[k]], 2)) / np.std(np.diff(y, 2)), "Largest correlation between components": np.nanmax(np.abs(np.corrcoef(np.array([v for v in D.values()])[:, np.isfinite(np.array([v for v in D.values()])).all(0)]) - np.eye(len(D)))) if len(D) > 1 else 0.})
            cb(.4 + .6 * (q + 1) / len(L))
        out.table(pd.DataFrame(rows), "All decompositions of this series", "Slow part: components with long cycles, taken together.", digits=3)
        out.fig(lambda: pl.lines(b.tm, list(Tr.values()), list(Tr), b.name), "The slow part by method")
    out.note("For a forecast, a decomposition must use only the past at each date. The pages that forecast the components decompose again at every test date.", "warning")
    out.links(["stlf", "hydecomp", "hyemd", "hywave"], "Forecast the components")


page("decomp", "Decomposition", "stacks", "Twelve ways to split a series: classical, STL, MSTL, SSA, EMD, EEMD, CEEMDAN, VMD, empirical wavelets, MODWT, filters", "Splits the series into slow, seasonal and fast parts that are easier to understand and to forecast.", "Cleveland et al. (1990); Golyandina, Nekrutkin and Zhigljavsky (2001); Huang et al. (1998); Colominas, Schlotthauer and Torres (2014); Dragomiretskiy and Zosso (2014); Gilles (2013)", "R: stats::stl, Rssa, EMD, VMDecomp; Python: statsmodels, PyEMD, vmdpy, ewtpy", "sales", _dec_o, _dec_c, "Decompose", ALL)


# ==================================================================== chaos
def _cha_c(out, x, a, cb):
    from engine import nonlin
    b = Box(x, a, 100)
    z, done, _, _ = pt.stationary(b.y, b.s)
    c = look.chaos(z)
    g = np.random.default_rng(1)
    cb(.4)
    S = [look.chaos(nonlin.iaaft(z, 1, 7 + i)[0] if np.ndim(nonlin.iaaft(z, 1, 7 + i)) > 1 else nonlin.iaaft(z, 1, 7 + i), 1)["dim"][5] for i in range(9)]
    cb(.8)
    try:
        le = nonlin.lyapunov(z)
        lam = float(le["lam"] if isinstance(le, dict) else le[0])
    except Exception:
        lam = np.nan
    d = np.array(c["dim"])
    sat = np.isfinite(d[-3:]).all() and np.ptp(d[-3:]) < .35 and d[-1] < 5
    out.head().cards({"0-1 test, K": c["K"], "Correlation dimension, 8 lags": float(d[-1]), "Largest Lyapunov exponent": lam, "Points on diagonals (determinism), %": 100 * c["det"]})
    if c["K"] > .8 and sat:
        out.bad("The measures agree with low-dimensional chaos: short horizons can be forecast with nonlinear methods, long ones cannot.")
    elif c["K"] > .8:
        out.good("K is near 1, but the dimension keeps growing with the number of lags: this is what noise looks like, not low-dimensional chaos.")
    else:
        out.good("K is far from 1: the movement is regular, a cycle or a slow drift.")
    out.tab("Measures").table(pd.DataFrame([("0-1 test of Gottwald and Melbourne, K", c["K"], "0: regular, 1: chaos or noise"), ("Correlation dimension with 8 lags", d[-1], "levels off: low-dimensional; keeps growing: noise"), ("Same, mean of nine linear surrogates", float(np.nanmean(S)), "with 6 lags; compare with " + cell(float(d[5]), 3)), ("Largest Lyapunov exponent, per period", lam, "above 0: small differences grow"), ("Determinism, %", 100 * c["det"], "share of recurrences on diagonals"), ("Longest diagonal, periods", c["lmax"], "how long similar pasts stay together"), ("Mean diagonal, periods", c["lmean"], "typical horizon of analogies")], columns=["Measure", "Value", "Reading"]), "Chaos, noise or cycle?", "Series after: " + (", ".join(done) or "no change") + ".")
    out.fig(lambda: pl.lines(np.arange(1, 9), [d, np.arange(1, 9.)], ["The series", "Noise"], "Correlation dimension", "Lags used", markers=True), "Does the dimension level off?")
    out.fig(lambda: pl.lines(np.log(c["r"]), [np.log(np.maximum(v, 1e-9)) for v in c["sums"].values()], [f"{k} lags" for k in c["sums"]], "ln C(r)", "ln r"), "Correlation sums")
    out.tab("Recurrences").fig(lambda: _rec(c["RP"]), "Recurrence plot", "A point: the series was in a similar state at both dates. Diagonal lines: it then moved alike. White bands: a change of regime.")
    k = 1
    out.fig(lambda: cp.scatter(z[:-k], z[k:], "This period", "Next period", fit=False), "Map from one period to the next", "A clear curve: a deterministic rule. A cloud: noise.")
    out.links(["nltest", "knn", "esn", "gpr"], "Next")


def _rec(R):
    import plotly.graph_objects as go
    i, j = np.nonzero(R[::1, ::1])
    if len(i) > 40000:
        k = np.random.default_rng(1).choice(len(i), 40000, replace=False)
        i, j = i[k], j[k]
    f = go.Figure(go.Scattergl(x=i, y=j, mode="markers", marker=dict(size=2.2, color=pl.main()[0]), hoverinfo="skip"))
    f.update_yaxes(scaleanchor="x")
    return pl.finish(f, 560, False, False)


page("chaos", "Chaos, noise or cycle", "blur_on", "0-1 test, correlation dimension, Lyapunov exponent, recurrence plot, surrogates", "Tells irregular movements that follow a rule from pure noise. It limits how far ahead a forecast can reach.", "Gottwald and Melbourne (2004); Grassberger and Procaccia (1983); Marwan et al. (2007)", "R: nonlinearTseries, Chaos01; Python: nolds, pyunicorn", "cycle", lambda o, x: one(o, x), _cha_c, "Measure", ALL)


# ==================================================================== leading series
def _lead_c(out, x, a, cb):
    b = Box(x, a, 40)
    R, C, MI, m, done = look.lead(b.y, b.X, b.xn, b.s, max(12, 2 * a["H"]), a["H"])
    if not len(R):
        raise ModelError("The candidates do not vary.")
    R = R.sort_values("Gain in RMSE on past dates, %", ascending=False)
    k = R.iloc[0]
    out.head().cards({"Candidates": len(R), "Best candidate": k["Series"], "Its gain on past dates": f"{k['Gain in RMSE on past dates, %']:.1f}%", "Series with a useful lead": int((R["p-value, Clark and West"] < .05).sum())})
    n = int((R["p-value, Clark and West"] < .05).sum())
    (out.good if n else out.bad)(f"{n} of {len(R)} candidates improve the forecast {a['H']} period{'s' if a['H'] > 1 else ''} ahead on past dates (Clark and West, 5%)." + (" With many candidates some will look useful by chance: keep the few with a reason behind them." if len(R) > 5 else ""))
    out.tab("Which series leads?").table(R, "Leading series", f"Target after: {', '.join(done) or 'no change'}. Correlations after both series were filtered by the autoregression of the candidate. The gain compares an autoregression with and without the candidate, {a['H']} periods ahead, at a lag of at least the horizon.", digits=3)
    q = R[::-1]
    out.fig(lambda: cp.hbars(list(q["Series"]), q["Gain in RMSE on past dates, %"].to_numpy(), "Gain in RMSE, %", fmt=".1f", ref=0), "Gain on past dates")
    L = np.arange(-m, m + 1)
    lim = 1.96 / np.sqrt(len(b.y))
    ks = list(C)
    out.tab("Correlations by lead").fig(lambda: pl.heat(np.array([C[v] for v in ks]), [str(l) for l in L], ks, "Correlation", -max(.3, max(np.abs(C[v]).max() for v in ks)), max(.3, max(np.abs(C[v]).max() for v in ks)), text=False, xtitle="Periods by which the candidate leads", height=150 + 34 * len(ks)), "Cross-correlations", "Right of zero: the candidate moves first and can help. Left of zero: it follows the target.")
    out.fig(lambda: pl.panels(L, [C[v] for v in ks[:9]], ks[:9], "", "Lead", bands=None, zero=True), "One by one", f"Values beyond ±{lim:.2f} differ from zero at 5%.")
    out.fig(lambda: pl.lines(np.arange(1, m + 1), [MI[v] for v in ks[:8]], ks[:8], "Mutual information", "Periods by which the candidate leads", markers=True), "Any link, linear or not", "Mutual information, corrected for its bias. Zero: no link.")
    out.links(["vsel", "adl", "tfn", "lasso", "bridge"], "Use the leading series")


page("leadlag", "Leading series", "conversion_path", "Which predictors move first: filtered cross-correlations, Granger, mutual information, gain on past dates", "Looks for series that move before the target and measures what they add to a forecast.", "Box and Jenkins (1976); Granger (1969); Clark and West (2007)", "R: tseries, NlinTS; Stata: xcorr, vargranger", "macro", lambda o, x: one(o, x, True, 2), _lead_c, "Look for leads", ALL)


# ==================================================================== design of the test
def _des_o(o, x):
    a = one(o, x, True)
    c = st.columns(4)
    a["k"] = o.int(c[0], "k", "Forecast dates", 12, 2, 200)
    a["step"] = o.int(c[1], "step", "Periods between dates", 1, 1, 60)
    a["win"] = o.int(c[2], "win", "Moving window, periods", 0, 0, 100000, "0: all the past")
    a["dif"] = o.num(c[3], "dif", "Difference worth finding, % of the squared error", 10., .5, 90.)
    return a


def _des_c(out, x, a, cb):
    b = Box(x, a, 20)
    y, n, H = b.y, len(b.y), a["H"]
    s0 = max(12, 2 * b.s if n > 4 * b.s else 12, a["win"])
    E = fc.origins(n, H, a["k"], a["step"], s0)
    nm = {"theta": "Theta", "naive": "Naive"}
    D = {k: np.array([fc.simple(k, y[max(0, e - a["win"]) if a["win"] else 0:e], b.s, H) for e in E]) for k in ("naive", "drift", "theta", "ses")}
    A = np.full((len(E), H), np.nan)
    for i, e in enumerate(E):
        A[i, :len(y[e:e + H])] = y[e:e + H]
    r = {k: np.nanmean((A - f) ** 2, 1) for k, f in D.items()}
    d = r["naive"] - r["theta"]
    base = r["naive"].mean()
    sd = d.std(ddof=1)
    u = (d - d.mean())
    ac = float(np.clip((u[1:] @ u[:-1]) / (u @ u), -.5, .95)) if u @ u > 0 else 0.
    lr = sd * np.sqrt((1 + max(ac, 0)) / (1 - max(ac, 0)))
    dl = a["dif"] / 100 * base
    pw = lambda k: float(stats.norm.cdf(dl / (lr / np.sqrt(k)) - 1.96))
    nd = int(np.ceil(((1.96 + .84) * lr / dl) ** 2)) if dl > 0 else 0
    out.head().cards({"Forecast dates": len(E), "First date": b.tl[E[0] - 1], "Errors in total": int(np.isfinite(A).sum()), f"Chance to find a difference of {a['dif']:.0f}%": f"{100 * pw(len(E)):.0f}%", "Dates needed for 80%": nd})
    (out.good if pw(len(E)) >= .8 else out.bad)(f"With {len(E)} dates, a true difference of {a['dif']:.0f}% in the squared error is found with probability {100 * pw(len(E)):.0f}%." + ("" if pw(len(E)) >= .8 else f" About {nd} dates are needed for 80%. A test that finds no difference here does not show that the methods are equal."))
    out.tab("Dates").fig(lambda: _bars(E, H, n, a["win"], b), "What is known and what is forecast at each date", "Dark: used for the estimation. Orange: forecast and compared with what happened.")
    out.fig(lambda: fp.origins(b.tm, y, D["theta"], E, H, b.all, b.name), "Example with the theta method")
    g = np.unique(np.r_[np.arange(4, 61, 4), len(E), min(max(nd, 4), 400)])
    out.tab("Power").fig(lambda: cp.curve(g, 100 * np.array([pw(k) for k in g]), xtitle="Forecast dates", ytitle="Probability, %", hline=80, vline=len(E), markers=True), "Chance to find the difference", "Two-sided test at 5% for a difference of the size you typed. The noise is taken from theta against naive.")
    q = [6, 12, 24, 48, 96]
    out.table(pd.DataFrame([{"Difference in squared error, %": v} | {f"{k} dates": 100 * float(stats.norm.cdf(v / 100 * base / (lr / np.sqrt(k)) - 1.96)) for k in q} for v in (5, 10, 20, 30, 50)]), "Probability of finding a difference, %", digits=0)
    out.tab("One split or many?")
    w = np.array([np.sqrt(v) for v in r["theta"]])
    out.fig(lambda: cp.curve([b.tl[e - 1] for e in E], w, xtitle="Forecast date", ytitle="RMSE of that date", markers=True, hline=float(np.sqrt(r["theta"].mean()))), "Error of the theta method at each date", "Dashed: all dates together. A single split would have reported one of these points.")
    out.table(pd.DataFrame([{"Method": {"naive": "Naive", "drift": "Drift", "theta": "Theta", "ses": "Exponential smoothing"}[k], "RMSE, all dates": np.sqrt(v.mean()), "Smallest at one date": np.sqrt(v.min()), "Largest at one date": np.sqrt(v.max()), "Dates at which it is the best": int(sum(np.argmin([r[j][i] for j in r]) == list(r).index(k) for i in range(len(E))))} for k, v in r.items()]), "How much a single split can mislead", digits=3)
    out.tab("Leaks from the future")
    m, sg = y.mean(), y.std()
    L = []
    z = (np.r_[y[:1], y[:-1]])
    c5 = np.convolve(np.pad(y, 2, mode="edge"), np.ones(5) / 5, "valid")
    p5 = pd.Series(y).rolling(5, min_periods=1).mean().to_numpy()
    k = int(.6 * n)

    def score(f):
        e = []
        for t in range(k, n):
            Q = np.column_stack([np.ones(t - 1), f[:t - 1]])
            be = np.linalg.lstsq(Q, y[1:t], rcond=None)[0]
            e.append(y[t] - be[0] - be[1] * f[t - 1])
        return float(np.sqrt(np.mean(np.square(e))))
    L.append(("Last value", "only the past", score(y)))
    L.append(("Mean of the last five periods", "only the past", score(p5)))
    L.append(("Centred mean of five periods", "two future periods enter", score(c5)))
    out.table(pd.DataFrame(L, columns=["Predictor of the next period", "What it contains", "RMSE"]), "A leak looks like a good method", "The centred mean uses the future, so its error is not real. The same happens with smoothers, seasonal adjustment, scaling, decompositions and the choice of settings when they see the whole sample.", digits=3)
    out.table(pd.DataFrame([("Transformation, λ of Box and Cox", "Estimated again at each date"), ("Seasonal indices, decompositions", "Computed from the past of each date"), ("Scaling of the inputs of a learner", "Mean and spread of the training rows only"), ("Choice of settings", "On the last blocks before the first test date"), ("Future values of predictors", "Forecast, unless they are truly known in advance"), ("Outliers", "Corrected with the past only")], columns=["Step", "How this app does it"]), "How leaks are avoided here")
    out.links(["race", "evtest"], "Next")


def _bars(E, H, n, w, b):
    import plotly.graph_objects as go
    f = go.Figure()
    q = E if len(E) <= 40 else E[np.linspace(0, len(E) - 1, 40).astype(int)]
    lab = [str(b.tl[e - 1]) for e in q]
    a0 = [max(0, e - w) if w else 0 for e in q]
    f.add_bar(y=lab, x=[e - s for e, s in zip(q, a0)], base=a0, orientation="h", marker_color=pl.main()[0], name="Known", hovertemplate="%{x} periods<extra></extra>")
    f.add_bar(y=lab, x=[min(H, n - e) for e in q], base=list(q), orientation="h", marker_color=CAT[1], name="Forecast", hovertemplate="%{x} periods<extra></extra>")
    f.update_layout(barmode="overlay", bargap=.25)
    f.update_yaxes(autorange="reversed", type="category")
    f.update_xaxes(title_text="Period number")
    return pl.finish(f, 130 + 18 * len(q), True, False)


page("design", "Design of the test period", "splitscreen", "Dates, windows, power of the comparison, single split against many, leaks from the future", "Plans the test on past dates so that it can answer the question, and shows what goes wrong otherwise.", "Tashman (2000); Diebold and Mariano (1995); Hewamalage, Ackermann and Bergmeir (2023)", "R: tsCV, fable::stretch_tsibble; Python: sklearn TimeSeriesSplit", "sales", _des_o, _des_c, "Plan the test", ALL)
