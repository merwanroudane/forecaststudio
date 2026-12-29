"""Evaluation of any forecasts, also those made elsewhere: criteria, comparison, stability, rationality, horizons, densities, events, economic value.

Developed by Dr Merwan Roudane (merwanroudane920@gmail.com, https://github.com/merwanroudane).
"""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from scipy import stats
from engine import evalu as ev, evprob as pb, fceval as fe, score as sc
from engine.base import ModelError
from ui import cp, fp, plots as pl
from ui.colors import CAT
from .page import EX, T, page

GREY = "#9AA3B2"


# ==================================================================== data
def _pick(o, x, key="forecasts", bench=False, more=0, dflt=None):
    e = EX.get(getattr(x, "example", None) or "", {})
    vs = list(x.vars)
    c = st.columns([2, 5, 1])
    t = e.get("target")
    y = o.sel(c[0], "y", "What happened", vs, index=vs.index(t) if t in vs else 0)
    r = [v for v in vs if v != y]
    F = o.multi(c[1], "x", "Forecasts, one column for each method", r, [v for v in e.get("x", r[:6]) if v in r] or r[:6])
    h = o.int(c[2], "h", "Periods ahead", 1, 1, 60, "How long before the date the forecasts were made. Overlapping forecasts need standard errors that allow for it.")
    if len(F) < 1 + bench:
        st.warning("Choose at least two forecasts." if bench else "Choose at least one forecast.")
        st.stop()
    return dict(y=y, F=list(F), h=h)


class Set:
    def __init__(self, x, a, extra=()):
        d = x.df[["_t", a["y"]] + a["F"] + list(extra)]
        g = d[[a["y"]] + a["F"] + list(extra)].notna().all(axis=1).to_numpy()
        self.drop = int((~g).sum())
        d = d[g]
        self.n = len(d)
        if self.n < 12:
            raise ModelError("At least 12 dates with the outcome and all forecasts are needed.")
        self.d, self.a = d, a
        self.y = d[a["y"]].to_numpy(float)
        self.F = {k: d[k].to_numpy(float) for k in a["F"]}
        self.E = {k: self.y - f for k, f in self.F.items()}
        self.tm = np.asarray(x.time(d["_t"].to_numpy()))
        self.tl = [x.tlab(k) for k in d["_t"]]
        h = a["h"]
        self.last = np.r_[np.full(h, np.nan), self.y[:-h]]
        self.x = x


def _say(out, s):
    if s.drop:
        out.note(f"{s.drop} dates without the outcome or without one of the forecasts were left out.")


def _pairs(rows, cols, V, title, note=""):
    return pd.DataFrame(V, index=rows, columns=cols).rename_axis("Against").reset_index()


# ==================================================================== criteria
def _o1(o, x):
    a = _pick(o, x)
    c = st.columns([2, 1, 1])
    a["by"] = o.sel(c[0], "by", "Order the methods by", ["RMSE", "MAE", "Median absolute error", "MASE", "Symmetric MAPE, %", "MAPE, %"])
    a["w"] = o.int(c[1], "w", "Window of the moving error", 24, 4, 500)
    return a


def _which(y, r):
    """Which criteria suit the series."""
    z = (y == 0).mean()
    neg = (y < 0).any()
    rows = [("RMSE", "yes", "Largest weight on large errors; the best forecast is the mean"), ("MAE", "yes", "Same weight for each unit; the best forecast is the median"), ("MASE, RMSSE", "yes", "Without a unit: also for averages over several series"),
            ("MAPE", "no" if z or neg or np.abs(y).min() < .1 * np.abs(y).mean() else "yes", "The outcomes come close to zero or are negative: percentages explode" if z or neg or np.abs(y).min() < .1 * np.abs(y).mean() else "Percentages are possible; they favour forecasts that are too low"),
            ("Symmetric MAPE", "no" if neg or z else "with care", "Signs differ or zeros: hard to read" if neg or z else "Not really symmetric"),
            ("Theil U2, relative errors", "yes" if not z else "with care", "Against the last known value: below 1 is better than no change"), ("Right direction", "yes", "When the sign of the change decides")]
    return pd.DataFrame(rows, columns=["Criterion", "Suited to these data", "Why"])


def _c1(out, x, a, cb):
    s = Set(x, a)
    y, h, n = s.y, a["h"], s.n
    out.tab("The data")
    _say(out, s)
    out.fig(lambda: _lines(s), "Outcomes and forecasts")
    out.table(pd.DataFrame([{"Series": k, "Mean": v.mean(), "Std. deviation": v.std(ddof=1), "Lowest": v.min(), "Highest": v.max(), "Correlation with the outcome": np.corrcoef(v, y)[0, 1] if v.std() > 0 else np.nan} for k, v in ({a["y"] + " (outcome)": y} | s.F).items()]), "Description", "A good forecast varies less than the outcome. A forecast that varies more is too nervous.")
    out.table(_which(y, s), "Which criteria suit these data?")
    g = np.isfinite(s.last)
    sa, ss = np.abs(y[g] - s.last[g]).mean(), ((y[g] - s.last[g]) ** 2).mean()
    last = np.where(g, s.last, y.mean())
    C = {k: fe.criteria(y, f, last, sa, ss) for k, f in s.F.items()}
    t = pd.DataFrame(C).T.rename_axis("Method").reset_index().sort_values(a["by"])
    t["Rank"] = np.arange(1, len(t) + 1)
    out.tab("Criteria")
    A = ["Method", "Rank", "RMSE", "MAE", "Median absolute error", "MASE", "RMSSE", "MAPE, %", "Symmetric MAPE, %", "Theil U1", "Theil U2", "Right direction, %"]
    out.table(t[A], "Accuracy", f"{n} dates. The scale of MASE and RMSSE is the forecast of no change over {h} period{'s' * (h > 1)}.")
    w = t.iloc[::-1]
    out.fig(lambda: cp.hbars(list(w["Method"]), w[a["by"]].to_numpy(), a["by"]), a["by"])
    K = ["RMSE", "MAE", "Median absolute error", "MASE", "Theil U2", "Right direction, %"]
    R = np.array([stats.rankdata(t[k] if "Right" not in k else -t[k]) if t[k].notna().all() else np.full(len(t), np.nan) for k in K]).T
    out.fig(lambda: pl.heat(R, K, list(t["Method"]), "Rank", fmt=".0f"), "Rank by criterion", "If the ranks differ, the choice of the criterion decides who wins. Choose it before looking.")
    out.tab("What the errors are made of")
    D = t[["Method", "Mean error", "Mean % error", "Bias share", "Variance share", "Covariance share", "Correlation"]]
    out.table(D, "Parts of the squared error (Theil)", "Bias: always too low or too high. Variance: too calm or too nervous. Covariance: what cannot be repaired by a line. The best is almost all in the last part.")
    out.fig(lambda: _shares(t), "Parts of the squared error")
    q = pd.DataFrame([{"Method": k} | dict(zip(["Lowest", "5%", "25%", "Median", "75%", "95%", "Highest"], np.quantile(e, [0, .05, .25, .5, .75, .95, 1]))) | {"Skewness": stats.skew(e), "Excess kurtosis": stats.kurtosis(e)} for k, e in s.E.items()])
    out.table(q, "Distribution of the errors", "Error = outcome minus forecast. Positive: the forecast was too low.")
    out.fig(lambda: cp.dens(dict(list(s.E.items())[:6]), "Error", vline=0), "Distribution of the errors")
    out.tab("Errors over time")
    out.fig(lambda: cp.groups(s.tm, dict(list(s.E.items())[:6]), "Error", markers=False), "Errors")
    W = min(a["w"], n // 2)
    M = {k: np.sqrt(np.convolve(e ** 2, np.ones(W) / W, "valid")) for k, e in s.E.items()}
    out.fig(lambda: cp.groups(s.tm[W - 1:], M, "RMSE", markers=False), f"RMSE of the last {W} dates")
    out.fig(lambda: pl.heat(np.abs(np.array(list(s.E.values()))), s.tl, list(s.E), "Absolute error", text=False), "Where were the large errors?", "A dark column: a date that nobody saw coming.")
    B = np.argsort(-np.min([np.abs(e) for e in s.E.values()], 0))[:8]
    out.table(pd.DataFrame([{"Date": s.tl[i], "Outcome": y[i]} | {k: e[i] for k, e in s.E.items()} for i in B]), "Dates that were hard for all methods", "Errors of the methods. Look for what happened there.")
    out.tab("Tests on the errors")
    rows = []
    for k, e in s.E.items():
        for nm, tt, p in fe.unbiased(y, s.F[k], h):
            rows.append(T(f"{k}: {nm}", "No bias" if "Mean" in nm else "Intercept 0, slope 1", tt, "t" if "Mean" in nm else "F", p, "Biased" if "Mean" in nm else "Can be improved by a line", "No bias shown" if "Mean" in nm else "Nothing to correct"))
        z = e - e.mean()
        L = h + min(6, n // 5)
        r = np.array([z[j:] @ z[:-j] for j in range(h, L)]) / (z @ z)
        Q = n * (n + 2) * (r ** 2 / (n - np.arange(h, L))).sum()
        rows.append(T(f"{k}: no memory beyond the overlap", f"Autocorrelations {h} to {L - 1} are zero", Q, f"χ²({L - h})", stats.chi2.sf(Q, L - h), "The errors can be forecast", "Clean"))
        if g.sum() > 10:
            p_, tt, p = fe.direction(y[g], s.F[k][g], s.last[g])
            rows.append(T(f"{k}: direction ({100 * p_:.0f}% right)", "No better than chance (Pesaran and Timmermann)", tt, "N(0, 1)", p, "Tells the direction", "Not better than chance"))
    out.tests(rows, "Bias, memory and direction")
    b = t.iloc[0]
    out.head().cards({"Dates": n, "Methods": len(s.F), f"Best by {a['by']}": b["Method"], "RMSE": b["RMSE"], "MAE": b["MAE"], "Against no change (Theil U2)" if np.isfinite(b["Theil U2"]) else "MASE": b["Theil U2"] if np.isfinite(b["Theil U2"]) else b["MASE"]})
    out.good(f"{b['Method']} has the smallest {a['by']}. " + (f"Its errors are {100 * (1 - b['MASE']):.0f}% smaller than those of the forecast of no change." if b["MASE"] < 1 else "It does not beat the forecast of no change.") + " Whether the lead is more than luck is answered by the tests of comparison.")
    out.links(["evtest", "evstab", "evrat", "evvalue"], "Go on with")


def _lines(s, most=8):
    f = go.Figure()
    f.add_scatter(x=s.tm, y=s.y, name=s.a["y"], mode="lines", line=dict(color="#1C2333", width=2.6))
    for j, (k, v) in enumerate(list(s.F.items())[:most]):
        f.add_scatter(x=s.tm, y=v, name=k, mode="lines", line=dict(color=CAT[j % len(CAT)], width=1.5))
    return pl.finish(f, 440, True)


def _shares(t):
    f = go.Figure()
    for k, c in (("Bias share", CAT[1]), ("Variance share", CAT[2 % len(CAT)]), ("Covariance share", "#C9D2E3")):
        f.add_bar(y=t["Method"], x=100 * t[k], name=k.replace(" share", ""), orientation="h", marker_color=c)
    f.update_layout(barmode="stack")
    f.update_xaxes(title_text="% of the mean squared error")
    f.update_yaxes(autorange="reversed")
    return pl.finish(f, 120 + 34 * len(t), True)


page("evown", "Evaluate your own forecasts", "fact_check", "All criteria, parts of the error, hard dates, bias, memory and direction", "Bring a column with what happened and one column for each forecast, from any program or institution, and see how good they are.", "Hyndman and Koehler (2006); Theil (1966); Pesaran and Timmermann (1992); Mincer and Zarnowitz (1969)", "forecast (R): accuracy; scoringutils; sktime", "forecasts", _o1, _c1, "Evaluate")


# ==================================================================== comparison
def _o2(o, x):
    a = _pick(o, x, bench=True)
    c = st.columns([2, 2, 1, 1])
    a["b"] = o.sel(c[0], "b", "Benchmark", a["F"])
    a["loss"] = o.sel(c[1], "loss", "Loss", ev.LOSS)
    a["al"] = o.num(c[2], "al", "Weight of forecasts that are too low", .5, .01, .99, "For the asymmetric losses. .5: both sides equal.", .05)
    a["B"] = o.int(c[3], "B", "Bootstrap samples", 2000, 200, 20000, step=200)
    return a


def _c2(out, x, a, cb):
    s = Set(x, a)
    y, h, n, N = s.y, a["h"], s.n, a["F"]
    if a["loss"] == "pct" and (np.abs(y) < 1e-12).any() or a["loss"] == "qlike" and (min(y.min(), *(f.min() for f in s.F.values())) <= 0):
        raise ModelError("This loss needs outcomes" + (" and forecasts above zero." if a["loss"] == "qlike" else " different from zero."))
    L = {k: ev.loss(y, f, a["loss"], a["al"]) for k, f in s.F.items()}
    m = {k: v.mean() for k, v in L.items()}
    o = sorted(N, key=m.get)
    b = a["b"]
    out.tab("The data")
    _say(out, s)
    out.fig(lambda: _lines(s), "Outcomes and forecasts")
    out.fig(lambda: cp.groups(s.tm, {k: L[k] for k in o[:4]}, ev.LOSS[a["loss"]], markers=False), "Losses of the four best methods")
    rows = []
    for k in N:
        if k == b:
            continue
        d = L[b] - L[k]
        r = np.corrcoef(d[1:], d[:-1])[0, 1] if d.std() > 0 else np.nan
        mid = n // 2
        w = stats.ttest_ind(d[:mid], d[mid:], equal_var=False)
        rows.append(T(f"{b} against {k}: same difference in both halves", f"Stable (autocorrelation {r:.2f})", w[0], "t", w[1], "The ranking may have changed: see the stability page", "Stable enough"))
    out.tests(rows, "Can the loss differences be compared over the whole sample?")
    # pairs
    out.tab("Two by two")
    P = np.full((len(o), len(o)), np.nan)
    S = P.copy()
    for i, u in enumerate(o):
        for j, v in enumerate(o):
            if i != j:
                S[i, j], P[i, j] = sc.dm(L[u], L[v], h)
    out.fig(lambda: pl.heat(np.where(np.isfinite(P), P, np.nan), o, o, "p-value", zmin=0, zmax=.2, fmt=".3f"), "p-values of Diebold and Mariano", "Methods from the best to the worst. Small: the two methods are not equally good. Correction of Harvey, Leybourne and Newbold.")
    out.table(_pairs(o, o, S, ""), "Statistics of Diebold and Mariano", "Negative: the method of the row has the smaller loss.")
    rows = []
    for k in N:
        if k == b:
            continue
        s1, p1 = sc.dm(L[b], L[k], h)
        rows.append(T(f"{k}: Diebold and Mariano", f"As good as {b}", s1, "t", p1, "Better" if s1 > 0 else "Worse", "No clear difference"))
        if a["loss"] == "sq":
            q = fe.clarkwest(y, s.F[b], s.F[k], h)
            rows.append(T(f"{k}: Clark and West", f"{b} is nested in it and as good", q[0], "N(0, 1), one-sided", q[1], "The larger model adds something", "Adds nothing visible"))
        q = fe.giacomini(L[b] - L[k], h)
        rows.append(T(f"{k}: Giacomini and White", "Equal accuracy, also given the last difference", q[0], "χ²(2)", q[1], "The better one can be told in advance", "Cannot be told in advance"))
        q = fe.encompass(s.E[b], s.E[k], h)
        rows.append(T(f"{b} contains {k} (Harvey, Leybourne and Newbold)", "Nothing to gain from a combination", q[0], "t, one-sided", q[1], f"{k} adds information", f"{k} adds nothing"))
        q = fe.encompass(s.E[k], s.E[b], h)
        rows.append(T(f"{k} contains {b}", "Nothing to gain from a combination", q[0], "t, one-sided", q[1], f"{b} adds information", f"{b} adds nothing"))
    out.tests(rows, f"Every method against {b}", "Clark and West: only when the benchmark is a special case of the other model.")
    cb(.3)
    # all together
    out.tab("All together")
    R = [k for k in N if k != b]
    q = ev.spa(L[b], np.column_stack([L[k] for k in R]), a["B"])
    rows = [T("Reality check (White)", f"No method is better than {b}", q["rcs"], "Bootstrap", q["rc"], "At least one is better", "None is clearly better")]
    for k, v in q["p"].items():
        rows.append(T(f"Superior predictive ability (Hansen), {k} p-value", f"No method is better than {b}", q["T"], "Bootstrap", v, "At least one is better", "None is clearly better"))
    out.tests(rows, "Is anyone better than the benchmark, after looking at all?", f"Stationary bootstrap, mean block {q['b']:.1f} dates, {a['B']} samples. The consistent p-value is the one to report.")
    out.table(pd.DataFrame([{"Method": k, "Mean loss": m[k], f"Against {b}, %": 100 * (m[k] / m[b] - 1), "Statistic": q["t"][j], "p-value alone": q["single"][j], "In the set of better methods": "yes" if j in q["better"] else "no"} for j, k in enumerate(R)]).sort_values("Mean loss"), "Stepwise test of Romano and Wolf", "The set holds methods that are better than the benchmark, with a 5% risk of one wrong name in the whole set.")
    cb(.6)
    if len(N) > 1:
        pm = fe.mcs(np.column_stack([L[k] for k in o]), min(a["B"], 3000), max(2, int(round(q["b"]))))
        t = pd.DataFrame({"Method": o, "Mean loss": [m[k] for k in o], "p-value": pm, "In the 90% set": ["yes" if v >= .1 else "no" for v in pm], "In the 75% set": ["yes" if v >= .25 else "no" for v in pm]})
        out.table(t, "Model confidence set (Hansen, Lunde and Nason)", "The set contains the best method with the given probability. Few dates: a large set.")
        out.fig(lambda: cp.hbars(o[::-1], pm[::-1], "p-value in the model confidence set", colors=[pl.main()[0] if v >= .1 else "#C9D2E3" for v in pm[::-1]], ref=.1), "Model confidence set", "Dark: inside the 90% set.")
        inset = [k for k, v in zip(o, pm) if v >= .1]
    if len(N) >= 3:
        rk = np.array([stats.rankdata(r_) for r_ in np.column_stack([L[k] for k in o])])
        k_ = len(o)
        f_ = stats.friedmanchisquare(*rk.T)
        cd = stats.studentized_range.ppf(.95, k_, np.inf) / np.sqrt(2) * np.sqrt(k_ * (k_ + 1) / (6 * n))
        mr = rk.mean(0)
        i = np.argsort(mr)
        out.fig(lambda: cp.forest([o[j] for j in i][::-1], mr[i][::-1], (mr[i] - cd / 2)[::-1], (mr[i] + cd / 2)[::-1], "Mean rank over the dates", ref=None), "Mean ranks with the interval of Nemenyi", f"Methods whose intervals overlap do not differ clearly. Friedman test: {f_[0]:.2f}, p-value {f_[1]:.4f}.")
    # does the loss function matter?
    out.tab("Does the loss matter?")
    th = np.linspace(min(y.min(), *(f.min() for f in s.F.values())), max(y.max(), *(f.max() for f in s.F.values())), 160)
    top = [b] + [k for k in o if k != b][:4]
    M = {k: ev.murphy(y, s.F[k], th) for k in top}
    out.fig(lambda: cp.groups(th, {k: M[k].mean(0) for k in top}, "Mean elementary score", "Threshold", markers=False), "Murphy diagram", "A method below another at every threshold is better for every loss whose best forecast is the mean.")
    z = [k for k in top if k != b][0]
    D = M[b] - M[z]
    sd = np.array([np.sqrt(max(fe._lrv(D[:, j], h), 0) / n) for j in range(len(th))])
    out.fig(lambda: cp.curve(th, D.mean(0), D.mean(0) - 1.96 * sd, D.mean(0) + 1.96 * sd, "Threshold", f"{b} minus {z}", zero=True, name="Difference"), f"Difference of the scores: {b} minus {z}", "Above zero: the second is better. With 95% bands at each threshold.")
    al = np.linspace(.05, .95, 37)
    Q = {k: np.array([ev.loss(y, s.F[k], "lin", v).mean() for v in al]) for k in top}
    out.fig(lambda: cp.groups(al, Q, "Mean loss", "Weight of forecasts that are too low", markers=False), "Mean loss by asymmetry", "Left: too high is worse. Right: too low is worse.")
    rows = []
    for k_, nm in ev.LOSS.items():
        if k_ == "qlike" and min(y.min(), *(f.min() for f in s.F.values())) <= 0 or k_ == "pct" and (np.abs(y) < 1e-9).any():
            continue
        v = {k: ev.loss(y, f, k_, .7 if k_ in ("lin", "quad", "linex") else .5).mean() for k, f in s.F.items()}
        w = sorted(v, key=v.get)
        rows.append({"Loss": nm + (", too low weighs .7" if k_ in ("lin", "quad", "linex") else ""), "Best": w[0], "Second": w[1], "Third": w[2] if len(w) > 2 else "–", f"Rank of {b}": w.index(b) + 1})
    out.table(pd.DataFrame(rows), "Who wins under which loss?")
    # combination
    out.tab("Information in each forecast")
    X = np.column_stack([np.ones(n)] + [s.F[k] for k in o])
    if n > 3 * X.shape[1]:
        be, V, e, r2 = ev.reg(y, X, max(h - 1, int(n ** .25)))
        se = np.sqrt(np.maximum(np.diag(V), 0))
        nm = ["Constant"] + o
        out.table(pd.DataFrame({"Term": nm, "Weight": be, "Standard error, HAC": se, "t": be / se, "p-value": 2 * stats.t.sf(np.abs(be / se), n - len(nm))}), "Outcome on all forecasts (Fair and Shiller)", f"R² {r2:.3f}. A weight different from zero: the forecast knows something that the others do not.")
        out.fig(lambda: cp.forest(o[::-1], be[1:][::-1], (be - 1.96 * se)[1:][::-1], (be + 1.96 * se)[1:][::-1], "Weight, 95% interval"), "Weights when all forecasts are used together")
    C = np.corrcoef([s.E[k] for k in o]) if len(o) > 1 else None
    out.fig(lambda: pl.heat(C, o, o, "Correlation of the errors", zmin=0, zmax=1), "Do the methods make the same errors?", "Low correlation: a combination pays.")
    out.head().cards({"Dates": n, "Smallest loss": o[0], f"Against {b}, %": 100 * (m[o[0]] / m[b] - 1), "p-value, superior predictive ability": q["p"]["consistent"], "Methods in the 90% set": len(inset)})
    out.good((f"At least one method beats {b} (p = {q['p']['consistent']:.3f})." if q["p"]["consistent"] < .05 else f"No method beats {b} beyond doubt (p = {q['p']['consistent']:.3f}).") + f" The data cannot separate these methods from the best one: {', '.join(inset)}.")
    out.links(["evstab", "comb", "evvalue"], "Go on with")


page("evtest", "Compare forecasts: all tests", "compare", "Diebold-Mariano, Clark-West, Giacomini-White, encompassing, reality check, SPA, Romano-Wolf, confidence set, Murphy", "Answers whether one method is really better than another, or than all others, under many losses.", "Diebold and Mariano (1995); Harvey, Leybourne and Newbold (1997, 1998); White (2000); Hansen (2005); Romano and Wolf (2005); Clark and West (2007); Giacomini and White (2006); Hansen, Lunde and Nason (2011); Ehm, Gneiting, Jordan and Krüger (2016)", "MCS, multDM, murphydiagram, forecast (R); arch.bootstrap; Stata dmariano", "forecasts", _o2, _c2, "Compare")


# ==================================================================== stability
def _o3(o, x):
    a = _pick(o, x, bench=True)
    c = st.columns([2, 2, 1, 1])
    a["b"] = o.sel(c[0], "b", "Benchmark", a["F"])
    a["loss"] = o.sel(c[1], "loss", "Loss", ev.LOSS)
    a["al"] = o.num(c[2], "al", "Weight of forecasts that are too low", .5, .01, .99, None, .05)
    a["mu"] = o.num(c[3], "mu", "Window, share of the dates", .3, .1, .9, None, .05)
    return a


def _c3(out, x, a, cb):
    s = Set(x, a)
    y, n, N, b = s.y, s.n, a["F"], a["b"]
    if n < 30:
        raise ModelError("At least 30 dates are needed to see changes over time.")
    L = {k: ev.loss(y, f, a["loss"], a["al"]) for k, f in s.F.items()}
    if not all(np.isfinite(v).all() for v in L.values()):
        raise ModelError("This loss is not defined for all dates.")
    W = max(8, int(round(a["mu"] * n)))
    R = [k for k in N if k != b]
    out.tab("The data")
    _say(out, s)
    out.fig(lambda: _lines(s), "Outcomes and forecasts")
    out.tab("Moving comparison")
    F, rows, on = {}, [], []
    for i, k in enumerate(R):
        d = L[b] - L[k]
        f, c, p = ev.fluct(d, W)
        F[k] = f
        j = int(np.nanargmax(np.abs(f)))
        rows.append([f"{b} against {k}", "Equal accuracy at every date", float(np.abs(f[j])), f"Limit at 5%: {c:.2f}", p, (f"{k} better around " if f[j] > 0 else f"{b} better around ") + s.tl[j + W // 2] if p < .05 else "No date with a clear difference"])
        q = ev.once(d)
        on.append((k, q))
        cb(.5 * (i + 1) / len(R))
    out.table(pd.DataFrame(rows, columns=["Comparison", "Null hypothesis", "Largest statistic", "Distribution", "p-value", "Reading"]), "Fluctuation test of Giacomini and Rossi", f"Windows of {W} dates. Limits simulated for this number of dates.")
    up = {"Limit, 5%": np.full(n - W + 1, c), "−Limit": np.full(n - W + 1, -c)}
    out.fig(lambda: cp.groups(s.tm[W - 1:], F | up, "Statistic", "End of the window", markers=False, colors={"Limit, 5%": GREY, "−Limit": GREY}, dash={"Limit, 5%": "dash", "−Limit": "dash"}), "Moving difference against the benchmark", f"Above zero: better than {b}.")
    M = {k: np.convolve(v, np.ones(W) / W, "valid") for k, v in L.items()}
    out.fig(lambda: cp.groups(s.tm[W - 1:], M, "Mean loss in the window", markers=False), "Mean loss in moving windows")
    K = np.array([M[k] for k in N])
    rk = stats.rankdata(K, axis=0)
    out.fig(lambda: pl.heat(rk, s.tl[W - 1:], N, "Rank", text=False), "Rank in each window")
    out.tab("One change")
    rows = []
    for k, q in on:
        rows += [T(f"{k}: one change of the better method", "Equal accuracy, no change", q["stat"], "Simulated", q["p"], f"Change after {s.tl[q['at'] - 1]}: mean difference {q['before']:.3g} before, {q['after']:.3g} after" if q["lm2"] > stats.chi2.ppf(.95, 1) else "One is better all the time", "Neither better nor changing"),
                 T(f"{k}: part 1, better on average", "Equal on average", q["lm1"], "χ²(1)", q["p1"])]
    out.tests(rows, "One-time reversal test of Giacomini and Rossi", "Part 1 asks who is better on average, the joint test also whether the order changed once.")
    g = [(k, {"Statistic": (q["path"][0].astype(float), q["path"][1]), "Limit, 5%": (q["path"][0].astype(float), np.full(len(q["path"][0]), q["limit"]))}, None) for k, q in on[:6]]
    out.fig(lambda: cp.small(g, "Date of the change (number)", "", nc=2, zero=False), "Statistic by date of the change")
    out.tab("Accumulated gains")
    Z = {k: np.cumsum(L[b] - L[k]) for k in R}
    out.fig(lambda: cp.groups(s.tm, Z, "Sum of the loss differences", markers=False), f"Accumulated gains over {b}", "Rising: the method gains. A jump: the advantage comes from a few dates.")
    rows, C = [], {}
    for k in R:
        p_, lim, st_, p, j = ev.cusum(L[b] - L[k])
        C[k] = p_[1:]
        rows.append(T(f"{k}: CUSUM of the difference", "The mean difference is constant", st_, "Simulated", p, f"Changed, most clearly at {s.tl[max(j - 1, 0)]}", "No change shown"))
    out.tests(rows, "Is the gain constant?")
    out.fig(lambda: cp.groups(s.tm, C | {"Limit, 5%": np.full(n, lim), "−Limit": np.full(n, -lim)}, "CUSUM", markers=False, colors={"Limit, 5%": GREY, "−Limit": GREY}, dash={"Limit, 5%": "dash", "−Limit": "dash"}), "CUSUM of the loss differences")
    rows = []
    for k in R:
        d = L[b] - L[k]
        i = np.argsort(-np.abs(d))[:max(1, n // 20)]
        rows.append({"Method": k, "Mean gain": d.mean(), "Without the 5% most influential dates": np.delete(d, i).mean(), "Dates with a gain, %": 100 * (d > 0).mean(), "Most influential date": s.tl[i[0]], "Its share of the sum, %": 100 * d[i[0]] / d.sum() if d.sum() else np.nan})
    out.table(pd.DataFrame(rows), "Do a few dates decide?", "If the sign changes without the influential dates, the ranking rests on them.")
    # states
    out.tab("In which times?")
    v = pd.Series(y).rolling(max(6, n // 12), min_periods=3).std().bfill().to_numpy()
    G = {"Low outcomes": y <= np.quantile(y, .25), "Middle": (y > np.quantile(y, .25)) & (y < np.quantile(y, .75)), "High outcomes": y >= np.quantile(y, .75), "Calm times": v <= np.median(v), "Stormy times": v > np.median(v), "First half": np.arange(n) < n // 2, "Second half": np.arange(n) >= n // 2}
    t = pd.DataFrame([{"Method": k} | {g_: L[k][i].mean() for g_, i in G.items()} for k in N])
    out.table(t, "Mean loss in different times", "Choose groups in advance: grouping by outcomes can favour extreme forecasters (the forecaster's dilemma).")
    Z2 = np.array([[L[k][i].mean() / L[b][i].mean() for i in G.values()] for k in N])
    out.fig(lambda: pl.heat(Z2, list(G), N, "Loss relative to the benchmark", mid=1, fmt=".2f"), f"Loss relative to {b}", "Below 1: better.")
    ch = [k for k, q in on if q["p"] < .05 and q["lm2"] > stats.chi2.ppf(.95, 1)]
    fl = [k for k in R if ev.fluct(L[b] - L[k], W)[2] < .05]
    out.head().cards({"Dates": n, "Window": W, "Methods with a clear difference in some window": len(fl), "Methods whose order changed once": len(ch)})
    (out.note if ch else out.good)(f"The order against {b} changed for: {', '.join(ch)}. One number for the whole period hides this." if ch else f"No clear single change of the order against {b}.")


page("evstab", "Is the ranking stable?", "ssid_chart", "Fluctuation test, one-time reversal, CUSUM, influential dates, calm and stormy times", "A method that is best on average may have been best only once. These tests follow the comparison through time.", "Giacomini and Rossi (2010); Welch and Goyal (2008); Lerch, Thorarinsdottir, Ravazzolo and Gneiting (2017)", "Stata giacross; murphydiagram, fluctuation (R)", "forecasts", _o3, _c3, "Follow the ranking")


# ==================================================================== rationality
def _o4(o, x):
    a = _pick(o, x)
    r = [v for v in x.vars if v not in a["F"] + [a["y"]]]
    c = st.columns([4, 1, 1])
    a["Z"] = o.multi(c[0], "z", "Known when the forecast was made (optional)", r, [])
    a["L"] = o.int(c[1], "L", "Lag of these columns", 1, 0, 60, "0: the columns are already dated so that they were known.")
    a["w"] = o.num(c[2], "w", "Window, share of the dates", .4, .15, .9, None, .05)
    return a


def _c4(out, x, a, cb):
    s = Set(x, a, a["Z"])
    y, h, n = s.y, a["h"], s.n
    lag = max(h - 1, int(n ** .25))
    known = {f"{a['y']}, last known value": s.last, "Its last known change": np.r_[np.full(h + 1, np.nan), np.diff(y)[:n - h - 1]]}
    for z in a["Z"]:
        v = s.d[z].to_numpy(float)
        known[z] = np.r_[np.full(a["L"], np.nan), v[:n - a["L"]]] if a["L"] else v
    out.tab("Bias and slope")
    _say(out, s)
    rows, mz, corr = [], [], {}
    for k, f in s.F.items():
        e = s.E[k]
        b0, V0, *_ = ev.reg(e, np.ones((n, 1)), lag)
        t = b0[0] / np.sqrt(V0[0, 0])
        rows.append(T(f"{k}: no bias", "Mean error is zero", t, "t, HAC", 2 * stats.t.sf(abs(t), n - 1), "Too low on average" if t > 0 else "Too high on average", "No bias shown"))
        if f.std() < 1e-12:
            continue
        b, V, u, r2 = ev.reg(y, np.column_stack([np.ones(n), f]), lag)
        w, p = ev.wald(b, V, np.eye(2), np.array([0, 1.]), n - 2)
        rows.append(T(f"{k}: Mincer and Zarnowitz", "Intercept 0 and slope 1", w, f"F(2, {n - 2}), HAC", p, "Not rational: use the corrected forecast", "Rational"))
        se = np.sqrt(np.diag(V))
        mz.append({"Forecast": k, "Intercept": b[0], "s.e.": se[0], "Slope": b[1], "s.e. of the slope": se[1], "R²": r2, "RMSE": np.sqrt((e ** 2).mean()), "RMSE after correction": np.sqrt((u ** 2).mean())})
        corr[k] = (b, se)
    out.tests(rows, "Unbiased and rational?")
    rat = [r for r in rows if ": Mincer" in r[0]]
    if mz:
        out.table(pd.DataFrame(mz), "Outcome = intercept + slope × forecast", "Slope below 1: the forecast moves too much. Above 1: too cautious.")
        t = pd.DataFrame(mz).iloc[::-1]
        out.fig(lambda: cp.forest(list(t["Forecast"]), t["Slope"].to_numpy(), (t["Slope"] - 1.96 * t["s.e. of the slope"]).to_numpy(), (t["Slope"] + 1.96 * t["s.e. of the slope"]).to_numpy(), "Slope, 95% interval", ref=1), "Slopes", "Vertical line: rational.")
    k0 = a["F"][0]
    cb(.3)
    out.tab("Calibration curves")
    it, dc = [], []
    for k in list(s.F)[:6]:
        f = s.F[k]
        q = ev.corp(f, y)
        dc.append({"Forecast": k, "Mean squared error": q["score"], "Miscalibration": q["mcb"], "Discrimination": q["dsc"], "Uncertainty": q["unc"], "Skill, %": 100 * (1 - q["score"] / q["unc"])})
        o = np.argsort(f)
        it.append((k, {"Outcome expected at this forecast": (f[o], q["fit"][o]), "Perfect": (f[o], f[o])}, None))
    out.fig(lambda: cp.small(it, "Forecast", "Outcome", nc=3 if len(it) > 2 else 2, zero=False), "Mean outcome at each level of the forecast", "Isotonic regression. Close to the line of 45 degrees: take the forecast at its word.")
    out.table(pd.DataFrame(dc), "Error = miscalibration − discrimination + uncertainty", "Miscalibration can be repaired by a correction. Discrimination is what the forecast knows.")
    out.tab("Is known information used?")
    rows, H = [], np.full((len(known), len(s.F)), np.nan)
    for j, (k, e) in enumerate(s.E.items()):
        for i, (nm, z) in enumerate(known.items()):
            g = np.isfinite(z)
            if g.sum() < 12 or np.std(z[g]) == 0:
                continue
            b, V, u, r2 = ev.reg(e[g], np.column_stack([np.ones(g.sum()), z[g]]), lag)
            t = b[1] / np.sqrt(V[1, 1])
            H[i, j] = np.sign(t) * np.sqrt(max(r2, 0))
            rows.append(T(f"{k}: {nm}", "The error does not depend on it", t, "t, HAC", 2 * stats.t.sf(abs(t), g.sum() - 2), "Information was not used well", "Used"))
        g = np.arange(n) >= h
        r = np.corrcoef(e[h:], e[:-h])[0, 1]
        b, V, *_ = ev.reg(e[h:], np.column_stack([np.ones(n - h), e[:-h]]), lag)
        t = b[1] / np.sqrt(V[1, 1])
        rows.append(T(f"{k}: its last known error", "Errors do not repeat", t, "t, HAC", 2 * stats.t.sf(abs(t), n - h - 2), "The last error helps: correct the next forecast", "Used"))
    out.tests(rows, "Efficiency", "A rational forecast leaves errors that nothing known in advance can explain.")
    out.fig(lambda: pl.heat(H, list(s.F), list(known), "Correlation with the error", mid=0), "What explains the errors?")
    cb(.6)
    out.tab("Which loss did the forecaster have?")
    rows, fo = [], []
    l_ = s.last
    g = np.isfinite(l_)
    for k, e in s.E.items():
        Z = np.column_stack([np.ones(g.sum()), l_[g]])
        for p, nm in ((1, "Lin-lin"), (2, "Quad-quad")):
            q = ev.ekt(e[g], Z, p)
            rows.append({"Forecast": k, "Loss": nm, "Weight of forecasts that are too low": q["alpha"], "Standard error": q["se"], "p-value, symmetric": q["psym"], "p-value, rational under symmetry": float(stats.chi2.sf(q["jsym"], 2)), "p-value, rational under this loss": q["pJ"]})
            if p == 2:
                fo.append((k, q["alpha"], q["se"]))
    out.table(pd.DataFrame(rows), "Loss that explains the forecasts (Elliott, Komunjer and Timmermann)", "0.5: both sides weigh the same. Above 0.5: a forecast that is too low hurts more, so it stays high on purpose. Below 0.5: the other way round. If the last p-value is large while the one before is small, the forecasts are rational for a forecaster with this asymmetric loss.")
    out.fig(lambda: cp.forest([q[0] for q in fo][::-1], np.array([q[1] for q in fo])[::-1], np.array([q[1] - 1.96 * q[2] for q in fo])[::-1], np.array([q[1] + 1.96 * q[2] for q in fo])[::-1], "Weight of forecasts that are too low", ref=.5), "Asymmetry of the loss, quad-quad")
    out.tab("Over time")
    W = max(12, int(round(a["w"] * n)))
    P = {}
    for k, f in list(s.F.items())[:6]:
        if f.std() < 1e-12:
            continue
        P[k] = (np.array([ev.reg(y[i - W:i], np.column_stack([np.ones(W), f[i - W:i]]))[0] for i in range(W, n + 1)]))
    out.fig(lambda: cp.groups(s.tm[W - 1:], {k: v[:, 1] for k, v in P.items()}, "Slope", markers=False), f"Slope in windows of {W} dates", "Close to 1 all the time: the forecast can be trusted in the same way in all periods.")
    mb = {k: np.convolve(e, np.ones(W) / W, "valid") for k, e in list(s.E.items())[:6]}
    out.fig(lambda: cp.groups(s.tm[W - 1:], mb, "Mean error", markers=False), f"Bias in windows of {W} dates")
    # correction in real time
    out.tab("Corrected forecasts")
    R, S = [], {}
    st0 = max(20, n // 3)
    for k, f in s.F.items():
        c1, c2, c3 = np.full(n, np.nan), np.full(n, np.nan), np.full(n, np.nan)
        for t in range(st0, n):
            u = t - h + 1
            c1[t] = f[t] + s.E[k][:u].mean()
            b = np.linalg.lstsq(np.column_stack([np.ones(u), f[:u]]), y[:u], rcond=None)[0]
            c2[t] = b @ [1, f[t]]
            c3[t] = f[t] + .5 * s.E[k][t - h]
        g = np.arange(st0, n)
        rm = lambda v: np.sqrt(np.mean((y[g] - v[g]) ** 2))
        w = {"As it is": f, "Mean error added": c1, "Intercept and slope": c2, "Half of the last error added": c3}
        q = {m_: rm(v) for m_, v in w.items()}
        R.append({"Forecast": k} | q | {"Best": min(q, key=q.get)})
        S[k] = w
    out.table(pd.DataFrame(R), "RMSE after correction, learned only from the past", f"The last {n - st0} dates.")
    k = max(R, key=lambda r: r["As it is"] / min(v for m_, v in r.items() if m_ not in ("Forecast", "Best")))["Forecast"]
    g = slice(st0, None)
    out.fig(lambda: cp.groups(s.tm[g], {"Outcome": y[g]} | {m_: v[g] for m_, v in list(S[k].items())[:3]}, "Value", markers=False), f"Corrections of {k}")
    bad = [r[0].split(": Mincer")[0] for r in rat if r[4] < .05]
    out.head().cards({"Dates": n, "Forecasts": len(s.F), "Not rational at 5%": len(bad), "Most to gain from a correction": k})
    (out.note if bad else out.good)(("Not rational by the Mincer and Zarnowitz test: " + ", ".join(bad) + ". See whether a correction lowers the error in real time.") if bad else "No forecast is rejected by the Mincer and Zarnowitz test.")


page("evrat", "Are the forecasts rational?", "psychology", "Bias, Mincer-Zarnowitz, efficiency, calibration curves, asymmetric loss, corrections", "Tests whether a forecast uses what was known, finds the loss that would explain it, and corrects it in real time.", "Mincer and Zarnowitz (1969); Holden and Peel (1990); Elliott, Komunjer and Timmermann (2005); Dimitriadis, Gneiting and Jordan (2021); Rossi and Sekhposyan (2016)", "reliabilitydiag (R); Stata", "forecasts", _o4, _c4, "Test")


# ==================================================================== horizons of one date
def _o5(o, x):
    e = EX.get("horizons", {}) if getattr(x, "example", None) == "horizons" else {}
    vs = list(x.vars)
    c = st.columns([1, 4, 1])
    y = o.sel(c[0], "y", "What happened", vs, index=vs.index(e["target"]) if e.get("target") in vs else 0)
    r = [v for v in vs if v != y]
    F = o.multi(c[1], "x", "Forecasts of the same date, the last one made first", r, [v for v in e.get("x", r[:8]) if v in r] or r[:8])
    B = o.int(c[2], "B", "Bootstrap samples", 1000, 200, 10000, step=200)
    if len(F) < 2:
        st.warning("Choose at least two columns, from the shortest to the longest horizon.")
        st.stop()
    return dict(y=y, F=list(F), h=1, B=B)


def _c5(out, x, a, cb):
    s = Set(x, a)
    y, n, N = s.y, s.n, a["F"]
    F = np.column_stack([s.F[k] for k in N])
    K = len(N)
    E, o = ev.horizons(y, F, a["B"])
    hz = np.arange(1, K + 1)
    out.tab("The data")
    _say(out, s)
    out.fig(lambda: _lines(s, 4), "Outcomes and forecasts of the shortest horizons")
    i = np.arange(max(0, n - 24), n)
    out.fig(lambda: pl.heat(np.column_stack([F[i][:, ::-1], y[i]]).T, [s.tl[j] for j in i], N[::-1] + ["Outcome"], "Value", text=False), "How the forecasts of each date came closer to the outcome")
    out.tab("Error by horizon")
    v0 = y.var()
    m0 = np.array([np.nan if t < 10 else y[:t].mean() for t in range(n)])
    rows = []
    for j in range(K):
        e = E[:, j]
        L = max(j, int(n ** .25))
        b, V, *_ = ev.reg(e, np.ones((n, 1)), L)
        rows.append({"Horizon": j + 1, "Column": N[j], "Mean error": e.mean(), "p-value, no bias": 2 * stats.t.sf(abs(b[0] / np.sqrt(V[0, 0])), n - 1), "RMSE": np.sqrt((e ** 2).mean()), "MAE": np.abs(e).mean(), "Error variance / variance of the outcome": (e ** 2).mean() / v0, "Std. deviation of the forecast": F[:, j].std(), "Correlation with the outcome": np.corrcoef(F[:, j], y)[0, 1]})
    t = pd.DataFrame(rows)
    out.table(t, "Accuracy by horizon")
    out.fig(lambda: cp.curve(hz.astype(float), t["RMSE"].to_numpy(), None, None, "Horizon", "RMSE", markers=True, hline=float(np.sqrt(v0)), name="RMSE"), "RMSE by horizon", "Horizontal line: standard deviation of the outcome. Beyond it the forecast knows less than the mean.")
    cont = 1 - t["Error variance / variance of the outcome"].to_numpy()
    out.fig(lambda: cp.curve(hz.astype(float), cont, None, None, "Horizon", "Content", zero=True, markers=True, name="Content"), "Forecast content", "1: perfect, 0: no better than the mean (Galbraith).")
    rows = []
    for j in range(K):
        d1, d2 = E[:, j] ** 2, (y - y.mean()) ** 2
        q = sc.dm(d2, d1, j + 1)
        rows.append(T(f"Horizon {j + 1} ({N[j]})", "No better than the mean", q[0], "t, one-sided", stats.t.sf(q[0], n - 1), "Still informative", "No information shown"))
    out.tests(rows, "Up to which horizon do the forecasts tell something?", "The mean of all outcomes is a rival that knew the whole sample, so the test is strict.")
    last = max([j + 1 for j, r in enumerate(rows) if r[4] < .05], default=0)
    out.tab("Do the horizons fit together?")
    out.tests([T(k, h0, tt, "Bootstrap", p, "Violated: the longer forecast knows more than the shorter one", "No violation") for k, (h0, tt, p) in o.items()], "Bounds of Patton and Timmermann", "For optimal forecasts errors grow, and forecasts become calmer, with the horizon. No outcome is needed for the second and third line.")
    out.fig(lambda: cp.groups(hz.astype(float), {"Mean squared error": (E ** 2).mean(0), "Variance of the forecasts": F.var(0), "Sum": (E ** 2).mean(0) + F.var(0), "Variance of the outcome": np.full(K, v0)}, "", "Horizon"), "Error and variance by horizon", "For optimal forecasts the sum equals the variance of the outcome at every horizon.")
    cb(.5)
    out.tab("Revisions")
    R = F[:, :-1] - F[:, 1:]
    nm = [f"{N[j + 1]} → {N[j]}" for j in range(K - 1)]
    rows, te = [], []
    for j in range(K - 1):
        r = R[:, j]
        rows.append({"Revision": nm[j], "Mean": r.mean(), "Std. deviation": r.std(ddof=1), "Mean absolute revision": np.abs(r).mean(), "Error before": np.sqrt((E[:, j + 1] ** 2).mean()), "Error after": np.sqrt((E[:, j] ** 2).mean()), "Moved towards the outcome, %": 100 * np.mean(np.abs(E[:, j]) < np.abs(E[:, j + 1]))})
        if j + 1 < K - 1:
            b, V, *_ = ev.reg(r, np.column_stack([np.ones(n), R[:, j + 1]]), int(n ** .25))
            tt = b[1] / np.sqrt(V[1, 1])
            te.append(T(f"Revision {nm[j]} on the one before", "Revisions cannot be foreseen (Nordhaus)", tt, "t, HAC", 2 * stats.t.sf(abs(tt), n - 2), "Too slow: revisions go on in the same direction" if tt > 0 else "Too nervous: revisions are taken back", "Efficient"))
        b, V, *_ = ev.reg(E[:, j], np.column_stack([np.ones(n), r]), max(j, int(n ** .25)))
        tt = b[1] / np.sqrt(V[1, 1])
        te.append(T(f"Error of {N[j]} on its revision", "The error does not depend on the revision (Coibion and Gorodnichenko)", tt, "t, HAC", 2 * stats.t.sf(abs(tt), n - 2), f"Information enters too slowly (rigidity {b[1] / (1 + b[1]):.2f})" if tt > 0 else "The forecast overreacts", "No rigidity shown"))
    out.table(pd.DataFrame(rows), "Revisions")
    out.tests(te, "Are the revisions news?")
    if K > 2:
        C = np.corrcoef(R.T)
        out.fig(lambda: pl.heat(C, nm, nm, "Correlation", zmin=-1, zmax=1), "Correlation of the revisions", "Efficient revisions are not correlated.")
    X = np.column_stack([np.ones(n), F[:, -1]] + [R[:, j] for j in range(K - 1)])
    if n > 3 * X.shape[1]:
        b, V, e, r2 = ev.reg(y, X, int(n ** .25))
        w, p = ev.wald(b, V, np.eye(len(b)), np.r_[0, np.ones(len(b) - 1)], n - len(b))
        out.tests([T("Optimal revisions (Patton and Timmermann)", "Intercept 0, all weights 1", w, f"F({len(b)}, {n - len(b)}), HAC", p, "The forecasts or revisions are not optimal", "Optimal")], "Outcome on the first forecast and all revisions")
        se = np.sqrt(np.maximum(np.diag(V), 0))
        lb = [N[-1]] + nm
        out.fig(lambda: cp.forest(lb[::-1], b[1:][::-1], (b - 1.96 * se)[1:][::-1], (b + 1.96 * se)[1:][::-1], "Weight, 95% interval", ref=1), "Weights of the first forecast and of the revisions", "1: taken at its word. Below 1: the revision was too large.")
    bad = [k for k, (_, _, p) in o.items() if p < .05]
    slow = [r[0] for r in te if r[4] < .05]
    out.head().cards({"Dates": n, "Horizons": K, "RMSE, shortest": t["RMSE"].iloc[0], "RMSE, longest": t["RMSE"].iloc[-1], "Informative up to horizon": last if last else "none", "Tests of the revisions that reject": f"{len(slow)} of {len(te)}"})
    out.good((f"The forecasts say more than the mean up to horizon {last}. " if last else "At no horizon do the forecasts beat the mean beyond doubt. ") + ("The errors grow with the horizon as they should." if not bad else "Violated bounds: " + ", ".join(k.lower() for k in bad) + "."))


page("evhor", "Forecasts of one date at several horizons", "stacked_line_chart", "Error and content by horizon, monotone bounds, revisions, information rigidity", "For institutions and surveys that forecast the same date again and again: how far ahead do they see, and do they use news well?", "Nordhaus (1987); Patton and Timmermann (2012); Coibion and Gorodnichenko (2015); Galbraith (2003)", "", "horizons", _o5, _c5, "Analyse the horizons")


# ==================================================================== densities
FORM = {"norm": "Mean and standard deviation, normal", "t": "Mean and standard deviation, Student t", "past": "Point forecasts with their past errors", "quant": "Quantiles, one column for each"}
TG = np.arange(.005, 1, .005)


def _o6(o, x):
    e = EX.get("forecasts", {}) if getattr(x, "example", None) == "forecasts" else {}
    vs = list(x.vars)
    c = st.columns([2, 3, 1])
    y = o.sel(c[0], "y", "What happened", vs, index=vs.index(e["target"]) if e.get("target") in vs else 0)
    r = [v for v in vs if v != y]
    a = dict(y=y, form=o.sel(c[1], "form", "The distributions are given by", FORM))
    a["h"] = o.int(c[2], "h", "Periods ahead", 1, 1, 60)
    if a["form"] in ("norm", "t"):
        c = st.columns([3, 3, 1])
        a["F"] = o.multi(c[0], "m", "Means", r, [v for v in (["ar_model", "factor_model", "network"] if e else r[:1]) if v in r])
        a["S"] = o.multi(c[1], "s", "Standard deviations, in the same order", r, [v for v in (["sd_ar", "sd_factor", "sd_network"] if e else r[1:2]) if v in r])
        a["df"] = o.num(c[2], "df", "Degrees of freedom", 5., 2.1, 200., "Student t only.", .5) if a["form"] == "t" else 0
        if not a["F"] or len(a["F"]) != len(a["S"]):
            st.warning("Choose one standard deviation for each mean.")
            st.stop()
    elif a["form"] == "past":
        c = st.columns([5, 1])
        a["F"] = o.multi(c[0], "x", "Point forecasts", r, [v for v in e.get("x", r[:4]) if v in r] or r[:1])
        a["k"] = o.int(c[1], "k", "First dates only to learn", 36, 15, 1000)
        a["S"] = []
    else:
        c = st.columns([4, 2])
        a["F"] = o.multi(c[0], "x", "Quantiles, from the lowest to the highest", r, r[:5])
        a["lv"] = o.text(c[1], "lv", "Their levels", "0.05 0.25 0.5 0.75 0.95")
        a["S"] = []
    if not a["F"]:
        st.warning("Choose the columns of the forecasts.")
        st.stop()
    c = st.columns(3)
    a["level"] = o.int(c[0], "level", "Level of the intervals, %", 90, 50, 99)
    a["lo"] = o.num(c[1], "lo", "Lower tail: share of the outcomes", .15, .02, .45, None, .05)
    a["hi"] = o.num(c[2], "hi", "Upper tail: share of the outcomes", .15, .02, .45, None, .05)
    return a


def _c6(out, x, a, cb):
    s = Set(x, a | {"F": list(dict.fromkeys(a["F"]))}, a["S"])
    y, n, h = s.y, s.n, a["h"]
    keep = np.arange(n)
    Q, logs = {}, {}
    if a["form"] in ("norm", "t"):
        for k, v in zip(a["F"], a["S"]):
            m, sd = s.F[k], s.d[v].to_numpy(float)
            if (sd <= 0).any():
                raise ModelError(f"{v} must be above zero.")
            if a["form"] == "norm":
                Q[k], logs[k] = m[:, None] + sd[:, None] * stats.norm.ppf(TG), -stats.norm.logpdf(y, m, sd)
            else:
                c = sd * np.sqrt((a["df"] - 2) / a["df"])
                Q[k], logs[k] = m[:, None] + c[:, None] * stats.t.ppf(TG, a["df"]), -stats.t.logpdf(y, a["df"], m, c)
    elif a["form"] == "past":
        if n < a["k"] + 15:
            raise ModelError("Too few dates after the first ones. Learn from fewer dates.")
        keep = np.arange(a["k"], n)
        for k in a["F"]:
            q, l = [], []
            for t in keep:
                e = s.E[k][:t - h + 1]
                w = 1.06 * min(e.std(), (np.quantile(e, .75) - np.quantile(e, .25)) / 1.349 or e.std()) * len(e) ** -.2
                u = np.linspace(e.min() - 4 * w, e.max() + 4 * w, 400)
                F_ = stats.norm.cdf((u[:, None] - e) / w).mean(1)
                q.append(s.F[k][t] + np.interp(TG, F_, u))
                l.append(-np.log(max(stats.norm.pdf((y[t] - s.F[k][t] - e) / w).mean() / w, 1e-300)))
            Q[k], logs[k] = np.array(q), np.array(l)
    else:
        try:
            lv = np.array([float(v) for v in a["lv"].replace(",", " ").split()])
        except ValueError:
            raise ModelError("The levels must be numbers.") from None
        lv = lv / 100 if lv.max() > 1 else lv
        if len(lv) != len(a["F"]) or (np.diff(lv) <= 0).any() or lv[0] <= 0 or lv[-1] >= 1:
            raise ModelError("Give one rising level between 0 and 1 for each column.")
        M = np.column_stack([s.F[k] for k in a["F"]])
        cr = int((np.diff(M, axis=1) < 0).any(1).sum())
        if cr:
            out.note(f"At {cr} dates the quantiles cross. They were put in order.", "warning")
        M = np.sort(M, 1)
        z, zl = stats.norm.ppf(TG), stats.norm.ppf(lv)
        q = np.array([np.interp(z, zl, r) for r in M])                         # inside linear in normal scores, outside with the slope of the last pair
        i, j = z < zl[0], z > zl[-1]
        q[:, i] = M[:, :1] + (z[i] - zl[0]) * ((M[:, 1] - M[:, 0]) / (zl[1] - zl[0]))[:, None]
        q[:, j] = M[:, -1:] + (z[j] - zl[-1]) * ((M[:, -1] - M[:, -2]) / (zl[-1] - zl[-2]))[:, None]
        Q["Quantile forecast"] = q
    y, tm, tl = y[keep], s.tm[keep], [s.tl[i] for i in keep]
    n = len(y)
    # rival: distribution of the past outcomes
    names = list(Q)
    base = np.array([np.quantile(s.y[:max(t - h + 1, 8)], TG) for t in keep])
    Q["Past outcomes"] = base
    e_ = 1e-12 * (1 + np.arange(len(TG)))
    Z = {k: np.array([np.interp(y[i], q[i] + e_ * (1 + abs(q[i]).max()), TG, left=.0025, right=.9975) for i in range(n)]) for k, q in Q.items()}
    crps = {k: 2 * (np.maximum(TG * (y[:, None] - q), (TG - 1) * (y[:, None] - q))).mean(1) for k, q in Q.items()}
    al = 1 - a["level"] / 100
    at = lambda q, p: np.array([np.interp(p, TG, r) for r in q])
    LH = {k: (at(q, al / 2), at(q, 1 - al / 2)) for k, q in Q.items()}
    cb(.3)
    o = sorted(names, key=lambda k: crps[k].mean())
    w = o[0]
    out.tab("The data")
    _say(out, s)

    def fan():
        f = go.Figure()
        L = pl.main()[0]
        for p, c in ((.05, .13), (.25, .24)):
            u, v = at(Q[w], 1 - p), at(Q[w], p)
            f.add_scatter(x=np.r_[tm, tm[::-1]], y=np.r_[u, v[::-1]], fill="toself", fillcolor=pl.rgba(L, c), line=dict(width=0), name=f"{100 - 200 * p:.0f}% interval", hoverinfo="skip")
        f.add_scatter(x=tm, y=at(Q[w], .5), mode="lines", line=dict(color=L, width=2), name="Median")
        f.add_scatter(x=tm, y=y, mode="markers", marker=dict(size=5, color="#1C2333"), name="Outcome")
        return pl.finish(f, 440, True)
    out.fig(fan, f"Outcomes in the forecast distributions: {w}")
    out.table(pd.DataFrame([{"Forecast": k, "Mean width of the interval": (LH[k][1] - LH[k][0]).mean(), "Smallest": (LH[k][1] - LH[k][0]).min(), "Largest": (LH[k][1] - LH[k][0]).max(), "Mean skewness (quartiles)": np.mean((at(Q[k], .75) + at(Q[k], .25) - 2 * at(Q[k], .5)) / np.maximum(at(Q[k], .75) - at(Q[k], .25), 1e-300))} for k in Q]), f"Shape of the forecasts ({a['level']}% intervals)")
    out.tab("Calibration")
    lv_ = np.array([50, 60, 70, 80, 90, 95])
    cov = {k: np.array([100 * np.mean((y >= at(q, .5 - v / 200)) & (y <= at(q, .5 + v / 200))) for v in lv_]) for k, q in Q.items()}
    for k in names[:4]:
        out.fig(lambda k=k: fp.calibration(lv_, cov[k], Z[k]), f"Calibration: {k}", "A bowl in the right figure: the distributions are too narrow. A hill: too wide. A slope: bias.")
    out.table(pd.DataFrame([{"Forecast": k} | {f"{v}%": c for v, c in zip(lv_, cov[k])} for k in Q]), "Share of outcomes inside the intervals, %")
    rows = []
    for k in names:
        z = Z[k]
        d = stats.kstest(z, "uniform")
        g = np.random.default_rng(1)
        q_, p_ = ev.raw(z)
        rows.append(T(f"{k}: raw moments (Knüppel)", "Calibrated; valid for overlapping forecasts", q_, "Simulated", p_, "Not calibrated", "Calibrated"))
        rows.append(T(f"{k}: Kolmogorov and Smirnov", "Uniform positions", d[0], "KS", d[1], "Not calibrated", "Calibrated"))
        cv = stats.cramervonmises(z, "uniform")
        rows.append(T(f"{k}: Cramér and von Mises", "Uniform positions", cv.statistic, "CvM", cv.pvalue, "Not calibrated", "Calibrated"))
        if h == 1:
            q_, p_ = fe.berkowitz(stats.norm.ppf(np.clip(z, .001, .999)))
            rows.append(T(f"{k}: Berkowitz", "Normal scores independent, mean 0, variance 1", q_, "χ²(3)", p_, "Not calibrated or dependent", "Calibrated"))
        I = ((y < LH[k][0]) | (y > LH[k][1])).astype(int)
        if 0 < I.sum() < n:
            q_ = fe.coverage(I, al)
            rows.append(T(f"{k}: share outside (Kupiec)", f"{100 * al:.0f}% outside", q_[0], "χ²(1)", q_[1], "Too many outside" if I.mean() > al else "Too few outside", "As promised"))
            rows.append(T(f"{k}: misses independent (Christoffersen)", "Misses do not come together", q_[2], "χ²(1)", q_[3], "They come in groups: the variance changes", "Independent"))
    out.tests(rows, "Tests of calibration")
    u = {k: z - .5 for k, z in Z.items() if k in names}
    m_ = min(12, n // 4)
    ac = {k: np.array([np.corrcoef(v[j:], v[:-j])[0, 1] for j in range(1, m_ + 1)]) for k, v in u.items()}
    ac2 = {k + ", squares": np.array([np.corrcoef(v[j:] ** 2, v[:-j] ** 2)[0, 1] for j in range(1, m_ + 1)]) for k, v in u.items()}
    b_ = 1.96 / np.sqrt(n)
    out.fig(lambda: cp.small([("Positions", {k: (np.arange(1., m_ + 1), v) for k, v in ac.items()}, None), ("Their squares", {k: (np.arange(1., m_ + 1), v) for k, v in ac2.items()}, None)], "Lag", "Autocorrelation", nc=2), "Do the positions have memory?", f"Beyond ±{b_:.2f}: memory. In the squares: the forecast misses changes of the variance.")
    cb(.5)
    out.tab("Scores")
    lo, hi = np.quantile(y, a["lo"]), np.quantile(y, 1 - a["hi"])
    tw = {k: {p: ev.twcrps(q, TG, y, p, lo, hi) for p in ("left", "centre", "right")} for k, q in Q.items()}
    t = pd.DataFrame([{"Forecast": k, "CRPS": crps[k].mean(), "Against past outcomes, %": 100 * (crps[k].mean() / crps["Past outcomes"].mean() - 1)} | ({"Log score": logs[k].mean()} if k in logs else {}) | {"Interval score": fe.winkler(y, *LH[k], al).mean(), f"Lower tail (below {lo:.3g})": tw[k]["left"].mean(), "Centre": tw[k]["centre"].mean(), f"Upper tail (above {hi:.3g})": tw[k]["right"].mean()} for k in Q]).sort_values("CRPS")
    out.table(t, "Scores of the distributions", "Smaller is better in every column. The three last columns add up to the CRPS, up to rounding.")
    v = t.iloc[::-1]
    out.fig(lambda: cp.hbars(list(v["Forecast"]), v["CRPS"].to_numpy(), "CRPS"), "CRPS")
    lvq = np.linspace(.05, .95, 19)
    qs = {k: np.array([2 * np.mean(np.maximum(p * (y - at(q, p)), (p - 1) * (y - at(q, p)))) for p in lvq]) for k, q in Q.items()}
    out.fig(lambda: cp.groups(lvq, qs, "Quantile score", "Quantile", markers=False), "Score by quantile", "Shows in which part of the distribution a method is good.")
    out.fig(lambda: cp.groups(tm, {k: np.cumsum(crps["Past outcomes"] - crps[k]) for k in names}, "Accumulated gain", markers=False), "Accumulated gains over the distribution of past outcomes")
    rows = []
    for i, k in enumerate(o + ["Past outcomes"]):
        if k == w:
            continue
        q_ = sc.dm(crps[k], crps[w], h)
        rows.append(T(f"{w} against {k}: CRPS", "Equal", q_[0], "t", q_[1], f"{w} better" if q_[0] > 0 else f"{k} better", "No clear difference"))
        for p in ("left", "right"):
            q_ = sc.dm(tw[k][p], tw[w][p], h)
            if np.isfinite(q_[0]):
                rows.append(T(f"{w} against {k}: {'lower' if p == 'left' else 'upper'} tail", "Equal", q_[0], "t", q_[1], f"{w} better" if q_[0] > 0 else f"{k} better", "No clear difference"))
        if k in logs and w in logs:
            q_ = sc.dm(logs[k], logs[w], h)
            rows.append(T(f"{w} against {k}: log score (Amisano and Giacomini)", "Equal", q_[0], "t", q_[1], f"{w} better" if q_[0] > 0 else f"{k} better", "No clear difference"))
    out.tests(rows, "Tests of equal scores")
    # calibration correction, learned from the past
    out.tab("Corrected distributions")
    rows, st0 = [], max(25, n // 3)
    if n - st0 >= 10:
        for k in names:
            c, cs = [], []
            for t_ in range(st0, n):
                z = np.sort(Z[k][:t_ - h + 1])
                p = np.clip(np.quantile(z, TG), .0025, .9975)                 # quantile levels at which the outcomes really fell
                p = .5 * p + .5 * TG
                q_ = np.interp(p, TG, Q[k][t_])
                c.append(2 * np.maximum(TG * (y[t_] - q_), (TG - 1) * (y[t_] - q_)).mean())
                cs.append((y[t_] >= np.interp(al / 2, TG, q_)) & (y[t_] <= np.interp(1 - al / 2, TG, q_)))
            g = slice(st0, None)
            rows.append({"Forecast": k, "CRPS": crps[k][g].mean(), "CRPS after recalibration": np.mean(c), f"Inside the {a['level']}% interval, %": 100 * np.mean((y[g] >= LH[k][0][g]) & (y[g] <= LH[k][1][g])), "After recalibration, %": 100 * np.mean(cs)})
        P_ = np.mean([Q[k] for k in names], 0)
        out.table(pd.DataFrame(rows), "Recalibration with the past positions", f"The last {n - st0} dates. The levels are moved half way to where the outcomes really fell.")
        if len(names) > 1:
            c = 2 * np.maximum(TG * (y[:, None] - P_), (TG - 1) * (y[:, None] - P_)).mean(1)
            out.table(pd.DataFrame({"Forecast": ["Mean of the quantiles of all", w], "CRPS": [c.mean(), crps[w].mean()]}), "Would a combination be better?")
    else:
        out.note("Too few dates for a correction in real time.")
    kn = ev.raw(Z[w])[1]
    out.head().cards({"Dates": n, "Best by CRPS": w, "CRPS": crps[w].mean(), "Against past outcomes, %": 100 * (crps[w].mean() / crps["Past outcomes"].mean() - 1), f"Inside the {a['level']}% interval, %": 100 * np.mean((y >= LH[w][0]) & (y <= LH[w][1])), "p-value, calibrated (Knüppel)": kn})
    (out.good if kn >= .05 else out.note)(f"{w} has the best distributions. " + ("The tests find no fault in their calibration." if kn >= .05 else "Its calibration is rejected: see the figure for the kind of fault and the recalibration."))


page("evdens", "Evaluate distributions and intervals", "area_chart", "PIT, Knüppel, Berkowitz, coverage, CRPS, log score, tails, recalibration", "Checks whether probabilities and bands were honest, scores the whole distribution and its tails, and repairs the calibration.", "Diebold, Gunther and Tay (1998); Berkowitz (2001); Knüppel (2015); Gneiting and Raftery (2007); Gneiting and Ranjan (2011); Amisano and Giacomini (2007); Christoffersen (1998)", "scoringRules, scoringutils (R); properscoring", "forecasts", _o6, _c6, "Evaluate the distributions")


# ==================================================================== events
def _o7(o, x):
    e = EX.get("forecasts", {}) if getattr(x, "example", None) == "forecasts" else {}
    vs = list(x.vars)
    b = [v for v in vs if set(np.unique(x.df[v].dropna())) <= {0, 1}]
    c = st.columns([2, 4, 1])
    d = "recession" if e else (b[0] if b else vs[0])
    y = o.sel(c[0], "y", "Event: a column of 0 and 1, or any series", vs, index=vs.index(d) if d in vs else 0)
    r = [v for v in vs if v != y]
    p = [v for v in r if x.df[v].min() >= 0 and x.df[v].max() <= 1 and x.df[v].nunique() > 5]
    F = o.multi(c[1], "x", "Probabilities, or indicators", r, (["prob_model", "prob_survey", "ar_model"] if e else p[:4]) or r[:1])
    h = o.int(c[2], "h", "Periods ahead", 1, 1, 60)
    c = st.columns(4)
    a = dict(y=y, F=list(F), h=h)
    a["rule"] = o.sel(c[0], "rule", "If the column is not 0 and 1, the event is", {"below": "Value below the limit", "above": "Value above the limit"})
    a["c"] = o.num(c[1], "c", "Limit", 0., None, None)
    a["cost"] = o.num(c[2], "cost", "Cost of a false alarm / cost of a missed event", .5, .01, 100., "Below 1: a missed event is worse.", .1)
    a["B"] = o.int(c[3], "B", "Bootstrap samples", 500, 100, 5000, step=100)
    if not F:
        st.warning("Choose at least one column of probabilities.")
        st.stop()
    return a


def _c7(out, x, a, cb):
    s = Set(x, a)
    y, n = s.y, s.n
    t = y if set(np.unique(y)) <= {0, 1} else ((y < a["c"]) if a["rule"] == "below" else (y > a["c"])).astype(float)
    m = t.mean()
    if t.sum() < 4 or (1 - t).sum() < 4:
        raise ModelError("At least four dates with and four without the event are needed.")
    P, conv = {}, []
    for k, f in s.F.items():
        if f.min() < 0 or f.max() > 1:                                       # an indicator: turned into a probability by a logit in the whole sample
            z = (f - f.mean()) / f.std()
            z = z if np.corrcoef(z, t)[0, 1] >= 0 else -z
            from scipy import optimize
            r = optimize.minimize(lambda b: np.logaddexp(0, -(2 * t - 1) * (b[0] + b[1] * z)).sum() + .01 * b[1] ** 2, [np.log(m / (1 - m)), 1.])
            P[k] = 1 / (1 + np.exp(-(r.x[0] + r.x[1] * z)))
            conv.append(k)
        else:
            P[k] = f
    N = list(P)
    out.tab("The data")
    _say(out, s)
    if conv:
        out.note("Not probabilities, therefore turned into them by a logit on the whole sample: " + ", ".join(conv) + ". Their calibration is fitted, only their ranking (ROC) is a fair test.", "warning")

    def fig():
        f = go.Figure()
        f.add_bar(x=s.tm, y=t, name="Event", marker=dict(color="rgba(120,130,150,.35)"), width=None)
        for j, k in enumerate(N[:6]):
            f.add_scatter(x=s.tm, y=P[k], name=k, mode="lines", line=dict(color=CAT[j % len(CAT)], width=2))
        f.update_layout(bargap=0)
        f.update_yaxes(title_text="Probability", range=[0, 1.02])
        return pl.finish(f, 400, True)
    out.fig(fig, "Probabilities and events")
    sp = int(((t[1:] == 1) & (t[:-1] == 0)).sum() + t[0])
    out.table(pd.DataFrame({"Item": ["Dates", "Dates with the event", "Share, %", "Separate episodes", "Mean length"], "Value": [n, t.sum(), 100 * m, sp, t.sum() / max(sp, 1)]}), "The event", "Few episodes: the results rest on them, whatever the number of dates.")
    # scores
    out.tab("Scores")
    cl = np.clip
    logs = {k: -(t * np.log(cl(p, 1e-6, 1)) + (1 - t) * np.log(cl(1 - p, 1e-6, 1))) for k, p in P.items()}
    br = {k: (p - t) ** 2 for k, p in P.items()}
    U = m * (1 - m)
    rows = []
    D = {k: ev.corp(p, t) for k, p in P.items()}
    for k, p in P.items():
        au, se = pb.auc(p, t)
        rows.append({"Forecast": k, "Brier score": br[k].mean(), "Brier skill, %": 100 * (1 - br[k].mean() / U), "Log score": logs[k].mean(), "Miscalibration": D[k]["mcb"], "Discrimination": D[k]["dsc"], "Area under ROC": au, "s.e.": se, "Mean probability": p.mean(), "Bias of the probabilities": p.mean() - m})
    T0 = pd.DataFrame(rows).sort_values("Brier score")
    out.table(T0, "Scores of the probabilities", f"Skill: gain over the constant probability {m:.3f}. Brier = miscalibration − discrimination + {U:.4f}.")
    w = T0["Forecast"].iloc[0]
    out.fig(lambda: _mcbdsc(D, U), "Miscalibration and discrimination", "Down and to the right is better. Lines join points of the same Brier score.")
    cons = np.full(n, m)
    te = []
    for k in N:
        q = sc.dm((cons - t) ** 2, br[k], a["h"])
        te.append(T(f"{k}: better than a constant", "Same Brier score as the frequency of the event", q[0], "t", q[1], "Better" if q[0] > 0 else "Worse", "No clear difference"))
        b = P[k].mean() - m
        z = b / np.sqrt(np.sum(P[k] * (1 - P[k])) / n ** 2) if (P[k] * (1 - P[k])).sum() > 0 else np.nan
        te.append(T(f"{k}: calibrated as a whole (Spiegelhalter)", "Probabilities are honest", (zz := np.sum((t - P[k]) * (1 - 2 * P[k])) / np.sqrt(np.sum((1 - 2 * P[k]) ** 2 * P[k] * (1 - P[k])))), "N(0, 1)", 2 * stats.norm.sf(abs(zz)), "Not calibrated", "Calibrated"))
        X = np.log(cl(P[k], 1e-4, 1 - 1e-4) / cl(1 - P[k], 1e-4, 1 - 1e-4))
        from scipy import optimize
        r = optimize.minimize(lambda b_: np.logaddexp(0, -(2 * t - 1) * (b_[0] + b_[1] * X)).sum(), [0., 1.])
        lr = 2 * (np.logaddexp(0, -(2 * t - 1) * X).sum() - r.fun)
        te.append(T(f"{k}: Cox calibration line ({r.x[0]:.2f} + {r.x[1]:.2f} × logit)", "Intercept 0, slope 1", lr, "χ²(2)", stats.chi2.sf(lr, 2), "Not calibrated: " + ("too bold" if r.x[1] < 1 else "too timid"), "Calibrated"))
    for i, k in enumerate(N):
        for j in N[i + 1:]:
            q = sc.dm(br[k], br[j], a["h"])
            te.append(T(f"{k} against {j}: Brier score", "Equal", q[0], "t", q[1], f"{j} better" if q[0] > 0 else f"{k} better", "No clear difference"))
    out.tests(te, "Tests on the probabilities")
    cb(.4)
    out.tab("Reliability")
    for k in N[:4]:
        q = ev.corpband(P[k], t, True, 300)
        fit = ev.iso(P[k], t)
        o = np.argsort(P[k], kind="stable")

        def rel(k=k, q=q, fit=fit, o=o):
            f = cp.curve(P[k][o], fit[o], q[1], q[2], "Forecast probability", "Frequency of the event", name="Observed")
            f.add_scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(color=GREY, dash="dash", width=1.5), showlegend=False)
            f.add_scatter(x=P[k], y=np.where(t == 1, 1.03, -.03), mode="markers", marker=dict(size=4, color="rgba(60,70,90,.35)"), name="Dates")
            return f
        out.fig(rel, f"Reliability: {k}", "Band: where the line lies when the probabilities are honest (90%).")
    out.tab("Separating the two states")
    C = {k: pb.roc(P[k], t) for k in N}
    out.fig(lambda: _roc(C), "ROC curves", "Up and to the left is better. Diagonal: chance.")

    def pr():
        f = go.Figure()
        for j, k in enumerate(N):
            f.add_scatter(x=C[k][1], y=C[k][2], name=k, mode="lines", line=dict(color=CAT[j % len(CAT)], width=2.4, shape="hv"))
        f.add_hline(y=m, line=dict(color=GREY, dash="dash"))
        f.update_xaxes(title_text="Share of the events that were caught")
        f.update_yaxes(title_text="Share of the alarms that were right", range=[0, 1.03])
        return pl.finish(f, 400, True)
    out.fig(pr, "Precision and recall", "For rare events more telling than the ROC curve.")
    g = np.random.default_rng(1)
    I = ev.boot(n, a["B"], max(4., ev.blk(np.column_stack([t]))), g)
    AU = {k: np.array([pb_auc(P[k][i], t[i]) for i in I]) for k in N}
    rows, te = [], []
    for k in N:
        v = AU[k][np.isfinite(AU[k])]
        rows.append({"Forecast": k, "Area": pb_auc(P[k], t), "95% low": np.quantile(v, .025), "95% high": np.quantile(v, .975)})
    for i, k in enumerate(N):
        for j in N[i + 1:]:
            d = AU[k] - AU[j]
            d = d[np.isfinite(d)]
            z = (pb_auc(P[k], t) - pb_auc(P[j], t)) / max(d.std(), 1e-12)
            te.append(T(f"{k} against {j}: area", "Equal areas", z, "Block bootstrap", 2 * stats.norm.sf(abs(z)), f"{k if z > 0 else j} separates better", "No clear difference"))
    r = pd.DataFrame(rows).sort_values("Area").reset_index(drop=True)
    out.table(r.iloc[::-1], "Area under the ROC curve", "Bootstrap of blocks, because events come in episodes.")
    out.fig(lambda: cp.forest(list(r["Forecast"]), r["Area"].to_numpy(), r["95% low"].to_numpy(), r["95% high"].to_numpy(), "Area under the ROC curve", ref=.5), "Areas with 95% intervals")
    out.tests(te, "Are the areas equal?")
    cb(.7)
    out.tab("When to sound the alarm")
    cost, u = a["cost"], np.linspace(.02, .98, 97)
    J = {k: np.array([cost * np.mean((P[k] >= v) & (t == 0)) + np.mean((P[k] < v) & (t == 1)) for v in u]) for k in N}
    out.fig(lambda: cp.groups(u, J | {"Never an alarm": np.full(len(u), m), "Always an alarm": np.full(len(u), cost * (1 - m))}, "Mean cost", "Alarm when the probability is above", markers=False), "Mean cost by threshold", f"A missed event costs 1, a false alarm {cost:g}.")
    rows = []
    th0 = cost / (1 + cost)
    for k in N:
        for nm, v in (("Best in this sample", u[np.argmin(J[k])]), ("Theory for honest probabilities", th0), ("0.5", .5)):
            al_ = P[k] >= v
            tp, fp_, fn, tn = (al_ & (t == 1)).sum(), (al_ & (t == 0)).sum(), (~al_ & (t == 1)).sum(), (~al_ & (t == 0)).sum()
            rows.append({"Forecast": k, "Threshold": nm, "Value": v, "Caught": tp, "False alarms": fp_, "Missed": fn, "Rightly quiet": tn, "Caught, %": 100 * tp / (tp + fn), "False alarms, %": 100 * fp_ / (fp_ + tn), "Alarms that were right, %": 100 * tp / (tp + fp_) if tp + fp_ else np.nan, "Noise to signal": (fp_ / (fp_ + tn)) / (tp / (tp + fn)) if tp else np.nan, "Peirce score": tp / (tp + fn) - fp_ / (fp_ + tn), "F1": 2 * tp / max(2 * tp + fp_ + fn, 1), "Mean cost": (cost * fp_ + fn) / n})
    out.table(pd.DataFrame(rows), "Alarms, hits and misses", "Noise to signal (Kaminsky and Reinhart): below 1 is useful. Peirce score: 1 perfect, 0 chance.")
    v = u[np.argmin(J[w])]
    al_ = P[w] >= v
    out.tests([T(f"{w} at {v:.2f}: more hits than chance (Fisher)", "Alarm and event are independent", (q := ev.merton(t == 1, al_))[0], "Hypergeometric, one-sided", q[1], "Tells the event", "Not better than chance")], "Exact test (Henriksson and Merton)")
    ep = np.flatnonzero((t == 1) & (np.r_[0, t[:-1]] == 0))
    le = []
    for i in ep:
        b = i
        while b > 0 and al_[b - 1] and t[b - 1] == 0:
            b -= 1
        j = i
        while j < n and t[j] == 1 and not al_[j]:
            j += 1
        le.append({"Episode from": s.tl[i], "First alarm": "none" if j >= n or t[j] == 0 else s.tl[b if al_[i] else j], "Periods early (+) or late (−)": np.nan if j >= n or t[j] == 0 else float(i - b) if al_[i] else float(i - j)})
    out.table(pd.DataFrame(le), f"Episodes and alarms: {w}")
    out.fig(lambda: cp.dens({"Event": P[w][t == 1], "No event": P[w][t == 0]}, "Probability", vline=v), f"Probabilities with and without the event: {w}", "Vertical line: the threshold.")
    out.tab("Which users gain?")
    cl_ = np.linspace(.02, .98, 49)
    V = {k: ev.costloss(P[k], t, cl_)[0] for k in N}
    out.fig(lambda: cp.groups(cl_, V, "Relative value", "Cost of protection / loss without protection", markers=False).update_yaxes(range=[-.2, 1.02]), "Economic value (Richardson)", "1: perfect forecast, 0: no better than knowing the frequency. Below zero: the user should ignore the forecast.")
    b0 = T0.iloc[0]
    out.head().cards({"Dates": n, "Dates with the event": int(t.sum()), "Best Brier score": w, "Brier skill, %": b0["Brier skill, %"], "Area under ROC": b0["Area under ROC"], "Alarm above": f"{v:.2f}"})
    out.good(f"{w} has the best probabilities: {b0['Brier skill, %']:.0f}% better than a constant, and it ranks a date with the event above one without in {100 * b0['Area under ROC']:.0f}% of the pairs.")


def pb_auc(p, t):
    a, b = t.sum(), (1 - t).sum()
    if not a or not b:
        return np.nan
    return float((stats.rankdata(p)[t == 1].sum() - a * (a + 1) / 2) / (a * b))


def _roc(C):
    f = go.Figure()
    f.add_scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(color=GREY, dash="dash"), showlegend=False)
    for j, (k, c) in enumerate(C.items()):
        f.add_scatter(x=c[0], y=c[1], name=k, mode="lines", line=dict(color=CAT[j % len(CAT)], width=2.6))
    f.update_xaxes(title_text="False alarms, share")
    f.update_yaxes(title_text="Events caught, share")
    return pl.finish(f, 430, True)


def _mcbdsc(D, U):
    f = go.Figure()
    mx = 1.15 * max(max(d["dsc"] for d in D.values()), 1e-9)
    my = 1.25 * max(max(d["mcb"] for d in D.values()), 1e-9)
    for q in np.linspace(-mx, my, 9):
        f.add_scatter(x=[0, mx], y=[q, q + mx], mode="lines", line=dict(color="#E3E8F0", width=1), showlegend=False, hoverinfo="skip")
    for j, (k, d) in enumerate(D.items()):
        f.add_scatter(x=[d["dsc"]], y=[d["mcb"]], mode="markers+text", text=[k], textposition="top center", marker=dict(size=13, color=CAT[j % len(CAT)]), showlegend=False)
    f.update_xaxes(title_text="Discrimination", range=[0, mx])
    f.update_yaxes(title_text="Miscalibration", range=[0, my])
    return pl.finish(f, 400)


page("evevent", "Evaluate probabilities of events", "notification_important", "Brier, log score, reliability, ROC, precision, alarms, episodes, value for users", "For recession, crisis or any yes-or-no forecasts: are the probabilities honest, do they separate, and when should the alarm sound?", "Brier (1950); Diebold and Rudebusch (1989); Dimitriadis, Gneiting and Jordan (2021); Berge and Jordà (2011); Kaminsky and Reinhart (1999); Richardson (2000)", "reliabilitydiag, triptych, pROC, verification (R)", "forecasts", _o7, _c7, "Evaluate the probabilities")


# ==================================================================== economic value
def _o8(o, x):
    a = _pick(o, x)
    c = st.columns(4)
    a["as"] = o.sel(c[0], "as", "The outcome is", {"ret": "A return or growth rate", "lev": "A price or level"})
    a["fee"] = o.num(c[1], "fee", "Cost of each change of position, %", .1, 0., 10., None, .05)
    a["ga"] = o.num(c[2], "ga", "Risk aversion", 3., .5, 50., None, .5)
    a["max"] = o.num(c[3], "max", "Largest weight of the asset", 1.5, .1, 10., None, .25)
    c = st.columns(4)
    a["short"] = o.tog(c[0], "short", "Short positions allowed", True)
    a["cu"] = o.num(c[1], "cu", "Cost of one unit too little", 3., 0., 1e6, "For the decision on a quantity (stock, reserve, budget).", .5)
    a["co"] = o.num(c[2], "co", "Cost of one unit too much", 1., 0., 1e6, None, .5)
    a["per"] = o.int(c[3], "per", "Periods in a year", max(int(getattr(x, "per", 1) or 1), 1), 1, 366)
    return a


def _c8(out, x, a, cb):
    s = Set(x, a)
    h = a["h"]
    y, n0 = s.y, s.n
    if a["cu"] <= 0 or a["co"] <= 0:
        raise ModelError("Both costs of the quantity must be above zero.")
    if a["as"] == "lev":
        if (y <= 0).any():
            raise ModelError("Prices must be above zero.")
        g = np.arange(h, n0)
        r = 100 * (y[g] / y[g - h] - 1)
        G = {k: 100 * (f[g] / y[g - h] - 1) for k, f in s.F.items()}
    else:
        g, r, G = np.arange(n0), y, dict(s.F)
    n, tm = len(g), s.tm[g]
    if n < 24:
        raise ModelError("At least 24 dates are needed.")
    ann = a["per"] / h
    out.tab("The data")
    _say(out, s)
    out.fig(lambda: _lines(s), "Outcomes and forecasts")
    if h > 1:
        out.note(f"The forecasts look {h} periods ahead and overlap. The returns are those of positions held for {h} periods, so the standard errors allow for the overlap and yearly numbers are rough.", "warning")
    out.note("These numbers say what the forecasts would have been worth in the past, for the rules on this page. They are no advice to buy or sell anything.")
    out.tab("Direction")
    rows, te = [], []
    for k, f in G.items():
        p, t, q = fe.direction(r, f, np.zeros(n))
        u, d = r > 0, f > 0
        rows.append({"Forecast": k, "Right sign, %": 100 * p, "Ups that were seen, %": 100 * np.mean(d[u]) if u.any() else np.nan, "Downs that were seen, %": 100 * np.mean(~d[~u]) if (~u).any() else np.nan, "Weighted by the size, %": 100 * np.abs(r[u == d]).sum() / np.abs(r).sum()})
        te.append(T(f"{k}: Pesaran and Timmermann", "Direction not told", t, "N(0, 1), one-sided", q, "Told", "Not better than chance"))
        c, q = ev.merton(u, d)
        te.append(T(f"{k}: Henriksson and Merton", "Direction not told", c, "Hypergeometric, one-sided", q, "Told", "Not better than chance"))
        t, q = ev.gerko(r, f)
        te.append(T(f"{k}: Anatolyev and Gerko", "No excess profit of the sign rule", t, "N(0, 1), one-sided", q, "Profitable", "No excess profit shown"))
    out.table(pd.DataFrame(rows), "Signs")
    out.tests(te, "Do the forecasts tell the sign?")
    cb(.3)

    def meas(z, w):
        z = np.asarray(z)
        c = np.cumprod(1 + z / 100)
        dd = 100 * (c / np.maximum.accumulate(np.r_[1, c])[1:] - 1)
        sd = z.std(ddof=1)
        dn = np.sqrt(np.mean(np.minimum(z, 0) ** 2))
        return {"Mean return, % a year": z.mean() * ann, "Volatility, % a year": sd * np.sqrt(ann), "Sharpe ratio, a year": z.mean() / sd * np.sqrt(ann) if sd > 0 else np.nan, "Sortino ratio": z.mean() / dn * np.sqrt(ann) if dn > 0 else np.nan, "Largest loss from a peak, %": dd.min(), "Periods with a gain, %": 100 * np.mean(z > 0), "Changes of position a year": np.abs(np.diff(w, prepend=0)).sum() / n * ann, "Certainty equivalent, % a year": (z.mean() - a["ga"] / 200 * z.var(ddof=1)) * ann}
    out.tab("Sign rule")
    S, W = {}, {}
    for k, f in G.items():
        W[k] = np.where(f > 0, 1., -1. if a["short"] else 0.)
        S[k] = W[k] * r - a["fee"] * np.abs(np.diff(W[k], prepend=0))
    S["Always hold"], W["Always hold"] = r - a["fee"] * np.r_[1, np.zeros(n - 1)], np.ones(n)
    t = pd.DataFrame([{"Rule": k} | meas(S[k], W[k]) for k in S]).sort_values("Sharpe ratio, a year", ascending=False)
    out.table(t, "Hold when the forecast is above zero" + (", sell short otherwise" if a["short"] else ", stay out otherwise"), "After costs.")
    out.fig(lambda: cp.groups(tm, {k: 100 * np.cumprod(1 + z / 100) for k, z in S.items()}, "Value of 100", markers=False), "Growth of 100")
    te, be = [], []
    for k in G:
        d, st_, p = ev.sharpe(S[k], S["Always hold"])
        te.append(T(f"{k} against always hold", "Equal Sharpe ratios", st_, "N(0, 1), HAC", p, "Higher" if d > 0 else "Lower", "No clear difference"))
        b, V, *_ = ev.reg(S[k], np.column_stack([np.ones(n), r]), max(h - 1, int(n ** .25)))
        tt = b[0] / np.sqrt(V[0, 0])
        te.append(T(f"{k}: alpha {b[0] * ann:.2f}% a year, beta {b[1]:.2f}", "No gain beyond the risk of the asset", tt, "t, HAC", 2 * stats.t.sf(abs(tt), n - 2), "Gain" if tt > 0 else "Loss", "No gain shown"))
        tr = np.abs(np.diff(W[k], prepend=0)).sum()
        be.append({"Forecast": k, "Changes": tr, "Cost at which the gain over always hold is gone, %": ((W[k] * r).sum() - r.sum()) / tr if tr else np.nan, "Cost at which the return is zero, %": (W[k] * r).sum() / tr if tr else np.nan})
    out.tests(te, "Are the gains more than luck?")
    out.table(pd.DataFrame(be), "Break-even costs", "Below your real costs: the rule does not pay.")
    out.tab("Investor with risk aversion")
    st0 = max(12, n // 5)
    m0 = np.array([r[:max(t_ - h + 1, 2)].mean() for t_ in range(n)])
    v0 = np.array([r[max(0, t_ - h + 1 - 60):max(t_ - h + 1, 3)].var(ddof=1) for t_ in range(n)])
    lo = -a["max"] if a["short"] else 0.
    q = np.arange(st0, n)
    wt = lambda f: np.clip(100 * f / (a["ga"] * np.maximum(v0, 1e-12)), lo, a["max"])
    X, WW = {}, {}
    for k, f in ({"Mean of the past": m0} | G).items():
        w = wt(f)
        WW[k] = w[q]
        X[k] = w[q] * r[q] - a["fee"] * np.abs(np.diff(w[q], prepend=0))
    t2 = pd.DataFrame([{"Forecast": k} | meas(X[k], WW[k]) for k in X])
    t2["Fee worth paying, % a year"] = t2["Certainty equivalent, % a year"] - t2["Certainty equivalent, % a year"].iloc[0]
    e0 = ((r[q] - m0[q]) ** 2).sum()
    t2["Out-of-sample R², %"] = [100 * (1 - ((r[q] - f[q]) ** 2).sum() / e0) for f in ({"m": m0} | G).values()]
    out.table(t2.sort_values("Certainty equivalent, % a year", ascending=False), "Weights = forecast / (risk aversion × variance)", f"Variance of the last 60 periods, weights between {lo:g} and {a['max']:g}. Fee worth paying: gain in certainty equivalent over the mean of the past (Campbell and Thompson).")
    out.fig(lambda: cp.groups(tm[q], {k: 100 * np.cumprod(1 + z / 100) for k, z in X.items()}, "Value of 100", markers=False), "Growth of 100 for this investor")
    out.fig(lambda: cp.groups(tm[q], {k: v for k, v in list(WW.items())[:6]}, "Weight of the asset", markers=False), "Weights over time")
    gg = np.array([1, 2, 3, 5, 8, 12, 20.])
    CE = {}
    for k, f in G.items():
        c = []
        for v in gg:
            f1, f2 = (np.clip(100 * u[q] / (v * np.maximum(v0[q], 1e-12)), lo, a["max"]) * r[q] for u in (f, m0))
            c.append((f1.mean() - v / 200 * f1.var(ddof=1) - f2.mean() + v / 200 * f2.var(ddof=1)) * ann)
        CE[k] = np.array(c)
    out.fig(lambda: cp.groups(gg, CE, "Fee worth paying, % a year", "Risk aversion"), "Value by risk aversion", "Before costs.")
    cb(.7)
    out.tab("Decision on a quantity")
    fr = min(24, max(12, n0 // 4))
    C, O = {}, {}
    m1 = np.array([y[:max(t_ - h + 1, 2)].mean() for t_ in range(n0)])
    for k, f in ({"Mean of the past": m1} | s.F).items():
        O[k], C[k] = ev.stock(y, f, a["cu"], a["co"], fr, h)
    k0 = np.isfinite(C["Mean of the past"])
    pc = {k: (a["cu"] * np.maximum(y - f, 0) + a["co"] * np.maximum(f - y, 0))[k0].mean() for k, f in s.F.items()}
    c0 = C["Mean of the past"][k0].mean()
    t3 = pd.DataFrame([{"Forecast": k, "Mean cost": v[k0].mean(), "Saving against the mean of the past, %": 100 * (1 - v[k0].mean() / c0), "Mean cost when the forecast itself is ordered": pc.get(k, np.nan), "Periods with too little, %": 100 * np.mean((y > O[k])[k0])} for k, v in C.items()]).sort_values("Mean cost")
    out.table(t3, "Stock, reserve or budget", f"Too little costs {a['cu']:g}, too much {a['co']:g} for each unit. The best order is the {100 * a['cu'] / (a['cu'] + a['co']):.0f}% quantile: the forecast plus this quantile of its past errors.")
    v_ = t3.iloc[::-1]
    out.fig(lambda: cp.hbars(list(v_["Forecast"]), v_["Mean cost"].to_numpy(), "Mean cost"), "Mean cost of the decisions")
    ra = np.linspace(.05, .95, 19)
    Z = {k: np.array([ev.stock(y, f, v, 1 - v, fr, h)[1][k0].mean() for v in ra]) for k, f in ({"Mean of the past": m1} | s.F).items()}
    out.fig(lambda: cp.groups(ra, {k: 100 * (1 - v / Z["Mean of the past"]) for k, v in Z.items() if k != "Mean of the past"}, "Saving, %", "Share of the cost of too little"), "Savings for other costs", "Shows for which users each forecast is worth something.")
    w = t.iloc[0]
    out.head().cards({"Dates": n, "Best Sharpe ratio, sign rule": w["Rule"], "Sharpe ratio": w["Sharpe ratio, a year"], "Largest fee worth paying": t2.sort_values("Fee worth paying, % a year").iloc[-1]["Forecast"], "Smallest cost of the quantity": t3.iloc[0]["Forecast"], "Saving, %": t3.iloc[0]["Saving against the mean of the past, %"]})
    out.good(f"For decisions on a quantity {t3.iloc[0]['Forecast']} costs least. The smallest RMSE belongs to {min(s.E, key=lambda k: (s.E[k] ** 2).mean())}: " + ("here accuracy and value agree." if min(s.E, key=lambda k: (s.E[k] ** 2).mean()) == t3.iloc[0]["Forecast"] else "the most accurate forecast is not the most valuable one."))


page("evvalue", "What are the forecasts worth?", "payments", "Direction, sign rule, Sharpe test, certainty equivalent, break-even costs, stock and reserve decisions", "Measures the value of forecasts for decisions, not only the size of their errors.", "Leitch and Tanner (1991); Anatolyev and Gerko (2005); Campbell and Thompson (2008); Ledoit and Wolf (2008); Granger and Pesaran (2000)", "PerformanceAnalytics, rugarch (R)", "forecasts", _o8, _c8, "Compute the value")
