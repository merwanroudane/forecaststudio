"""Threshold regression, regression kink, thresholds with endogenous regressors, thresholds of a quantile."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from scipy import stats
from engine import desc, diag as G, lsq, post as PE, tar as E
from engine.base import ModelError
from ui import plots as pl
from ui.colors import CAT
from ui.kit import Opt, advanced, header, panel, report, run
from ui.report import cell, pval, peq
from . import diagtabs as dg, surf
from .brkkit import build, changing, equation, num, split
from .common import draws_fig, star
from .regkit import HOW, IC, STARS, VCE, coeftab, ctab, data, fitfig, fixed, irfgrid, order, testtab, yx

REG = ["Low", "Middle", "High", "Highest"]


def names(k):
    return {1: ["One regime"], 2: ["Low", "High"], 3: ["Low", "Middle", "High"], 4: ["Lowest", "Low", "High", "Highest"]}[k]


def shade(f, p, t, r, k):
    """Background coloured by regime, runs of the same regime in one rectangle."""
    x = p.time(t)
    g = np.r_[0, np.flatnonzero(np.diff(r)) + 1, len(r)]
    for a, b in zip(g[:-1], g[1:]):
        f.add_vrect(x0=x[a], x1=x[min(b, len(x) - 1)], fillcolor=pl.rgba(CAT[(r[a] + 1) % len(CAT)], .13), line_width=0)
    for i in range(k):
        f.add_scatter(x=[None], y=[None], mode="markers", marker=dict(size=13, symbol="square", color=pl.rgba(CAT[(i + 1) % len(CAT)], .35)), name=names(k)[i] + " regime")
    return f


def tvfig(p, t, q, g, name, r, k):
    f = pl.lines(p.time(t), [q], [name], name)
    for v in np.atleast_1d(g):
        f.add_hline(y=float(v), line=dict(color=pl.main()[2], width=2, dash="dash"))
    shade(f, p, t, r, k)
    return pl.finish(f, 340, True)


def lrfig(P, name, ci=True):
    f = pl.lines(P["x"], [P["lr"]], ["Likelihood ratio"], "Likelihood ratio", name)
    f.add_hline(y=P["cv"], line=dict(color=pl.main()[2], width=1.8, dash="dash"))
    if ci:
        f.add_vrect(x0=P["lo"], x1=P["hi"], fillcolor=pl.rgba(pl.main()[2], .13), line_width=0)
    return f


def scatter(R, y, x, r, k, yn, xn, title, note="", lines=()):
    f = go.Figure()
    for i in range(k):
        f.add_scatter(x=x[r == i], y=y[r == i], mode="markers", marker=dict(size=7, color=CAT[(i + 1) % len(CAT)], opacity=.75), name=names(k)[i] + " regime", hovertemplate="%{x:.4g}, %{y:.4g}")
    for n, a, b, c in lines:
        f.add_scatter(x=a, y=b, mode="lines", line=dict(color=c, width=3), name=n, hoverinfo="skip")
    f.update_xaxes(title_text=xn)
    f.update_yaxes(title_text=yn)
    R.fig(pl.finish(f, 400, True, False), title, note)


# ================================================================ threshold regression
def page_thr():
    header("Threshold regression", "call_split", "The coefficients depend on whether a variable is below or above a threshold, which is estimated: one to three thresholds, tests against linearity and between numbers of regimes, confidence sets, forecasts and responses for threshold autoregressions.",
           "Tong (1990); Hansen (1996, 1999, 2000); Tsay (1989, 1998); Enders and Granger (1998); Koop, Pesaran and Potter (1996)", "threshold, thregress, thtar, thmtar; R package tsDyn")
    p = panel()
    o = Opt("thr", p)
    with st.container(border=True, key="opt_thr"):
        y, xs, c = equation(o, p, 1, need=0, py=1)
        changing(o, c, None, xs)
        c = st.columns([1.8, 1.5, 1.2, 1.7, 1.6])
        qv = o.sel(c[0], "q", "Threshold variable", {"_y": "The dependent variable itself", "_dy": "Change of the dependent variable", "_t": "Best of all candidates"} | {v: v for v in p.vars if v != y}, help="“Best of all candidates” compares the regressors, the dependent variable and its change at each delay.")
        o.sel(c[1], "howq", "It enters as", HOW, off=qv in ("_y", "_dy", "_t"))
        o.sel(c[2], "dm", "Delay", {"auto": "Automatic", "typed": "Typed"})
        o.int(c[3], "d", "Delay typed, or longest delay tried", 4 if p.per in (4, 12) else 2, 0, 24, help="Periods between the threshold variable and its effect. The dependent variable needs at least 1.")
        o.sel(c[4], "m", "Thresholds", {1: "One, two regimes", 2: "Two, three regimes", 3: "Three, four regimes", 0: "Chosen by BIC, up to three", -1: "Chosen by the tests"})
        c = st.columns([1.2, 2, 1, 1.7, 1.7])
        o.num(c[0], "trim", "Smallest regime", .15, .05, .35, step=.05)
        o.sel(c[1], "vce", "Standard errors", VCE, index=1)
        o.int(c[2], "B", "Bootstrap", 299, 99, 5000, step=100)
        o.tog(c[3], "wild", "Errors with changing variance", True, help="Wild bootstrap of the tests, and the correction of the confidence set.")
        o.sel(c[4], "level", "Confidence level", {.9: "90%", .95: "95%", .99: "99%"}, index=1)
        fixed(o, p, [y] + xs)
        dg.options(o, 200)

    def go_(cb):
        x = o.val
        qv = x["q"]
        ex = [qv] if qv not in ("_y", "_dy", "_t") and qv != x["y"] and qv not in x["x"] else []
        dmax = x["d"]
        z = build(p, x, ex, lead=dmax + 1 if qv in ("_dy", "_t") else dmax)
        at, Y, S = z["at"], z["y"], z["S"]
        n = len(Y)
        lag = lambda v, d: v[at - d]
        dy = np.r_[np.nan, np.diff(z["D"][:, 0])]
        src = {}
        if qv == "_t":
            src = {z["N"][0]: (S[x["y"]], 1), "Change of " + z["N"][0]: (dy, 1)} | {z["SN"][v]: (S[v], 0) for v in x["x"]}
        elif qv in ("_y", "_dy"):
            src = {z["N"][0] if qv == "_y" else "Change of " + z["N"][0]: (S[x["y"]] if qv == "_y" else dy, 1)}
        else:
            src = {z["SN"][qv]: (S[qv], 0)}
        a, b = split(z, x["chg"])
        X, W0 = z["Z"][:, a], z["Z"][:, b]
        rows, best = [], None
        for nm, (v, mn) in src.items():
            for d in ([max(x["d"], mn)] if x["dm"] == "typed" else range(mn, max(dmax, mn) + 1)):
                if d > at[0]:
                    continue
                q = lag(v, d)
                if not np.isfinite(q).all():
                    continue
                try:
                    T = E.Threshold(Y, X, W0, q, x["trim"])
                    s = T.search(1)[1]
                except ModelError:
                    continue
                rows.append((nm, d, float(T.value(T.search(1)[0])[0]), s, n * np.log(s / n)))
                if best is None or s < best[0]:
                    best = s, nm, d, T, q
        if best is None:
            raise ModelError("No threshold variable allows two regimes with this smallest share of periods.")
        _, qn, d, T, q = best
        z |= dict(a=a, b=b, T=T, q=q, qn=qn + (f", {d} period{'s' if d > 1 else ''} before" if d else ""), d=d, rows=rows, pre=PE.orders(z["N"], z["D"]))
        selfe = None
        own = list(z["own"])
        if (qn == z["N"][0] and d >= 1 and not x["x"] and x["py"] and not b and len(a) == int(z["con"]) + x["py"]):
            selfe = dict(p=x["py"], d=d, con=int(z["con"]), y0=z["D"][at[0] - max(x["py"], d):at[0], 0])
        z["selfe"] = selfe
        cb(.1)
        z["sup"] = T.suptest(max(x["B"], 499), x["wild"])
        z["tests"] = E.regimes(T, 2 if n > 60 else 1, x["B"], x["wild"], 1, selfe, lambda v: cb(.2 + .5 * v))
        ic = []
        for m in range(4):
            try:
                s = T.s0 if m == 0 else T.search(m)[1]
            except ModelError:
                break
            k = (m + 1) * len(a) + len(b)
            ic.append((m, s, k + m, n * np.log(s / n) + 2 * (k + m), n * np.log(s / n) + np.log(n) * (k + m), n * np.log(s / n) + 2 * np.log(np.log(n)) * (k + m)))
        z["ic"] = ic
        m = x["m"]
        if m == 0:
            m = max(1, min(ic, key=lambda v: v[4])[0])
        elif m == -1:
            P = {(v["a"], v["b"]): v["p"] for v in z["tests"]}
            m = 2 if P.get((0, 1), 1) < .05 and P.get((1, 2), 1) < .05 or P.get((0, 1), 1) >= .05 and P.get((0, 2), 1) < .05 else 1
        nm = z["nm"]
        L, g, r = T.fit(m, [nm[i] for i in a], [nm[i] for i in b], x["vce"])
        L.names = [f"{nm[i]} · {names(m + 1)[j].lower()}" for j in range(m + 1) for i in a] + [nm[i] for i in b]
        z |= dict(m=m, ls=L, g=g, r=r, prof=[T.profile(m, j, x["wild"], x["level"]) for j in range(m)], one=lsq.LS(Y, z["Z"], nm, x["vce"]))
        try:
            z["wide"] = T.wide(m, [""] * len(a), [""] * len(b), x["vce"], x["level"])
        except (ModelError, np.linalg.LinAlgError):
            z["wide"] = None
        z["tsay"] = E.tsay(Y, z["Z"], q)
        z["bd"] = dg.compute(G.plain(L), x, cb)
        return z
    r = run(o, go_, "Estimate the thresholds")
    if not r:
        return
    z, x = r["out"], r["val"]
    m, L, g, rg, T = z["m"], z["ls"], z["g"], z["r"], z["T"]
    n, K = L.n, z["m"] + 1
    nk = names(K)
    R = report(o, r, "Threshold regression")
    p1 = z["tests"][0]["p"]
    R.cards({"Periods": str(n), "Threshold variable": z["qn"], "Thresholds": ", ".join(cell(v, 4) for v in g), "p-value, no threshold": pval(p1), "R²": cell(L.r2, 4), "R², one regime": cell(z["one"].r2, 4), "Share in the low regime": f"{100 * np.mean(rg == 0):.0f}%"})
    tabs = ["Tests", "Thresholds", "Regimes", "Threshold variable and delay", "Number of regimes"] + (["Forecasts and responses"] if z["selfe"] else ["Forecasts"]) + ["Residual tests", "Order of integration"]
    W = dict(zip(tabs, st.tabs(tabs)))
    tn, yn = z["qn"], z["N"][0]
    xx = p.time(z["tm"])
    with W["Tests"]:
        S = z["sup"]
        testtab(R, [(a, b, c, "one regime") for a, b, c, _ in S[0]] + [("Arranged regression (Tsay)", z["tsay"][0], z["tsay"][1], "one regime")], "Is there a threshold?", STARS + " The threshold does not exist under the null hypothesis, so the p-values of the first three tests are simulated (Hansen 1996). Tsay's test needs no simulation.")
        W3 = {(0, 1): "One regime against two", (0, 2): "One regime against three", (1, 2): "Two regimes against three"}
        d = pd.DataFrame([{"Test": W3[a["a"], a["b"]], "F": cell(a["F"], 3) + star(a["p"]), "Bootstrap p-value": pval(a["p"]), "10% critical value": a["cv"][0], "5% critical value": a["cv"][1], "1% critical value": a["cv"][2]} for a in z["tests"]])
        R.table(d, "How many regimes?", "Hansen (1999), samples built " + ("recursively from the estimated autoregression" if z["selfe"] else "with the regressors held fixed") + (", wild errors." if x["wild"] else ", residuals drawn at random."))
        f = pl.lines(S[1], [S[2]], ["LM"], "LM statistic", tn)
        f.add_hline(y=S[0][0][3], line=dict(color=pl.main()[2], dash="dash", width=1.8))
        R.fig(f, "Test statistic at each possible threshold", "Dashed: 5% critical value of the largest one.")
        surf.two_thresholds(R, z["y"], z["Z"], z["a"], z["b"], z["q"], x["trim"], tn)
        R.fig(draws_fig([(W3[a["a"], a["b"]], a["draws"], a["F"], a["cv"][1]) for a in z["tests"]]), "Bootstrap distributions of the F statistics", "Dashed: 5% critical value. Solid: the statistic of the data.")
    with W["Thresholds"]:
        d = pd.DataFrame([{"Threshold": i + 1, "Estimate": g[i], f"{100 * x['level']:.0f}% set, from": P["lo"], "to": P["hi"], "Share of periods below, %": 100 * np.mean(z["q"] <= g[i]), "Correction for changing variance": P["eta"]} for i, P in enumerate(z["prof"])])
        R.table(d, "Estimated thresholds", "Confidence set of Hansen (2000): all values whose likelihood ratio is below the critical value." + ("" if all(P["joined"] for P in z["prof"]) else " The set has gaps, visible in the figure."))
        for i, P in enumerate(z["prof"]):
            R.fig(lrfig(P, tn), f"Likelihood ratio, threshold {i + 1}" if m > 1 else "Likelihood ratio of each threshold", "Dashed: critical value. Shaded: the confidence set.", data=pd.DataFrame({"Threshold": P["x"], "Likelihood ratio": P["lr"]}))
        R.fig(tvfig(p, z["tm"], z["q"], g, tn, rg, K), "Threshold variable, thresholds and regimes")
    with W["Regimes"]:
        coeftab(R, L.names, L.b, L.se, "Estimates by regime", f"Standard errors: {VCE[x['vce']][0].lower()}{VCE[x['vce']][1:]}. The thresholds are taken as known, which is justified in large samples.", df=L.df, level=x["level"])
        k = len(z["a"])
        if z["wide"]:
            R.table(pd.DataFrame({"Term": L.names, "Estimate": L.b, "Lower": z["wide"][0], "Upper": z["wide"][1]}), f"{100 * x['level']:.0f}% intervals that also count the uncertainty of the threshold", "Union of the intervals over an 80% confidence set of the threshold (Hansen 2000).")
        rows = []
        for j in range(m):
            for i in range(k):
                u, w = j * k + i, (j + 1) * k + i
                s = np.sqrt(max(L.V[u, u] + L.V[w, w] - 2 * L.V[u, w], 1e-300))
                rows.append((f"{z['nm'][z['a'][i]]}: {nk[j].lower()} and {nk[j + 1].lower()} regime", (L.b[w] - L.b[u]) / s, 2 * stats.t.sf(abs(L.b[w] - L.b[u]) / s, L.df), "equal coefficients"))
        testtab(R, rows, "Do the coefficients differ between regimes?", STARS)
        y = z["y"]
        rr = []
        for j in range(K):
            w = rg == j
            u = np.diff(np.r_[0, w.astype(int), 0])
            ln = np.flatnonzero(u == -1) - np.flatnonzero(u == 1)
            c = L.b[j * k:(j + 1) * k]
            v = {}
            if z["own"] and all(i in z["a"] for i in z["own"]):
                s = sum(c[z["a"].index(i)] for i in z["own"])
                v["Persistence"] = s
                if z["con"] and not x["x"] and 0 in z["a"] and abs(1 - s) > 1e-8:
                    v["Level where it settles"] = c[z["a"].index(0)] / (1 - s)
            rr.append({"Regime": nk[j], "Periods": int(w.sum()), "Share, %": 100 * w.mean(), "Mean of " + yn: y[w].mean(), "Standard deviation": y[w].std(ddof=1), "Error standard deviation": L.e[w].std(), "Mean length of a stay": ln.mean(), **v})
        R.table(pd.DataFrame(rr), "The regimes", "Persistence is the sum of the coefficients of the lagged dependent variable; a sum of one or more in the outer regimes means an explosive or random walk regime.")
        P = np.array([[np.sum((rg[:-1] == i) & (rg[1:] == j)) / max(np.sum(rg[:-1] == i), 1) for j in range(K)] for i in range(K)])
        c1, c2 = st.columns(2)
        with c1:
            R.fig(pl.heat(P, nk, nk, "Probability", 0, 1, xtitle="Next period", ytitle="This period"), "Moves between regimes")
        with c2:
            f = go.Figure()
            for j in range(K):
                b, s = L.b[j * k:(j + 1) * k], L.se[j * k:(j + 1) * k]
                f.add_scatter(x=b, y=[z["nm"][i] for i in z["a"]], mode="markers", marker=dict(size=10, color=CAT[(j + 1) % len(CAT)]), error_x=dict(type="data", array=1.96 * s, thickness=1.8), name=nk[j], hovertemplate="%{y}: %{x:.4g}")
            f.add_vline(x=0, line=dict(color="#8a7a5c", width=1))
            f.update_yaxes(autorange="reversed", type="category", automargin=True)
            R.fig(pl.finish(f, 330, True, False), "Coefficients by regime, 95% intervals")
        f = fitfig(p, z["tm"], y, L.fit, yn)
        shade(f, p, z["tm"], rg, K)
        R.fig(f, "Observed and fitted values with the regimes", data=pd.DataFrame({"Period": [p.tlab(a) for a in z["tm"]], "Observed": y, "Fitted": L.fit, "Regime": [nk[i] for i in rg], "Threshold variable": z["q"]}))
        v = [i for i in z["a"] if np.ptp(z["Z"][:, i]) > 0]
        if v:
            i = st.selectbox("Regressor to draw", v, format_func=lambda i: z["nm"][i], key=o.k("sc"), persist_state="session") if len(v) > 1 else v[0]
            X = z["Z"][:, i]
            ls = []
            for j in range(K):
                w = rg == j
                a = np.linspace(X[w].min(), X[w].max(), 2)
                b = L.b[j * k + z["a"].index(i)]
                ls.append((f"Slope, {nk[j].lower()}", a, (y[w] - b * X[w]).mean() + b * a, CAT[(j + 1) % len(CAT)]))
            scatter(R, y, X, rg, K, yn, z["nm"][i], "Relation in each regime", "Lines: slope of the regime, the other regressors at their means of the regime.", ls)
    with W["Threshold variable and delay"]:
        d = pd.DataFrame(z["rows"], columns=["Threshold variable", "Delay", "Threshold", "Sum of squares", "n·ln(σ²)"]).sort_values("Sum of squares")
        R.table(d, "Candidates with one threshold", "The candidate with the smallest sum of squares is used.")
        if len(d) > 1:
            d["l"] = d["Threshold variable"] + ", delay " + d["Delay"].astype(str)
            d = d.head(20)
            f = go.Figure(go.Bar(x=100 * (1 - d["Sum of squares"] / T.s0), y=d["l"], orientation="h", marker_color=[pl.main()[2]] + [pl.main()[0]] * (len(d) - 1), hovertemplate="%{y}: %{x:.2f}%<extra></extra>"))
            f.update_xaxes(title_text="Fall of the sum of squares against one regime, %")
            f.update_yaxes(autorange="reversed", type="category", automargin=True)
            R.fig(pl.finish(f, 120 + 26 * len(d), unified=False), "Gain of each candidate")
    with W["Number of regimes"]:
        d = pd.DataFrame(z["ic"], columns=["Thresholds", "Sum of squares", "Parameters", "AIC", "BIC", "Hannan-Quinn"])
        s = d.astype(object)
        for c in ("AIC", "BIC", "Hannan-Quinn"):
            s[c] = [cell(v, 3) + (" ◄" if v == d[c].min() else "") for v in d[c]]
        R.table(s, "Criteria by number of thresholds", "◄ smallest value. Each threshold counts as one parameter; BIC still tends to choose too many regimes, so read it with the tests.", numbers=d)
        f = go.Figure()
        for j, c in enumerate(("AIC", "BIC", "Hannan-Quinn")):
            f.add_scatter(x=d["Thresholds"], y=d[c], mode="lines+markers", name=c, line=dict(color=CAT[j], width=2.2), marker=dict(size=9), hovertemplate="%{y:.4g}")
        f.update_xaxes(title_text="Thresholds", dtick=1)
        R.fig(pl.finish(f, 320, True), "Criteria")
        rr = []
        for i in range(1, len(d)):
            c = T.search(i)[0]
            v = np.diff(np.r_[0, c, n])
            rr.append({"Thresholds": i, "Values": ", ".join(cell(a, 4) for a in T.value(c)), "Periods in each regime": ", ".join(map(str, v))})
        R.table(pd.DataFrame(rr), "Best thresholds for each number")
    with W[tabs[5]]:
        if z["selfe"]:
            dynamics(o, R, p, z, x, L.b.reshape(K, -1), g, L.e, rg, nk, kind=0)
        out_of_sample(o, R, p, z, x)
    with W["Residual tests"]:
        dg.tabs(R, L, p, z["tm"], z["bd"])
    with W["Order of integration"]:
        order(R, z, p, z["N"], z["D"], z["t"])


def dynamics(o, R, p, z, x, b, g, e, rg, nk, kind=0, gam=1., sc=1.):
    """Simulated forecasts, generalised responses and the path without shocks, for a model whose only regressors are own lags."""
    s = z["selfe"]
    c = st.columns(3)
    H = c[0].slider("Periods ahead", 4, 60, 12 if p.per != 1 else 8, key=o.k("H"))
    sz = c[1].slider("Size of the change, standard deviations of the errors", .5, 4., 1., .5, key=o.k("sz"))
    if not s["con"]:
        b = np.column_stack([np.zeros(len(b)), b])
    Y = z["D"][:, 0]
    L = max(s["p"], s["d"])
    h = np.array([Y[i - L:i] for i in z["at"]])
    e = e - e.mean()
    g = np.atleast_1d(np.asarray(g, float))
    S = E.simulate(b, g, e, Y[-L:], H, 4000, s["d"], 1, 0., kind, gam, sc)
    q = np.quantile(S, [.025, .1, .25, .5, .75, .9, .975], axis=0)
    k = min(len(Y), max(40, 3 * H))
    t0 = z["t"][-1]
    fut = p.time(np.arange(t0 + 1, t0 + 1 + H))
    R.fig(pl.fan(p.time(z["t"][-k:]), Y[-k:], fut, [(q[0], q[6], "95%"), (q[1], q[5], "80%"), (q[2], q[4], "50%")], q[3], ytitle=z["N"][0]), "Forecasts", "4,000 simulated paths of the estimated model: the forecast of a nonlinear model is not found by repeating the one-step formula.", data=pd.DataFrame({"Period": [p.tlab(t0 + i) for i in range(1, H + 1)], "Mean": S.mean(0), "Median": q[3], "2.5%": q[0], "97.5%": q[6]}))
    R.table(pd.DataFrame({"Period": [p.tlab(t0 + i) for i in range(1, H + 1)], "Mean": S.mean(0), "Median": q[3], "10%": q[1], "90%": q[5], "2.5%": q[0], "97.5%": q[6]}), "Forecasts")
    v = sz * e.std()
    Q = E.girf(b, g, e, h, rg, s["d"], H, [v, -v], 200, kind, gam, sc)
    its = []
    for i in np.unique(rg):
        a, c_ = Q[int(i), float(v)], Q[int(i), float(-v)]
        its.append((f"{nk[int(i)]} regime", np.arange(H), a.mean(0), np.quantile(a, .1, 0), np.quantile(a, .9, 0), {"Fall, sign reversed": -c_.mean(0)}))
    irfgrid(R, its, "Generalised responses by starting regime", f"Koop, Pesaran and Potter (1996). Effect of a rise of {sz:g} standard deviations of the errors, mean over the histories of each regime; band: 10 to 90% of the histories. Dashed: a fall of the same size with its sign reversed; a gap between the lines is asymmetry.", nc=2)
    zero = np.zeros(1)
    f = go.Figure()
    for j, y0 in enumerate(np.quantile(Y, [.02, .25, .5, .75, .98])):
        S0 = E.simulate(b, g, zero, np.full(L, y0), 60, 1, s["d"], 1, 0., kind, gam, sc)[0]
        f.add_scatter(y=np.r_[y0, S0], mode="lines", line=dict(color=CAT[j % len(CAT)], width=2.2), name=f"from {y0:.3g}", hovertemplate="%{y:.4g}")
    for v in g:
        f.add_hline(y=float(v), line=dict(color="#8a7a5c", dash="dash", width=1.2))
    f.update_xaxes(title_text="Periods")
    f.update_yaxes(title_text=z["N"][0])
    R.fig(pl.finish(f, 340, True), "Where the model goes without shocks", "Dashed: thresholds. Paths that end at different levels show several resting points; paths that keep turning show a cycle.")


def out_of_sample(o, R, p, z, x, fit=None):
    """One-step forecasts at the end of the sample from coefficients of the earlier part, against one regime."""
    n = len(z["y"])
    H = st.slider("Periods left out at the end", 1, max(2, min(n // 4, 60)), max(1, min(12, n // 6)), key=o.k("oos"))
    a, b, m = z["a"], z["b"], z.get("m", 1)
    k = n - H
    try:
        if fit:
            f1 = fit(k)
        else:
            T = E.Threshold(z["y"][:k], z["Z"][:k][:, a], z["Z"][:k][:, b], z["q"][:k], x["trim"])
            gg = T.value(T.search(m)[0])
            c = lsq.LS(z["y"][:k], T.design(gg, [""] * len(a), [""] * len(b))[0], [""] * ((m + 1) * len(a) + len(b))).b
            T.q = z["q"]
            T.X, T.W = z["Z"][:, a], z["Z"][:, b]
            f1 = (T.design(gg, [""] * len(a), [""] * len(b))[0] @ c)[k:]
    except (ModelError, np.linalg.LinAlgError):
        st.info("Without these periods the model cannot be estimated. Choose fewer periods.")
        return
    y = z["y"][k:]
    f0 = z["Z"][k:] @ np.linalg.lstsq(z["Z"][:k], z["y"][:k], rcond=None)[0]
    E1, E0 = y - f1, y - f0
    q = lambda v: (v.mean(), np.abs(v).mean(), np.sqrt((v ** 2).mean()))
    d = pd.DataFrame([("With regimes", *q(E1)), ("One regime", *q(E0))], columns=["Model", "Mean error", "Mean absolute error", "Root mean squared error"])
    note = "One-step forecasts with the coefficients of the earlier part and the observed regressors."
    if H > 4:
        w = E0 ** 2 - E1 ** 2
        t = w.mean() / (w.std(ddof=1) / np.sqrt(H))
        note += f" Diebold-Mariano: {t:.3f}, p {peq(2 * stats.t.sf(abs(t), H - 1))}; positive values favour the model with regimes."
    R.table(d, "Accuracy at the end of the sample", note)
    xx = p.time(z["tm"])
    s = max(0, k - 4 * H)
    f = pl.lines(xx[s:], [z["y"][s:]], [z["N"][0]], z["N"][0], colors=[pl.INK])
    f.add_scatter(x=xx[k:], y=f1, mode="lines+markers", line=dict(color=pl.main()[0], width=2.4), name="With regimes", hovertemplate="%{y:.4g}")
    f.add_scatter(x=xx[k:], y=f0, mode="lines+markers", line=dict(color=pl.main()[2], width=2, dash="dash"), name="One regime", hovertemplate="%{y:.4g}")
    R.fig(pl.finish(f, 360, True), "One-step forecasts of the periods left out")


# ================================================================ kink
def page_kink():
    header("Regression kink and segments", "show_chart", "The line has one or several points where its slope changes, without a jump: tests for a change, the points with intervals, slopes of every segment.",
           "Hansen (2017); Muggeo (2003, 2016); Davies (1987, 2002); Kim, Fay, Feuer and Midthune (2000)", "thkink; R package segmented")
    from engine import star as SG
    p = panel()
    o = Opt("seg", p)
    with st.container(border=True, key="opt_seg"):
        y, xs, c = equation(o, p, 1, need=0)
        o.sel(c, "kx", "Variable whose slope changes", ["Time"] + xs, index=1 if xs else 0, help="With time, the result is a trend with points of change.")
        c = st.columns([1.6, 1.2, 1.2, 1.2, 1.9])
        kk = o.sel(c[0], "K", "Points of change", {0: "Chosen by BIC", -1: "Chosen by the tests", **{i: str(i) for i in range(1, 7)}})
        o.int(c[1], "Kmax", "Most points", 4, 1, 8, off=kk > 0)
        o.num(c[2], "trim", "Trimming", .1, .03, .3, step=.05)
        o.int(c[3], "B", "Bootstrap", 499, 99, 5000, step=100)
        o.tog(c[4], "rob", "Errors with changing variance", True)
        fixed(o, p, [y] + xs)
        dg.options(o, 200)

    def go_(cb):
        x = o.val
        z = build(p, x)
        n = len(z["y"])
        if x["kx"] == "Time":
            if "Trend" in z["nm"]:
                raise ModelError("The trend is already the variable whose slope changes. Choose “Constant” as the deterministic term.")
            v, W, vn, wn = np.arange(1, n + 1.), z["Z"], "Time", z["nm"]
        else:
            j = z["cat"][x["kx"]][0]
            v, W, vn, wn = z["Z"][:, j], np.delete(z["Z"], j, 1), z["nm"][j], [a for i, a in enumerate(z["nm"]) if i != j]
        Y = z["y"]
        F, sq = {}, []
        mx = min(x["K"], 8) if x["K"] > 0 else x["Kmax"]
        U = None
        for k in range(1, mx + 1):
            try:
                sq.append(SG.davies(Y, v, W, 10, U))
                F[k] = SG.segmented(Y, v, W, k, robust=x["rob"])
            except (ModelError, np.linalg.LinAlgError):
                break
            U = F[k]["U"]
            cb(.6 * k / mx)
        if not F:
            raise ModelError("No point of change can be estimated: the variable has too few different values.")
        l0 = lsq.LS(Y, np.column_stack([v, W]), [vn] + wn)
        ic = [(0, l0.ssr, n * np.log(l0.ssr / n) + 2 * (l0.k + 1), n * np.log(l0.ssr / n) + np.log(n) * (l0.k + 1), 0)] + [(k, f["ssr"], f["aic"], f["bic"], 0) for k, f in F.items()]
        K = x["K"] if x["K"] > 0 else max(1, min(ic, key=lambda a: a[3])[0]) if x["K"] == 0 else max(1, next((i for i, a in enumerate(sq) if a["p"] > .05), len(sq)))
        K = min(K, max(F))
        z |= dict(F=F, sq=sq, ic=ic, K=K, v=v, W=W, vn=vn, wn=wn, l0=l0, pre=PE.orders(z["N"], z["D"]), kink=E.kink(Y, v, W, x["trim"], x["B"], robust=x["rob"]))
        f = F[K]
        z["ls"] = lsq.LS(Y, np.column_stack([v, W, f["U"]]), [vn] + wn + [f"Change of slope {i + 1}" for i in range(K)], "hc1" if x["rob"] else "ols")
        z["bd"] = dg.compute(G.plain(z["ls"]), x, cb)
        return z
    r = run(o, go_, "Find the points of change")
    if not r:
        return
    z, x = r["out"], r["val"]
    f, K, k1, v = z["F"][z["K"]], z["K"], z["kink"], z["v"]
    tm = x["kx"] == "Time"
    n = len(v)
    lab = (lambda a: p.tlab(z["tm"][int(np.clip(round(a), 1, n)) - 1])) if tm else (lambda a: cell(a, 4))
    R = report(o, r, "Regression kink and segments")
    R.cards({"Periods": str(n), "Points of change": str(K), "At": ", ".join(lab(a) for a in f["p"]), "p-value, no change": pval(k1["p"]), "R²": cell(f["r2"], 4), "R², one line": cell(z["l0"].r2, 4)})
    T = ["Tests", "Segments", "Regression kink", "Number of points", "Residual tests", "Order of integration"]
    W = dict(zip(T, st.tabs(T)))
    with W["Tests"]:
        q = z["sq"][0]
        testtab(R, [("Davies (1987, 2002)", q["stat"], q["p"], "one slope"), ("Score test (Muggeo 2016)", *q["score"], "one slope"), ("Regression kink, bootstrap (Hansen 2017)", k1["F"], k1["p"], "one slope")], "Does the slope change?", STARS + " The point of change does not exist under the null hypothesis: Davies gives an upper bound of the p-value, Hansen simulates it.")
        R.table(pd.DataFrame([{"Test": f"{i} against {i + 1} point{'s' if i else ''}", "Statistic": cell(a["stat"], 3) + star(a["p"]), "p-value": pval(a["p"]), "Largest at": lab(a["at"])} for i, a in enumerate(z["sq"])]), "One more point?", "Davies test of an additional change of slope, given the points already found.")
        R.fig(draws_fig([("Regression kink", k1["draws"], k1["F"], float(np.quantile(k1["draws"], .95)))]), "Bootstrap distribution of the kink test", "Dashed: 5% critical value.")
    with W["Segments"]:
        R.table(pd.DataFrame([{"Point": i + 1, "Estimate": lab(a), "Standard error": s, "95% interval": f"{lab(l)} to {lab(h)}"} for i, (a, s, l, h) in enumerate(zip(f["p"], f["pse"], f["plo"], f["phi"]))]), "Points of change", "Linearised standard errors (Muggeo 2003)" + (", in periods." if tm else "."))
        g = [v.min(), *f["p"], v.max()]
        A, B = ctab([f"{lab(a)} to {lab(b)}" for a, b in zip(g[:-1], g[1:])], f["slope"], f["sse"], df=f["df"], first="Segment")
        R.table(A, f"Slope of {z['vn'].lower() if tm else z['vn']} in each segment", STARS, numbers=B)
        o_ = np.argsort(v)
        w = z["ls"].Z
        base = f["b"][0] * v + f["U"] @ f["b"][-K:]
        c0 = float((z["y"] - base).mean())
        J = [0] + list(range(w.shape[1] - K, w.shape[1]))
        fg = go.Figure()
        xx = p.time(z["tm"]) if tm else v
        part = z["y"] - (z["W"] - z["W"].mean(0)) @ f["b"][1:1 + z["W"].shape[1]]
        fg.add_scatter(x=xx, y=part, mode="lines" if tm else "markers", line=dict(color=pl.INK, width=1.2), marker=dict(size=6, color=pl.main()[0], opacity=.5), name=z["N"][0] + (", other regressors at their means" if len(z["wn"]) > 1 else ""), hovertemplate="%{y:.4g}")
        fg.add_scatter(x=xx[o_], y=(base + c0)[o_], mode="lines", line=dict(color=pl.main()[2], width=3.2), name="Segments", hovertemplate="%{y:.4g}")
        for a, l, h in zip(f["p"], f["plo"], f["phi"]):
            if tm:
                q = p.time(z["tm"][np.clip([int(round(l)) - 1, int(round(h)) - 1], 0, n - 1)])
                fg.add_vrect(x0=q[0], x1=q[1], fillcolor=pl.rgba(pl.main()[2], .12), line_width=0)
            else:
                fg.add_vrect(x0=max(l, v.min()), x1=min(h, v.max()), fillcolor=pl.rgba(pl.main()[2], .12), line_width=0)
                fg.add_vline(x=a, line=dict(color="#8a7a5c", dash="dash", width=1.3))
        fg.update_xaxes(title_text="" if tm else z["vn"])
        fg.update_yaxes(title_text=z["N"][0])
        R.fig(pl.finish(fg, 420, True, False), "The segments", "Shaded: 95% intervals of the points.")
        coeftab(R, [z["vn"]] + z["wn"] + [f"Change of slope at point {i + 1}" for i in range(K)], f["b"], f["se"], "All coefficients", "Standard errors count the uncertainty of the points.", df=f["df"])
    with W["Regression kink"]:
        nm = [f"Slope below the kink", "Slope above the kink"] + z["wn"] + ["Kink"]
        coeftab(R, nm, np.r_[k1["b"], k1["c"]], k1["se"], "One kink (Hansen 2017)", df=k1["df"])
        R.table(pd.DataFrame([{"Kink": lab(k1["c"]), "95% interval, bootstrap": f"{lab(k1['lo'])} to {lab(k1['hi'])}", "Critical value, bootstrap": k1["cv"], "χ²(1) critical value": k1["chi"], "R²": k1["r2"]}]), "The kink and its confidence interval")
        fg = pl.lines(p.time(z["tm"][np.clip(k1["g"].round().astype(int), 1, n) - 1]) if tm else k1["g"], [k1["lr"]], ["Statistic"], "Statistic", "" if tm else z["vn"])
        fg.add_hline(y=k1["cv"], line=dict(color=pl.main()[2], dash="dash", width=1.8))
        R.fig(fg, "Statistic of each possible kink", "Dashed: bootstrap critical value. The values below it form the interval.")
    with W["Number of points"]:
        d = pd.DataFrame([a[:4] for a in z["ic"]], columns=["Points", "Sum of squares", "AIC", "BIC"])
        s = d.astype(object)
        for c in ("AIC", "BIC"):
            s[c] = [cell(a, 3) + (" ◄" if a == d[c].min() else "") for a in d[c]]
        s["Points estimated"] = [""] + [", ".join(lab(a) for a in q["p"]) for q in z["F"].values()]
        R.table(s, "Criteria by number of points", "◄ smallest value.", numbers=d)
        fg = go.Figure()
        for j, c in enumerate(("AIC", "BIC")):
            fg.add_scatter(x=d["Points"], y=d[c], mode="lines+markers", name=c, line=dict(color=CAT[j], width=2.2), marker=dict(size=9), hovertemplate="%{y:.4g}")
        fg.update_xaxes(title_text="Points of change", dtick=1)
        R.fig(pl.finish(fg, 320, True), "Criteria")
    with W["Residual tests"]:
        dg.tabs(R, z["ls"], p, z["tm"], z["bd"])
    with W["Order of integration"]:
        order(R, z, p, z["N"], z["D"], z["t"])


# ================================================================ endogenous regressors
def page_iv():
    header("Threshold with instruments", "alt_route", "Threshold regression when some regressors, or the threshold variable itself, are endogenous: two regimes estimated by two-stage least squares and efficient moments.",
           "Caner and Hansen (2004); Kourtellos, Stengos and Tan (2016)", "thivreg, thendog")
    p = panel()
    o = Opt("thriv", p)
    with st.container(border=True, key="opt_thriv"):
        y, xs, c = equation(o, p, 1, need=0)
        rest = [v for v in p.vars if v != y and v not in xs]
        en = o.multi(c, "endo", "Endogenous regressors", rest, rest[:1], mx=4)
        c = st.columns([2.4, 1.2, 2, 1.4])
        iv = o.multi(c[0], "iv", "Instruments: other series", [v for v in rest if v not in en], [])
        o.int(c[1], "ivl", "Lags of the endogenous", 2, 0, 12, help="Past values of the endogenous regressors used as instruments.")
        qv = o.sel(c[2], "q", "Threshold variable", {v: v for v in xs + en + [v for v in rest if v not in en]} | {"_y": "Dependent variable, one period before"})
        o.int(c[3], "d", "Delay", 0, 0, 24, off=qv == "_y")
        c = st.columns([1.3, 2.2, 2.2, 1.5])
        o.num(c[0], "trim", "Smallest regime", .15, .05, .35, step=.05)
        o.tog(c[1], "qend", "The threshold variable is endogenous too", False, help="Adds the bias terms of Kourtellos, Stengos and Tan (2016).")
        o.tog(c[2], "split", "The first stage also has a threshold", False, off=len(en) != 1)
        o.sel(c[3], "level", "Confidence level", {.9: "90%", .95: "95%", .99: "99%"}, index=1)
        fixed(o, p, [y] + xs + en)
    if not en:
        st.warning("Choose at least one endogenous regressor, or use the page “Threshold regression”.")
        return
    if len(iv) + len(en) * o.val["ivl"] < len(en):
        st.warning("Choose at least as many instruments as endogenous regressors.")
        return

    def go_(cb):
        x = o.val
        ex = list(x["endo"]) + list(x["iv"]) + ([x["q"]] if x["q"] != "_y" else [])
        z = build(p, x | {"howq": x["how"]}, ex, lead=max(x["ivl"], x["d"], 1))
        at = z["at"]
        En = np.column_stack([z["S"][v][at] for v in x["endo"]])
        Iv = np.column_stack([z["S"][v][at] for v in x["iv"]] + [z["S"][v][at - j] for v in x["endo"] for j in range(1, x["ivl"] + 1)])
        q = z["S"][x["y"]][at - 1] if x["q"] == "_y" else z["S"][x["q"]][at - x["d"]]
        inn = [z["SN"][v] for v in x["iv"]] + [f"{z['SN'][v]}, lag {j}" for v in x["endo"] for j in range(1, x["ivl"] + 1)]
        I = E.ivthreshold(z["y"], z["Z"], En, Iv, q, x["trim"], x["qend"], x["split"] and len(x["endo"]) == 1, x["level"])
        z |= dict(I=I, En=En, Iv=Iv, q=q, inn=inn, nx=z["nm"] + [z["SN"][v] for v in x["endo"]], pre=PE.orders(z["N"], z["D"]), qn=(z["N"][0] + ", one period before") if x["q"] == "_y" else z["SN"][x["q"]] + (f", {x['d']} before" if x["d"] else ""))
        z["ols"] = E.Threshold(z["y"], np.column_stack([z["Z"], En]), np.zeros((len(q), 0)), q, x["trim"])
        z["olsf"] = z["ols"].fit(1, z["nx"], [], "hc1")
        z["iv0"] = E._tsls(z["y"], np.column_stack([z["Z"], En]), np.column_stack([z["Z"], Iv]))
        return z
    r = run(o, go_, "Estimate the two regimes")
    if not r:
        return
    z, x = r["out"], r["val"]
    I = z["I"]
    lo, n = I["lo"], len(z["y"])
    R = report(o, r, "Threshold with instruments")
    w = I["wald"]
    R.cards({"Periods": str(n), "Threshold variable": z["qn"], "Threshold": cell(I["g"], 4), f"{100 * x['level']:.0f}% set": f"{cell(I['prof']['lo'], 4)} to {cell(I['prof']['hi'], 4)}", "Low regime": f"{lo.sum()} periods", "High regime": f"{(~lo).sum()} periods", "p-value, equal regimes": pval(w[2])})
    T = ["Estimates", "Threshold", "Instruments", "Without instruments", "Order of integration"]
    W = dict(zip(T, st.tabs(T)))
    k = len(z["nx"])
    nl = z["nx"] + (["Bias correction"] if I["lam"] else [])
    with W["Estimates"]:
        b = np.r_[I["fits"][0][0], I["fits"][1][0]]
        se = np.r_[np.sqrt(np.diag(I["fits"][0][1])), np.sqrt(np.diag(I["fits"][1][1]))]
        coeftab(R, [f"{a} · {h}" for h in ("low", "high") for a in nl], b, se, "Estimates by regime", "Efficient moments, robust to changing variance. The threshold is taken as known.", level=x["level"])
        rows = []
        m = len(nl)
        for i in range(k):
            s = np.hypot(se[i], se[m + i])
            rows.append((z["nx"][i], (b[m + i] - b[i]) / s, 2 * stats.norm.sf(abs(b[m + i] - b[i]) / s), "same coefficient in both regimes"))
        testtab(R, rows + [("All coefficients", w[0], w[2], "same coefficients in both regimes")], "Differences between the regimes", STARS + " Given the threshold; for a test of no threshold use the page “Threshold regression”.")
        f = go.Figure()
        for j, h in enumerate(("Low", "High")):
            f.add_scatter(x=b[j * m:j * m + k], y=z["nx"], mode="markers", marker=dict(size=10, color=CAT[j + 1]), error_x=dict(type="data", array=1.96 * se[j * m:j * m + k], thickness=1.8), name=h + " regime", hovertemplate="%{y}: %{x:.4g}")
        f.add_vline(x=0, line=dict(color="#8a7a5c", width=1))
        f.update_yaxes(autorange="reversed", type="category", automargin=True)
        R.fig(pl.finish(f, 150 + 45 * k, True, False), "Coefficients by regime, 95% intervals")
        X = np.column_stack([z["Z"], z["En"]])
        fit = np.where(lo, X @ I["fits"][0][0][:k], X @ I["fits"][1][0][:k])
        f = fitfig(p, z["tm"], z["y"], fit, z["N"][0])
        shade(f, p, z["tm"], (~lo).astype(int), 2)
        R.fig(f, "Observed and fitted values with the regimes")
    with W["Threshold"]:
        R.fig(lrfig(I["prof"], z["qn"]), "Likelihood ratio of each threshold", "Dashed: critical value. Shaded: the confidence set.")
        R.fig(tvfig(p, z["tm"], z["q"], I["g"], z["qn"], (~lo).astype(int), 2), "Threshold variable and regimes")
    with W["Instruments"]:
        R.table(pd.DataFrame([{"Endogenous regressor": z["SN"][v], "First-stage F": F, "Reading": "strong" if F > 10 else "weak"} for v, F in zip(x["endo"], I["first"])]), "Strength of the instruments", "Instruments: " + ", ".join(z["inn"]) + ". An F below 10 means weak instruments.")
        rows = [(h, f[3], stats.chi2.sf(f[3], f[4]), f"valid instruments, {f[4]} degrees of freedom") for h, f in (("Low regime", I["fits"][0]), ("High regime", I["fits"][1]), ("One regime", z["iv0"])) if f[4] > 0]
        if rows:
            testtab(R, rows, "J test of the overidentifying restrictions", STARS)
        else:
            st.info("There are as many instruments as endogenous regressors, so their validity cannot be tested.")
    with W["Without instruments"]:
        L, g, _ = z["olsf"]
        b0, s0 = z["iv0"][0], np.sqrt(np.diag(z["iv0"][1]))
        R.table(pd.DataFrame({"Term": z["nx"], "Low, instruments": I["fits"][0][0][:k], "Low, least squares": L.b[:k], "High, instruments": I["fits"][1][0][:k], "High, least squares": L.b[k:2 * k], "One regime, instruments": b0, "Its standard error": s0}), "Side by side", f"Threshold of least squares: {g[0]:.4g}. Large gaps between the columns are a sign of endogeneity.")
    with W["Order of integration"]:
        order(R, z, p, z["N"], z["D"], z["t"])


# ================================================================ quantiles
def page_q():
    header("Threshold by quantile", "stacked_line_chart", "A threshold in each quantile of the dependent variable: is there one, where is it, and how do the coefficients differ on its two sides?",
           "Galvao, Montes-Rojas and Olmo (2011); Lee, Seo and Shin (2011); Galvao, Kato, Montes-Rojas and Olmo (2014)", "thqreg, thqtest, thtqar")
    from engine import qr
    p = panel()
    o = Opt("thrq", p)
    with st.container(border=True, key="opt_thrq"):
        y, xs, c = equation(o, p, 1, need=0, py=1)
        qv = o.sel(c, "q", "Threshold variable", {"_y": "The dependent variable itself"} | {v: v for v in p.vars if v != y})
        c = st.columns([1, 1.6, 2.6, 1.2, 1.2])
        o.int(c[0], "d", "Delay", 1, 0, 24)
        o.sel(c[1], "howq", "It enters as", HOW, off=qv == "_y")
        o.nums(c[2], "taus", "Quantiles", "0.1 0.25 0.5 0.75 0.9", lo=0, hi=1)
        o.num(c[3], "trim", "Smallest regime", .15, .05, .35, step=.05)
        o.int(c[4], "B", "Simulations", 499, 99, 5000, step=100)
        fixed(o, p, [y] + xs)

    def go_(cb):
        x = o.val
        ex = [x["q"]] if x["q"] != "_y" and x["q"] not in x["x"] else []
        d = max(x["d"], 1) if x["q"] == "_y" else x["d"]
        z = build(p, x, ex, lead=d)
        taus = sorted(set(float(a) for a in x["taus"].replace(",", " ").split())) if isinstance(x["taus"], str) else sorted(set(x["taus"]))
        q = z["S"][x["y"] if x["q"] == "_y" else x["q"]][z["at"] - d]
        z["taus"] = taus
        out = []
        for i, t in enumerate(taus):
            out += E.qthreshold(z["y"], z["Z"], q, [t], x["trim"], x["B"])
            cb((i + 1) / len(taus))
        for a in out:
            a["b"], a["se"] = [], []
            for w in (a["lo"], ~a["lo"]):
                b, s = qse(z["y"][w], z["Z"][w], a["tau"])
                a["b"].append(b)
                a["se"].append(s)
        z |= dict(out=out, q=q, qn=z["SN"][x["y"] if x["q"] == "_y" else x["q"]] + (f", {d} before" if d else ""), pre=PE.orders(z["N"], z["D"]), mean=E.Threshold(z["y"], z["Z"], np.zeros((len(q), 0)), q, x["trim"]))
        return z
    r = run(o, go_, "Estimate the thresholds")
    if not r:
        return
    z, x = r["out"], r["val"]
    Q, ts = z["out"], z["taus"]
    R = report(o, r, "Threshold by quantile")
    g0 = float(z["mean"].value(z["mean"].search(1)[0])[0])
    R.cards({"Periods": str(len(z["y"])), "Threshold variable": z["qn"], "Quantiles": str(len(ts)), "Quantiles with a threshold at 5%": str(sum(a["p"] < .05 for a in Q)), "Threshold of the mean": cell(g0, 4)})
    T = ["Thresholds and tests", "Coefficients", "Loss of each threshold", "Order of integration"]
    W = dict(zip(T, st.tabs(T)))
    with W["Thresholds and tests"]:
        R.table(pd.DataFrame([{"Quantile": a["tau"], "Threshold": a["g"], "Share below, %": 100 * a["lo"].mean(), "Score test": cell(a["stat"], 3) + star(a["p"]), "p-value": pval(a["p"])} for a in Q]), "Threshold at each quantile", STARS + " Null hypothesis: no threshold at this quantile. The p-value is simulated from the regressors, as the distribution depends on them.")
        f = go.Figure()
        f.add_hline(y=g0, line=dict(color=pl.main()[2], dash="dash", width=1.8))
        f.add_scatter(x=ts, y=[a["g"] for a in Q], mode="lines+markers", line=dict(color=pl.main()[0], width=2.3), marker=dict(size=12, symbol=["circle" if a["p"] < .05 else "circle-open" for a in Q]), hovertemplate="quantile %{x}: %{y:.4g}<extra></extra>")
        f.update_xaxes(title_text="Quantile")
        f.update_yaxes(title_text="Threshold of " + z["qn"])
        R.fig(pl.finish(f, 360, False, False), "Threshold by quantile", "Full points: significant at 5%. Dashed: threshold of the mean regression.")
        f = pl.lines(p.time(z["tm"]), [z["q"]], [z["qn"]], z["qn"])
        for j, g in enumerate(sorted({float(a["g"]) for a in Q})):
            f.add_hline(y=g, line=dict(color=CAT[(j + 1) % len(CAT)], dash="dash", width=1.6), annotation_text="τ = " + ", ".join(f"{a['tau']:g}" for a in Q if a["g"] == g), annotation_font_size=11, annotation_position="top left")
        R.fig(f, "Threshold variable and the thresholds")
    with W["Coefficients"]:
        its = []
        for i, nm in enumerate(z["nm"]):
            lo, hi = (np.array([a["b"][j][i] for a in Q]) for j in (0, 1))
            s = np.array([a["se"][0][i] for a in Q])
            its.append((nm, np.array(ts), lo, lo - 1.96 * s, lo + 1.96 * s, {"High regime": hi}))
        irfgrid(R, its, "Coefficients by quantile in the two regimes", "Solid with its 95% band: low regime. Dashed: high regime.", xtitle="Quantile", ytitle="Coefficient")
        t = st.selectbox("Quantile to tabulate", ts, index=len(ts) // 2, key=o.k("tq"), persist_state="session")
        a = Q[ts.index(t)]
        coeftab(R, [f"{v} · {h}" for h in ("low", "high") for v in z["nm"]], np.r_[a["b"][0], a["b"][1]], np.r_[a["se"][0], a["se"][1]], f"Quantile {t:g}", "Standard errors robust to errors that are not identically distributed.")
    with W["Loss of each threshold"]:
        irfgrid(R, [(f"Quantile {a['tau']:g}", a["x"], a["loss"] / a["loss"].min(), None, None) for a in Q], "Loss at each possible threshold, smallest = 1", "A sharp valley means a well-determined threshold.", xtitle=z["qn"], ytitle="Loss", zero=False)
    with W["Order of integration"]:
        order(R, z, p, z["N"], z["D"], z["t"])


def qse(y, X, tau):
    """Quantile regression with the sandwich of Hendricks and Koenker."""
    from engine import qr
    from engine.nbx import ca
    n = len(y)
    o = np.ones(n)
    b = qr.wrq(ca(X), ca(y), tau, o)
    h = min(qr.bw(tau, n), .98 * min(tau, 1 - tau))
    d = X @ (qr.wrq(ca(X), ca(y), tau + h, o) - qr.wrq(ca(X), ca(y), tau - h, o))
    f = np.maximum(2 * h / np.maximum(d, 1e-8), 0)
    f = np.minimum(f, np.quantile(f, .95))
    H = np.linalg.pinv((X * f[:, None]).T @ X)
    return b, np.sqrt(np.maximum(np.diag(tau * (1 - tau) * H @ (X.T @ X) @ H), 0))
