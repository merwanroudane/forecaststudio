"""Relative importance of the regressors."""
import math
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from scipy import stats
from engine import arpost as Q, diag as G, fceval as FC, lsq, post as PE, relimp as E, tse
from engine.base import ModelError
from ui import plots as pl
from ui.colors import CAT
from ui.kit import Opt, advanced, header, panel, report, run
from ui.report import cell, pval, peq
from . import diagtabs as dg
from .ardl import stab
from .common import star
from .qhelp import look as maplook, maps
from .regkit import STARS, VCE, coeftab, data, fitfig, fixed, order, testtab, yx
from .roll1 import nlist

SH = {"lmg": "LMG, Shapley", "pmvd": "PMVD", "rw": "Relative weights", "car": "CAR", "pratt": "Pratt", "beta": "Beta squared", "first": "First", "last": "Last"}
REJ = STARS.replace("significant", "rejected")
TAUS = np.round(np.arange(.1, .91, .1), 2)


def page_imp():
    header("Relative importance", "leaderboard", "Which regressor explains most? The R² is divided among the regressors by eight methods, with dominance and commonality analysis, bootstrap intervals for shares and ranks, importance over time, by quantile, for forecasts and in a random forest.",
           "Lindeman, Merenda and Gold (1980); Budescu (1993); Azen and Budescu (2003); Feldman (2005); Grömping (2006, 2007); Johnson (2000); Genizi (1993); Zuber and Strimmer (2011)", "domin, shapley2")
    p = panel()
    o = Opt("imp", p)
    n = len(p.df)
    with st.container(border=True, key="opt_imp"):
        y, xs = yx(o, p, nx=4, need=2, mx=12)
        c = st.columns([1.3, 1.6, 1.6, 2])
        o.int(c[0], "py", "Lags of the dependent variable", 0, 0, 12)
        o.sel(c[1], "own", "These lags", {"fix": "Stay in every model", "grp": "Compete as one more group"}, off=not o.val["py"])
        o.text(c[2], "qx", "Lags of the regressors", "0", help="One number for all, or one for each in order: 0, 2, 1. All the lags of one regressor count together as its share.")
        o.sel(c[3], "main", "Main method", {k: E.NAME[k] for k in E.SUMS}, help="Shown in the first figure and in the intervals. All the methods are always computed.")
        with advanced("Bootstrap, windows, forecasts, standard errors"):
            c = st.columns([1, 1.3, 1.2, 1.4, 2, 1, 1])
            o.int(c[0], "B", "Bootstrap", 499, 99, 4999, step=100)
            o.int(c[1], "bl", "Block length, 0 automatic", 0, 0, 60, help="Blocks of neighbouring periods keep the dependence over time.")
            o.int(c[2], "w", "Moving window", int(np.clip(round(.35 * n), min(24, n // 2), 150)), 12, max(13, n - 3))
            o.int(c[3], "first", "First forecast sample", int(.6 * n), 12, max(13, n - 4))
            v = o.sel(c[4], "vce", "Standard errors", VCE, index=2)
            o.int(c[5], "bw", "Kernel lags", 4, 0, 40, off=v != "hac")
            o.int(c[6], "seed", "Random seed", 1, 0, 10 ** 6)
            c = st.columns([1.5, 1.5, 3])
            o.tog(c[0], "qu", "Importance by quantile", True, help="Up to seven regressors.")
            o.tog(c[1], "rf", "Random forest", True)
        fixed(o, p, [y] + xs)
        dg.options(o, n)
    r = run(o, lambda cb: estimate(p, dict(o.val), cb), "Compute the importance")
    if r:
        show(o, p, r)


def estimate(p, x, cb):
    k = len(x["x"])
    D, t, N, F, Fn = data(p, x, [x["y"]] + list(x["x"]))
    q = nlist(x["qx"], k, "Lags of the regressors")
    Z, nm, g = tse.design(D[:, 0], D[:, 1:], N[0], N[1:], x["py"], q, F, Fn)
    ok = np.isfinite(Z).all(1)
    y, Z, tm = D[ok, 0], Z[ok], t[ok]
    m = lsq.LS(y, Z, nm, x["vce"], x["bw"] if x["vce"] == "hac" else None)
    gr = {}
    base = list(g["fix"])
    if x["py"]:
        if x.get("own") == "grp":
            gr[f"Lags of {N[0]}"] = list(g["y"])
        else:
            base += list(g["y"])
    for v in N[1:]:
        gr[v] = list(g[v])
    names = list(gr)
    X = Z[:, [c for v in names for c in gr[v]]]
    s = np.cumsum([0] + [len(gr[v]) for v in names])
    lo, hi = s[:-1], s[1:]
    B = Z[:, base]
    n, P = len(y), len(names)
    C, _, sh = E.moments(y, X, B)
    M, r, Dm = E.metrics(C, lo, hi)
    z = dict(D=D, N=N, t=t, tm=tm, m=m, names=names, gr=gr, base=base, lo=lo, hi=hi, M={a: v * sh for a, v in M.items()}, r=r * sh + 1 - sh, r0=1 - sh, Dm=Dm * sh, com=[(a, v * sh) for a, v in E.commonality(r, P)], dom=E.dominance(r, Dm), x=x, X=X, B=B)
    z["bt"] = E.bootstrap(y, X, B, lo, hi, x["B"], x["bl"], x["seed"], lambda v: cb(.3 * v))
    K = Z.shape[1]
    w = z["w"] = int(min(max(x["w"], K + 5), n - 2))
    e = np.arange(w, n + 1)
    z["roll"] = tm[e - 1], *E.window(y, X, B, lo, hi, [(a - w, a) for a in e])
    z["rec"] = E.window(y, X, B, lo, hi, [(0, a) for a in e])[0]
    cb(.45)
    if x["qu"] and P <= 7 and n > 4 * K:
        z["qu"] = E.quantile(y, X, B, lo, hi, TAUS)
    cb(.7)
    f1 = int(min(max(x["first"], K + 5), n - 3))
    if n - f1 >= 8 and P <= 10:
        T, er = E.forecasts(y, X, B, lo, hi, f1)
        z["fc"] = T, er[[0, -1] + [((1 << P) - 1) ^ (1 << j) for j in range(P)]], E.forecast_shares(er)[0], y[T]
    if x["rf"] and n >= 40:
        u = y - B @ np.linalg.lstsq(B, y, rcond=None)[0] if B.shape[1] else y
        z["rf"] = E.forest(u, X, lo, hi, x["bl"], seed=x["seed"])
    cb(.85)
    z["F"] = {v: m.wald(m.pick(gr[v])) for v in names}
    z["pre"] = PE.orders(N, D)
    a = int(np.argmax(ok))
    z["bd"] = dg.compute(G.plain(m, D[:a, 0], {j: i for i, j in enumerate(g["y"], 1)}), x, lambda v: cb(.85 + .14 * v))
    return z


def ranks(d):
    return (-d).argsort(1, kind="stable").argsort(1) + 1


def show(o, p, r):
    z, x = r["out"], r["out"]["x"]
    m, N, nm, M = z["m"], z["N"], z["names"], z["M"]
    P, tm = len(nm), z["tm"]
    R = report(o, r, "Relative importance")
    mk = x["main"]
    v = M[mk]
    od = list(np.argsort(-v))
    dr = z["bt"]["draws"][mk]
    q = np.quantile(dr, [.025, .975], 0)
    part = z["r"][-1] - z["r0"]
    col = {a: CAT[i % len(CAT)] for i, a in enumerate(nm)}
    R.cards({"Periods": str(m.n), "R²": cell(m.r2, 4), "Explained by the regressors": f"{100 * part:.1f}%", **({"Explained by the fixed terms": f"{100 * z['r0']:.1f}%"} if z["r0"] > 1e-6 else {}), "Most important": f"{nm[od[0]]}, {100 * v[od[0]]:.1f}%", "Methods that agree": f"{sum(int(np.argmax(M[a])) == od[0] for a in E.SUMS)} of {len(E.SUMS)}"})
    top = ranks(dr)[:, od[0]] == 1
    R.note(f"{nm[od[0]]} has the largest share ({E.NAME[mk]}). It comes first in {100 * top.mean():.0f}% of the bootstrap samples." + (" The order is not certain." if top.mean() < .9 else ""))
    if (M["pratt"] < -1e-6).any() or any(b < -.01 for _, b in z["com"]):
        R.note("Some regressors hide or strengthen each other (suppression): a common part, or a Pratt share, is negative. Read the tab “Unique and common”.")
    if any(a["order"] for a in z["pre"]) and x["how"] in ("lev", "ln"):
        R.note("At least one series looks integrated. Shares of the R² of trending series can come from the trends alone. Growth rates or differences are safer.", "warning")
    lk = maplook(o)
    T = ["Shares", "Methods compared", "Intervals and ranks", "Dominance", "Unique and common", "Tests"] + ["Over time"] + (["By quantile"] if "qu" in z else []) + (["For forecasts"] if "fc" in z else []) + (["Random forest"] if "rf" in z else []) + ["The regression"]
    W = dict(zip(T, st.tabs(T)))
    with W["Shares"]:
        f = go.Figure(go.Bar(y=[nm[j] for j in od], x=[100 * v[j] for j in od], orientation="h", marker_color=[col[nm[j]] for j in od], error_x=dict(type="data", symmetric=False, array=[max(100 * (q[1, j] - v[j]), 0) for j in od], arrayminus=[max(100 * (v[j] - q[0, j]), 0) for j in od], color="#5b4a2f", thickness=1.8), hovertemplate="%{y}: %{x:.2f}%<extra></extra>"))
        f.update_xaxes(title_text=f"% of the variance of {N[0]}")
        f.update_yaxes(autorange="reversed", type="category", automargin=True)
        R.fig(pl.finish(f, 120 + 42 * P, unified=False), f"Shares of the explained variance: {E.NAME[mk]}", "Lines: 95% bootstrap intervals.")
        A = [{"Regressor": nm[j], "Rank": i + 1, "Share of the variance, %": 100 * v[j], "Lower 95%": 100 * q[0, j], "Upper 95%": 100 * q[1, j], "Share of the explained part, %": 100 * v[j] / max(part, 1e-12), "Columns": int(z["hi"][j] - z["lo"][j])} for i, j in enumerate(od)]
        R.table(pd.DataFrame(A), f"Shares: {E.NAME[mk]}", f"They add up to {100 * part:.2f}%" + (f"; the fixed terms explain the other {100 * z['r0']:.2f}% of the R²" if z["r0"] > 1e-6 else "") + f". Moving-block bootstrap, {x['B']} samples, blocks of {z['bt']['l']} periods.", digits=2)
        lab = [nm[j] for j in od] + (["Fixed terms"] if z["r0"] > 1e-4 else []) + ["Not explained"]
        vals = [max(100 * v[j], 0) for j in od] + ([100 * z["r0"]] if z["r0"] > 1e-4 else []) + [100 * (1 - z["r"][-1])]
        f = go.Figure(go.Pie(labels=lab, values=vals, hole=.55, sort=False, marker=dict(colors=[col[nm[j]] for j in od] + (["#b9a98a"] if z["r0"] > 1e-4 else []) + ["#ece5d6"], line=dict(color="white", width=2)), textinfo="label+percent", hovertemplate="%{label}: %{value:.2f}%<extra></extra>"))
        R.fig(pl.finish(f, 420, unified=False), f"Where the variance of {N[0]} comes from")
    with W["Methods compared"]:
        L = list(E.NAME)
        A = pd.DataFrame([{"Regressor": nm[j], **{SH[a]: 100 * M[a][j] for a in L}} for j in od] + [{"Regressor": "Sum", **{SH[a]: 100 * M[a].sum() for a in L}}])
        R.table(A, "Eight ways to measure importance, % of the variance", "The first five add up to the explained part. LMG: average over all orders of entry. PMVD: gives nothing to a regressor whose coefficient is zero. Relative weights: Johnson (2000), equal to Genizi (1993). CAR: Zuber and Strimmer (2011). Pratt: coefficient times correlation, may be negative. Last: the usual test of one regressor given the others.", digits=2)
        f = go.Figure()
        for j in od:
            f.add_bar(x=[SH[a] for a in E.SUMS], y=[100 * M[a][j] for a in E.SUMS], name=nm[j], marker=dict(color=col[nm[j]], line=dict(color="white", width=1)), hovertemplate="%{y:.2f}%")
        f.update_layout(barmode="relative", bargap=.35)
        f.update_yaxes(title_text="% of the variance")
        R.fig(pl.finish(f, 400, True, False), "The methods that divide the R²")
        K = np.array([ranks(M[a][None])[0] for a in L])
        R.fig(pl.heat(K[:, od].T, [SH[a] for a in L], [nm[j] for j in od], "Rank", zmin=1, zmax=P, fmt=".0f"), "Rank of each regressor by method", "1 is the most important. A row with equal numbers: the conclusion does not depend on the method.")
        if P > 2:
            a = [(SH[a], SH[b], *stats.kendalltau(M[a], M[b])) for i, a in enumerate(L) for b in L[i + 1:]]
            S = np.eye(len(L))
            for u, w_, s, _ in a:
                i, j = list(SH.values()).index(u), list(SH.values()).index(w_)
                S[i, j] = S[j, i] = s
            R.fig(pl.heat(S, [SH[a] for a in L], [SH[a] for a in L], "Kendall's τ", zmin=-1, zmax=1, mid=0), "Do the methods agree on the order?")
    with W["Intervals and ranks"]:
        f = go.Figure()
        for i, a in enumerate(("lmg", "pmvd", "rw", "car")):
            d = np.quantile(z["bt"]["draws"][a], [.025, .975], 0)
            f.add_scatter(x=[100 * M[a][j] for j in od], y=[nm[j] for j in od], mode="markers", name=SH[a], marker=dict(size=9, color=CAT[i], symbol=["circle", "square", "diamond", "triangle-up"][i]), error_x=dict(type="data", symmetric=False, array=[max(100 * (d[1, j] - M[a][j]), 0) for j in od], arrayminus=[max(100 * (M[a][j] - d[0, j]), 0) for j in od], thickness=1.6), hovertemplate="%{y}: %{x:.2f}%")
        f.update_layout(scattermode="group", scattergap=.4)
        f.update_xaxes(title_text="% of the variance")
        f.update_yaxes(autorange="reversed", type="category", automargin=True)
        R.fig(pl.finish(f, 150 + 60 * P, True, False), "95% bootstrap intervals of four methods")
        K = ranks(dr)
        S = np.array([[100 * np.mean(K[:, j] == i + 1) for i in range(P)] for j in od])
        R.fig(pl.heat(S, [str(i + 1) for i in range(P)], [nm[j] for j in od], "% of the samples", zmin=0, zmax=100, fmt=".0f", xtitle="Rank"), "How certain is the rank?", f"Share of the bootstrap samples in which the regressor has each rank ({SH[mk]}).")
        rows = []
        for a, i in enumerate(od):
            for j in od[a + 1:]:
                d = dr[:, i] - dr[:, j]
                l, u = np.quantile(d, [.025, .975])
                rows.append({"Pair": f"{nm[i]} − {nm[j]}", "Difference, %": 100 * (v[i] - v[j]), "Lower 95%": 100 * l, "Upper 95%": 100 * u, "First is larger, % of samples": 100 * np.mean(d > 0), "At 5%": "Different" if l > 0 or u < 0 else "Not different"})
        R.table(pd.DataFrame(rows), "Differences between regressors", "Bootstrap intervals of the difference of two shares.", digits=2)
        f = go.Figure()
        for j in od:
            f.add_violin(y=100 * dr[:, j], name=nm[j], line_color=col[nm[j]], fillcolor=pl.rgba(col[nm[j]], .3), box_visible=True, meanline_visible=True, points=False)
        f.update_yaxes(title_text="% of the variance")
        R.fig(pl.finish(f, 380, False, False), "Bootstrap distributions of the shares")
    with W["Dominance"]:
        cd, kd, gd = z["dom"]
        S = np.full((P, P), np.nan)
        w = np.array([["" for _ in nm] for _ in nm], object)
        for i in range(P):
            for j in range(P):
                if i != j:
                    S[i, j] = 3 if cd[i, j] else 2 if kd[i, j] else 1 if gd[i, j] else 0
                    w[i, j] = ("Complete", "Conditional", "General", "No")[3 - int(S[i, j])]
        R.fig(pl.heat(S[np.ix_(od, od)], [nm[j] for j in od], [nm[j] for j in od], "Strength", zmin=0, zmax=3, fmt=".0f", xtitle="Dominated", ytitle="Dominates"), "Dominance of the row over the column", "3 complete: explains more in every subset of the others. 2 conditional: explains more on average at every size of the model. 1 general: explains more on average. 0: does not dominate (Azen and Budescu 2003).")
        R.table(pd.DataFrame([{"Dominates": nm[i], **{nm[j]: w[i, j] for j in od}} for i in od]), "Kind of dominance")
        R.table(pd.DataFrame([{"Pair": f"{nm[i]} over {nm[j]}", "In the data": w[i, j], "Complete dominance, % of the bootstrap samples": 100 * z["bt"]["cd"][i, j]} for i in od for j in od if i != j and gd[i, j]]), "How often is the dominance found again?", digits=1)
        k = np.arange(P)
        R.fig(pl.lines(k, [100 * z["Dm"][j] for j in od], [nm[j] for j in od], "Gain of R², % points", "Other regressors already in the model", colors=[col[nm[j]] for j in od], markers=True, height=380), "Conditional dominance", "Mean gain when the regressor enters a model with 0, 1, 2… of the others. A line that falls fast: the others carry the same information. A line that rises: the regressor works together with the others.")
        R.table(pd.DataFrame([{"Regressor": nm[j], **{f"{a} others": 100 * z["Dm"][j, a] for a in k}, "Mean": 100 * z["Dm"][j].mean()} for j in od]), "Mean gain by size of the model, % points", digits=2)
    with W["Unique and common"]:
        com = [(a, b) for a, b in z["com"]]
        lb = lambda S: " + ".join(nm[j] for j in range(P) if (S >> j) & 1)
        big = sorted(com, key=lambda a: -abs(a[1]))[:18]
        un = {j: b for S, b in com for j in range(P) if S == 1 << j}
        tot = {j: sum(b for S, b in com if (S >> j) & 1) for j in range(P)}
        R.table(pd.DataFrame([{"Regressor": nm[j], "Unique, %": 100 * un[j], "Shared with others, %": 100 * (tot[j] - un[j]), "Total alone, %": 100 * tot[j]} for j in od]), "Unique and shared parts", "Total: what the regressor explains when it enters first. A negative shared part means suppression: together they explain more than the sum of each alone.", digits=2)
        f = go.Figure()
        f.add_bar(x=[nm[j] for j in od], y=[100 * un[j] for j in od], name="Unique", marker_color=pl.main()[0], hovertemplate="%{y:.2f}%")
        f.add_bar(x=[nm[j] for j in od], y=[100 * (tot[j] - un[j]) for j in od], name="Shared with others", marker_color=CAT[1], hovertemplate="%{y:.2f}%")
        f.update_layout(barmode="relative", bargap=.4)
        f.update_yaxes(title_text="% of the variance")
        R.fig(pl.finish(f, 360, True, False), "What only this regressor explains, and what it shares")
        f = go.Figure(go.Bar(y=[lb(S) for S, _ in big], x=[100 * b for _, b in big], orientation="h", marker_color=[pl.main()[2] if b < 0 else pl.main()[0] for _, b in big], hovertemplate="%{y}: %{x:.2f}%<extra></extra>"))
        f.update_yaxes(autorange="reversed", type="category", automargin=True)
        f.update_xaxes(title_text="% of the variance")
        R.fig(pl.finish(f, 120 + 25 * len(big), unified=False), "Largest unique and common parts", "Newton and Spurrell (1967). One name: unique part. Several names: part that they share and no other regressor has.")
        R.table(pd.DataFrame([{"Part": lb(S), "Regressors": bin(S).count("1"), "% of the variance": 100 * b, "% of the explained part": 100 * b / max(part, 1e-12)} for S, b in sorted(com, key=lambda a: -abs(a[1]))[:60]]), "All the parts" if len(com) <= 60 else "The 60 largest parts", digits=3)
    with W["Tests"]:
        rows = [(f"{a}, F({z['F'][a]['df']}, {m.df})", z["F"][a]["F"], z["F"][a]["p"], "adds nothing to the others") for a in (nm[j] for j in od)]
        testtab(R, rows, "Does each regressor add something?", f"{REJ} Standard errors: {VCE[x['vce']].lower()}. All the lags of a regressor together.")
        rows = []
        C = z["X"] - z["B"] @ np.linalg.lstsq(z["B"], z["X"], rcond=None)[0] if z["B"].shape[1] else z["X"]
        u = m.y - z["B"] @ np.linalg.lstsq(z["B"], m.y, rcond=None)[0] if z["B"].shape[1] else m.y
        for j in od:
            i = z["lo"][j]
            if z["hi"][j] - i > 1:
                continue
            a, b = stats.pearsonr(C[:, i], u), stats.spearmanr(C[:, i], u)
            k = z["gr"][nm[j]][0]
            pt = m.b[k] / np.sqrt(m.P[k, k] * m.s2)
            rows.append({"Regressor": nm[j], "Correlation": cell(a[0], 3) + star(a[1]), "Rank correlation": cell(b[0], 3) + star(b[1]), "Partial correlation": cell(pt / math.sqrt(pt ** 2 + m.df), 3) + star(2 * stats.t.sf(abs(pt), m.df)), "Semi-partial correlation": cell(np.sign(pt) * math.sqrt(max(M["last"][j], 0)), 3), "Standardised coefficient": cell(m.b[k] * m.Z[:, k].std() / m.y.std(), 3) + star(m.p[k])})
        if rows:
            R.table(pd.DataFrame(rows), "Correlations of each regressor with the dependent variable", f"{STARS} After the fixed terms are taken out.")
        R.fig(pl.heat(np.corrcoef(np.column_stack([u, C[:, z["lo"]]]).T), [N[0]] + nm, [N[0]] + nm, "Correlation", zmin=-1, zmax=1, mid=0), "Correlations", "High correlations among the regressors are the reason why the methods differ." + (" Regressors with several lags: the first column." if (z["hi"] - z["lo"]).max() > 1 else ""))
        dg.collinear(R, m)
    with W["Over time"]:
        ts, A, R2 = z["roll"]
        t = p.time(ts)
        f = go.Figure()
        for j in od:
            f.add_scatter(x=t, y=100 * A[:, j], mode="lines", stackgroup="a", name=nm[j], line=dict(width=.8, color=col[nm[j]]), fillcolor=pl.rgba(col[nm[j]], .75), hovertemplate="%{y:.1f}%")
        f.add_scatter(x=t, y=100 * R2, mode="lines", line=dict(color=pl.INK, width=1.8, dash="dot"), name="R²", hovertemplate="%{y:.1f}%")
        f.update_yaxes(title_text="% of the variance")
        R.fig(pl.finish(f, 420, True), f"Shares in moving windows of {z['w']} periods", "LMG shares, dated at the end of the window. The height of the coloured area is what the regressors explain.")
        R.fig(pl.lines(t, [100 * A[:, j] for j in od], [nm[j] for j in od], "% of the variance", colors=[col[nm[j]] for j in od], height=360), "The same shares as lines")
        s = max(1, len(ts) // 70)
        maps(R, lk, 100 * A[::s][:, od[::-1]].T, None, [p.tlab(a) for a in ts[::s]], [nm[j] for j in od[::-1]], "Importance over time", "End of the window", "Regressor", tab=False, cat=(True, True), solid=False)
        R.fig(pl.lines(t, [100 * z["rec"][:, j] for j in od], [nm[j] for j in od], "% of the variance", colors=[col[nm[j]] for j in od], height=340), "Shares when the sample grows", "From the first period to each date.")
        K = ranks(A)
        R.table(pd.DataFrame([{"Regressor": nm[j], "Mean, %": 100 * A[:, j].mean(), "Smallest, %": 100 * A[:, j].min(), "Its date": p.tlab(ts[int(A[:, j].argmin())]), "Largest, %": 100 * A[:, j].max(), "Its date ": p.tlab(ts[int(A[:, j].argmax())]), "First window, %": 100 * A[0, j], "Last window, %": 100 * A[-1, j], "Most important, % of windows": 100 * np.mean(K[:, j] == 1)} for j in od]), "Summary of the moving windows", digits=1)
    if "qu" in z:
        with W["By quantile"]:
            A, r1, r0 = z["qu"]
            f = go.Figure()
            for j in od:
                f.add_scatter(x=TAUS, y=100 * A[:, j], mode="lines+markers", name=nm[j], line=dict(color=col[nm[j]], width=2.2), marker=dict(size=8), hovertemplate="%{y:.2f}%")
            f.update_xaxes(title_text=f"Quantile of {N[0]}")
            f.update_yaxes(title_text="Share of the fit, %")
            R.fig(pl.finish(f, 380, True), "Importance at each quantile", "Average over all orders of the goodness of fit of Koenker and Machado (1999). Different lines at low and high quantiles: a regressor matters mainly in bad or in good times.")
            maps(R, lk, 100 * A[:, od[::-1]].T, None, [f"{a:g}" for a in TAUS], [nm[j] for j in od[::-1]], "Importance by quantile", "Quantile", "Regressor", tab=False, cat=(True, True), solid=False)
            R.table(pd.DataFrame([{"Regressor": nm[j], **{f"{a:g}": 100 * A[i, j] for i, a in enumerate(TAUS)}} for j in od] + [{"Regressor": "All together", **{f"{a:g}": 100 * (r1[i] - r0[i]) for i, a in enumerate(TAUS)}}]), "Shares by quantile, %", digits=2)
    if "fc" in z:
        with W["For forecasts"]:
            Tt, er, s, ya = z["fc"]
            e0, e1 = er[0], er[1]
            ms = (er ** 2).mean(1)
            R.cards({"Forecasts": str(len(Tt)), "RMSE with all": cell(math.sqrt(ms[1]), 4), "RMSE without them": cell(math.sqrt(ms[0]), 4), "Smaller error": f"{100 * (1 - ms[1] / ms[0]):.1f}%"})
            oo = np.argsort(-s)
            f = go.Figure(go.Bar(y=[nm[j] for j in oo], x=[100 * s[j] for j in oo], orientation="h", marker_color=[col[nm[j]] if s[j] > 0 else "#c9b99a" for j in oo], hovertemplate="%{y}: %{x:.2f}%<extra></extra>"))
            f.update_yaxes(autorange="reversed", type="category", automargin=True)
            f.update_xaxes(title_text="Reduction of the mean squared error, %")
            R.fig(pl.finish(f, 120 + 40 * P, unified=False), "Who improves the forecasts?", "Reduction of the forecast error, averaged over all orders of entry. Negative: the regressor harms the forecasts, even when it helps inside the sample.")
            d = []
            for j in oo:
                a = er[2 + j]
                dm = Q.dm(a ** 2 - e1 ** 2, 1)
                cw = FC.clarkwest(ya, ya - a, ya - e1)
                d.append({"Regressor": nm[j], "Share, forecasts, %": 100 * s[j], "Share, inside the sample, %": 100 * M["lmg"][j], "RMSE without it": math.sqrt(ms[2 + j]), "Ratio to all": math.sqrt(ms[2 + j] / ms[1]), "Diebold-Mariano": cell(dm[0], 2) + star(dm[1]), "p-value": pval(dm[1]), "Clark-West": cell(cw[0], 2) + star(cw[1]), "p-value ": pval(cw[1])})
            R.table(pd.DataFrame(d), "Forecast without each regressor", f"One period ahead with observed regressors, estimated again every period, from {p.tlab(tm[Tt[0]])} on. {REJ} Null hypothesis: the forecast is as good without it. Clark and West (2007) suits nested models better.")
            R.fig(pl.lines(p.time(tm[Tt]), [np.cumsum(er[2 + j] ** 2 - e1 ** 2) for j in oo], [nm[j] for j in oo], "Cumulated gain", colors=[col[nm[j]] for j in oo], zero=True, height=350), "When did each regressor help?", "Squared errors without the regressor less those with all, added up. Rising line: it helps in these periods.")
    if "rf" in z:
        with W["Random forest"]:
            q = z["rf"]
            oo = np.argsort(-q["perm"])
            R.cards({"Out-of-bag R²": cell(q["oob"], 3), "R², last 30% of the sample": cell(q["r2"], 3)})
            f = go.Figure(go.Bar(y=[nm[j] for j in oo], x=[100 * q["perm"][j] for j in oo], orientation="h", marker_color=[col[nm[j]] for j in oo], error_x=dict(type="data", array=[200 * q["sd"][j] for j in oo], color="#5b4a2f", thickness=1.7), hovertemplate="%{y}: %{x:.2f}<extra></extra>"))
            f.update_yaxes(autorange="reversed", type="category", automargin=True)
            f.update_xaxes(title_text="Loss of accuracy, % of the variance")
            R.fig(pl.finish(f, 120 + 40 * P, unified=False), "Importance without a linear form", "Loss of accuracy when the regressor is shuffled in blocks in the last 30% of the sample. Lines: two standard deviations over the shuffles.")
            R.table(pd.DataFrame([{"Regressor": nm[j], "Loss of accuracy, %": 100 * q["perm"][j], "Its standard deviation": 100 * q["sd"][j], "Splits of the trees, %": 100 * q["tree"][j], "Linear, LMG, %": 100 * M["lmg"][j]} for j in oo]), "Random forest against the linear shares", "Trained on the first 70% of the periods. A regressor that is important here and not in the linear shares may act in a nonlinear way." + (" The forest does not forecast the last part better than its mean, so its importance says little here." if q["r2"] < 0 else ""), digits=2)
    with W["The regression"]:
        coeftab(R, m.names, m.b, m.se, "The complete regression", f"Standard errors: {VCE[x['vce']].lower()}. {m.n} periods.", df=m.df)
        R.fig(fitfig(p, tm, m.y, m.fit, N[0]), "Observed and fitted values")
        c = np.column_stack([m.Z[:, z["gr"][a]] @ m.b[z["gr"][a]] for a in nm])
        R.fig(pl.histdec(p.time(tm), list((c - c.mean(0)).T)[:8], nm[:8], m.y - m.y.mean()), "Contribution of each regressor, period by period", "Bars: coefficients times the regressor, less the mean. Line: the dependent variable less its mean.")
        U = st.tabs(["Residual tests", "Stability", "Order of integration"])
        with U[0]:
            dg.tabs(R, m, p, tm, z["bd"])
        with U[1]:
            stab(R, m, p, tm)
        with U[2]:
            order(R, z, p, N, z["D"], z["t"])
    R.export()
