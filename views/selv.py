"""Choice of the regressors by many methods, and the inference after it."""
import math
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from scipy import stats
from engine import arpost as Q, diag as G, fceval as FC, lsq, post as PE, tse, varsel as E
from engine.base import ModelError
from ui import plots as pl
from ui.colors import CAT
from ui.kit import Opt, advanced, header, panel, report, run
from ui.report import cell, pval, peq
from . import diagtabs as dg
from .ardl import stab
from .common import star
from .regkit import STARS, VCE, coeftab, data, fitfig, fixed, order, testtab, yx
from .roll1 import nlist

BADE = (ModelError, np.linalg.LinAlgError, ValueError, FloatingPointError)
DEF = ["best", "step", "gets", "ocmt", "lasso", "alasso", "enet", "scad", "boost", "bma", "stab"]
S = {"best": "Best subset", "fwd": "Forward", "bwd": "Backward", "step": "Stepwise", "gets": "Gets", "ocmt": "OCMT", "lasso": "Lasso", "alasso": "Adaptive lasso", "enet": "Elastic net", "scad": "SCAD", "mcp": "MCP", "plug": "Rigorous lasso", "boost": "Boosting", "bma": "Bayesian", "stab": "Stability", "forest": "Forest"}


def page_sel():
    header("Choosing the regressors", "checklist", "Sixteen methods choose among many candidates and their lags: all subsets, stepwise, general to specific, lasso and its relatives, one covariate at a time, boosting, Bayesian averaging, stability selection, random forest. Then: do they agree, how sure is the choice, does it forecast, and which effects survive honest inference?",
           "Tibshirani (1996); Zou (2006); Fan and Li (2001); Zhang (2010); Chudik, Kapetanios and Pesaran (2018); Bühlmann (2006); Fernández, Ley and Steel (2001); Sala-i-Martin (1997); Meinshausen and Bühlmann (2010); Belloni, Chernozhukov and Hansen (2014)", "vselect, gsreg, lasso, bmaregress")
    p = panel()
    o = Opt("vsel", p)
    n = len(p.df)
    with st.container(border=True, key="opt_vsel"):
        y, xs = yx(o, p, nx=6, need=1, mx=40, label="Candidate regressors")
        c = st.columns([1.3, 1.7, 1.4, 1.7, 1.2])
        o.int(c[0], "py", "Lags of the dependent variable", 1, 0, 12)
        o.sel(c[1], "own", "These lags", {"keep": "Always kept", "cand": "Candidates too"}, off=not o.val["py"])
        o.text(c[2], "qx", "Lags of the regressors", "1" if n >= 60 else "0", help="One number for all, or one for each regressor in order. Every lag is a candidate.")
        o.sel(c[3], "crit", "Criterion", E.IC, help="Used by the subset, stepwise and lasso methods. BIC keeps fewer regressors, AIC and cross validation forecast better.")
        o.tog(c[4], "sq", "Add squares", False, help="The square of each regressor, around its mean, is a candidate too.")
        ms = o.multi(st, "ms", "Methods", list(E.NAME), DEF, names=E.NAME)
        with advanced("Settings of the methods"):
            c = st.columns([1.5, 1, 1.4, 1.2, 1.2, 1.2])
            o.sel(c[0], "by", "Stepwise by", {"ic": "The criterion above", "p": "p-values"})
            o.num(c[1], "p", "Level", .05, .0001, .5, step=.01, fmt="%.4f", help="For stepwise by p-values, general to specific and OCMT.")
            o.num(c[2], "d2", "OCMT, power of later stages", 2., 1., 3., step=.5, help="Chudik, Kapetanios and Pesaran (2018) use 1 in the first stage and 2 after it.")
            o.num(c[3], "mix", "Elastic net, share of lasso", .5, .05, 1., step=.05)
            o.num(c[4], "gam", "Adaptive lasso, power", 1., .5, 3., step=.5)
            o.num(c[5], "nu", "Boosting, step", .1, .01, 1., step=.05)
            c = st.columns([1.8, 1.8, 1.2, 1.2])
            o.sel(c[0], "gp", "Bayesian, prior of the coefficients", E.GP)
            o.sel(c[1], "mp", "Bayesian, prior of the models", E.MP, index=1)
            o.num(c[2], "cut", "Stability, limit", .7, .55, .95, step=.05)
            o.int(c[3], "Bs", "Stability, samples", 100, 40, 1000, step=20)
        with advanced("Reliability, forecasts, standard errors"):
            c = st.columns([1.2, 1.4, 1.3, 2, 1, 1])
            o.int(c[0], "B", "Samples drawn", 40, 0, 500, step=20, help="Block samples that show how often each candidate is chosen, and samples in which no candidate matters.")
            o.int(c[1], "first", "First forecast sample", int(.65 * n), 15, max(16, n - 4))
            o.int(c[2], "every", "Choose again every", max(1, n // 40), 1, 60, help="Periods between two choices in the forecast comparison.")
            v = o.sel(c[3], "vce", "Standard errors", VCE, index=2)
            o.int(c[4], "bw", "Kernel lags", 4, 0, 40, off=v != "hac")
            o.int(c[5], "seed", "Random seed", 1, 0, 10 ** 6)
        fixed(o, p, [y] + xs)
        dg.options(o, n)
        if not ms:
            st.warning("Choose at least one method.")
            st.stop()
    r = run(o, lambda cb: estimate(p, dict(o.val), cb), "Choose the regressors")
    if r:
        show(o, p, r)


def estimate(p, x, cb):
    k = len(x["x"])
    D, t, N, F, Fn = data(p, x, [x["y"]] + list(x["x"]))
    q = nlist(x["qx"], k, "Lags of the regressors")
    Z, nm, g = tse.design(D[:, 0], D[:, 1:], N[0], N[1:], x["py"], q, F, Fn)
    ok = np.isfinite(Z).all(1)
    y, Z, tm = D[ok, 0], Z[ok], t[ok]
    keep = list(g["fix"]) + (list(g["y"]) if x.get("own") != "cand" else [])
    ca = [j for j in range(Z.shape[1]) if j not in keep]
    X, cn = Z[:, ca], [nm[j] for j in ca]
    if x["sq"]:
        i = [a for a, j in enumerate(ca) if j not in g["y"] and len(np.unique(X[:, a])) > 2]
        X, cn = np.column_stack([X, (X[:, i] - X[:, i].mean(0)) ** 2]), cn + [f"({cn[a]})²" for a in i]
    B, bn = Z[:, keep], [nm[j] for j in keep]
    n, P = len(y), len(cn)
    if P < 2:
        raise ModelError("Only one candidate. Choose more regressors or more lags.")
    if n - B.shape[1] < 15:
        raise ModelError(f"Only {n} periods are complete. Use fewer lags.")
    if P > 150:
        raise ModelError(f"{P} candidates. The page takes up to 150: use fewer lags or fewer regressors.")
    M = E.Data(y, X, B)
    z = dict(D=D, N=N, t=t, tm=tm, M=M, cn=cn, bn=bn, B=B, X=X, y=y, x=x, R={}, msg=[])
    for i, a in enumerate(x["ms"]):
        try:
            z["R"][a] = E.choose(M, a, x)
            if z["R"][a].get("note"):
                z["msg"].append(f"{E.NAME[a]}: {z['R'][a]['note']}.")
        except BADE as e:
            z["msg"].append(f"{E.NAME[a]}: {e}")
        cb(.4 * (i + 1) / len(x["ms"]))
    if not z["R"]:
        raise ModelError("No method could run. " + " ".join(z["msg"]))
    z["sub"] = E.subsets(M) if P <= 18 else None
    z["eba"] = E.ebounds(M, seed=x["seed"])
    z["dbl"] = E.double(M, x)
    cb(.5)
    fast = [a for a in z["R"] if a in E.FAST and (a != "best" or P <= 14)]
    if P > 40:
        fast = [a for a in fast if a not in ("bwd", "step", "gets", "boost")]
    if x["crit"] == "cv":
        fast = [a for a in fast if a not in ("fwd", "bwd", "step", "best")]
    if x["B"] and fast:
        z["fr"] = E.resample(M, fast, x, x["B"], x["seed"], cb=lambda v: cb(.5 + .12 * v))
        z["nul"] = E.resample(M, fast, x, x["B"], x["seed"] + 1, null=True, cb=lambda v: cb(.62 + .1 * v))
    f1 = int(min(max(x["first"], B.shape[1] + 12), n - 3))
    if n - f1 >= 8 and fast:
        z["fc"] = E.outsample(M, fast, x, f1, x["every"], lambda v: cb(.72 + .15 * v))
    z["fit"] = {a: final(z, r["ix"], x) for a, r in z["R"].items()}
    z["pre"] = PE.orders(N, D) if len(N) <= 13 else None
    z["bd"] = {}
    a = int(np.argmax(ok))
    m = z["fit"][next(iter(z["R"]))]
    z["y0"] = D[:a, 0]
    own = {f"{N[0]}(-{i})": i for i in range(1, x["py"] + 1)}
    z["own"] = own
    if x.get("db"):
        first = list(z["R"])[:1]
        for b in first:
            m = z["fit"][b]
            if m is not None:
                z["bd"][b] = dg.compute(G.plain(m, D[:a, 0], {m.names.index(c): i for c, i in own.items() if c in m.names}), x, lambda v: cb(.87 + .12 * v))
    return z


def final(z, ix, x):
    A = np.column_stack([z["X"][:, list(ix)], z["B"]])
    if not A.shape[1]:
        return None
    try:
        return lsq.LS(z["y"], A, [z["cn"][j] for j in ix] + z["bn"], x["vce"], x["bw"] if x["vce"] == "hac" else None)
    except ModelError:
        return None


def show(o, p, r):
    z, x = r["out"], r["out"]["x"]
    M, cn, N, tm, RR = z["M"], z["cn"], z["N"], z["tm"], z["R"]
    P, L = len(cn), list(RR)
    V = np.zeros((P, len(L)))
    for i, a in enumerate(L):
        V[RR[a]["ix"], i] = 1
    vote = V.mean(1)
    R = report(o, r, "Choosing the regressors")
    al = [cn[j] for j in range(P) if vote[j] == 1]
    R.cards({"Periods": str(M.n), "Candidates": str(P), "Methods": str(len(L)), "Chosen by all": str(len(al)), "Chosen by none": str(int((vote == 0).sum())), "Size of the models": f"{int(V.sum(0).min())} to {int(V.sum(0).max())}"})
    R.note(("All methods choose " + ", ".join(al[:8]) + ".") if al and len(L) > 1 else "No candidate is chosen by every method." if len(L) > 1 else f"{E.NAME[L[0]]} chooses: {', '.join(cn[j] for j in RR[L[0]]['ix']) or 'nothing'}.")
    for a in z["msg"]:
        R.note(a, "warning")
    if z["pre"] and any(a["order"] for a in z["pre"]) and x["how"] in ("lev", "ln"):
        R.note("At least one series looks integrated. In levels these methods can choose regressors that only share a trend. Growth rates or differences are safer.", "warning")
    T = ["Do they agree?", "Models compared", "How the choice was made"] + (["Bayesian averaging"] if "bma" in RR else []) + ["Extreme bounds"] + (["How sure is the choice?"] if "fr" in z else []) + (["Forecasts"] if "fc" in z else []) + ["Honest inference", "The chosen model", "The candidates"]
    W = dict(zip(T, st.tabs(T)))
    od = list(np.argsort(-vote, kind="stable"))
    with W["Do they agree?"]:
        sh = [j for j in od if vote[j] > 0][:45] or od[:10]
        f = go.Figure(go.Heatmap(z=V[sh], x=[S[a] for a in L], y=[cn[j] for j in sh], colorscale=[[0, "#f3eee2"], [1, pl.main()[0]]], zmin=0, zmax=1, showscale=False, xgap=2, ygap=2, customdata=[["chosen" if v else "left out" for v in V[j]] for j in sh], hovertemplate="%{y}, %{x}: %{customdata}<extra></extra>"))
        f.update_yaxes(autorange="reversed", type="category", automargin=True, showgrid=False)
        f.update_xaxes(side="top", type="category", showgrid=False)
        R.fig(pl.finish(f, 130 + 24 * len(sh), unified=False), "Which method chooses which regressor?", "Coloured: chosen." + (f" {P - len(sh)} candidates that no method chooses are not drawn." if P > len(sh) else ""))
        f = go.Figure(go.Bar(y=[cn[j] for j in sh], x=[100 * vote[j] for j in sh], orientation="h", marker_color=[pl.main()[0] if vote[j] >= .5 else "#c9b99a" for j in sh], hovertemplate="%{y}: %{x:.0f}%<extra></extra>"))
        f.add_vline(x=50, line=dict(color=pl.main()[2], width=1.5, dash="dash"))
        f.update_yaxes(autorange="reversed", type="category", automargin=True)
        f.update_xaxes(title_text="% of the methods", range=[0, 102])
        R.fig(pl.finish(f, 110 + 23 * len(sh), unified=False), "Votes")
        b = {a: dict(zip(z["R"][a]["ix"], (z["fit"][a].b if z["fit"][a] is not None else []))) for a in L}
        pv = {a: dict(zip(z["R"][a]["ix"], (z["fit"][a].p if z["fit"][a] is not None else []))) for a in L}
        R.table(pd.DataFrame([{"Candidate": cn[j], "Votes": f"{int(V[j].sum())} of {len(L)}", **{S[a]: cell(b[a][j], 3) + star(pv[a][j]) if j in b[a] else "" for a in L}} for j in od]), "Coefficients after each choice", f"Least squares on the chosen regressors; empty: left out. {STARS} These stars ignore that the regressors were chosen with the same data; see “Honest inference”.")
        if len(L) > 1:
            J = np.array([[(V[:, a] * V[:, b_]).sum() / max(np.maximum(V[:, a], V[:, b_]).sum(), 1) for b_ in range(len(L))] for a in range(len(L))])
            R.fig(pl.heat(J, [S[a] for a in L], [S[a] for a in L], "Overlap", zmin=0, zmax=1), "Overlap of the choices", "Regressors chosen by both, divided by those chosen by at least one of the two.")
    with W["Models compared"]:
        d = []
        for a in L:
            ix, m = RR[a]["ix"], z["fit"][a]
            ssr = M.fit(ix)[1]
            k = len(ix)
            d.append({"Method": E.NAME[a], "Chosen": k, "R²": m.r2 if m is not None else 0., "Adjusted R²": m.ar2 if m is not None else 0., "Residual s.e.": math.sqrt(ssr / (M.n - k - M.kf)), "AIC": M.crit(ssr, k, "aic"), "BIC": M.crit(ssr, k, "bic"), "Hannan-Quinn": M.crit(ssr, k, "hq"), "Cross validation, RMSE": math.sqrt(M.cv(ix))})
        d = pd.DataFrame(d)
        R.table(d.sort_values("BIC"), "Fit of the chosen models", "Criteria up to a common constant; smaller is better. Cross validation: the second half of the sample in five blocks, each forecast from the periods before it.")
        pts = {}
        for a, k, v in zip(L, d["Chosen"], d["Cross validation, RMSE"]):
            pts.setdefault((k, float(f"{v:.5g}")), []).append(S[a])
        u = max(b for _, b in pts) - min(b for _, b in pts) or 1
        f = go.Figure()
        for i, ((k, v), q) in enumerate(pts.items()):
            f.add_scatter(x=[k], y=[v], mode="markers+text", text=["<br>".join(q)], textposition="middle right", marker=dict(size=12, color=CAT[i % len(CAT)], line=dict(color="white", width=1)), showlegend=False, hovertemplate=", ".join(q) + ": %{x} regressors, %{y:.4g}<extra></extra>")
        f.update_xaxes(range=[d["Chosen"].min() - .4, d["Chosen"].max() + 1.4])
        f.update_yaxes(range=[min(b for _, b in pts) - .15 * u, max(b for _, b in pts) + .15 * u])
        f.update_xaxes(title_text="Number of regressors chosen")
        f.update_yaxes(title_text="Cross validation, RMSE")
        R.fig(pl.finish(f, 420, unified=False), "Size against forecast error", "Methods with the same model share a point.")
        if z["sub"]:
            q = z["sub"]["list"]
            f = pl.grid(1, 3, ["BIC", "AIC", "Residual standard error"])
            for i, fn in enumerate((lambda k, s: M.crit(s, k, "bic"), lambda k, s: M.crit(s, k, "aic"), lambda k, s: math.sqrt(s / (M.n - k - M.kf))), 1):
                f.add_scatter(x=[a[0] for a in q], y=[fn(a[0], a[2]) for a in q], mode="markers", marker=dict(size=6, color="#c9b99a"), name="Next best", showlegend=i == 1, hovertemplate="%{x}: %{y:.4g}", row=1, col=i)
                u = {}
                for a in q:
                    u.setdefault(a[0], a)
                f.add_scatter(x=list(u), y=[fn(a[0], a[2]) for a in u.values()], mode="lines+markers", line=dict(color=pl.main()[0], width=2.2), marker=dict(size=8), name="Best of its size", showlegend=i == 1, hovertemplate="%{x}: %{y:.4g}", row=1, col=i)
            f.update_xaxes(title_text="Number of regressors")
            R.fig(pl.finish(f, 350, True, False), "Best models of each size", f"All {2 ** P:,} subsets were compared.")
            u = {}
            for a in q:
                u.setdefault(a[0], a)
            R.table(pd.DataFrame([{"Size": k, "Regressors": ", ".join(cn[j] for j in a[1]) or "none", "R²": 1 - a[2] / float(((z["y"] - z["y"].mean()) ** 2).sum()), "AIC": M.crit(a[2], k, "aic"), "BIC": M.crit(a[2], k, "bic")} for k, a in u.items()]), "Best model of each size")
    with W["How the choice was made"]:
        howmade(R, z, o)
    if "bma" in RR:
        with W["Bayesian averaging"]:
            bmatab(R, RR["bma"], cn, x)
    with W["Extreme bounds"]:
        e = z["eba"]
        oo = np.argsort([-a["cdfg"] for a in e])
        R.table(pd.DataFrame([{"Candidate": cn[j], "Lower bound": e[j]["lo"], "Upper bound": e[j]["hi"], "Leamer": "Robust" if e[j]["lo"] * e[j]["hi"] > 0 else "Fragile", "Mean coefficient": e[j]["mean"], "Mean s.e.": e[j]["sd"], "Significant, %": 100 * e[j]["sig"], "Positive, %": 100 * e[j]["pos"], "CDF at zero, normal": e[j]["cdf"], "CDF at zero, general": e[j]["cdfg"], "Sala-i-Martin": "Robust" if e[j]["cdfg"] > .95 else "Fragile", "Regressions": e[j]["n"]} for j in oo]), "Extreme bounds analysis", "Each candidate enters with every set of one, two or three of the others (a random part of them when they are too many). Leamer (1985): robust when the bounds, coefficient ± 2 standard errors over all regressions, have the same sign. Sala-i-Martin (1997): robust when more than 95% of the weighted distribution lies on one side of zero.", digits=3)
        k = oo[:14]
        f = go.Figure()
        for i, j in enumerate(k):
            s = M.sd[j] if np.isfinite(M.sd[j]) else 1.
            f.add_violin(x=e[j]["B"] * s, y=[cn[j]] * len(e[j]["B"]), orientation="h", line_color=pl.main()[0] if e[j]["cdfg"] > .95 else "#b9a98a", fillcolor=pl.rgba(pl.main()[0], .35) if e[j]["cdfg"] > .95 else pl.rgba("#c9b99a", .4), points=False, box_visible=True, showlegend=False)
        f.add_vline(x=0, line=dict(color=pl.main()[2], width=1.5, dash="dash"))
        f.update_xaxes(title_text="Coefficient for one standard deviation of the candidate")
        f.update_yaxes(autorange="reversed", type="category", automargin=True)
        R.fig(pl.finish(f, 130 + 38 * len(k), unified=False), "Coefficients over all the regressions", "Coloured: robust by Sala-i-Martin. A shape that crosses zero: the sign depends on the company.")
    if "fr" in z:
        with W["How sure is the choice?"]:
            sure(R, z, od)
    if "fc" in z:
        with W["Forecasts"]:
            fctab(R, z, p)
    with W["Honest inference"]:
        d = z["dbl"]
        R.table(pd.DataFrame([{"Candidate": cn[j], "Effect": cell(a[0], 4) + star(a[2]), "Standard error": a[1], "95% interval": f"[{cell(a[0] - 1.96 * a[1], 4)}, {cell(a[0] + 1.96 * a[1], 4)}]", "p-value": pval(a[2]), "Holm p-value": pval(h), "Votes": f"{int(V[j].sum())} of {len(L)}", "Controls": len(a[3])} for (j, a), h in zip(enumerate(d), holm([a[2] for a in d]))]).iloc[np.argsort([a[2] for a in d])], "Effect of each candidate after double selection", f"Belloni, Chernozhukov and Hansen (2014): the controls are chosen by a lasso for the dependent variable and by another for the candidate. These p-values stay valid although controls were chosen. Holm: allows for the {P} tests. {STARS} Standard errors: {VCE[x['vce']].lower()}.")
        i = np.argsort([a[2] for a in d])[:20]
        s = [M.sd[j] if np.isfinite(M.sd[j]) else 1 for j in i]
        f = go.Figure(go.Scatter(x=[d[j][0] * u for j, u in zip(i, s)], y=[cn[j] for j in i], mode="markers", marker=dict(size=10, color=[pl.main()[0] if d[j][2] < .05 else "#b9a98a" for j in i]), error_x=dict(type="data", array=[1.96 * d[j][1] * u for j, u in zip(i, s)], color="#8a7a5c", thickness=2), hovertemplate="%{y}: %{x:.4g}<extra></extra>"))
        f.add_vline(x=0, line=dict(color=pl.main()[2], width=1.4, dash="dash"))
        f.update_yaxes(autorange="reversed", type="category", automargin=True)
        f.update_xaxes(title_text="Effect of one standard deviation, 95% interval")
        R.fig(pl.finish(f, 120 + 27 * len(i), unified=False), "Effects after double selection", "Coloured: significant at 5%.")
        st.markdown("**Second check: choose in one half, estimate in the other**")
        n = M.n
        rows = []
        for a, (u, v) in {"Chosen in the first half": (slice(0, n // 2), slice(n // 2, n)), "Chosen in the second half": (slice(n // 2, n), slice(0, n // 2))}.items():
            try:
                k = E.choose(E.Data(z["y"][u], z["X"][u], z["B"][u]), "lasso", dict(x, crit="bic"))["ix"]
                m = lsq.LS(z["y"][v], np.column_stack([z["X"][v][:, k], z["B"][v]]), None, x["vce"], x["bw"] if x["vce"] == "hac" else None)
                rows += [{"Split": a, "Regressor": cn[j], "Estimate in the other half": cell(m.b[c], 4) + star(m.p[c]), "Standard error": m.se[c], "p-value": pval(m.p[c])} for c, j in enumerate(k)]
            except BADE:
                pass
        if rows:
            R.table(pd.DataFrame(rows), "Sample splitting", f"Lasso with BIC. The estimates use periods that did not take part in the choice. {STARS}")
        else:
            st.info("The lasso chooses nothing in the halves, or they are too short.")
    with W["The chosen model"]:
        a = st.selectbox("Method", L, format_func=E.NAME.get, key=o.k("mm"))
        m = z["fit"][a]
        if m is None:
            st.info("This method chooses nothing and there are no fixed terms.")
        else:
            coeftab(R, m.names, m.b, m.se, f"Regression chosen by: {E.NAME[a]}", f"Standard errors: {VCE[x['vce']].lower()}. {m.n} periods. R² {m.r2:.4f}, adjusted {m.ar2:.4f}. The p-values ignore the choice.", df=m.df)
            u = E.subsets.__globals__["Data"](z["y"], z["X"], z["B"])
            left = [j for j in range(P) if j not in RR[a]["ix"]]
            if left and M.n - P - M.kf > 5:
                r1, r0 = u.fit(range(P))[1], u.fit(RR[a]["ix"])[1]
                k, dd = len(left), M.n - P - M.kf
                F = max((r0 - r1) / k / (r1 / dd), 0)
                testtab(R, [(f"The {k} regressors left out, F({k}, {dd})", F, float(stats.f.sf(F, k, dd)), "they add nothing")], "Was something important left out?", STARS.replace("significant", "rejected"))
            R.fig(fitfig(p, tm, m.y, m.fit, N[0]), "Observed and fitted values")
            U = st.tabs(["Residual tests", "Stability"])
            with U[0]:
                dg.tabs(R, m, p, tm, z["bd"].get(a), key=a, **({"off": "The bootstrap tests are computed for the first method of the list. Put this method first and estimate again."} if x.get("db") else {}))
            with U[1]:
                stab(R, m, p, tm, key=a)
    with W["The candidates"]:
        c = [float(np.corrcoef(M.X[:, j], M.y)[0, 1]) if np.isfinite(M.sd[j]) else np.nan for j in range(P)]
        q = np.argsort(-np.abs(np.nan_to_num(c)))
        R.table(pd.DataFrame([{"Candidate": cn[j], "Correlation": c[j], "t, one at a time": cell(float(M.t([j])[0][0]), 2) + star(2 * stats.t.sf(abs(float(M.t([j])[0][0])), M.n - M.kf - 1)) if np.isfinite(M.sd[j]) else "", "Mean": z["X"][:, j].mean(), "Standard deviation": z["X"][:, j].std()} for j in q]), "Each candidate by itself", f"After the terms that are always kept. {STARS}")
        k = q[:25]
        R.fig(pl.heat(np.corrcoef(M.X[:, k].T), [cn[j] for j in k], [cn[j] for j in k], "Correlation", zmin=-1, zmax=1, mid=0, height=min(900, 160 + 26 * len(k))), "Correlations among the candidates", "Strong correlations make the choice between two regressors a matter of chance.")
        if z["pre"]:
            order(R, z, p, N, z["D"], z["t"])
    R.export()


def holm(p):
    p = np.where(np.isfinite(p), p, 1.)
    i = np.argsort(p)
    a = np.minimum(np.maximum.accumulate(p[i] * (len(p) - np.arange(len(p)))), 1)
    out = np.empty(len(p))
    out[i] = a
    return out


def howmade(R, z, o):
    RR, cn, M, x = z["R"], z["cn"], z["M"], z["x"]
    a = st.selectbox("Method", [a for a in RR if a != "bma"] or list(RR), format_func=E.NAME.get, key=o.k("hm"))
    r = RR[a]
    ix = set(r["ix"])
    if a in ("lasso", "alasso", "enet", "scad", "mcp", "boost"):
        B = r["B"]
        l = np.log10(r["L"]) if a != "boost" else np.arange(len(B))
        big = np.argsort(-np.abs(B).max(0))[:20]
        f = go.Figure()
        for i, j in enumerate(big):
            f.add_scatter(x=l, y=B[:, j], mode="lines", name=cn[j], line=dict(color=CAT[i % len(CAT)] if j in ix else "#cfc4ab", width=2.2 if j in ix else 1.2), hovertemplate="%{y:.3g}")
        f.add_vline(x=float(l[r["i"]]), line=dict(color=pl.main()[2], width=1.8, dash="dash"))
        f.update_xaxes(title_text="Penalty, log₁₀ λ" if a != "boost" else "Steps", **({"autorange": "reversed"} if a != "boost" else {}))
        f.update_yaxes(title_text="Coefficient, standard units")
        R.fig(pl.finish(f, 430, True, False), f"Path of the coefficients: {E.NAME[a]}", "Dashed: the choice. Coloured lines: chosen regressors." + (" Grey lines: not chosen." if a != "boost" else ""))
        c = np.where(np.isfinite(r["c"]), r["c"], np.nan)
        f = pl.lines(l, [c], ["Criterion"], E.IC[x["crit"]] if a != "boost" else "AICc", "Penalty, log₁₀ λ" if a != "boost" else "Steps", height=320)
        f.add_vline(x=float(l[r["i"]]), line=dict(color=pl.main()[2], width=1.8, dash="dash"))
        if a != "boost":
            f.update_xaxes(autorange="reversed")
        R.fig(f, "Criterion along the path")
        R.table(pd.DataFrame([{"Regressor": cn[j], "Shrunken coefficient": r["b"][j], "Least squares after the choice": v} for j, v in zip(r["ix"], M.fit(r["ix"])[0] / M.sd[r["ix"]] if r["ix"] else [])]) if r["ix"] else pd.DataFrame([{"Regressor": "none"}]), "Coefficients", "The penalty pulls the coefficients towards zero; least squares on the chosen regressors removes that.")
    elif a in ("fwd", "bwd", "step") or a == "best" and "path" in r:
        if r["path"]:
            R.table(pd.DataFrame([{"Step": i + 1, "Move": "Enters" if q[0] == "in" else "Leaves", "Regressor": cn[q[1]], "p-value" if x["by"] == "p" else E.IC[x["crit"]]: q[2], "Regressors": q[3], "R²": 1 - q[4] / float(((z["y"] - z["y"].mean()) ** 2).sum())} for i, q in enumerate(r["path"])]), "Steps")
            R.fig(pl.lines(np.arange(1, len(r["path"]) + 1), [[q[2] for q in r["path"]]], ["Criterion"], "p-value" if x["by"] == "p" else E.IC[x["crit"]], "Step", markers=True, height=320), "Criterion at each step")
        else:
            st.info("No step improves the criterion.")
    elif a == "best":
        q = sorted(r["list"], key=lambda b: M.crit(b[2], b[0], x["crit"] if x["crit"] != "cv" else "bic"))[:15]
        u = sorted({j for b in q for j in b[1]}, key=lambda j: -sum(j in b[1] for b in q))
        f = go.Figure(go.Heatmap(z=[[1 if j in b[1] else 0 for b in q] for j in u], x=[str(i + 1) for i in range(len(q))], y=[cn[j] for j in u], colorscale=[[0, "#f3eee2"], [1, pl.main()[0]]], zmin=0, zmax=1, showscale=False, xgap=2, ygap=2, hovertemplate="%{y}, model %{x}<extra></extra>"))
        f.update_yaxes(autorange="reversed", type="category", automargin=True, showgrid=False)
        f.update_xaxes(title_text="Model, best first", type="category", showgrid=False)
        R.fig(pl.finish(f, 130 + 24 * max(len(u), 2), unified=False), "The 15 best models", "Coloured: in the model.")
        R.table(pd.DataFrame([{"Model": i + 1, "Regressors": ", ".join(cn[j] for j in b[1]) or "none", "Size": b[0], **{k: M.crit(b[2], b[0], c) for k, c in (("BIC", "bic"), ("AIC", "aic"), ("AICc", "aicc"), ("Hannan-Quinn", "hq"))}} for i, b in enumerate(q)]), "The 15 best models")
    elif a == "ocmt":
        for i, (T_, c, new) in enumerate(r["stages"]):
            k = [j for j in np.argsort(-np.abs(np.nan_to_num(T_))) if np.isfinite(T_[j])][:30]
            f = go.Figure(go.Bar(y=[cn[j] for j in k], x=[T_[j] for j in k], orientation="h", marker_color=[pl.main()[0] if j in new else "#c9b99a" for j in k], hovertemplate="%{y}: %{x:.2f}<extra></extra>"))
            for s in (c, -c):
                f.add_vline(x=s, line=dict(color=pl.main()[2], width=1.6, dash="dash"))
            f.update_yaxes(autorange="reversed", type="category", automargin=True)
            f.update_xaxes(title_text="t statistic")
            R.fig(pl.finish(f, 110 + 23 * len(k), unified=False), f"Stage {i + 1}: each candidate one at a time", f"Dashed: critical value {c:.2f}, which allows for {M.p} candidates." + (" Given the regressors chosen before." if i else "") + (f" Enter: {', '.join(cn[j] for j in new)}." if new else " Nothing enters, so the search ends."))
    elif a == "stab":
        l = np.log10(r["L"])
        f = go.Figure()
        for i, j in enumerate(np.argsort(-r["freq"])[:20]):
            f.add_scatter(x=l, y=r["path"][:, j], mode="lines", name=cn[j], line=dict(color=CAT[i % len(CAT)] if j in ix else "#cfc4ab", width=2.2 if j in ix else 1.2), hovertemplate="%{y:.2f}")
        f.add_hline(y=r["cut"], line=dict(color=pl.main()[2], width=1.6, dash="dash"))
        f.update_xaxes(title_text="Penalty, log₁₀ λ", autorange="reversed")
        f.update_yaxes(title_text="Share of the half samples")
        R.fig(pl.finish(f, 420, True, False), "Stability paths")
        R.table(pd.DataFrame([{"Candidate": cn[j], "Chosen, % of the half samples": 100 * r["freq"][j], "Stable": "Yes" if j in ix else "No"} for j in np.argsort(-r["freq"])]), "Selection frequencies", f"The first {r['q']} regressors of the lasso path in each half sample; limit {r['cut']:g}. Under the conditions of Meinshausen and Bühlmann (2010), at most {r['bound']:.2f} false choices are expected.", digits=1)
    elif a == "forest":
        k = np.argsort(-r["imp"])[:30]
        f = go.Figure(go.Bar(y=[cn[j] for j in k], x=[100 * r["imp"][j] for j in k], orientation="h", marker_color=[pl.main()[0] if j in ix else "#c9b99a" for j in k], hovertemplate="%{y}: %{x:.2f}%<extra></extra>"))
        f.add_vline(x=100 * r["shadow"], line=dict(color=pl.main()[2], width=1.6, dash="dash"))
        f.update_yaxes(autorange="reversed", type="category", automargin=True)
        f.update_xaxes(title_text="Importance in the trees, %")
        R.fig(pl.finish(f, 110 + 23 * len(k), unified=False), "Importance against shuffled copies", "Dashed: mean importance of the best shuffled copy. Coloured: better than the best copy more often than chance.")
        R.table(pd.DataFrame([{"Candidate": cn[j], "Importance, %": 100 * r["imp"][j], "Beats the best copy, % of the runs": 100 * r["hits"][j], "p-value": pval(r["p"][j])} for j in k]), "Random forest with shadows", digits=2)
    elif a == "plug":
        R.table(pd.DataFrame([{"Candidate": cn[j], "Loading": r["load"][j], "Score of the empty model": abs(M.g[j]), "Penalty": r["lam"] * r["load"][j], "Chosen": "Yes" if j in ix else "No"} for j in np.argsort(-np.abs(M.g))]), "Theoretical penalty", "Belloni, Chen, Chernozhukov and Hansen (2012). The penalty comes from theory and not from a search, so few irrelevant regressors enter.")
    elif a == "gets":
        R.table(pd.DataFrame([{"Paths of simplification": r["paths"], "Models estimated": r["count"], "Regressors kept": len(ix), "Chosen": ", ".join(cn[j] for j in r["ix"]) or "none"}]), "General to specific", "The complete search with its terminal models and tests is on the page General-to-specific modelling.")


def bmatab(R, q, cn, x):
    P = len(cn)
    o = np.argsort(-q["pip"])
    R.table(pd.DataFrame([{"Candidate": cn[j], "Probability of being in the model": q["pip"][j], "Mean of the coefficient": q["mean"][j], "Standard deviation": q["sd"][j], "Positive, given that it is in": q["pos"][j]} for j in o]), "Posterior of each candidate", f"{E.GP[x['gp']]}; {E.MP[x['mp']][0].lower() + E.MP[x['mp']][1:]}. " + ("All models were computed." if q["exact"] is True else f"Random walk over the models; correlation of visits and exact probabilities {q['exact']:.3f}, near one is good.") + " Above 0.5: in the median model. 0.5 to 0.75 weak, 0.75 to 0.95 positive, above 0.95 strong evidence (Raftery 1995).")
    k = o[:30]
    f = go.Figure(go.Bar(y=[cn[j] for j in k], x=[q["pip"][j] for j in k], orientation="h", marker_color=[pl.main()[0] if q["pip"][j] > .5 else "#c9b99a" for j in k], hovertemplate="%{y}: %{x:.3f}<extra></extra>"))
    f.add_vline(x=.5, line=dict(color=pl.main()[2], width=1.6, dash="dash"))
    f.update_yaxes(autorange="reversed", type="category", automargin=True)
    f.update_xaxes(title_text="Posterior probability", range=[0, 1.02])
    R.fig(pl.finish(f, 110 + 23 * len(k), unified=False), "Probability that each candidate belongs to the model")
    m = q["models"][:60]
    c = np.cumsum(q["prob"][:60])
    w = q["prob"][:60]
    sg = np.sign(q["mean"])
    f = go.Figure()
    for v, cl, nme in ((1, pl.main()[0], "Positive"), (-1, pl.main()[2], "Negative")):
        X, Y, Wd = [], [], []
        for i, a in enumerate(m):
            for r, j in enumerate(k):
                if j in a and (sg[j] or 1) == v:
                    X.append(c[i] - w[i] / 2)
                    Y.append(cn[j])
                    Wd.append(w[i])
        f.add_bar(x=Wd, base=[a - b / 2 for a, b in zip(X, Wd)], y=Y, orientation="h", marker=dict(color=cl, line=dict(color="white", width=.4)), name=nme, hoverinfo="skip")
    f.update_layout(barmode="overlay", bargap=.12)
    f.update_yaxes(categoryorder="array", categoryarray=[cn[j] for j in k][::-1], type="category", automargin=True)
    f.update_xaxes(title_text="Cumulated probability of the models")
    R.fig(pl.finish(f, 130 + 23 * len(k), True, False), "The most probable models", "Each column is a model, as wide as its probability; coloured: the candidate is in it.")
    R.table(pd.DataFrame([{"Model": i + 1, "Probability": q["prob"][i], "Cumulated": c[i], "Size": len(a), "Regressors": ", ".join(cn[j] for j in a) or "none"} for i, a in enumerate(q["models"][:20])]), "The 20 most probable models")
    s = q["size"]
    h = np.arange(P + 1)
    pr = np.ones(P + 1) / (P + 1) if x["mp"] == "beta" else stats.binom.pmf(h, P, .5)
    u = max(4, int(np.max(np.flatnonzero(s > 1e-4))) + 2) if s.max() > 0 else P
    R.fig(pl.bars(h[:u + 1], [s[:u + 1], pr[:u + 1]], "Probability", "Number of regressors", ["After the data", "Before the data"]), "Size of the model", f"Mean size {float(h @ s):.2f}.")


def sure(R, z, od):
    fr, nul, cn, x = z["fr"], z["nul"], z["cn"], z["x"]
    ms = list(fr)
    A = np.array([fr[a] for a in ms])
    k = [j for j in np.argsort(-A.mean(0))][:30]
    R.fig(pl.heat(100 * A[:, k].T, [S[a] for a in ms], [cn[j] for j in k], "% of the samples", zmin=0, zmax=100, fmt=".0f"), "How often is each candidate chosen again?", f"{x['B']} samples made of blocks of periods. Near 100: the choice does not hang on a few periods. Near 50: a matter of chance.")
    v = np.array([[j in z["R"][a]["ix"] for j in range(len(cn))] for a in ms])
    R.table(pd.DataFrame([{"Method": E.NAME[a], "Chosen in the data": int(v[i].sum()), "Mean number in the samples": float(fr[a].sum()), "Mean frequency of the chosen, %": 100 * float(fr[a][v[i]].mean()) if v[i].any() else np.nan, "Mean frequency of the others, %": 100 * float(fr[a][~v[i]].mean()) if (~v[i]).any() else np.nan, "False choices when nothing matters": float(nul[a].sum()), "Share of the candidates, %": 100 * float(nul[a].mean())} for i, a in enumerate(ms)]), "Reliability of the methods with these data", "Last two columns: the dependent variable was replaced by blocks of itself in random order, so no candidate matters and every choice is false. A good method chooses often what it chose, and nothing here.", digits=2)
    R.fig(pl.bars([S[a] for a in ms], [[float(nul[a].sum()) for a in ms]], "Mean number of false choices"), "False choices when no candidate matters")


def fctab(R, z, p):
    T, F, NN, A = z["fc"]
    y, tm, cn = z["y"][T], z["tm"], z["cn"]
    nme = lambda a: {"all": "All the candidates", "none": "Only the terms always kept"}.get(a) or E.NAME[a]
    e = {a: y - v for a, v in F.items()}
    e = {a: v for a, v in e.items()}
    if len(e) > 2:
        F = dict(F, mean=np.mean([F[a] for a in NN if a in F], 0))
        e["mean"] = y - F["mean"]
    lab = lambda a: "Mean of the methods" if a == "mean" else nme(a)
    ms = {a: float(np.mean(v ** 2)) for a, v in e.items()}
    P = dict(zip(e, FC.mcs(np.column_stack([v ** 2 for v in e.values()]), 999))) if len(y) >= 10 else {}
    d = []
    for a, v in e.items():
        r = {"Method": lab(a), "RMSE": math.sqrt(ms[a]), "Mean absolute error": float(np.mean(np.abs(v))), "Ratio to no candidate": math.sqrt(ms[a] / ms["none"]) if "none" in ms else np.nan}
        if a != "none" and "none" in F:
            r["Clark-West, p"] = FC.clarkwest(y, F["none"], F[a])[1]
        if P:
            r["In the set of the best, p"] = P[a]
        r["Mean number chosen"] = float(np.mean([len(b) for b in NN[a]])) if a in NN else np.nan
        d.append(r)
    R.table(pd.DataFrame(d).sort_values("RMSE"), "Forecasts one period ahead", f"{len(y)} forecasts from {p.tlab(tm[T[0]])} on, with observed regressors. The choice is repeated every {z['x']['every']} periods with the data known then, so it cannot look ahead. Clark and West (2007): small p-value, better than without candidates. Set of the best: Hansen, Lunde and Nason (2011).")
    b = sorted((a for a in e if a not in ("all", "none")), key=ms.get)[:3]
    t = p.time(tm[T])
    R.fig(pl.lines(t, [y] + [F[a] for a in b], [z["N"][0]] + [lab(a) for a in b], z["N"][0], colors=[pl.INK] + CAT, height=380), "Forecasts of the three best methods")
    if "none" in e:
        k = [a for a in e if a != "none"][:9]
        R.fig(pl.lines(t, [np.cumsum(e["none"] ** 2 - e[a] ** 2) for a in k], [lab(a) for a in k], "Cumulated gain", zero=True, height=380), "Gain over the model without candidates", "Squared errors without candidates less those of each method, added up. Rising line: the chosen regressors help.")
    a = st.selectbox("Choices over time of", list(NN), format_func=nme, key=f"{R.key}_cot")
    u = sorted({j for q in NN[a] for j in q}, key=lambda j: -sum(j in q for q in NN[a]))[:30]
    if u:
        f = go.Figure(go.Heatmap(z=[[1 if j in q else 0 for q in NN[a]] for j in u], x=[p.tlab(tm[i]) for i in A], y=[cn[j] for j in u], colorscale=[[0, "#f3eee2"], [1, pl.main()[0]]], zmin=0, zmax=1, showscale=False, xgap=1, ygap=1.5, hovertemplate="%{y}, %{x}<extra></extra>"))
        f.update_yaxes(autorange="reversed", type="category", automargin=True, showgrid=False)
        f.update_xaxes(type="category", showgrid=False)
        R.fig(pl.finish(f, 130 + 23 * len(u), unified=False), "Is the choice stable over time?", "Coloured: chosen with the data known at that date.")
