"""General-to-specific modelling of the mean and of the variance."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from engine import diag as D_, gets as G, lsq, post as PE, tse
from engine.base import ModelError
from ui import plots as pl
from ui.colors import CAT
from ui.kit import Opt, advanced, header, panel, report, run
from ui.report import cell, pval, peq
from . import diagtabs as dg
from .ardl import stab
from .reg1 import forecasts
from .regkit import STARS, coeftab, data, fitfig, fixed, order, yx

VC = {"ols": "ols", "hc": "hc1", "nw": "hac"}


def nums(s):
    try:
        return [int(float(a)) for a in str(s).replace(",", " ").replace(";", " ").split()]
    except ValueError:
        raise ModelError("Type whole numbers separated by spaces.") from None


def page_gets():
    header("General-to-specific modelling", "filter_alt", "Starts from a general model with many regressors and lags, follows every path of simplification that the tests accept, and chooses among the final models. The same search is available for the variance.",
           "Hoover and Perez (1999); Hendry and Krolzig (2005); Sucarrat and Escribano (2012); Pretis, Reade and Sucarrat (2018); Clarke (2014)", "gets")
    p = panel()
    o = Opt("gets", p)
    n = len(p.df)
    sm = n < 60
    with st.container(border=True, key="opt_gets"):
        y, xs = yx(o, p, nx=2 if sm else 4, how="auto", mx=15, need=0, label="Candidate regressors")
        c = st.columns([1.1, 1.3, 1.1, 1.1, 1.2, 1.4])
        o.int(c[0], "py", "Lags of " + str(y), 1 if sm else 4, 0, 24)
        o.text(c[1], "qx", "Lags of the regressors", "1" if sm else "3", help="One number for all, or one for each regressor in the order chosen.")
        o.num(c[2], "p", "Level to stay", .05, .0001, .5, step=.01, fmt="%.4f", help="A term leaves when its p-value is larger. With many candidates use 0.01.")
        o.sel(c[3], "ic", "Final choice by", G.IC)
        o.sel(c[4], "vc", "Standard errors", G.VC)
        o.multi(c[5], "keep", "Always kept", [y] + xs, [], help="All the lags of these series stay in the model. The constant, trend, seasons and dummies also stay unless you change it below.")
        with advanced("Search and residual tests"):
            c = st.columns([1.2, 1.1, 1.1, 1.1, 1.1, 1.1])
            o.tog(c[0], "pet", "Joint test against the general model", True, help="Each deletion must be accepted jointly with all the earlier ones.")
            o.num(c[1], "wald", "Its level", .05, .0001, .5, step=.01, fmt="%.4f", off=not o.val["pet"])
            o.int(c[2], "most", "Largest number of paths, 0 all", 0, 0, 200)
            o.tog(c[3], "one", "Try dropping all at once", True)
            o.tog(c[4], "gum", "General model may win", False)
            o.tog(c[5], "empty", "Empty model may win", False)
            c = st.columns([1.2, .8, .8, 1.2, .8, .8, 1.2, .8])
            for i, (k, l, v) in enumerate((("ar", "Serial correlation", 2), ("ar2", "ARCH", 1))):
                w = o.tog(c[3 * i], k, f"Test {l.lower() if i == 0 else l}", i == 0)
                o.int(c[3 * i + 1], k + "L", "Lags" + " " * i, v, 1, 24, off=not w)
                o.num(c[3 * i + 2], k + "p", "Level" + " " * i, .025, .0001, .2, step=.005, fmt="%.4f", off=not w)
            w = o.tog(c[6], "jb", "Test normality", False)
            o.num(c[7], "jbp", "Level  ", .01, .0001, .2, step=.005, fmt="%.4f", off=not w)
            c = st.columns([1.3, 1, 1.5, 1, 2])
            o.tog(c[0], "kfix", "Constant and fixed terms stay", True)
            o.int(c[1], "B", "Repeated searches", 100, 0, 1000, step=50, help="Bootstrap samples that show how often each term is retained, and simulated series that show how many irrelevant terms the search keeps.")
            o.int(c[2], "hold", "Periods for the forecast comparison", max(3, min(24, n // 6)), 0, max(3, n // 3))
            o.int(c[3], "seed", "Random seed", 1, 0, 10 ** 6)
            c = st.columns([1.5, 1, 1, 1.5, 1.4, 1.2])
            v = o.tog(c[0], "var", "Model the variance too", not sm)
            o.int(c[1], "va", "ARCH terms", 3, 0, 12, off=not v)
            o.int(c[2], "vs", "After falls", 1, 0, 6, off=not v)
            o.text(c[3], "ve", "Moving averages of e², periods", "", help="For example 5 12. Leave empty for none.")
            o.multi(c[4], "vx", "Series in the variance", xs, [], off=not v)
            o.num(c[5], "vp", "Level to stay ", .05, .0001, .5, step=.01, fmt="%.4f", off=not v)
        dg.options(o, n)
        fixed(o, p, [y] + xs)

    def go_(cb):
        x = o.val
        D, t, N, F, Fn = data(p, x, [x["y"]] + list(x["x"]))
        k = D.shape[1] - 1
        q = nums(x["qx"])
        q = q * k if len(q) == 1 else q
        if len(q) != k and k or (q and (min(q) < 0 or max(q) > 24)):
            raise ModelError(f"Lags of the regressors: type one number, or {k} numbers between 0 and 24.")
        Z, nm, g = tse.design(D[:, 0], D[:, 1:], N[0], N[1:], x["py"], q[:k], F, Fn)
        ok = np.isfinite(Z).all(1)
        at = np.flatnonzero(ok)
        Y, X = D[ok, 0], Z[ok]
        if len(Y) - X.shape[1] < 5:
            raise ModelError(f"The general model has {X.shape[1]} terms for {len(Y)} periods. Use fewer lags or fewer candidates.")
        m0 = lsq.LS(Y, X, nm, VC[x["vc"]])
        keep = set(g["fix"]) if x["kfix"] else set()
        for v in x["keep"]:
            keep |= set(g["y"]) if v == x["y"] else set(g[N[1 + list(x["x"]).index(v)]]) if v in x["x"] else set()
        s = dict(p=x["p"], wald=x["wald"], pet=x["pet"], keep=sorted(keep))
        T = dict(ar=(x["arL"], x["arp"]) if x["ar"] else None, arch=(x["ar2L"], x["ar2p"]) if x["ar2"] else None, jb=x["jbp"] if x["jb"] else None)
        E = G.Est(Y, X, x["vc"], x["ic"], **T)
        r = G.search(E, gum=x["gum"], one=x["one"], empty=x["empty"], most=x["most"] or None, cb=lambda a: cb(.3 * a), **s)
        z = dict(D=D, t=t, N=N, at=at, m0=m0, r=r, nm=nm, g=g, keep=sorted(keep), pre=PE.orders(N, D))
        if not r["best"]:
            e = m0.e
            z["bad"] = [(a, *G.ljung(b, c)) for a, b, c in (("Ljung-Box, serial correlation", e, x["arL"]), ("Ljung-Box, ARCH", e ** 2, x["ar2L"]))]
            return z
        ix = r["best"]["ix"]
        z["ix"] = ix
        if ix:
            z["m"] = lsq.LS(Y, X[:, ix], [nm[i] for i in ix], VC[x["vc"]])
            z["bd"] = dg.compute(D_.plain(z["m"], D[:at[0], 0], {ix.index(j): i for i, j in enumerate(g["y"], 1) if j in ix}), x, cb)
        if x["B"]:
            k2 = dict(vc=x["vc"], ic=x["ic"], wald=x["wald"], pet=x["pet"])
            z["fr"] = G.frequency(Y, X, x["p"], sorted(keep), x["B"], x["seed"], **k2)
            cb(.6)
            z["ga"] = G.gauge(X, sorted(keep), x["p"], min(x["B"], 200), x["seed"], **k2)
            cb(.8)
        h = min(x["hold"], len(Y) - X.shape[1] - 5)
        if h >= 3:
            z["os"] = (h, *G.outsample(Y, X, list(range(X.shape[1])), ix, h))
        if x["var"] and ix and (x["va"] or x["vs"] or x["vx"]):
            Xv = np.column_stack([X[:, [nm.index(a)]] for a in nm if any(a == N[1 + list(x["x"]).index(v)] for v in x["vx"])]) if x["vx"] else None
            l, V, vn, va, ve = G.logvar(z["m"].e, x["va"], x["vs"], [a for a in nums(x["ve"]) if 1 < a < len(D) // 3], Xv, [N[1 + list(x["x"]).index(v)] for v in x["vx"]])
            if len(l) - V.shape[1] > 5:
                q = G.Est(l, V, "ols", x["ic"], e0=ve)
                z["v"] = dict(r=G.search(q, x["vp"], x["wald"], x["pet"], [0]), nm=vn, at=va, l=l, X=V)
        return z
    r = run(o, go_, "Search the model")
    if not r:
        return
    z, x = r["out"], r["val"]
    s, nm, m0 = z["r"], z["nm"], z["m0"]
    R = report(o, r, "General-to-specific modelling")
    tm = z["t"][z["at"]]
    if not s["best"]:
        R.note("The general model does not pass the residual tests, so the search did not start. Add lags or regressors, or switch off the test that fails under Search and residual tests.", "warning")
        R.table(pd.DataFrame(z["bad"], columns=["Test", "Statistic", "p-value"]), "Residual tests of the general model")
        coeftab(R, nm, m0.b, m0.se, "General model", df=m0.df)
        return
    ix, m = z["ix"], z.get("m")
    R.cards({"Periods": str(m0.n), "Candidates": str(len(nm)), "Terms kept": str(len(ix)), "Paths": str(len(s["paths"])), "Final models": str(len(s["term"])), "Regressions": str(s["count"]), **({"R²": cell(m.r2, 4), "Adjusted R²": cell(m.ar2, 4)} if m else {})})
    for a in s["msg"]:
        R.note(a)
    if m is None:
        R.note("No term survives, so there is no final equation to show.", "warning")
    T = ["Final model", "Search", "How solid", "Residual tests", "Stability", "Forecasts"] + (["Variance"] if "v" in z else []) + ["General model", "Order of integration"]
    W = dict(zip(T, st.tabs(T)))
    with W["Final model"]:
        if m is not None:
            coeftab(R, m.names, m.b, m.se, "Final model", f"Standard errors: {G.VC[x['vc']]}. The p-values do not take the search into account; see How solid.", df=m.df)
            lr = [i for i in z["g"]["y"] if i in ix]
            if lr and len(z["N"]) > 1:
                a = 1 - sum(m.b[ix.index(i)] for i in lr)
                d = []
                for v in z["N"][1:]:
                    q = [ix.index(i) for i in z["g"][v] if i in ix]
                    if q and abs(a) > 1e-3:
                        b = m.b[q].sum() / a
                        h = np.zeros(m.k)
                        h[q] = 1 / a
                        h[[ix.index(i) for i in lr]] = b / a
                        d.append((v, m.b[q].sum(), b, float(np.sqrt(h @ m.V @ h))))
                if d:
                    R.table(pd.DataFrame(d, columns=["Regressor", "Sum of its coefficients", "Long-run effect", "Standard error"]), "Long-run effects", "Sum of the coefficients divided by one less the sum of the coefficients of the lagged dependent variable. Delta method.")
            R.fig(fitfig(p, tm, m.y, m.fit, z["N"][0], {"General model": m0.fit}), "Observed and fitted values")
            q = [i for i, a in enumerate(m.names) if a != "Constant" and np.ptp(m.Z[:, i]) > 0][:14]
            if q:
                sc = m.Z[:, q].std(0) / m.y.std()
                R.fig(pl.caterpillar(m.b[q] * sc, m.se[q] * sc, [m.names[i] for i in q], "", xtitle="Standard deviations of the dependent variable"), "Standardized effect of each retained term", "95% intervals.")
            i0, i1 = m0.ic(), m.ic()
            R.table(pd.DataFrame([{"Model": a, "Terms": b.k, "R²": b.r2, "Adjusted R²": b.ar2, "Standard error": np.sqrt(b.s2), **c} for a, b, c in (("General", m0, i0), ("Final", m, i1))]), "General and final model")
            de = [i for i in range(len(nm)) if i not in ix]
            if de:
                w = m0.wald(m0.pick(de))
                R.note(f"All the terms dropped, tested together in the general model: F({w['df']}, {m0.df}) = {w['F']:.3f}, p {peq(w['p'])}.")
    with W["Search"]:
        R.table(pd.DataFrame([{"Model": a["how"], "Terms": a["r"]["k"], "Criterion": a["r"]["ic"], "Log likelihood": a["r"]["ll"], "Chosen": "yes" if a is s["best"] else "", "Regressors": ", ".join(nm[i] for i in a["ix"]) or "none"} for a in sorted(s["term"], key=lambda a: a["r"]["ic"])]), "Final models of all the paths", f"{G.IC[x['ic']]} criterion per period. The smallest wins.")
        R.table(pd.DataFrame([{"Path": i + 1, "Steps": len(a), "Terms at the end": len(b), "Dropped in this order": ", ".join(nm[j] for j, w in a if w == "dropped"), "Could not be dropped": ", ".join(f"{nm[j]} ({w.split(', ')[1]})" for j, w in a if w != "dropped") or "–"} for i, (a, b) in enumerate(s["paths"])]), "Every path of the search", "Each path starts by removing one term that is not significant in the general model and then removes the least significant one at each step.")
        if s["paths"]:
            M = np.array([[1. if i in b else 0. for i in range(len(nm))] for _, b in s["paths"]])
            f = go.Figure(go.Heatmap(z=M.T, x=[str(i + 1) for i in range(len(M))], y=nm, colorscale=[[0, "#f3efe4"], [1, pl.main()[0]]], showscale=False, xgap=1, ygap=1, hovertemplate="Path %{x}<br>%{y}<extra></extra>"))
            f.update_xaxes(title_text="Path", type="category")
            f.update_yaxes(autorange="reversed", type="category", automargin=True)
            R.fig(pl.finish(f, 130 + 19 * len(nm), unified=False), "Terms kept at the end of each path")
    with W["How solid"]:
        if "fr" in z:
            a, B, L, size = z["fr"]
            f = go.Figure(go.Bar(x=100 * a, y=nm, orientation="h", marker_color=[pl.main()[0] if i in ix else "#cfc6b0" for i in range(len(nm))], hovertemplate="%{y}: %{x:.0f}%<extra></extra>"))
            f.update_xaxes(title_text="% of the samples", range=[0, 100])
            f.update_yaxes(autorange="reversed", type="category", automargin=True)
            R.fig(pl.finish(f, 130 + 19 * len(nm), unified=False), "How often each term survives the search", f"{B} samples made of blocks of {L} periods, each one searched again. Dark bars: terms of the final model.", data=pd.DataFrame({"Term": nm, "Share": a, "In the final model": [i in ix for i in range(len(nm))]}))
            g, c = z["ga"]
            R.table(pd.DataFrame([{"Candidates that can leave": c, "Level": x["p"], "Irrelevant terms kept, share": g, "Irrelevant terms kept, number": g * c, "Average size over the samples": float(np.mean(size)) if size else np.nan}]), "Terms kept by chance", "From series of pure noise searched with the same candidates. The number says how many of the retained terms may be there by chance.")
        else:
            R.note("Set the number of repeated searches above zero to fill this part.")
    with W["Residual tests"]:
        if m is not None:
            dg.tabs(R, m, p, tm, z.get("bd"))
    with W["Stability"]:
        if m is not None and m.n - m.k > 8:
            stab(R, m, p, tm)
    with W["Forecasts"]:
        if "os" in z:
            h, E, F = z["os"]
            nn = ["General model", "Final model", "Mean of the past"]
            rm = np.sqrt((E ** 2).mean(0))
            R.table(pd.DataFrame([{"Model": a, "Root mean squared error": rm[i], "Mean absolute error": np.abs(E[:, i]).mean(), "Over the mean of the past": rm[i] / rm[2]} for i, a in enumerate(nn)]), f"Errors one period ahead, last {h} periods", "The coefficients are updated every period; the list of terms is the one found with the whole sample, which favours the final model a little.")
            R.fig(pl.lines(p.time(tm[-h:]), [m0.y[-h:], F[:, 0], F[:, 1]], [z["N"][0]] + nn[:2], z["N"][0]), "Forecasts one period ahead")
        if m is not None:
            forecasts(o, R, z, m, p, tm)
    if "v" in z:
        with W["Variance"]:
            v = z["v"]
            q, vn = v["r"], v["nm"]
            b = q["best"]
            g = q["gum"]
            coeftab(R, vn, g["b"], g["se"], "Logarithm of the variance: general model", "log e² on its past, estimated by least squares.", df=len(v["l"]) - g["k"])
            if b:
                rr = b["r"]
                coeftab(R, [vn[i] for i in rr["ix"]], rr["b"], rr["se"], "Logarithm of the variance: final model", "The constant holds the shift that comes from taking logarithms." if len(rr["ix"]) > 1 else "Only the constant survives: the variance looks constant.", df=len(v["l"]) - rr["k"])
                e0 = m.e[v["at"]]
                h = e0 / rr["z"]
                sd = np.abs(h)
                R.fig(pl.lines(p.time(tm[v["at"]]), [np.abs(e0), sd], ["Absolute residual", "Conditional standard deviation"], "", colors=["#cbbf9f", CAT[1]]), "Conditional standard deviation of the errors")
                d = [{"Residuals": a, "Lags": l, "Serial correlation, p": G.ljung(u, l)[1], "ARCH, p": G.ljung(u ** 2, l)[1]} for a, u in (("Of the mean equation", e0), ("Divided by the standard deviation", rr["z"])) for l in (1, 4)]
                R.table(pd.DataFrame(d), "What is left in the residuals")
    with W["General model"]:
        coeftab(R, nm, m0.b, m0.se, "General model", f"Always kept: {', '.join(nm[i] for i in z['keep']) or 'none'}.", df=m0.df)
    with W["Order of integration"]:
        order(R, z, p, z["N"], z["D"], z["t"])
    R.export()
