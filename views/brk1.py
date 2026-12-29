"""Structural breaks in regression, indicator saturation, coefficients that move over time."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from scipy import stats
from engine import brk as E, diag as G, lsq, post as PE, sat as SA, tvp as TV
from engine.base import ModelError
from ui import plots as pl
from ui.colors import CAT
from ui.kit import Opt, advanced, header, panel, report, run
from ui.report import cell, pval, peq
from . import diagtabs as dg, surf
from .brkkit import build, changing, codes, equation, spans, split
from .common import star
from .regkit import STARS, VCE, ctab, coeftab, fitfig, fixed, marks, order, testtab

LEV = {1: "10%", 2: "5%", 3: "2.5%", 4: "1%"}
PICK = {"seq": "Sequential tests", "glob": "supF(l+1|l) on the global dates", "bic": "BIC", "lwz": "LWZ criterion", "kt": "Kurozumi-Tuvaandorj criterion", "typed": "Typed by me"}
REF_BP = "Bai and Perron (1998, 2003); Perron, Yamamoto and Zhou (2020); Qu and Perron (2007); Liu, Wu and Zidek (1997); Kurozumi and Tuvaandorj (2011)"


def _st(v, cv):
    """Stars from critical values at 10, 5, 2.5 and 1%."""
    return "" if cv[2] is None else "***" if v > (cv[4] or np.inf) else "**" if v > cv[2] else "*" if v > cv[1] else ""


def page_bp():
    header("Structural breaks", "bolt", "Several breaks at unknown dates in the coefficients of a regression, in the variance of its errors, or in both: tests, number of breaks, dates with intervals, estimates of each regime.",
           REF_BP, "regbreak, xtbreak, estat sbsingle")
    p = panel()
    o = Opt("bp", p)
    with st.container(border=True, key="opt_bp"):
        y, xs, c = equation(o, p, 1, need=0)
        changing(o, c, None, xs)
        c = st.columns([1, 1.2, 1.9, 1.9, 1.1])
        o.int(c[0], "M", "Most breaks", 5, 1, 9)
        tr = o.sel(c[1], "trim", "Smallest regime", [.05, .1, .15, .2, .25], index=2, help="Share of the sample. With .25 at most two or three breaks fit in the sample.")
        pk = o.sel(c[2], "pick", "Number of breaks chosen by", PICK)
        o.sel(c[3], "cov", "Errors", {"hac": "Autocorrelated, changing variance", "het": "Variance differs between regimes", "iid": "Independent, same variance"})
        o.int(c[4], "typed", "Breaks typed", 1, 0, 9, off=pk != "typed")
        c = st.columns([1.4, 2.4, 1, 1, 2])
        o.tog(c[0], "prew", "Prewhitening", True, help="Andrews and Monahan (1992), for the autocorrelated case.")
        jo = o.tog(c[1], "joint", "Also breaks in the variance of the errors", False, help="Perron, Yamamoto and Zhou (2020). Needs a few seconds more.")
        o.int(c[2], "JM", "In coefficients", 2, 1, 3, off=not jo)
        o.int(c[3], "JN", "In the variance", 2, 1, 3, off=not jo)
        o.tog(c[4], "vrob", "Variance tests for non-normal errors", True, off=not jo)
        fixed(o, p, [y] + xs)
        dg.options(o, 200)

    def go_(cb):
        x = o.val
        z = build(p, x)
        a, b = split(z, x["chg"])
        rob, hv = x["cov"] == "hac", x["cov"] != "iid"
        Z, X = z["Z"][:, a], z["Z"][:, b]
        tr = next((v for v in (.05, .1, .15, .2, .25) if v >= float(x["trim"]) and int(v * len(Z)) >= Z.shape[1] + 2), float(x["trim"]))
        z["tr"] = tr
        r = E.baiperron(z["y"], Z, X, x["M"], tr, rob, x["prew"] and rob, hv)
        m = min(x["typed"], r["M"]) if x["pick"] == "typed" else r["pick"][x["pick"]]
        bd = r["seqdates"][2] if x["pick"] == "seq" else r["D"][m - 1, :m] if m else []
        bd = np.array(bd, int)
        W = E.zbar(Z, bd) if m else Z
        nm = [f"{z['nm'][i]} · regime {j + 1}" if m else z["nm"][i] for j in range(m + 1) for i in a] + [z["nm"][i] for i in b]
        A = np.column_stack([W, X])
        if np.linalg.matrix_rank(A) < A.shape[1]:
            raise ModelError("A term does not vary within one of the regimes, so its coefficient cannot be estimated there. Keep it constant or use fewer breaks.")
        z |= dict(r=r, m=m, b=bd, a=a, bb=b, X=X, Zc=Z, ls=lsq.LS(z["y"], A, nm, "hac" if rob else "hc1" if hv else "ols"), pre=PE.orders(z["N"], z["D"]))
        z["cvse"] = E.fit(z["y"], Z, X, bd, rob, x["prew"] and rob, hv) if m else None
        z["ci"] = E.intervals(z["y"], Z, X, bd, rob, x["prew"] and rob, hv) if m else []
        z["one"] = lsq.LS(z["y"], z["Z"], z["nm"])
        if x["joint"]:
            z["J"] = E.joint(z["y"], Z, X, x["JM"], x["JN"], tr, rob, x["vrob"], x["prew"] and rob, cb)
        z["bd"] = dg.compute(G.plain(z["ls"]), x, cb)
        return z
    r = run(o, go_, "Search for breaks")
    if not r:
        return
    z, x = r["out"], r["val"]
    q, m, b = z["r"], z["m"], z["b"]
    R = report(o, r, "Structural breaks")
    C = codes(p, z, b)
    if z["tr"] != float(x["trim"]):
        R.note(f"The sample is short: the smallest regime was raised from {float(x['trim']):g} to {z['tr']:g} of the sample, so that the coefficients of each regime can be estimated.", "warning")
    R.cards({"Periods": str(q["n"]), "Breaks": str(m), "Dates": ", ".join(p.tlab(c) for c in C) or "none", "Smallest regime": f"{q['h']} periods", "R²": cell(z["ls"].r2, 4), "R² without breaks": cell(z["one"].r2, 4)})
    T = ["Tests", "Dates", "Regimes", "Choice of the number"] + (["Coefficients and variance"] if "J" in z else []) + ["Residual tests", "Order of integration"]
    W = dict(zip(T, st.tabs(T)))
    with W["Tests"]:
        rows = []
        for i in range(q["M"]):
            cv = {s: q["cv1"][s][i] for s in LEV}
            rows.append((f"supF, no break against {i + 1}", q["sf"][i], cv))
        rows += [("UDmax, no break against an unknown number", q["ud"], q["udcv"]), ("WDmax, weighted", q["wd"], q["wdcv"])]
        rows += [(f"supF({i + 1}|{i}), {i} break{'s' if i != 1 else ''} against {i + 1}", q["seq"][i], {s: q["cv2"][s][i] for s in LEV}) for i in range(1, q["M"])]
        N_ = pd.DataFrame([{"Test": n, "Statistic": v, **{f"{LEV[s]} critical value": c[s] for s in LEV}} for n, v, c in rows])
        d = N_.astype(object)
        d["Statistic"] = [cell(v, 3) + _st(v, c) for _, v, c in rows]
        R.table(d, "Tests for breaks", STARS + f" Critical values of Bai and Perron (2003) for {q['q']} changing coefficient{'s' if q['q'] > 1 else ''} and a smallest regime of {z['tr']:g} of the sample.", numbers=N_)
        f = go.Figure()
        k = np.arange(1, q["M"] + 1)
        f.add_bar(x=k, y=q["sf"], marker_color=pl.main()[0], width=.5, name="supF", hovertemplate="%{x} breaks: %{y:.2f}<extra></extra>")
        f.add_scatter(x=k, y=q["cv1"][2], mode="lines+markers", line=dict(color=pl.main()[2], width=2, dash="dash"), marker=dict(size=8), name="5% critical value", hovertemplate="%{y:.2f}")
        f.update_xaxes(title_text="Breaks", dtick=1)
        f.update_yaxes(title_text="supF")
        R.fig(pl.finish(f, 340, True, False), "supF by number of breaks")
        s = q["ssr1"]                                        # F of one break at each date
        n = q["n"]
        g = np.arange(q["h"], n - q["h"] + 1)
        if not z["bb"]:
            u = np.array([s[0, i - 1] + s[i, n - 1] for i in g])
            F = (s[0, n - 1] - u) / q["q"] / (u / (n - 2 * q["q"]))
            f = pl.lines(p.time(z["tm"][g - 1]), [F], ["F"], "F statistic")
            marks(f, p, C)
            R.fig(f, "F statistic of one break at each date", "Dashed lines: the dates chosen. Several peaks are a sign of several breaks.", data=pd.DataFrame({"Period": [p.tlab(z["tm"][i - 1]) for i in g], "F": F}))
            surf.two_dates(R, p, z, q)
    with W["Dates"]:
        if m:
            t = lambda i: p.tlab(z["tm"][int(np.clip(i, 1, len(z["y"]))) - 1])
            R.table(pd.DataFrame([{"Break": i + 1, "Last period of the regime": t(v), "First period of the next": t(v + 1), "95% interval": f"{t(c[0])} to {t(c[1])}", "90% interval": f"{t(c[2])} to {t(c[3])}"} for i, (v, c) in enumerate(zip(b, z["ci"]))]), "Dates of the breaks", "Intervals of Bai (1997) and Bai and Perron (2003); they need not be symmetric.")
        else:
            st.info("The rule chosen finds no break. Other rules are compared in the tab “Choice of the number”.")
        f = fitfig(p, z["tm"], z["y"], z["ls"].fit, z["N"][0], more={"Without breaks": z["one"].fit}, vlines=C)
        for c in z["ci"]:
            u = p.time(z["tm"][[max(c[0], 1) - 1, min(c[1], len(z["y"])) - 1]])
            f.add_vrect(x0=u[0], x1=u[1], fillcolor=pl.rgba(pl.main()[2], .1), line_width=0)
        R.fig(f, "Observed and fitted values", "Shaded: 95% intervals of the dates." if m else "", data=pd.DataFrame({"Period": [p.tlab(a) for a in z["tm"]], "Observed": z["y"], "Fitted": z["ls"].fit, "Without breaks": z["one"].fit}))
        R.table(pd.DataFrame([{"Breaks": i, "Last periods": ", ".join(t2(p, z, q["D"][i - 1, :i]))} for i in range(1, q["M"] + 1)] + [{"Breaks": f"Sequential, {LEV[s]}", "Last periods": ", ".join(t2(p, z, v)) or "none"} for s, v in q["seqdates"].items()]).astype(str), "Best dates for each number of breaks", "First the dates with the smallest sum of squares, then those of the sequential procedure at each level.")
    with W["Regimes"]:
        c, V, e = z["cvse"] if m else (z["ls"].b, z["ls"].V, z["ls"].e)
        se = np.sqrt(np.maximum(np.diag(V), 0))
        coeftab(R, z["ls"].names, c, se, "Estimates by regime", "Standard errors: " + {"hac": "robust to autocorrelation and changing variance", "het": "one variance for each regime", "iid": "usual"}[x["cov"]] + ".", df=z["ls"].df)
        sp = spans(p, z, b)
        g = [0, *b, len(z["y"])]
        k = len(z["a"])
        R.table(pd.DataFrame([{"Regime": f"{i + 1}: {sp[i]}", "Periods": g[i + 1] - g[i], "Mean of " + z["N"][0]: z["y"][g[i]:g[i + 1]].mean(), "Standard deviation": z["y"][g[i]:g[i + 1]].std(ddof=1), "Error standard deviation": e[g[i]:g[i + 1]].std()} for i in range(m + 1)]), "The regimes")
        if m:
            its = []
            xx = p.time(z["tm"])
            for j, i in enumerate(z["a"]):
                v, s = (np.concatenate([np.full(g[h + 1] - g[h], w[h * k + j]) for h in range(m + 1)]) for w in (c, se))
                its.append((v, v - 1.96 * s, v + 1.96 * s))
            R.fig(pl.panels(xx, [a[0] for a in its], [z["nm"][i] for i in z["a"]], bands=[(a[1], a[2]) for a in its]), "Coefficients over time, 95% bands")
            rows = []
            for h in range(m):
                for j, i in enumerate(z["a"]):
                    u, w = h * k + j, (h + 1) * k + j
                    s = np.sqrt(max(V[u, u] + V[w, w] - 2 * V[u, w], 1e-300))
                    rows.append((f"{z['nm'][i]}, regime {h + 1} to {h + 2}", (c[w] - c[u]) / s, 2 * stats.norm.sf(abs(c[w] - c[u]) / s), f"change {cell(c[w] - c[u], 4)}"))
            d = pd.DataFrame([{"Coefficient": a[0], "Change": a[3][7:], "z": cell(a[1], 2) + star(a[2]), "p-value": pval(a[2])} for a in rows])
            R.table(d, "Changes between neighbouring regimes", STARS + " The dates are taken as known, which is justified in large samples.")
    with W["Choice of the number"]:
        d = pd.DataFrame(q["ic"], columns=["Breaks", "Sum of squares", "R²", "BIC", "LWZ", "Kurozumi-Tuvaandorj"])
        s = d.astype(object)
        for k in ("BIC", "LWZ", "Kurozumi-Tuvaandorj"):
            s[k] = [cell(v, 4) + (" ◄" if v == d[k].min() else "") for v in d[k]]
        R.table(s, "Criteria", "◄ smallest value.", numbers=d)
        R.table(pd.DataFrame([{"Rule": PICK[k], "Breaks": v} for k, v in q["pick"].items()]), "Number of breaks by each rule", "The sequential tests are at 5%. The criteria assume errors without autocorrelation: with autocorrelated errors BIC finds too many breaks.")
        f = go.Figure()
        for j, k in enumerate(("BIC", "LWZ")):
            f.add_scatter(x=d["Breaks"], y=d[k], mode="lines+markers", name=k, line=dict(color=CAT[j], width=2.2), marker=dict(size=9), hovertemplate="%{y:.4g}")
        f.update_xaxes(title_text="Breaks", dtick=1)
        f.update_yaxes(title_text="Criterion")
        R.fig(pl.finish(f, 330, True), "Criteria by number of breaks")
    if "J" in z:
        with W["Coefficients and variance"]:
            joint_tab(R, p, z)
    with W["Residual tests"]:
        dg.tabs(R, z["ls"], p, z["tm"], z["bd"])
    with W["Order of integration"]:
        order(R, z, p, z["N"], z["D"], z["t"])


def t2(p, z, b):
    return [p.tlab(c) for c in codes(p, z, b)]


def joint_tab(R, p, z):
    J = z["J"]
    lab = lambda b: ", ".join(t2(p, z, b)) if b is not None and len(b) else "none"
    if J["both"]:
        cv = J["udcv"]
        d = pd.DataFrame([{"Breaks in coefficients": m, "Breaks in the variance": n, "supLR": cell(v[0], 3), "Dates, coefficients": lab(v[1]), "Dates, variance": lab(v[2])} for (m, n), v in J["both"].items()])
        R.table(d, "No break at all against breaks in both", f"Largest value (UDmax): {J['ud']:.3f}." + (f" Critical values: {', '.join(f'{cv[s]:.2f} at {LEV[s]}' for s in LEV if cv[s] is not None)}." if any(v is not None for v in cv.values()) else " Critical values of UDmax exist for a smallest regime of .05, .10 or .15 only."))
    d = pd.DataFrame([{"Breaks in coefficients": m, "Allowing breaks in the variance": n, "Statistic": cell(v[0], 3), "Dates": lab(v[1])} for (m, n), v in J["coef"].items()])
    R.table(d, "No break in the coefficients, whatever happens to the variance", "Compare with the supF critical values of the tab “Tests”.")
    d = pd.DataFrame([{"Breaks in the variance": n, "Allowing breaks in the coefficients": m, "supLR": cell(v[0], 3), "Dates": lab(v[2])} for (m, n), v in sorted(J["var"].items(), key=lambda a: (a[0][1], a[0][0]))])
    tr = min((.05, .1, .15, .2, .25), key=lambda a: abs(a - J["J"].h / J["J"].n))
    cv = {n: [E.cv("cv1", tr, s, 0, n - 1) for s in LEV] for n in range(1, J["N"] + 1)}
    R.table(d, "No break in the variance, whatever happens to the coefficients", "Critical values at 10, 5, 2.5 and 1%: " + "; ".join(f"{n} break{'s' if n > 1 else ''} " + ", ".join(cell(v, 2) for v in c if v is not None) for n, c in cv.items()) + ".")
    d = pd.DataFrame([{"Breaks in coefficients": m, "Breaks in the variance": n, "BIC": v[0], "Log-likelihood": v[1]} for (m, n), v in J["ic"].items()])
    s = d.astype(object)
    s["BIC"] = [cell(v, 3) + (" ◄" if v == d["BIC"].min() else "") for v in d["BIC"]]
    R.table(s, "Criterion for the two numbers", numbers=d)
    m, n = J["pick"]
    bc, bv = J["J"].best(m, n)
    e = J["J"].y - np.column_stack([E.zbar(J["J"].Z, bc) if m else J["J"].Z, J["J"].X]) @ E.ols(J["J"].y, np.column_stack([E.zbar(J["J"].Z, bc) if m else J["J"].Z, J["J"].X]))
    g = [0, *[int(v) for v in bv], len(e)]
    s = np.concatenate([np.full(b - a, e[a:b].std()) for a, b in zip(g[:-1], g[1:])])
    f = pl.lines(p.time(z["tm"]), [e], ["Residual"], "Residual")
    for w in (1.96, -1.96):
        f.add_scatter(x=p.time(z["tm"]), y=w * s, mode="lines", line=dict(color=pl.main()[2], width=2, shape="hv"), name="±1.96 standard deviations", showlegend=w > 0, hoverinfo="skip")
    marks(f, p, codes(p, z, bv))
    R.fig(pl.finish(f, 360, True), f"Residuals with {n} break{'s' if n != 1 else ''} in the variance", f"The criterion chooses {m} in the coefficients ({lab(bc)}) and {n} in the variance ({lab(bv)}).")


# ================================================================ indicator saturation
def page_sat():
    header("Indicator saturation", "flare", "An indicator for every period is offered to the regression and only the significant ones stay: outliers, level shifts, changes of trend, changes of a coefficient, all with unknown number and dates.",
           "Hendry, Johansen and Santos (2008); Castle, Doornik, Hendry and Pretis (2015); Johansen and Nielsen (2016); Jiao and Pretis (2022); Pretis, Reade and Sucarrat (2018)", "indsat; R package gets, isat")
    p = panel()
    o = Opt("sat", p)
    with st.container(border=True, key="opt_sat"):
        y, xs, c = equation(o, p, 0, need=0)
        ks = [k for k in SA.KIND if k != "pis" or p.per in (4, 12)]
        kd = o.multi(c, "kinds", "Indicators", ks, ["iis", "sis"], names=SA.KIND, help="Each kind adds about one candidate for each period. Steps find level shifts, impulses find outliers.")
        c = st.columns([1.5, 1.2, 1.3, 1.3, 1.8])
        o.num(c[0], "p", "Target size of each test", .01, .0001, .1, step=.005, fmt="%.4f", help="Expected share of false indicators. With T candidates of one kind, about p·T stay by chance. 1/T is a cautious choice.")
        o.sel(c[1], "ic", "Final choice by", {"bic": "BIC", "hq": "Hannan-Quinn", "aic": "AIC"})
        o.int(c[2], "block", "Largest block", 30, 5, 200, help="Candidates tested together.")
        o.int(c[3], "paths", "Search paths", 100, 1, 500, help="Paths started from each term that is not significant in the first model.")
        o.tog(c[4], "again", "Second pass over rejected blocks", False, help="Finds more indicators when several shifts hide each other, and keeps a few more false ones.")
        c = st.columns([1.7, 1.2, 1.7, 2.6])
        o.sel(c[0], "vce", "Standard errors", VCE)
        o.num(c[1], "delta", "Decay of the transitory changes", .7, .1, .95, step=.05, off="tc" not in kd)
        o.tog(c[2], "loop", "Repeat for several target sizes", True, help="For the outlier tests of Jiao and Pretis (2022). Uses the impulses only.")
        mv = o.multi(c[3], "mis", "Regressors whose coefficient may step", ["Lags of the dependent variable"] + xs, xs, off="mis" not in kd, help="Empty: all regressors.")
        fixed(o, p, [y] + xs)
        dg.options(o, 200)
    if not kd:
        st.warning("Choose at least one kind of indicator.")
        return

    def sets(z, kinds, x):
        ix = sorted({i for v in (x["mis"] or xs) for i in z["cat"].get(v, [])})
        out, nm, inf, S = [], [], [], []
        for k in kinds:
            if k == "mis" and not ix:
                raise ModelError("Steps in coefficients need a regressor. Choose one at the top of the page.")
            a, b, c = SA.indicators(k, len(z["y"]), lambda i: p.tlab(z["tm"][i]), p.per, z["Z"][:, ix], [z["nm"][i] for i in ix], x["delta"])
            S.append((k, a))
            nm += b
            inf += c
        return S, nm, inf

    def go_(cb):
        x = o.val
        z = build(p, x)
        n = len(z["y"])
        S, nm, inf = sets(z, x["kinds"], x)
        rep = int(x["again"]) + 1
        u, log, cnt = SA.saturate(z["y"], z["Z"], S, x["p"], x["block"], .8, x["ic"], x["paths"], rep, lambda v: cb(.7 * v))
        C = np.column_stack([c for _, c in S])[:, u]
        m = lsq.LS(z["y"], np.column_stack([z["Z"], C]), z["nm"] + [nm[i] for i in u], x["vce"])
        z |= dict(u=u, C=C, inf=[inf[i] for i in u], log=log, cnt=cnt, ls=m, one=lsq.LS(z["y"], z["Z"], z["nm"], x["vce"]), pre=PE.orders(z["N"], z["D"]), nc=len(nm))
        if x["loop"]:
            I = sets(z, ["iis"], x)[0]
            ps = [.05, .025, .01, .005]
            z["loop"] = []
            for i, a in enumerate(ps):
                v = SA.saturate(z["y"], z["Z"], I, a, x["block"], .8, x["ic"], x["paths"], 1)[0]
                z["loop"].append((a, len(v), v))
                cb(.7 + .08 * i)
        z["bd"] = dg.compute(G.plain(m), x, cb)
        return z
    r = run(o, go_, "Search for indicators")
    if not r:
        return
    z, x = r["out"], r["val"]
    m, one, inf = z["ls"], z["one"], z["inf"]
    n, k0 = m.n, len(z["nm"])
    R = report(o, r, "Indicator saturation")
    R.cards({"Periods": str(n), "Candidates": str(z["nc"]), "Indicators kept": str(len(inf)), "Expected by chance": cell(x["p"] * z["nc"], 1), "R²": cell(m.r2, 4), "R² without them": cell(one.r2, 4), "Residual standard error": cell(np.sqrt(m.s2), 4)})
    T = ["Indicators", "Mean over time", "Regression", "Outlier tests", "Search", "Residual tests", "Order of integration"]
    W = dict(zip(T, st.tabs(T)))
    tl = lambda j: p.tlab(z["tm"][j])
    x_ = p.time(z["tm"])
    with W["Indicators"]:
        if inf:
            j = np.arange(k0, m.k)
            b1, b2 = SA.debias(m.b[j], m.se[j], x["p"], n)
            A, B = ctab([m.names[i] for i in j], m.b[j], m.se[j], df=m.df, first="Indicator")
            A.insert(1, "Kind", [SA.KIND[i[0]] for i in inf])
            B.insert(1, "Kind", [SA.KIND[i[0]] for i in inf])
            A["Bias-corrected"], B["Bias-corrected"] = [cell(v, 4) for v in b2], b2
            R.table(A, "Indicators kept", STARS + " Terms that were kept because they are significant look larger than they are; the last column corrects this (Hendry and Krolzig 2005).", numbers=B)
        else:
            st.info("No indicator is significant at this target size: the equation looks stable, without outliers or shifts.")
        f = fitfig(p, z["tm"], z["y"], m.fit, z["N"][0], more={"Without indicators": one.fit})
        for kd in dict.fromkeys(i[0] for i in inf):
            q = [i[1] for i in inf if i[0] == kd]
            f.add_scatter(x=x_[q], y=z["y"][q], mode="markers", marker=dict(size=11, symbol={"iis": "circle-open", "sis": "triangle-right"}.get(kd, "diamond-open"), color=CAT[(1 + list(SA.KIND).index(kd)) % len(CAT)], line=dict(width=2.4)), name=SA.KIND[kd], hovertemplate="%{y:.4g}")
        R.fig(f, "Observed and fitted values with the dates found", data=pd.DataFrame({"Period": [p.tlab(a) for a in z["tm"]], "Observed": z["y"], "Fitted": m.fit, "Without indicators": one.fit}))
        if inf:
            j = np.arange(k0, m.k)
            f = go.Figure()
            for i, a in enumerate(inf):
                f.add_bar(x=[x_[a[1]]], y=[m.t[k0 + i]], width=None, marker_color=CAT[list(SA.KIND).index(a[0]) % len(CAT)], name=SA.KIND[a[0]], legendgroup=a[0], showlegend=a[0] not in [v[0] for v in inf[:i]], hovertemplate=m.names[k0 + i] + ": %{y:.2f}<extra></extra>")
            f = go.Figure()
            for kd in dict.fromkeys(i[0] for i in inf):
                q = [i for i, a in enumerate(inf) if a[0] == kd]
                xs_, ys_ = [], []
                for i in q:
                    xs_ += [x_[inf[i][1]], x_[inf[i][1]], None]
                    ys_ += [0, m.t[k0 + i], None]
                c_ = CAT[list(SA.KIND).index(kd) % len(CAT)]
                f.add_scatter(x=xs_, y=ys_, mode="lines", line=dict(color=c_, width=3), showlegend=False, hoverinfo="skip")
                f.add_scatter(x=[x_[inf[i][1]] for i in q], y=[m.t[k0 + i] for i in q], mode="markers", marker=dict(size=10, color=c_), name=SA.KIND[kd], text=[m.names[k0 + i] for i in q], hovertemplate="%{text}: %{y:.2f}<extra></extra>")
            f.add_hline(y=0, line=dict(color="#8a7a5c", width=1))
            f.update_yaxes(title_text="t ratio")
            R.fig(pl.finish(f, 340, True, False), "t ratios of the indicators by date")
    with W["Mean over time"]:
        kds = [i for i in inf if i[0] in ("sis", "tis", "qis", "cis")]
        if not z["con"]:
            st.info("The mean needs a constant in the equation.")
        else:
            a, s = SA.path(m, k0, inf, z["C"])
            c = stats.t.ppf(.975, m.df)
            f = pl.lines(x_, [a], ["Intercept"], "Intercept", bands=[(a - c * s, a + c * s)])
            if m.k == len(inf) + 1:
                f.add_scatter(x=x_, y=z["y"], mode="lines", line=dict(color=pl.INK, width=1.1), opacity=.55, name=z["N"][0], hovertemplate="%{y:.4g}")
                f.update_layout(showlegend=True)
            R.fig(f, "Intercept of the equation over time, 95% band", "The constant plus the steps and broken trends kept." if kds else "No step or broken trend was kept, so the intercept is constant.", data=pd.DataFrame({"Period": [p.tlab(v) for v in z["tm"]], "Intercept": a, "Standard error": s}))
            if kds:
                g = [0] + sorted({i[1] for i in kds}) + [n]
                R.table(pd.DataFrame([{"Regime": i + 1, "From": tl(u), "To": tl(v - 1), "Periods": v - u, "Intercept at the start": a[u], "At the end": a[v - 1], "Standard error at the end": s[v - 1], "Change from the previous regime": a[u] - a[u - 1] if u else np.nan} for i, (u, v) in enumerate(zip(g[:-1], g[1:]))]), "Regimes of the intercept", "With lags of the dependent variable, divide the change by one minus the sum of their coefficients for the change of the long-run mean.")
        if z["own"] and z["con"]:
            s = 1 - m.b[list(z["own"])].sum()
            if s > .02:
                a = SA.path(m, k0, inf, z["C"])[0] / s
                R.fig(pl.lines(x_, [a, z["y"]], ["Level where the equation settles", z["N"][0]], z["N"][0]), "Long-run level implied by the intercept", "The other regressors are set aside.")
    with W["Regression"]:
        coeftab(R, m.names, m.b, m.se, "Regression with the indicators kept", f"Standard errors: {VCE[x['vce']][0].lower()}{VCE[x['vce']][1:]}.", df=m.df)
        ki = sum(i[0] == "iis" for i in inf)
        rows = pd.DataFrame({"Term": z["nm"], "With the indicators": m.b[:k0], "Standard error": m.se[:k0], "Without them": one.b, "Standard error ": one.se, "Change": m.b[:k0] - one.b})
        R.table(rows, "What the indicators change")
        if ki and ki == len(inf):
            v, w = SA.corrections(x["p"])
            s = SA.distortion(z["y"], z["Z"], m, ki, x["p"])
            st.caption(f"Do the outliers change the coefficients? χ²({s[1]}) = {s[0]:.3f}, p {peq(s[2])} (Jiao, Pretis and Schwarz 2024); a small value says that they matter. Removing outliers also removes a few normal observations: multiply the residual standard error by {v:.4f} and the standard errors by {w:.4f} (Johansen and Nielsen 2016).")
    with W["Outlier tests"]:
        ki = sum(i[0] == "iis" for i in inf)
        if x["loop"]:
            L = z["loop"]
            rows = []
            for a, k, _ in L:
                (s, ps), (c, pc) = SA.outliers(k, n, a)
                rows.append({"Target size": f"{a:g}", "Outliers found": k, "Expected without outliers": cell(a * n, 1), "Share found, %": cell(100 * k / n, 2), "Share test": cell(s, 2) + star(ps), "p-value": pval(ps), "Count test, p": pval(pc)})
            R.table(pd.DataFrame(rows), "Is the number of outliers larger than chance?", STARS + " Null hypothesis: no outliers. The share test is normal in large samples, the count test uses the Poisson distribution and suits small target sizes.")
            a, b = SA.scaling([v[0] for v in L], [v[1] / n for v in L], n)
            testtab(R, [("Sum over the target sizes", a[0], a[1], "no outliers"), ("Largest deviation over the target sizes", b[0], b[1], "no outliers")], "All target sizes together", "Jiao and Pretis (2022).")
            f = go.Figure()
            ps = [v[0] for v in L]
            g = [SA.gauge(v, n) for v in ps]
            pl.band(f, [100 * v for v in ps], [100 * max(0, v - 1.96 * s) for v, s in zip(ps, g)], [100 * (v + 1.96 * s) for v, s in zip(ps, g)], pl.main()[1], "95% range without outliers", show=True)
            f.add_scatter(x=[100 * v for v in ps], y=[100 * v for v in ps], mode="lines", line=dict(color="#8a7a5c", dash="dash"), name="Expected")
            f.add_scatter(x=[100 * v for v in ps], y=[100 * v[1] / n for v in L], mode="lines+markers", line=dict(color=pl.main()[0], width=2.4), marker=dict(size=10), name="Found", hovertemplate="%{y:.2f}%")
            f.update_xaxes(title_text="Target size, %")
            f.update_yaxes(title_text="Share of periods marked as outliers, %")
            R.fig(pl.finish(f, 360, True, False), "Outliers found and expected")
            q = sorted({int(j) for _, _, v in L for j in v})
            if q:
                R.table(pd.DataFrame([{"Period": tl(j), **{f"at {a:g}": "yes" if j in v else "" for a, _, v in L}} for j in q]), "Periods marked at each target size")
        else:
            st.info("Switch on “Repeat for several target sizes” to test whether there are more outliers than chance would give.")
    with W["Search"]:
        R.table(pd.DataFrame([{"Indicators": SA.KIND[a], "Candidates": b, "Blocks": c, "Kept in the blocks": d, "Kept in their union": e, "Kept at the end": sum(i[0] == a for i in inf)} for a, b, c, d, e in z["log"]]), "Steps of the search", f"{z['cnt']} selections. Each selection drops the least significant terms along several paths and keeps the model with the smallest {x['ic'].upper()}.")
        ic0, ic1 = one.ic(), m.ic()
        R.table(pd.DataFrame([{"Model": a, "Coefficients": q.k, "Log-likelihood": q.ll, "AIC": i["AIC"], "BIC": i["BIC"], "Residual standard error": np.sqrt(q.s2)} for a, q, i in (("Without indicators", one, ic0), ("With the indicators kept", m, ic1))]), "Fit")
    with W["Residual tests"]:
        dg.tabs(R, m, p, z["tm"], z["bd"])
    with W["Order of integration"]:
        order(R, z, p, z["N"], z["D"], z["t"])


# ================================================================ coefficients that move
MET = {"mp": "Müller-Petalas path", "ker": "Kernel", "rw": "Random walks, smoothed", "roll": "Moving window"}


def page_tvp():
    header("Time-varying coefficients", "timeline", "Do the coefficients of a regression move over time, and how? The qLL test of Elliott and Müller, then four estimates of the path of each coefficient, side by side.",
           "Elliott and Müller (2006); Müller and Petalas (2010); Robinson (1989); Cai (2007); Casas and Fernández-Casal (2022); Harvey (1989); Hansen (1992)", "qll, tvpreg; R package tvReg")
    p = panel()
    o = Opt("tvp", p)
    with st.container(border=True, key="opt_tvp"):
        y, xs, c = equation(o, p, 1, need=0)
        changing(o, c, None, xs, "Coefficients that may move")
        c = st.columns([1.3, 1.4, 1.5, 1.6, 1.2])
        o.int(c[0], "L", "Lags of the long-run variance", 0, 0, 60, help="0 when the errors are not autocorrelated; otherwise the lags of the Newey-West estimate.")
        o.tog(c[1], "var", "Variance may move too", True, help="For the path of Müller and Petalas (2010).")
        o.sel(c[2], "ker", "Kernel", {"tri": "Triweight", "epa": "Epanechnikov", "gau": "Gaussian"})
        b = o.sel(c[3], "bwm", "Bandwidth of the kernel", {"cv": "Cross-validation", "typed": "Typed by me"})
        o.num(c[4], "bw", "Bandwidth, share of the sample", .2, .03, 20., step=.05, off=b == "cv")
        with advanced("Settings of the estimates"):
            c = st.columns(5)
            o.tog(c[0], "ll", "Local linear", False, help="Less bias at the ends of the sample, more variance.")
            o.int(c[1], "skip", "Neighbours left out", 0, 0, 24, help="In the cross-validation, for autocorrelated errors.", off=b != "cv")
            o.int(c[2], "B", "Bootstrap samples", 200, 50, 2000, step=50)
            o.int(c[3], "win", "Moving window, periods (0: automatic)", 0, 0, 5000)
            o.sel(c[4], "smooth", "Kernel moves along", ["Time"] + list(p.vars), help="Time, or a variable whose value sets the coefficients.")
        fixed(o, p, [y] + xs)
        dg.options(o, 200)

    def go_(cb):
        x = o.val
        sv = x["smooth"] if x["smooth"] != "Time" else None
        z = build(p, x, extra=[sv] if sv else [])
        a, b = split(z, x["chg"])
        Y, Z, n = z["y"], z["Z"], len(z["y"])
        if len(a) > 8:
            raise ModelError("At most eight coefficients may move.")
        z |= dict(a=a, b=b, pre=PE.orders(z["N"], z["D"]))
        sc = np.sqrt((Z ** 2).mean(0))                       # same units for all columns
        U = Z / sc
        z["qll"] = [("All of them together", *TV.qll(Y, U[:, a], U[:, b], x["L"]), len(a))] + [(z["nm"][i], *TV.qll(Y, U[:, [i]], np.delete(U, i, 1), x["L"]), 1) for i in a if len(a) > 1]
        cb(.1)
        q = TV.path(Y, U, a if len(a) < Z.shape[1] else None, x["var"], x["L"])
        z["mp"] = q
        cb(.2)
        at = None
        s = None
        if sv:
            s = z["S"][sv][z["at"]]
            at = np.linspace(np.quantile(s, .02), np.quantile(s, .98), 60)
        # terms that stay constant are taken out first for the kernel (partially linear model)
        kr = TV.kernel(Y - (U[:, b] @ np.linalg.lstsq(U, Y, rcond=None)[0][b] if b else 0), U[:, a], s, None if x["bwm"] == "cv" else x["bw"], x["ker"], x["ll"], x["skip"], x["B"], grid=at)
        z["ker"], z["sm"], z["smv"] = kr, sv, at
        cb(.4)
        z["rw"] = TV.rw(Y, U, a)
        cb(.5)
        z["rwt"] = TV.rwtest(Y, U, z["rw"], 199)
        w = x["win"] or max(Z.shape[1] + 8, int(.25 * n))
        if w >= n - 3 or w < Z.shape[1] + 3:
            raise ModelError(f"The moving window must hold more than {Z.shape[1] + 2} periods and fewer than {n - 3}.")
        m = lsq.LS(Y, Z, z["nm"])
        z["ls"], z["w"] = m, w
        RB, RS = lsq.rolling(m, w)[:2]
        c = stats.t.ppf(.975, w - Z.shape[1])
        P = {}
        k = {i: j for j, i in enumerate(q["ix"])} if "ix" in q else {}
        for j, i in enumerate(a):
            u = sc[i]
            P[i] = {"mp": (q["b"][:, j] / u, q["lo"][:, j] / u, q["hi"][:, j] / u), "rw": (z["rw"]["b"][:, i] / u, z["rw"]["lo"][:, i] / u, z["rw"]["hi"][:, i] / u), "roll": (RB[:, i], RB[:, i] - c * RS[:, i], RB[:, i] + c * RS[:, i]), "ker": (kr["b"][:, j] / u, kr["lo"][:, j] / u, kr["hi"][:, j] / u)}
        z["P"], z["sc"] = P, sc
        z["han"] = lsq.hansen(m)
        z["bd"] = dg.compute(G.plain(m, z["D"][:z["at"][0], 0], z["own"]), x, cb)
        return z
    r = run(o, go_, "Estimate the paths")
    if not r:
        return
    z, x = r["out"], r["val"]
    m, a = z["ls"], z["a"]
    n = m.n
    xx = p.time(z["tm"])
    R = report(o, r, "Time-varying coefficients")
    q0 = z["qll"][0]
    pv = TV.qllp(q0[1], n, q0[3])[0]
    R.cards({"Periods": str(n), "Coefficients that may move": str(len(a)), "qLL": cell(q0[1], 3), "p-value": pval(pv), "Kernel bandwidth": cell(z["ker"]["bw"], 3), "R² with constant coefficients": cell(m.r2, 4), "R², kernel": cell(z["ker"]["r2"], 4)})
    T = ["Do they move?", "Paths", "Methods compared", "Effects over time", "Settings chosen", "Constant coefficients", "Residual tests", "Order of integration"]
    W = dict(zip(T, st.tabs(T)))
    with W["Do they move?"]:
        rows = []
        for nm, v, cv, k in z["qll"]:
            pp = TV.qllp(v, n, k)[0]
            rows.append({"Coefficients": nm, "qLL": v, "10% critical value": cv[0], "5% critical value": cv[1], "1% critical value": cv[2], "p-value": pp})
        N_ = pd.DataFrame(rows)
        d = N_.astype(object)
        d["qLL"] = [cell(v["qLL"], 3) + ("***" if v["qLL"] < v["1% critical value"] else "**" if v["qLL"] < v["5% critical value"] else "*" if v["qLL"] < v["10% critical value"] else "") for v in rows]
        d["p-value"] = [pval(v["p-value"]) for v in rows]
        R.table(d, "qLL test of Elliott and Müller (2006)", STARS + " Null hypothesis: the coefficients are constant. It is rejected when the statistic is below, more negative than, the critical value. The test has power against breaks, frequent small changes and random walks alike.", numbers=N_)
        L = z["rwt"]
        testtab(R, [("Likelihood ratio against random walks", L[0], L[1], "constant coefficients"), ("Kernel: distance from constant coefficients", *z["ker"]["test"], "constant coefficients")], "Two other tests", "The distribution of the likelihood ratio is simulated because the variances lie on the border under the null hypothesis; the kernel test is bootstrapped.")
        ind, J, cj, c1 = z["han"]
        H = [(nm, v, c1) for nm, v in zip(m.names + ["Variance of the errors"], ind)] + [("All together", J, cj)]
        R.table(pd.DataFrame([{"Coefficient": a_, "Statistic": cell(v, 3) + ("" if c is None else "***" if v > c[2] else "**" if v > c[1] else "*" if v > c[0] else ""), "10% critical value": c[0] if c is not None else np.nan, "5% critical value": c[1] if c is not None else np.nan, "1% critical value": c[2] if c is not None else np.nan} for a_, v, c in H]), "Stability tests of Hansen (1992)", STARS + " Null hypothesis: the coefficient is constant. Large values reject.")
    with W["Paths"]:
        k = st.segmented_control("Estimate", list(MET), default="mp", format_func=MET.get, key=o.k("met"), persist_state="session") or "mp"
        if k == "ker" and z["sm"]:
            u = z["smv"]
            R.fig(pl.panels(u, [z["P"][i][k][0] for i in a], [z["nm"][i] for i in a], xtitle=z["SN"][z["sm"]], bands=[z["P"][i][k][1:] for i in a]), f"Coefficients along {z['SN'][z['sm']]}, kernel, 95% bands")
        else:
            f = pl.panels(xx, [z["P"][i][k][0] for i in a], [z["nm"][i] for i in a], bands=[z["P"][i][k][1:] for i in a])
            nc = min(3, len(a))
            for j, i in enumerate(a):
                f.add_hline(y=float(m.b[i]), line=dict(color=pl.main()[2], width=1.6, dash="dash"), row=j // nc + 1, col=j % nc + 1)
            D = pd.concat([pd.DataFrame({"Period": [p.tlab(v) for v in z["tm"]], "Coefficient": z["nm"][i], "Estimate": z["P"][i][k][0], "Lower": z["P"][i][k][1], "Upper": z["P"][i][k][2]}) for i in a])
            R.fig(f, f"Coefficients over time: {MET[k] if k == 'mp' else MET[k].lower()}, 95% bands", "Dashed: the constant coefficient. " + {"mp": "The path with the smallest average risk when the coefficients move a little at a time.", "ker": "A weighted regression around each date; terms that stay constant take their least-squares values.", "rw": "Each coefficient follows a random walk; the path uses the whole sample.", "roll": f"Regressions on {z['w']} periods, placed at the last one."}[k], data=D)
        if len(a) > 1 and not (k == "ker" and z["sm"]):
            u = [np.asarray(z["P"][i][k], float) for i in a]
            surf.pairs(R, p, z["tm"], np.column_stack([(v[0] - m.b[i]) / np.maximum((v[2] - v[1]) / 3.92, 1e-300) for v, i in zip(u, a)]), [z["nm"][i] for i in a], "Distance from the constant coefficients", "Standard errors", "Beyond 2 in either direction the coefficient of that period differs from the constant one.")
        rows = []
        for i in a:
            v, lo, hi = z["P"][i][k]
            g = np.isfinite(v)
            rows.append({"Coefficient": z["nm"][i], "Constant": m.b[i], "Smallest": np.nanmin(v), "When": p.tlab(z["tm"][int(np.nanargmin(v))]) if len(v) == n else "", "Largest": np.nanmax(v), "When ": p.tlab(z["tm"][int(np.nanargmax(v))]) if len(v) == n else "", "At the end": v[-1], "Periods where zero is outside the band, %": 100 * np.mean((lo[g] > 0) | (hi[g] < 0))})
        R.table(pd.DataFrame(rows), "Summary of the paths")
    with W["Methods compared"]:
        i = st.selectbox("Coefficient", a, format_func=lambda i: z["nm"][i], key=o.k("cmp"), persist_state="session") if len(a) > 1 else a[0]
        ks = [k for k in MET if k != "ker" or not z["sm"]]
        f = pl.lines(xx, [z["P"][i][k][0] for k in ks], [MET[k] for k in ks], z["nm"][i])
        f.add_hline(y=float(m.b[i]), line=dict(color=pl.INK, width=1.3, dash="dash"))
        R.fig(f, f"{z['nm'][i]}: the estimates side by side", "Dashed: constant coefficient. A movement seen by all methods is more credible.", data=pd.DataFrame({"Period": [p.tlab(v) for v in z["tm"]], **{MET[k]: z["P"][i][k][0] for k in ks}}))
        q = np.array([[np.corrcoef(*(lambda u, v: (u[np.isfinite(u) & np.isfinite(v)], v[np.isfinite(u) & np.isfinite(v)]))(z["P"][i][k][0], z["P"][i][l][0]))[0, 1] if np.nanstd(z["P"][i][k][0]) > 1e-10 and np.nanstd(z["P"][i][l][0]) > 1e-10 else np.nan for l in ks] for k in ks])
        R.fig(pl.heat(q, [MET[k] for k in ks], [MET[k] for k in ks], "Correlation", -1, 1), "Correlation between the estimated paths")
    with W["Effects over time"]:
        its = [i for i in a if np.ptp(z["Z"][:, i]) > 0]
        if its:
            Q = [z["P"][i]["mp"][0] * (z["Z"][:, i] - z["Z"][:, i].mean()) for i in its]
            R.fig(pl.lines(xx, Q, [z["nm"][i] for i in its], z["N"][0], zero=True), "Contribution of each regressor to the fitted value", "Coefficient of the period times the distance of the regressor from its mean, path of Müller and Petalas.", data=pd.DataFrame({"Period": [p.tlab(v) for v in z["tm"]], **{z["nm"][i]: v for i, v in zip(its, Q)}}))
        if z["own"] and all(i in a for i in z["own"]):
            s = 1 - sum(z["P"][i]["mp"][0] for i in z["own"])
            g = [i for i in its if i not in z["own"]]
            if g and (s > .03).all():
                R.fig(pl.lines(xx, [z["P"][i]["mp"][0] / s for i in g], [z["nm"][i] for i in g], "Long-run effect", zero=True), "Long-run effects over time", "Coefficient divided by one minus the sum of the coefficients of the lagged dependent variable.")
        q = z["mp"]
        fit = sum(z["P"][i]["mp"][0] * z["Z"][:, i] for i in a) + (z["Z"][:, z["b"]] @ m.b[z["b"]] if z["b"] else 0)
        R.fig(fitfig(p, z["tm"], z["y"], fit, z["N"][0], more={"Constant coefficients": m.fit}), "Observed and fitted values")
    with W["Settings chosen"]:
        k = z["ker"]
        if k["tab"] is not None:
            g = k["tab"][0] <= 1
            f = pl.lines(k["tab"][0][g], [k["tab"][1][g]], ["Error"], "Mean squared error of the left-out periods", "Bandwidth, share of the sample", markers=True)
            if k["bw"] <= 1:
                f.add_vline(x=k["bw"], line=dict(color=pl.main()[2], dash="dash"))
            R.fig(f, "Cross-validation of the bandwidth", "Dashed: the bandwidth used. " + ("The best bandwidth is wider than the sample: the coefficients look constant." if k["bw"] > 1 else ""))
        R.fig(pl.bars(z["mp"]["grid"], [z["mp"]["w"]], "Weight", "Size of the movement"), "Weights of the Müller-Petalas path", "Weight at zero: constant coefficients fit best.")
        s = z["rw"]["sdq"] / z["sc"]
        R.table(pd.DataFrame({"Coefficient": [z["nm"][i] for i in a], "Standard deviation of the change per period": [s[i] for i in a], "Over the whole sample": [s[i] * np.sqrt(n) for i in a]}), "Random walks: size of the movements", f"Maximum likelihood. Standard deviation of the errors {z['rw']['sig']:.4g}, log-likelihood {z['rw']['ll']:.3f}. A value near zero means a constant coefficient.")
    with W["Constant coefficients"]:
        coeftab(R, m.names, m.b, m.se, "Regression with constant coefficients", df=m.df)
        if z["b"]:
            st.caption("Constant in all the estimates above: " + ", ".join(z["nm"][i] for i in z["b"]) + ".")
    with W["Residual tests"]:
        dg.tabs(R, m, p, z["tm"], z["bd"])
    with W["Order of integration"]:
        order(R, z, p, z["N"], z["D"], z["t"])
