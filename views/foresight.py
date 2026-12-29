"""Foresight with the knowledge of people: scenarios, structure, actors, cross-impacts, morphological box, experts, decisions, growth, population.

Developed by Dr Merwan Roudane (merwanroudane920@gmail.com, https://github.com/merwanroudane).
"""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from scipy import stats
from engine import fores as F
from engine.base import ModelError
from ui import cp, plots as pl
from ui.colors import CAT
from .page import T, page
from .sheet import clean, names, sheet, square

GREY, INK = "#9AA3B2", "#1C2333"
NC = st.column_config


def dots(x, y, nm, xt, yt, size=None, col=None, lines=True, mid=None, to=None, height=520, group=None, legend=False):
    """Named points with the means as lines. to: second position of each point (an arrow)."""
    f = go.Figure()
    x, y = np.asarray(x, float), np.asarray(y, float)
    a, b = mid or (x.mean(), y.mean())
    X, Y = (np.r_[x, to[0]], np.r_[y, to[1]]) if to is not None else (x, y)
    px, py = .12 * (np.ptp(X) or 1), .12 * (np.ptp(Y) or 1)
    if lines:
        f.add_vline(x=a, line=dict(color="#C9D2E3", width=1.5))
        f.add_hline(y=b, line=dict(color="#C9D2E3", width=1.5))
    if to is not None:
        for i in range(len(x)):
            f.add_annotation(x=to[0][i], y=to[1][i], ax=x[i], ay=y[i], xref="x", yref="y", axref="x", ayref="y", showarrow=True, arrowhead=2, arrowwidth=1.4, arrowcolor=GREY, text="")
    g = group if group is not None else [""] * len(x)
    pos = ["top center", "bottom center", "middle right", "middle left"]
    for j, k in enumerate(dict.fromkeys(g)):
        i = np.array([q == k for q in g])
        f.add_scatter(x=x[i], y=y[i], mode="markers+text", text=[nm[q] for q in np.flatnonzero(i)], textposition=[pos[q % 2] for q in np.flatnonzero(i)], textfont=dict(size=12, color=INK), name=k, showlegend=bool(k) and legend,
                      marker=dict(size=14 if size is None else np.asarray(size)[i], color=(np.asarray(col, object)[i].tolist() if col is not None else CAT[j % len(CAT)]), line=dict(color="white", width=1.4), opacity=.9))
    f.update_xaxes(title_text=xt, range=[X.min() - px, X.max() + px])
    f.update_yaxes(title_text=yt, range=[Y.min() - py, Y.max() + py])
    return pl.finish(f, height, legend, unified=False)


def web(W, nm, title_pos="Positive", title_neg="Negative", cut=0., size=None, arrows=True, height=520, tier=None):
    """Weighted net on a circle or by levels. W[i, j]: effect of i on j."""
    n = len(nm)
    if tier is None:
        a = np.pi / 2 - 2 * np.pi * np.arange(n) / n
        P = np.column_stack([1.5 * np.cos(a), np.sin(a)])
    else:
        P = np.zeros((n, 2))
        for l in np.unique(tier):
            i = np.flatnonzero(tier == l)
            P[i] = np.column_stack([np.arange(len(i)) - (len(i) - 1) / 2 + (.18 if l % 2 else -.18), np.full(len(i), float(l))])
        P[:, 0] *= 1.4
    f = go.Figure()
    m = np.abs(W).max() or 1.
    seen = set()
    for i in range(n):
        for j in range(n):
            v = W[i, j]
            if i == j or abs(v) <= cut or not arrows and j < i:
                continue
            c = pl.main()[0] if v > 0 else "#C0392B"
            w = .7 + 3.6 * abs(v) / m
            d = P[j] - P[i]
            L = np.hypot(*d) or 1
            o = np.array([-d[1], d[0]]) / L * (.025 if arrows else 0)
            u, z = P[i] + d / L * .1 + o, P[j] - d / L * .12 + o
            if arrows:
                f.add_annotation(x=z[0], y=z[1], ax=u[0], ay=u[1], xref="x", yref="y", axref="x", ayref="y", showarrow=True, arrowhead=2, arrowwidth=w, arrowcolor=pl.rgba(c, .3 + .6 * abs(v) / m), text="")
            else:
                f.add_scatter(x=[P[i][0], P[j][0]], y=[P[i][1], P[j][1]], mode="lines", line=dict(color=pl.rgba(c, .3 + .6 * abs(v) / m), width=w * 1.4), showlegend=False, hoverinfo="skip")
            seen.add(v > 0)
    for k, t, c in ((True, title_pos, pl.main()[0]), (False, title_neg, "#C0392B")):
        if k in seen and len(seen) > 1:
            f.add_scatter(x=[None], y=[None], mode="lines", line=dict(color=c, width=3), name=t)
    s = np.full(n, 24.) if size is None else 16 + 26 * np.asarray(size, float) / (np.max(size) or 1)
    f.add_scatter(x=P[:, 0], y=P[:, 1], mode="markers+text", text=nm, textposition=["top center" if p[1] >= 0 or tier is not None else "bottom center" for p in P], textfont=dict(size=12, color=INK), marker=dict(size=s, color="#FFFFFF", line=dict(color=pl.main()[0], width=3)), showlegend=False)
    f.update_xaxes(visible=False, range=[P[:, 0].min() - .55, P[:, 0].max() + .55])
    f.update_yaxes(visible=False, range=[P[:, 1].min() - .35, P[:, 1].max() + .35])
    return pl.finish(f, height, len(seen) > 1, unified=False)


def _hand(D, k, v):
    return {"Name": D[k], "Value": D[v]}


# ==================================================================== scenario axes
AX = pd.DataFrame([("Oil and gas demand", 9, 8, "Demand falls fast", "Demand stays high", .45), ("Speed of reform", 9, 7, "Slow reform", "Fast reform", .5), ("Climate and water stress", 7, 5, "Mild", "Severe", .6), ("Artificial intelligence", 7, 7, "Slow adoption", "Fast adoption", .65),
                   ("Regional trade", 6, 6, "Closed borders", "Open markets", .5), ("Population growth", 6, 2, "Low", "Medium", .55), ("Tax base", 5, 3, "Narrow", "Broad", .5), ("Skills of the young", 8, 4, "Stagnate", "Improve", .6)],
                  columns=["Driver", "Importance (1 to 10)", "Uncertainty (1 to 10)", "Low end", "High end", "Probability of the high end"])


def _o1(o, x):
    a = {}
    c = st.columns([3, 1, 1])
    a["q"] = o.text(c[0], "q", "Question", "What will the economy look like in 2040?")
    r = sheet(o, "drv", "Drivers of change", AX, rows="dynamic", help="What could shape the answer, how much it matters, how uncertain it is, its two ends.",
              cfg={"Importance (1 to 10)": NC.NumberColumn(min_value=1, max_value=10), "Uncertainty (1 to 10)": NC.NumberColumn(min_value=1, max_value=10), "Probability of the high end": NC.NumberColumn(min_value=0., max_value=1., step=.05)})
    nm = [str(v) for v in r["Driver"].dropna() if str(v).strip()]
    a["d1"] = o.sel(c[1], "d1", "Horizontal axis", ["Automatic"] + nm)
    a["d2"] = o.sel(c[2], "d2", "Vertical axis", ["Automatic"] + nm)
    a["D"] = r
    a["rho"] = o.num(st.columns(3)[0], "rho", "Correlation of the two axes", 0., -.95, .95, "Above zero: the high ends tend to come together.", .1)
    q = pd.DataFrame([("GDP growth, % a year", 3., .9, 1.4), ("Unemployment, %", 10., -1., -2.5), ("Public debt, % of GDP", 60., -12., -10.)], columns=["Indicator", "Middle value", "Change when axis 1 is high", "Change when axis 2 is high"])
    a["I"] = sheet(o, "ind", "Indicators (optional)", q, rows="dynamic", help="Value in the middle, and how far each axis moves it. At the low end the change has the other sign.")
    return a


def _c1(out, x, a, cb):
    im, un, pr = "Importance (1 to 10)", "Uncertainty (1 to 10)", "Probability of the high end"
    D = clean(a["D"], "Driver", [im, un, pr], 2)
    D["Priority"] = D[im] * D[un] / 10
    o = D.sort_values("Priority", ascending=False).reset_index(drop=True)
    nm = list(D["Driver"])
    if len(set(nm)) < len(nm):
        raise ModelError("Two drivers have the same name.")
    d1 = a["d1"] if a["d1"] in nm else next(v for v in o["Driver"] if v != a["d2"])
    d2 = a["d2"] if a["d2"] in nm and a["d2"] != d1 else next(v for v in o["Driver"] if v != d1)
    R = D.set_index("Driver")
    out.tab("Choice of the axes")
    out.fig(lambda: dots(D[un], D[im], nm, "Uncertainty", "Importance", mid=(5.5, 5.5), group=["Axis" if v in (d1, d2) else "Critical uncertainty" if i > 5.5 and u > 5.5 else "Certain trend" if i > 5.5 else "Watch" for v, i, u in zip(nm, D[im], D[un])], legend=True), "Importance and uncertainty", "Upper right: critical uncertainties, candidates for the axes. Upper left: trends that belong to every scenario.")
    out.table(o[["Driver", im, un, "Priority", "Low end", "High end", pr]], "Drivers, most critical first")
    # other pairs
    rows = []
    for i in range(len(o)):
        for j in range(i + 1, len(o)):
            rows.append({"Pair": f"{o['Driver'][i]} × {o['Driver'][j]}", "Joint priority": np.sqrt(o["Priority"][i] * o["Priority"][j])})
    out.table(pd.DataFrame(rows).sort_values("Joint priority", ascending=False).head(8), "Pairs of axes", "Choose two that do not depend on each other: otherwise two of the four corners are empty.")
    p1, p2 = float(R.loc[d1, pr]), float(R.loc[d2, pr])
    z1, z2 = stats.norm.ppf(np.clip([p1, p2], .001, .999))
    hh = float(stats.multivariate_normal([0, 0], [[1, a["rho"]], [a["rho"], 1]]).cdf([z1, z2]))
    P = {(1, 1): hh, (1, 0): p1 - hh, (0, 1): p2 - hh, (0, 0): 1 - p1 - p2 + hh}
    e = lambda d, k: str(R.loc[d, "High end" if k else "Low end"])
    S = {k: f"{e(d1, k[0])} and {e(d2, k[1]).lower()}" for k in P}
    out.tab("The four scenarios")

    def cross():
        f = go.Figure()
        for (u, v), c in zip(P, (CAT[2 % len(CAT)], CAT[0], CAT[1], CAT[4 % len(CAT)])):
            f.add_shape(type="rect", x0=0 if u else -1, x1=1 if u else 0, y0=0 if v else -1, y1=1 if v else 0, fillcolor=pl.rgba(c, .13), line=dict(color="white", width=6))
            f.add_annotation(x=.5 if u else -.5, y=.56 if v else -.44, text=f"<b>{cp._wrap(S[(u, v)], 26)}</b>", showarrow=False, font=dict(size=15, color=INK))
            f.add_annotation(x=.5 if u else -.5, y=.2 if v else -.8, text=f"probability {100 * P[(u, v)]:.0f}%", showarrow=False, font=dict(size=13, color=c))
        for x0, y0, x1, y1 in ((-1.03, 0, 1.03, 0), (0, -1.03, 0, 1.03)):
            f.add_annotation(x=x1, y=y1, ax=x0, ay=y0, xref="x", yref="y", axref="x", ayref="y", showarrow=True, arrowhead=2, arrowwidth=2, arrowcolor=INK, text="")
        for t, u, v, an in ((e(d1, 0), -1, -.07, "left"), (e(d1, 1), 1, -.07, "right")):
            f.add_annotation(x=u, y=v, text=t, showarrow=False, xanchor=an, font=dict(size=12, color="#5C6577"))
        f.add_annotation(x=.02, y=1, text=e(d2, 1), showarrow=False, xanchor="left", font=dict(size=12, color="#5C6577"))
        f.add_annotation(x=.02, y=-1, text=e(d2, 0), showarrow=False, xanchor="left", font=dict(size=12, color="#5C6577"))
        f.add_scatter(x=[-1, 1], y=[-1, 1], mode="markers", marker=dict(opacity=0), showlegend=False, hoverinfo="skip")
        f.update_xaxes(visible=False, range=[-1.08, 1.08])
        f.update_yaxes(visible=False, range=[-1.08, 1.08])
        return pl.finish(f, 520, unified=False)
    out.fig(cross, f"{d1} and {d2}")
    tr = [v for v in D["Driver"] if R.loc[v, im] > 5.5 and R.loc[v, un] <= 5.5]
    ot = [v for v in D["Driver"] if v not in (d1, d2) and v not in tr]
    out.table(pd.DataFrame([{"Scenario": S[k], "Probability, %": 100 * P[k], d1: e(d1, k[0]), d2: e(d2, k[1]), "In every scenario": "; ".join(f"{v}: {e(v, R.loc[v, pr] >= .5).lower()}" for v in tr) or "–", "Open within the scenario": "; ".join(ot) or "–"} for k in P]), "Frame of the scenarios", "Write a story for each: how does the world get there, who gains, what is seen first?")
    try:
        I = clean(a["I"], "Indicator", [c for c in a["I"].columns if c != "Indicator"])
    except ModelError:
        I = None
    if I is not None:
        c1, c2 = "Change when axis 1 is high", "Change when axis 2 is high"
        V = {k: I["Middle value"] + (1 if k[0] else -1) * I[c1] + (1 if k[1] else -1) * I[c2] for k in P}
        t = pd.DataFrame({"Indicator": I["Indicator"]} | {S[k]: V[k] for k in P})
        w = np.array(list(P.values()))
        A = np.column_stack([V[k] for k in P])
        t["Expected"], t["Spread (std. deviation)"] = A @ w, np.sqrt(np.maximum((A ** 2) @ w - (A @ w) ** 2, 0))
        out.table(t, "Indicators in each scenario", "Expected value: weights are the probabilities.")
        for i in range(min(len(I), 4)):
            out.fig(lambda i=i: cp.hbars([S[k] for k in P][::-1], A[i][::-1], I["Indicator"][i], ref=float(A[i] @ w), fmt=".2f"), I["Indicator"][i], "Vertical line: the expected value.")
    out.tab("Signs to watch")
    out.table(pd.DataFrame([{"Axis": d, "Sign of": str(R.loc[d, k]), "Write here what would be seen first": "", "Source": "", "Threshold": ""} for d in (d1, d2) for k in ("Low end", "High end")]), "Signposts", "A form for the export: name for each end an indicator that moves early.")
    b = max(P, key=P.get)
    out.head().cards({"Drivers": len(D), "Critical uncertainties": int(((D[im] > 5.5) & (D[un] > 5.5)).sum()), "Trends in all scenarios": len(tr), "Most likely scenario": S[b], "Its probability, %": 100 * P[b]})
    out.good(f"{a['q']} Four futures from {d1.lower()} and {d2.lower()}. No scenario is a forecast: a plan should hold in all four.")
    if abs(d1 == d2):
        out.bad("Both axes are the same driver.")
    out.links(["fsrobust", "fsmodel", "fsscan"], "Go on with")


page("fsaxes", "Scenarios on two axes", "add_chart", "Drivers, critical uncertainties, four futures, indicators, signposts", "Ranks the drivers of change, takes the two that matter most and are least known, and frames four different futures.", "Schwartz (1991); van der Heijden (1996); Ramirez and Wilkinson (2014)", "", None, _o1, _c1, "Build the scenarios")


# ==================================================================== structural analysis
SV = ["Oil price", "Public investment", "Education", "Institutions", "Private investment", "Trade openness", "Innovation", "Employment", "Inequality", "Growth"]
SM = [[0, 3, 0, 0, 0, 1, 0, 0, 0, 3], [0, 0, 2, 0, 3, 0, 0, 2, 0, 3], [0, 0, 0, 2, 1, 0, 3, 3, 3, 2], [0, 2, 2, 0, 3, 3, 2, 0, 2, 2], [0, 0, 0, 1, 0, 2, 2, 3, 1, 3], [1, 0, 0, 0, 2, 0, 2, 0, 0, 2], [0, 0, 1, 0, 2, 2, 0, 1, 0, 3], [0, 0, 0, 0, 1, 0, 0, 0, 3, 2], [0, 1, 0, 2, 0, 0, 0, 0, 0, 0], [0, 3, 0, 0, 2, 0, 0, 3, 1, 0]]


def _o2(o, x):
    c = st.columns([5, 1])
    nm = names(o, c[0], "nm", "Variables of the system", SV, 3, 30)
    lab = nm == SV
    M = square(o, "M", "Direct influence of the row on the column", nm, np.array(SM) if lab else lambda i, j: 0, help="0 none, 1 weak, 2 middle, 3 strong, 4 only possible in the future.", hi=4)
    a = dict(nm=nm, M=M)
    c = st.columns(3)
    a["pot"] = o.sel(c[0], "pot", "Possible influences (4) count as", {0: "None today", 3: "Strong: analysis of the potential"})
    a["cut"] = o.int(c[1], "cut", "An influence counts from (interpretive model)", 2, 1, 3)
    a["B"] = o.int(c[2], "B", "Random changes of the answers", 500, 100, 5000, step=100)
    return a


def _c2(out, x, a, cb):
    nm, M = a["nm"], a["M"].copy()
    n = len(nm)
    np.fill_diagonal(M, 0)
    A = np.where(M == 4, a["pot"], M)
    if A.sum() == 0:
        raise ModelError("Fill in the matrix first: all influences are zero.")
    r = F.micmac(A)
    q, qi = F.quad(r["I"], r["D"]), F.quad(r["II"], r["DD"])
    out.tab("The matrix")
    Z = 100 * (A > 0).sum() / (n * (n - 1))
    out.table(pd.DataFrame({"Item": ["Variables", "Filled cells, %", "Weak (1)", "Middle (2)", "Strong (3)", "Possible in the future (4)", "Powers until the ranking is stable"], "Value": [n, Z, (M == 1).sum(), (M == 2).sum(), (M == 3).sum(), (M == 4).sum(), r["k"]]}), "Description", "Between 15 and 35% of filled cells is usual. More: indirect effects were noted as direct ones.")
    out.fig(lambda: pl.heat(A, nm, nm, "Influence", fmt=".0f", xtitle="on"), "Direct influence")
    lo = [nm[i] for i in range(n) if A[i].sum() + A[:, i].sum() == 0]
    if lo:
        out.bad("Without any link: " + ", ".join(lo) + ".")
    out.tab("Influence and dependence")
    col = {"driver": CAT[1], "relay": CAT[2 % len(CAT)], "result": CAT[0], "autonomous": GREY}
    nam = {k: v.split(":")[0] for k, v in F.QUAD.items()}
    out.fig(lambda: dots(r["D"], r["I"], nm, "Dependence, direct", "Influence, direct", group=[nam[v] for v in q], legend=True), "Direct map", "Upper left: levers of the system. Upper right: unstable stakes. Lower right: results to watch.")
    out.fig(lambda: dots(r["DD"], r["II"], nm, "Dependence, indirect", "Influence, indirect", group=[nam[v] for v in qi], legend=True), f"Indirect map (paths up to length {r['k']})", "Influence through chains and loops.")
    s1, s2 = r["I"].sum(), r["II"].sum()
    out.fig(lambda: dots(100 * r["D"] / s1, 100 * r["I"] / s1, nm, "Dependence, % of all", "Influence, % of all", to=(100 * r["DD"] / s2, 100 * r["II"] / s2)), "From direct to indirect", "Long arrows: the true role shows only through the chains.")
    t = pd.DataFrame({"Variable": nm, "Influence": r["I"], "Dependence": r["D"], "Rank, direct": F.rank(r["I"]), "Rank, indirect": F.rank(r["II"]), "Change of rank": F.rank(r["I"]) - F.rank(r["II"]), "Role, direct": [nam[v] for v in q], "Role, indirect": [nam[v] for v in qi], "Stake (influence × dependence)": r["I"] * r["D"] / max(r["I"].mean() * r["D"].mean(), 1e-9)}).sort_values("Rank, indirect")
    out.table(t, "Roles of the variables", "Positive change of rank: more important than it looks.")
    H = np.array([h[1] for h in r["H"]])
    out.fig(lambda: cp.groups(np.array([h[0] for h in r["H"]]), {nm[i]: -H[:, i] for i in np.argsort(H[-1])[:8]}, "Rank (−1: first)", "Length of the paths"), "Ranks as longer paths count")
    cb(.3)
    # DEMATEL
    out.tab("Cause and effect")
    W = F.dematel(A)
    R, C = W.sum(1), W.sum(0)
    out.fig(lambda: dots(R + C, R - C, nm, "Prominence (given + received)", "Net effect (given − received)", mid=((R + C).mean(), 0), group=["Cause" if v > 0 else "Effect" for v in R - C], legend=True), "Prominence and net effect (DEMATEL)", "Above the line: causes. To the right: important.")
    out.table(pd.DataFrame({"Variable": nm, "Given": R, "Received": C, "Prominence": R + C, "Net effect": R - C, "Group": ["cause" if v > 0 else "effect" for v in R - C]}).sort_values("Net effect", ascending=False), "Total effects, direct and through all chains")
    out.fig(lambda: pl.heat(W, nm, nm, "Total effect"), "Total relation matrix")
    th = np.quantile(W[~np.eye(n, dtype=bool)], .8)
    out.fig(lambda: web(np.where(W > th, W, 0) * (1 - np.eye(n)), nm, size=R + C), "The strongest fifth of the total effects", "Size: prominence.")
    out.tab("Levels")
    B, lev = F.ism(A >= a["cut"])
    up = lev.max() - lev + 1
    out.table(pd.DataFrame({"Variable": nm, "Level (1: top, results)": lev, "Reaches": B.sum(1) - 1, "Is reached by": B.sum(0) - 1}).sort_values("Level (1: top, results)"), "Interpretive structural model", f"Influences of {a['cut']} or more, and everything that follows from them. The bottom level carries the others.")
    if lev.max() > 1:
        E = ((A >= a["cut"]) & ~np.eye(n, dtype=bool)).astype(float)
        out.fig(lambda: web(E * (lev[:, None] >= lev[None]), nm, tier=lev.max() - lev), "Hierarchy", "From the roots (bottom) to the results (top). Links downwards are left out.")
    else:
        out.note("All variables reach each other at this limit, so there is only one level. Raise the limit.")
    loops = [(i, j) for i in range(n) for j in range(i + 1, n) if A[i, j] >= a["cut"] and A[j, i] >= a["cut"]]
    if loops:
        out.table(pd.DataFrame([{"Loop": f"{nm[i]} ↔ {nm[j]}", "There": A[i, j], "Back": A[j, i]} for i, j in loops]), "Direct loops", "Loops amplify or stabilise: these pairs move together.")
    out.tab("How sure are the roles?")
    g = np.random.default_rng(1)
    K = {k: np.zeros(n) for k in F.QUAD}
    rk = []
    for b in range(a["B"]):
        N = A + g.choice([-1, 0, 1], (n, n), p=[.15, .7, .15]) * ((A > 0) | (g.random((n, n)) < .1))
        N = np.clip(N, 0, 3) * (1 - np.eye(n))
        if N.sum() == 0:
            continue
        m = F.micmac(N, 6)
        for i, v in enumerate(F.quad(m["II"], m["DD"])):
            K[v][i] += 1
        rk.append(F.rank(m["II"]))
        cb(.3 + .7 * b / a["B"])
    Pq = np.array([K[k] for k in F.QUAD]).T / len(rk)
    out.fig(lambda: pl.heat(100 * Pq, [nam[k] for k in F.QUAD], nm, "Share, %", fmt=".0f"), "Role when the answers change a little", "Each answer moves by one step with probability 30%.")
    rk = np.array(rk)
    i = np.argsort(rk.mean(0))[::-1]
    out.fig(lambda: cp.forest([nm[j] for j in i], rk.mean(0)[i], np.quantile(rk, .05, 0)[i], np.quantile(rk, .95, 0)[i], "Rank of the indirect influence, 90% range", ref=None), "Ranks when the answers change a little")
    w = list(t["Variable"])
    dr = [nm[i] for i in range(n) if qi[i] == "driver"]
    out.head().cards({"Variables": n, "Filled cells, %": f"{Z:.0f}", "Strongest influence": w[0], "Drivers": len(dr), "Relays": qi.count("relay"), "Most certain role, %": f"{100 * Pq.max(1).max():.0f}"})
    out.good(f"Levers of the system: {', '.join(dr) or 'none'}. Unstable stakes: {', '.join(nm[i] for i in range(n) if qi[i] == 'relay') or 'none'}. Both belong into the scenarios.")
    out.links(["fsksim", "fsmactor", "fsaxes", "fscross"], "Go on with")


page("fsmicmac", "Structural analysis", "hub", "MICMAC direct, indirect and potential; DEMATEL; interpretive structural model; sensitivity", "Which variables drive the system, which only follow, and which do both? From a matrix of influences filled in by experts.", "Godet (1994); Gabus and Fontela (1972); Warfield (1974)", "MICMAC; ISM and DEMATEL packages (R)", None, _o2, _c2, "Analyse the structure")


# ==================================================================== simulation of an influence matrix
def _o3(o, x):
    c = st.columns([5, 1])
    v0 = ["Reform", "Investment", "Oil revenue", "Employment", "Public debt", "Emissions"]
    V = np.array([[0, .6, 0, .3, -.3, -.2], [0, 0, 0, .6, .2, .3], [-.3, .5, 0, .2, -.6, .5], [.2, .2, 0, 0, -.3, .1], [-.2, -.5, 0, -.2, 0, 0], [.2, -.1, 0, 0, .1, 0]])
    nm = names(o, c[0], "nm", "Variables", v0, 2, 20)
    A = square(o, "A", "Effect of the row on the column, −1 to 1", nm, V if nm == v0 else lambda i, j: 0, lo=-1., hi=1., step=.1, help="Minus: the column falls when the row is high.")
    d = pd.DataFrame({"Variable": nm, "Level at the start (0 to 1)": [.35, .4, .6, .45, .5, .55] if nm == v0 else [.5] * len(nm), "Push in scenario 1": [.8, 0, 0, 0, 0, 0] if nm == v0 else [.5] + [0.] * (len(nm) - 1), "Push in scenario 2": [0, 0, -.8, 0, 0, 0] if nm == v0 else [0.] * len(nm)})
    S = sheet(o, "S", "Start and pushes from outside", d, tuple(nm), help="A push of plus or minus 1 is as strong as the strongest effect in the table above.", cfg={"Variable": NC.TextColumn(disabled=True)})
    c = st.columns(4)
    a = dict(nm=nm, A=A, S=S)
    a["kind"] = o.sel(c[0], "kind", "Model", {"ksim": "Cross-impact simulation (Kane)", "fcm": "Fuzzy cognitive map (Kosko)"})
    a["T"] = o.int(c[1], "T", "Steps", 40, 5, 300)
    a["dt"] = o.num(c[2], "dt", "Speed", .1, .01, 1., "Kane's model: size of a step.", .05)
    a["B"] = o.int(c[3], "B", "Random changes of the effects", 300, 50, 3000, step=50)
    return a


def _c3(out, x, a, cb):
    nm, A, n = a["nm"], a["A"].copy(), len(a["nm"])
    np.fill_diagonal(A, 0)
    if not np.abs(A).sum():
        raise ModelError("Fill in the effects first.")
    S = a["S"].iloc[:, 1:].apply(pd.to_numeric, errors="coerce").fillna(0).to_numpy(float)
    x0 = np.clip(S[:, 0], .01, .99)
    run = lambda M, p: F.ksim(M, x0, a["T"], a["dt"], 1., a["kind"], p)
    R = {"No push": run(A, np.zeros(n)), "Scenario 1": run(A, S[:, 1]), "Scenario 2": run(A, S[:, 2])}
    R = {k: v for k, v in R.items() if k == "No push" or np.abs(S[:, 1 if k[-1] == "1" else 2]).sum() > 0}
    t = np.arange(a["T"] + 1.)
    out.tab("The system")
    out.fig(lambda: web(A, nm, "Raises", "Lowers", size=np.abs(A).sum(1)), "Effects", "Size of a circle: strength of its effects.")
    ev = np.linalg.eigvals(A)
    out.table(pd.DataFrame({"Variable": nm, "Gives": np.abs(A).sum(1), "Receives": np.abs(A).sum(0), "Net sign of what it receives": A.sum(0), "Level at the start": x0}), "Links")
    lp = []
    for i in range(n):
        for j in range(i + 1, n):
            v = A[i, j] * A[j, i]
            if v:
                lp.append({"Loop": f"{nm[i]} → {nm[j]} → {nm[i]}", "Kind": "Reinforcing" if v > 0 else "Balancing", "Strength": np.sqrt(abs(v))})
            for k in range(i + 1, n):
                if k != j:
                    v = A[i, j] * A[j, k] * A[k, i]
                    if v:
                        lp.append({"Loop": f"{nm[i]} → {nm[j]} → {nm[k]} → {nm[i]}", "Kind": "Reinforcing" if v > 0 else "Balancing", "Strength": abs(v) ** (1 / 3)})
    if lp:
        out.table(pd.DataFrame(lp).sort_values("Strength", ascending=False).head(12), "Feedback loops of length 2 and 3", "Reinforcing loops drive growth or decline; balancing loops hold the system.")
    out.tab("Paths")
    for k, X in R.items():
        out.fig(lambda X=X: cp.groups(t, {nm[i]: X[:, i] for i in range(n)}, "Level, 0 to 1", "Step", markers=False), k)
    out.table(pd.DataFrame([{"Variable": nm[i], "Start": x0[i]} | {f"End, {k.lower()}": X[-1, i] for k, X in R.items()} | {f"Effect of {k.lower()}": X[-1, i] - R["No push"][-1, i] for k, X in R.items() if k != "No push"} for i in range(n)]), "Levels at the end")
    mv = max(np.abs(X[-1] - X[-2]).max() for X in R.values())
    if mv > .002:
        out.note("The levels are still moving at the last step. More steps show where they settle.")
    cb(.3)
    out.tab("Effect of the pushes")
    g = np.random.default_rng(1)
    E = {k: [] for k in R if k != "No push"}
    for b in range(a["B"]):
        N = np.clip(A * g.uniform(.5, 1.5, (n, n)), -1, 1)
        z = run(N, np.zeros(n))[-1]
        for k in E:
            E[k].append(run(N, S[:, int(k[-1])])[-1] - z)
        cb(.3 + .6 * b / a["B"])
    for k, v in E.items():
        v = np.array(v)
        out.fig(lambda v=v: cp.forest(nm[::-1], np.median(v, 0)[::-1], np.quantile(v, .05, 0)[::-1], np.quantile(v, .95, 0)[::-1], "Change of the level at the end, 90% range"), f"{k}: effect on each variable", "Every effect drawn between half and one and a half of its value.")
        out.table(pd.DataFrame({"Variable": nm, "Median effect": np.median(v, 0), "5%": np.quantile(v, .05, 0), "95%": np.quantile(v, .95, 0), "Share of draws with the same sign, %": 100 * np.maximum((v > 0).mean(0), (v < 0).mean(0))}), f"{k}: how sure is the sign?")
    out.tab("Which lever for which goal?")
    L = np.empty((n, n))
    z = R["No push"][-1]
    for i in range(n):
        p = np.zeros(n)
        p[i] = 1.
        L[i] = run(A, p)[-1] - z
    out.fig(lambda: pl.heat(L, nm, nm, "Effect of a push of 1 on the row", mid=0, xtitle="Change of"), "Effect of a push on each variable")
    top = {nm[j]: nm[int(np.argmax([abs(L[i, j]) if i != j else -1 for i in range(n)]))] for j in range(n)}
    out.table(pd.DataFrame({"Goal": list(top), "Strongest lever": list(top.values()), "Effect of a push of 1": [L[nm.index(v), nm.index(k)] for k, v in top.items()]}), "Strongest lever for each goal")
    k = list(E)[0] if E else None
    out.head().cards({"Variables": n, "Links": int((A != 0).sum()), "Reinforcing loops": sum(q["Kind"] == "Reinforcing" for q in lp), "Balancing loops": sum(q["Kind"] == "Balancing" for q in lp)} | ({f"Largest effect of {k.lower()}": nm[int(np.argmax(np.abs(R[k][-1] - z) * (S[:, int(k[-1])] == 0)))]} if k else {}))
    out.good("The levels are relative, from 0 to 1: read directions, order and turning points, not amounts.")


page("fsksim", "Simulate a system of influences", "all_inclusive", "Kane's cross-impact simulation, fuzzy cognitive map, loops, levers, sensitivity", "Turns a table of effects into paths over time, with and without pushes from outside.", "Kane (1972); Kosko (1986); Forrester (1961)", "FCMapper (R); Vensim, Mental Modeler", None, _o3, _c3, "Simulate")


# ==================================================================== actors
MA = ["Government", "National companies", "Private firms", "Workers", "Neighbours", "Investors abroad"]
MO = ["Diversify exports", "Raise energy prices", "Protect industry", "Open the market", "Cut emissions"]
MI = [[0, 3, 3, 2, 1, 1], [3, 0, 2, 2, 1, 2], [1, 2, 0, 3, 1, 1], [3, 2, 2, 0, 0, 0], [1, 1, 1, 0, 0, 2], [2, 2, 3, 1, 2, 0]]
MP = [[4, 2, 1, 2, 2], [1, -3, 2, -2, -2], [3, -3, 3, 1, -1], [1, -4, 3, -2, 1], [-1, 0, -3, 3, 1], [2, 1, -3, 4, 2]]


def _o4(o, x):
    c = st.columns(2)
    ac, ob = names(o, c[0], "ac", "Actors", MA, 3, 20), names(o, c[1], "ob", "Objectives", MO, 2, 20)
    M = square(o, "M", "Influence of the row on the column", ac, np.array(MI) if ac == MA else lambda i, j: 0, help="0 none, 1 on procedures, 2 on projects, 3 on the mission, 4 on the existence.", hi=4)
    P = square(o, "P", "Position of each actor on each objective", ac, np.array(MP) if ac == MA and ob == MO else lambda i, j: 0, ob, help="Plus: for it, minus: against it. 1 to 4: how much it matters to the actor.", lo=-4, hi=4)
    return dict(ac=ac, ob=ob, M=M, P=P)


def _c4(out, x, a, cb):
    ac, ob, M, P = a["ac"], a["ob"], a["M"], a["P"]
    n, m = len(ac), len(ob)
    if not M.sum() or not np.abs(P).sum():
        raise ModelError("Fill in the influences and the positions first.")
    r = F.mactor(M, P, None)
    out.tab("The data")
    out.fig(lambda: pl.heat(M * (1 - np.eye(n)), ac, ac, "Direct influence", fmt=".0f", xtitle="on"), "Direct influences")
    out.fig(lambda: pl.heat(P, ob, ac, "Position", fmt=".0f", mid=0), "Positions")
    out.tab("Power")
    out.table(pd.DataFrame({"Actor": ac, "Influence, direct and indirect": r["I"], "Dependence": r["D"], "Net influence": r["I"] - r["D"], "Power ratio (1: average)": r["r"], "Role": [{"driver": "Dominant", "relay": "Relay", "result": "Dominated", "autonomous": "Independent"}[q] for q in F.quad(r["I"], r["D"])]}).sort_values("Power ratio (1: average)", ascending=False), "Balance of power")
    out.fig(lambda: dots(r["D"], r["I"], ac, "Dependence", "Influence", size=14 + 20 * r["r"] / r["r"].max()), "Influence and dependence of the actors", "Size: power ratio.")
    i = np.argsort(r["r"])
    out.fig(lambda: cp.hbars([ac[k] for k in i], r["r"][i], "Power ratio", ref=1), "Power ratio")
    out.tab("Objectives")
    W = r["W"]
    t = pd.DataFrame({"Objective": ob, "Actors for it": (P > 0).sum(0), "Against it": (P < 0).sum(0), "Neutral": (P == 0).sum(0), "Weight for": r["pro"], "Weight against": r["con"], "Balance": r["pro"] - r["con"], "Mobilisation": r["mob"], "Conflict, %": 100 * 2 * np.minimum(r["pro"], r["con"]) / np.maximum(r["mob"], 1e-9)}).sort_values("Mobilisation", ascending=False)
    out.table(t, "How the objectives divide the actors", "Weights: position × power. Conflict: 100% when both sides are equally strong.")

    def bal():
        f = go.Figure()
        for k in range(n):
            f.add_bar(y=ob, x=W[k], name=ac[k], orientation="h", marker_color=CAT[k % len(CAT)])
        f.update_layout(barmode="relative")
        f.add_vline(x=0, line=dict(color=INK, width=1.5))
        f.update_xaxes(title_text="Against ← weight → for")
        f.update_yaxes(autorange="reversed")
        return pl.finish(f, 140 + 46 * m, True)
    out.fig(bal, "Forces for and against each objective")
    out.tab("Alliances and conflicts")
    C, E = r["C"], r["E"]
    out.fig(lambda: web(C - E, ac, "Mostly agreement", "Mostly conflict", arrows=False, size=r["r"]), "Net of agreements and conflicts", "Width: how much weight stands behind it.")
    out.fig(lambda: pl.heat(C, ac, ac, "Agreement", fmt=".1f"), "Agreements, weighted")
    out.fig(lambda: pl.heat(E, ac, ac, "Disagreement", fmt=".1f"), "Disagreements, weighted")
    pr = pd.DataFrame([{"Pair": f"{ac[i]} – {ac[j]}", "Agreement": C[i, j], "Disagreement": E[i, j], "Net": C[i, j] - E[i, j], "Common objectives": "; ".join(ob[k] for k in range(m) if W[i, k] * W[j, k] > 0) or "–", "Disputed": "; ".join(ob[k] for k in range(m) if W[i, k] * W[j, k] < 0) or "–"} for i in range(n) for j in range(i + 1, n)]).sort_values("Net", ascending=False)
    out.table(pr, "Pairs of actors", "Top: possible allies. Bottom: likely opponents.")
    out.table(pd.DataFrame({"Actor": ac, "Ambivalence": r["amb"]}).sort_values("Ambivalence", ascending=False), "Ambivalence", "Close to 1: ally on some objectives, opponent on others with the same actors.")
    # map of positions
    U, s, V = np.linalg.svd(W - W.mean(0), full_matrices=False)
    if len(s) > 1 and s[1] > 1e-9:
        X, Y = U[:, 0] * s[0], U[:, 1] * s[1]
        k = 100 * s ** 2 / (s ** 2).sum()
        out.fig(lambda: dots(X, Y, ac, f"First direction ({k[0]:.0f}%)", f"Second direction ({k[1]:.0f}%)", mid=(0, 0)), "Map of the positions", "Actors close to each other want the same.")
    out.tab("What if?")
    rows = []
    for i in range(n):
        for j in range(m):
            if P[i, j]:
                Q = P.copy()
                Q[i, j] = -Q[i, j]
                z = F.mactor(M, Q, None)
                rows.append({"Actor changes side": ac[i], "Objective": ob[j], "Balance now": r["pro"][j] - r["con"][j], "Balance then": z["pro"][j] - z["con"][j]})
    w = pd.DataFrame(rows)
    w["The majority changes"] = np.where(np.sign(w["Balance now"]) != np.sign(w["Balance then"]), "yes", "no")
    out.table(w.sort_values("The majority changes", ascending=False).head(15), "One actor changes sides", "Rows with yes: actors whose vote decides.")
    b = t.iloc[0]
    out.head().cards({"Actors": n, "Objectives": m, "Most powerful": ac[int(np.argmax(r["r"]))], "Most mobilising objective": b["Objective"], "Most disputed": t.sort_values("Conflict, %").iloc[-1]["Objective"], "Strongest alliance": pr.iloc[0]["Pair"]})
    out.good(f"Objectives with a majority behind them: {', '.join(t.loc[t['Balance'] > 0, 'Objective']) or 'none'}. Against: {', '.join(t.loc[t['Balance'] < 0, 'Objective']) or 'none'}. Likely opponents: {pr.iloc[-1]['Pair']}.")


page("fsmactor", "Strategies of the actors", "groups", "MACTOR: power, objectives, agreements, conflicts, change of sides", "Who has power over whom, who wants what, who can become an ally and where conflicts are likely.", "Godet (1994)", "MACTOR", None, _o4, _c4, "Analyse the actors")


# ==================================================================== cross-impact
def _o5(o, x):
    e0 = ["Oil demand peaks", "New free trade area", "Water crisis", "Tax reform", "Gas export record"]
    p0 = [.45, .4, .35, .5, .4]
    c = st.columns([5, 1])
    ev = names(o, c[0], "ev", "Events until the horizon", e0, 2, 9, "2 to 9 events, separated by ;")
    d = pd.DataFrame({"Event": ev, "Probability": p0 if ev == e0 else [.5] * len(ev)})
    p = sheet(o, "p", "Probability of each event", d, tuple(ev), cfg={"Event": NC.TextColumn(disabled=True), "Probability": NC.NumberColumn(min_value=.01, max_value=.99, step=.05)}, load=False)
    p = np.clip(pd.to_numeric(p["Probability"], errors="coerce").fillna(.5).to_numpy(float), .01, .99)
    C0 = [[1, .35, .4, .65, .2], [.4, 1, .35, .6, .5], [.5, .4, 1, .5, .35], [.55, .5, .35, 1, .4], [.25, .5, .3, .5, 1]]
    C = square(o, "C", "Probability of the column if the row happens", ev, np.array(C0) if ev == e0 else lambda i, j: p[j], lo=0., hi=1., step=.05, help="Same value as above: no link.")
    a = dict(ev=ev, p=p, C=C)
    c = st.columns(3)
    a["how"] = o.sel(c[0], "how", "Probabilities of the scenarios from", {"ls": "Closest joint distribution (SMIC type)", "mc": "Simulation in random order (Gordon and Hayward)"})
    a["B"] = o.int(c[1], "B", "Simulations", 20000, 2000, 200000, step=2000)
    return a


def _c5(out, x, a, cb):
    ev, p, C = a["ev"], a["p"], a["C"].copy()
    n = len(ev)
    np.fill_diagonal(C, 1)
    out.tab("Are the answers consistent?")
    rows, bad = [], 0
    for i in range(n):
        for j in range(n):
            if i != j:
                lo, hi = F.bounds(p, i, j)
                w = C[i, j] < lo - 1e-9 or C[i, j] > hi + 1e-9
                bad += w
                back = C[i, j] * p[i] / p[j]
                rows.append({"If": ev[i], "then": ev[j], "Given": C[i, j], "Lowest possible": lo, "Highest possible": hi, "Implied by the reverse answer": C[j, i] * p[j] / p[i], "Difference": abs(C[i, j] - C[j, i] * p[j] / p[i]), "Possible": "no" if w else "yes"})
    t = pd.DataFrame(rows)
    out.table(t.sort_values(["Possible", "Difference"], ascending=[True, False]).head(20), "Checks of the conditional probabilities", "P(A) P(B if A) must equal P(B) P(A if B). Large differences: ask again.")
    Z = np.array([[np.nan if i == j else C[i, j] / p[j] for j in range(n)] for i in range(n)])
    out.fig(lambda: pl.heat(Z, ev, ev, "Probability ratio", mid=1), "Strength of the links", "Probability of the column when the row happens, divided by its probability alone. Above 1: more likely.")
    out.fig(lambda: web(np.nan_to_num(np.log(np.maximum(Z, .05))), ev, "Makes more likely", "Makes less likely", cut=.05, size=p), "Links between the events")
    S, w = F.joint(p, C)
    M = F.gordon(p, C, a["B"])
    cb(.5)
    co = (M @ (2 ** np.arange(n)[::-1]))
    wm = np.array([(co == s @ (2 ** np.arange(n)[::-1])).mean() for s in S])
    W = w if a["how"] == "ls" else wm
    pf = W @ S
    q = (W[:, None, None] * S[:, :, None] * S[:, None, :]).sum(0)
    cf = q / np.maximum(pf[:, None], 1e-12)
    out.tab("Corrected probabilities")
    out.table(pd.DataFrame({"Event": ev, "Given": p, "Closest joint distribution": w @ S, "Simulation": M.mean(0), "Used": pf}), "Single probabilities", "Close to the given ones: the answers fit together.")
    out.fig(lambda: pl.heat(cf, ev, ev, "Probability of the column if the row happens", zmin=0, zmax=1), "Corrected conditional probabilities")
    out.table(pd.DataFrame({"Item": ["Impossible answers", "Mean difference to the given conditional probabilities", "Mean difference to the given single probabilities"], "Value": [bad, np.abs(cf - C)[~np.eye(n, dtype=bool)].mean(), np.abs(pf - p).mean()]}), "How far were the answers from a consistent set?")
    out.tab("Scenarios")
    i = np.argsort(-W)
    nm = lambda s: " ".join("●" if v else "○" for v in s)
    ind = np.prod(np.where(S == 1, pf, 1 - pf), 1)
    t = pd.DataFrame([{"Rank": r + 1, "Scenario": nm(S[k]), "What happens": "; ".join(ev[j] for j in range(n) if S[k, j]) or "None of the events", "Probability, %": 100 * W[k], "Sum so far, %": 100 * W[i[:r + 1]].sum(), "If the events were independent, %": 100 * ind[k]} for r, k in enumerate(i[:16])])
    out.table(t, "Most likely scenarios", "● happens, ○ does not, in the order of the list.")
    k = i[:12][::-1]
    out.fig(lambda: cp.hbars([cp._wrap("; ".join(ev[j] for j in range(n) if S[q_, j]) or "None", 60).replace("<br>", " ") for q_ in k], 100 * W[k], "Probability, %", fmt=".1f"), "Probabilities of the scenarios")
    out.fig(lambda: pl.heat(S[i[:12]].T.astype(float), [f"{r + 1}: {100 * W[i[r]]:.0f}%" for r in range(min(12, len(i)))], ev, "Happens", text=False, xtitle="Scenario and its probability"), "What happens in the twelve most likely scenarios")
    nn = W[W > .005]
    en = -(nn * np.log(nn)).sum() / np.log(len(S))
    ct = np.array([W[S.sum(1) == k].sum() for k in range(n + 1)])
    out.fig(lambda: cp.hbars([f"{k} events" for k in range(n + 1)][::-1], 100 * ct[::-1], "Probability, %", fmt=".1f"), "How many of the events happen?")
    cb(.7)
    out.tab("Levers")
    D = np.zeros((n, n))
    for e in range(n):
        u, v = F.gordon(p, C, max(a["B"] // 4, 2000), fix={e: 1}).mean(0), F.gordon(p, C, max(a["B"] // 4, 2000), fix={e: 0}).mean(0)
        D[e] = u - v
    np.fill_diagonal(D, np.nan)
    out.fig(lambda: pl.heat(D, ev, ev, "Change of the probability", mid=0, xtitle="Probability of"), "Difference between the row happening and not happening")
    out.table(pd.DataFrame({"Event": ev, "Moves the others by (sum of absolute changes)": np.nansum(np.abs(D), 1), "Is moved by the others": np.nansum(np.abs(D), 0)}).sort_values("Moves the others by (sum of absolute changes)", ascending=False), "Driving and dependent events")
    b = i[0]
    dr = ev[int(np.argmax(np.nansum(np.abs(D), 1)))]
    out.head().cards({"Events": n, "Scenarios": len(S), "Most likely, %": 100 * W[b], "Scenarios for 80%": int(np.searchsorted(np.cumsum(W[i]), .8) + 1), "Impossible answers": bad, "Spread (0 to 1)": en, "Strongest lever": dr})
    out.good(f"Most likely ({100 * W[b]:.0f}%): " + ("; ".join(ev[j] for j in range(n) if S[b, j]) or "none of the events happens") + f". The event that moves the others most: {dr}.")
    if bad:
        out.bad(f"{bad} conditional probabilities are outside the possible range for the given single probabilities. They were moved to the closest consistent values.")


page("fscross", "Cross-impact of events", "device_hub", "Consistency, joint probabilities of all scenarios, simulation, levers", "Events make each other more or less likely. From single and conditional probabilities to the probability of every combination.", "Gordon and Hayward (1968); Duperrin and Godet (1973)", "SMIC-Prob-Expert", None, _o5, _c5, "Compute the scenarios")


# ==================================================================== morphological box
BOX = pd.DataFrame([("Energy demand", "Falls fast; Stable; Grows"), ("Reform", "Slow; Fast"), ("Trade", "Closed; Regional; Open"), ("Technology", "Follower; Leader"), ("Society", "Tense; Cohesive")], columns=["Factor", "Variants, separated by ;"])
BJ = {("Falls fast", "Fast"): 2, ("Falls fast", "Slow"): -1, ("Falls fast", "Tense"): 1, ("Grows", "Slow"): 1, ("Grows", "Closed"): 1, ("Stable", "Regional"): 1, ("Slow", "Closed"): 2, ("Slow", "Follower"): 2, ("Slow", "Tense"): 2, ("Fast", "Open"): 2, ("Fast", "Leader"): 2, ("Fast", "Cohesive"): 1, ("Fast", "Closed"): -2,
      ("Closed", "Follower"): 2, ("Closed", "Tense"): 1, ("Closed", "Slow"): 1, ("Open", "Leader"): 2, ("Open", "Fast"): 1, ("Open", "Grows"): 1, ("Regional", "Cohesive"): 1, ("Leader", "Falls fast"): 1, ("Leader", "Fast"): 1, ("Follower", "Slow"): 1, ("Tense", "Slow"): 2, ("Tense", "Closed"): 1, ("Cohesive", "Fast"): 2, ("Cohesive", "Open"): 1, ("Leader", "Cohesive"): 1}


def _o6(o, x):
    a = {}
    a["how"] = o.sel(st.columns(2)[0], "how", "How the variants fit together", {"cib": "Effects of variants on variants, −3 to 3 (cross-impact balance)", "cca": "Consistency of pairs, 0 to 5 (0: excluded)"})
    B = sheet(o, "box", "Factors and their variants", BOX, rows="dynamic", load=False)
    fa, va = [], []
    for f, v in B.itertuples(index=False):
        w = [q.strip() for q in str(v or "").split(";") if q.strip()]
        if f and str(f).strip() and len(w) >= 2:
            fa.append(str(f).strip())
            va.append(w)
    if len(fa) < 2:
        st.warning("Give at least two factors with two variants each.")
        st.stop()
    lb = [f"{w}" if sum(w in q for q in va) == 1 else f"{f}: {w}" for f, v in zip(fa, va) for w in v]
    if len(set(lb)) < len(lb):
        st.warning("A factor has the same variant twice.")
        st.stop()
    own = [i for i, v in enumerate(va) for _ in v]
    if a["how"] == "cib":
        K = square(o, "J", "Effect of the row on the column", lb, lambda i, j: BJ.get((lb[i], lb[j]), 0) if own[i] != own[j] else 0, lo=-3, hi=3, help="−3 hinders strongly, 3 promotes strongly. Cells within one factor are not used.", tag="cib")
    else:
        K = square(o, "K", "Consistency of each pair (upper half)", lb, lambda i, j: 0 if own[i] == own[j] else int(np.clip(3 + BJ.get((lb[i], lb[j]), 0) + min(0, BJ.get((lb[j], lb[i]), 0)), 0, 5)) if not {lb[i], lb[j]} in ({"Fast", "Closed"}, {"Closed", "Open"}, {"Slow", "Leader"}) else 0, lo=0, hi=5, help="0 excludes the pair, 3 neutral, 5 supports strongly. Only cells above the diagonal are used.", tag="cca")
    c = st.columns(3)
    a["tol"] = o.int(c[0], "tol", "Tolerated inconsistency", 0, 0, 10, "Cross-impact balance: how much a variant may stay behind the best variant of its factor.") if a["how"] == "cib" else 0
    return a | dict(fa=fa, va=va, lb=lb, K=K)


def _c6(out, x, a, cb):
    fa, va, lb, K = a["fa"], a["va"], a["lb"], a["K"]
    size = [len(v) for v in va]
    st_ = np.r_[0, np.cumsum(size)]
    N = int(np.prod(size))
    m = len(fa)
    out.tab("The box")

    def box(mark=None):
        w = max(size)
        f = go.Figure()
        for i, v in enumerate(va):
            f.add_annotation(x=-.05, y=-i, text=f"<b>{fa[i]}</b>", showarrow=False, xanchor="right", font=dict(size=13, color=INK))
            for j, t in enumerate(v):
                on = mark is not None and mark[i] == j
                f.add_shape(type="rect", x0=j + .04, x1=j + .96, y0=-i - .38, y1=-i + .38, fillcolor=pl.main()[0] if on else pl.rgba(CAT[i % len(CAT)], .16), line=dict(color=CAT[i % len(CAT)], width=1))
                f.add_annotation(x=j + .5, y=-i, text=cp._wrap(t, 18), showarrow=False, font=dict(size=12, color="white" if on else INK))
        f.add_scatter(x=[0, w], y=[0, -m + 1], mode="markers", marker=dict(opacity=0), showlegend=False, hoverinfo="skip")
        f.update_xaxes(visible=False, range=[-.42 * w, w])
        f.update_yaxes(visible=False, range=[-m + .4, .6])
        return pl.finish(f, 80 + 58 * m, unified=False)
    out.fig(box, "Morphological box", f"{N:,} combinations are possible in principle.")
    Kp = K.copy()
    for i in range(m):
        Kp[st_[i]:st_[i + 1], st_[i]:st_[i + 1]] = np.nan
    if a["how"] == "cca":
        Kp = np.where(np.triu(np.ones_like(Kp), 1) > 0, Kp, np.nan)
    out.fig(lambda: pl.heat(Kp, lb, lb, "Effect" if a["how"] == "cib" else "Consistency", fmt=".0f", mid=0 if a["how"] == "cib" else None), "Judgements")
    lab = lambda z: [va[i][z[i]] for i in range(m)]
    if a["how"] == "cib":
        Z, inc, tot = F.cib(np.nan_to_num(K), size)
        ok = inc <= a["tol"]
        o = np.lexsort((-tot, inc))
        score, what = tot, "Total support"
        # succession: every factor moves to its best variant
        J = np.nan_to_num(K)
        at = {}
        ids = {tuple(z): i for i, z in enumerate(map(tuple, Z))}
        nx = np.empty(len(Z), int)
        New = np.empty_like(Z)
        for j in range(m):
            q = sum(J[st_[i] + Z[:, i]][:, st_[j]:st_[j + 1]] for i in range(m) if i != j)
            b = q.argmax(1)
            keep = q[np.arange(len(Z)), Z[:, j]] >= q.max(1)
            New[:, j] = np.where(keep, Z[:, j], b)
        mul = np.cumprod(np.r_[1, size[::-1][:-1]])[::-1]
        nx = New @ mul
        e = np.arange(len(Z))
        for _ in range(100):
            e = nx[e]
        u, c = np.unique(e, return_counts=True)
        for k, v in zip(u, c):
            if nx[k] == k:
                at[k] = v
    else:
        Z, bad, tot = F.cca(np.nan_to_num(K), size)
        ok, inc = bad == 0, bad.astype(float)
        o = np.lexsort((-tot, inc))
        score, what, at = tot, "Sum of the consistencies", {}
    cb(.6)
    k = o[ok[o]]
    out.tab("Consistent futures")
    out.table(pd.DataFrame({"Item": ["Possible combinations", "Consistent combinations", "Share, %"], "Value": [N, int(ok.sum()), 100 * ok.mean()]}), "How many remain?")
    lim = "Excluded pairs" if a["how"] == "cca" else "Inconsistency"
    show = k if len(k) else o[:10]
    if not len(k):
        out.bad("No combination is fully consistent. The closest ones are shown. Look again at the judgements or allow some inconsistency.")
    out.table(pd.DataFrame([{"No.": r + 1} | dict(zip(fa, lab(Z[i]))) | {lim: inc[i], what: score[i]} | ({"Weight as an end point, %": 100 * at.get(i, 0) / N} if a["how"] == "cib" else {}) for r, i in enumerate(show[:25])]), "Consistent futures" if len(k) else "Closest combinations", ("Consistent: every factor stands in the variant that the others support most. Weight: share of all starts that end there when each factor moves to its best variant." if a["how"] == "cib" else "No excluded pair. Highest sum first."))
    for r, i in enumerate(show[:4]):
        out.fig(lambda z=tuple(Z[i]): box(z), f"Future {r + 1}")
    if len(show) > 1:
        fr = np.array([[(Z[show][:, i] == j).mean() if j < size[i] else np.nan for j in range(max(size))] for i in range(m)])
        out.table(pd.DataFrame([{"Factor": fa[i], "Variant": va[i][j], "In the consistent futures, %": 100 * fr[i, j], "In all combinations, %": 100 / size[i]} for i in range(m) for j in range(size[i])]), "How often does each variant appear?", "0%: this variant never fits. 100%: it holds in every consistent future.")
        q = show[:14]
        D = (Z[q][:, None] != Z[q][None]).sum(2).astype(float)
        out.fig(lambda: pl.heat(D, [str(r + 1) for r in range(len(q))], [str(r + 1) for r in range(len(q))], "Factors that differ", fmt=".0f"), "How different are the futures?")
        pick = [0]
        while len(pick) < min(4, len(q)):
            j = int(np.argmax(D[pick].min(0)))
            if D[pick].min(0)[j] == 0:
                break
            pick.append(j)
        out.table(pd.DataFrame([{"No.": r + 1} | dict(zip(fa, lab(Z[q[r]]))) for r in pick]), "A small set of very different futures", "Good candidates for the scenarios to write.")
    if a["how"] == "cib":
        out.tab("Why is it consistent?")
        z = Z[show[0]]
        J = np.nan_to_num(K)
        rows = []
        for j in range(m):
            q = np.array([sum(J[st_[i] + z[i], st_[j] + l] for i in range(m) if i != j) for l in range(size[j])])
            for l in range(size[j]):
                rows.append({"Factor": fa[j], "Variant": va[j][l], "Support from the others": q[l], "In future 1": "●" if l == z[j] else ""})
        out.table(pd.DataFrame(rows), "Balance of future 1", "In each factor the chosen variant has the highest support.")
        g = np.random.default_rng(1)
        ct = np.zeros(len(Z))
        for _ in range(200):
            G = np.clip(J + g.choice([-1, 0, 1], J.shape, p=[.15, .7, .15]) * (J != 0), -3, 3)
            ct += F.cib(G, size)[1] <= a["tol"]
        w = np.argsort(-ct)[:10]
        out.table(pd.DataFrame([{"Future": " · ".join(lab(Z[i])), "Stays consistent, %": ct[i] / 2} for i in w if ct[i] > 0]), "When the judgements change a little", "Each judgement moves by one step with probability 30%.")
    out.head().cards({"Factors": m, "Combinations": f"{N:,}", "Consistent": int(ok.sum()), "Best": " · ".join(lab(Z[show[0]]))})
    out.good(f"{int(ok.sum())} of {N:,} combinations hold together. The first: {' · '.join(lab(Z[show[0]]))}.")


page("fsmorph", "Morphological box and cross-impact balances", "grid_on", "All combinations of variants, consistency, end points, sensitivity", "Builds futures from factors with variants, and keeps those whose parts fit together.", "Zwicky (1969); Ritchey (2006); Weimer-Jehle (2006)", "ScenarioWizard; MORPHOL", None, _o6, _c6, "Find the consistent futures")
