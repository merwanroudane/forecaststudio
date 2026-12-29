"""Trend and trend breaks with unknown persistence, adaptive lasso, changes in persistence."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from engine import ur, urnew as un
from engine.base import ModelError
from ui import plots as pl
from ui.colors import CAT
from ui.kit import Opt, advanced, header, panel, report, run
from ui.report import cell, pval
from .common import level_fig, ratio, series_data, series_opts, show_tests, star
from .roots2 import HOWB, boots, drawtab


# ================================================================ trend
def page_trend():
    header("Trend and trend break", "trending_up", "Is there a trend, and does it change? Tests that hold whether the noise around the trend is stationary or has a unit root, so they can come before the unit-root test.",
           "Harvey, Leybourne and Taylor (2007), Perron and Yabu (2009a, 2009b)", "robusttrend, perronyabu")
    p = panel()
    o = Opt("urtrend", p)
    with st.container(border=True, key="opt_urtrend"):
        v = series_opts(o, p, 3, dets=(), lags=False, mx=8)
        c = st.columns(3)
        o.multi(c[0], "mod", "What may break", ["A", "B", "C"], ["C", "B"], names={"A": "Level", "B": "Trend slope", "C": "Level and slope"})
        o.int(c[1], "pmax", "Maximum lags", 4, 0, 12)

    def go_(cb):
        x, Q = o.val, []
        L = series_data(p, v, x["how"], 24)
        for i, (s, y, t) in enumerate(L):
            w = {}
            for j, m in enumerate(x["mod"]):
                w[m] = un.t_wbreak(y, m, min(x["pmax"], max(0, len(y) // 8)))
                cb((i + (j + 1) / (len(x["mod"]) + 1)) / len(L))
            Q.append((s, y, t, un.t_trend(y, min(x["pmax"], max(0, len(y) // 8))), w))
        return Q
    r = run(o, go_, "Run the tests")
    if not r:
        return
    Q, R = r["out"], report(o, r, "Trend and trend break")
    M = {"A": "Level", "B": "Trend slope", "C": "Level and slope"}
    R.cards({s: ("trend" if a["rows"][1][2] < .05 else "no clear trend") + (", break" if any(k["p"] < .05 for k in w.values()) else "") for s, _, _, a, w in Q})
    t = st.tabs(["Is there a trend?", "Does it break?", "Statistic by date", "Series"])
    with t[0]:
        q = []
        for s, _, _, a, _ in Q:
            q += [{"Series": s, "Test": n, "Statistic": cell(z, 3) + star(k), "p-value": pval(k)} for n, z, k in a["rows"]]
        R.table(pd.DataFrame(q), "Null hypothesis: no linear trend", "The first three rows are valid for both kinds of noise. In short samples prefer the simulated p-value: it is the larger of the two found under white noise and under a random walk. The last two rows are valid for one kind of noise only. * 10%, ** 5%, *** 1%.")
        d = pd.DataFrame([(s, a["slope"], a["se"], a["slope"] - 1.96 * a["se"], a["slope"] + 1.96 * a["se"], a["root"], a["lag"], a["lam"]) for s, _, _, a, _ in Q], columns=["Series", "Slope", "Std. err.", "Low 95%", "High 95%", "Root of the noise", "Lags", "Weight on I(1)"])
        R.table(d, "Slope of the trend", "Generalised least squares with the estimated root, set to one when it is close to one.", numbers=d)
        f = go.Figure()
        z = [(s, a["slope"] / np.std(np.diff(y)), a["se"] / np.std(np.diff(y))) for s, y, _, a, _ in Q]
        f.add_scatter(x=[k[1] for k in z], y=[k[0] for k in z], error_x=dict(type="data", array=[1.96 * k[2] for k in z], color=pl.main()[0], thickness=2), mode="markers", marker=dict(size=11, color=pl.main()[0]), hovertemplate="%{x:.3f}<extra>%{y}</extra>")
        f.add_vline(x=0, line=dict(color="#8a7a5c", width=1.2, dash="dash"))
        f.update_xaxes(title_text="Slope per period, in standard deviations of the changes")
        R.fig(pl.finish(f, 130 + 55 * len(z), False), "Slopes with 95% intervals")
    with t[1]:
        q = [{"Series": s, "What breaks": M[m], "Exp-W": cell(k["stat"], 3) + star(k["p"]), "10%": cell(k["cv"][2], 2), "5%": cell(k["cv"][1], 2), "1%": cell(k["cv"][0], 2), "p-value": pval(k["p"]), "p, noise I(0)": pval(k["p0"]), "p, noise I(1)": pval(k["p1"]),
              "Date": p.tlab(c[min(k["at"], len(c) - 1)]), "Least-squares date": p.tlab(c[min(k["ls"], len(c) - 1)]), "Lags": k["lag"]} for s, _, c, _, w in Q for m, k in w.items()]
        if q:
            R.table(pd.DataFrame(q), "Null hypothesis: no break", "Critical values simulated for this sample size, the larger of the two kinds of noise. The two extra p-values show what the test would say if the kind of noise were known. Date: the largest Wald statistic.")
            I = []
            for s, y, c, _, w in Q:
                for m, k in w.items():
                    b, T = k["at"], len(y)
                    X = np.column_stack([np.ones(T), np.arange(T)] + ([1. * (np.arange(T) >= b)] if m != "B" else []) + ([np.maximum(np.arange(T) + 1 - b, 0)] if m != "A" else []))
                    I.append((f"{s}: {M[m].lower()}", y, c, X @ np.linalg.lstsq(X, y, rcond=None)[0], [c[min(b, T - 1)]]))
            R.fig(level_fig(p, I[:9]), "Trend with the break at the chosen date")
        else:
            st.info("Choose what may break to run the second test.")
    with t[2]:
        for s, y, c, _, w in Q:
            if not w:
                continue
            f = pl.make_subplots(2, 1, shared_xaxes=True, vertical_spacing=.08, row_heights=[.6, .4])
            for j, (m, k) in enumerate(w.items()):
                f.add_scatter(x=p.time(c), y=k["W"], mode="lines", name=M[m], line=dict(color=CAT[j], width=2.1), row=1, col=1, hovertemplate="%{y:.2f}")
                f.add_scatter(x=p.time(c), y=k["root"], mode="lines", name=M[m], showlegend=False, line=dict(color=CAT[j], width=1.8), row=2, col=1, hovertemplate="%{y:.3f}")
            f.update_yaxes(title_text="Wald statistic", row=1, col=1)
            f.update_yaxes(title_text="Root of the noise", row=2, col=1)
            R.fig(pl.finish(f, 460, True), f"{s}: break statistic at each date")
    with t[3]:
        R.fig(level_fig(p, [(s, y, c, y - ur.dem(y, "ct"), None) for s, y, c, _, _ in Q]), "Series and least-squares trends")
    R.export()


# ================================================================ adaptive lasso
def page_lasso():
    header("Adaptive lasso", "filter_alt", "A unit-root test from variable selection: how large must the penalty be before the lagged level leaves the ADF regression? A large value speaks against a unit root.",
           "Arnold and Reinschlüssel (2024, 2026)", "lassour")
    p = panel()
    o = Opt("urlasso", p)
    with st.container(border=True, key="opt_urlasso"):
        v = series_opts(o, p, 2, dets=("c", "ct", "n"), lags=False, mx=6)
        c = st.columns(4)
        o.int(c[0], "pmax", "Maximum lags", 8, 0, 24)
        o.tog(c[1], "boot", "Sieve wild bootstrap", True, help="Robust to changing variance. Without it: published critical values.")
        boots(o, 299, not o.val["boot"], c[2:])

    def go_(cb):
        x, R = o.val, []
        L = series_data(p, v, x["how"], 24)
        for i, (s, y, t) in enumerate(L):
            R += [(s, q, t) for q in un.t_lasso(y, x["det"], min(x["pmax"], len(y) // 4), x["B"], x["seed"], x["boot"], lambda u: cb((i + u) / len(L)))]
        return dict(R=R, L=L)
    r = run(o, go_, "Run the test", HOWB)
    if not r:
        return
    rows, L = r["out"]["R"], r["out"]["L"]
    R = report(o, r, "Adaptive lasso unit-root test")
    t = st.tabs(["Tests", "Solution path", "Bootstrap distributions", "Volatility", "Series"])
    with t[0]:
        show_tests(R, rows, "Penalty at which the lagged level enters", "Right-tailed. The second statistic multiplies the weight of the lagged level by a measure of persistence, which adds power. The statistics do not look at the sign: when the coefficient of the lagged level is positive, a rejection points to an explosive or trending series, not to a stationary one.", {"Coefficient": lambda q, _: cell(q["extra"]["rho"], 4)}, src=False)
        ratio(R, rows)
    with t[1]:
        for s, q, _ in rows[::2]:
            P = q["extra"]["lasso"]
            l, B = np.array([a[0] for a in P]), np.array([a[1] for a in P])
            f = go.Figure()
            for j in range(B.shape[1]):
                f.add_scatter(x=l, y=B[:, j], mode="lines+markers", name="Lagged level" if j == 0 else f"Lagged change {j}", line=dict(color=CAT[j % 8], width=3 if j == 0 else 1.7), marker_size=6, hovertemplate="%{y:.4f}")
            f.update_xaxes(title_text="Penalty λ")
            f.update_yaxes(title_text="Coefficient")
            R.fig(pl.finish(f, 380, True), f"{s}: coefficients along the path", "From right to left the penalty falls and the variables enter one by one. The test looks at the point where the lagged level leaves zero.")
            d = pd.DataFrame(np.column_stack([l, B]), columns=["λ", "Lagged level"] + [f"Lagged change {j}" for j in range(1, B.shape[1])])
            R.table(d, f"{s}: solution path", numbers=d)
    with t[2]:
        if any("draws" in q["extra"] for _, q, _ in rows):
            drawtab(R, rows, "Distribution under the null")
        else:
            st.info("Turn on the bootstrap to see the distributions.")
    with t[3]:
        I = []
        for i, (s, y, c) in enumerate(L):
            w = un._fd(y, r["val"]["det"])
            dy, X = un._pad(w, rows[2 * i][1]["lag"])
            I.append((s, np.sqrt(un._npve(dy - X @ np.linalg.lstsq(X, dy, rcond=None)[0])), c[1:], None, None))
        R.fig(level_fig(p, I), "Smoothed standard deviation of the shocks", "A line far from flat is the reason to prefer the wild bootstrap.")
    with t[4]:
        R.fig(level_fig(p, [(s, y, c, None, None) for s, y, c in L]), "Series")
    R.export()


# ================================================================ persistence
def page_persist():
    header("Changes in persistence", "swap_horiz", "Did the series pass from stationary to a unit root, or the other way? Tests of a constant order of integration, with the date of the change.",
           "Kim (2000), Busetti and Taylor (2004), Cavaliere and Taylor (2008), Kejriwal, Yu and Perron (2020)", "kypshift")
    p = panel()
    o = Opt("urpers", p)
    with st.container(border=True, key="opt_urpers"):
        v = series_opts(o, p, 1, dets=("c", "ct"), lags=False, mx=6)
        c = st.columns(5)
        o.tog(c[0], "two", "Allow two changes", True)
        o.sel(c[1], "trim", "Shortest regime", {.15: "15%", .2: "20%", .1: "10%", .25: "25%"})
        o.int(c[2], "pmax", "Maximum lags", 4, 0, 12)
        boots(o, 299, c=c[3:])

    def go_(cb):
        x, Q = o.val, []
        L = series_data(p, v, x["how"], 24)
        for i, (s, y, t) in enumerate(L):
            a = un.ratios(y, x["det"], max(x["trim"], .15), x["B"], x["seed"], lambda u: cb((i + u / 2) / len(L)))
            b = un.switches(y, x["det"], min(x["pmax"], len(y) // 10), x["trim"], x["B"], x["seed"], x["two"], lambda u: cb((i + .5 + u / 2) / len(L)))
            Q.append((s, y, t, a, b))
        return Q
    r = run(o, go_, "Run the tests", HOWB)
    if not r:
        return
    Q, R = r["out"], report(o, r, "Changes in persistence")
    lab = lambda c, b: p.tlab(c[min(int(b), len(c) - 1)])
    best = {}
    for s, y, c, a, b in Q:
        best[s] = b["best"]
    R.cards({s: un.PAT[best[s]] if b["ptop"] < .05 else "unit root throughout is not rejected" for s, _, _, _, b in Q})
    t = st.tabs(["Null: a unit root throughout", "Null: stationary throughout", "Ratio by date", "Regimes"])
    with t[0]:
        q = []
        for s, y, c, a, b in Q:
            q += [{"Series": s, "Pattern": un.PAT[j], "F": cell(f_, 3) + star(b["p"][j]), "Bootstrap p": pval(b["p"][j]), "First change": lab(c, b["at"][j][0]), "Second change": lab(c, b["at"][j][1]) if len(b["at"][j]) > 1 else "", "Lags": b["lag"]} for j, f_ in enumerate(b["F"])]
            q.append({"Series": s, "Pattern": "Any of them (smallest p-value)", "F": cell(b["top"], 3) + star(b["ptop"]), "Bootstrap p": pval(b["ptop"]), "First change": "", "Second change": "", "Lags": b["lag"]})
        R.table(pd.DataFrame(q), "Moves between a unit root and a stationary part", "Largest F statistic over the dates, wild bootstrap with random signs. Only a root below one counts as stationary. The last line shows the smallest p-value and, beside it, its own p-value that allows for the choice among patterns. A series that is stationary all the time also rejects, so read this table together with the next one.")
        f = go.Figure()
        for j, k in enumerate(un.PAT):
            f.add_bar(x=[s for s, *_ in Q], y=[b["F"][j] if j < len(b["F"]) else None for *_, b in Q], name=k, marker=dict(color=CAT[j], line=dict(color="white", width=1.5)), hovertemplate="%{y:.2f}")
        f.update_yaxes(title_text="F statistic")
        R.fig(pl.finish(f, 360, True), "Statistic of each pattern")
    with t[1]:
        q = [{"Series": s, "Statistic": n, "Value": cell(z, 3) + star(k2), "p, Gaussian": pval(k1), "p, wild bootstrap": pval(k2)} for s, _, _, a, _ in Q for n, z, k1, k2 in a["rows"]]
        R.table(pd.DataFrame(q), "Ratio tests of Kim and of Busetti and Taylor", "The null is a series that is stationary all the time. A unit root throughout also rejects often, in either direction, so a rejection here and in the first table together speaks for a change.")
        R.table(pd.DataFrame([(s, lab(c, a["up"]), lab(c, a["down"])) for s, _, c, a, _ in Q], columns=["Series", "Date if persistence rises", "Date if persistence falls"]), "Dates")
    with t[2]:
        I = [(s, np.log(a["K"]), c, None, [c[a["up"]], c[a["down"]]]) for s, _, c, a, _ in Q]
        R.fig(level_fig(p, I, ytitle="Log ratio"), "Log of Kim's ratio at each date", "Above zero: more persistent after the date than before it. Dashed: the highest and the lowest point.")
    with t[3]:
        I, q = [], []
        for s, y, c, a, b in Q:
            j = best[s]
            d = [int(k) for k in b["at"][j]]
            I.append((f"{s}: {un.PAT[j]}", y, c, None, [c[min(k, len(c) - 1)] for k in d]))
            e = [0, *d, len(y)]
            for i, (lo, hi) in enumerate(zip(e, e[1:])):
                z = y[lo:hi]
                if len(z) > 6:
                    X = np.column_stack([z[:-1], np.ones(len(z) - 1)])
                    q.append((s, un.PAT[j].replace("then ", "").split(", ")[i], p.tlab(c[lo]), p.tlab(c[hi - 1]), hi - lo, np.linalg.lstsq(X, z[1:], rcond=None)[0][0], np.std(np.diff(z))))
        R.fig(level_fig(p, I), "Pattern with the smallest p-value")
        d = pd.DataFrame(q, columns=["Series", "Regime", "From", "To", "Periods", "First-order root", "Std. dev. of changes"])
        R.table(d, "Regimes of that pattern", numbers=d)
    R.export()
