"""Looking at the series: figures, missing values, outliers, turning points, cycles, form."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from engine import desc, ur, urmore as um
from engine.base import ModelError
from ui import data as dt, plots as pl
from ui.colors import CAT
from ui.kit import P, Opt, advanced, header, panel, report, run
from ui.report import Report, cell, pval
from .common import DET, STAR, cvstar, dates, level_fig, ratio, reads, series_data, series_opts, show_tests, transform

SEAS = {"M": "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split(), "Q": ["Q1", "Q2", "Q3", "Q4"]}


def season_code(p, t, s):
    return (np.asarray(t) + (int(p.t0) if p.freq in ("M", "Q") else 0)) % s


def page_explore():
    header("Explore the series", "travel_explore", "Every figure to look at before a test: levels, changes, distribution, memory, seasonality, moving moments and co-movement.")
    p = panel()
    o = Opt("explore", p)
    with st.container(border=True, key="opt_explore"):
        v = series_opts(o, p, 4, dets=(), lags=False)
        c = st.columns(3)
        o.int(c[0], "m", "Lags in the correlograms", min(36, len(p.df) // 4), 4, 200)
        o.int(c[1], "w", "Window of the moving statistics", max(8, min(5 * max(p.per, 4), len(p.df) // 5)), 5, 1000)
        o.int(c[2], "s", "Periods in a year or cycle", p.per, 1, 366)
    r = run(o, lambda cb: series_data(p, v, o.val["how"]), "Draw the figures")
    if not r:
        return
    L, x = r["out"], r["val"]
    R = report(o, r, "Exploring the series")
    N = [a[0] for a in L]
    t = st.tabs(["Series", "Distribution", "Correlograms", "Spectrum", "Moving statistics", "Seasonality", "Co-movement"])
    with t[0]:
        R.table(pd.DataFrame([(s, len(y), p.tlab(c[0]), p.tlab(c[-1]), y.mean(), y.std(ddof=1), y.min(), np.median(y), y.max(), float(pd.Series(y).skew()), float(pd.Series(y).kurt() + 3), y.std(ddof=1) / abs(y.mean()) if y.mean() else np.nan) for s, y, c in L], columns=["Series", "Periods", "From", "To", "Mean", "S.D.", "Minimum", "Median", "Maximum", "Skewness", "Kurtosis", "Coef. of variation"]), "Descriptive statistics", digits=3)
        R.fig(level_fig(p, [(s, y, c, None, None) for s, y, c in L]), "Series")
        if len(L) > 1:
            f = go.Figure()
            for j, (s, y, c) in enumerate(L):
                f.add_scatter(x=p.time(c), y=(y - y.mean()) / y.std(), mode="lines", name=s, line=dict(color=CAT[j % 8], width=1.8), hovertemplate="%{y:.2f}")
            f.update_yaxes(title_text="Standard deviations from the mean")
            R.fig(pl.finish(f, 400, True), "All series on one scale")
    with t[1]:
        R.table(pd.DataFrame([(s, n, a, pval(b), "Rejected" if b < .05 else "Not rejected") for s, y, _ in L for n, a, b in desc.normality(y)], columns=["Series", "Test", "Statistic", "p-value", "Normality at 5%"]), "Normality", "These tests assume independent observations; for a persistent series use its changes or residuals.")
        R.fig(pl.hists([y for _, y, _ in L], N, "Value"), "Histograms and the normal curve")
        nc = min(3, len(L))
        f = pl.grid(int(np.ceil(len(L) / nc)), nc, N)
        from scipy import stats
        for j, (s, y, _) in enumerate(L):
            z = np.sort((y - y.mean()) / y.std())
            q = stats.norm.ppf((np.arange(1, len(z) + 1) - .5) / len(z))
            f.add_scatter(x=q, y=z, mode="markers", marker=dict(color=pl.main()[0], size=5), showlegend=False, hovertemplate="%{x:.2f}, %{y:.2f}<extra></extra>", row=j // nc + 1, col=j % nc + 1)
            f.add_scatter(x=[q[0], q[-1]], y=[q[0], q[-1]], mode="lines", line=dict(color=pl.main()[2], width=1.6, dash="dash"), showlegend=False, hoverinfo="skip", row=j // nc + 1, col=j % nc + 1)
        f.update_xaxes(title_text="Normal quantile")
        f.update_yaxes(title_text="Sample quantile", col=1)
        R.fig(pl.finish(f, 90 + 270 * int(np.ceil(len(L) / nc)), False, False), "Quantiles against the normal distribution")
        f = go.Figure()
        for j, (s, y, _) in enumerate(L):
            f.add_violin(y=(y - np.median(y)) / y.std(), name=s, line_color=CAT[j % 8], box_visible=True, points="outliers", hoverinfo="y+name")
        f.update_yaxes(title_text="Standard deviations from the median")
        R.fig(pl.finish(f, 380, False, False), "Shape of each distribution")
    with t[2]:
        for s, y, _ in L:
            m = min(x["m"], len(y) // 2 - 1)
            a, b = desc.acf(y, m)
            f = pl.make_subplots(1, 2, subplot_titles=["Autocorrelation", "Partial autocorrelation"])
            for j, z in enumerate((a, b)):
                f.add_bar(x=np.arange(1, m + 1), y=z, marker_color=pl.main()[0], row=1, col=j + 1, showlegend=False, hovertemplate="lag %{x}: %{y:.3f}<extra></extra>")
                for g in (1.96, -1.96):
                    f.add_hline(y=g / np.sqrt(len(y)), line=dict(color=pl.main()[2], width=1.3, dash="dash"), row=1, col=j + 1)
            f.update_xaxes(title_text="Lag")
            R.fig(pl.finish(f, 300, False, False), f"{s}: correlograms", data=pd.DataFrame({"Lag": np.arange(1, m + 1), "Autocorrelation": a, "Partial autocorrelation": b}))
        show_tests(R, [(s, q, c) for s, y, c in L for q in desc.depend(y - y.mean(), min(x["m"], 12)) + [desc.runs(y)]], "Serial dependence and ARCH effects", src=False)
    with t[3]:
        nc = min(2, len(L))
        f = pl.grid(int(np.ceil(len(L) / nc)), nc, N)
        w = []
        for j, (s, y, _) in enumerate(L):
            z = (y - np.polyval(np.polyfit(np.arange(len(y)), y, 1), np.arange(len(y)))) * np.hanning(len(y))
            I = np.abs(np.fft.rfft(z)[1:]) ** 2
            I = np.convolve(np.pad(I, 2, mode="edge"), [1 / 9, 2 / 9, 3 / 9, 2 / 9, 1 / 9], "valid")
            pr = len(y) / np.arange(1, len(I) + 1)
            f.add_scatter(x=pr, y=100 * I / I.sum(), mode="lines", line=dict(color=pl.main()[0], width=2), fill="tozeroy", fillcolor=pl.main()[1], showlegend=False, hovertemplate="%{x:.1f} periods: %{y:.1f}%<extra></extra>", row=j // nc + 1, col=j % nc + 1)
            i = np.argsort(-I)[:1]
            w.append((s, float(pr[i[0]]), *(100 * I[(pr >= a) & (pr < b)].sum() / I.sum() for a, b in ((2, 6), (6, 32), (32, np.inf)))))
        f.update_xaxes(type="log", title_text="Length of the cycle, periods (log scale)")
        f.update_yaxes(title_text="Share of the variance, %", col=1)
        R.fig(pl.finish(f, 100 + 270 * int(np.ceil(len(L) / nc)), False, False), "Spectrum around the linear trend")
        R.table(pd.DataFrame(w, columns=["Series", "Strongest cycle, periods", "2 to 6 periods, %", "6 to 32 periods, %", "Over 32 periods, %"]), "Where the variance comes from", digits=1)
    with t[4]:
        w = x["w"]
        G = [(s, pd.Series(y), c) for s, y, c in L if len(y) > w + 5]
        if G:
            R.fig(pl.panels([p.time(c) for _, _, c in G], [s.rolling(w).mean() for _, s, _ in G], [a[0] for a in G], "Mean", zero=False), f"Moving mean, {w} periods")
            R.fig(pl.panels([p.time(c) for _, _, c in G], [s.rolling(w).std() for _, s, _ in G], [a[0] for a in G], "Standard deviation", zero=False), f"Moving standard deviation, {w} periods")
            R.fig(pl.panels([p.time(c) for _, _, c in G], [s.rolling(w).corr(s.shift(1)) for _, s, _ in G], [a[0] for a in G], "Correlation with the previous period"), f"Moving first autocorrelation, {w} periods", "Rising towards one: the series becomes more persistent.")
        else:
            st.info("The window is longer than the series.")
    with t[5]:
        S = x["s"]
        if S < 2:
            st.info("Set the number of periods in a year above one to see the seasonal figures.")
        else:
            w = []
            for s, y, c in L:
                if len(y) < 2 * S + 1:
                    continue
                k = season_code(p, c, S)
                nm = SEAS.get(p.freq) if SEAS.get(p.freq) and len(SEAS[p.freq]) == S else [str(i + 1) for i in range(S)]
                tr, se, re = desc.stl_parts(y, S)
                w.append((s, max(0, 1 - re.var() / (tr + re).var()), max(0, 1 - re.var() / (se + re).var()), nm[int(k[int(np.argmax(se))])], nm[int(k[int(np.argmin(se))])]))
                f = pl.make_subplots(4, 1, shared_xaxes=True, vertical_spacing=.03, subplot_titles=None)
                for i, (z, n) in enumerate(((y, "Series"), (tr, "Trend"), (se, "Seasonal"), (re, "Remainder"))):
                    f.add_scatter(x=p.time(c), y=z, mode="lines", line=dict(color=pl.INK if i == 0 else pl.main()[0], width=1.6), showlegend=False, hovertemplate="%{y:.4g}<extra>" + n + "</extra>", row=i + 1, col=1)
                    f.update_yaxes(title_text=n, row=i + 1, col=1)
                R.fig(pl.finish(f, 520), f"{s}: trend, seasonal pattern and remainder")
                if S <= 53:
                    f = go.Figure()
                    z = y - tr
                    for i in range(S):
                        f.add_box(y=z[k == i], name=nm[i], marker_color=pl.main()[0], line_width=1.5, hoverinfo="y")
                    f.update_yaxes(title_text="Deviation from the trend")
                    R.fig(pl.finish(f, 320, False, False), f"{s}: by season")
            if w:
                R.table(pd.DataFrame(w, columns=["Series", "Strength of the trend", "Strength of the seasonality", "Highest season", "Lowest season"]), "Strength of trend and seasonality", "Between 0 and 1. Robust decomposition by loess (STL).", 3)
    with t[6]:
        if len(v) < 2:
            st.info("Choose two or more series to see how they move together.")
        else:
            X, c = p.get(v)
            Z = np.column_stack([transform(X[:, i], x["how"]) for i in range(len(v))])
            d = np.diff(Z, axis=0)
            R.fig(pl.heat(np.corrcoef(Z.T), N, N, "Correlation", -1, 1), "Correlations")
            R.fig(pl.heat(np.corrcoef(d.T), N, N, "Correlation", -1, 1), "Correlations of the changes", "Two trending series correlate strongly even when nothing links them. The changes are the safer guide.")
            m = min(24, len(d) // 4)
            z = (d - d.mean(0)) / d.std(0)
            h = np.arange(-m, m + 1)
            T = len(z)
            cc = lambda a, b: [(z[max(0, k):T + min(0, k), a] * z[max(0, -k):T - max(0, k), b]).sum() / T for k in h]
            pr = [(0, j) for j in range(1, min(len(v), 7))]
            f = pl.panels(h, [cc(a, b) for a, b in pr], [f"{N[b]} leads (right) or lags {N[a]}" for a, b in pr], "Correlation of the changes", "Lag")
            f.update_traces(mode="lines+markers", marker_size=5)
            for i in range(len(pr)):
                for g in (1.96, -1.96):
                    f.add_hline(y=g / np.sqrt(T), line=dict(color=pl.main()[2], width=1.2, dash="dash"), row=i // 3 + 1, col=i % 3 + 1)
            R.fig(f, f"Cross-correlations with {N[0]}")
            if len(v) <= 6:
                f = go.Figure(go.Splom(dimensions=[dict(label=n, values=Z[:, i]) for i, n in enumerate(N)], marker=dict(color=np.arange(len(Z)), colorscale=pl.scale(), size=4, opacity=.75), diagonal_visible=False, showupperhalf=False, hovertemplate="%{x:.3g}, %{y:.3g}<extra></extra>"))
                R.fig(pl.finish(f, 180 + 120 * len(v), False, False), "Every pair of series", "Colour: from the first period to the last.")
    R.export()


# ================================================================ missing values
def page_missing():
    header("Missing values", "data_alert", "Where the gaps are, and what each way of filling them would do. The method you prefer can then be applied on the data page.")
    p = panel()
    o = Opt("missing", p)
    full = p.df
    with st.container(border=True, key="opt_missing"):
        c = st.columns([2, 2, 1, 1])
        a = [v for v in p.vars if full[v].isna().any()]
        o.sel(c[0], "v", "Series", p.vars, index=p.vars.index(a[0]) if a else 0)
        o.multi(c[1], "how", "Methods", list(dt.HOW), [k for k in dt.HOW if k in ("linear", "spline", "kalman", "season")], names=dt.HOW)
        o.int(c[2], "n", "Values hidden in the comparison, %", 10, 2, 40)
        o.int(c[3], "seed", "Random seed", 1, 0, 10 ** 6)

    def go_(cb):
        x = o.val
        if not x["how"]:
            raise ModelError("Choose at least one method.")
        y = full[x["v"]].to_numpy(float)
        ok = np.flatnonzero(np.isfinite(y))
        if len(ok) < 15:
            raise ModelError("The series has fewer than 15 values.")
        F = {h: dt.impute(y, h, p.per) for h in x["how"]}
        G, E = np.random.default_rng(x["seed"]), []
        for i in range(12):                                # hide known values and see who recovers them
            m = max(1, int(x["n"] / 100 * len(ok)))
            if i % 2:
                b = max(2, min(6, m))
                s = G.choice(ok[1:-b - 1], max(1, m // b), replace=False)
                j = np.unique(np.concatenate([np.arange(k, k + b) for k in s]))
                j = j[np.isfinite(y[j])]
            else:
                j = G.choice(ok[1:-1], m, replace=False)
            z = y.copy()
            z[j] = np.nan
            for h in x["how"]:
                e = dt.impute(z, h, p.per)[j] - y[j]
                E.append((h, "Runs of missing values" if i % 2 else "Scattered missing values", np.nanmean(e ** 2), np.nanmean(np.abs(e))))
            cb((i + 1) / 12)
        return dict(y=y, F=F, E=pd.DataFrame(E, columns=["h", "k", "m", "a"]))
    r = run(o, go_, "Compare the methods")
    N = full[p.vars].isna()
    if not r:
        return
    R = report(o, r, "Missing values")
    y, F, E, v = r["out"]["y"], r["out"]["F"], r["out"]["E"], r["val"]["v"]
    t = st.tabs(["Where the gaps are", "Filled series", "Which method recovers hidden values?"])
    with t[0]:
        q = []
        for a in p.vars:
            g = N[a].to_numpy()
            i = np.flatnonzero(~g)
            ins = g[i[0]:i[-1] + 1] if len(i) else g
            run_ = [len(s) for s in "".join("1" if z else "0" for z in ins).split("0") if s]
            q.append((a, int(g.sum()), 100 * g.mean(), int(ins.sum()), len(run_), max(run_, default=0), p.tlab(full._t.iloc[i[0]]) if len(i) else "", p.tlab(full._t.iloc[i[-1]]) if len(i) else ""))
        R.table(pd.DataFrame(q, columns=["Series", "Missing", "%", "Inside the sample", "Gaps", "Longest gap", "First value", "Last value"]), "Missing values by series", digits=1)
        if N.any().any():
            f = go.Figure(go.Heatmap(z=N.T.to_numpy(int), x=p.time(full._t), y=p.vars, colorscale=[[0, "#FBE7B2"], [1, "#c75b00"]], showscale=False, hovertemplate="%{y}, %{x}<extra></extra>", ygap=3))
            f.update_yaxes(autorange="reversed")
            R.fig(pl.finish(f, 120 + 28 * len(p.vars), False, False), "Map of the missing values", "Dark: missing.")
        else:
            R.note("No value is missing in this data set. The last tab still shows how each method would recover hidden values.")
    with t[1]:
        f = go.Figure()
        m = ~np.isfinite(y)
        x_ = p.time(full._t)
        f.add_scatter(x=x_, y=y, mode="lines+markers", marker_size=4, line=dict(color=pl.INK, width=1.6), name="Observed", hovertemplate="%{y:.4g}")
        for j, (h, z) in enumerate(F.items()):
            if m.any():
                w = np.where(m, z, np.nan)
                f.add_scatter(x=x_, y=w, mode="markers", marker=dict(size=9, color=CAT[j], symbol="diamond", line=dict(color="white", width=1)), name=dt.HOW[h], hovertemplate="%{y:.4g}")
        R.fig(pl.finish(f, 420, True), f"{v}: observed and filled values")
        if m.any():
            i = np.flatnonzero(m & np.isfinite(next(iter(F.values()))))
            if len(i):
                R.table(pd.DataFrame({"Period": [p.tlab(full._t.iloc[k]) for k in i]} | {dt.HOW[h]: z[i] for h, z in F.items()}), "Filled values")
    with t[2]:
        g = E.groupby(["k", "h"]).agg(m=("m", "mean"), a=("a", "mean")).reset_index()
        g["m"] = np.sqrt(g.m)
        R.table(pd.DataFrame({"Pattern": g.k, "Method": g.h.map(dt.HOW), "Root mean squared error": g.m, "Mean absolute error": g.a}).sort_values(["Pattern", "Root mean squared error"]), "Error when known values are hidden", "Average of 12 rounds. The method at the top of each pattern recovers the hidden values best.")
        k = sorted(set(g.k))
        R.fig(pl.bars([dt.HOW[h] for h in F], [[float(g[(g.k == a) & (g.h == h)].m.iloc[0]) for h in F] for a in k], "Root mean squared error", names=k), "Error by method")
    R.export()


# ================================================================ outliers
def page_outliers():
    header("Outliers and level shifts", "ads_click", "Which periods do not follow the pattern of the series, whether the effect is lasting, and the series without them.",
           "Chen and Liu (1993), Tsay (1988), Rosner (1983), Hampel (1974)", "tsoutliers (R), upoint")
    p = panel()
    o = Opt("outlier", p)
    with st.container(border=True, key="opt_outlier"):
        v = series_opts(o, p, 1, dets=(), lags=False, mx=6)
        c = st.columns([2.4, 1, 1.2])
        o.multi(c[0], "kinds", "Types in the model-based search", list(desc.KIND), ["AO", "LS", "TC"], names=desc.KIND)
        o.num(c[1], "c", "Critical value", 3.5, 2.5, 6., step=.1, help="3 finds more, 4 finds fewer. 3.5 suits 100 to 300 periods.")
        o.sel(c[2], "d", "The autoregression is for", {1: "First differences", 0: "The level"})
        with advanced():
            c = st.columns(3)
            o.int(c[0], "k", "Half-width of the running median", 5, 2, 60)
            o.num(c[1], "h", "Threshold of the Hampel filter", 3., 2., 8., step=.5)
            o.int(c[2], "per", "Periods in a year or cycle", p.per, 1, 366)

    def go_(cb):
        x, O = o.val, []
        L = series_data(p, v, x["how"], 25)
        for i, (s, y, t) in enumerate(L):
            q, clean = desc.chenliu(y, x["d"], None, x["c"], tuple(x["kinds"]) or ("AO",))
            tr, se, re = desc.stl_parts(y, x["per"])
            z, hb, m = desc.hampel(y, x["k"], x["h"])
            O.append(dict(s=s, y=y, t=t, q=q, clean=clean, z=z, hampel=np.flatnonzero(hb), med=m, stl=np.flatnonzero(desc.tukey(re, 3.)[0]), re=re, box=np.flatnonzero(desc.tukey(np.diff(y))[0]) + 1, gesd=[a + 1 for a in desc.gesd(np.diff(y))[0]]))
            cb((i + 1) / len(L))
        return O
    r = run(o, go_, "Search for outliers")
    if not r:
        return
    R = report(o, r, "Outliers and level shifts")
    R.cards({a["s"]: f"{len(a['q'])} outliers" for a in r["out"]})
    t = st.tabs(["Model-based search", "Adjusted series", "Other rules", "Agreement"])
    with t[0]:
        w = [(a["s"], p.tlab(a["t"][b]), desc.KIND[k], e, z) for a in r["out"] for b, k, e, z in a["q"]]
        if w:
            R.table(pd.DataFrame(w, columns=["Series", "Period", "Type", "Effect", "t"]), "Outliers found by iterative detection", "Chen and Liu (1993), with the autoregression re-estimated after each find. The effect is in the units of the series.")
        else:
            R.note("No outlier passes the critical value.")
        for a in r["out"]:
            f = go.Figure()
            f.add_scatter(x=p.time(a["t"]), y=a["y"], mode="lines", line=dict(color=pl.INK, width=1.6), name="Series", hovertemplate="%{y:.4g}")
            for j, k in enumerate(desc.KIND):
                b = [u[0] for u in a["q"] if u[1] == k]
                if b:
                    f.add_scatter(x=p.time(a["t"][b]), y=a["y"][b], mode="markers", marker=dict(size=12, color=CAT[(1, 0, 2, 4)[j]], symbol=("circle", "square", "diamond", "triangle-up")[j], line=dict(color="white", width=1.5)), name=desc.KIND[k].split(":")[0], hovertemplate="%{y:.4g}")
            R.fig(pl.finish(f, 360, True), f"{a['s']}: outliers by type")
    with t[1]:
        for a in r["out"]:
            f = go.Figure()
            f.add_scatter(x=p.time(a["t"]), y=a["y"], mode="lines", line=dict(color="#b5a88c", width=1.8), name="Series", hovertemplate="%{y:.4g}")
            f.add_scatter(x=p.time(a["t"]), y=a["clean"], mode="lines", line=dict(color=pl.main()[0], width=2), name="Without the outliers", hovertemplate="%{y:.4g}")
            R.fig(pl.finish(f, 340, True), f"{a['s']}: original and adjusted", data=pd.DataFrame({"Period": [p.tlab(i) for i in a["t"]], "Series": a["y"], "Adjusted": a["clean"]}))
    with t[2]:
        w = []
        for a in r["out"]:
            for n, i in (("Hampel filter on the level", a["hampel"]), ("Remainder after trend and season, 3 × IQR", a["stl"]), ("Box plot of the changes, 1.5 × IQR", a["box"]), ("Generalised ESD of the changes (Rosner)", a["gesd"])):
                w.append((a["s"], n, len(i), ", ".join(p.tlab(a["t"][k]) for k in sorted(i)[:12]) + (" …" if len(i) > 12 else "")))
        R.table(pd.DataFrame(w, columns=["Series", "Rule", "Periods", "Dates"]), "Rules that need no model")
        R.fig(pl.panels([p.time(a["t"]) for a in r["out"]], [a["z"] for a in r["out"]], [a["s"] for a in r["out"]], "Robust distance"), "Distance from the running median", f"Above {r['val']['h']:g}: flagged by the Hampel filter.")
    with t[3]:
        w = {}
        for a in r["out"]:
            for n, i in (("Model", [u[0] for u in a["q"]]), ("Hampel", a["hampel"]), ("Remainder", a["stl"]), ("Box plot", a["box"]), ("ESD", a["gesd"])):
                for k in i:
                    w.setdefault((a["s"], int(k), p.tlab(a["t"][k])), set()).add(n)
        if w:
            C = ("Model", "Hampel", "Remainder", "Box plot", "ESD")
            d = sorted(((s, b, *("✓" if c in n else "" for c in C), len(n)) for (s, k, b), n in w.items()), key=lambda z: -z[-1])
            R.table(pd.DataFrame(d, columns=["Series", "Period", *C, "Rules"]), "Periods by the number of rules that flag them")
    R.export()


# ================================================================ turning points
def page_turning():
    header("Turning and inflection points", "timeline", "Peaks, troughs and the phases between them; points where growth starts to speed up or slow down; and dates at which the mean or the trend changes.",
           "Bry and Boschan (1971), Harding and Pagan (2002), Kendall (1976), Pettitt (1979), Hamed and Rao (1998)", "pastecs::turnpoints (R), BCDating (R)")
    p = panel()
    o = Opt("turning", p)
    a, b, c0 = desc.BB.get(p.per, (5, 5, 15))
    with st.container(border=True, key="opt_turning"):
        v = series_opts(o, p, 1, dets=(), lags=False, mx=6)
        c = st.columns(4)
        o.int(c[0], "win", "Window on each side", a, 1, 200)
        o.int(c[1], "phase", "Shortest phase", b, 1, 400)
        o.int(c[2], "cycle", "Shortest cycle", c0, 2, 800)
        o.int(c[3], "sw", "Smoothing window for inflections (0: automatic)", 0, 0, 501)

    def go_(cb):
        x, O = o.val, []
        L = series_data(p, v, x["how"], 20)
        for i, (s, y, t) in enumerate(L):
            O.append((s, y, t, desc.bry(y, p.per, x["win"], x["phase"], x["cycle"]), desc.turnpoints(y), desc.inflections(y, x["sw"] or None), desc.changepoints(y), desc.mannkendall(y)))
            cb((i + 1) / len(L))
        return O
    r = run(o, go_, "Find the points")
    if not r:
        return
    R, O = report(o, r, "Turning and inflection points"), r["out"]
    L_, B_, L2 = pl.main()
    t = st.tabs(["Peaks and troughs", "Phases", "Inflection points", "Kendall turning points", "Change points and trend"])
    with t[0]:
        for s, y, c, P_, *_ in O:
            f = go.Figure()
            x = p.time(c)
            for (i, k), (j, _) in zip(P_[:-1], P_[1:]):
                if k > 0:
                    f.add_vrect(x0=x[i], x1=x[j], fillcolor="rgba(120,110,95,.16)", line_width=0, layer="below")
            f.add_scatter(x=x, y=y, mode="lines", line=dict(color=pl.INK, width=1.8), name=s, hovertemplate="%{y:.4g}")
            for k, n, col, sy in ((1, "Peak", CAT[7], "triangle-down"), (-1, "Trough", CAT[0], "triangle-up")):
                i = [a for a, b in P_ if b == k]
                f.add_scatter(x=x[i], y=y[i], mode="markers", marker=dict(size=13, color=col, symbol=sy, line=dict(color="white", width=1.3)), name=n, hovertemplate="%{y:.4g}")
            R.fig(pl.finish(f, 380, True), f"{s}: peaks and troughs", "Shaded: from peak to trough.")
        w = [(s, "Peak" if k > 0 else "Trough", p.tlab(c[i]), y[i]) for s, y, c, P_, *_ in O for i, k in P_]
        if w:
            R.table(pd.DataFrame(w, columns=["Series", "Type", "Period", "Value"]), "Dated turning points", "Bry-Boschan rules in the quarterly and monthly version of Harding and Pagan.")
    with t[1]:
        w = [(s, k, p.tlab(c[a]), p.tlab(c[b]), d, m, cu, ex) for s, y, c, P_, *_ in O for a, b, k, d, m, cu, ex in desc.phases(y, P_)]
        if w:
            d = pd.DataFrame(w, columns=["Series", "Phase", "From", "To", "Duration", "Amplitude", "Cumulated", "Excess"])
            g = d.groupby(["Series", "Phase"])[["Duration", "Amplitude", "Cumulated", "Excess"]].mean().reset_index()
            g.insert(2, "Number", d.groupby(["Series", "Phase"]).size().to_numpy())
            R.table(g, "Average phase", "Excess: how far the path runs from the straight line between the two turning points, per period.", 3)
            R.table(d, "Every phase", digits=3)
            f = go.Figure()
            for k, col in (("Expansion", CAT[2]), ("Contraction", CAT[7])):
                a = d[d.Phase == k]
                f.add_scatter(x=a.Duration, y=a.Amplitude, mode="markers", marker=dict(size=11, color=col, line=dict(color="white", width=1)), name=k, text=a.Series + ", " + a.From, hovertemplate="%{text}<br>%{x} periods, %{y:.3g}<extra></extra>")
            f.update_xaxes(title_text="Duration, periods")
            f.update_yaxes(title_text="Amplitude")
            R.fig(pl.finish(f, 360, True, False), "Duration and amplitude of the phases")
        else:
            st.info("Fewer than two turning points were found. Shorten the smallest phase or cycle.")
    with t[2]:
        w = []
        for s, y, c, _, _, (sm, d1, d2, I), *_ in O:
            f = pl.make_subplots(2, 1, shared_xaxes=True, vertical_spacing=.07, row_heights=[.62, .38])
            x = p.time(c)
            f.add_scatter(x=x, y=y, mode="lines", line=dict(color="#b5a88c", width=1.4), name="Series", hovertemplate="%{y:.4g}", row=1, col=1)
            f.add_scatter(x=x, y=sm, mode="lines", line=dict(color=L_, width=2.4), name="Smoothed", hovertemplate="%{y:.4g}", row=1, col=1)
            i = [a[0] for a in I]
            f.add_scatter(x=x[i], y=sm[i], mode="markers", marker=dict(size=11, color=L2, symbol="diamond", line=dict(color="white", width=1.3)), name="Inflection point", hovertemplate="%{y:.4g}", row=1, col=1)
            f.add_scatter(x=x, y=d1, mode="lines", line=dict(color=L_, width=1.8), name="Slope", showlegend=False, hovertemplate="slope %{y:.3g}<extra></extra>", row=2, col=1)
            f.add_hline(y=0, line=dict(color="#8a7a5c", width=1), row=2, col=1)
            f.update_yaxes(title_text="Slope", row=2, col=1)
            R.fig(pl.finish(f, 470, True), f"{s}: inflection points", "The slope is highest or lowest at an inflection point.")
            w += [(s, p.tlab(c[a]), b, z) for a, b, z in I]
        if w:
            R.table(pd.DataFrame(w, columns=["Series", "Period", "Growth", "Slope there"]), "Inflection points", "From a local cubic smoother. They depend on the smoothing window, so try more than one.")
    with t[3]:
        R.table(pd.DataFrame([(s, q["n"], q["k"], q["expected"], q["z"], pval(q["p"]), "Not random" if q["p"] < .05 else "Random") for s, _, _, _, q, *_ in O], columns=["Series", "Points", "Turning points", "Expected if random", "z", "p-value", "At 5%"]), "Test of randomness by turning points", "Fewer than expected: the series is smoother than independent draws.", 3)
        for s, y, c, _, q, *_ in O:
            j = np.flatnonzero(q["prob"] < .05)
            j = j[np.argsort(q["prob"][j])][:25]
            f = go.Figure()
            f.add_scatter(x=p.time(c), y=y, mode="lines", line=dict(color=pl.INK, width=1.6), name=s, hovertemplate="%{y:.4g}")
            for k, n, col, sy in ((True, "Peak", CAT[7], "triangle-down"), (False, "Pit", CAT[0], "triangle-up")):
                i = q["pos"][[a for a in j if q["peak"][a] == k]].astype(int)
                f.add_scatter(x=p.time(c[i]), y=y[i], mode="markers", marker=dict(size=11, color=col, symbol=sy, line=dict(color="white", width=1)), name=n, hovertemplate="%{y:.4g}")
            R.fig(pl.finish(f, 340, True), f"{s}: turning points that chance would rarely produce", "Probability below 5%, the 25 most informative at most.")
    with t[4]:
        R.table(pd.DataFrame([(s, n, a, pval(b), p.tlab(c[min(k, len(c) - 1)])) for s, _, c, _, _, _, q, _ in O for n, a, b, k in q], columns=["Series", "Test", "Statistic", "p-value", "New mean from"]), "Is there one change in the mean?", "The first three assume independent observations and reject too often when the series is persistent. The CUSUM test corrects for serial correlation.")
        R.table(pd.DataFrame([(s, q["tau"], q["slope"], q["z"], pval(q["p"]), q["zc"], pval(q["pc"])) for s, *_, q in O], columns=["Series", "Kendall τ", "Sen slope per period", "z", "p-value", "z, corrected", "p-value, corrected"]), "Mann-Kendall trend test", "The correction of Hamed and Rao allows for serial correlation.")
        R.fig(level_fig(p, [(s, y, c, np.r_[np.full(k, y[:k].mean()), np.full(len(y) - k, y[k:].mean())], [c[min(k, len(c) - 1)]]) for s, y, c, *_, q, _ in O for k in [q[0][3]]]), "Pettitt change point")
    R.export()


# ================================================================ trend and cycle
FI = {"hp": "Hodrick-Prescott", "ham": "Hamilton (2018)", "bk": "Baxter-King", "cf": "Christiano-Fitzgerald", "bn": "Beveridge-Nelson", "stl": "Loess (STL)"}


def page_cycle():
    header("Trend and cycle", "airwave", "Six ways to split a series into trend and cycle, side by side, because the cycle often depends on the filter.",
           "Hodrick and Prescott (1997), Baxter and King (1999), Christiano and Fitzgerald (2003), Hamilton (2018), Beveridge and Nelson (1981)", "tsfilter, hamiltonfilter")
    p = panel()
    o = Opt("cycle", p)
    s0 = p.per
    with st.container(border=True, key="opt_cycle"):
        v = series_opts(o, p, 1, dets=(), lags=False, mx=6)
        o.multi(st, "f", "Filters", list(FI), ["hp", "ham", "bk", "cf", "bn"], names=FI)
        with advanced():
            c = st.columns(5)
            o.num(c[0], "lam", "λ of Hodrick-Prescott", {12: 129600., 4: 1600., 1: 6.25}.get(s0, 1600.), .1, 1e9, fmt="%g")
            o.int(c[1], "lo", "Shortest cycle", {12: 18, 4: 6}.get(s0, 2), 2, 500)
            o.int(c[2], "hi", "Longest cycle", {12: 96, 4: 32}.get(s0, 8), 3, 2000)
            o.int(c[3], "h", "Horizon of Hamilton", {12: 24, 4: 8}.get(s0, 2), 1, 500)
            o.int(c[4], "p", "Lags: Hamilton, Beveridge-Nelson", {12: 12, 4: 4}.get(s0, 1), 1, 24)

    def go_(cb):
        x = o.val
        if not x["f"]:
            raise ModelError("Choose at least one filter.")
        if x["hi"] <= x["lo"]:
            raise ModelError("The longest cycle must be longer than the shortest.")
        O = []
        for s, y, t in series_data(p, v, x["how"], 30):
            K = min({12: 36, 4: 12}.get(s0, 3), (len(y) - 5) // 2)
            G = {"hp": lambda: desc.hp(y, x["lam"]), "ham": lambda: desc.hamilton(y, x["h"], x["p"]), "bk": lambda: desc.bk(y, x["lo"], x["hi"], K), "cf": lambda: desc.cf(y, x["lo"], x["hi"]), "bn": lambda: desc.bn(y, x["p"]), "stl": lambda: (lambda a: (a[0], a[2]))(desc.stl_parts(y, s0))}
            O.append((s, y, t, {k: G[k]() for k in x["f"]}))
        return O
    r = run(o, go_, "Split the series")
    if not r:
        return
    R, O = report(o, r, "Trend and cycle"), r["out"]
    t = st.tabs(["Cycles", "Trends", "Comparison"])
    for s, y, c, G in O:
        with t[0]:
            f = pl.panels(p.time(c), [g[1] for g in G.values()], [FI[k] for k in G], "Cycle", nc=2, h=200)
            R.fig(f, f"{s}: cycles", data=pd.DataFrame({"Period": [p.tlab(i) for i in c]} | {FI[k]: g[1] for k, g in G.items()}))
        with t[1]:
            f = go.Figure()
            f.add_scatter(x=p.time(c), y=y, mode="lines", line=dict(color="#b5a88c", width=1.6), name="Series", hovertemplate="%{y:.4g}")
            for j, (k, g) in enumerate(G.items()):
                f.add_scatter(x=p.time(c), y=g[0], mode="lines", line=dict(color=CAT[j], width=1.9), name=FI[k], hovertemplate="%{y:.4g}")
            R.fig(pl.finish(f, 420, True), f"{s}: trends", data=pd.DataFrame({"Period": [p.tlab(i) for i in c]} | {FI[k]: g[0] for k, g in G.items()}))
        with t[2]:
            d = pd.DataFrame({FI[k]: g[1] for k, g in G.items()}).dropna()
            R.table(pd.DataFrame([(n, d[n].std(), d[n].autocorr(1), d[n].min(), d[n].max()) for n in d], columns=["Filter", "S.D.", "First autocorrelation", "Lowest", "Highest"]), f"{s}: properties of the cycles", f"Over the {len(d)} periods in which every filter gives a value.")
            if d.shape[1] > 1:
                R.fig(pl.heat(d.corr().to_numpy(), list(d), list(d), "Correlation", -1, 1), f"{s}: agreement between the cycles")
    R.export()


# ================================================================ levels or logs, linearity
def page_form():
    header("Levels or logarithms? Linear or not?", "function", "Which form of the series suits the unit-root model, and whether a linear model can describe its dynamics.",
           "Kobayashi and McAleer (1999), Tsay (1986), Keenan (1985), Teräsvirta, Lin and Granger (1993), Harvey, Leybourne and Xiao (2008), Brock et al. (1996)", "kmtest, bdstest")
    p = panel()
    o = Opt("form", p)
    with st.container(border=True, key="opt_form"):
        v = series_opts(o, p, 3, dets=(), lags=False)
        c = st.columns(3)
        o.int(c[0], "p", "Autoregressive order (0: Akaike)", 0, 0, 12)
        o.int(c[1], "m", "Lags in the portmanteau tests", 12, 1, 60)
        o.int(c[2], "dim", "Largest dimension in the BDS test", 4, 2, 8)
    st.caption("The first tab uses the series in levels whatever the transformation. The others use the first differences of the transformed series.")

    def go_(cb):
        x, O = o.val, []
        A, B = series_data(p, v, "lev", 40), series_data(p, v, x["how"], 40)
        for i, ((s, y, t), (s2, z, t2)) in enumerate(zip(A, B)):
            w = np.diff(z)
            q = x["p"] or max(1, arlag(w))
            km = um.t_km(y, q) if (y > 0).all() else None
            T, e = desc.linearity(w, q)
            O.append(dict(s=s, s2=s2, y=y, t=t, z=z, km=km, lin=T + [desc.harveyleybourne(z, q)], dep=desc.depend(e, x["m"]), bds=desc.bds(e, x["dim"]), e=e, q=q, t2=t2[len(t2) - len(e):]))
            cb((i + 1) / len(A))
        return O
    r = run(o, go_, "Run the tests")
    if not r:
        return
    R, O = report(o, r, "Functional form and linearity"), r["out"]
    t = st.tabs(["Levels or logarithms", "Linearity", "What the linear model leaves", "BDS"])
    with t[0]:
        w = [a for a in O if a["km"]]
        if w:
            R.table(pd.DataFrame([(a["s"], a["km"][1]["drift"], a["km"][1]["nodrift"], "drift" if abs(np.diff(a["y"]).mean() / (np.diff(a["y"]).std() / np.sqrt(len(a["y"])))) > 1.96 else "no drift") for a in w], columns=["Series", "V tests, with drift", "U tests, no drift", "The data suggest"]), "Which form do the tests support?", "Levels: the unit root in levels is not rejected and the one in logarithms is. Neither: both are rejected, so think of breaks or changing variance.")
            show_tests(R, [(a["s"], q, a["t"]) for a in w for q in a["km"][0]], "Kobayashi-McAleer tests", src=False)
            f = pl.make_subplots(len(w), 2, subplot_titles=[b for a in w for b in (a["s"], f"ln({a['s']})")], vertical_spacing=.5 / max(len(w), 3))
            for i, a in enumerate(w):
                for j, z in enumerate((a["y"], np.log(a["y"]))):
                    d = np.abs(np.diff(z) - np.diff(z).mean())
                    f.add_scatter(x=z[:-1], y=d, mode="markers", marker=dict(size=5, color=pl.main()[0], opacity=.65), showlegend=False, hovertemplate="%{x:.3g}, %{y:.3g}<extra></extra>", row=i + 1, col=j + 1)
                    b = np.polyfit(z[:-1], d, 1)
                    g = np.array([z.min(), z.max()])
                    f.add_scatter(x=g, y=np.polyval(b, g), mode="lines", line=dict(color=pl.main()[2], width=2), showlegend=False, hoverinfo="skip", row=i + 1, col=j + 1)
            f.update_yaxes(title_text="Size of the change", col=1)
            R.fig(pl.finish(f, 90 + 240 * len(w), False, False), "Does the size of the changes grow with the level?", "The right form has a flat line: changes of the same size at every level.")
        k = [a["s"] for a in O if not a["km"]]
        if k:
            R.note("Not positive in every period, so logarithms are not possible: " + ", ".join(k) + ".")
    with t[1]:
        show_tests(R, [(a["s2"], q, a["t"]) for a in O for q in a["lin"]], "Linearity tests", "The first tests use the first differences; the Harvey-Leybourne-Xiao test uses the level and does not need the order of integration.", {"AR order": lambda q, c: next(str(a["q"]) for a in O if a["t"] is c)}, False)
        ratio(R, [(a["s2"], q, a["t"]) for a in O for q in a["lin"]])
    with t[2]:
        show_tests(R, [(a["s2"], q, a["t"]) for a in O for q in a["dep"]], "Residuals of the linear autoregression", src=False)
        R.fig(level_fig(p, [(a["s2"], a["e"], a["t2"], None, None) for a in O], ytitle="Residual"), "Residuals of the linear autoregression")
    with t[3]:
        R.table(pd.DataFrame([(a["s2"], e, m, z, pval(q)) for a in O for e, m, z, q in a["bds"]], columns=["Series", "Distance, standard deviations", "Dimension", "z", "p-value"]), "BDS test on the residuals", "Null hypothesis: independent and identically distributed residuals. A rejection can come from nonlinearity, ARCH effects or breaks.", 3)
        e = sorted({b[0] for a in O for b in a["bds"]})
        m = sorted({b[1] for a in O for b in a["bds"]})
        for a in O:
            R.fig(pl.heat([[next(b[2] for b in a["bds"] if b[0] == u and b[1] == w) for u in e] for w in m], [f"{u:g} σ" for u in e], [f"m = {w}" for w in m], "z"), f"{a['s2']}: BDS statistics")
    R.export()


def arlag(w):
    return int(ur.arfit(w - w.mean(), min(8, len(w) // 8), 2)["p"])
