"""Bubbles and explosive roots: recursive tests, other tests, dates and speed, monitoring, several series."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from engine import bubble as E
from engine.base import ModelError
from ui import plots as pl
from ui.colors import CAT
from ui.kit import Opt, advanced, header, panel, report, run
from ui.report import cell, pval
from .common import SHORT, TR, draws_fig, ratio, series_data, series_opts, show_tests, transform
from .roots2 import HOWB

LV = {95: "95%", 90: "90%", 99: "99%"}
LONG = "These tests look at every window, which takes too long beyond {:,} periods. Restrict the periods on the data page, or use a lower frequency."
UP = lambda e: "Upward" if e["up"] else "Downward"
OPEN = lambda p, c, e: p.tlab(c[e["b"]]) + (" (still open)" if e["open"] else "")


def data(o, p, v, mx=2500, mn=30):
    L = series_data(p, v, o.val["how"], mn)
    if max(len(a[1]) for a in L) > mx:
        raise ModelError(LONG.format(mx))
    return L


def sim(o, c, B=499):
    o.int(c[0], "B", "Replications", B, 99, 9999, step=100)
    o.int(c[1], "seed", "Random seed", 1, 0, 10 ** 6)


def shade(f, x, E_, rows, color=None):
    for e in E_:
        for r in rows:
            f.add_vrect(x0=x[e["a"]], x1=x[e["b"]], fillcolor=color or pl.main()[1], line_width=0, layer="below", row=r, col=1)


def seq_fig(p, s, y, c, k, cv, eps, name="Statistic", lim="Critical value", extra=None, top=None):
    """The series above, the statistic and its limit below, episodes shaded."""
    L, _, L2 = pl.main()
    f = pl.make_subplots(2, 1, shared_xaxes=True, vertical_spacing=.08, row_heights=[.5, .5])
    x = p.time(c)
    f.add_scatter(x=x, y=y, mode="lines", line=dict(color=pl.INK, width=1.8), name=top or s, row=1, col=1, hovertemplate="%{y:.4g}")
    f.add_scatter(x=x, y=k, mode="lines", line=dict(color=L, width=2), name=name, row=2, col=1, hovertemplate="%{y:.3f}")
    f.add_scatter(x=x, y=cv, mode="lines", line=dict(color=L2, width=1.8, dash="dash"), name=lim, row=2, col=1, hovertemplate="%{y:.3f}")
    if extra is not None:
        f.add_scatter(x=x, y=extra[1], mode="lines", line=dict(color=CAT[2], width=1.8, dash="dot"), name=extra[0], row=2, col=1, hovertemplate="%{y:.3f}")
    shade(f, x, eps, (1, 2))
    f.update_yaxes(title_text="Statistic", row=2, col=1)
    return pl.finish(f, 520, True)


def seg(e):
    """An episode of growth, or of a fall, for the figure of the phases."""
    return (e["a"], e["b"], None) if e["up"] else (None, e["a"], e["b"])


def line_fig(p, s, y, c, rows):
    """The series and, under it, one bar for each episode of each method. rows: (method, [(first, end of growth, end of the fall or None)])."""
    f = pl.make_subplots(2, 1, shared_xaxes=True, vertical_spacing=.05, row_heights=[.52, .48] if len(rows) > 4 else [.62, .38])
    x = p.time(c)
    L, _, L2 = pl.main()
    f.add_scatter(x=x, y=y, mode="lines", line=dict(color=pl.INK, width=1.8), name=s, row=1, col=1, hovertemplate="%{y:.4g}")
    seen = set()
    for n, S in rows:
        f.add_scatter(x=[x[0], x[-1]], y=[n, n], mode="lines", line=dict(color=pl.GRID, width=1), showlegend=False, hoverinfo="skip", row=2, col=1)
        for a, b, e in S:
            for u, w, l_, k in ((a, b, "Growth", L), (b, e, "Fall", L2)):
                if w is None or u is None:
                    continue
                f.add_scatter(x=[x[u], x[w]], y=[n, n], mode="lines+markers", line=dict(color=k, width=11), marker=dict(size=7, color=k), name=l_, legendgroup=l_, showlegend=l_ not in seen, hovertemplate=f"{l_}: {p.tlab(c[u])} to {p.tlab(c[w])}<extra>{n}</extra>", row=2, col=1)
                seen.add(l_)
    f.update_yaxes(type="category", categoryorder="array", categoryarray=[n for n, _ in rows][::-1], range=[-.6, len(rows) - .4], showgrid=False, row=2, col=1)
    return pl.finish(f, 330 + 34 * max(len(rows), 3), True, False)


def root_rows(p, c, y, S, kind, level, const):
    """Explosive root, interval and time to double, for (label, first, last period)."""
    o = []
    for n, a, b in S:
        r = E.root(y[a:b + 1], level, kind, const)
        if r is None:
            o.append(n + (f"{p.tlab(c[a])} to {p.tlab(c[b])}",) + ("too short",) + ("",) * 5)
            continue
        dt = lambda v: "–" if not np.isfinite(v) else cell(v, 1)
        o.append(n + (f"{p.tlab(c[a])} to {p.tlab(c[b])}", cell(r["rho"], 4), cell(r["se"], 4), f"[{cell(r['lo'], 4)}, {cell(r['hi'], 4)}]", cell(100 * (r["rho"] - 1), 2), dt(r["dt"]), f"[{dt(r['dlo'])}, {dt(r['dhi'])}]"))
    return o


ROOT = ["Growth", "Root", "Std. error", "Interval", "Growth per period, %", "Periods to double", "Interval of these periods"]
DRIFT = " {} assume that the changes have a mean of zero: a steady trend makes them reject too. For such a series, rely on the ordinary statistic, which has a constant."
ROOTN = "Autoregression of the level on its lag within the growth phase{}. A dash: the root is not above one, so the series does not double."


# ================================================================ recursive tests
CR = {"wild": "Wild bootstrap", "ar": "Bootstrap with an autoregression", "mc": "Simulated random walks"}


def page_bubble():
    header("Explosive episodes", "bubble_chart", "Is there a bubble, and when did it start and end? Right-tailed unit-root tests over all windows, with dates for each episode. Six statistics: the ordinary one and five that a changing variance cannot mislead.",
           "Phillips, Wu and Yu (2011), Phillips, Shi and Yu (2015), Harvey, Leybourne, Sollis and Taylor (2016), Harvey, Leybourne and Zu (2019, 2020), Phillips and Shi (2020), Kurozumi, Skrobotov and Tsarev (2023)", "radf")
    p = panel()
    o = Opt("urbub", p)
    with st.container(border=True, key="opt_urbub"):
        v = series_opts(o, p, 1, dets=(), lags=False, mx=6)
        c = st.columns([3.4, 1.7, 1.2])
        o.multi(c[0], "kinds", "Statistics", list(E.FULL), ["psy", "wls"], names=E.FULL, help="The ordinary statistic needs bootstrap critical values when the variance changes. The others adjust the statistic itself.")
        o.sel(c[1], "crit", "Critical values, ordinary statistic", CR, help="Wild bootstrap: each change keeps its own date, so the pattern of the variance stays. With an autoregression: Phillips and Shi (2020), also for serially correlated changes. Weighted least squares always uses the wild bootstrap; the other four have critical values that do not depend on the variance.")
        o.sel(c[2], "level", "Level of the dates", LV)
        c = st.columns(5)
        o.int(c[0], "p", "Lags", 0, 0, 12, help="For the ordinary statistic. Phillips, Shi and Yu advise zero or one: more lags distort the test.")
        o.int(c[1], "r0", "Smallest window (0: rule)", 0, 0, 500, help="Rule: T (0.01 + 1.8/√T).")
        o.int(c[2], "mind", "Shortest episode (0: ln T)", 0, 0, 60)
        sim(o, c[3:])
        with advanced():
            c = st.columns([1.5, 1, 1.4, 1.5])
            o.sel(c[0], "mult", "Draws of the wild bootstrap", E.MULT, help="The skewed draws of Hafner suit returns with a long tail on one side.")
            o.int(c[1], "q", "Lags of the autoregression", 1, 0, 12, off=o.val["crit"] != "ar")
            o.sel(c[2], "qic", "They are", {"fixed": "Fixed", "bic": "Chosen by BIC, up to this number", "aic": "Chosen by AIC, up to this number"}, off=o.val["crit"] != "ar")
            o.num(c[3], "h", "Bandwidth of the variance (0: automatic)", 0., 0., 1., step=.01, fmt="%.3f", help="Share of the sample. Automatic: by cross-validation, or the rule of each article.")
            c = st.columns([1.5, 1.5, 2])
            o.tog(c[0], "union", "Union of rejections", True, help="Harvey, Leybourne and Zu (2019): the larger of the ordinary and the weighted statistic, with one bootstrap for both. It keeps most of the power of the better of the two.")
            o.tog(c[1], "gate", "Dates only when the test rejects", True, help="Without it, the crossings of the limit are listed even when the test for the whole sample does not reject.")

    def go_(cb):
        x = o.val
        if not x["kinds"]:
            raise ModelError("Choose at least one statistic.")
        L = data(o, p, v, 2500, 25)
        return [(s, y, t, E.family(y, x["kinds"], x["crit"], x["p"], x["r0"] or None, x["B"], x["seed"], x["level"], x["mind"] or None, x["gate"], x["mult"], x["q"], x["qic"], x["h"] or None, x["union"], lambda u, i=i: cb((i + u) / len(L)))) for i, (s, y, t) in enumerate(L)]
    r = run(o, go_, "Run the tests", HOWB)
    if not r:
        return
    x, R = r["val"], report(o, r, "Tests for explosive episodes")
    N = lambda q: sum(bool(z["ok"][1]) for z in q["kinds"].values())
    R.cards({s: f"GSADF rejects for {N(q)} of {len(q['kinds'])}" for s, _, _, q in r["out"]})
    t = st.tabs(["Tests", "Dates", "Comparison", "Recursive statistics", "One start (SADF)", "Distributions", "Variance"])
    rows = [(s, a, c) for s, _, c, q in r["out"] for k in q["kinds"].values() for a in k["tests"]] + [(s, a, c) for s, _, c, q in r["out"] for a in q["union"]]
    with t[0]:
        show_tests(R, rows, "Right-tailed tests", "Null hypothesis: a random walk. Rejection of SADF or GSADF: at least one explosive episode. GSADF handles several episodes; the ADF test looks at the whole sample only." + (DRIFT.format("The statistics other than the ordinary one") if set(x["kinds"]) - {"psy"} else ""))
        ratio(R, rows)
        if x["crit"] == "ar":
            R.note("Lags of the autoregression in the bootstrap: " + ", ".join(f"{s} {q['q']}" for s, _, _, q in r["out"]) + ".")
    with t[1]:
        w, z = [], []
        for s, y, c, q in r["out"]:
            for n, k in q["kinds"].items():
                for a, b in (("GSADF", "dates"), ("SADF", "dates_s")):
                    for e in k[b]:
                        g = y[e["peak"]] / y[max(e["a"] - 1, 0)] - 1 if y[max(e["a"] - 1, 0)] > 0 and y[e["peak"]] > 0 else np.nan
                        w.append((s, E.NM[n], a, p.tlab(c[e["a"]]), p.tlab(c[e["k"]]), OPEN(p, c, e), e["b"] - e["a"] + 1, e["stat"], UP(e), 100 * g))
                        if a == "GSADF" and e["peak"] - e["a"] > 4:
                            z.append(((s, E.NM[n]), max(e["a"] - 1, 0), e["peak"]))
        if w:
            R.table(pd.DataFrame(w, columns=["Series", "Statistic", "Sequence", "Start", "Largest statistic at", "Last period", "Periods", "Largest statistic", "Direction", "Change to the highest value, %"]), "Dated episodes",
                    f"Periods in which the statistic is at or above its {x['level']}% critical value, for at least the chosen length. A downward episode is a fast fall, for example in a crisis.")
        else:
            R.note("No episode: the tests do not reject, or no crossing of the limit is long enough.")
        zz = [a for s, y, c, _ in r["out"] for a in root_rows(p, c, y, [i for i in z if i[0][0] == s], "normal", x["level"], False)]
        if zz:
            R.table(pd.DataFrame(zz, columns=["Series", "Statistic"] + ROOT), "How fast it grew", ROOTN.format(", without a constant") + " From the last period before the episode to its highest value. The page on dates has more choices.")
    with t[2]:
        for s, y, c, q in r["out"]:
            R.fig(line_fig(p, s, y, c, [(E.NM[n] + (", SADF" if b == "dates_s" else ""), [seg(e) for e in k[b]]) for b in ("dates", "dates_s") for n, k in q["kinds"].items()]), f"{s}: episodes by statistic", "Bars: periods above the limit. An episode that all the statistics date is unlikely to come from a change of the variance alone.")
    for j, (k, c0, e0, n0) in enumerate((("bsadf", "cg", "dates", ""), ("badf", "cf", "dates_s", " (SADF)"))):
        with t[3 + j]:
            for s, y, c, q in r["out"]:
                for n, z in q["kinds"].items():
                    R.fig(seq_fig(p, s, y, c, z[k], z[c0], z[e0], lim=f"{x['level']}% critical value"), f"{s}, {E.NM[n].lower() if n != 'psy' else E.NM[n]}: explosive episodes{n0}", "Shaded: dated episodes.",
                          pd.DataFrame({"Period": [p.tlab(a) for a in c], s: y, "Statistic": z[k], "Critical value": z[c0]} | ({"Best window starts": [p.tlab(c[int(a)]) if np.isfinite(b) else "" for a, b in zip(z["start"], z[k])]} if j == 0 else {})))
    with t[5]:
        I = [(f"{s}: {a['name']}", a["extra"]["draws"], a["stat"], a["cv"][1]) for s, a, _ in rows if not a["name"].startswith("Right")]
        for i in range(0, min(len(I), 27), 9):
            R.fig(draws_fig(I[i:i + 9], lab="Under the null"), "Distributions under the null" + (f", part {i // 9 + 1}" if len(I) > 9 else ""))
    with t[6]:
        var_tab(R, p, r["out"])


def var_tab(R, p, out):
    any_ = False
    for s, y, c, q in out:
        I = {n: k["info"] for n, k in q["kinds"].items()}
        V = [(E.NM[n], np.sqrt(i["vol"])) for n, i in I.items() if "vol" in i]
        x = p.time(c)
        if V:
            any_ = True
            f = go.Figure()
            f.add_scatter(x=x, y=np.r_[np.nan, np.abs(np.diff(y))], mode="lines", line=dict(color="rgba(140,120,80,.45)", width=1), name="Size of the change", hovertemplate="%{y:.4g}")
            for j, (n, a) in enumerate(V):
                f.add_scatter(x=x, y=a, mode="lines", line=dict(color=CAT[j], width=2.4, dash=("solid", "dash")[j % 2]), name=n, hovertemplate="%{y:.4g}")
            f.update_yaxes(title_text="Standard deviation")
            R.fig(pl.finish(f, 360, True), f"{s}: estimated standard deviation of the changes", "Bandwidths: " + ", ".join(f"{E.NM[n].lower()} {i['h']:.3f}" for n, i in I.items() if "vol" in i) + " of the sample.", pd.DataFrame({"Period": [p.tlab(a) for a in c]} | dict(V)))
        if "tt" in I:
            any_ = True
            f = pl.lines(x, [I["tt"]["eta"], np.linspace(0, 1, len(x))], ["Share of the variance so far", "Constant variance"], "Share")
            R.fig(f, f"{s}: variance profile", "Far from the straight line: the variance changes, and ordinary critical values mislead.")
        S = [(E.NM[n], i["series"]) for n, i in I.items() if "series" in i]
        if S:
            any_ = True
            R.fig(pl.panels(x, [a for _, a in S], [n for n, _ in S], zero=False, h=260), f"{s}: the series that the tests use", "Volatility removed: changes divided by their estimated standard deviation, cumulated. Signs: rises minus falls so far.")
    if not any_:
        R.note("The ordinary statistic does not estimate the variance. Add one of the others to see its path.")


# ================================================================ other tests
SRC = {"pub": "Published (large samples)", "sim": "Simulated for this sample size"}


def page_tests():
    header("Other tests for bubbles", "biotech", "Tests that do not follow the ADF regression: cumulated changes, their squares, a root that varies at random, the best test near the null, and the quantiles of the changes.",
           "Kurozumi and Nishi (2025), Breitung and Diegel (2025), Wu, Shi and Wu (2025), Homm and Breitung (2012)", "")
    p = panel()
    o = Opt("bubtest", p)
    with st.container(border=True, key="opt_bubtest"):
        v = series_opts(o, p, 1, dets=(), lags=False, mx=6)
        o.multi(st, "which", "Tests", list(E.OTH), list(E.OTH), names=E.OTH, help="CUSUM: strong early in a bubble. CUSUM of squares: reacts to a change of the variance. SSU: a root that moves around one. Union: the larger of two statistics, each relative to its critical value. Locally best invariant: the most powerful test close to the null, for the whole sample.")
        c = st.columns([1.7, 1, 1, 1.2, 1])
        o.sel(c[0], "src", "Critical values", SRC, help="Simulated values also give a p-value for every test.")
        sim(o, c[1:], 999)
        o.sel(c[3], "best", "Quantile of the last test", {True: "Most precise one", False: "Typed"})
        o.num(c[4], "tau", "Quantile", .5, .05, .95, step=.05, fmt="%.2f", off=o.val["best"])
        with advanced():
            o.tog(st, "zero", "Measure the level from the first period", True, help="For the tests with a random root, which use the square of the level. Kurozumi and Nishi assume a series that starts at zero.")

    def go_(cb):
        x = o.val
        if not x["which"]:
            raise ModelError("Choose at least one test.")
        L = data(o, p, v, 2500, 40)
        return [(s, y, t, E.others(y, x["which"], x["src"], x["zero"], None if x["best"] else x["tau"], x["B"], x["seed"], lambda u, i=i: cb((i + u) / len(L)))) for i, (s, y, t) in enumerate(L)]
    r = run(o, go_, "Run the tests", HOWB)
    if not r:
        return
    x, R = r["val"], report(o, r, "Other tests for explosive behaviour")
    rows = [(s, a, c) for s, _, c, q in r["out"] for a in q["tests"].values()]
    from engine.ur import verdict
    R.cards({s: f"{sum(bool(verdict(a)) for a in q['tests'].values())} of {len(q['tests'])} reject at 5%" for s, _, _, q in r["out"]})
    t = st.tabs(["Tests", "Paths", "Quantiles", "Distributions"])
    with t[0]:
        show_tests(R, rows, "Tests against an explosive root", "The CUSUM of squares has two sides: a rise means a variance that grew, a fall a variance that declined. The two union tests show the larger of the two statistics, each divided by its own 5% critical value. The CUSUM tests, the locally best invariant test and the tests with a random root assume that the changes have a mean of zero: a steady trend makes them reject too.")
        ratio(R, rows)
    with t[1]:
        nm = E.OTH
        for s, y, c, q in r["out"]:
            P = {k: a for k, a in q["paths"].items() if np.isfinite(a[0]).any()}
            if not P:
                R.note("The chosen tests have no path over time.")
                continue
            nc = min(2, len(P))
            f = pl.grid(int(np.ceil(len(P) / nc)), nc, [nm[k] for k in P])
            L, _, L2 = pl.main()
            X = p.time(c)
            for j, (k, (a, b)) in enumerate(P.items()):
                ro, co = j // nc + 1, j % nc + 1
                two = b is not None
                lim = [E.KN[k][1]] + ([E.KN[k + "i"][1]] if two else []) if x["src"] == "pub" or k not in q["tests"] else [q["tests"][k]["extra"]["up"][1], q["tests"][k]["extra"]["lo"][1]] if two else [q["tests"][k]["cv"][1]]
                for i, z in enumerate((a, b) if two and k == "gcssq" else (a,)):
                    f.add_scatter(x=X, y=z, mode="lines", line=dict(color=L if i == 0 else CAT[2], width=2), name=("Statistic", "Statistic, falls")[i], legendgroup=str(i), showlegend=(j == 0 if i == 0 else True), hovertemplate="%{y:.3f}", row=ro, col=co)
                for i, h in enumerate(lim):
                    f.add_scatter(x=[X[0], X[-1]], y=[h, h], mode="lines", line=dict(color=L2, width=1.6, dash="dash"), name="5% critical value", legendgroup="c", showlegend=j == 0 and i == 0, hoverinfo="skip", row=ro, col=co)
            R.fig(pl.finish(f, 110 + 240 * int(np.ceil(len(P) / nc)), True), f"{s}: statistics over time", "The test uses the largest value of the path. The date at which it passes the line is a first indication only.", pd.DataFrame({"Period": [p.tlab(a) for a in c], s: y} | {nm[k]: a[0] for k, a in P.items()}))
    with t[2]:
        W = [(s, q["tests"]["qt"]["extra"]) for s, _, _, q in r["out"] if "qt" in q["tests"]]
        if W:
            f = pl.grid(int(np.ceil(len(W) / 3)), min(3, len(W)), [s for s, _ in W])
            L, B, L2 = pl.main()
            z = []
            for j, (s, a) in enumerate(W):
                C = np.array(a["curve"])
                z += [(s, f"{i[0]:g}", *i[1:]) for i in C]
                f.add_scatter(x=C[:, 0], y=C[:, 1], mode="lines+markers", line=dict(color=L, width=2.4), marker=dict(size=8), name="Statistic", showlegend=j == 0, hovertemplate="%{y:.3f}", row=j // 3 + 1, col=j % 3 + 1)
                f.add_scatter(x=C[:, 0], y=C[:, 3], mode="lines", line=dict(color=L2, width=1.8, dash="dash"), name="5% critical value", showlegend=j == 0, hovertemplate="%{y:.3f}", row=j // 3 + 1, col=j % 3 + 1)
            f.update_xaxes(title_text="Quantile")
            R.fig(pl.finish(f, 120 + 280 * int(np.ceil(len(W) / 3)), True), "Quantile unit-root statistic at each quantile", "Above the line: explosive at that quantile of the changes. High quantiles describe the periods of strong gains.")
            d = pd.DataFrame(z, columns=["Series", "Quantile", "Statistic", "1%", "5%", "10%", "p-value"])
            R.table(d.assign(**{"p-value": [pval(a) for a in d["p-value"]]}), "Quantile unit-root test at each quantile", "Critical values from the limit distribution, a mixture of a normal and a Dickey-Fuller variable. Chosen quantile: " + ", ".join(f"{s} {a['tau']:g} (correlation {a['delta']:.2f})" for s, a in W) + ".", numbers=d)
        else:
            R.note("Add the quantile unit-root test to see this figure.")
    with t[3]:
        I = [(f"{s}: {a['name']}", a["extra"]["draws"], a["stat"], a["cv"][1]) for s, a, _ in rows if "draws" in a["extra"]]
        if I:
            for i in range(0, min(len(I), 18), 9):
                R.fig(draws_fig(I[i:i + 9], lab="Under the null"), "Distributions under the null" + (f", part {i // 9 + 1}" if len(I) > 9 else ""))
        else:
            R.note("Published critical values have no simulated distribution. Choose simulated ones to see it.")


# ================================================================ dates and speed
DM = {"hls": "Four models, smallest BIC (Harvey, Leybourne, Sollis 2017)", "hlw": "Several bubbles, models between episodes (Harvey, Leybourne, Whitehouse 2020)", "pdc3": "One split at a time, three regimes (Pang, Du, Chong 2021)",
      "pdc4": "One split at a time, four regimes (Kurozumi, Skrobotov 2023)", "knp": "Any number of dates together (Kejriwal, Nguyen, Perron 2025)", "rev": "Reversed series, collapse and return to normal (Phillips, Shi 2018)", "sv": "Two limits, one bubble (Sarkar, Wells 2026)", "psy": "Crossings of the recursive statistic (Phillips, Shi, Yu 2015)"}
DS = {"hls": "Four models", "hlw": "Several bubbles", "pdc3": "Splits, 3 regimes", "pdc4": "Splits, 4 regimes", "knp": "Dates together", "rev": "Reversed series", "sv": "Two limits", "psy": "Recursive statistic"}


def page_dates():
    header("Dates and speed of a bubble", "event_available", "When did it start, when did it burst, when was the market back to normal? Models of the regimes with estimated dates, the reversed series, and the speed of growth with its interval.",
           "Harvey, Leybourne and Sollis (2017), Harvey, Leybourne and Whitehouse (2020), Pang, Du and Chong (2021), Kurozumi and Skrobotov (2023), Phillips and Shi (2018), Kejriwal, Nguyen and Perron (2025)", "")
    p = panel()
    o = Opt("bubdate", p)
    with st.container(border=True, key="opt_bubdate"):
        v = series_opts(o, p, 1, dets=(), lags=False, mx=6)
        o.multi(st, "which", "Methods", list(DM), ["hls", "hlw", "pdc4", "knp", "rev", "psy"], names=DM)
        c = st.columns([1, 1.2, 1.3, 1.5])
        o.num(c[0], "trim", "Shortest regime, share", .05, .02, .25, step=.01, fmt="%.2f", help="Share of the sample. The method for several bubbles applies at least 0.10 inside each of its parts.")
        o.int(c[1], "m", "Dates found together", 2, 1, 8, help="Two: start and end of one bubble. Four: two bubbles. An odd number: the last bubble is still open.")
        o.sel(c[2], "w", "Splits use", {False: "Least squares", True: "Weighted least squares"}, help="Weights: the inverse of a smooth variance estimate, for a series whose variance changes (Kurozumi and Skrobotov 2023).")
        o.sel(c[3], "ci", "Interval of the root", {"normal": "Normal", "cauchy": "Cauchy, explosive theory"}, help="Phillips and Magdalinos (2007): with an explosive root the estimate has a Cauchy limit.")
        with advanced("More options: regressions, tests of the first step"):
            c = st.columns([1.6, 1.6, 1.8])
            o.tog(c[0], "const", "Constant in the root regression", False, help="Without it, the root is the growth of the series itself. With it, the root is the growth of its distance from a fixed level.")
            o.tog(c[1], "zero", "Splits measure the level from the first period", True, help="The split methods use regressions without a constant, which assume that the series starts near zero.")
            o.tog(c[2], "omit", "Leave out the first residual after a collapse", True, help="Kejriwal, Nguyen and Perron (2025). The jump down would otherwise attract the date.")
            c = st.columns(5)
            o.sel(c[0], "level", "Level", LV)
            o.int(c[1], "mind", "Shortest episode (0: ln T)", 0, 0, 60)
            o.int(c[2], "join", "Join runs that are this close", 3, 0, 24, help="Periods between two runs of the first step, for the method for several bubbles.")
            sim(o, c[3:])

    def go_(cb):
        x, O = o.val, []
        W = x["which"]
        if not W:
            raise ModelError("Choose at least one method.")
        L = data(o, p, v, 700 if set(W) & {"hls", "hlw"} else 2500, 40)
        for i, (s, y, t) in enumerate(L):
            q, T = {}, len(y)
            mind = x["mind"] or max(int(round(np.log(T))), 1)
            m = E.minw(T)
            first = E.family(y, ["psy"], "wild", 0, None, x["B"], x["seed"], x["level"], mind)["kinds"]["psy"] if set(W) & {"psy", "hlw"} else None
            cb((i + .3) / len(L))
            if "hls" in W:
                z = E.hls(y, x["trim"])
                b = z["breaks"] if z else []
                q["hls"] = dict(seg=[(b[0], b[1] if len(b) > 1 else T - 1, b[2] if len(b) > 2 else T - 1 if z["model"] == 3 else None)] if z else [], open=[z["model"] == 1] if z else [], fit=z, text=E.HLS[z["model"]] if z else "")
            cb((i + .5) / len(L))
            if "hlw" in W:
                z = E.hlw(y, first["dates"], max(x["trim"], .1), x["join"])
                S = [(a["breaks"][0], a["breaks"][1] if len(a["breaks"]) > 1 else T - 1, a["breaks"][2] if len(a["breaks"]) > 2 else T - 1 if a["model"] == 3 else None) for a in z]
                q["hlw"] = dict(seg=S, open=[a["model"] == 1 for a in z], text="; ".join(E.HLS[a["model"]] for a in z) or "The first step finds no episode")
            for k, g in (("pdc3", 3), ("pdc4", 4)):
                if k in W:
                    b = E.pdc(y, g, x["trim"], x["w"], None, x["zero"])["breaks"]
                    q[k] = dict(seg=[(b[0], b[1], b[2] if g == 4 else T - 1)], open=[False], text="Always finds one bubble" if g == 3 else "Always finds one bubble, with a return")
            if "knp" in W:
                b = E.knp(y, x["m"], x["trim"], x["omit"])
                z = b["breaks"] + ([T - 1] if x["m"] % 2 else [])
                q["knp"] = dict(seg=[(z[j], z[j + 1], None) for j in range(0, len(z) - 1, 2)], open=[x["m"] % 2 == 1 and j + 2 >= len(z) for j in range(0, len(z) - 1, 2)], text=f"{x['m']} dates, sum of squares {cell(b['ssr'], 4)}")
            if "rev" in W:
                z = E.recovery(y, m, 0, x["B"], x["seed"], x["level"], mind)
                d = z["date"]
                q["rev"] = dict(seg=[(None, d["col"], d["rec"])] if d else [], open=[False], text=f"GSADF of the reversed series {z['test']['stat']:.2f}, p-value {z['test']['p']:.3f}", rec=z)
            cb((i + .8) / len(L))
            if "sv" in W:
                f = E.path(y, 0, m)[0]
                z, lo, hi = E.svadf(f, y, mind)
                q["sv"] = dict(seg=[(a["a"], a["b"], None) for a in z], open=[a["open"] for a in z], text="Limits ln(t)/10 and ln(t)/2", sv=(f, lo, hi, z))
            if "psy" in W:
                q["psy"] = dict(seg=[seg(a) for a in first["dates"]], open=[a["open"] for a in first["dates"]], text=f"GSADF {first['tests'][2]['stat']:.2f}, p-value {first['tests'][2]['p']:.3f}")
            O.append((s, y, t, {k: q[k] for k in W}, first))
            cb((i + 1) / len(L))
        return O
    r = run(o, go_, "Find the dates", HOWB)
    if not r:
        return
    x, R = r["val"], report(o, r, "Dates and speed of explosive episodes")
    lab = lambda p, c, i: "" if i is None else p.tlab(c[i])
    R.cards({s: next((f"{DS[k]}: {lab(p, c, a)} to {lab(p, c, b)}" for k, z in q.items() for a, b, _ in z["seg"] if a is not None), "no episode") for s, _, c, q, _ in r["out"]})
    t = st.tabs(["Dates", "Speed", "Choice of the model", "Reversed series", "Two limits"])
    with t[0]:
        w = []
        for s, y, c, q, _ in r["out"]:
            R.fig(line_fig(p, s, y, c, [(DS[k], z["seg"]) for k, z in q.items()]), f"{s}: phases by method")
            for k, z in q.items():
                for i, (a, b, e) in enumerate(z["seg"] or [(None,) * 3]):
                    w.append((s, DS[k], lab(p, c, a), "still open" if a is not None and b is not None and z["open"][min(i, len(z["open"]) - 1)] else lab(p, c, b), "" if e is None else "end of the sample" if e == len(y) - 1 else lab(p, c, e), "" if a is None or b is None else str(b - a), z["text"] if z["seg"] else "No episode. " + z["text"]))
        R.table(pd.DataFrame(w, columns=["Series", "Method", "Growth starts", "Growth ends", "Fall ends", "Periods of growth", "Details"]), "Estimated dates",
                "With the models, each date is the last period of the phase before; with the recursive rules, growth starts at the first period above the limit. The models of the regimes always give dates, even for a series without a bubble: test first. The recursive statistic needs some periods of growth before it signals, so its start is late.")
    with t[1]:
        zz = [a for s, y, c, q, _ in r["out"] for a in root_rows(p, c, y, [((s, DS[k]), a, b) for k, z in q.items() for a, b, _ in z["seg"] if a is not None and b is not None], x["ci"], x["level"], x["const"])]
        if zz:
            R.table(pd.DataFrame(zz, columns=["Series", "Method"] + ROOT), "Explosive root of each growth phase", ROOTN.format(", with a constant" if x["const"] else ", without a constant") + f" Intervals: {x['level']}%, {'normal' if x['ci'] == 'normal' else 'Cauchy'}." + (" The Cauchy interval is defined only for a root above one, and is wide in short episodes." if x["ci"] == "cauchy" else ""))
            I = [(f"{a[1]}, {a[2]}", a[0], E.root(y[i:j + 1], x["level"], x["ci"], x["const"])) for a, (y, i, j) in zip(zz, [(y, a, b) for s, y, c, q, _ in r["out"] for k, z in q.items() for a, b, _ in z["seg"] if a is not None and b is not None])]
            for s in dict.fromkeys(i[1] for i in I):
                J = [(n, q) for n, k, q in I if k == s and q]
                if J:
                    f = go.Figure()
                    ok = [np.isfinite(q["lo"]) for _, q in J]
                    f.add_scatter(x=[q["rho"] for _, q in J], y=[n for n, _ in J], mode="markers", marker=dict(size=11, color=pl.main()[0]), error_x=dict(type="data", array=[q["hi"] - q["rho"] if k else 0 for (_, q), k in zip(J, ok)], color=pl.main()[0], thickness=2), hovertemplate="%{x:.4f}<extra>%{y}</extra>")
                    f.add_vline(x=1, line=dict(color="#8a7a5c", width=1.4, dash="dash"))
                    f.update_xaxes(title_text="Root (above one: explosive)")
                    f.update_yaxes(autorange="reversed")
                    R.fig(pl.finish(f, 120 + 38 * len(J), False, False), f"{s}: explosive root and its interval")
        else:
            R.note("No growth phase was dated.")
    with t[2]:
        W = [(s, c, q["hls"]["fit"]) for s, _, c, q, _ in r["out"] if "hls" in q and q["hls"]["fit"]]
        if W:
            d = [(s, E.HLS[i], cell(z["ssr"][i], 4), cell(z["bic"][i], 2), ", ".join(p.tlab(c[b]) for b in z["all"][i]), "chosen" if i == z["model"] else "") for s, c, z in W for i in z["bic"]]
            R.table(pd.DataFrame(d, columns=["Series", "Model", "Sum of squares", "BIC", "Dates", ""]), "The four models", "A model is missing when no dates meet its conditions, for example a series that is lower after the growth than before it.")
        else:
            R.note("Add the method with four models to see their criteria.")
    with t[3]:
        for s, y, c, q, _ in r["out"]:
            if "rev" in q:
                z = q["rev"]["rec"]
                show_tests(R, [(s, z["test"], c)], f"{s}: test on the reversed series", "Null hypothesis: a random walk. Reading the series backwards, a collapse looks like a bubble: the statistic first signals at the return to normal and stops at the start of the collapse.")
                R.fig(seq_fig(p, s, y, c, z["stat"], z["cv"], [dict(a=z["date"]["col"] or 0, b=z["date"]["rec"])] if z["date"] else [], lim=f"{x['level']}% critical value"), f"{s}: reversed statistic", "Shaded: from the start of the collapse to the return to normal.")
        if not any("rev" in q for *_, q, _ in r["out"]):
            R.note("Add the method of the reversed series to see its statistic.")
    with t[4]:
        for s, y, c, q, _ in r["out"]:
            if "sv" in q:
                f, lo, hi, z = q["sv"]["sv"]
                R.fig(seq_fig(p, s, y, c, f, lo, z, lim="Limit for the start, ln(t)/10", extra=("Limit for the end, ln(t)/2", hi)), f"{s}: statistic with one start and two limits", "The rule allows for one episode and for a variance that changes over time. The first limit is low, so false alarms are frequent in calm series; read it with the tests.")
        if not any("sv" in q for *_, q, _ in r["out"]):
            R.note("Add the method with two limits to see this figure.")


# ================================================================ monitoring
MS = {"ps": "Phillips-Shi", "k0": "Kurozumi, SADF", "k4": "Kurozumi, GSADF 40%", "k8": "Kurozumi, GSADF 80%", "fluc": "FLUC", "cu": "CUSUM", "cuv": "CUSUM, robust", "lbi": "LBI", "qw": "Quantile, one start", "qs": "Quantile, all starts"}


def page_monitor():
    header("Real-time monitoring of bubbles", "notifications_active", "Would the alarm have rung in time? The first part of the sample is known, then the data arrive one by one. Ten rules, each with limits that keep the chance of a false alarm over the whole period.",
           "Homm and Breitung (2012), Phillips and Shi (2020), Kurozumi (2020), Astill et al. (2023), Breitung and Diegel (2025), Wu, Shi and Wu (2025)", "")
    p = panel()
    o = Opt("bubmon", p)
    with st.container(border=True, key="opt_bubmon"):
        v = series_opts(o, p, 1, dets=(), lags=False, mx=4)
        o.multi(st, "which", "Rules", list(E.MON), ["ps", "k0", "k4", "fluc", "cu", "cuv", "lbi", "qw"], names=E.MON)
        c = st.columns([1.2, 1, 1.3, 1, 1])
        o.int(c[0], "tr", "Known part, % of the sample", 50, 15, 90, help="It must be free of bubbles: the limits rest on it. The series is then watched until its last period.")
        o.sel(c[1], "level", "Level", LV)
        o.int(c[2], "r0", "Smallest window (0: rule)", 0, 0, 500)
        sim(o, c[3:], 299)
        with advanced("Options of the rules"):
            c = st.columns([1.2, 1.2, 1.5, 1.5])
            o.int(c[0], "p", "Lags of the ADF", 0, 0, 12, help="For the rules of Phillips-Shi and Kurozumi with one start.")
            o.int(c[1], "q", "Phillips-Shi, lags of the bootstrap", 1, 0, 12)
            o.sel(c[2], "qic", "They are", {"fixed": "Fixed", "bic": "Chosen by BIC, up to this number", "aic": "Chosen by AIC, up to this number"}, index=1)
            o.sel(c[3], "fin", "Limits of the CUSUM rules", {True: "Finite samples", False: "Large samples"})
            c = st.columns([1.3, 1.3, 1.7, .8, 1.6])
            o.int(c[0], "N", "Robust CUSUM, periods of the variance", 20, 5, 100)
            o.sel(c[1], "kern", "Its weights", {"gaussian": "Normal", "uniform": "Equal"})
            o.sel(c[2], "cbar", "LBI, weights of the changes", {0.: "Equal", 2.: "Rising, stronger for late bubbles"})
            o.num(c[3], "tau", "Quantile", .5, .1, .9, step=.05, fmt="%.2f")
            o.sel(c[4], "qb", "Limits of the quantile rules", {"boot": "Bootstrap", "sim": "Simulated limit"}, help="The simulated limit rings too often away from the median.")

    def go_(cb):
        x = o.val
        if not x["which"]:
            raise ModelError("Choose at least one rule.")
        L = data(o, p, v, 1500, 40)
        return [(s, y, t, n, E.monitor(y, n, x["which"], x["level"], x["r0"] or None, x["p"], x["B"], x["seed"], x["q"], x["qic"], x["fin"], x["N"], x["kern"], x["cbar"], x["tau"], x["qb"], lambda u, i=i: cb((i + u) / len(L)))) for i, (s, y, t) in enumerate(L) for n in [int(round(len(y) * x["tr"] / 100))]]
    r = run(o, go_, "Start the monitoring", HOWB)
    if not r:
        return
    x, R = r["val"], report(o, r, "Real-time monitoring")
    R.cards({s: f"{sum(z['alarm'] is not None for z in q.values())} of {len(q)} rules rang" for s, _, _, _, q in r["out"]})
    t = st.tabs(["Alarms", "Statistics and limits"])
    with t[0]:
        w = []
        for s, y, c, n, q in r["out"]:
            X = p.time(c)
            f = pl.make_subplots(2, 1, shared_xaxes=True, vertical_spacing=.05, row_heights=[.55, .45])
            L, B, L2 = pl.main()
            f.add_scatter(x=X, y=y, mode="lines", line=dict(color=pl.INK, width=1.8), name=s, hovertemplate="%{y:.4g}", row=1, col=1)
            for ro in (1, 2):
                f.add_vrect(x0=X[0], x1=X[n - 1], fillcolor="rgba(150,140,120,.16)", line_width=0, layer="below", row=ro, col=1)
            for i, (k, z) in enumerate(q.items()):
                a = np.flatnonzero(z["stat"][n:] > z["cv"][n:]) + n
                f.add_scatter(x=[X[n - 1], X[-1]], y=[MS[k]] * 2, mode="lines", line=dict(color=pl.GRID, width=1), showlegend=False, hoverinfo="skip", row=2, col=1)
                f.add_scatter(x=X[a], y=[MS[k]] * len(a), mode="markers", marker=dict(size=7, color=L, symbol="square"), name="Above the limit", legendgroup="a", showlegend=False, hoverinfo="skip", row=2, col=1)
                if len(a):
                    f.add_scatter(x=[X[a[0]]], y=[MS[k]], mode="markers", marker=dict(size=14, color=L2, symbol="diamond", line=dict(color="white", width=1)), name="First alarm", legendgroup="f", showlegend="First alarm" not in [d.name for d in f.data if d.showlegend], hovertemplate=f"{p.tlab(c[a[0]])}<extra>{MS[k]}</extra>", row=2, col=1)
                w.append((s, E.MON[k], "no alarm" if z["alarm"] is None else p.tlab(c[z["alarm"]]), "" if z["alarm"] is None else str(z["alarm"] - n + 1), f"{100 * z['share']:.0f}", cell(z["stat"][-1], 3), cell(z["cv"][-1], 3), z["note"]))
            f.update_yaxes(type="category", categoryorder="array", categoryarray=[MS[k] for k in q][::-1], range=[-.6, len(q) - .4], showgrid=False, row=2, col=1)
            R.fig(pl.finish(f, 340 + 30 * len(q), True, False), f"{s}: when the alarms rang", "Grey: the known part. Squares: periods above the limit. Diamond: the first alarm.")
        R.table(pd.DataFrame(w, columns=["Series", "Rule", "First alarm", "Periods after the start", "Above the limit, %", "Last statistic", "Last limit", "Limits"]), "Alarms", f"The chance that a random walk rings an alarm at any time of the monitoring is {100 - x['level']}%. "
                "The tables of Kurozumi cover horizons of one, three and five times the known part, those of Homm and Breitung known parts of 20, 50 and 100 periods; the closest entry is used. FLUC, both CUSUM rules and LBI assume that the changes have a mean of zero: a steady trend rings them too.")
    with t[1]:
        for s, y, c, n, q in r["out"]:
            X, K = p.time(c)[n:], list(q)
            nc = 2 if len(K) > 1 else 1
            nr = int(np.ceil(len(K) / nc))
            f = pl.grid(nr, nc, [MS[k] for k in K])
            L, B, L2 = pl.main()
            for j, k in enumerate(K):
                ro, co = j // nc + 1, j % nc + 1
                f.add_scatter(x=X, y=q[k]["stat"][n:], mode="lines", line=dict(color=L, width=2), name="Statistic", showlegend=j == 0, hovertemplate="%{y:.3f}", row=ro, col=co)
                f.add_scatter(x=X, y=q[k]["cv"][n:], mode="lines", line=dict(color=L2, width=1.8, dash="dash"), name="Limit", showlegend=j == 0, hovertemplate="%{y:.3f}", row=ro, col=co)
            R.fig(pl.finish(f, 110 + 220 * nr, True), f"{s}: statistics after the known part", data=pd.DataFrame({"Period": [p.tlab(a) for a in c[n:]]} | {f"{MS[k]}, {b}": q[k][a][n:] for k in K for a, b in (("stat", "statistic"), ("cv", "limit"))}))


# ================================================================ several series
SM = {"panel": "One test for all the series (Pavlidis et al. 2016)", "common": "Common bubble, first principal component (Chen, Phillips, Shi 2023)", "co": "Co-explosive pairs (Evripidou et al. 2022)", "con": "Contagion from a core series (Greenaway-McGrevy, Phillips 2016)"}


def page_several():
    header("Bubbles in several series", "scatter_plot", "Do the markets boom together? A joint test, a common factor, pairs that share one bubble, and the spread of a bubble from a core market to the others.",
           "Pavlidis et al. (2016), Chen, Phillips and Shi (2023), Evripidou, Harvey, Leybourne and Sollis (2022), Greenaway-McGrevy and Phillips (2016)", "")
    p = panel()
    o = Opt("bubsev", p)
    with st.container(border=True, key="opt_bubsev"):
        c = st.columns([3, 1.4, 1.4])
        v = o.multi(c[0], "vars", "Series", p.vars, p.vars[:4], mx=30)
        o.sel(c[1], "how", "Transformation", TR)
        if len(v) < 2:
            st.warning("Choose at least two series.")
            st.stop()
        core = o.sel(c[2], "core", "Core series", v, help="The market where the bubble started. For the pairs and for contagion.")
        o.multi(st, "which", "Analyses", list(SM), list(SM), names=SM)
        c = st.columns(5)
        o.sel(c[0], "level", "Level", LV)
        o.int(c[1], "r0", "Smallest window (0: rule)", 0, 0, 500)
        o.int(c[2], "mind", "Shortest episode (0: ln T)", 0, 0, 60)
        sim(o, c[3:])
        with advanced("Options of each analysis"):
            c = st.columns([1, 1.6, 1.8])
            o.int(c[0], "p", "Joint test, lags", 1, 0, 8)
            o.sel(c[1], "ic", "They are", {"fixed": "Fixed", "bic": "Chosen by BIC, up to this number", "aic": "Chosen by AIC, up to this number"}, index=1)
            o.tog(c[2], "std", "Common bubble: give each series the same variance", False, help="Without it, series with large movements dominate the factor, as in the article.")
            c = st.columns([1.3, 1, 1.4, 1, 1.4])
            o.sel(c[0], "la", "Pairs, delay", {True: "Best one, up to", False: "Fixed at"})
            o.int(c[1], "K", "Periods", 6, -24, 24, help="Positive: the core series leads. The best delay is searched on both sides of zero.")
            o.int(c[2], "S", "Contagion, window (0: a third)", 0, 0, 500, help="Length of the rolling autoregressions.")
            o.int(c[3], "d", "Delay", 0, 0, 24, off=st.session_state.get(o.k("da"), True))
            o.tog(c[4], "da", "Choose the delay, 0 to 12", True)

    def go_(cb):
        x = o.val
        if not x["which"]:
            raise ModelError("Choose at least one analysis.")
        A, t = p.get(v)
        Y = np.column_stack([transform(A[:, j], x["how"]) for j in range(len(v))])
        T = len(Y)
        t = t[len(t) - T:]
        if T < 40 or T > 1500:
            raise ModelError("This page needs between 40 and 1,500 periods in which every series is observed.")
        m, mind, q = x["r0"] or E.minw(T), x["mind"] or max(int(round(np.log(T))), 1), {}
        i = v.index(core)
        J = [j for j in range(len(v)) if j != i]
        if "panel" in x["which"]:
            q["panel"] = E.panel(Y, m, x["p"], x["ic"], x["p"], x["B"], x["seed"], x["level"], mind, lambda u: cb(.5 * u))
        cb(.5)
        if "common" in x["which"]:
            q["common"] = E.common(Y, m, x["B"], x["seed"], x["level"], mind, x["std"])
        cb(.7)
        if "co" in x["which"]:
            q["co"] = {j: E.coexp(Y[:, j], Y[:, i], None if x["la"] else x["K"], max(abs(x["K"]), 1), x["B"], x["seed"]) for j in J}
        cb(.8)
        if "con" in x["which"]:
            S = x["S"] or max(int(.33 * T), 5)
            if S > T - 25:
                raise ModelError("The window of the contagion regression leaves too few periods. Choose a shorter one.")
            q["con"] = {j: E.contagion(Y[:, j], Y[:, i], S, None if x["da"] else x["d"]) for j in J}
        return dict(Y=Y, t=t, q=q, v=[SHORT[x["how"]].format(a) for a in v], i=i)
    r = run(o, go_, "Run the analyses", HOWB)
    if not r:
        return
    x, R, z = r["val"], report(o, r, "Explosive behaviour of several series"), r["out"]
    Y, c, q, n, i = z["Y"], z["t"], z["q"], z["v"], z["i"]
    X = p.time(c)
    H = {"panel": "Joint test", "common": "Common bubble", "co": "Pairs", "con": "Contagion"}
    R.cards({H[k]: (f"p-value {q[k]['test']['p']:.3f}" if k == "panel" else f"p-value {q[k]['tests'][2]['p']:.3f}" if k == "common" else f"{sum(a['test']['p'] >= .05 for a in q[k].values())} of {len(q[k])} share the path of {n[i]}" if k == "co" else f"strongest: {n[max(q[k], key=lambda j: np.nanmax(q[k][j]['delta']))]}") for k in q})

    def eps(E_, title):
        if E_:
            R.table(pd.DataFrame([(p.tlab(c[e["a"]]), p.tlab(c[e["k"]]), OPEN(p, c, e), e["b"] - e["a"] + 1, e["stat"], UP(e)) for e in E_], columns=["Start", "Largest statistic at", "Last period", "Periods", "Largest statistic", "Direction"]), title)
        else:
            R.note("No episode is dated: the test does not reject, or no crossing is long enough.")
    t = st.tabs([H[k] for k in q])
    for a, k in zip(t, q):
        with a:
            w = q[k]
            if k == "panel":
                show_tests(R, [("All", w["test"], c)], "Joint test", "Mean over the series of the backward statistics. The bootstrap draws the residuals of all the series at the same dates, so the dependence between them stays.")
                eps(w["dates"], "Episodes of the group")
                Z = (Y - Y.mean(0)) / Y.std(0)
                R.fig(seq_fig(p, "", Z.mean(1), c, w["stat"], w["cv"], w["dates"], lim=f"{x['level']}% critical value", top="Mean of the standardized series"), "Joint statistic", "Shaded: dated episodes.", pd.DataFrame({"Period": [p.tlab(a) for a in c], "Joint statistic": w["stat"], "Critical value": w["cv"]} | {n[j]: w["each"][:, j] for j in range(len(n))}))
                f = go.Figure(go.Heatmap(z=w["each"].T, x=X, y=n, colorscale=pl.scale(), zmid=None, colorbar=dict(thickness=12, outlinewidth=0), hovertemplate="%{y}, %{x}: %{z:.2f}<extra></extra>"))
                f.update_yaxes(autorange="reversed", showgrid=False)
                R.fig(pl.finish(f, 130 + 30 * len(n), False, False), "Backward statistic of each series", "High values: the series grows explosively at that date.")
            if k == "common":
                show_tests(R, [("First component", b, c) for b in w["tests"]], "Tests on the common factor", f"Null hypothesis: no common bubble. The critical values come from {len(n)} independent random walks and their first component.")
                eps(w["dates"], "Common episodes")
                R.fig(seq_fig(p, "First component", w["factor"], c, w["stat"], w["cv"], w["dates"], lim=f"{x['level']}% critical value"), "Common factor and its statistic", "Shaded: dated episodes.")
                L = pd.DataFrame({"Series": n, "Loading": w["load"], "Correlation with the factor": [np.corrcoef(Y[:, j], w["factor"])[0, 1] for j in range(len(n))]})
                R.table(L, "Weight of each series", "Shares of the variance of the components: " + ", ".join(f"{100 * s:.1f}%" for s in w["share"][:5]) + ".")
                R.fig(pl.bars(n, [w["load"]], "Loading"), "Loadings of the first component")
            if k == "co":
                D = [dict(s=n[j], z=b) for j, b in w.items()]
                show_tests(R, [(f"{d['s']} and {n[i]}", d["z"]["test"], c) for d in D], "Do the pairs share one bubble?", "Null hypothesis: the two explosive episodes are one and the same, so a multiple of the core series removes it. Use it only for series in which the tests found an episode.", extra={"Delay": lambda q_, _: str(next(d["z"]["lag"] for d in D if d["z"]["test"] is q_)), "Slope": lambda q_, _: cell(next(d["z"]["b"] for d in D if d["z"]["test"] is q_), 4)})
                R.note(f"Delay: a positive number means that {n[i]} leads by that many periods.")
                f = pl.grid(int(np.ceil(len(D) / 3)), min(3, len(D)), [f"{d['s']} on {n[i]}" for d in D])
                for j, d in enumerate(D):
                    e = d["z"]["resid"]
                    f.add_scatter(x=X[d["z"]["at"]:d["z"]["at"] + len(e)], y=e, mode="lines", line=dict(color=pl.main()[0], width=1.8), showlegend=False, hovertemplate="%{y:.4g}", row=j // 3 + 1, col=j % 3 + 1)
                    f.add_hline(y=0, line=dict(color="#8a7a5c", width=1), row=j // 3 + 1, col=j % 3 + 1)
                R.fig(pl.finish(f, 100 + 240 * int(np.ceil(len(D) / 3)), False), "What the core series does not explain", "Without a pattern: one common bubble. A long swing: the bubbles differ.")
                R.fig(draws_fig([(f"{d['s']} and {n[i]}", d["z"]["test"]["extra"]["draws"], d["z"]["test"]["stat"], d["z"]["test"]["cv"][1]) for d in D[:9]]), "Bootstrap distributions of the pairs")
            if k == "con":
                j0 = next(iter(w))
                f = pl.lines(w[j0]["r"], [b["delta"] for b in w.values()], [n[j] for j in w], f"Response to the root of {n[i]}", "Share of the sample", zero=True)
                f.add_vrect(x0=0, x1=min(b["first"] for b in w.values()), fillcolor="rgba(150,140,120,.16)", line_width=0, layer="below")
                R.fig(f, "Contagion over time", f"Kernel regression of the rolling root of each series on that of {n[i]}. Around zero: no contagion. Grey: before the first complete window, where the curve only extends the first values. The method has no formal test.", pd.DataFrame({"Share of the sample": w[j0]["r"]} | {n[j]: b["delta"] for j, b in w.items()}))
                g = np.array([p.tlab(c[int(round(a * (len(c) - 1)))]) for a in w[j0]["r"]])
                R.table(pd.DataFrame([(n[j], b["d"], b["S"], round(b["h"], 3), np.nanmean(b["delta"][b["r"] >= b["first"]]), np.nanmax(b["delta"][b["r"] >= b["first"]]), g[b["r"] >= b["first"]][int(np.nanargmax(b["delta"][b["r"] >= b["first"]]))]) for j, b in w.items()], columns=["Series", "Delay", "Window", "Bandwidth", "Mean response", "Largest response", "Reached at"]), "Contagion from " + n[i])
                R.fig(pl.lines(X, [w[j0]["bc"]] + [b["by"] for b in w.values()], [n[i] + " (core)"] + [n[j] for j in w], "Autoregressive root"), "Rolling autoregressive roots", "Each value stands at the end of its window. Above one: explosive.")
                if len(w[j0]["crit"]) > 1:
                    R.fig(pl.lines(list(w[j0]["crit"]), [np.array(list(b["crit"].values())) / min(b["crit"].values()) for b in w.values()], [n[j] for j in w], "Error, best delay = 1", "Delay", markers=True), "Choice of the delay")
