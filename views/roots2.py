"""Quantiles, covariates, volatility, bounds, order two, bubbles, seasonality, long memory."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from engine import ur, urnew as un, urnl, urmore as um
from engine.base import ModelError
from ui import plots as pl
from ui.colors import CAT
from ui.kit import Opt, advanced, header, panel, report, run
from ui.report import cell, pval
from .common import DET, STAR, cvstar, dates, draws_fig, level_fig, path_fig, ratio, series_data, series_opts, show_tests, transform
from . import surf
from .roots import KN, _lag

HOWB = "Bootstrap results depend on the random seed."


def boots(o, B=499, off=False, c=None):
    c = c or st.columns(4)
    o.int(c[0], "B", "Bootstrap replications", B, 99, 5000, off=off)
    o.int(c[1], "seed", "Random seed", 1, 0, 10 ** 6, off=off)


def drawtab(R, rows, title="Bootstrap distributions"):
    I = [(f"{s}: {q['name']}", q["extra"]["draws"], q["stat"], q["cv"][1]) for s, q, _ in rows if "draws" in q["extra"]]
    for i in range(0, min(len(I), 18), 9):
        R.fig(draws_fig(I[i:i + 9]), title + (f", part {i // 9 + 1}" if len(I) > 9 else ""))


# ================================================================ quantiles
def page_quant():
    header("Quantile unit-root tests", "stacked_line_chart", "Persistence at each quantile of the shocks: a series can revert after large shocks and wander after small ones.",
           "Koenker and Xiao (2004), Galvao (2009), Li and Zheng (2018), Bahmani-Oskooee et al. (2020)", "tsurcoint, qadf")
    p = panel()
    o = Opt("urquant", p)
    K = {"q": "Quantile ADF", "k": "Quantile KSS (ESTAR)", "fq": "Fourier quantile ADF", "fk": "Fourier quantile KSS"}
    with st.container(border=True, key="opt_urquant"):
        v = series_opts(o, p, 1, dets=("c", "ct"), mx=6)
        c = st.columns([2.2, 2.6])
        o.multi(c[0], "tests", "Tests", list(K), ["q"], names=K)
        taus = o.nums(c[1], "taus", "Quantiles", "0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8 0.9", lo=0, hi=1)
        with advanced():
            c = st.columns(4)
            o.sel(c[0], "k", "Fourier frequency", {0: "Smallest SSR"} | {i: str(i) for i in range(1, 6)})
            boots(o, 299, c=c[1:])

    def go_(cb):
        x, R = o.val, []
        if not x["tests"]:
            raise ModelError("Choose at least one test.")
        L, n = series_data(p, v, x["how"], 40), len(v) * len(x["tests"])
        for i, (s, y, t) in enumerate(L):
            for j, k in enumerate(x["tests"]):
                a = i * len(x["tests"]) + j
                f = (x["k"] or int(ur.fstar(y, x["det"])[0])) if k[0] == "f" else None
                r = urnl.t_quant(y, taus, x["det"], x["pmax"], x["ic"], f, k[-1] == "k")
                b = urnl.quantboot(y, r, taus, x["B"], x["seed"], lambda u: cb((a + u) / n))
                R.append((s, K[k], r, b, t, y))
        return R
    r = run(o, go_, "Run the tests", HOWB)
    if not r:
        return
    R = report(o, r, "Quantile unit-root tests")
    q, z = [], []
    for s, k, a, b, *_ in r["out"]:
        for i, u in enumerate(a["rows"]):
            q.append({"Series": s, "Test": k, "Quantile": u["tau"], "Intercept": cell(u["a0"], 4), "Persistence": cell(u["rho"], 4), "Half-life": "∞" if not np.isfinite(u["half"]) else cell(u["half"], 1), "t": cell(u["t"], 3) + "".join("*" * (3 - m) if u["t"] < b["cv"][i][m] and not any(u["t"] < b["cv"][i][w] for w in range(m)) else "" for m in range(3)),
                      "1%": b["cv"][i][0], "5%": b["cv"][i][1], "10%": b["cv"][i][2], "p-value": pval(b["p"][i]), "δ²": cell(u["d2"], 3), "5%, table": cell(u["cv"][1], 3) if u["cv"] is not None else ""})
        for n, w in (("Kolmogorov-Smirnov, largest |t|", "qks"), ("Cramér-von Mises, mean t²", "qcm")):
            z.append({"Series": s, "Test": k, "Statistic over all quantiles": n, "Value": a[w], "1%": b[w][0][0], "5%": b[w][0][1], "10%": b[w][0][2], "p-value": pval(b[w][1]), "Lags": str(a["p"]), "Frequency": str(a["k"] or "")})
    t = st.tabs(["Tests", "Persistence by quantile", "Statistics by quantile", "Through time"])
    with t[0]:
        R.table(pd.DataFrame(z), "Unit root over the whole range of quantiles", "Null hypothesis: a unit root at every chosen quantile. Bootstrap critical values.")
        R.table(pd.DataFrame(q), "Unit root at each quantile", STAR + " Bootstrap critical values; the last column is the critical value of Hansen (1995) for the estimated δ². For the ESTAR version persistence is one plus the coefficient of the cubed lag.")
    for j, (tt, yt) in enumerate((("Persistence", "Autoregressive coefficient"), ("t statistic", "t statistic"))):
        with t[j + 1]:
            L_, B_, L2 = pl.main()
            I = r["out"]
            nc = min(2, len(I))
            nr = int(np.ceil(len(I) / nc))
            f = pl.grid(nr, nc, [f"{a[0]}: {a[1]}" for a in I])
            for i, (s, k, a, b, *_) in enumerate(I):
                ro, co = i // nc + 1, i % nc + 1
                x = [u["tau"] for u in a["rows"]]
                sig = [pp < .05 for pp in b["p"]]
                f.add_scatter(x=x, y=[u["rho" if j == 0 else "t"] for u in a["rows"]], mode="lines+markers", line=dict(color=L_, width=2.2), marker=dict(size=10, color=[L2 if g else "white" for g in sig], line=dict(color=L_, width=2)), name=tt + " (filled: unit root rejected at 5%)", showlegend=i == 0, hovertemplate="%{y:.3f}<extra></extra>", row=ro, col=co)
                if j:
                    f.add_scatter(x=x, y=b["cv"][:, 1], mode="lines", line=dict(color=L2, width=1.8, dash="dash"), name="5% critical value", showlegend=i == 0, hovertemplate="%{y:.3f}<extra></extra>", row=ro, col=co)
                else:
                    f.add_hline(y=1, line=dict(color="#8a7a5c", width=1.2, dash="dash"), row=ro, col=co)
            f.update_xaxes(title_text="Quantile", row=nr)
            f.update_yaxes(title_text=yt, col=1)
            R.fig(pl.finish(f, 110 + 290 * nr, True), tt + " by quantile")
    with t[3]:
        c = st.columns([2, 1.4, 3])
        i = c[0].selectbox("Series and test", range(len(r["out"])), format_func=lambda i: f"{r['out'][i][0]}: {r['out'][i][1]}", key=o.k("tw"))
        s, k, a, b, tm, y = r["out"][i]
        n = len(y)
        lo = max(40, 6 * (a["p"] + 3))
        if n < lo + 12:
            st.info("The series is too short for moving windows.")
        else:
            w = int(c[1].number_input("Window, periods", lo, n - 5, int(np.clip(n // 3, lo, n - 5)), key=o.k("tn")))
            u, E, S = _through(y, a["d"], a["p"], a["k"], a["kss"], tuple(v["tau"] for v in a["rows"]), w)
            q = [v["tau"] for v in a["rows"]]
            surf.over(R, p, np.asarray(tm)[u - 1], q, E, f"{s}: persistence through time", "Quantile", f"{k}, windows of {w} periods dated at the last one, {a['p']} lags.", .01, "Persistence")
            surf.over(R, p, np.asarray(tm)[u - 1], q, S, f"{s}: t statistic through time", "Quantile", "Compare with the critical values of the first tab, which belong to the whole sample.", .01, "t")
    R.export()


@st.cache_data(show_spinner=False, max_entries=20)
def _through(y, d, pp, k, kss, taus, w):
    u = np.unique(np.linspace(w, len(y), min(60, len(y) - w + 1)).astype(int))
    E, S = np.full((len(u), len(taus)), np.nan), np.full((len(u), len(taus)), np.nan)
    for i, b in enumerate(u):
        try:
            g = urnl.t_quant(y[b - w:b], taus, d, 0, "tsig", k, kss, pp)["rows"]
            E[i], S[i] = [v["rho"] for v in g], [v["t"] for v in g]
        except (ModelError, np.linalg.LinAlgError):
            pass
    return u, E, S


# ================================================================ RALS and covariates
def page_rals():
    header("Non-normal errors and covariates", "join_inner", "More power from information the ADF test ignores: the skewness and the tails of the errors, or stationary variables that move with the series.",
           "Hansen (1995), Elliott and Jansson (2003), Im, Lee and Tieslau (2014), Meng, Im, Lee and Tieslau (2014)", "rals1, urcovar, tsurcoint")
    p = panel()
    o = Opt("urrals", p)
    K = {"adf": "RALS-ADF", "lm": "RALS-LM", "lm1": "RALS-LM, 1 break", "lm2": "RALS-LM, 2 breaks", "fadf": "RALS Fourier ADF", "kss": "RALS-KSS"}
    with st.container(border=True, key="opt_urrals"):
        v = series_opts(o, p, 2, dets=("c", "ct"))
        c = st.columns([2.4, 2.2])
        o.multi(c[0], "tests", "RALS tests", list(K), ["adf", "lm", "lm1", "kss"], names=K)
        o.multi(c[1], "cov", "Covariates (CADF and Elliott-Jansson)", p.vars, [], help="They enter in first differences, because the test needs stationary covariates.")
        with advanced():
            c = st.columns(4)
            o.sel(c[0], "model", "What breaks (LM)", {"C": "Level and slope", "A": "Level"})
            o.int(c[1], "p", "CADF: lags of the series", 1, 0, 12)
            o.int(c[2], "q1", "CADF: leads of the covariates", 0, 0, 8)
            o.int(c[3], "q2", "CADF: lags of the covariates", 0, 0, 8)
            c = st.columns(4)
            o.sel(c[0], "case", "Elliott-Jansson: deterministic terms", {0: "As above, in all variables", 1: "None", 2: "Constant in the series only", 3: "Constants", 4: "Constants, trend in the series", 5: "Constants and trends"})
            o.int(c[1], "k", "Elliott-Jansson: lags of the VAR", 1, 1, 8)

    def go_(cb):
        x, R, E = o.val, [], []
        L = series_data(p, v, x["how"], 22)
        for i, (s, y, t) in enumerate(L):
            for k in x["tests"]:
                q = urnl.t_rals(y, "lmb", x["det"], nb=int(k[2]), m=x["model"], **_lag(o)) if k in ("lm1", "lm2") else urnl.t_rals(y, k, x["det"], **_lag(o))
                R.append((s, q, t))
            w = [a for a in x["cov"] if a != v[i]]
            if w:
                if x["how"] in ("d", "dln", "d2"):
                    raise ModelError("The CADF test takes the series in levels or in logarithms.")
                X, t2 = p.get([v[i]] + w)
                dX = np.vstack([np.full((1, len(w)), np.nan), np.diff(X[:, 1:], axis=0)])
                a = un.t_ej(transform(X[:, 0], x["how"])[1:], dX[1:], x["case"] or {"c": 3, "ct": 5}[x["det"]], x["k"])
                E.append((s, a))
                R.append((s, urnl.t_cadf(transform(X[:, 0], x["how"]), dX, x["det"], x["p"], x["q1"], x["q2"]), t2))
            cb((i + 1) / len(L))
        if not R:
            raise ModelError("Choose at least one test or one covariate.")
        return dict(R=R, L=L, E=E)
    r = run(o, go_, "Run the tests")
    if not r:
        return
    rows, L = r["out"]["R"], r["out"]["L"]
    R = report(o, r, "RALS and covariate-augmented tests")
    t = st.tabs(["Tests", "Errors", "Break dates"])
    with t[0]:
        show_tests(R, rows, "Unit-root tests with extra information", "ρ² is the share of the long-run variance that the added terms leave. The smaller it is, the larger the gain in power.", {"ρ²": lambda q, _: cell(q["extra"]["rho2"], 3), "Breaks": lambda q, c: dates(p, c, q["extra"].get("breaks") or [])}, False)
        if r["out"]["E"]:
            C = {1: "None", 2: "Constant in the series only", 3: "Constants", 4: "Constants, trend in the series", 5: "Constants and trends"}
            R.table(pd.DataFrame([(s, cell(a["stat"], 3) + ("**" if a["stat"] < a["cv"] else ""), cell(a["cv"], 3), cell(a["r2"], 3), C[a["case"]], a["k"], a["n"], "Reject" if a["stat"] < a["cv"] else "Do not reject") for s, a in r["out"]["E"]], columns=["Series", "Λ", "5% critical value", "R²", "Terms", "Lags", "N", "Unit root, 5%"]),
                    "Elliott-Jansson point-optimal test with covariates", "The null of a unit root is rejected when the statistic is below the critical value. R² is the share of the long-run variance of the shocks that the covariates explain: the larger it is, the more powerful the test.")
        ratio(R, rows)
    with t[1]:
        E = [ur.regress(y, r["val"]["det"], ur.t_adf(y, r["val"]["det"], **_lag(o))["lag"])["e"] for _, y, _ in L]
        from scipy import stats
        R.table(pd.DataFrame([(L[i][0], stats.skew(e), stats.kurtosis(e, fisher=False), stats.jarque_bera(e)[0], pval(stats.jarque_bera(e)[1])) for i, e in enumerate(E)], columns=["Series", "Skewness", "Kurtosis", "Jarque-Bera", "p-value"]), "Residuals of the ADF regression", "RALS gains when the residuals are not normal. With normal errors use the ordinary tests.")
        R.fig(pl.hists(E, [l[0] for l in L], "Residual"), "Distribution of the residuals")
    with t[2]:
        I = [(f"{s}: {q['name']}", next(y for n, y, _ in L if n == s), c, ur.fitted(next(y for n, y, _ in L if n == s), q), [c[b] for b in q["extra"]["breaks"]]) for s, q, c in rows if q["extra"].get("breaks")]
        if I:
            R.fig(level_fig(p, I[:9]), "Estimated breaks")
        else:
            st.info("Choose a RALS-LM test with breaks to see its dates.")
    R.export()


# ================================================================ volatility
VO = {"wild": "Wild bootstrap ADF, GLS and M tests", "beare": "Beare (2018)", "bz": "Boswijk-Zu (2018)", "garch": "Trend-GARCH with breaks"}


def page_vol():
    header("Unit roots under changing volatility", "show_chart", "When the variance shifts or follows a GARCH process, the usual critical values are wrong. These tests stay valid, and the variance itself is dated and drawn.",
           "Cavaliere and Taylor (2008, 2009), Beare (2018), Boswijk and Zu (2018), Narayan and Liu (2015), Inclán and Tiao (1994), Sansó, Aragó and Carrion-i-Silvestre (2004)", "urvol, garchur")
    p = panel()
    o = Opt("urvol", p)
    with st.container(border=True, key="opt_urvol"):
        v = series_opts(o, p, 1, dets=("c", "ct"), ic="maic", mx=6)
        c = st.columns([2.8, 1, 1])
        o.multi(c[0], "tests", "Tests", list(VO), list(VO)[:3], names=VO)
        boots(o, 499, c=c[1:])
        with advanced():
            c = st.columns(4)
            o.num(c[0], "h", "Bandwidth of the variance (Beare), share of the sample", .1, .02, .5, step=.01)
            o.int(c[1], "nb", "Breaks in the trend-GARCH test", 2, 0, 3)
            o.sel(c[2], "kap", "Variance breaks: statistic", {2: "κ2, robust to GARCH", 1: "κ1, robust to fat tails", 0: "Inclán-Tiao"})

    def go_(cb):
        x, R = o.val, []
        L, n = series_data(p, v, x["how"], 40), len(v) * max(len(x["tests"]), 1)
        V = []
        for i, (s, y, t) in enumerate(L):
            for j, k in enumerate(x["tests"]):
                g = lambda u, a=i * len(x["tests"]) + j: cb((a + u) / n)
                q = {"wild": lambda: um.t_wild(y, x["det"], x["pmax"], x["ic"], x["B"], x["seed"], g), "beare": lambda: um.t_beare(y, x["det"], x["h"], None, x["B"], x["seed"], g), "bz": lambda: um.t_bz(y, x["det"], x["pmax"], x["ic"], x["B"], x["seed"], g),
                     "garch": lambda: um.t_garch(y, x["det"], x["nb"], B=min(x["B"], 499), seed=x["seed"], cb=g)}[k]()
                R += [(s, a, t) for a in (q if isinstance(q, list) else [q])]
            e = np.diff(y)
            V.append((s, e, t[1:], um.volpath((e - e.mean()) ** 2, x["h"]), um.icss(e - e.mean(), x["kap"])))
        return dict(R=R, L=L, V=V)
    r = run(o, go_, "Run the tests", HOWB)
    if not r:
        return
    rows, V, L = r["out"]["R"], r["out"]["V"], r["out"]["L"]
    R = report(o, r, "Unit roots under changing volatility")
    t = st.tabs(["Tests", "Volatility over time", "Breaks in the variance", "Bootstrap distributions"])
    with t[0]:
        if rows:
            show_tests(R, rows, "Tests that allow for changing volatility", "Critical values from the bootstrap.", {"Breaks": lambda q, c: dates(p, c, q["extra"].get("breaks") or [])}, False)
            w = [(s, *q["extra"]["garch"], sum(q["extra"]["garch"][1:])) for s, q, _ in rows if "garch" in q["extra"]]
            if w:
                R.table(pd.DataFrame(w, columns=["Series", "Constant", "ARCH", "GARCH", "Persistence"]), "GARCH(1,1) of the errors")
            ratio(R, rows)
    with t[1]:
        f = pl.panels([p.time(c) for _, _, c, _, _ in V], [s for *_, s, _ in V], [a[0] for a in V], "Standard deviation of the changes", zero=False)
        R.fig(f, "Kernel estimate of the volatility")
        w = [(s, q, c) for s, q, c in rows if "sigma" in q["extra"]]
        if w:
            R.fig(pl.panels([p.time(c[len(c) - len(q["extra"]["sigma"]):]) for _, q, c in w[:9]], [q["extra"]["sigma"] for _, q, _ in w[:9]], [f"{s}: {q['name'].split(',')[0]}" for s, q, _ in w[:9]], "Volatility", zero=False), "Volatility used by each test")
        w = [(f"{s}: rescaled series", q["extra"]["rescaled"], c, None, None) for s, q, c in rows if q["name"].startswith("Beare Zt")]
        if w:
            R.fig(level_fig(p, w), "Series after dividing its changes by the volatility")
    with t[2]:
        q = []
        for s, e, c, _, (cp, sd, st0) in V:
            g = [0] + cp + [len(e)]
            q += [(s, p.tlab(c[a]), p.tlab(c[b - 1]), b - a, z) for a, b, z in zip(g[:-1], g[1:], sd)]
        R.table(pd.DataFrame(q, columns=["Series", "From", "To", "Periods", "Standard deviation"]), "Regimes of constant variance", "Iterated cumulative sums of squares, 5% level.")
        L_, B_, L2 = pl.main()
        f = pl.grid(int(np.ceil(len(V) / min(2, len(V)))), min(2, len(V)), [a[0] for a in V])
        for i, (s, e, c, _, (cp, sd, _s)) in enumerate(V):
            ro, co, x = i // 2 + 1, i % 2 + 1, p.time(c)
            f.add_scatter(x=x, y=e, mode="lines", line=dict(color=pl.INK, width=1.1), name="Change", showlegend=i == 0, row=ro, col=co, hovertemplate="%{y:.3g}")
            b = np.concatenate([np.full(b - a, z) for a, b, z in zip([0] + cp, cp + [len(e)], sd)])
            for sg in (2, -2):
                f.add_scatter(x=x, y=e.mean() + sg * b, mode="lines", line=dict(color=L_, width=2, shape="hv"), name="± 2 standard deviations of the regime", showlegend=i == 0 and sg == 2, hoverinfo="skip", row=ro, col=co)
        R.fig(pl.finish(f, 110 + 280 * int(np.ceil(len(V) / 2)), True), "Changes and variance regimes")
    with t[3]:
        drawtab(R, rows)
    R.export()


# ================================================================ bounds and union
def page_boot():
    header("Bounded series and bootstrap union", "vertical_align_center", "Rates, shares and target zones cannot leave a range, and that changes the distribution of every test. The union test decides without knowing whether a trend is needed.",
           "Cavaliere and Xu (2014), Harvey, Leybourne and Taylor (2012), Smeekes and Taylor (2012)", "boundeduroot, bootur")
    p = panel()
    o = Opt("urboot", p)
    with st.container(border=True, key="opt_urboot"):
        v = series_opts(o, p, 1, dets=("c", "ct"), ic="maic", mx=6)
        c = st.columns([1.3, 1, 1, 1.2, 1])
        o.tog(c[0], "union", "Union of four tests", True)
        lo = o.text(c[1], "lo", "Lower bound", "", "Leave empty when there is none.")
        hi = o.text(c[2], "hi", "Upper bound", "", "Leave empty when there is none.")
        boots(o, 999, c=c[3:])
        o.tog(st, "wild", "Wild bootstrap in the union test (changing variance)", False)

    def go_(cb):
        x, R = o.val, []
        try:
            b = [float(a) if a.strip() else None for a in (lo, hi)]
        except ValueError:
            raise ModelError("Type the bounds as numbers, or leave them empty.")
        if not x["union"] and b == [None, None]:
            raise ModelError("Choose the union test, or type at least one bound.")
        L = series_data(p, v, x["how"], 22)
        for i, (s, y, t) in enumerate(L):
            g = lambda u, k: cb((i + (u + k) / 2) / len(L))
            if b != [None, None]:
                R += [(s, a, t) for a in um.t_bounded(y, *b, x["det"], x["pmax"], x["ic"], x["B"], x["seed"], lambda u: g(u, 0))]
            if x["union"]:
                R += [(s, a, t) for a in um.t_union(y, x["pmax"], x["ic"], x["B"], x["seed"], x["wild"], lambda u: g(u, 1))]
        return dict(R=R, L=L, b=b)
    r = run(o, go_, "Run the tests", HOWB)
    if not r:
        return
    rows, L = r["out"]["R"], r["out"]["L"]
    R = report(o, r, "Bounded series and bootstrap union")
    t = st.tabs(["Tests", "Bootstrap distributions", "Series and bounds"])
    with t[0]:
        show_tests(R, rows, "Bounded and bootstrap tests", "The union statistic is the smallest of the four, each divided by its own 5% critical value.", src=False)
        ratio(R, rows)
    with t[1]:
        drawtab(R, rows, "Distribution under the null")
    with t[2]:
        f = level_fig(p, [(s, y, c, None, None) for s, y, c in L])
        for b in r["out"]["b"]:
            if b is not None:
                f.add_hline(y=b, line=dict(color=pl.main()[2], width=1.8, dash="dash"))
        R.fig(f, "Series and bounds")
    R.export()


# ================================================================ order two
def page_i2():
    header("Order two and higher", "filter_2", "How many unit roots are there? Start from the highest order and work down, so that a series of order two is not mistaken for one of order one.",
           "Dickey and Pantula (1987), Hasza and Fuller (1979), Sen and Dickey (1987), Haldrup (1994)", "dptest, haldrup")
    p = panel()
    o = Opt("uri2", p)
    with st.container(border=True, key="opt_uri2"):
        v = series_opts(o, p, 3, dets=("c", "ct", "n"))
        c = st.columns(3)
        o.sel(c[0], "r", "Highest order considered", [3, 2, 4])
        o.int(c[1], "bw", "Bandwidth of the Haldrup test (0: automatic)", 0, 0, 60)

    def go_(cb):
        x, R = o.val, []
        if x["how"] not in ("lev", "ln"):
            raise ModelError("Use the series in levels or in logarithms here: the tests take the differences themselves.")
        L = series_data(p, v, x["how"], 22)
        for i, (s, y, t) in enumerate(L):
            R += [(s, q, t) for q in um.t_dp(y, x["r"], x["det"], x["pmax"], x["ic"]) + um.t_i2(y, x["det"], x["pmax"], "aic" if x["ic"] == "maic" else x["ic"]) + [un.t_haldrup(y, x["det"], x["bw"] or None)]]
            cb((i + 1) / len(L))
        return dict(R=R, L=L)
    r = run(o, go_, "Run the tests")
    if not r:
        return
    rows, L = r["out"]["R"], r["out"]["L"]
    R = report(o, r, "Order of integration, from the top down")
    N = {}
    for s, q, _ in rows:
        if q["name"].startswith("Dickey-Pantula") and s not in N:
            pass
        if q["name"].startswith("Dickey-Pantula") and N.get(s, ("", True))[1]:
            k = int(q["name"].split(":")[1].split()[0])
            N[s] = (k - 1 if ur.verdict(q) else k, bool(ur.verdict(q)))
    R.cards({s: f"I({a})" for s, (a, _) in N.items()})
    t = st.tabs(["Tests", "Levels and differences"])
    with t[0]:
        show_tests(R, [a for a in rows if a[1]["name"].startswith("Dickey-P")], "Dickey-Pantula sequence", "Read each series from the top and stop at the first unit-root count that is not rejected: it is the order of integration.")
        show_tests(R, [a for a in rows if not a[1]["name"].startswith("Dickey-P")], "Joint tests of two unit roots", "A rejection means at most one unit root (or an explosive series). The semiparametric test rejects too often when the second differences have strong negative autocorrelation: trust the other two in that case.")
    with t[1]:
        for s, y, c in L:
            R.fig(level_fig(p, [(s, y, c, None, None), ("Δ " + s, np.diff(y), c[1:], None, None), ("Δ² " + s, np.diff(y, 2), c[2:], None, None)]), f"{s}: level, first and second differences", "The first difference of a series of order two still wanders.")
    R.export()


# ================================================================ seasonality
def page_season():
    header("Seasonal unit roots", "calendar_month", "Does the seasonal pattern drift? Tests at each seasonal frequency, with a unit root or a stable pattern as the null.",
           "Hylleberg, Engle, Granger and Yoo (1990), Beaulieu and Miron (1993), Smith and Taylor (1998), Canova and Hansen (1995), Osborn et al. (1988)", "hegy4, ocsb")
    p = panel()
    o = Opt("urseas", p)
    with st.container(border=True, key="opt_urseas"):
        v = series_opts(o, p, 1, dets=(), lags=False, mx=6)
        c = st.columns(5)
        S = {12: "12, months", 4: "4, quarters", 7: "7, days", 5: "5, working days", 6: "6", 2: "2, half-years", 3: "3"}
        o.sel(c[0], "s", "Periods in a year or cycle", S, index=list(S).index(p.per) if p.per in S else 0)
        o.sel(c[1], "d", "Deterministic terms (HEGY)", {3: "Seasonal dummies", 4: "Seasonal dummies, trend", 1: "Constant", 2: "Constant, trend"})
        o.int(c[2], "pmax", "Maximum lags", 4, 0, 24)
        boots(o, 399, c=c[3:])

    def go_(cb):
        x = o.val
        L = series_data(p, v, x["how"], 5 * x["s"])
        return [(s, y, t, um.t_hegy(y, x["s"], x["d"], x["pmax"], "aic", x["B"], x["seed"], lambda u, i=i: cb((i + u) / len(L))), um.t_ch(y, x["s"], x["d"] in (2, 4)), un.t_ocsb(y, x["s"], x["pmax"])) for i, (s, y, t) in enumerate(L)]
    r = run(o, go_, "Run the tests", HOWB)
    if not r:
        return
    R, q, S_ = report(o, r, "Seasonal unit roots"), r["out"], r["val"]["s"]
    t = st.tabs(["HEGY", "Canova-Hansen", "Seasonal figures", "OCSB"])
    with t[3]:
        R.table(pd.DataFrame([(s, cell(a["stat"], 3) + ("**" if a["stat"] < a["cv"][1] else ""), cell(a["cv"][1], 3), a["lag"], "No" if a["stat"] < a["cv"][1] else "Yes") for s, *_, a in q], columns=["Series", "t of the seasonal term", "5% critical value", "Lags", "Seasonal difference needed"]),
                "OCSB test", "Null: a seasonal unit root. ** rejected at 5%.")
        ratio(R, [(s, dict(a, cv=[a["cv"][1]] * 3), c) for s, _, c, _, _, a in q], "OCSB statistic against its 5% critical value")
    with t[0]:
        show_tests(R, [(s, a, c) for s, _, c, h, _, _ in q for a in h], "HEGY tests", "Critical values from a bootstrap with seasonal unit roots.", src=False)
        ratio(R, [(s, a, c) for s, _, c, h, _, _ in q for a in h])
    with t[1]:
        show_tests(R, [(s, a, c) for s, _, c, _, h, _ in q for a in h], "Canova-Hansen tests")
    with t[2]:
        for s, y, c, *_ in q:
            k = c % S_ if p.freq in ("M", "Q") else np.arange(len(y)) % S_
            off = int(p.t0) % S_ if p.freq in ("M", "Q") else 0
            k = (c + off) % S_ if p.freq in ("M", "Q") else k
            nm = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split() if S_ == 12 and p.freq == "M" else [f"Q{i + 1}" for i in range(4)] if S_ == 4 and p.freq == "Q" else [str(i + 1) for i in range(S_)]
            z = y - np.convolve(np.pad(y, S_, mode="edge"), np.ones(S_) / S_, "same")[S_:-S_]
            f = go.Figure()
            for i in range(S_):
                f.add_box(y=z[k == i], name=nm[i], marker_color=pl.main()[0], line_width=1.6, boxpoints="outliers", hoverinfo="y")
            f.update_yaxes(title_text="Deviation from the moving average")
            R.fig(pl.finish(f, 340, False, False), f"{s}: seasonal pattern")
            yr = np.arange(len(y)) // S_
            f = go.Figure()
            for i in range(S_):
                f.add_scatter(x=p.time(c[k == i]), y=y[k == i], mode="lines", name=nm[i], line=dict(width=1.7, color=pl.resolve_colorscale(pl.S["scale"], S_ + 2)[i][1]), hovertemplate="%{y:.4g}")
            R.fig(pl.finish(f, 380, True), f"{s}: one line for each season", "Lines that cross or drift apart suggest a changing seasonal pattern.")
    R.export()


# ================================================================ long memory
def page_longmem():
    header("Long memory", "blur_on", "Between stationarity and a unit root: how fractional is the order of integration, and is the memory real or the effect of level shifts?",
           "Geweke and Porter-Hudak (1983), Robinson (1995), Shimotsu and Phillips (2005), Lo (1991), Giraitis et al. (2003), Qu (2011)", "urstat, lomodrs")
    p = panel()
    o = Opt("urlong", p)
    with st.container(border=True, key="opt_urlong"):
        v = series_opts(o, p, 3, dets=("c", "ct"), lags=False)
        c = st.columns(3)
        o.num(c[0], "bw", "Frequencies used, power of T", .65, .4, .85, step=.05, help="m = T^power. More frequencies: smaller variance, more bias from short-run dynamics.")
        o.int(c[1], "l", "Bandwidth of the rescaled range (0: automatic)", 0, 0, 100)

    def go_(cb):
        x = o.val
        L, G = series_data(p, v, x["how"], 50), np.round(np.arange(.45, .8501, .025), 3)
        O = []
        for i, (s, y, t) in enumerate(L):
            O.append((s, y, t, um.longmem(y, x["bw"], x["det"]), [um.longmem(y, g, x["det"])[0] for g in G], um.rescaled(y, x["l"] or None) + [um.qu(y)]))
            cb((i + 1) / len(L))
        return dict(O=O, G=G)
    r = run(o, go_, "Estimate")
    if not r:
        return
    O, G = r["out"]["O"], r["out"]["G"]
    R = report(o, r, "Long memory")
    t = st.tabs(["Order of integration", "Sensitivity", "Tests", "Autocorrelations and spectrum"])
    with t[0]:
        w = [(s, n, d, e, f"[{d - 1.96 * e:.3f}, {d + 1.96 * e:.3f}]", pval(2 * _sf(abs(d / e))), pval(2 * _sf(abs((d - 1) / e))), str(m)) for s, _, _, (E, m), *_ in O for n, d, e in E]
        R.table(pd.DataFrame(w, columns=["Series", "Estimator", "d", "Std. error", "95% interval", "p: d = 0", "p: d = 1", "Frequencies"]), "Order of fractional integration", "0 < d < 0.5: stationary long memory. 0.5 ≤ d < 1: not stationary, but shocks die out. d = 1: unit root.", 3)
        w = [(f"{s}: {n}", d, e) for s, _, _, (E, _m), *_ in O for n, d, e in E]
        f = pl.caterpillar([a[1] for a in w], [a[2] for a in w], [a[0] for a in w], "d", xtitle="Order of integration, with 95% interval")
        for a in (.5, 1):
            f.add_vline(x=a, line=dict(color=pl.main()[2], width=1.4, dash="dash"))
        R.fig(f, "Estimates of the order of integration")
    with t[1]:
        f = pl.lines(G, [[g[2][1] for g in q] for _, _, _, _, q, _ in O], [a[0] for a in O], "Exact local Whittle estimate of d", "Power of T that sets the number of frequencies")
        f.add_hline(y=1, line=dict(color="#8a7a5c", width=1.2, dash="dash"))
        R.fig(f, "Estimates by number of frequencies", "An estimate that falls steadily as frequencies are added points to short-run dynamics or level shifts.")
    with t[2]:
        show_tests(R, [(s, a, c) for s, _, c, _, _, h in O for a in h], "Tests of memory", "The first two have short memory as the null and suit stationary series: difference a series with a unit root first. The Qu test asks whether long memory is genuine.")
    with t[3]:
        for s, y, c, *_ in O:
            f = pl.make_subplots(1, 2, subplot_titles=["Autocorrelations", "Log periodogram"])
            z = y - y.mean()
            k = np.arange(1, min(61, len(y) // 3))
            f.add_bar(x=k, y=[z[a:] @ z[:-a] / (z @ z) for a in k], marker_color=pl.main()[0], row=1, col=1, name="", hovertemplate="%{y:.3f}<extra></extra>")
            for b in (1.96, -1.96):
                f.add_hline(y=b / np.sqrt(len(y)), line=dict(color=pl.main()[2], dash="dash", width=1.2), row=1, col=1)
            m = len(y) // 2
            lam = 2 * np.pi * np.arange(1, m + 1) / len(y)
            f.add_scatter(x=np.log(lam), y=np.log(np.abs(np.fft.fft(z)[1:m + 1]) ** 2 / (2 * np.pi * len(y))), mode="markers", marker=dict(color=pl.main()[2], size=6, opacity=.7), row=1, col=2, name="", hovertemplate="%{y:.2f}<extra></extra>")
            f.update_xaxes(title_text="Lag", row=1, col=1)
            f.update_xaxes(title_text="Log frequency", row=1, col=2)
            R.fig(pl.finish(f, 330, False, False), f"{s}: memory in time and in frequency", "Long memory: slow decay on the left, a straight downward slope near the origin on the right.")
    R.export()


def _sf(z):
    from scipy import stats
    return stats.norm.sf(z)
