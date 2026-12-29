"""Tests of a series or of the residuals of an ARMA model: joint tests of the autocorrelations, variance, normality, independence, stability."""
import numpy as np
import pandas as pd
import streamlit as st
from scipy import stats
from engine import acorr as A, arpost as Q, porte as P
from ui import plots as pl
from ui.colors import CAT
from ui.kit import advanced
from ui.report import cell, pval, peq
from .common import star
from .regkit import STARS, testtab

REJ = STARS.replace("significant", "rejected")
GR = "#8a7a5c"


def opts(o, n, s=1, name="Residual tests"):
    with advanced(name):
        c = st.columns([1, 1.3, 1.3, 1.3, 1])
        o.int(c[0], "tm", "Lags of the tests", min(max(10, min(2 * s, 24)), max(4, n // 5)), 2, max(4, n // 3))
        o.int(c[1], "tb", "Random weights, draws", 499, 99, 4999, step=100, help="For the tests that stay valid when the residuals are uncorrelated but not independent (Zhu 2016, Shao 2011, Hill and Motegi 2020).")
        o.int(c[2], "tk", "Block of the random weights", 1, 1, max(1, n // 10), help="Periods in a row that share one weight. 1 is right for GARCH-type dependence.")
        o.int(c[3], "tmc", "Monte Carlo draws", 0, 0, 1999, step=100, help="p-values from samples simulated from the fitted model and estimated again, as the R package portes does. 0 leaves them out.")
        o.int(c[4], "tdc", "Distance correlation draws", 0, 0, 999, step=100, help="Test of dependence of any kind, linear or not (Fokianos and Pitsillou 2017). 0 leaves it out.")


def compute(x, e, k=0, m=None, fit=None, s=1, cb=lambda a: None):
    """x: options; e: series or innovations; k: ARMA coefficients; m: fitted model."""
    n = len(e)
    M = int(min(x["tm"], n // 3))
    q = dict(n=n, M=M, e=e, k=k, lags=sorted({min(j, M) for j in (k + 1, k + 3, 5, 10, 12, s if s > 1 else 1, M) if min(j, M) > k}) or [M], model=m is not None, s=s)
    try:
        u, I, X = P.influence(m, M) if m is not None and not getattr(m, "frac", 0) else (None, None, None)
    except Exception:
        u = None
    if u is None:
        z = e - e.mean()
        I, X, u = z[:, None] * np.column_stack([np.r_[np.zeros(j), z[:n - j]] for j in range(1, M + 1)]) / (z @ z / n), None, e
    q["bat"] = P.battery(e, M, k, X)
    q["weak"], q["sup"], q["wband"] = P.weak(u - u.mean() if m is None else u, I, q["lags"], x["tb"], x["tk"], 1)
    q["lob"] = [(j, *P.lobato(e, j)) for j in q["lags"] if j <= 12]
    q["auto"] = A.autoq(e, M)
    q["r"], q["r2"], q["ra"] = A.acf(e, M), A.acf((e - e.mean()) ** 2, M), A.acf(np.abs(e - e.mean()), M)
    q["pr"], q["phc"] = A.durbin(q["r"]), P.partialhc(e - e.mean(), M)
    q["het"], q["xi"] = A.hetero(e, M), P.xi(e, M)
    cb(.3)
    q["var"] = Q.variance(e, np.arange(n) * 1. if fit is None else fit, sorted({1, min(4, M), min(max(s, 8), M)}), s)
    q["icss"] = Q.icss(e)
    q["norm"], q["ind"] = Q.normality(e), Q.independence(e)
    q["non"] = Q.nonlinear(e) if n >= 40 else []
    q["per"] = Q.cumper(e)
    cb(.5)
    if m is not None:
        try:
            q["stab"] = Q.stability(m)
        except Exception:
            pass
        if x["tmc"] >= 19 and k and not getattr(m, "frac", 0):
            q["mc"] = P.montecarlo(m, q["lags"], x["tmc"], 1, cb=lambda a: cb(.5 + .3 * a))
    if x["tdc"] >= 19:
        q["dc"] = P.distance(e, min(M, 15), x["tdc"], cb=lambda a: cb(.8 + .2 * a))
    return q


# ================================================================ reading
def groups(q):
    """Main tests by question: (question, list of (name, p), text when fine, text when not)."""
    B, l = q["bat"], q["M"] - 1
    what = "residuals" if q["model"] else "series"
    G = [("Autocorrelation", [(P.NAME[a], B[a][1][l]) for a in P.GROUP["Autocorrelation"] if a in B], f"The {what} show no autocorrelation.", f"The {what} are autocorrelated." + (" Try other orders." if q["model"] else "")),
         ("Autocorrelation, tests valid when the variance changes", [(P.NAME[a], B[a][1][l]) for a in P.GROUP["Valid when the variance changes"]] + [(a[0], a[2]) for a in q["weak"]] + [("Escanciano and Lobato (2009)", q["auto"][2])], "No autocorrelation, also when the variance may change.", "Autocorrelation remains even when the variance may change."),
         ("Constant variance", [(a[0], a[3]) for a in q["var"]] + [(P.NAME[a], B[a][1][l]) for a in ("ml", "wml")], "The variance is stable.", "The variance changes. Estimates stay usable with robust standard errors, but the forecast intervals may be wrong. A GARCH model or a logarithm can help."),
         ("Normal distribution", [(a[0], a[3]) for a in q["norm"]], "The distribution is close to normal.", "The distribution is not normal. Look for outliers, and use bootstrap forecast intervals."),
         ("Independence and randomness", [(a[0], a[3]) for a in q["ind"]], "The order looks random.", "The order does not look random."),
         ("Nonlinearity", [(a[0], a[3]) for a in q["non"]], "No sign of nonlinearity.", "Something nonlinear is left. A threshold or volatility model may fit better.")]
    if "stab" in q:
        G.append(("Stability over time", [(a[0], a[3]) for a in q["stab"]["rows"]], "The model is stable.", "The model changes over time. Look for breaks."))
    return [(a, [(n, float(v)) for n, v in b if v is not None and np.isfinite(v)], c, d) for a, b, c, d in G if b]


def overview(R, q, nm=""):
    d = []
    for a, b, good, bad in groups(q):
        if not b:
            continue
        r = [n for n, v in b if v < .05]
        sh = len(r) / len(b)
        i = min(b, key=lambda v: v[1])
        d.append({"Question": a, "Tests": len(b), "Rejected at 5%": len(r), "Smallest p-value": pval(i[1]), "Test with the smallest": i[0], "Reading": good if not r else bad if sh >= .4 else f"{len(r)} of {len(b)} tests reject. Weak evidence: with many tests, some reject by chance."})
    R.table(pd.DataFrame(d), f"{nm}Summary of the tests", "All the tests of the next tabs, by question.")


def diagfig(R, q, tm, nm="", outs=()):
    """Six figures of the innovations."""
    e, n, k = q["e"], q["n"], np.arange(1, q["M"] + 1)
    z = (e - e.mean()) / e.std()
    L, B, L2 = pl.main()
    f = pl.grid(2, 3, ["Standardized values over time", "Autocorrelation", "Partial autocorrelation", "Joint tests, p-values by lag", "Normal quantile plot", "Distribution"])
    f.add_scatter(x=tm, y=z, mode="lines", line=dict(color=L, width=1.4), showlegend=False, hovertemplate="%{y:.2f}<extra></extra>", row=1, col=1)
    big = np.abs(z) > 3
    f.add_scatter(x=np.asarray(tm)[big], y=z[big], mode="markers", marker=dict(size=8, color=CAT[1]), showlegend=False, hovertemplate="%{y:.2f}<extra></extra>", row=1, col=1)
    for v in (-3, 3):
        f.add_hline(y=v, line=dict(color=L2, width=1.2, dash="dash"), row=1, col=1)
    for c, (v, w) in enumerate(((q["r"], 1.96 * q["het"]["wse"]), (q["pr"], np.full(len(k), 1.96 / np.sqrt(n)))), 2):
        f.add_bar(x=k, y=v, width=.55, marker=dict(color=L), showlegend=False, hovertemplate="lag %{x}: %{y:.3f}<extra></extra>", row=1, col=c)
        for s in (-1, 1):
            f.add_scatter(x=k, y=s * w, mode="lines", line=dict(color=L2, width=1.5, dash="dash"), showlegend=False, hoverinfo="skip", row=1, col=c)
    for i, a in enumerate(("lb", "wmo", "dgp")):
        f.add_scatter(x=k, y=q["bat"][a][1], mode="lines+markers", line=dict(color=[L, CAT[3], CAT[1]][i], width=1.7), marker=dict(size=5), name=P.NAME[a], hovertemplate="%{y:.3f}", row=2, col=1)
    f.add_hline(y=.05, line=dict(color=GR, width=1.3, dash="dash"), row=2, col=1)
    f.update_yaxes(range=[-.02, 1.02], row=2, col=1)
    t = stats.norm.ppf((np.arange(1, n + 1) - .375) / (n + .25))
    f.add_scatter(x=t, y=np.sort(z), mode="markers", marker=dict(size=5, color=L, opacity=.75), showlegend=False, hovertemplate="%{x:.2f}, %{y:.2f}<extra></extra>", row=2, col=2)
    f.add_scatter(x=[t[0], t[-1]], y=[t[0], t[-1]], mode="lines", line=dict(color=L2, width=1.8), showlegend=False, hoverinfo="skip", row=2, col=2)
    f.add_histogram(x=z, histnorm="probability density", nbinsx=min(40, max(10, n // 8)), marker_color=pl.rgba(L, .4), showlegend=False, row=2, col=3)
    v = np.linspace(min(-3.6, z.min()), max(3.6, z.max()), 160)
    f.add_scatter(x=v, y=stats.norm.pdf(v), mode="lines", line=dict(color=L2, width=1.8), showlegend=False, hoverinfo="skip", row=2, col=3)
    f.update_xaxes(title_text="Lag", row=1, col=2)
    f.update_xaxes(title_text="Lag", row=1, col=3)
    f.update_xaxes(title_text="Lags included", row=2, col=1)
    f.update_xaxes(title_text="Normal quantiles", row=2, col=2)
    R.fig(pl.finish(f, 620, True, unified=False), f"{nm}Six views of the residuals" if q["model"] else f"{nm}Six views of the series", "95% bands; those of the autocorrelations allow a changing variance. Red points: beyond three standard deviations. Dashed line of the p-values: 5%.",
          data=pd.DataFrame({"Residual": e, "Standardized": z}))


def joint(R, q, nm=""):
    """Every portmanteau test: matrix by lag, heat map of the p-values, tests for uncorrelated but dependent values."""
    B, k = q["bat"], np.arange(1, q["M"] + 1)
    d, w = [], []
    lab = lambda j: f"{j} lag{'s' * (j > 1)}"
    for g, L in P.GROUP.items():
        for a in L:
            if a not in B:
                continue
            v, p = B[a]
            d.append({"Tests": g, "Test": P.NAME[a], **{lab(j): f"{cell(v[j - 1], 2)}{star(p[j - 1])} ({pval(p[j - 1])})" if np.isfinite(p[j - 1]) else "" for j in q["lags"]}})
            w.append({"Tests": g, "Test": P.NAME[a], **{f"{lab(j)}, {n}": u for j in q["lags"] for n, u in (("statistic", v[j - 1]), ("p", p[j - 1]))}})
    R.table(pd.DataFrame(d), f"{nm}Joint tests by number of lags", f"{REJ} p-values in brackets. " + (f"The laws allow for the {q['k']} estimated ARMA coefficient{'s' * (q['k'] > 1)}. " if q["k"] else "") + "Null: no autocorrelation up to that lag; for the last group, no autocorrelation of the squares.", numbers=pd.DataFrame(w))
    K = [a for L in P.GROUP.values() for a in L if a in B]
    Z = np.array([B[a][1] for a in K])
    R.fig(pl.heat(Z, k, [P.NAME[a] for a in K], "p-value", 0, 1, text=False, xtitle="Lags included", height=130 + 25 * len(K)), f"{nm}p-values of every test and lag", "Small values speak against the null. Empty: fewer lags than estimated coefficients.", data=pd.DataFrame(Z, columns=[f"Lag {i}" for i in k]).assign(Test=[P.NAME[a] for a in K]))
    rows = list(q["weak"]) + [(f"Lobato (2001), self-normalised, {lab(j)}", s, p, "no serial correlation") for j, s, p in q["lob"]]
    a, l, pv = q["auto"]
    rows.append((f"Escanciano and Lobato (2009), chooses {lab(l)}", a, pv, "no serial correlation"))
    testtab(R, rows, f"{nm}Tests that do not need independent values", f"{REJ} They stay valid when the values are uncorrelated but their variance or higher moments depend on the past.")
    if "mc" in q:
        O, N = q["mc"]
        d = pd.DataFrame([{"Test": P.NAME[a], **{lab(j): f"{cell(v[i], 2)}{star(p[i])} ({pval(p[i])})" for i, j in enumerate(q["lags"])}} for a, (v, p) in O.items()])
        R.table(d, f"{nm}Monte Carlo p-values", f"{REJ} From {N} samples of the fitted model, estimated again each time (Lin and McLeod 2006; Mahdi and McLeod 2012).")
    lim, ph = 1.96 / np.sqrt(q["n"]), q["phc"]
    f = pl.grid(1, 2, ["Autocorrelation", "Partial autocorrelation"])
    for c, (v, u) in enumerate(((q["r"], [("One lag at a time", np.full(len(k), lim), pl.main()[2], "dash"), ("Random weights", q["wband"], CAT[3], "solid"), ("All lags together", np.full(len(k), P.supband(q["n"], len(k))), CAT[4], "dot")]),
                                (ph[0], [("One lag at a time", np.full(len(k), lim), pl.main()[2], "dash"), ("Changing variance", 1.96 * ph[1], CAT[1], "solid"), ("All lags together", np.full(len(k), P.supband(q["n"], len(k))), CAT[4], "dot")])), 1):
        f.add_bar(x=k, y=v, width=.55, marker=dict(color=pl.main()[0]), showlegend=False, hovertemplate="lag %{x}: %{y:.3f}<extra></extra>", row=1, col=c)
        for n, b, co, da in u:
            for s in (1, -1):
                f.add_scatter(x=k, y=s * b, mode="lines", line=dict(color=co, width=1.7, dash=da), name=n, legendgroup=n, showlegend=s == 1 and (c == 1 or n == "Changing variance"), hoverinfo="skip", row=1, col=c)
    f.update_xaxes(title_text="Lag")
    R.fig(pl.finish(f, 390, True, unified=False), f"{nm}Four kinds of 95% bands", "The band for all lags together is crossed by chance in only 5% of the samples. The band from random weights also allows for the estimation of the model.",
          data=pd.DataFrame({"Lag": k, "Autocorrelation": q["r"], "Limit, random weights": q["wband"], "Partial": ph[0], "Standard error, changing variance": ph[1]}))


def rowtab(R, L, title, note=""):
    n = pd.DataFrame([{"Test": a[0], "Statistic": a[1], "Distribution": a[2], "p-value": a[3], "Null hypothesis": a[4]} for a in L])
    d = n.astype(object)
    d["Statistic"] = [cell(a[1], 3) + star(a[3]) for a in L]
    d["p-value"] = [pval(a[3]) if np.isfinite(a[3]) else "" for a in L]
    R.table(d, title, f"{REJ} {note}".strip(), numbers=n)


def variance(R, q, tm, lab, nm=""):
    rowtab(R, q["var"], f"{nm}Tests of a constant variance")
    k, n = np.arange(1, q["M"] + 1), q["n"]
    f = pl.grid(1, 2, ["Autocorrelation of the squares", "Autocorrelation of the absolute values"])
    for c, v in enumerate((q["r2"], q["ra"]), 1):
        f.add_bar(x=k, y=v, width=.55, marker=dict(color=pl.main()[0]), showlegend=False, hovertemplate="lag %{x}: %{y:.3f}<extra></extra>", row=1, col=c)
        for s in (-1, 1):
            f.add_hline(y=s * 1.96 / np.sqrt(n), line=dict(color=pl.main()[2], width=1.5, dash="dash"), row=1, col=c)
    f.update_xaxes(title_text="Lag")
    R.fig(pl.finish(f, 330, unified=False), f"{nm}Memory of the variance", "Dashed: 95% limits.")
    D, s, p, G, cv = q["icss"]
    f = pl.lines(tm, [G], ["Cumulated squares, centred"], "Statistic", zero=True, height=320)
    for v in (-cv, cv):
        f.add_hline(y=v, line=dict(color=pl.main()[2], width=1.6, dash="dash"))
    E = [0] + D + [n]
    R.fig(f, f"{nm}Does the variance change at some date?", "Outside the dashed lines: a change at 5% (Sansó, Aragó and Carrion 2004).")
    R.table(pd.DataFrame([{"From": lab(a), "To": lab(b - 1), "Periods": b - a, "Standard deviation": q["e"][a:b].std()} for a, b in zip(E[:-1], E[1:])]), f"{nm}Periods with the same variance", "No change found." if not D else f"{len(D)} change{'s' * (len(D) > 1)} found by the iterated search.")


def normal(R, q, nm=""):
    rowtab(R, q["norm"], f"{nm}Tests of a normal distribution", "The two tests of Bai and Ng (2005) that use the kurtosis reject too often in samples of a few hundred periods." if q["n"] < 1000 else "")
    e = q["e"]
    R.table(pd.DataFrame([{"Mean": e.mean(), "Median": np.median(e), "Standard deviation": e.std(ddof=1), "Skewness": stats.skew(e), "Kurtosis": stats.kurtosis(e, fisher=False), "Smallest": e.min(), "Largest": e.max()}]), f"{nm}Moments")


def independence(R, q, nm=""):
    rowtab(R, q["ind"], f"{nm}Tests of independence and random order", "BDS rejects somewhat too often in samples of a few hundred periods." if q["n"] < 500 else "")
    if q["non"]:
        rowtab(R, q["non"], f"{nm}Tests of nonlinearity")
    fr, U, d, p = q["per"]
    c = 1.358 / (np.sqrt(len(fr) - 1) + .2 + .68 / np.sqrt(len(fr) - 1)) if len(fr) > 1 else 1
    f = pl.lines(fr, [U, 2 * fr + c, 2 * fr - c], ["Cumulated periodogram", "95% limits", "95% limits "], "Share of the variance", "Cycles per period", colors=[pl.main()[0], pl.main()[2], pl.main()[2]], height=360)
    f.update_yaxes(range=[-.02, 1.05])
    R.fig(f, f"{nm}Cumulated periodogram", f"White noise stays between the lines. Largest distance {d:.3f}, p {peq(p)}.")
    v, se = q["xi"]
    k = np.arange(1, len(v) + 1)
    f = pl.grid(1, 2 if "dc" in q else 1, ["Rank coefficient of Chatterjee"] + (["Distance correlation"] if "dc" in q else []))
    f.add_bar(x=k, y=v, width=.55, marker=dict(color=pl.main()[0]), showlegend=False, hovertemplate="lag %{x}: %{y:.3f}<extra></extra>", row=1, col=1)
    f.add_scatter(x=k, y=1.645 * se, mode="lines", line=dict(color=pl.main()[2], width=1.6, dash="dash"), showlegend=False, hoverinfo="skip", row=1, col=1)
    if "dc" in q:
        D = q["dc"]
        j = np.arange(1, len(D["r"]) + 1)
        f.add_bar(x=j, y=D["r"], width=.55, marker=dict(color=CAT[3]), showlegend=False, hovertemplate="lag %{x}: %{y:.3f}<extra></extra>", row=1, col=2)
        f.add_scatter(x=j, y=D["band"], mode="lines", line=dict(color=pl.main()[2], width=1.6, dash="dash"), showlegend=False, hoverinfo="skip", row=1, col=2)
    f.update_xaxes(title_text="Lag")
    R.fig(pl.finish(f, 330, unified=False), f"{nm}Dependence of any kind", "Both measures also see nonlinear dependence. Above the dashed line: dependence at 5%.", data=pd.DataFrame({"Lag": k, "Coefficient": v, "Standard error": se}))
    if "dc" in q:
        R.note(f"Joint test of the distance correlations: {q['dc']['stat']:.3f}, p {peq(q['dc']['pt'])}." + (f" It uses the last {q['dc']['n']} periods." if q["dc"]["n"] < q["n"] else ""))


def stable(R, q, tm, nm=""):
    S = q["stab"]
    rowtab(R, S["rows"], f"{nm}Is the model the same over time?")
    st_ = lambda v: "***" if v > .748 else "**" if v > .47 else "*" if v > .353 else ""
    from engine.garch import NY
    k = len(S["names"])
    c = NY[min(k, 20)]
    d = pd.DataFrame([{"Coefficient": a, "Statistic": cell(v, 3) + st_(v), "10%": .353, "5%": .47, "1%": .748} for a, v in zip(S["names"], S["L"])] + [{"Coefficient": "All together", "Statistic": cell(S["J"], 3) + ("***" if S["J"] > c[2] else "**" if S["J"] > c[1] else "*" if S["J"] > c[0] else ""), "10%": c[0], "5%": c[1], "1%": c[2]}])
    R.table(d, f"{nm}Nyblom and Hansen test of constant coefficients", f"{REJ} Critical values in the last columns.", numbers=pd.DataFrame({"Coefficient": S["names"] + ["All together"], "Statistic": np.r_[S["L"], S["J"]]}))
    x = np.asarray(tm)[-len(S["cs"]):]
    f = pl.grid(1, 2, ["Cumulated sum", "Cumulated sum of the squares"])
    b = 1.358 / np.sqrt(len(x) / 2)
    for c, (v, lo, hi) in enumerate(((S["cs"], np.full(len(x), -1.358), np.full(len(x), 1.358)), (S["cq"], S["t"] - b, S["t"] + b)), 1):
        f.add_scatter(x=x, y=v, mode="lines", line=dict(color=pl.main()[0], width=2), showlegend=False, hovertemplate="%{y:.3f}<extra></extra>", row=1, col=c)
        for u in (lo, hi):
            f.add_scatter(x=x, y=u, mode="lines", line=dict(color=pl.main()[2], width=1.6, dash="dash"), showlegend=False, hoverinfo="skip", row=1, col=c)
    R.fig(pl.finish(f, 340, unified=False), f"{nm}Cumulated sums", "Outside the dashed lines: a change at 5%.")


def show(R, q, tm, lab, nm=""):
    T = ["Summary", "Autocorrelation", "Variance", "Normality", "Independence"] + (["Stability"] if "stab" in q else [])
    W = dict(zip(T, st.tabs(T)))
    with W["Summary"]:
        overview(R, q, nm)
        diagfig(R, q, tm, nm)
    with W["Autocorrelation"]:
        joint(R, q, nm)
    with W["Variance"]:
        variance(R, q, tm, lab, nm)
    with W["Normality"]:
        normal(R, q, nm)
    with W["Independence"]:
        independence(R, q, nm)
    if "stab" in q:
        with W["Stability"]:
            stable(R, q, tm, nm)
