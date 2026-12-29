"""Diagnostics of any least-squares model with lags: residuals, classical tests, bootstrap tests, joint tests, influence, collinearity."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from scipy import stats
from engine import diag as G, lsq
from engine.base import ModelError
from ui import plots as pl
from ui.colors import CAT
from ui.kit import advanced
from ui.report import cell, pval
from .common import draws_fig, star

ORDER = ["Serial correlation", "Heteroskedasticity", "Normality", "Functional form", "Stability", "Joint"]
RJ = "***, **, *: the null hypothesis is rejected at 1, 5 and 10%."


# ================================================================ options
def options(o, n, on=False):
    """Switch and settings of the bootstrap tests."""
    c = st.columns([2.2, 1, 2.6])
    b = o.tog(c[0], "db", "Bootstrap the residual tests", on, help="45 tests compared with samples made from the estimated model, so they keep their level in small samples and with lags of the dependent variable.")
    o.int(c[1], "dB", "Replications ", 499, 99, 9999, step=100, off=not b)
    if not b:
        return
    with advanced("Settings of the bootstrap tests"):
        c = st.columns([2.2, 1.6, 2, 1.2])
        d = o.sel(c[0], "dgp", "Errors of the bootstrap samples", G.DGP, help="“Suited to each test” uses wild draws for serial correlation, stability and functional form, residuals drawn at random for the tests of constant variance, and normal errors for the tests of normality.")
        o.sel(c[1], "dw", "Wild weights", G.WT, off=d not in ("auto", "wild", "fixed", "blockwild"))
        o.sel(c[2], "dft", "Rescaling of the residuals", G.FTR)
        o.int(c[3], "dblk", "Block length (0: automatic)", 0, 0, 200, off=d not in ("block", "stationary", "blockwild"))
        c = st.columns([1.5, 1, 1.1, 1.2, 1.2, 1])
        o.nums(c[0], "dlags", "Lags of the serial correlation tests", "1, 2, 4", lo=0, hi=max(6, n // 4))
        o.int(c[1], "darch", "ARCH lags", 2, 1, 24)
        o.int(c[2], "dres", "RESET, highest power", 4, 2, 6)
        o.num(c[3], "dtrim", "Trimming of the Chow tests", .15, .05, .4, step=.05)
        o.int(c[4], "dnhi", "Lags of the joint test", 1, 1, 12)
        o.int(c[5], "dseed", "Random seed ", 1, 0, 10 ** 6)
        c = st.columns([1.5, 1.9, 2.4])
        o.tog(c[0], "ddouble", "Fast double bootstrap", False, help="Davidson and MacKinnon (2007): a second sample from each bootstrap sample. Takes twice as long and is more accurate.")
        o.tog(c[1], "dcont", "Continuous p-values", False, help="Racine and MacKinnon (2007): exact for any number of replications.")
        o.tog(c[2], "dpre", "Choose the number of replications", False, help="Davidson and MacKinnon (2000): starts with 99 and doubles until every p-value is clearly above or below 5%.")


def compute(E, x, cb=None):
    """E: what the bootstrap needs (engine.diag.eq). Returns None when it is switched off."""
    if not x.get("db"):
        return None
    return G.bootdiag(E, dgp=x.get("dgp", "auto"), B=x["dB"], cb=cb, weight=x.get("dw", "rad"), ft=x.get("dft", "hc3"), block=x.get("dblk", 0), lags=[int(float(a)) for a in str(x.get("dlags", "1 2 4")).replace(",", " ").replace(";", " ").split()],
                      arch=x.get("darch", 2), trim=x.get("dtrim", .15), reset=x.get("dres", 4), nhi=x.get("dnhi", 1), seed=x.get("dseed", 1), double=x.get("ddouble", False), cont=x.get("dcont", False), pre=x.get("dpre", False))


@st.cache_data(show_spinner="Computing the tests.", max_entries=20)
def _joint(_m, sig, L, qa, par):
    m = _m
    return G.joint(m, L, qa, par), G.portmanteau(m), G.spectral(m)


@st.cache_data(show_spinner="Computing the joint tests.", max_entries=20)
def _joint2(_m, sig):
    m, K, F = _m, [], {}
    t = np.arange(1., m.n + 1)
    if m.n <= 900:
        for z, w in ((None, ""), (t, " and variance that grows"), (t[::-1], " and variance that falls")):
            for r in (.5, -.5):
                try:
                    a = G.kingevans(m, r, z)
                    K.append({"Against": ("Positive" if r > 0 else "Negative") + " autocorrelation" + w, "Statistic": a["stat"], "5% critical value": a["cv"], "p-value": a["p"]})
                except (np.linalg.LinAlgError, ValueError):
                    pass
    if (m.y > 0).all() and m.n <= 2000:
        X = m.Z[:, np.ptp(m.Z, 0) > 0]
        X = X[:, [len(np.unique(v)) > 2 for v in X.T]]
        Q = (X - X.mean(0)) ** 2 if 0 < X.shape[1] < m.n // 8 else None
        for n, l in (("the form is linear", 1.), ("the dependent variable is in logarithms", 0.)):
            try:
                F[n] = G.formjoint(m.y, m.Z, t, l, Q)
            except (np.linalg.LinAlgError, ValueError, FloatingPointError, OverflowError):
                pass
    return K, F


@st.cache_data(show_spinner="Computing the tests.", max_entries=20)
def _class(_m, sig, L, per):
    return lsq.diagnostics(_m, L, per) + G.classical(_m, L)


def sig(m):
    return (m.n, m.k, float(m.ssr), float(m.b.sum()), float(m.e[0]))


# ================================================================ figures
def pfig(names, series, title="p-value", height=None):
    """p-values of many tests as points; series: (label, values, colour)."""
    f = go.Figure()
    f.add_vrect(x0=0, x1=.05, fillcolor=pl.rgba(pl.main()[2], .13), line_width=0)
    f.add_vline(x=.05, line=dict(color=pl.main()[2], width=1.4, dash="dash"))
    for n, v, c in series:
        f.add_scatter(x=v, y=names, mode="markers", name=n, marker=dict(size=10, color=c, line=dict(color="white", width=1)), hovertemplate="%{y}: %{x:.3f}<extra>" + n + "</extra>")
    f.update_xaxes(title_text=title, range=[-.02, 1.02])
    f.update_yaxes(autorange="reversed", type="category", automargin=True)
    return pl.finish(f, height or 120 + 25 * len(names), len(series) > 1, False)


def tests(R, m, per, L):
    D = sorted(_class(m, sig(m), L, per), key=lambda a: ORDER.index(a["Group"]))
    n = pd.DataFrame(D).rename(columns={"p": "p-value", "Null": "Null hypothesis"})
    d = n.astype(object)
    d["Statistic"] = [cell(a["Statistic"], 3) + star(a["p"]) for a in D]
    d["p-value"] = [pval(a["p"]) if np.isfinite(a["p"]) else "" for a in D]
    d["At 5%"] = ["" if not np.isfinite(a["p"]) else "Problem" if a["p"] < .05 else "Passed" for a in D]
    R.table(d, "Tests of the residuals", RJ, numbers=n)
    c = [f"{k.lower()} {sum(a['p'] < .05 for a in q)} of {len(q)}" for k in ORDER if (q := [a for a in D if a["Group"] == k and np.isfinite(a["p"])])]
    st.caption("Tests that reject at 5%: " + ", ".join(c) + ". Serial correlation calls for more lags; changing variance for robust errors or the wild bootstrap; non-normal errors mostly matter in small samples.")


def boot(R, B, p, t, m, key="", off="Switch on “Bootstrap the residual tests” in the options above, then estimate the model again."):
    if B is None:
        st.info(off)
        return
    N, P = B["names"], B["p"]
    pf = B.get("pf")
    w = [j for j in range(len(N)) if np.isfinite(B["stat"][j]) and np.isfinite(P[j])]
    R.cards({"Replications": str(B["B"]), "Tests": str(len(w)), "Reject at 5%": str(int((P[w] < .05).sum())), "Periods": str(B["n"]), **({"Block length": f"{B['block']:g}"} if B["block"] > 1 else {})})
    lab = {"wild": "wild", "residual": "resampled", "normal": "normal", "fixed": "wild, fixed regressors", "sieve": "sieve", "block": "blocks", "stationary": "random blocks", "blockwild": "wild by blocks"}
    rows, num = [], []
    for j in sorted(w, key=lambda j: ORDER.index(N[j][0])):
        g, n, h, tail, *_ = N[j]
        q = pf[j] if pf is not None else P[j]
        rows.append({"Group": g, "Test": n, "Statistic": cell(B["stat"][j], 3) + star(q), "Bootstrap p": pval(P[j]), **({"Double bootstrap p": pval(pf[j])} if pf is not None else {}), "Large-sample p": pval(B["pa"][j]) if np.isfinite(B["pa"][j]) else "",
                     "5% critical value": cell(B["cv"][j][1], 3) if tail != 4 else "", "Errors": lab[B["dgp"][j]], "At 5%": "Problem" if q < .05 else "Passed", "Null hypothesis": h})
        num.append({"Group": g, "Test": n, "Statistic": B["stat"][j], "Bootstrap p": P[j], **({"Double bootstrap p": pf[j]} if pf is not None else {}), "Large-sample p": B["pa"][j], "10% cv": B["cv"][j][0], "5% cv": B["cv"][j][1], "1% cv": B["cv"][j][2], "Errors": B["dgp"][j], "Null hypothesis": h})
    R.table(pd.DataFrame(rows), "Bootstrap tests of the residuals", RJ + " Harrison-McCabe rejects for small values, the first autocorrelation for large absolute values, Durbin-Watson on both sides. The other tests reject for large values.", numbers=pd.DataFrame(num))
    k = [a["Test"] for a in num]
    f = pfig(k, [("Large samples", [a["Large-sample p"] for a in num], CAT[1]), ("Bootstrap", [a["Double bootstrap p"] if pf is not None else a["Bootstrap p"] for a in num], pl.main()[0])], height=130 + 21 * len(k))
    R.fig(f, "Bootstrap and large-sample p-values", "Shaded: below 5%. Where the two points are far apart, the large-sample test would mislead.")
    x = st.multiselect("Tests to draw", k, [a for a in (f"Breusch-Godfrey, robust to changing variance, {l} lags" for l in (4, 2)) if a in k][:1] + [a for a in ("Koenker", "Jarque-Bera") if a in k], max_selections=6, key=f"{R.key}{key}_bdraw")
    if x:
        ix = {N[j][1]: j for j in w}
        ok = lambda a: a[np.isfinite(a)]
        R.fig(draws_fig([(a if len(a) < 34 else a.split(",")[0] + ", " + a.split(",")[-1].strip(), ok(B["draws"][:, ix[a]]), B["stat"][ix[a]], B["cv"][ix[a]][1]) for a in x]), "Bootstrap distributions")
    H = len(B["acf"])
    h = np.arange(1, H + 1)
    f = go.Figure()
    pl.band(f, h, B["acfq"][0], B["acfq"][1], pl.main()[1], "95% bootstrap band", show=True)
    f.add_bar(x=h, y=B["acf"], marker_color=pl.main()[0], width=.5, name="Autocorrelation", hovertemplate="lag %{x}: %{y:.3f}<extra></extra>")
    for v in (-1.96 / np.sqrt(m.n), 1.96 / np.sqrt(m.n)):
        f.add_hline(y=v, line=dict(color=pl.main()[2], width=1.2, dash="dash"))
    f.update_xaxes(title_text="Lag")
    f.update_yaxes(title_text="Autocorrelation")
    R.fig(pl.finish(f, 340, True, False), "Autocorrelation of the residuals with bootstrap bands", "Dashed: usual limits, 1.96/√n. At short lags they are too wide when the model has lags of the dependent variable.")


def joint(R, m, key=""):
    c = st.columns([1, 1, 1, 3])
    L = c[0].number_input("Lags, serial correlation", 1, max(1, m.n // 10), 1, key=f"{R.key}{key}_jl")
    qa = c[1].number_input("Lags, ARCH", 1, max(1, m.n // 10), 1, key=f"{R.key}{key}_jq")
    ar = c[2].number_input("Order of AR errors", 1, 4, 1, key=f"{R.key}{key}_ja")
    J, P, S = _joint(m, sig(m), L, qa, ar)

    def tab(rows, title, note="", first="Test"):
        n = pd.DataFrame([{first: a["Test"], "Statistic": a["Statistic"], **({"Degrees of freedom": a["df"]} if "df" in a else {}), "p-value": a["p"]} for a in rows])
        d = n.astype(object)
        d["Statistic"], d["p-value"] = [cell(a["Statistic"], 3) + star(a["p"]) for a in rows], [pval(a["p"]) for a in rows]
        d["At 5%"] = ["Problem" if a["p"] < .05 else "Passed" for a in rows]
        R.table(d, title, note, numbers=n)
    tab(J["dir"], "Four directions together", "Lagrange multiplier statistics of Bera and Jarque (1982), Koenker form for the variance. Each joint statistic is the sum of its parts. " + RJ)
    M = J["mcp"]
    R.table(pd.DataFrame([{"Direction": a["Direction"], "Statistic": cell(a["Statistic"], 3), "χ² critical value": cell(a["cv"], 3), "Simulated critical value": cell(a["cvs"], 3), "Decision": "Problem" if a["Statistic"] > a["cvs"] else "Passed"} for a in M]),
            "Which direction fails? Each at 1.25%, so all four together at 5%", "Multiple comparison procedure of Bera and Jarque (1982). The simulated values use normal errors and the regressors of this model.", numbers=pd.DataFrame(M))
    tab(J["im"], "Information matrix tests", "White (1982), Hall (1987), with the parts of Cameron and Trivedi (1990) and Bera and Lee (1993).", "Part")
    tab(J["arch"], "ARCH and autocorrelation, each with and without the other", "Bera, Higgins and Lee (1992). The usual test of one problem is not valid when the other one is present.")
    if J["ab"]:
        a = J["ab"]
        R.note(f"With AR and ARCH errors together: AR {', '.join(f'{v:.3f}' for v in a['phi'])}, ARCH {', '.join(f'{v:.3f}' for v in a['gamma'])}. " + ("The errors have a finite variance." if a["root"] < 1 and a["gamma"].sum() < 1 else "The estimates do not give a finite variance."))
    tab(J["score"], "Bilinear terms and score tests", "Higgins and Bera (1988), Tsai (1986), Liu, Wei and Wang (2003). Bilinear errors look like ARCH errors, so the two are tested together. The scores of the autocorrelation ignore the lags of the dependent variable, which makes them cautious.")
    tab(P["rows"], f"Mean and variance together, {P['M']} lags", "Wong and Ling (2005), Velasco and Wang (2015), Mahdi (2024).")
    if S:
        tab(S, "Any remaining pattern in the mean or the variance", "Generalised spectral tests of Escanciano (2008), 299 bootstrap samples.")
    K, F = _joint2(m, sig(m))
    if K:
        n = pd.DataFrame(K)
        d = n.astype(object)
        d["Statistic"], d["5% critical value"], d["p-value"] = [cell(a["Statistic"], 4) + star(a["p-value"]) for a in K], [cell(a["5% critical value"], 4) for a in K], [pval(a["p-value"]) for a in K]
        d["At 5%"] = ["Problem" if a["p-value"] < .05 else "Passed" for a in K]
        R.table(d, "Autocorrelation and changing variance in one exact test", "King and Evans (1984), the most powerful invariant test against the named alternative. Small statistics reject. Exact for normal errors and regressors without lags of the dependent variable.", numbers=n)
    if F:
        for l, a in F.items():
            tab(a["rows"], f"Is it the functional form, or the errors? Null: {l}", f"Likelihood ratio tests with the Box-Cox power, AR(1) errors, a variance that changes with time and the squares of the regressors in one model (Savin and White 1978; Lahiri and Egy 1981; Ghali and Snow 1987). Estimates: power {a['th'][0]:.3f}, autocorrelation {a['th'][1]:.3f}, trend of the variance {a['th'][2]:.3f}. " + RJ)
    q = J["dir"][:4] + J["im"][1:4] + J["arch"][:-1] + J["score"][:1] + P["rows"][-4:] + (S[:3] if S else [])
    R.fig(pfig([a["Test"] + (" (information matrix)" if a in J["im"] else "") for a in q], [("p-value", [a["p"] for a in q], pl.main()[0])]), "p-values of the joint tests", "Shaded: below 5%.")


def outliers(R, m, p, t):
    I = G.influence(m)
    x, L, L2 = p.time(t), pl.main()[0], pl.main()[2]
    f = pl.grid(2, 2, ["Studentised residuals", "Leverage", "DFFITS", "Cook's distance"])
    for i, (k, two) in enumerate((("t", 1), ("h", 0), ("dffits", 1), ("cook", 0))):
        v, c = I[k], I["lim"][k]
        big = np.abs(v) > c
        f.add_bar(x=x, y=v, marker=dict(color=np.where(big, L2, L), line_width=0), customdata=[p.tlab(a) for a in t], hovertemplate="%{customdata}: %{y:.3g}<extra></extra>", row=i // 2 + 1, col=i % 2 + 1)
        for s in (c, -c) if two else (c,):
            f.add_hline(y=s, line=dict(color="#8a7a5c", width=1.1, dash="dash"), row=i // 2 + 1, col=i % 2 + 1)
    f.update_layout(bargap=.15)
    R.fig(pl.finish(f, 520, unified=False), "Influence of each period", "Dashed: usual limits, 2 for the residuals, 2k/n for the leverage, 2√(k/n) for DFFITS, 4/n for Cook's distance. A few periods always pass them.")
    o = np.argsort(-I["cook"])[:12]
    n = pd.DataFrame({"Period": [p.tlab(t[i]) for i in o], "Studentised residual": I["t"][o], "Outlier p, Bonferroni": I["p"][o], "Leverage": I["h"][o], "DFFITS": I["dffits"][o], "Cook's distance": I["cook"][o], "COVRATIO": I["cov"][o]})
    d = n.astype(object)
    d["Studentised residual"], d["Outlier p, Bonferroni"] = [cell(I["t"][i], 3) + star(I["p"][i]) for i in o], [pval(I["p"][i]) for i in o]
    R.table(d, "The most influential periods", "***, **, *: an outlier at 1, 5 and 10%, allowing for the number of periods. COVRATIO far from 1: the period changes the precision of the estimates.", numbers=n)


def collinear(R, m):
    if (np.ptp(m.Z, 0) > 0).sum() < 2:
        st.info("With fewer than two regressors there is no collinearity.")
        return
    C = G.collinear(m)
    v = np.array(C["vif"])
    f = go.Figure(go.Bar(x=v, y=C["names"], orientation="h", marker_color=[pl.main()[2] if a > 10 else pl.main()[0] for a in v], hovertemplate="%{y}: %{x:.2f}<extra></extra>"))
    f.add_vline(x=10, line=dict(color="#8a7a5c", width=1.2, dash="dash"))
    f.update_xaxes(title_text="Variance inflation factor", type="log" if v.max() > 60 else "linear")
    f.update_yaxes(autorange="reversed", type="category", automargin=True)
    R.fig(pl.finish(f, 110 + 26 * len(v), unified=False), "Variance inflation factors", "Dashed: 10. Lagged levels that share a long-run relation are close to collinear by nature, so large factors there are expected.")
    S = C["share"]
    nm, u = list(m.names), 6 if max(map(len, m.names)) < 16 else 4
    if len(nm) > u:          # terms in the rows, the largest indices in the columns
        k = np.argsort(-np.asarray(C["cond"], float))[:7]
        T = pd.DataFrame({"Term": ["Condition index"] + nm, **{f"No. {i + 1}": [f"{C['cond'][a]:.1f}"] + [f"{S[j][a]:.3f}" for j in range(len(nm))] for i, a in enumerate(k)}})
    else:
        T = pd.DataFrame({"Condition index": C["cond"], **{n: [f"{v:.3f}" for v in S[j]] for j, n in enumerate(nm)}})
    R.table(T, "Condition indices and shares of each variance", ("The largest indices, one in each column. " if len(nm) > u else "") + "Belsley, Kuh and Welsch (1980). An index above 30 with two or more shares above 0.5 points to the coefficients that suffer.", digits=3)


def tabs(R, m, p, t, B=None, extra=None, L=None, key="", **kw):
    """All diagnostics of one fitted regression in nested tabs. extra: function drawn under the residuals."""
    from .ardl import resid_fig
    W = st.tabs(["Residuals", "Residual tests", "Bootstrap tests", "Joint tests", "Influential periods", "Collinearity"])
    with W[0]:
        R.fig(resid_fig(p, m.e, t), "Residuals")
        if extra:
            extra()
    with W[1]:
        L = st.columns([1, 3])[0].number_input("Lags of the tests", 1, max(1, m.n // 5), L or max(1, min(4, m.n // 10)), key=f"{R.key}{key}_dl")
        tests(R, m, p.per, L)
    with W[2]:
        boot(R, B, p, t, m, key, **kw)
    with W[3]:
        if m.k < 2 or m.n < 25:
            st.info("The joint tests need at least 25 periods.")
        else:
            joint(R, m, key)
    with W[4]:
        outliers(R, m, p, t)
    with W[5]:
        collinear(R, m)
