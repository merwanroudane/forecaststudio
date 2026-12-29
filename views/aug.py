"""Tabs of the augmented ARDL page: test on the long-run coefficients, decision, five cases, equilibrium, ARCH errors, power."""
import numpy as np
import pandas as pd
import streamlit as st
from engine import ardl as A, aug as E, diag as G
from ui import plots as pl
from ui.colors import CAT
from ui.report import cell, pval
from .common import star
from .ardlpost import ROM, RJ


def theta(R, z):
    """The three tests decide with the test on the long-run coefficients when the third one is between its bounds."""
    M = z["M"]
    if not M.m or (z["x"].get("rest", "no") != "no"):
        return
    a, b = E.ftheta(M)
    q = [("Regressors" + (" and constant" if M.case == 2 else " and trend" if M.case == 4 else ""), a)] + ([("Regressors alone", b)] if b else [])
    R.table(pd.DataFrame([{"Coefficients": n, "F": cell(t["F"], 3) + star(t["p"]), "Degrees of freedom": f"{t['df']}, {M.res.df}", "p-value": pval(t["p"])} for n, t in q]), "Test on the long-run coefficients", "Stewart (2025), equation 8. It uses the ordinary F table, so it settles the third question when the F test on the regressors falls between its bounds. Read it only when the first two tests reject. " + RJ)


def _decide(M, k, z, lev, sim=None):
    from .ardl import bound, sources
    s, S = sources(M, k, sim if sim is not None else None, None, (lev,), A.simbounds(M.n, k, M.case, None, 10000, 1) if M.case in (1, 2, 4) and k <= 20 else None)
    cv = bound(S, lev, "auto", (lev,))
    return s, cv


def tab_cases(R, z, p):
    M, x = z["M"], z["x"]
    dl = float(x.get("dl", 5))
    rows, L = [], []
    word = {"coint": "Long-run relation", "none": "No relation", "open": "Undecided", "deg1": "Degenerate, regressors", "deg2": "Degenerate, dependent"}
    for c in range(1, 6):
        try:
            m = M.like(case=c, rest=None)
        except Exception:
            continue
        s, cv = _decide(m, z["k"], z, dl)
        v = A.decide(s, cv)[1] if len(cv) == 3 else ""
        a, b = E.ftheta(m)
        f = lambda k: cell(s[k], 3) + (f" [{cv[k][0]:.2f}, {cv[k][1]:.2f}]" if k in cv else "")
        rows.append({"Case": ROM[c] + (" (chosen)" if c == M.case else ""), "Joint F": f("F"), "t": f("t"), "F, regressors": f("Fx"), "F, long run": cell(a["F"], 3) + star(a["p"]), f"At {dl:g}%": word.get(v, ""), "BIC": m.ls.ic()["BIC"]})
        L.append((c, m))
    R.table(pd.DataFrame(rows), "The five cases side by side", f"Same lags and periods. In brackets: {dl:g}% bounds for I(0) and I(1). I: no constant. II: constant in the long-run relation. III: free constant. IV: free constant, trend in the relation. V: free constant and trend.")
    T = [("Yes", "Yes", "Yes", "Long-run relation. It holds whether the dependent variable is I(1) or I(0); only with I(1) series it is cointegration"),
         ("Yes", "Yes", "No", "Degenerate: the regressors have no long-run effect, and the dependent variable returns to its own mean or trend"),
         ("Yes", "No", "Yes", "Degenerate: the dependent variable does not adjust. It is I(1) and moves apart from the regressors"),
         ("No", "", "", "No relation in levels"),
         ("Yes", "Yes", "Between", "Look at the test on the long-run coefficients")]
    R.table(pd.DataFrame(T, columns=["Joint F past I(1)", "t past I(1)", "F on the regressors past I(1)", "Meaning"]), "Reading of the three tests", "Sam, McNown and Goh (2019), Stewart (2025).")
    t = p.time(z["t"])
    f = pl.grid(1, 2, ["Deviation from the long run", "Deviation and next change"])
    e = M.ect()
    e = e - e.mean() if M.case in (1, 3, 5) else e
    f.add_scatter(x=t, y=e, mode="lines", line=dict(color=pl.main()[0], width=1.8), hovertemplate="%{y:.4g}<extra></extra>", row=1, col=1)
    f.add_hline(y=0, line=dict(color="#8a7a5c", width=1), row=1, col=1)
    u, v = e[M.start - 1:-1], M.d
    f.add_scatter(x=u, y=v, mode="markers", marker=dict(size=6, color=pl.main()[0], opacity=.65), hovertemplate="%{x:.3g}, %{y:.3g}<extra></extra>", row=1, col=2)
    g = np.array([u.min(), u.max()])
    f.add_scatter(x=g, y=v.mean() + M.ls.b[0] * (g - u.mean()), mode="lines", line=dict(color=pl.main()[2], width=2.2), hoverinfo="skip", row=1, col=2)
    f.update_xaxes(title_text="Deviation, one period earlier", row=1, col=2)
    f.update_yaxes(title_text=f"Change of {M.yname}", row=1, col=2)
    R.fig(pl.finish(f, 380, unified=False), "Does the dependent variable return to the long run?", "The slope of the line on the right is the adjustment speed.")
    K = [(c, m.longrun()[:m.m]) for c, m in L]
    f = pl.grid(int(np.ceil(M.m / 3)), min(3, M.m), M.names)
    for j in range(M.m):
        f.add_scatter(x=[ROM[c] for c, _ in K], y=[r[j]["b"] for _, r in K], mode="markers", marker=dict(size=10, color=[pl.main()[2] if c == M.case else pl.main()[0] for c, _ in K]), error_y=dict(type="data", array=[min(1.96 * r[j]["se"], 1e6) for _, r in K], color="#8a7a5c", thickness=1.5, width=0), hovertemplate="%{x}: %{y:.4g}<extra></extra>", row=j // 3 + 1, col=j % 3 + 1)
        a = np.array([r[j]["b"] for _, r in K])
        q = np.median(np.abs(a - np.median(a))) + np.median([r[j]["se"] for _, r in K])
        f.update_yaxes(range=[np.median(a) - 6 * q, np.median(a) + 6 * q], row=j // 3 + 1, col=j % 3 + 1)
    f.update_xaxes(type="category", title_text="Case", row=int(np.ceil(M.m / 3)))
    R.fig(pl.finish(f, 90 + 270 * int(np.ceil(M.m / 3)), unified=False), "Long-run coefficients in the five cases, 95% intervals", "The chosen case has its own colour.")


def tab_arch(R, z, p):
    from .ardl import ST, ctab
    M, r, x = z["M"], z["arch"], z["x"]
    dl = float(x.get("dl", 5))
    s0, cv = _decide(M, z["k"], z, dl)
    q = len(r["arch"]) - 1
    R.cards({"ARCH lags": str(q), "Sum of the ARCH terms": float(r["arch"][1:].sum()), "Log likelihood": r["ll"], "Least squares": M.ls.ll})
    N = [("Joint F", "F", r["F"]), ("t on the dependent variable", "t", r["t"]), ("F on the regressors", "Fx", r["Fx"])]
    past = lambda k, v: k in cv and (v < cv[k][1] if k == "t" else v > cv[k][1])
    R.table(pd.DataFrame([{"Test": n, "Least squares": s0[k], "ARCH errors": v, f"{dl:g}%: I(0)": cv[k][0] if k in cv else np.nan, f"{dl:g}%: I(1)": cv[k][1] if k in cv else np.nan, "With ARCH errors": "Rejects" if past(k, v) else "Does not reject"} for n, k, v in N]), "The three tests with ARCH errors", "Maximum likelihood with the covariance matrix of Bollerslev and Wooldridge (1992), compared with the usual bounds.")
    d, n = ctab(M.ls.names, r["b"], r["se"], M.ls.df)
    R.table(d, "Equation with ARCH errors", ST, numbers=n)
    R.table(pd.DataFrame({"Term": ["Constant"] + [f"Squared error(-{i})" for i in range(1, q + 1)], "Estimate": r["arch"]}), "Equation of the variance")
    t = p.time(z["t"][M.start:])
    u = r["e"] / np.sqrt(r["h"])
    f = pl.grid(1, 2, ["Conditional standard deviation", "Standardised errors"])
    f.add_scatter(x=t, y=np.sqrt(r["h"]), mode="lines", line=dict(color=pl.main()[0], width=1.8), hovertemplate="%{y:.4g}<extra></extra>", row=1, col=1)
    f.add_scatter(x=t, y=u, mode="lines", line=dict(color=pl.main()[2], width=1.4), hovertemplate="%{y:.3g}<extra></extra>", row=1, col=2)
    R.fig(pl.finish(f, 340, unified=False), "Variance over time", data=pd.DataFrame({"Period": [p.tlab(a) for a in z["t"][M.start:]], "Std. deviation": np.sqrt(r["h"]), "Standardised error": u}))
    from scipy import stats
    n, v = len(u), u ** 2 - np.mean(u ** 2)
    rows = []
    for L in (1, 2, 4):
        for nm, w in (("Autocorrelation of the standardised errors", u - u.mean()), ("ARCH left in the squares", v)):
            c = np.array([w[j:] @ w[:n - j] / (w @ w) for j in range(1, L + 1)])
            Q = n * (n + 2) * np.sum(c ** 2 / (n - np.arange(1, L + 1)))
            rows.append({"Test": f"{nm}, {L} lags" if L > 1 else f"{nm}, 1 lag", "Q": cell(Q, 3) + star(stats.chi2.sf(Q, L)), "p-value": pval(stats.chi2.sf(Q, L)), "At 5%": "Problem" if stats.chi2.sf(Q, L) < .05 else "Passed"})
    jb = stats.jarque_bera(u)
    rows.append({"Test": "Jarque-Bera", "Q": cell(jb[0], 3) + star(jb[1]), "p-value": pval(jb[1]), "At 5%": "Problem" if jb[1] < .05 else "Passed"})
    R.table(pd.DataFrame(rows), "Tests of the standardised errors", RJ)


def tab_power(R, z):
    if "pwe" in z:
        st.info(z["pwe"])
        return
    P, x = z["pws"], z["x"]
    pc = lambda v: f"{100 * v:.1f}"
    R.table(pd.DataFrame([{"Periods": r["T"], "Adjustment speed": f"{r['phi']:.3g}", "Joint F": pc(r["F"]), "t": pc(r["t"]), "F, regressors, I(0) bound": pc(r["Fxl"]), "F, regressors, I(1) bound": pc(r["Fx"]), "All three": pc(r["all"]), "F, long run": pc(r["th"]), "F and t and F, long run": pc(r["thall"])} for r in P]), "How often the tests reject at 5%, in %",
            f"{P[0]['n']:,} samples for each line, made from the estimated model" + (", but with a dependent variable that is stationary and unrelated to the regressors: the first two tests should reject and the third should not." if x.get("pwn") else ". The regressors follow their own estimated process.") + " Bounds simulated for each number of periods.", numbers=pd.DataFrame(P))
    V = list(dict.fromkeys(r["phi"] for r in P))
    f = pl.grid(1, min(3, len(V)), [f"Adjustment speed {v:.3g}" for v in V[:3]])
    for i, v in enumerate(V[:3]):
        q = [r for r in P if r["phi"] == v]
        for j, (n, k) in enumerate((("Joint F", "F"), ("t", "t"), ("F on the regressors", "Fx"), ("All three", "all"), ("With the long-run test", "thall"))):
            f.add_scatter(x=[r["T"] for r in q], y=[100 * r[k] for r in q], mode="lines+markers", line=dict(color=CAT[j], width=2.2), marker=dict(size=8), name=n, legendgroup=n, showlegend=i == 0, hovertemplate="%{y:.1f}%", row=1, col=i + 1)
    f.add_hline(y=5, line=dict(color="#8a7a5c", width=1.2, dash="dash"))
    f.update_yaxes(range=[-3, 103])
    f.update_yaxes(title_text="Rejections, %", col=1)
    f.update_xaxes(title_text="Periods")
    R.fig(pl.finish(f, 400, True), "Rejections by number of periods", "Dashed: the 5% level.")
