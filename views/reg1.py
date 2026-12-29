"""Ordinary regression with all its diagnostics; Box-Cox transformations and rival models."""
import re
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from scipy import stats
from engine import diag as G, lsq, post as PE, reg as E, tse
from engine.base import ModelError
from ui import plots as pl
from ui.colors import CAT
from ui.kit import Opt, header, panel, report, run
from ui.report import cell, pval, peq
from . import diagtabs as dg
from .ardl import stab
from .ardlpost import chow
from .common import star
from .qhelp import look, maps
from .regkit import STARS, ctab, coeftab, data, fitfig, fixed, order, testtab, yx

EST = {"ols": "Least squares", "pw": "Prais-Winsten, AR(1) errors", "co": "Cochrane-Orcutt, AR(1) errors", "hl": "Hildreth-Lu, AR(1) errors", "ml": "Maximum likelihood, AR(1) errors"}
SE = {"ols": "Usual", "hc1": "Robust to changing variance (HC1)", "hc3": "Robust, small samples (HC3)", "hac": "Robust to autocorrelation too (HAC)", "ewc": "Equal-weighted cosines", "fixb": "Bartlett, fixed-b critical values"}


def _infer(m, x):
    """Standard errors, p-values and half widths of the 95% interval for the chosen method."""
    v, n = x["vce"], m.n
    c = stats.t.ppf(.975, m.df)
    if v in ("ols", "hc1", "hc3"):
        V = m.cov(v)
        se = np.sqrt(np.diag(V))
        return V, se, 2 * stats.t.sf(np.abs(m.b / se), m.df), c, ""
    u = m.Z * m.e[:, None]
    a = n / (n - m.k)
    if v == "hac":
        S, b = E.lrcov(u, x["ker"], x["bwn"] if x["bwm"] == "typed" else None, x["bwm"] if x["bwm"] != "typed" else "andrews", x["prew"])
        V = a * E._sand(m, S)
        se = np.sqrt(np.diag(V))
        return V, se, 2 * stats.t.sf(np.abs(m.b / se), m.df), c, f"{E.KER[x['ker']]} kernel, bandwidth {b:.2f}" + (", prewhitened" if x["prew"] else "") + "."
    if v == "ewc":
        S, B = E.ewc(u)
        V = a * E._sand(m, S)
        se = np.sqrt(np.diag(V))
        return V, se, 2 * stats.t.sf(np.abs(m.b / se), B), stats.t.ppf(.975, B), f"Lazarus, Lewis, Stock and Watson (2018): {B} cosine terms, t distribution with {B} degrees of freedom."
    s = max(1.3 * np.sqrt(n), 2)
    S, _ = E.lrcov(u, "bartlett", s)
    V = E._sand(m, S)
    se = np.sqrt(np.diag(V))
    D = E.fixedb("bartlett", s / n)
    return V, se, np.array([(np.sum(D >= t) + 1) / (len(D) + 1) for t in np.abs(m.b / se)]), float(np.quantile(D, .95)), f"Kiefer and Vogelsang (2005): bandwidth {s:.1f}, simulated critical values."


def page_reg():
    header("Linear regression", "linear_scale", "Ordinary regression for time series with everything around it: lags, dummies, twelve kinds of standard errors, autoregressive errors, more than fifty tests of the residuals with bootstrap versions, stability, influence, and what each regressor explains.",
           "Newey and West (1987, 1994); Andrews (1991); Kiefer and Vogelsang (2005); Lazarus, Lewis, Stock and Watson (2018); MacKinnon and White (1985); Cumby and Huizinga (1992)", "regress, newey, prais, estat")
    p = panel()
    o = Opt("reg", p)
    with st.container(border=True, key="opt_reg"):
        y, xs = yx(o, p, need=0, mx=12)
        c = st.columns([1.2, 1.3, 1.6, 2.2])
        o.int(c[0], "py", "Lags of the dependent variable", 0, 0, 24)
        o.text(c[1], "qx", "Lags of the regressors", "0", help="One number for all, or one for each regressor in order: 0, 2, 1. A 2 keeps the current value and adds two lags.")
        o.sel(c[2], "est", "Estimator", EST)
        v = o.sel(c[3], "vce", "Standard errors", SE)
        if v == "hac":
            c = st.columns([1.5, 1.7, 1, 1.4])
            o.sel(c[0], "ker", "Kernel", E.KER)
            b = o.sel(c[1], "bwm", "Bandwidth", {"andrews": "Automatic, Andrews (1991)", "nw": "Automatic, Newey-West (1994)", "typed": "Typed by me"})
            o.num(c[2], "bwn", "Bandwidth value", 5., 1., 500., off=b != "typed", help="With the Bartlett kernel, a bandwidth of 5 uses 4 lags.")
            o.tog(c[3], "prew", "Prewhitening", False, help="Andrews and Monahan (1992).")
        fixed(o, p, [y] + xs)
        dg.options(o, 200)

    def go_(cb):
        x = o.val
        k = len(x["x"])
        D, t, N, F, Fn = data(p, x, [x["y"]] + list(x["x"]))
        try:
            q = [int(float(a)) for a in x["qx"].replace(",", " ").replace(";", " ").split()]
        except ValueError:
            raise ModelError("Lags of the regressors: type whole numbers.") from None
        q = q * k if len(q) == 1 else q
        if len(q) != k or (q and (min(q) < 0 or max(q) > 24)):
            raise ModelError(f"Lags of the regressors: type one number, or {k} numbers between 0 and 24.")
        if not k and not F.shape[1] and not x["py"]:
            raise ModelError("The equation is empty. Choose a regressor, a constant or a lag.")
        Z, nm, g = tse.design(D[:, 0], D[:, 1:], N[0], N[1:], x["py"], q, F, Fn)
        ok = np.isfinite(Z).all(1)
        at = np.flatnonzero(ok)
        m = lsq.LS(D[ok, 0], Z[ok], nm)
        z = dict(D=D, t=t, N=N, at=at, m=m, g=g, pre=PE.orders(N, D))
        if x["est"] != "ols":
            z["ar"] = E.arerr(m, x["est"])
        z["bd"] = dg.compute(G.plain(m, D[:at[0], 0], {j: i for i, j in enumerate(g["y"], 1)}), x, cb)
        return z
    r = run(o, go_, "Estimate the regression")
    if not r:
        return
    z, x = r["out"], r["val"]
    m0, t = z["m"], z["t"]
    m = z["ar"]["m"] if "ar" in z else m0
    tm = t[z["at"]]
    ta = tm[m0.n - m.n:]
    R = report(o, r, "Linear regression")
    V, se, pv, cq, note = _infer(m, x)
    ic = m0.ic()
    c0 = "Constant" in m.names
    j = [i for i, n in enumerate(m.names) if n != "Constant"]
    e0 = m0.y - m0.Z @ m.b
    R.cards({"Periods": str(m.n), "R²": cell(m0.r2 if "ar" not in z else 1 - e0 @ e0 / np.sum((m0.y - m0.y.mean()) ** 2), 4), "Adjusted R²": cell(m0.ar2, 4), "Residual standard error": cell(np.sqrt(m.s2), 4), "Durbin-Watson": cell(np.sum(np.diff(m.e) ** 2) / m.ssr, 3), "AIC": cell(ic["AIC"], 2), "BIC": cell(ic["BIC"], 2),
             **({"ρ of the errors": cell(z["ar"]["rho"], 3)} if "ar" in z else {})})
    if any(q["order"] == 1 for q in z["pre"][:1]) and not x["py"] and np.sum(np.diff(m0.e) ** 2) / m0.ssr < m0.r2:
        R.note("The Durbin-Watson statistic is below the R² and the dependent variable looks integrated: this may be a spurious regression (Granger and Newbold 1974). Test for cointegration, or use differences.", "warning")
    T = ["Estimates", "Standard errors compared", "Other estimators", "Instruments", "What explains", "Residual tests", "Stability", "Restrictions", "Forecasts", "Order of integration"]
    W = dict(zip(T, st.tabs(T)))
    with W["Estimates"]:
        A, B = ctab(m.names, m.b, se, df=m.df, p=pv)
        A["95% interval"] = [f"[{cell(b - cq * s, 4)}, {cell(b + cq * s, 4)}]" for b, s in zip(m.b, se)]
        B["Lower"], B["Upper"] = m.b - cq * se, m.b + cq * se
        R.table(A, EST[x["est"]], f"{STARS} Standard errors: {SE[x['vce']].lower()}. {note} {m.n} periods, {p.tlab(ta[0])} to {p.tlab(ta[-1])}.", numbers=B)
        if j:
            RR = m.pick(j)
            w = float(m.b[j] @ np.linalg.solve(V[np.ix_(j, j)], m.b[j])) / len(j)
            st.caption(f"All coefficients except the constant are zero: F({len(j)}, {m.df}) = {w:.3f}, p {peq(stats.f.sf(w, len(j), m.df))}.")
        if "ar" in z:
            a = z["ar"]
            rows = [(EST[k], q["rho"], q["dw"], *q["m"].b) for k in ("pw", "co", "hl", "ml") for q in [E.arerr(m0, k)]]
            R.table(pd.DataFrame([("Least squares", np.nan, np.sum(np.diff(m0.e) ** 2) / m0.ssr, *m0.b)] + rows, columns=["Estimator", "ρ", "Durbin-Watson"] + m0.names), "Estimators with autoregressive errors side by side", "When they differ much, or ρ is close to one, the levels are probably not cointegrated: use differences or an error correction model.")
        fit = m0.Z @ m.b
        R.fig(fitfig(p, tm, m0.y, fit, z["N"][0]), "Observed and fitted values", data=pd.DataFrame({"Period": [p.tlab(a) for a in tm], "Observed": m0.y, "Fitted": fit, "Residual": m0.y - fit}))
        if j:
            q = [i for i in j if se[i] > 0][:14]
            f = go.Figure(go.Scatter(x=m.b[q] * m.Z[:, q].std(0) / m.y.std(), y=[m.names[i] for i in q], mode="markers", marker=dict(size=10, color=pl.main()[0]), error_x=dict(type="data", array=cq * se[q] * m.Z[:, q].std(0) / m.y.std(), color=pl.main()[2], thickness=2), hovertemplate="%{y}: %{x:.3f}<extra></extra>"))
            f.add_vline(x=0, line=dict(color="#8a7a5c", width=1, dash="dash"))
            f.update_xaxes(title_text="Standard deviations of the dependent variable for one standard deviation of the regressor")
            f.update_yaxes(autorange="reversed", type="category", automargin=True)
            R.fig(pl.finish(f, 130 + 30 * len(q), unified=False), "Standardised coefficients, 95% intervals")
    with W["Standard errors compared"]:
        q = E.many(m)
        nm = m.names[:8]
        R.table(pd.DataFrame([{"Method": a, **{n: cell(s[i], 4) + star(pq[i]) for i, n in enumerate(nm)}, "Settings": k} for a, s, pq, k in q]), "Standard error of each coefficient under twelve assumptions", "Stars: the coefficient is significant at 1, 5 or 10% with this method. If the stars change much from line to line, the conclusion depends on the assumption.",
                numbers=pd.DataFrame([{"Method": a, "Coefficient": n, "Standard error": s[i], "p-value": pq[i], "Settings": k} for a, s, pq, k in q for i, n in enumerate(m.names)]))
        i = st.selectbox("Coefficient to draw", m.names, min(1, m.k - 1), key=o.k("ci"))
        i = m.names.index(i)
        f = go.Figure(go.Scatter(x=[m.b[i]] * len(q), y=[a[0] for a in q], mode="markers", marker=dict(size=9, color=[pl.main()[0] if a[2][i] < .05 else "#a89a7c" for a in q]), error_x=dict(type="data", array=[1.96 * a[1][i] for a in q], color="#8a7a5c", thickness=2), hovertemplate="%{y}: %{x:.4g} ± %{error_x.array:.4g}<extra></extra>"))
        f.add_vline(x=0, line=dict(color="#8a7a5c", width=1, dash="dash"))
        f.update_yaxes(autorange="reversed", type="category", automargin=True)
        f.update_xaxes(title_text=f"Coefficient of {m.names[i]}, ± 1.96 standard errors")
        R.fig(pl.finish(f, 420, unified=False), "The same coefficient with each kind of standard error", "Grey points: not significant at 5%.")
        a = E.cumby(m0, 0, min(8, m0.n // 8))
        R.table(pd.DataFrame([{"Lags": str(b) if a_ == b else f"{a_} to {b}", "Statistic": cell(s, 3) + star(pq), "p-value": pval(pq)} for a_, b, s, pq in a]), "Autocorrelation of the residuals, robust to changing variance", "Cumby and Huizinga (1992), valid with lags of the dependent variable. The last significant lag suggests how many lags the HAC standard errors need.", numbers=pd.DataFrame(a, columns=["From", "To", "Statistic", "p-value"]))
    with W["Other estimators"]:
        others(R, m0, p, tm, x)
    with W["Instruments"]:
        instr(o, R, z, m0, p, tm, x)
    with W["What explains"]:
        gr = {}
        for v, ix in z["g"].items():
            if v == "fix":
                for i in ix:
                    if m0.names[i] != "Constant" and not m0.names[i].startswith("Season"):
                        gr[m0.names[i]] = [i]
                s = [i for i in ix if m0.names[i].startswith("Season")]
                if s:
                    gr["Seasons"] = s
            elif len(ix):
                gr[f"{z['N'][0]}, lags" if v == "y" else v] = list(ix)
        q = E.shares(m0, gr) if gr else None
        if q:
            s, a, b = q
            R.table(pd.DataFrame([{"Regressor": n, "Average share": f"{100 * v:.2f}%", "Share of the explained part": f"{100 * v / max(b - a, 1e-12):.1f}%", "Entered first": f"{100 * u:.2f}%", "Entered last": f"{100 * w:.2f}%"} for n, v, u, w in s]), "What each regressor adds to the R²", f"The average runs over all orders of entry (Lindeman, Merenda and Gold 1980; Shapley value) and adds up to the R² of {b:.4f}. Entered last is the part that no other regressor can explain.", numbers=pd.DataFrame(s, columns=["Regressor", "Average", "First", "Last"]))
            st.caption("Intervals, other methods, dominance and shares over time: page Relative importance. Search among many regressors: page Choosing the regressors.")
            R.fig(pl.bars([a_[0] for a_ in s], [[100 * a_[1] for a_ in s], [100 * a_[2] for a_ in s], [100 * a_[3] for a_ in s]], "% of the variance", names=["Average over orders", "Entered first", "Entered last"]), "Shares of the explained variance")
        elif gr:
            st.info("The shares are computed for at most ten regressors.")
        if j:
            q = j[:9]
            f = pl.grid(-(-len(q) // 3), min(3, len(q)), [m0.names[i] for i in q])
            for a, i in enumerate(q):
                u, v = E.partialplot(m0, i)
                ro, co = a // 3 + 1, a % 3 + 1
                f.add_scatter(x=u, y=v, mode="markers", marker=dict(size=5, color=pl.main()[0], opacity=.65), customdata=[p.tlab(b) for b in tm], hovertemplate="%{customdata}<extra></extra>", row=ro, col=co)
                g = np.array([u.min(), u.max()])
                f.add_scatter(x=g, y=g * m0.b[i], mode="lines", line=dict(color=pl.main()[2], width=2.2), hoverinfo="skip", row=ro, col=co)
            f.update_yaxes(title_text=z["N"][0], col=1)
            R.fig(pl.finish(f, 90 + 250 * -(-len(q) // 3), unified=False), "Partial regression plots", "Both variables after the other regressors are taken out. The slope of each line is the coefficient of the regression.")
            C = m0.Z[:, j] * m0.b[j]
            C = C - C.mean(0)
            R.fig(pl.histdec(p.time(tm), [C[:, i] for i in range(min(8, len(j)))], [m0.names[i] for i in j[:8]], m0.y - m0.y.mean()), "Contribution of each regressor, period by period", "Bars: coefficient times the deviation of the regressor from its mean. Line: the dependent variable less its mean.")
    with W["Residual tests"]:
        dg.tabs(R, m0, p, tm, z["bd"])
    with W["Stability"]:
        stab(R, m0, p, tm)
        w = st.slider("Length of the moving window", max(m0.k + 5, 10), max(m0.k + 6, 11, m0.n - 1), int(np.clip(.35 * m0.n, max(m0.k + 5, 10), m0.n - 1)), key=o.k("rw"))
        Br, Sr = lsq.rolling(m0, w)
        q = list(range(min(9, m0.k)))
        R.fig(pl.panels(p.time(tm)[w - 1:], [Br[w - 1:, i] for i in q], [m0.names[i] for i in q], bands=[(Br[w - 1:, i] - 1.96 * Sr[w - 1:, i], Br[w - 1:, i] + 1.96 * Sr[w - 1:, i]) for i in q]), f"Coefficients in moving windows of {w} periods, 95% bands")
    with W["Restrictions"]:
        restrictions(o, R, m, V, cq)
    with W["Forecasts"]:
        forecasts(o, R, z, m0, p, tm)
    with W["Order of integration"]:
        order(R, z, p, z["N"], z["D"], t)
    R.export()


def others(R, m, p, tm, x):
    q = E.alternatives(LSV(m, x))
    nm = m.names
    R.table(pd.DataFrame([{"Estimator": a, **{n: f"{cell(b[i], 4)}{star(2 * stats.t.sf(abs(b[i] / s[i]), m.df)) if s[i] > 0 else ''} ({cell(s[i], 4)})" for i, n in enumerate(nm[:7])}, "Note": k} for a, (b, s, k, _) in q.items()]), "The same equation by other estimators", f"Standard errors in brackets. {STARS} When the robust estimators differ much from least squares, a few periods drive the result; when ridge differs much, the regressors are close to collinear.",
            numbers=pd.DataFrame([{"Estimator": a, "Coefficient": n, "Estimate": b[i], "Standard error": s[i]} for a, (b, s, _, _) in q.items() for i, n in enumerate(nm)]))
    j = [i for i, n in enumerate(nm) if n != "Constant"][:6]
    if j:
        f = pl.grid(-(-len(j) // 3), min(3, len(j)), [nm[i] for i in j])
        for a, i in enumerate(j):
            L = list(q)
            f.add_scatter(x=[q[k][0][i] for k in L], y=[k.split(",")[0].split(" (")[0] for k in L], mode="markers", marker=dict(size=9, color=[CAT[c % len(CAT)] for c in range(len(L))]), error_x=dict(type="data", array=[1.96 * q[k][1][i] for k in L], color="#8a7a5c", thickness=1.7), showlegend=False, hovertemplate="%{y}: %{x:.4g}<extra></extra>", row=a // 3 + 1, col=a % 3 + 1)
        f.update_yaxes(autorange="reversed", type="category", automargin=True)
        for a in range(len(j)):
            if a % 3:
                f.update_yaxes(showticklabels=False, row=a // 3 + 1, col=a % 3 + 1)
        R.fig(pl.finish(f, 100 + 230 * -(-len(j) // 3), unified=False), "Estimates by estimator, 95% intervals")
    w = {a: v[3] for a, v in q.items() if v[3] is not None}
    if w:
        f = pl.lines(p.time(tm), list(w.values()), [a.split(",")[0] for a in w], "Weight of the period", height=330)
        R.fig(f, "How much does each period count?", "One: full weight. The robust estimators give little weight to unusual periods, the weighted one to periods with a large variance.")
        b = w.get("Tukey bisquare, robust to outliers")
        if b is not None and (b < .5).any():
            i = np.argsort(b)[:12]
            i = i[b[i] < .5]
            R.table(pd.DataFrame({"Period": [p.tlab(tm[k]) for k in i], "Weight": b[i], "Residual of least squares": m.e[i], "In standard errors": m.e[i] / np.sqrt(m.s2)}), "Periods with little weight in the robust estimate")


def LSV(m, x):
    """The regression with the standard errors that are nearest to the chosen ones."""
    v = x["vce"]
    return m if v == "ols" else lsq.LS(m.y, m.Z, m.names, v if v in ("hc1", "hc3") else "hac")


def instr(o, R, z, m, p, tm, x):
    N = z["N"]
    if len(N) < 2:
        st.info("This tab needs at least one regressor.")
        return
    st.caption("Use instruments when a regressor reacts to the dependent variable in the same period, or is measured with error. Past values are common instruments; they must not enter the equation themselves.")
    c = st.columns([2, 2, 1.1, 1.1])
    en = c[0].multiselect("Regressors that may be endogenous", N[1:], N[1:2], key=o.k("ive"))
    ot = c[1].multiselect("Other series as instruments", [v for v in p.vars if v not in [x["y"]] + list(x["x"])], [], key=o.k("ivo"))
    l1 = c[2].number_input("First lag", 0, 24, 1, key=o.k("ivl"), help="Lags of the endogenous regressors start here. Values that are already in the equation are skipped.")
    l2 = c[3].number_input("Last lag", 0, 24, 2, key=o.k("ivm"))
    if not en or l2 < l1:
        st.info("Choose at least one regressor and a last lag not below the first.")
        return
    try:
        D, at = z["D"], z["at"]
        I, In = [], []
        lag = lambda v, j: np.r_[np.full(j, np.nan), v[:len(v) - j]]
        for v in en:
            for j in range(int(l1), int(l2) + 1):
                n = v if j == 0 else f"{v}(-{j})"
                if n not in m.names:
                    I.append(lag(D[:, N.index(v)], j)[at])
                    In.append(n)
        if ot:
            A, t2, N2, *_ = data(p, dict(x, fix=[], dums={}, seas=False), ot)
            pos = {int(a): i for i, a in enumerate(t2)}
            for k, v in enumerate(N2):
                a = np.array([A[pos[int(b)], k] if int(b) in pos else np.nan for b in z["t"]])
                for j in range(int(l1), int(l2) + 1):
                    I.append(lag(a, j)[at])
                    In.append(v if j == 0 else f"{v}(-{j})")
        if not I:
            st.info("No instrument is left. Choose later lags or another series.")
            return
        I = np.column_stack(I)
        ok = np.isfinite(I).all(1)
        v = x["vce"] if x["vce"] in ("ols", "hc1", "hc3") else "hac"
        ei = [i for i, n in enumerate(m.names) if n in en]
        if not ei:
            st.info("The current value of these regressors is not in the equation.")
            return
        q = E.instruments(m.y[ok], m.Z[ok], ei, I[ok], m.names, v)
    except (ModelError, np.linalg.LinAlgError) as e:
        st.error(str(e))
        return
    a, b = q["m"], q["ols"]
    st.caption(f"Instruments: {', '.join(In)}. {int(ok.sum())} periods.")
    R.table(pd.DataFrame([{"Term": n, "Instruments": cell(a.b[i], 4) + star(a.p[i]), "Standard error": cell(a.se[i], 4), "Least squares": cell(b.b[i], 4) + star(b.p[i]), "Standard error ": cell(b.se[i], 4)} for i, n in enumerate(m.names)]), "Two-stage least squares against least squares", STARS)
    R.table(pd.DataFrame([{"Regressor": n, "F of the instruments": cell(F, 2) + star(pv), "p-value": pval(pv), "Partial R²": r2, "Reading": "Strong enough" if F > 10 else "Weak"} for n, F, pv, r2 in q["first"]]), "First stage: are the instruments strong?", "Staiger and Stock (1997): F above 10 for one endogenous regressor. With weak instruments the estimates lean towards least squares and the usual intervals are wrong; use the Anderson-Rubin test.")
    testtab(R, q["tests"], "Tests of the instruments", STARS.replace("significant", "rejected") + " Wu (1973), Hausman (1978), Anderson and Rubin (1949), Sargan (1958), Hansen (1982).")
    i = ei[0]
    f = go.Figure()
    for k, (n, s) in enumerate((("Least squares", b), ("Instruments", a))):
        g = np.linspace(min(a.b[i] - 4 * a.se[i], b.b[i] - 4 * b.se[i]), max(a.b[i] + 4 * a.se[i], b.b[i] + 4 * b.se[i]), 300)
        f.add_scatter(x=g, y=stats.norm.pdf(g, s.b[i], s.se[i]), mode="lines", fill="tozeroy", line=dict(color=CAT[k], width=2), fillcolor=pl.rgba(CAT[k], .2), name=n, hovertemplate="%{x:.4g}")
    f.add_vline(x=0, line=dict(color="#8a7a5c", width=1.2, dash="dash"))
    f.update_xaxes(title_text=f"Coefficient of {m.names[i]}")
    f.update_yaxes(title_text="Density", showticklabels=False)
    R.fig(pl.finish(f, 330, True, False), "Where the two estimators put the coefficient", "Large-sample distributions of the two estimates. Two peaks far apart: the choice matters.")


def restrictions(o, R, m, V, cq):
    st.caption("Coefficients: " + "; ".join(f"b{i + 1} = {n}" for i, n in enumerate(m.names)) + ".")
    s = st.text_input("Restrictions, separated by commas", f"b{min(2, m.k)} = 0", key=o.k("rs"), help="Examples: b2 = 0, b3 = 0 (tested together); b2 + b3 = 1; b2 - 2*b3 = 0.")
    L, q = [], []
    try:
        for a in filter(None, (v.strip() for v in s.split(","))):
            l, r = a.split("=")
            h, c = np.zeros(m.k), 0.
            for sg, side in ((1, l), (-1, r)):
                side = side.replace(" ", "")
                u = re.findall(r"([+-]?)(?:(\d*\.?\d+)\*?)?(b\d+)?", side)
                if "".join(x + y + z for x, y, z in u).replace("*", "") != side.replace("*", ""):
                    raise ValueError
                for x, y, b in u:
                    if not (y or b):
                        continue
                    v = sg * (-1 if x == "-" else 1) * (float(y) if y else 1.)
                    if b:
                        h[int(b[1:]) - 1] += v
                    else:
                        c -= v
            L.append(h)
            q.append(c)
        L, q = np.array(L), np.array(q)
        if np.linalg.matrix_rank(L) < len(L):
            st.error("The restrictions repeat each other or name no coefficient.")
            return
    except (ValueError, IndexError):
        st.error("Write restrictions like b2 + b3 = 1, b4 = 0.")
        return
    d = L @ m.b - q
    C = L @ V @ L.T
    F = float(d @ np.linalg.solve(C, d)) / len(q)
    testtab(R, [(s, F, float(stats.f.sf(F, len(q), m.df)), "the restrictions hold")], "Test of the restrictions", f"F({len(q)}, {m.df}) with the standard errors chosen above.", "Restrictions")
    se = np.sqrt(np.diag(C))
    R.table(pd.DataFrame({"Left side less right side": [a.strip() for a in s.split(",") if a.strip()], "Estimate": d, "Standard error": se, "95% interval": [f"[{cell(a - cq * b, 4)}, {cell(a + cq * b, 4)}]" for a, b in zip(d, se)]}), "Each combination of coefficients")


def forecasts(o, R, z, m, p, tm):
    H = st.slider("Periods left out at the end", 1, max(2, min(m.n // 3, 60)), max(1, min(12, m.n // 6)), key=o.k("fh"))
    n = m.n - H
    if n <= m.k + 3:
        st.info("Too few periods remain for the estimation.")
        return
    q = lsq.LS(m.y[:n], m.Z[:n], m.names) if np.linalg.matrix_rank(m.Z[:n]) == m.k else None
    if q is None:
        st.info("Without these periods some terms of the equation do not vary. Choose fewer periods.")
        return
    f = m.Z[n:] @ q.b
    s = np.sqrt(q.s2 * (1 + np.einsum("ij,jk,ik->i", m.Z[n:], q.P, m.Z[n:])))
    c = stats.t.ppf(.975, q.df)
    e = m.y[n:] - f
    one = np.array([m.y[i] - m.Z[i] @ np.linalg.lstsq(m.Z[:i], m.y[:i], rcond=None)[0] for i in range(n, m.n)])
    y0 = m.y[n - 1:m.n - 1]
    nv = m.y[n:] - y0
    k = max(0, n - 60)
    x = p.time(tm)
    R.fig(pl.fan(x[k:n], m.y[k:n], x[n:], [(f - c * s, f + c * s, "95% interval")], f, m.y[n:], ytitle=z["N"][0], centername="Forecast"), "Forecasts of the periods left out", "The regressors take their observed values, also the lags of the dependent variable. The interval assumes normal errors.")
    F = float((m.ssr - q.ssr) / H / (q.ssr / q.df))
    a = lambda v: (np.mean(v), np.mean(np.abs(v)), np.sqrt(np.mean(v ** 2)), 100 * np.mean(np.abs(v / m.y[n:])) if (m.y[n:] != 0).all() else np.nan)
    U = np.sqrt(np.mean(e ** 2)) / max(np.sqrt(np.mean(nv ** 2)), 1e-300)
    R.table(pd.DataFrame([("Coefficients of the shorter sample", *a(e)), ("Coefficients updated every period", *a(one)), ("Last value repeated", *a(nv))], columns=["Forecast", "Mean error", "Mean absolute error", "Root mean squared error", "Mean absolute % error"]), "Accuracy", f"Theil's U against the last value: {U:.3f}, below one is better. Chow forecast test: F({H}, {q.df}) = {F:.3f}, p {peq(stats.f.sf(F, H, q.df))}; the null hypothesis is that the coefficients did not change.")


# ================================================================ transformations and rival models
KD = {"lhs": "Dependent variable", "rhs": "Regressors", "same": "Both, one power", "both": "Both, two powers"}


def page_rival():
    header("Box-Cox and rival models", "balance", "Two questions about the form of a regression. Which power of the variables fits best: levels, logarithms or something between? And which of two sets of regressors is right, when neither contains the other?",
           "Box and Cox (1964); MacKinnon, White and Davidson (1983); Bera and McAleer (1989); Davidson and MacKinnon (1981); Cox (1961); Pesaran (1974); Vuong (1989); Clarke (2007)", "boxcox")
    p = panel()
    o = Opt("riv", p)
    with st.container(border=True, key="opt_riv"):
        c = st.columns([1.3, 2.2, 2.2, 1.5])
        y = o.sel(c[0], "y", "Dependent variable", p.vars)
        pool = [v for v in p.vars if v != y]
        a = o.multi(c[1], "x", "Regressors of model 1", pool, pool[:2], mx=8)
        b = o.multi(c[2], "x2", "Regressors of model 2", pool, pool[2:4], mx=8, help="May share some regressors with model 1. Leave it empty to look only at the powers.")
        o.sel(c[3], "how", "Series enter as", {"lev": "As they are", "ln": "Logarithms", "d": "First differences", "dln": "Growth rates (change in logs × 100)"})
        c = st.columns([1.6, 1, 1, 3])
        o.int(c[0], "py", "Lags of the dependent variable in both", 0, 0, 12)
        o.int(c[1], "B", "Bootstrap", 999, 0, 9999, step=100)
        o.int(c[2], "seed", "Random seed", 1, 0, 10 ** 6)
        fixed(o, p, [y] + a + b)
        if not a:
            st.warning("Choose the regressors of model 1.")
            st.stop()

    def go_(cb):
        x = o.val
        a, b = list(x["x"]), list(x["x2"])
        un = list(dict.fromkeys(a + b))
        D, t, N, F, Fn = data(p, x, [x["y"]] + un)
        L = tse.lagm(D[:, 0], x["py"])
        F = np.column_stack([F, L])[x["py"]:]
        D, t = D[x["py"]:], t[x["py"]:]
        X, Z = D[:, [1 + un.index(v) for v in a]], D[:, [1 + un.index(v) for v in b]]
        z = dict(D=D, t=t, N=N, na=[N[1 + un.index(v)] for v in a], nb=[N[1 + un.index(v)] for v in b], bc={}, msg=[], F=F, Fn=Fn + [f"{N[0]}(-{j})" for j in range(1, x["py"] + 1)])
        for k in KD:
            try:
                z["bc"][k] = E.boxcox(D[:, 0], X, F, k)
            except ModelError as e:
                z["msg"].append(f"{KD[k]}: {e}")
        try:
            z["ll"] = E.linlog(D[:, 0], X, F)
        except ModelError as e:
            z["msg"].append(str(e))
        if b:
            if set(a) <= set(b) or set(b) <= set(a):
                raise ModelError("One model contains the other. Use the restrictions of the regression page to compare them.")
            z["rv"] = E.rivals(D[:, 0], X, Z, F, x["B"], x["seed"])
        return z
    r = run(o, go_, "Compare")
    if not r:
        return
    z, x = r["out"], r["val"]
    R = report(o, r, "Box-Cox and rival models")
    for a in z["msg"]:
        R.note(a, "warning")
    T = (["Rival models"] if "rv" in z else []) + (["Powers"] if z["bc"] else []) + (["Levels or logarithms"] if "ll" in z else [])
    if not T:
        return
    W = dict(zip(T, st.tabs(T)))
    if "rv" in z:
        with W["Rival models"]:
            q = z["rv"]
            ma, mb = q["ma"], q["mb"]
            rej = [np.mean([a[3] < .05 for a in q["tests"] if a[0] == i]) > .5 for i in (1, 2)]
            R.note({(False, True): "Model 1 is accepted against model 2, and model 2 is rejected: the tests favour model 1.", (True, False): "Model 2 is accepted against model 1, and model 1 is rejected: the tests favour model 2.", (True, True): "Each model is rejected by the other: both miss something. Combine them or look for other regressors.",
                    (False, False): "Neither model is rejected: the data cannot tell them apart."}[tuple(rej)])
            for i, nm in ((1, z["na"]), (2, z["nb"])):
                testtab(R, [(a[1], a[2], a[3]) for a in q["tests"] if a[0] == i], f"Null hypothesis: model {i} is right", f"Model {i}: {', '.join(nm)}. {STARS.replace('significant', 'rejected')}")
            for i in (0, 1):
                testtab(R, [(f"{b}, χ²({e})", c, d) for b, c, e, d in q["joint"][i]], f"Model {i + 1} against its rival and against bad errors, together", f"{STARS.replace('significant', 'rejected')} Null hypothesis: model {i + 1} is right and its errors are independent, normal and of constant variance (Bera, McAleer and Pesaran 1989). One lag of the errors.")
            testtab(R, q["fit"], "Which model is closer to the truth?", "Vuong: positive values favour model 1. Clarke: periods in which model 1 fits better.")
            ia, ib = ma.ic(), mb.ic()
            wa = E.average([ma, mb])
            R.table(pd.DataFrame([{"Model": f"Model {i + 1}: {', '.join(n)}", "R²": m.r2, "Adjusted R²": m.ar2, **m.ic(), "Weight, BIC": f"{100 * wa[i]:.1f}%"} for i, (m, n) in enumerate(((ma, z["na"]), (mb, z["nb"])))]), "Measures of fit", "Smaller criteria are better. The weights are approximate posterior probabilities of the two models.")
            R.fig(fitfig(p, z["t"], ma.y, ma.fit, z["N"][0], {"Fitted by model 2": mb.fit}), "Fitted values of both models")
            for m, n, i in ((ma, z["na"], 1), (mb, z["nb"], 2)):
                q_ = lsq.LS(z["D"][:, 0], np.column_stack([z["F"], z["D"][:, [z["N"].index(v) for v in n]]]), z["Fn"] + n)
                coeftab(R, q_.names, q_.b, q_.se, f"Estimates of model {i}", df=q_.df)
    if z["bc"]:
        with W["Powers"]:
            R.table(pd.DataFrame([{"Transformed": KD[k], "Power": ", ".join(cell(v, 3) for v in b["p"]), "Standard error": ", ".join(cell(v, 3) for v in b["se"]), "Log likelihood": b["ll"],
                                   **{f"Power {'inverse (−1)' if v < 0 else 'logarithm (0)' if v == 0 else 'level (1)'}: p-value": next((pval(c) for a, s, c in b["test"] if all(u == v for u in a)), "") for v in (-1., 0., 1.)}} for k, b in z["bc"].items()]),
                    "Maximum likelihood of the Box-Cox models", "x^(λ) = (x^λ − 1)/λ, and the logarithm at zero. The p-values are likelihood ratio tests of the usual forms: a small one speaks against that form.")
            one = {k: b for k, b in z["bc"].items() if k != "both"}
            if one:
                f = pl.grid(1, len(one), [KD[k] for k in one])
                for i, (k, b) in enumerate(one.items(), 1):
                    f.add_scatter(x=b["prof"][0], y=b["prof"][1], mode="lines", line=dict(color=pl.main()[0], width=2.3), hovertemplate="λ %{x:.2f}: %{y:.2f}<extra></extra>", row=1, col=i)
                    f.add_hline(y=b["ll"] - 1.92, line=dict(color=pl.main()[2], width=1.4, dash="dash"), row=1, col=i)
                f.update_xaxes(title_text="Power λ")
                f.update_yaxes(title_text="Log likelihood", col=1)
                R.fig(pl.finish(f, 330, unified=False), "Log likelihood of each power", "Above the dashed line: 95% confidence interval.")
            if "both" in z["bc"]:
                g, G_ = z["bc"]["both"]["prof"]
                maps(R, look(o), G_.T, None, list(g), list(g), "Log likelihood", "Power of the dependent variable", "Power of the regressors", tab=False, zero=False)
            k = st.selectbox("Estimates with the powers of", list(z["bc"]), format_func=KD.get, key=o.k("bk"))
            b = z["bc"][k]
            q = lsq.LS(b["y"], np.column_stack([z["F"], b["X"]]), z["Fn"] + z["na"])
            coeftab(R, q.names, q.b, q.se, f"Regression at the estimated power: {KD[k].lower()}", "The standard errors take the power as known.", df=q.df)
            tests = [("Koenker, constant variance", *_kb(q)), ("Jarque-Bera, normal errors", *stats.jarque_bera(q.e))]
            testtab(R, tests, "Residuals after the transformation")
    if "ll" in z:
        with W["Levels or logarithms"]:
            q, ma, mb = z["ll"]
            testtab(R, q, "Linear in levels or in logarithms?", STARS.replace("significant", "rejected") + " In the logarithmic form, regressors with zeros or negative values stay in levels.")
            R.fig(fitfig(p, z["t"], ma.y, ma.fit, z["N"][0], {"Fitted in logarithms": np.exp(mb.fit + mb.s2 / 2)}), "Fitted values of the two forms", "The logarithmic fit is turned back into levels with the correction for the variance.")
    R.export()


def _kb(m):
    R2, q = lsq.auxr2(m.e ** 2, m.Z[:, np.ptp(m.Z, 0) > 0])
    return m.n * R2, float(stats.chi2.sf(m.n * R2, q))
