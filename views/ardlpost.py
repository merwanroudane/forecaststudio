"""Analyses after an ARDL model: long-run multiplier bounds, contributions, restrictions, causality, speeds, forecasts, sensitivity."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from scipy import stats
from engine import ardl as A, lsq, post as Q
from engine.base import ModelError
from ui import dummy, plots as pl
from ui.colors import CAT
from ui.report import cell, pval
from .common import star

ST = "***, **, *: significant at 1, 5 and 10%."
RJ = "***, **, *: the null hypothesis is rejected at 1, 5 and 10%."
ROM = {1: "I", 2: "II", 3: "III", 4: "IV", 5: "V"}


def _w(a):
    """One cell for an F test."""
    return "" if a is None else f"{cell(a['F'], 3)}{star(a['p'])} ({pval(a['p'])})"


# ================================================================ long run
def lrm(R, z, lv):
    M, D = z["M"], z["lrm"]
    lev, dl, _ = lv
    cv = np.array([np.nanquantile(d[:, 3], 1 - np.asarray(lev) / 100) for d in D]).T
    i = int(np.argmin(np.abs(np.asarray(lev) - dl)))
    q = []
    for r in M.longrun()[:M.m]:
        t = abs(r["t"])
        pv = [float(np.nanmean(d[:, 3] >= t)) for d in D]
        q.append({"Regressor": r["name"], "Coefficient": r["b"], "|t|": t, **{f"{l:g}%: {n}": cv[j, k] for j, l in enumerate(lev) for k, n in enumerate(("I(0)", "I(1)"))}, "p: I(0)": pv[0], "p: I(1)": pv[1], f"At {dl:g}%": "Long-run effect" if t > cv[i, 1] else "No long-run effect" if t < cv[i, 0] else "Between the bounds"})
    n = pd.DataFrame(q)
    d = n.astype(object)
    d["Coefficient"] = [cell(a) for a in n["Coefficient"]]
    for k in ("|t|", *[a for a in n if "%: I" in a]):
        d[k] = [cell(a, 3) for a in n[k]]
    d["p: I(0)"], d["p: I(1)"] = [pval(a) for a in n["p: I(0)"]], [pval(a) for a in n["p: I(1)"]]
    R.table(d, "Bounds for each long-run coefficient", "Webb, Linn and Lebo (2019). The t statistic of a long-run coefficient does not follow the usual table when the series are integrated and unrelated. Past the I(1) bound the effect holds whatever the order of integration. Bounds simulated for this number of periods and regressors and this constant and trend.", numbers=n)


def contrib(R, z, p):
    M = z["M"]
    C = Q.parts(M)
    n = list(C)
    if len(n) > 9:                                          # many regimes: one part for each variable
        V = {r["name"]: r["var"] for r in M.regs}
        D = {}
        for a in n:
            D[V.get(a, a)] = D.get(V.get(a, a), 0) + C[a]
        C, n = D, list(D)
    f = pl.histdec(p.time(z["t"]), [C[a] for a in n], n, M.y - M.y[0])
    f.update_traces(selector=dict(type="scatter"), name=f"Change of {M.yname}")
    R.fig(f, "What moved the dependent variable since the first period", "Long-run coefficient times the change of each regressor; the deviation is what is left. An accounting of the estimated relation, not a proof of cause.", data=pd.DataFrame({"Period": [p.tlab(a) for a in z["t"]], **C}))


# ================================================================ short run
def fitted(R, z, p):
    M, g = z["M"], z["M"].ls
    t = z["t"][M.start:]
    x, y = p.time(t), M.y[M.start:]
    yh = y - g.e
    f = pl.grid(2, 1, ["Level", "Change"], shared_xaxes=True)
    for i, (a, b) in enumerate(((y, yh), (M.d, g.fit))):
        f.add_scatter(x=x, y=a, mode="lines", name="Observed", legendgroup="o", showlegend=i == 0, line=dict(color=pl.INK, width=1.6), hovertemplate="%{y:.4g}", row=i + 1, col=1)
        f.add_scatter(x=x, y=b, mode="lines", name="Fitted", legendgroup="f", showlegend=i == 0, line=dict(color=pl.main()[0], width=1.8), hovertemplate="%{y:.4g}", row=i + 1, col=1)
    e = M.ect()[M.start - 1:-1]
    R.fig(pl.finish(f, 480, True), "Observed and fitted values", data=pd.DataFrame({"Period": [p.tlab(a) for a in t], M.yname: y, "Fitted": yh, f"Δ{M.yname}": M.d, "Fitted change": g.fit, "Residual": g.e, "Std. error of the mean": np.sqrt(g.s2 * g.h), "Deviation(-1)": e}))
    with st.expander("Correlations of the estimates"):
        s = np.where(g.se > 0, g.se, 1)
        k = min(g.k, 25)
        R.fig(pl.heat((g.V / np.outer(s, s))[:k, :k], g.names[:k], g.names[:k], "Correlation", -1, 1, height=200 + 24 * k, mid=0), "Correlations of the estimates", data=pd.DataFrame(g.V, columns=g.names).assign(**{"Covariance with": g.names}))


# ================================================================ stability
def chow(R, m, p, t, names):
    st.markdown("**Change at a chosen date, moving windows**")
    k = m.k
    c = st.columns([1.5, 1.5, 3])
    i = c[0].selectbox("First period after the change", list(range(k + 1, m.n - 1)), (m.n - k - 1) // 2, format_func=lambda i: p.tlab(t[i]), key=f"{R.key}_chow")
    w = c[1].number_input("Window, periods ", k + 5, m.n, min(m.n, max(k + 10, m.n // 3)), key=f"{R.key}_rw")
    q = lsq.chow(m, i)
    if q:
        R.table(pd.DataFrame([{"Test": n, "F": cell(a[0], 3) + star(a[3]), "Degrees of freedom": f"{a[1]}, {a[2]}", "p-value": pval(a[3]), "At 5%": "Changes" if a[3] < .05 else "Stable"} for n, a in q.items()]), f"Chow test: change in {p.tlab(t[i])}", "The date must come from outside the data. The forecast version asks whether the later periods fit the model estimated before the change.")
    B, SE = lsq.rolling(m, int(w))
    g, k = slice(int(w) - 1, None), min(k, 9)
    R.fig(pl.panels(p.time(t)[g], [B[g, j] for j in range(k)], names[:k], bands=[(B[g, j] - 1.96 * SE[g, j], B[g, j] + 1.96 * SE[g, j]) for j in range(k)]), f"Coefficients in moving windows of {int(w)} periods, 95% bands", "Dated at the last period of each window.")


# ================================================================ multipliers
def speed(R, M):
    S, a = Q.speeds(M)
    f = lambda v, d=0: "not reached" if not np.isfinite(v) else f"{v:.{d}f}"
    n = pd.DataFrame(S)
    R.table(pd.DataFrame([{"Response to": r["name"], "First period": r["first"], "Long run": r["long"], "First period, % of the long run": f"{100 * r['share']:.1f}", "Mean lag": f(r["mean"], 1), "Half": f(r["h50"]), "90%": f(r["h90"]), "99%": f(r["h99"]), "Overshoot, %": f"{100 * r['over']:.1f}"} for r in S] + [{"Response to": "Deviation from the long run", "First period": np.nan, "Long run": np.nan, "First period, % of the long run": f"{100 * abs(a['phi']):.1f}", "Mean lag": f(a["mean"], 1), "Half": f(a["h50"]), "90%": f(a["h90"]), "99%": f(a["h99"]), "Overshoot, %": np.nan}]),
            "How long the adjustment takes", "Periods after which the response stays within 50, 10 and 1% of its long-run value. Mean lag: average delay of the response. Last line: share of the deviation that disappears.", numbers=n)


# ================================================================ asymmetry
def pairs(R, M):
    L, g, q = {r["name"]: r for r in M.longrun()}, M.ls, []
    for s in dict.fromkeys(M.src.tolist()):
        J = [j for j in range(M.m) if M.src[j] == s]
        for a in range(len(J)):
            for b in range(a + 1, len(J)):
                i, j = J[a], J[b]
                w = g.wald(g.pick([1 + i]) - g.pick([1 + j]))
                x, y = L[M.names[i]]["b"], L[M.names[j]]["b"]
                q.append({"First part": M.names[i], "Second part": M.names[j], "First": x, "Second": y, "Difference": x - y, "Ratio": x / y if y else np.nan, "F": w["F"], "p-value": w["p"]})
    if q:
        n = pd.DataFrame(q[:45])
        d = n.astype(object)
        for k in ("First", "Second", "Difference", "Ratio"):
            d[k] = [cell(v) for v in n[k]]
        d["F"], d["p-value"] = [cell(v, 3) + star(k) for v, k in zip(n["F"], n["p-value"])], [pval(v) for v in n["p-value"]]
        R.table(d, "Long-run coefficients of the parts, two by two", RJ + " Null hypothesis: the two parts have the same long-run coefficient.", numbers=n)


def driftcheck(R, M):
    D = Q.drift(M)
    if D:
        n = pd.DataFrame(D)
        R.table(pd.DataFrame([{"Variable": a["name"], "Estimated asymmetry": a["est"], "Asymmetry that a drift would produce": a["bench"], "Ratio": a["ratio"], "Reading": "Close to the drift: check with a trend" if .67 < a["ratio"] < 1.5 else "Not explained by the drift"} for a in D]), "Is the asymmetry only a drift?", "Golitsis and Szamosi (2026): when the regressor is stationary and the dependent variable grows for other reasons, a model without a trend turns that growth into a false asymmetry. A ratio near one is a warning; estimate the model again with a trend (case V).", numbers=n)


# ================================================================ tests on coefficients
def tab_tests(R, z):
    M, g = z["M"], z["M"].ls
    L = M.longrun()
    st.markdown("**Values of the long-run coefficients**")
    c = st.columns(min(len(L), 5))
    val = {r["name"]: c[i % len(c)].number_input(r["name"], value=0. if r["name"] in ("Constant", "Trend") else 1., format="%.4g", key=f"{R.key}_lr{i}") for i, r in enumerate(L)}
    pick = st.multiselect("Coefficients to test", list(val), [r["name"] for r in L[:M.m]], key=f"{R.key}_lrp")
    if pick:
        W = Q.longtest(M, {a: val[a] for a in pick})
        n = pd.DataFrame([{"Null hypothesis": a["Null"], "F": a["F"], "Degrees of freedom": f"{a['df']}, {g.df}", "p-value": a["p"]} for a in W])
        d = n.astype(object)
        d["F"], d["p-value"] = [cell(a["F"], 3) + star(a["p"]) for a in W], [pval(a["p"]) for a in W]
        R.table(d, "Tests of the long-run coefficients", RJ + " Written as linear restrictions of the error correction form, so they do not divide by the adjustment speed. They assume that the long-run relation exists.", numbers=n)
    st.markdown("**Any linear restriction**")
    c = st.columns([3, 1.6, 1])
    s = c[0].multiselect("Coefficients of the error correction form", g.names, [g.names[i] for q in M.ldw for i in q][:2], key=f"{R.key}_wp")
    h = c[1].selectbox("Null hypothesis", ["zero", "equal", "sum"], format_func={"zero": "All are zero", "equal": "All are equal", "sum": "Their sum has this value"}.get, key=f"{R.key}_wh")
    v = c[2].number_input("Value", value=0., format="%.4g", key=f"{R.key}_wv", disabled=h != "sum")
    ix = [g.names.index(a) for a in s]
    if ix and not (h == "equal" and len(ix) < 2):
        E = g.pick(ix)
        w = g.wald(E if h == "zero" else E[:-1] - E[1:] if h == "equal" else E.sum(0), v if h == "sum" else 0.)
        q = {"Estimate": float(E.sum(0) @ g.b), "Std. error": float(np.sqrt(E.sum(0) @ g.V @ E.sum(0)))} if h == "sum" else {}
        R.table(pd.DataFrame([{"Coefficients": ", ".join(s), "Null hypothesis": {"zero": "All are zero", "equal": "All are equal", "sum": f"Sum = {v:g}"}[h], **q, "F": cell(w["F"], 3) + star(w["p"]), "Degrees of freedom": f"{w['df']}, {g.df}", "p-value": pval(w["p"])}]), "Test of a restriction", "Restrictions on lagged levels alone do not follow the F table under no cointegration: use the bounds tests for them.")
    C = Q.causality(M)
    R.table(pd.DataFrame([{"Regressor": a["name"], "Short run: all changes": _w(a["now"]), "Short run: past changes only": _w(a["past"]), "Long run: lagged level": _w(a["lev"]), "Short and long run": _w(a["all"])} for a in C]), "What moves the dependent variable?", "F statistics with p-values in parentheses. Null hypothesis: these coefficients are zero. The p-values of the last two columns hold when the series share a long-run relation or are stationary. Predictive content, not proof of cause.")
    c = st.columns([1, 1.6, 3])
    l = c[0].number_input("Lags of the changes", 1, max(1, min(8, M.n // 15)), 1, key=f"{R.key}_fb")
    try:
        F = Q.feedback(M, int(l))
        R.table(pd.DataFrame([{"Change of": a["name"], "Deviation(-1)": cell(a["b"]) + star(a["p"]), "Std. error": cell(a["se"]), "t": cell(a["t"], 3), "p-value": pval(a["p"]), f"Past changes of {M.yname}: F": cell(a["F"], 3) + star(a["pF"]) if np.isfinite(a["F"]) else "", "p-value ": pval(a["pF"]) if np.isfinite(a["pF"]) else "", "At 5%": "Reacts to the long run" if a["p"] < .05 else "Weakly exogenous"} for a in F]), "Do the regressors react to the dependent variable?",
                "One equation for the change of each regressor. The single-equation model assumes that the regressors do not react to the deviation; when they do, prefer the bootstrap in which they also react to their levels, or a system of equations.", numbers=pd.DataFrame(F))
    except (ModelError, np.linalg.LinAlgError) as e:
        st.caption(f"Feedback tests are not available: {e}")
    try:
        q = [("Above the long run", "Below the long run", Q.splitspeed(M, False, 499, 1)), ("Deviation rises", "Deviation falls", Q.splitspeed(M, True, 499, 1))]
        R.table(pd.DataFrame([{"Regimes": f"{a} / {b}", "Speed, first": cell(w["b"][0]) + f" ({cell(w['se'][0])})", "Speed, second": cell(w["b"][1]) + f" ({cell(w['se'][1])})", "Periods": f"{w['n'][0]} / {w['n'][1]}", "F, equal speeds": cell(w["F"], 3) + star(w["pb"]), "p-value": pval(w["p"]), "Bootstrap p": pval(w["pb"])} for a, b, w in q]), "Is the adjustment equally fast in both directions?", "Standard errors in parentheses. The long-run coefficients are held at their estimates. Wild bootstrap with equal speeds, 499 samples.")
    except (ModelError, np.linalg.LinAlgError) as e:
        st.caption(f"The test of equal speeds is not available: {e}")


# ================================================================ forecasts
def _future(M, H, p, t, x=None):
    """Fixed terms after the sample: seasons, waves and dummies go on, the rest keeps its last value."""
    D = (x or {}).get("dums") or {}
    F = np.tile(M.F[-1:], (H, 1))
    T = M.T + np.arange(1, H + 1)
    for j, n in enumerate(M.Fn):
        if n.startswith("Season "):
            F[:, j] = ((t[-1] + np.arange(1, H + 1)) % p.per == int(n[7:]) - 1) - 1 / p.per
        elif n[:4] in ("sin(", "cos("):
            a = 2 * np.pi * float(n[4:-1]) * T / M.T
            F[:, j] = np.sin(a) if n[0] == "s" else np.cos(a)
        else:
            b, _, l = n.rpartition("(-")
            b, l = (b, int(l[:-1])) if b and l[:-1].isdigit() else (n, 0)
            if b in D and D[b]["kind"] != "cond":
                F[:, j] = dummy.values(p, D[b], t[-1] + np.arange(1, H + 1) - l)
            elif l and b in M.Fn:                           # a lag first repeats the last known values
                v = M.F[:, M.Fn.index(b)]
                F[:, j] = [v[M.T - 1 + h - l] if h <= l else v[-1] for h in range(1, H + 1)]
    return F


def tab_fore(R, z, p):
    M, t = z["M"], z["t"]
    c = st.columns([1, 2.2, 1.4, 1])
    H = int(c[0].number_input("Periods ahead", 1, 200, min(12, M.n // 5), key=f"{R.key}_fh"))
    how = c[1].selectbox("Future of the regressors", ["last", "mean", "repeat"], format_func={"last": "Stay at their last value", "mean": "Keep their average change", "repeat": "Repeat their last changes"}.get, key=f"{R.key}_fw")
    vs = list(dict.fromkeys(r["var"] for r in M.regs))
    v = c[2].selectbox("Add a lasting change of", ["none"] + vs, key=f"{R.key}_fv")
    s = c[3].number_input("Size, std. deviations", -10., 10., 1., .5, key=f"{R.key}_fs", disabled=v == "none")
    sh = np.array([s * (v == a) for a in vs])
    F = _future(M, H, p, t, z.get("x"))
    m, D, X = Q.forecast(M, H, how, sh, F)
    tf = t[-1] + np.arange(1, H + 1)
    n0 = min(M.T, max(4 * H, 40))
    B = [(l, np.quantile(D, .5 - l / 200, axis=1), np.quantile(D, .5 + l / 200, axis=1)) for l in (95, 80, 50)]
    f = go.Figure()
    xh, xf = p.time(t[-n0:]), p.time(tf)
    for l, a, b in B:
        pl.band(f, xf, a, b, pl.rgba(pl.main()[0], {95: .14, 80: .22, 50: .36}[l]), f"{l}% band", show=True)
    f.add_scatter(x=xh, y=M.y[-n0:], mode="lines", line=dict(color=pl.INK, width=1.8), name="Observed", hovertemplate="%{y:.4g}")
    f.add_scatter(x=xf, y=m, mode="lines+markers", line=dict(color=pl.main()[0], width=2.4), marker=dict(size=5), name="Forecast", hovertemplate="%{y:.4g}")
    d = pd.DataFrame({"Period": [p.tlab(a) for a in tf], "Forecast": m, **{f"{k} {l}%": q for l, a, b in B[:2] for k, q in (("Lower", a), ("Upper", b))}, **{f"{n} (assumed)": X[:, j] for j, n in enumerate(vs)}})
    if v != "none":
        m0 = Q.forecast(M, H, how, 0., F, 2)[0]
        f.add_scatter(x=xf, y=m0, mode="lines", line=dict(color=pl.main()[2], width=1.8, dash="dash"), name="Without the change", hovertemplate="%{y:.4g}")
        d.insert(2, "Without the change", m0)
    f.update_yaxes(title_text=M.yname)
    R.fig(pl.finish(f, 420, True), "Forecast", "Bands from 2,000 paths: uncertain coefficients and errors drawn from the residuals. The regressors follow the path assumed above.", data=d)
    st.markdown("**Would the model have predicted the last periods?**")
    h = int(st.columns([1, 3])[0].number_input("Periods held out", 2, max(2, M.n // 3), max(2, min(12, M.n // 6)), key=f"{R.key}_ho"))
    try:
        q = Q.holdout(M, h)
    except ModelError as e:
        st.caption(str(e))
        return
    x = p.time(t[q["T0"]:])
    f = go.Figure()
    f.add_scatter(x=p.time(t[max(0, q["T0"] - 2 * h):]), y=M.y[max(0, q["T0"] - 2 * h):], mode="lines", line=dict(color=pl.INK, width=1.8), name="Observed", hovertemplate="%{y:.4g}")
    for n, k, a in (("Dynamic", "dyn", pl.main()[0]), ("One step ahead", "one", pl.main()[2])):
        f.add_scatter(x=x, y=q[k], mode="lines", line=dict(color=a, width=2.2), name=n, hovertemplate="%{y:.4g}")
    f.update_yaxes(title_text=M.yname)
    R.fig(pl.finish(f, 360, True), f"The last {h} periods, predicted without using them", "The coefficients come from the earlier periods; the regressors take their observed values.", data=pd.DataFrame({"Period": [p.tlab(a) for a in t[q["T0"]:]], M.yname: M.y[q["T0"]:], "Dynamic": q["dyn"], "One step ahead": q["one"]}))
    R.table(pd.DataFrame([{"Forecast": n, "RMSE": a["rmse"], "MAE": a["mae"], "MAPE, %": a["mape"], "Mean error": a["bias"], "Theil U1": a["theil"], "RMSE against the last value": a["rel"]} for n, a in q["acc"]]), "Accuracy", "Below one in the last column: better than repeating the last known value.")


# ================================================================ sensitivity
@st.cache_data(show_spinner=False, max_entries=40)
def _aux(n, k, case):
    return A.simbounds(n, k, case, None, 10000, 1)


def tab_sens(R, z):
    from .ardl import bound, levels, sources, verdict
    M = z["M"]
    lev, dl, src = levels(z)
    word = {"coint": "Long-run relation", "none": "No relation", "open": "Undecided", "deg1": "Regressors do not enter", "deg2": "Dependent variable does not adjust"}
    q, lr = [], []
    wide = M.m > 3                                          # many regressors: their coefficients get a table of their own
    for a in Q.cases(M, z["k"], dl):
        s, S = sources(a["M"], z["k"], lev=(dl,), aux=_aux(M.n, z["k"], a["case"]) if a["case"] in (2, 4) and z["k"] <= 20 else None)
        cv = bound(S, dl, "auto", (dl,))
        v = A.decide(s, cv)[1] if len(cv) == 3 else None
        f = lambda k: cell(s[k], 3) + (f" [{cell(cv[k][0], 2)}, {cell(cv[k][1], 2)}]" if k in cv else "")
        q.append({"Case": ROM[a["case"]] + (" (chosen)" if a["case"] == M.case else ""), "Joint F": f("F"), "t": f("t"), "F, regressors": f("Fx"), f"At {dl:g}%": word[v] if v else "Two tests: " + ("both reject" if s["F"] > cv["F"][1] and s["t"] < cv["t"][1] else "not both reject") if len(cv) == 2 else "", "Adjustment": cell(a["M"].ls.b[0]), **({} if wide else {r["name"]: f"{cell(r['b'])}{star(r['p'])}" for r in a["lr"][:M.m]}), "BIC": cell(a["ic"]["BIC"], 1)})
        lr.append({"Case": q[-1]["Case"], **{r["name"]: f"{cell(r['b'])}{star(r['p'])}" for r in a["lr"][:M.m]}})
    R.table(pd.DataFrame(q), "The same lags with every constant and trend", f"In brackets: bounds at {dl:g}% for I(0) and I(1), Kripfganz and Schneider (2020), and Sam, McNown and Goh (2019) for the regressors, simulated in cases II and IV. I: no constant. II: constant in the long-run relation. III: free constant. IV: free constant, trend in the long-run relation. V: free constant and trend. {ST}")
    if wide and M.m <= 12:
        R.table(pd.DataFrame(lr), "Long-run coefficients with every constant and trend", ST)
    if M.top and M.ic != "gets":
        q = []
        g = [r["group"] for r in M.regs]
        for k, _ in M.top[:12]:
            try:
                e = [k[1 + i] for i in g] if len(k) == 2 + max(g) else list(k[1:])
                m = A.Model(M.y, M.X, M.regs, M.case, M.F, M.Fn, k[0], e, M.start, M.ls.vce, M.ls.bw, M.yname, None, M.uncond)
            except (ModelError, np.linalg.LinAlgError):
                continue
            s, S = sources(m, z["k"], z.get("sim"), None, (dl,), _aux(M.n, z["k"], M.case) if M.case in (2, 4) and z["k"] <= 20 else None)
            cv = bound(S, dl, "auto", (dl,))
            q.append(dict(n="ARDL(" + ", ".join(map(str, k)) + ")", s=s, v=A.decide(s, cv)[1] if len(cv) == 3 else "", phi=m.ls.b[0], lr=m.longrun()[:M.m]))
        if q:
            R.table(pd.DataFrame([{"Model": a["n"], "Joint F": a["s"]["F"], "t": a["s"]["t"], "F, regressors": a["s"]["Fx"], f"At {dl:g}%": word.get(a["v"], ""), "Adjustment": a["phi"], **{r["name"]: f"{cell(r['b'])}{star(r['p'])}" for r in a["lr"]}} for a in q]), "The best models side by side", "Do the result and the long-run coefficients depend on the choice of the lags? " + ST)
            f = go.Figure()
            k = min(M.m, 8)
            for j in range(k):
                f.add_scatter(x=np.arange(len(q)) + (j - (k - 1) / 2) * .6 / k, customdata=[a["n"] for a in q], y=[a["lr"][j]["b"] for a in q], mode="markers", name=M.names[j], marker=dict(size=9, color=CAT[j]), error_y=dict(type="data", array=[1.96 * a["lr"][j]["se"] for a in q], width=0, thickness=1.6), hovertemplate="%{customdata}: %{y:.4g}")
            f.update_yaxes(title_text="Long-run coefficient")
            f.update_xaxes(tickangle=-35, tickvals=list(range(len(q))), ticktext=[a["n"] for a in q])
            v = np.array([a["lr"][j][k] for a in q for j in range(min(M.m, 8)) for k in ("lo", "hi")])
            a, b = np.quantile(v, [.05, .95])
            f.update_yaxes(range=[a - .1 * (b - a), b + .1 * (b - a)])
            R.fig(pl.finish(f, 380, M.m > 1, False), "Long-run coefficients across lag orders, 95% intervals")
    if z.get("pw"):
        w = z["pw"]
        R.table(pd.DataFrame([{"Test": n, "Rejects, % of the samples": f"{100 * v:.1f}"} for n, v in (("Joint F", w["each"][0]), ("t on the dependent variable", w["each"][1]), ("F on the regressors", w["each"][2]), ("Joint F and t", w["pss"]), ("All three", w["all"]))]), "Would the tests find a relation like this one?", f"{w['n']} samples made from the estimated model, with the observed regressors and errors drawn from the residuals, against the 5% I(1) bounds. When the tests did not reject and these shares are low, the sample is too short to conclude.")
    G = Q.symgrid(M, min(4, max(1, M.n // 30)), min(4, max(1, M.n // 30)))
    if G:
        vs = list(dict.fromkeys(n for n, _ in G))
        for n in vs:
            P = [G[n, c] for c in (3, 5)]
            f = pl.grid(1, 2, ["Without a trend", "With a trend"])
            for i, a in enumerate(P):
                f.add_heatmap(z=a, x=[str(q) for q in range(a.shape[1])], y=[str(q) for q in range(1, a.shape[0] + 1)], zmin=0, zmax=.2, colorscale=pl.scale(), xgap=1.5, ygap=1.5, showscale=i == 1, colorbar=dict(title=dict(text="p-value", side="right"), thickness=14, outlinewidth=0), texttemplate="%{z:.3f}", hovertemplate="y lags %{y}, x lags %{x}: %{z:.4f}<extra></extra>", row=1, col=i + 1)
            f.update_xaxes(title_text="Lags of the regressors")
            f.update_yaxes(title_text="Lags of the dependent variable", col=1)
            R.fig(pl.finish(f, 330, unified=False), f"p-values of long-run symmetry for {n}, every lag order", "Newey-West errors. Rejections without a trend that disappear with one point to a drift, not to asymmetry (Golitsis and Szamosi 2026).")
