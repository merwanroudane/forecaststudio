"""Vector autoregression and vector error-correction model."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from scipy import stats
from engine import joh as J, post as PE, vsys as V
from engine.base import ModelError
from ui import plots as pl
from ui.colors import CAT
from ui.kit import Opt, advanced, header, panel, report, run
from ui.report import cell, pval
from . import varkit as K
from .common import draws_fig, relation, star
from .regkit import HOW, IC, STARS, coeftab, data, fitfig, fixed, irfgrid, order, testtab

LG = {"aic": "AIC", "bic": "BIC", "hq": "Hannan-Quinn", "aicc": "AIC for short samples", "fpe": "Final prediction error", "lr": "Sequential test", "typed": "Typed by me"}


def ahead(F, Fn, t, H, p, det):
    """Fixed terms of the next H periods."""
    n = len(F)
    out = np.tile(F[-1], (H, 1)) if F.shape[1] else np.zeros((H, 0))
    r = np.arange(n + 1, n + H + 1.)
    c = np.arange(t[-1] + 1, t[-1] + 1 + H)
    for j, v in enumerate(Fn):
        if v == "Trend":
            out[:, j] = r
        elif v == "Trend²/T":
            out[:, j] = r ** 2 / n
        elif v.startswith("Season "):
            out[:, j] = (c % p.per == int(v.split()[1]) - 1) - (1 / p.per if det != "n" else 0)
    return out


def lagtable(R, L, ks, pick):
    d = pd.DataFrame(L).rename(columns=dict(p="Lags", ll="Log-likelihood", aic="AIC", aicc="AIC, short samples", hq="Hannan-Quinn", bic="BIC", fpe="FPE", lr="LR", plr="p-value"))
    d = d[["Lags", "Log-likelihood", "LR", "p-value", "FPE", "AIC", "AIC, short samples", "Hannan-Quinn", "BIC"]]
    s = d.astype(object)
    for c in ("FPE", "AIC", "AIC, short samples", "Hannan-Quinn", "BIC"):
        s[c] = [cell(v, 4) + (" ◄" if v == d[c].min() else "") for v in d[c]]
    s["LR"] = ["" if not np.isfinite(v) else cell(v, 3) + star(q) for v, q in zip(d["LR"], d["p-value"])]
    s["p-value"] = [pval(v) if np.isfinite(v) else "" for v in d["p-value"]]
    R.table(s, "Choice of the number of lags", f"◄ smallest value. LR: the last lag adds nothing, with the small-sample correction of Sims (1980). Used: {pick}.", numbers=d)
    f = go.Figure()
    for j, c in enumerate(("AIC", "Hannan-Quinn", "BIC")):
        f.add_scatter(x=d["Lags"], y=d[c], mode="lines+markers", name=c, line=dict(color=CAT[j], width=2.2), marker=dict(size=8), hovertemplate="%{y:.4g}")
    f.update_xaxes(title_text="Lags", dtick=1)
    R.fig(pl.finish(f, 320, True), "Criteria by number of lags")


def picklag(L, ic, typed):
    if ic == "typed":
        return typed
    if ic == "lr":
        return next((q["p"] for q in L[:0:-1] if q["plr"] < .05), 1)
    return max(1, min(L, key=lambda q: q[ic] if np.isfinite(q[ic]) else np.inf)["p"])


def tab_cause(o, R, z, x, p):
    M, N = z["M"], z["N"]
    k = M.k
    rows, A = [], np.full((k, k), np.nan)
    for i in range(k):
        for j in range(k):
            if i != j:
                s = M.wald([i], M.lagcols([j]), x["rob"])
                A[j, i] = s[2]
                rows.append((f"{N[j]} → {N[i]}", s[0], s[2], "no causality"))
        if k > 2:
            s = M.wald([i], M.lagcols([j for j in range(k) if j != i]), x["rob"])
            rows.append((f"All the others → {N[i]}", s[0], s[2], "no causality"))
    testtab(R, rows, "Granger causality inside the system", STARS + f" F tests{', robust to changing variance' if x['rob'] else ''}. For integrated series use the page “Granger causality”, which adds the extra lags of Toda and Yamamoto.")
    c = st.columns(2)
    with c[0]:
        R.fig(pl.heat(A, N, N, "p-value", 0, 1, fmt=".3f", xtitle="Effect", ytitle="Cause"), "p-values of all pairs")
    with c[1]:
        G = np.where(np.nan_to_num(A, nan=1.) < .05, 1 - np.nan_to_num(A, nan=1.), 0)
        if G.any():
            R.fig(pl.network(G.T, N, True), "Links significant at 5%")
        else:
            st.info("No link is significant at 5%.")
    rows = []
    for j in range(k):
        ot = [i for i in range(k) if i != j]
        a, b = M.wald(ot, M.lagcols([j]), x["rob"]), V.instant(M, [j], ot)
        rows.append({"Series": N[j], "F, it causes none of the others": cell(a[0], 3) + star(a[2]), "p-value": pval(a[2]), "χ², no link in the same period": cell(b[0], 3) + star(b[2]), "p-value ": pval(b[2])})
    R.table(pd.DataFrame(rows), "Each series against all the others", STARS)


def tab_est(o, R, z, x, p):
    M, N = z["M"], z["N"]
    k = M.k
    nm = z["Fn"] + [f"{n}, lag {j}" for j in range(1, M.p + 1) for n in N]
    se = M.se("rob" if x["rob"] else "ols")
    i = st.selectbox("Equation", list(range(k)), format_func=lambda i: N[i], key=o.k("eq"), persist_state="session")
    coeftab(R, nm, M.B[:, i], se[:, i], f"Equation of {N[i]}", "Robust standard errors." if x["rob"] else "", df=M.df)
    e = V.equations(M)
    rows = []
    for j in range(k):
        s = M.wald([j], [q for q in range(M.q) if q >= M.nd], x["rob"])
        rows.append({"Equation": N[j], "R²": e["r2"][j], "Residual standard error": e["s"][j], "F, all lags are zero": cell(s[0], 3) + star(s[2]), "p-value": pval(s[2])})
    R.table(pd.DataFrame(rows), "Fit of the equations", STARS)
    R.fig(pl.heat(M.B[M.nd:].T * (z["D"].std(0)[None].repeat(M.p, 0).ravel()[None]) / z["D"].std(0)[:, None], [f"{n}, {j}" for j in range(1, M.p + 1) for n in N], N, "Standardised", mid=0, ytitle="Equation"), "Coefficients of all the lags", "In standard deviations of the series, so that they can be compared.")
    R.fig(fitfig(p, z["tm"], M.Y[:, i], M.Y[:, i] - M.E[:, i], N[i]), "Observed and fitted values")
    rows = [(f"Lag {j}", *M.wald(range(k), M.lagcols(range(k), [j]), x["rob"], False)[::2], "the lag can be left out of all equations") for j in range(1, M.p + 1)]
    testtab(R, rows, "Can a lag be left out?", STARS + " Wald tests.", "Lag")


def tab_rel(o, R, z, x, p):
    M, N, v, f, rk = z["M"], z["N"], z["v"], z["f"], z["r"]
    k = M.k
    lr = [f"Relation {i + 1}" for i in range(rk)]
    RL = N + (["Constant"] if x["case"] == 2 else ["Trend"] if x["case"] == 4 else [])
    x_ = p.time(z["tm"])
    for i in range(rk):
        b, s = v["b"][:, i], v["seb"][:, i]
        coeftab(R, RL, b, np.where(s > 0, s, np.nan), f"{lr[i]}, normalised on {N[v['norm'][i]]}", "All terms on one side: the combination is stationary. A coefficient of −0.5 means that the series moves with the first one by 0.5 in the long run.")
        q = v["norm"][i]
        o_ = [j for j in range(len(RL)) if j not in v["norm"] and abs(b[j]) > 0]
        relation(N[q], [(-b[j], RL[j]) for j in o_])
    R.fig(pl.panels(x_, [v["ect"][:, i] - v["ect"][:, i].mean() for i in range(rk)], lr, "Distance"), "Distance from the long-run relations", "Less their means. They should cross zero often.", data=pd.DataFrame({"Period": [p.tlab(a) for a in z["tm"]], **{lr[i]: v["ect"][:, i] for i in range(rk)}}))


def tab_adj(o, R, z, x, p):
    M, N, v, f, rk = z["M"], z["N"], z["v"], z["f"], z["r"]
    k = M.k
    lr = [f"Relation {i + 1}" for i in range(rk)]
    RL = N + (["Constant"] if x["case"] == 2 else ["Trend"] if x["case"] == 4 else [])
    A = v["a"]
    nm = [f"{n} · {l}" for l in lr for n in N]
    coeftab(R, nm, A.T.ravel(), v["sea"].T.ravel(), "Speed of adjustment", "Share of the distance closed in one period. A series whose speed is zero does not adjust: it drives the relation.", df=v["dof"])
    fg = go.Figure()
    for i in range(rk):
        fg.add_scatter(x=A[:, i], y=N, mode="markers", marker=dict(size=11, color=CAT[i % len(CAT)]), error_x=dict(type="data", array=1.96 * v["sea"][:, i], thickness=1.8), name=lr[i], hovertemplate="%{y}: %{x:.4g}")
    fg.add_vline(x=0, line=dict(color="#8a7a5c", width=1))
    fg.update_yaxes(autorange="reversed", type="category", automargin=True)
    R.fig(pl.finish(fg, 140 + 45 * k, rk > 1, False), "Speeds of adjustment, 95% intervals")
    dn = ([] if x["case"] < 3 else ["Constant"] + (["Trend"] if x["case"] == 5 else [])) + z["Fn"]
    zn = [f"ECT {i + 1}, lag 1" for i in range(rk)] + dn + [f"Δ{n}, lag {j}" for j in range(1, z["kk"]) for n in N]
    i = st.selectbox("Equation", list(range(k)), format_func=lambda i: "Δ" + N[i], key=o.k("eq"), persist_state="session")
    coeftab(R, zn, v["G"][:, i], v["se"][:, i], f"Equation of Δ{N[i]}", f"R² = {v['r2'][i]:.4f}. ECT: distance from the long-run relation one period before.", df=v["dof"])
    R.fig(fitfig(p, z["tm"], f["dY"][:, i], f["dY"][:, i] - v["e"][:, i], "Δ" + N[i]), "Observed and fitted changes")


def tab_restr(o, R, z, x, p):
    M, N, v, f, rk = z["M"], z["N"], z["v"], z["f"], z["r"]
    k = M.k
    lr = [f"Relation {i + 1}" for i in range(rk)]
    RL = N + (["Constant"] if x["case"] == 2 else ["Trend"] if x["case"] == 4 else [])
    dn = ([] if x["case"] < 3 else ["Constant"] + (["Trend"] if x["case"] == 5 else [])) + z["Fn"]
    rows = [(f"{RL[j]} is not part of the relations", *(q := J.exclusion(f, rk, j))[::2], f"χ²({q[1]})") for j in range(len(RL))] + [(f"{N[j]} does not adjust (weakly exogenous)", *(q := J.exogeneity(f, rk, j))[::2], f"χ²({q[1]})") for j in range(k)]
    for j in range(k):
        try:
            q = J.stationary(f, rk, j)
            rows.append((f"{N[j]} alone is stationary", q[0], q[2], f"χ²({q[1]})"))
        except (np.linalg.LinAlgError, ValueError):
            pass
    d = pd.DataFrame([{"Null hypothesis": a, "Statistic": cell(s, 3) + star(q), "Distribution": g, "p-value": pval(q)} for a, s, q, g in rows])
    R.table(d, "Restrictions on the long run", STARS + " Likelihood ratio tests (Johansen 1995).")
    Xx = v["X"]
    P = np.linalg.pinv(Xx.T @ Xx)
    rows = []
    for i in range(k):
        s2 = v["e"][:, i] @ v["e"][:, i] / v["dof"]
        w = lambda ix: (lambda b, V_: (float(b @ np.linalg.pinv(V_) @ b), len(ix)))(v["G"][ix, i], s2 * P[np.ix_(ix, ix)])
        nd = rk + len(dn)
        for j in range(k):
            if j == i:
                continue
            sh = [nd + l * k + j for l in range(z["kk"] - 1)]
            out = {"Link": f"{N[j]} → {N[i]}"}
            a = w(sh) if sh else None
            out["Short run, χ²"] = cell(a[0], 3) + star(pa := stats.chi2.sf(*a)) if a else ""
            out["p"] = pval(pa) if a else ""
            b = w(list(range(rk)) + sh)
            out["Both, χ²"] = cell(b[0], 3) + star(pb := stats.chi2.sf(*b))
            out["p "] = pval(pb)
            rows.append(out)
    lg = [{"Series": N[i], "Long run, χ²": cell((b := (lambda ix: (lambda c, V_: float(c @ np.linalg.pinv(V_) @ c))(v["G"][ix, i], v["e"][:, i] @ v["e"][:, i] / v["dof"] * P[np.ix_(ix, ix)]))(list(range(rk)))), 3) + star(stats.chi2.sf(b, rk)), "p-value": pval(stats.chi2.sf(b, rk))} for i in range(k)]
    R.table(pd.DataFrame(rows), "Short-run and strong causality", STARS + " Short run: the lagged changes of the cause are zero. Both: also the adjustment to the relations is zero.")
    R.table(pd.DataFrame(lg), "Does the series react to the long-run relations?", STARS + " Wald tests that all its speeds of adjustment are zero.")


def tab_long(o, R, z, x, p):
    M, N, v, f, rk = z["M"], z["N"], z["v"], z["f"], z["r"]
    k = M.k
    lr = [f"Relation {i + 1}" for i in range(rk)]
    RL = N + (["Constant"] if x["case"] == 2 else ["Trend"] if x["case"] == 4 else [])
    H = max(40, x["H"])
    pp = V.persistence(M, H)
    R.fig(pl.lines(np.arange(H + 1), [pp[:, i] for i in range(rk)], lr, "Share of the distance variance left", "Periods after a shock to the whole system"), "Persistence profiles", "Pesaran and Shin (1996). A profile that falls to zero confirms the relation; the speed shows how long the return takes.")
    rows = [{"Relation": lr[i], **{f"{int(100 * a)}% gone after": (lambda q: str(int(q[0])) + " periods" if len(q) else f"more than {H}")(np.flatnonzero((pp[:, i] <= 1 - a) & (np.maximum.accumulate(pp[::-1, i])[::-1] <= 1 - a))) for a in (.5, .8, .95)}} for i in range(rk)]
    R.table(pd.DataFrame(rows), "Time to return")
    C, ao, bo = M.longrun()
    R.table(pd.DataFrame(C, columns=[f"Error of {n}" for n in N]).assign(Series=N)[["Series"] + [f"Error of {n}" for n in N]], "Permanent effect of the errors on the levels", "Matrix C of the moving-average form (Johansen 1995).")
    g = M.Z @ ao
    q = ao / np.abs(ao).max(0)
    R.table(pd.DataFrame(q, columns=[f"Common trend {i + 1}" for i in range(k - rk)]).assign(Series=N)[["Series"] + [f"Common trend {i + 1}" for i in range(k - rk)]], "Weights of the common factors", "Gonzalo and Granger (1995): the combinations of the series that carry the permanent part.")
    a, b = v["a"], v["b"][:k]
    A1 = b @ np.linalg.inv(a.T @ b) if np.linalg.cond(a.T @ b) < 1e10 else None
    if A1 is not None:
        tr = M.Z @ a @ A1.T
        i = st.selectbox("Series", list(range(k)), format_func=lambda i: N[i], key=o.k("gg"), persist_state="session")
        tr_ = M.Z @ b @ np.linalg.inv(a.T @ b) @ a.T
        pm = M.Z[:, i] - tr_[:, i]
        tt = p.time(z["t"])
        R.fig(pl.lines(tt, [M.Z[:, i], pm + tr_[:, i].mean()], [N[i], "Permanent part"], N[i], colors=[pl.INK, pl.main()[0]]), "Permanent and transitory parts", "Gonzalo and Granger (1995).", data=pd.DataFrame({"Period": [p.tlab(c) for c in z["t"]], N[i]: M.Z[:, i], "Permanent": pm, "Transitory": tr_[:, i]}))
        R.fig(pl.lines(tt, [tr_[:, i] - tr_[:, i].mean()], ["Transitory part"], "Transitory part", zero=True), f"Transitory part of {N[i]}")


def tab_rank(o, R, z, x, p):
    M, N, v, f, rk = z["M"], z["N"], z["v"], z["f"], z["r"]
    k = M.k
    lr = [f"Relation {i + 1}" for i in range(rk)]
    RL = N + (["Constant"] if x["case"] == 2 else ["Trend"] if x["case"] == 4 else [])
    d = pd.DataFrame([{"Relations at most": q["r"], "Eigenvalue": q["lam"], "Trace": cell(q["trace"], 3) + star(q["ptrace"]), "5% value": q["cvtrace"][1], "p-value": pval(q["ptrace"]), "Largest eigenvalue": cell(q["max"], 3) + star(q["pmax"]), "5% value ": q["cvmax"][1], "p-value ": pval(q["pmax"])} for q in z["tab"]])
    R.table(d, "How many relations?", STARS + " Critical values simulated for this sample size. More versions (bootstrap, Fourier terms, breaks, small samples) are in the page “Johansen system”.")
    d = pd.DataFrame(z["L"]).rename(columns=dict(k="Lags", aic="AIC", bic="BIC", hq="Hannan-Quinn", fpe="FPE", lr="LR", p="p-value"))[["Lags", "LR", "p-value", "FPE", "AIC", "Hannan-Quinn", "BIC"]]
    s = d.astype(object)
    for c in ("FPE", "AIC", "Hannan-Quinn", "BIC"):
        s[c] = [cell(a, 4) + (" ◄" if a == d[c].min() else "") for a in d[c]]
    R.table(s, "Lags of the system in levels", "◄ smallest value.", numbers=d)
    R.fig(pl.bars([str(i) for i in range(1, k + 1)], [f["lam"]], "Eigenvalue", "Relation"), "Eigenvalues")




def page_var():
    header("Vector autoregression", "hub", "Several series explained by their joint past: lags, tests of the system, causality, responses to shocks identified in seven ways, variance shares, historical decomposition, forecasts and scenarios, responses in moving windows.",
           "Sims (1980); Lütkepohl (2005); Kilian and Lütkepohl (2017); Pesaran and Shin (1998); Blanchard and Quah (1989); Rigobon (2003); Mertens and Ravn (2013); Uhlig (2005)", "varsoc, var, svar, irf, fcast; R packages vars, svars")
    p = panel()
    o = Opt("var", p)
    with st.container(border=True, key="opt_var"):
        c = st.columns([3, 1.8, 1.6, 1])
        vs = o.multi(c[0], "vars", "Series of the system, in order", p.vars, p.vars[:3], mx=10, help="The order matters for recursive shocks: a series reacts within the period only to the series before it.")
        o.sel(c[1], "how", "Series enter as", HOW, index=list(HOW).index("auto"))
        a = o.sel(c[2], "ic", "Lags by", LG)
        o.int(c[3], "k", "Lags" if a == "typed" else "Largest lag", min(8, max(2, len(p.df) // 25)) if a != "typed" else 2, 1, 24)
        if len(vs) < 2:
            st.warning("Choose at least two series.")
            st.stop()
        K.identify(o, p, vs, V.IDS)
        c = st.columns([1.6, 1.6, 1.3, 2.5])
        o.tog(c[0], "rob", "Robust standard errors", False, help="For the coefficients and the causality tests, when the variance of the errors changes.")
        mv = o.tog(c[1], "mov", "Responses in moving windows", False)
        o.int(c[2], "w", "Window, periods", max(30, len(p.df) // 3), 15, 5000, off=not mv)
        o.tog(c[3], "hold", "Forecast accuracy at the end of the sample", True)
        fixed(o, p, vs)

    def go_(cb):
        x = o.val
        vs = list(x["vars"])
        ex = [x["inst"]] if x["id"] == "iv" else []
        D, t, N, F, Fn = data(p, x, vs, mn=15)
        L = V.order_table(D, x["k"] if x["ic"] != "typed" else max(x["k"], min(4, len(D) // (6 * len(vs)))), F)
        pp = picklag(L, x["ic"], x["k"])
        M = V.Var(D, pp, F)
        z = dict(D=D, t=t, N=N, F=F, Fn=Fn, L=L, M=M, tm=t[pp:], pre=PE.orders(N, D))
        inst = None
        if ex:
            q = p.df.set_index("_t")[x["inst"]].reindex(z["tm"]).to_numpy(float)
            inst = q
        cb(.05)
        z["R"] = K.responses(M, x, p, vs, N, z["tm"], cb, inst)
        z["mov"] = None
        if x["mov"]:
            if x["w"] >= len(D) - 5:
                raise ModelError("The moving window is as long as the sample. Use a shorter one.")
            W, e = K.moving(D, F, pp, x["w"], x["id"], x["H"], np.array([v in x["cum"] for v in vs]))
            z["mov"] = dict(W=W, t=t[e], w=x["w"])
        cb(.95)
        H = max(6, min(len(D) // 5, 40))
        z["hold"] = V.holdout(D, pp, F, H) if x["hold"] and len(D) - H > M.q + M.k + 5 else None
        return z
    r = run(o, go_, "Estimate the system")
    if not r:
        return
    z, x = r["out"], r["val"]
    M, N = z["M"], z["N"]
    k = M.k
    R = report(o, r, "Vector autoregression")
    mr = np.abs(M.roots()).max()
    R.cards({"Periods": str(M.n), "Series": str(k), "Lags": str(M.p), "Coefficients per equation": str(M.q), "Largest root": cell(mr, 4), "Log-likelihood": cell(M.ll, 2), "Shocks": V.IDS[x["id"]].split(" (")[0]})
    if mr >= 1:
        R.note("The system is not stable: its largest root is not below one. Let the series enter in changes, or use the page “Error-correction model”.", "warning")
    T = ["Responses", "Variance shares", "Historical decomposition", "Forecasts", "Causality", "Estimates", "Lags", "Tests of the residuals", "Stability", "Moving windows", "Order of integration"]
    W = dict(zip(T, st.tabs(T)))
    with W["Responses"]:
        K.tab_irf(o, R, z["R"], x, p)
        P = z["R"]["P"]
        if x["id"] not in ("gen", "iv"):
            R.table(pd.DataFrame(P, columns=list(z["R"]["sn"].values()), index=N).reset_index(names="Series"), "Effects in the first period", "One column for each shock of one standard deviation.")
    with W["Variance shares"]:
        K.tab_fevd(o, R, z["R"], x)
    with W["Historical decomposition"]:
        K.tab_hd(o, R, z["R"], p, z["tm"], N)
    with W["Forecasts"]:
        K.tab_forecast(o, R, M, lambda H: ahead(z["F"], z["Fn"], z["t"], H, p, x["det"]) @ M.B[:M.nd], p, z["t"], N, x["H"], z["hold"])
    with W["Causality"]:
        tab_cause(o, R, z, x, p)
    with W["Estimates"]:
        tab_est(o, R, z, x, p)
    with W["Lags"]:
        lagtable(R, z["L"], k, M.p)
    with W["Tests of the residuals"]:
        K.tab_system(R, M, p, z["tm"], N, p.per, k * k * M.p)
    with W["Stability"]:
        K.tab_stability(R, M, p, z["tm"])
    with W["Moving windows"]:
        K.tab_moving(o, R, z["mov"], p, N)
    with W["Order of integration"]:
        order(R, z, p, N, z["D"], z["t"])


# ================================================================ error correction
def page_vecm():
    header("Error-correction model", "balance", "Series that share long-run relations: the relations, how fast each series returns to them, short-run effects, and everything a VAR gives, with shocks that can be permanent or transitory.",
           "Johansen (1995); Engle and Granger (1987); King, Plosser, Stock and Watson (1991); Gonzalo and Granger (1995); Gonzalo and Ng (2001); Pesaran and Shin (1996)", "vecrank, vec, veclmar, irf")
    p = panel()
    o = Opt("vecm", p)
    with st.container(border=True, key="opt_vecm"):
        c = st.columns([3, 2, 2.4])
        vs = o.multi(c[0], "vars", "Series of the system, in order", p.vars, p.vars[:3], mx=8)
        o.sel(c[1], "how", "Series enter as", {"lev": "As they are", "ln": "Logarithms"}, index=1 if (p.df[p.vars[:3]].min() > 0).all() else 0)
        o.sel(c[2], "case", "Deterministic terms", J.CASES, index=2)
        c = st.columns([1.5, 1, 1.8, 1, 2.2])
        a = o.sel(c[0], "ic", "Lags of the VAR by", {k: v for k, v in LG.items() if k in ("aic", "bic", "hq", "typed")})
        o.int(c[1], "k", "Lags" if a == "typed" else "Largest lag", 2 if a == "typed" else min(8, max(2, len(p.df) // 30)), 1, 24, help="Lags of the system in levels; the changes have one lag less.")
        b = o.sel(c[2], "rk", "Number of relations", {"trace": "By the trace test", "max": "By the largest eigenvalue", "typed": "Typed by me"})
        o.int(c[3], "r", "Relations", 1, 1, 7, off=b != "typed")
        o.multi(c[4], "norm", "Relations are normalised on", vs, [], help="One series for each relation; empty: the first series.")
        if len(vs) < 2:
            st.warning("Choose at least two series.")
            st.stop()
        K.identify(o, p, vs, K.IDV)
        fixed(o, p, vs, dets=None, label="Other short-run regressors, dummies, seasons")

    def go_(cb):
        x = o.val
        vs = list(x["vars"])
        k = len(vs)
        D, t, N, F, Fn = data(p, x, vs, mn=20, det="c")
        F, Fn = F[:, 1:], Fn[1:]
        un = F if F.shape[1] else None
        L = J.lagtab(D, x["k"], x["case"], None, un)
        kk = x["k"] if x["ic"] == "typed" else min(L, key=lambda q: q[x["ic"]])["k"]
        f = J.fit(D, kk, x["case"], None, None, un)
        S = J.null(f["n"], k, x["case"], None, None, None, 1999, 1)
        tab = J.ranktab(f, S, False)
        r = x["r"] if x["rk"] == "typed" else J.rank(tab, x["rk"])
        if x["rk"] == "typed" and r >= k:
            raise ModelError(f"With {k} series there are at most {k - 1} relations.")
        z = dict(auto=r)
        note = None
        if r == 0:
            note, r = "The test finds no long-run relation. One relation is imposed below so that the model can be shown; a VAR in changes is the better choice.", 1
        elif r == k:
            note, r = "The test finds as many relations as series: the series look stationary and a VAR in levels is the better choice. The model below uses one relation less.", k - 1
        nr = [vs.index(v) for v in x["norm"] if v in vs][:r]
        nr += [i for i in range(k) if i not in nr][:r - len(nr)]
        v = J.vecm(f, r, nr)
        U, Rt = J.dterms(len(D), x["case"], None, None, un)
        M = V.Vecm(D, f, v, U, Rt)
        z |= dict(D=D, t=t, N=N, F=F, Fn=Fn, L=L, f=f, v=v, M=M, tab=tab, r=r, note=note, tm=t[kk:], pre=PE.orders(N, D), kk=kk)
        inst = p.df.set_index("_t")[x["inst"]].reindex(z["tm"]).to_numpy(float) if x["id"] == "iv" else None
        cb(.05)
        z["R"] = K.responses(M, x, p, vs, N, z["tm"], cb, inst)
        z["hold"] = hold(D, kk, x["case"], un, r, nr)
        return z

    def hold(D, kk, case, un, r, nr):
        T = len(D)
        H = max(4, min(T // 5, 30))
        out = {h: ([], []) for h in (1, 4, 8)}
        for e in range(T - H, T):
            try:
                u = None if un is None else un[:e]
                if u is not None and (np.ptp(u, 0) == 0).any():
                    return None
                f = J.fit(D[:e], kk, case, None, None, u)
                M = V.Vecm(D[:e], f, J.vecm(f, r, nr), *J.dterms(e, case, None, None, u))
            except (ModelError, np.linalg.LinAlgError):
                return None
            mx = min(8, T - e)
            m, _ = V.forecast(M, mx, future(M, case, un[e:e + mx] if un is not None else None, mx, e))
            for h in out:
                if h <= mx:
                    out[h][0].append(D[e + h - 1] - m[h - 1])
                    out[h][1].append(D[e + h - 1] - D[e - 1])
        return {h: (np.array(a), np.array(b)) for h, (a, b) in out.items() if a}
    r = run(o, go_, "Estimate the system")
    if not r:
        return
    z, x = r["out"], r["val"]
    M, N, v, f, rk = z["M"], z["N"], z["v"], z["f"], z["r"]
    k = M.k
    R = report(o, r, "Error-correction model")
    R.cards({"Periods": str(f["n"]), "Series": str(k), "Lags in levels": str(z["kk"]), "Relations found": str(z["auto"]), "Relations used": str(rk), "Common trends": str(k - rk), "Log-likelihood": cell(f["ll"][rk], 2)})
    if z["note"]:
        R.note(z["note"], "warning")
    RL = N + (["Constant"] if x["case"] == 2 else ["Trend"] if x["case"] == 4 else [])
    T = ["Relations", "Adjustment and short run", "Restrictions and causality", "Responses", "Variance shares", "Historical decomposition", "Long-run properties", "Forecasts", "Rank and lags", "Tests of the residuals", "Stability", "Order of integration"]
    W = dict(zip(T, st.tabs(T)))
    x_ = p.time(z["tm"])
    lr = [f"Relation {i + 1}" for i in range(rk)]
    with W["Relations"]:
        tab_rel(o, R, z, x, p)
    with W["Adjustment and short run"]:
        tab_adj(o, R, z, x, p)
    with W["Restrictions and causality"]:
        tab_restr(o, R, z, x, p)
    with W["Responses"]:
        K.tab_irf(o, R, z["R"], x, p)
        st.caption("The series are integrated, so responses need not return to zero. Bands keep the long-run relations at their estimates.")
    with W["Variance shares"]:
        K.tab_fevd(o, R, z["R"], x)
    with W["Historical decomposition"]:
        K.tab_hd(o, R, z["R"], p, z["tm"], N)
    with W["Long-run properties"]:
        tab_long(o, R, z, x, p)
    with W["Forecasts"]:
        un = z["F"] if z["F"].shape[1] else None

        def ff(H):
            u = ahead(z["F"], z["Fn"], z["t"], H, p, "c") if un is not None else None
            return future(M, x["case"], u, H, len(M.Z))
        K.tab_forecast(o, R, M, ff, p, z["t"], N, x["H"], z["hold"])
    with W["Rank and lags"]:
        tab_rank(o, R, z, x, p)
    with W["Tests of the residuals"]:
        K.tab_system(R, M, p, z["tm"], N, p.per, k * k * (z["kk"] - 1) + k * rk, v["X"])
    with W["Stability"]:
        K.tab_stability(R, M, p, z["tm"], v["X"])
    with W["Order of integration"]:
        order(R, z, p, N, z["D"], z["t"])


def future(M, case, u, H, T):
    """Deterministic part of the levels in the periods T + 1 .. T + H."""
    t = np.arange(T + 1, T + H + 1.)
    U = np.column_stack([np.ones(H)] * (case >= 3) + [t] * (case == 5) + ([u] if u is not None else [])) if case >= 3 or u is not None else np.zeros((H, 0))
    F = U @ M.v["G"][M.r:M.r + M.nz]
    if M.r and case in (2, 4):
        F = F + (np.ones((H, 1)) if case == 2 else t[:, None]) @ M.b[M.k:] @ M.v["a"].T
    return F
