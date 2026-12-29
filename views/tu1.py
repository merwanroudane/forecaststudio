"""Unit roots in threshold autoregressions."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from scipy import stats
from engine import diag as G, lsq, turoot as E, ur
from engine.base import ModelError
from ui import plots as pl
from ui.colors import CAT
from ui.kit import Opt, advanced, header, panel, report, run
from ui.report import cell, pval
from . import diagtabs as dg
from .common import TR, draws_fig, series_data, star
from .regkit import STARS, VCE, coeftab, fitfig
from .thr1 import shade

KIND = {0: "Change over several periods, y(-1) − y(-1-m)", 1: "One change m periods ago", 2: "Level m periods ago"}
TRIM = {0: "15% on each side", 1: "10% on each side", 2: "5% on each side"}
INN = {0: "Drawn one by one", 1: "Signs changed (changing variance)", 2: "In blocks (dependence)"}
SWL = {"all": "All of them", "none": "None: only the constant and the level", "typed": "The ones I type"}
OTHER = {"ks": "Kapetanios-Shin", "bbc": "Bec-Ben Salem-Carrasco", "seo2": "Seo, two regimes", "seo3": "Seo, band", "tarma": "Threshold ARMA"}
P_ = "session"


def nums(s):
    return sorted({int(float(a)) for a in str(s).replace(",", " ").split()})


def page():
    header("Unit root with a threshold", "call_split", "Is the series stationary once a threshold is allowed, and in which regime? Threshold effect and unit root tested together, a unit root in one regime only, bands without adjustment, and threshold ARMA.",
           "Caner and Hansen (2001); Seo (2008); Kapetanios and Shin (2006); Bec, Ben Salem and Carrasco (2004); Chan, Giannerini, Goracci and Tong (2024)", "threshkit: thunitroot, thbandur; tarunitroot; GAUSS programs tar_ur and tar_ur_c of Hansen; R package tseriesTARMA")
    p = panel()
    o = Opt("urthr", p)
    with st.container(border=True, key="opt_urthr"):
        c = st.columns([1.5, 1.5, 1.5, 1.6, 1])
        o.sel(c[0], "y", "Series", p.vars)
        o.sel(c[1], "how", "Transformation", TR)
        o.sel(c[2], "det", "Deterministic terms", {"c": "Constant", "ct": "Constant and trend"})
        a = o.sel(c[3], "ic", "Lags of the changes by", {k: v for k, v in ur.ICN.items() if k != "fixed"} | {"fixed": "Typed by me"})
        o.int(c[4], "pmax", "Lags" if a == "fixed" else "Largest lag", 2 if a == "fixed" else min(12, max(2, len(p.df) // 25)), 1, 24)
        c = st.columns([2.6, 1.1, 1.5, 1.5, 1])
        k = o.sel(c[0], "kind", "The regime depends on", KIND, help="Caner and Hansen (2001) need a stationary switching variable, so a change of the series. With a level the asymptotic values of their tests do not hold: read the bootstrap ones.")
        o.int(c[1], "m2", "Longest delay m", 4, 1, 24)
        o.sel(c[2], "trim", "Periods left out of the search", TRIM)
        o.sel(c[3], "inn", "Bootstrap shocks", INN)
        o.int(c[4], "B", "Samples", 499, 99, 4999, step=100)
        o.multi(st.columns([1])[0], "oth", "Tests with the level as threshold", list(OTHER), list(OTHER), names=OTHER)
        with advanced("Which lags switch, joint test, bands, standard errors, seed"):
            c = st.columns([1.9, 1.4, 1.8, 1.2, 1.5, 1])
            w = o.sel(c[0], "sw", "Lags with other coefficients in each regime", SWL, help="With fewer coefficients that switch the tests gain power. The constant and the lagged level always switch.")
            o.text(c[1], "swl", "Lags that switch", "1", help="Used when you type them.")
            o.text(c[2], "jl", "Lags tested together", "", help="Numbers of lags, for example 2 3 4. Empty: all the lags that switch.")
            o.int(c[3], "mf", "Delay m, fixed", 0, 0, 24, help="0: the one with the smallest sum of squares.")
            o.sel(c[4], "vce", "Standard errors", VCE)
            o.int(c[5], "seed", "Random seed", 1, 0, 10 ** 6)
            c = st.columns([1.3, 1.3, 1.3, 1.3, 1.6])
            o.num(c[0], "kc", "Band width c", 3., .5, 10., step=.5, help="Kapetanios and Shin (2006): thresholds between the shares π − c/Tᵟ and π + c/Tᵟ of the sorted series, π the share below zero.")
            o.num(c[1], "kd", "Exponent δ", .5, .5, 1., step=.05)
            o.int(c[2], "kg", "Points of the grid", 20, 5, 60)
            o.int(c[3], "blk", "Length of the blocks", 0, 0, 60, help="0: 1.3 n^(1/3).")
            o.num(c[4], "pa", "Threshold ARMA: share left out", .25, .05, .4, step=.05)
        dg.options(o, 200)
    r = run(o, lambda cb: estimate(o.val, p, cb), "Run the tests")
    if not r:
        return
    z, x = r["out"], r["val"]
    C = z["C"]
    R = report(o, r, "Unit root with a threshold")
    i, t = C["i"], C["tab"]
    R.cards({"Threshold": cell(C["th"], 4), "Delay": C["m"], "Periods in the low / high regime": f"{C['low'].sum()} / {(~C['low']).sum()}", "p-value, threshold effect": pval(C["pw"]["null"][1]), "p-value, unit root (R1)": pval(C["pb"]["R1"][i]), "ADF": f"{cell(z['adf']['stat'], 3)}{star(z['adf']['p'])}"})
    N = ["Decision", "Before the threshold", "Threshold effect", "Unit root", "Estimates", "Regimes", "Bands and levels", "Threshold ARMA", "Model checks"]
    W = dict(zip(N, st.tabs(N)))
    for n, f in zip(N, (decide, before, effect, root, estimates, regimes, bands, tarma, checks)):
        with W[n]:
            f(R, z, x, p)
    R.export()


def estimate(x, p, cb):
    s, y, t = series_data(p, [x["y"]], x["how"], 40)[0]
    z = dict(nm=s, y=y, t=t)
    z["adf"] = A = ur.t_adf(y, x["det"], x["pmax"], x["ic"])
    z["lag"] = q = max(1, int(A["lag"]))
    m2 = min(x["m2"], q + (x["kind"] == 2))
    z["cut"] = m2 < x["m2"]
    mf = x["mf"] if 0 < x["mf"] <= m2 else 0
    z["mfbad"] = x["mf"] > m2
    sw = None if x["sw"] == "all" else [] if x["sw"] == "none" else [j for j in nums(x["swl"]) if 1 <= j <= q]
    free = list(range(1, q + 1)) if sw is None else sw
    J = [j for j in nums(x["jl"]) if j in free] or free
    z["J"] = J
    cb(.05)
    z["C"] = C = E.canerhansen(y, q, x["det"] == "ct", x["kind"], 1, m2, mf, x["trim"], sw, J, x["B"], x["inn"], x["blk"], x["seed"])
    cb(.5)
    B, d = x["B"], 2 if x["det"] == "ct" else 1
    g = dict(B=B, seed=x["seed"], blk=x["blk"])
    z["O"], z["bad"] = {}, []
    F = {"ks": lambda: E.kapshin(y, A["lag"], d, x["kc"], x["kd"], x["kg"], inn=x["inn"], **g), "bbc": lambda: E.bbc(y, A["lag"], d, (.15, .10, .05)[x["trim"]], inn=x["inn"], **g),
         "seo2": lambda: E.seo(y, A["lag"], False, **g), "seo3": lambda: E.seo(y, A["lag"], True, **g), "tarma": lambda: E.tarmaur(y, x["pa"], inn=x["inn"], **g)}
    for j, k in enumerate(x["oth"]):
        try:
            z["O"][k] = F[k]()
        except ModelError as e:
            z["bad"].append(str(e))
        cb(.5 + .35 * (j + 1) / len(x["oth"]))
    # ---- the model as a regression
    X, lo, D = C["X"], C["low"], ["Constant"] + (["Trend"] if C["trend"] else []) + [f"{s}(-1)"] + [f"Δ{s}(-{j})" for j in range(1, q + 1)]
    z["D"] = D
    S, Q = C["sw"], C["ns"]
    Z = np.column_stack([X[:, S] * lo[:, None], X[:, S] * ~lo[:, None], X[:, Q]])
    z["m"] = lsq.LS(C["d"], Z, [f"{D[j]} · low" for j in S] + [f"{D[j]} · high" for j in S] + [D[j] for j in Q], x["vce"])
    z["l"] = lsq.LS(C["d"], X, D, x["vce"])
    z["tm"] = t[len(t) - C["n"]:]
    z["bd"] = dg.compute(G.plain(z["m"]), x, cb)
    return z


def verdict(z):
    C = z["C"]
    i = C["i"]
    b = {k: v[i] for k, v in C["pb"].items()}
    ur_ = b["R1"] >= .05 and b["R2"] >= .05
    th = C["pw"]["null" if ur_ else "free"][1] < .05
    if ur_:
        a = "A unit root is not rejected in either regime"
    elif b["t1"] < .05 and b["t2"] < .05:
        a = "The series is stationary: the unit root is rejected in both regimes"
    elif b["t1"] < .05 or b["t2"] < .05:
        lo = b["t1"] < .05
        a = f"Partial unit root: the series returns to its equilibrium in the {'low' if lo else 'high'} regime and wanders like a random walk in the {'high' if lo else 'low'} one"
    else:
        a = "The unit root is rejected for both regimes together, but not for one of them alone, so the regime that brings the series back is not identified"
    return ur_, th, a


def decide(R, z, x, p):
    C, O = z["C"], z["O"]
    i, t = C["i"], C["tab"]
    ur_, th, a = verdict(z)
    R.note(a + ". " + ("A threshold effect is found at 5%." if th else "No threshold effect is found at 5%, so a linear unit root test is enough" + (" and more powerful." if ur_ else ".")), "warning" if ur_ or not th else "success")
    if z["cut"]:
        R.note(f"The delay cannot be longer than the lags of the changes ({z['lag']}{', plus one' if x['kind'] == 2 else ''}), so the search stops there.", "info")
    if z["mfbad"]:
        R.note("The fixed delay is longer than the search allows. The delay with the smallest sum of squares is used.", "warning")
    for b in z["bad"]:
        R.note(b, "warning")
    q = lambda D, a=.95: float(np.nanquantile(D, a))
    U = C["boot"]["null"]
    A = z["adf"]
    T = [("ADF, one regime", A["stat"], A["p"], A["cv"][1], "unit root", "one stationary regime")]
    e = "null" if ur_ else "free"
    T.append(("Threshold effect W, delay estimated", C["W"], C["pw"][e][1], q(C["boot"][e][2][:, 0]), "one regime", "two regimes"))
    for j, (k, n, alt) in enumerate((("R1", "R1, one-sided", "stationary in at least one regime"), ("R2", "R2, two-sided", "no unit root in both regimes"), ("t1", "−t, low regime", "stationary in the low regime"), ("t2", "−t, high regime", "stationary in the high regime"))):
        T.append((n, t[i, 3 + j], C["pb"][k][i], q(U[0][:, i, 1 + j]), "unit root in both regimes", alt))
    M = {"ks": ("Kapetanios-Shin, sup", "random walk inside a band"), "bbc": ("Bec-Ben Salem-Carrasco, sup", "stationary, three regimes"), "seo2": ("Seo, two regimes", "stationary, two regimes"), "seo3": ("Seo, band", "random walk inside a band"), "tarma": ("Threshold ARMA, sup LM", "stationary threshold ARMA")}
    for k, r in O.items():
        s, (pv, cv) = (r["stat"][0], r["pv"][0]) if k == "ks" else (r["stat"], r["pv"])
        T.append((M[k][0], s, pv, cv, "unit root", M[k][1]))
    d = pd.DataFrame([{"Test": n, "Statistic": cell(s, 3) + star(v), "p-value": pval(v), "5% value": c, "Null hypothesis": h, "Alternative": al, "At 5%": "Rejected" if v < .05 else "Not rejected"} for n, s, v, c, h, al in T])
    R.table(d, "All the tests", STARS + f" All p-values except the one of the ADF come from {x['B']} series simulated under the null hypothesis. Threshold effect: simulated {'with' if ur_ else 'without'} a unit root, as the tests below suggest.", numbers=pd.DataFrame([{"Test": n, "Statistic": s, "p-value": v, "5% value": c} for n, s, v, c, _, _ in T]))
    R.fig(dg.pfig([a[0] for a in T][::-1], [("p-value", [a[2] for a in T][::-1], pl.main()[0])], "p-value", 90 + 34 * len(T)), "p-values of the tests", "Shaded: rejected at 5%.")
    R.fig(regfig(z, p), f"{z['nm']} and its regimes")


def regfig(z, p):
    C = z["C"]
    y = z["y"][len(z["y"]) - C["n"]:]
    return pl.finish(shade(pl.lines(p.time(z["tm"]), [y], [z["nm"]], z["nm"], colors=[pl.INK]), p, z["tm"], (~C["low"]).astype(int), 2), 400, True)


def before(R, z, x, p):
    y, d = z["y"], x["det"]
    rows = []
    for n, f in (("ADF", lambda: ur.t_adf(y, d, x["pmax"], x["ic"])), ("Phillips-Perron", lambda: ur.t_pp(y, d)), ("DF-GLS", lambda: ur.t_dfgls(y, d, x["pmax"])), ("KPSS", lambda: ur.t_kpss(y, d))):
        q = f()
        for r in q if isinstance(q, list) else [q]:
            rows.append({"Test": r["name"] if isinstance(q, list) else n, "Statistic": cell(r["stat"], 3) + star(r["p"]), "p-value": pval(r["p"]), "5% value": r["cv"][1], "Null hypothesis": "stationary" if n == "KPSS" else "unit root"})
    R.table(pd.DataFrame(rows), "The usual tests, one regime", STARS)
    m, mx = z["l"], max(z["lag"], x["pmax"])
    dy = np.diff(y)
    n = len(dy) - mx
    L = []
    for q in range(mx + 1):
        Z = np.column_stack([np.ones(n)] + ([np.arange(n)] if d == "ct" else []) + [y[mx:-1]] + [dy[mx - j:len(dy) - j] for j in range(1, q + 1)])
        e = dy[mx:] - Z @ np.linalg.lstsq(Z, dy[mx:], rcond=None)[0]
        k, s = Z.shape[1], n * np.log(e @ e / n)
        r = e - e.mean()
        h = min(12, n // 5)
        a = np.array([r[j:] @ r[:-j] for j in range(1, h + 1)]) / (r @ r)
        lb = n * (n + 2) * np.sum(a ** 2 / (n - np.arange(1, h + 1)))
        L.append({"Lags": q, "AIC": s + 2 * k, "BIC": s + k * np.log(n), "Hannan-Quinn": s + 2 * k * np.log(np.log(n)), f"Ljung-Box p, {h} lags": float(stats.chi2.sf(lb, max(h - q, 1)))})
    g = pd.DataFrame(L)
    s = g.astype(object)
    for c in ("AIC", "BIC", "Hannan-Quinn"):
        s[c] = [cell(v, 2) + (" ◄" if v == g[c].min() else "") for v in g[c]]
    s.iloc[:, 4] = [pval(v) for v in g.iloc[:, 4]]
    R.table(s, "How many lags of the changes", f"◄ smallest. {z['lag']} used. The tests need residuals without autocorrelation, so a small p-value in the last column asks for more lags.", numbers=g)
    if z["adf"]["lag"] == 0:
        R.note("The rule chose no lags. The threshold model needs at least one, so one is used.", "info")
    coeftab(R, m.names, m.b, m.se, "One-regime model", f"Dependent variable: Δ{z['nm']}.", df=m.df)
    f = pl.grid(1, 2, [z["nm"], f"Δ{z['nm']}"])
    for j, v in enumerate((y, np.r_[np.nan, dy])):
        f.add_scatter(x=p.time(z["t"]), y=v, mode="lines", line=dict(color=pl.main()[0], width=1.6), showlegend=False, hovertemplate="%{y:.4g}<extra></extra>", row=1, col=j + 1)
    R.fig(pl.finish(f, 330), "The series and its changes")


def bytab(C, j, k, asy=None):
    """Statistic, simulated values and p-values for every delay."""
    U = C["boot"]["null"][0][:, :, j - 2]
    s = C["tab"][:, j]
    q = np.nanquantile(U, [.9, .95, .99], axis=0)
    d = {"Delay": C["ms"], "Statistic": s, "10%": q[0], "5%": q[1], "1%": q[2], "Bootstrap p": C["pb"][k] if k in C["pb"] else C["pw"]["null"][0]}
    if asy is not None:
        d["Asymptotic p"] = asy
    return pd.DataFrame(d)


def shown(d, C, col="Statistic"):
    s = d.astype(object)
    s["Delay"] = [f"{v} ◄" if v == C["m"] else str(v) for v in d["Delay"]]
    s[col] = [cell(v, 3) + star(q) for v, q in zip(d[col], d["Bootstrap p"])]
    for c in d.columns:
        if " p" in c:
            s[c] = [pval(v) for v in d[c]]
    return s


def effect(R, z, x, p):
    C = z["C"]
    F, U = C["boot"]["free"], C["boot"]["null"]
    R.table(pd.DataFrame([{"Series simulated": n, "W": cell(C["W"], 3) + star(C["pw"][k][1]), "10%": a[0], "5%": a[1], "1%": a[2], "p-value": pval(C["pw"][k][1])} for n, k, D in (("from the one-regime model as estimated", "free", F), ("from the one-regime model with a unit root", "null", U)) for a in [np.nanquantile(D[2][:, 0], [.9, .95, .99])]]), "Is there a threshold?", STARS + f" Null hypothesis: the same coefficients in both regimes. The delay ({C['best']}) is searched again in every sample. The first row is right for a stationary series and the second for a unit root; Caner and Hansen (2001) advise the larger p-value when you do not know.")
    d = bytab(C, 2, "W")
    q = np.nanquantile(F[0][:, :, 0], .95, axis=0)
    d.insert(5, "5%, stationary", q)
    d.insert(6, "p, stationary", C["pw"]["free"][0])
    R.table(shown(d, C), "For every delay", STARS + " ◄ the delay of the model. 10%, 5%, 1% and the bootstrap p-value: with a unit root.", numbers=d)
    f = pl.lines(C["ms"], [d["Statistic"], d["5%"], q], ["W", "5% value, unit root", "5% value, stationary"], "W", "Delay", colors=[pl.INK, CAT[1], CAT[2]], markers=True)
    R.fig(f, "Threshold effect by delay")
    n = [z["D"][j] for j in C["sw"]]
    g = pd.DataFrame({"Coefficient": n, "W": C["one"], "Bootstrap p": C["pone"]})
    s = g.astype(object)
    s["W"], s["Bootstrap p"] = [cell(a, 3) + star(b) for a, b in zip(C["one"], C["pone"])], [pval(b) for b in C["pone"]]
    if z["J"]:
        s.loc[len(s)] = [f"Lags {', '.join(map(str, z['J']))} together", cell(C["joint"], 3) + star(C["pjoint"]), pval(C["pjoint"])]
        g.loc[len(g)] = [s.iloc[-1, 0], C["joint"], C["pjoint"]]
    R.table(s, "Which coefficients change?", STARS + " Lags that do not change can keep one coefficient (options, “Lags with other coefficients in each regime”): the unit root tests gain power.", numbers=g)
    R.fig(draws_fig([("Stationary", F[2][:, 0], C["W"], float(np.nanquantile(F[2][:, 0], .95))), ("Unit root", U[2][:, 0], C["W"], float(np.nanquantile(U[2][:, 0], .95)))]), "Bootstrap distributions of W, delay estimated")
    path = search(C)
    f = pl.lines(path[0], [path[1]], ["W"], "W", f"Threshold, delay {C['m']}")
    f.add_vline(x=C["th"], line=dict(color=pl.INK, width=1.3, dash="dot"))
    f.add_hline(y=float(np.nanquantile(U[0][:, C["i"], 0], .95)), line=dict(color=pl.main()[2], width=1.6, dash="dash"), annotation_text="5% critical value")
    R.fig(f, "W for every threshold", "Dotted: the estimate, the threshold with the largest W.")


def search(C):
    q, X, d, S, Q = C["q"], C["X"], C["d"], C["sw"], C["ns"]
    G_ = E._chgrid(np.sort(q), C["p1"], 1 - C["p1"])
    K = 2 * len(S) + len(Q)
    W = []
    for g in G_:
        lo = (q < g)[:, None]
        if min(lo.sum(), (~lo).sum()) < C["k"] + 2:
            W.append(np.nan)
            continue
        Z = np.column_stack([X[:, S] * lo, X[:, S] * ~lo, X[:, Q]])
        e = d - Z @ np.linalg.lstsq(Z, d, rcond=None)[0]
        W.append((C["n"] - K) * (C["s0"] / (e @ e) - 1))
    return G_, np.array(W)


UN = {"R1": ("R1: one-sided", "Unit root in both regimes against a stationary series, in both regimes or in one of them"), "R2": ("R2: two-sided", "Unit root in both regimes against any other value"), "t1": ("−t in the low regime", "Large values: stationary in the low regime"), "t2": ("−t in the high regime", "Large values: stationary in the high regime")}


def root(R, z, x, p):
    C = z["C"]
    i = C["i"]
    if x["kind"] == 2:
        R.note("The switching variable is a level, which is not stationary under the null hypothesis. The asymptotic p-values do not hold here; use the bootstrap ones.", "warning")
    rows = []
    for j, k in enumerate(UN):
        a, v = C["cv"]["t" if k[0] == "t" else k], C["tab"][i, 3 + j]
        b = np.nanquantile(C["boot"]["null"][0][:, i, 1 + j], [.9, .95, .99])
        rows.append({"Test": UN[k][0], "Statistic": cell(v, 3) + star(C["pb"][k][i]), "Bootstrap p": pval(C["pb"][k][i]), "10%": b[0], "5%": b[1], "1%": b[2], "Asymptotic p": pval(C["pa"][k][i]), "Asymptotic 10%": a[0], "Asymptotic 5%": a[1], "Asymptotic 1%": a[2]})
    R.table(pd.DataFrame(rows), f"Unit root tests, delay {C['m']}", STARS + " Stars follow the bootstrap. Null hypothesis of every row: a unit root in both regimes. The asymptotic values bound the true ones, so they reject less often.")
    R.fig(draws_fig([(UN[k][0], C["boot"]["null"][0][:, i, 1 + j], C["tab"][i, 3 + j], float(np.nanquantile(C["boot"]["null"][0][:, i, 1 + j], .95))) for j, k in enumerate(UN)]), "Bootstrap distributions with a unit root")
    f = pl.grid(2, 2, [UN[k][0] for k in UN])
    for j, k in enumerate(UN):
        d = bytab(C, 3 + j, k, C["pa"][k])
        for n, v, c, dash in (("Statistic", d["Statistic"], pl.INK, "solid"), ("5%, bootstrap", d["5%"], CAT[1], "dash"), ("5%, asymptotic", [C["cv"]["t" if k[0] == "t" else k][1]] * len(d), CAT[2], "dot")):
            f.add_scatter(x=d["Delay"], y=v, mode="lines+markers" if n == "Statistic" else "lines", line=dict(color=c, width=2, dash=dash), name=n, showlegend=j == 0, hovertemplate="%{y:.3f}<extra>" + n + "</extra>", row=j // 2 + 1, col=j % 2 + 1)
    f.update_xaxes(title_text="Delay", row=2)
    R.fig(pl.finish(f, 540, True, False), "The tests for every delay", "Above the dashed line the unit root is rejected at 5%.")
    for j, k in enumerate(UN):
        d = bytab(C, 3 + j, k, C["pa"][k])
        R.table(shown(d, C), UN[k][0], UN[k][1] + ". ◄ the delay of the model.", numbers=d)


def estimates(R, z, x, p):
    C, m, D, s = z["C"], z["m"], z["D"], z["nm"]
    a, k = len(C["sw"]), len(C["ns"])
    q = {0: f"{s}(-1) − {s}(-{C['m'] + 1})", 1: f"Δ{s}(-{C['m']})", 2: f"{s}(-{C['m']})"}[x["kind"]]
    c = lambda b, n: " ".join(f"{'−' if v < 0 else '+'} {abs(v):.3g}·{w}" if w != "Constant" else f"{v:.3g}" for v, w in zip(b, n))
    n = [D[j] for j in C["sw"]]
    same = " " + c(m.b[2 * a:], [D[j] for j in C["ns"]]) if k else ""
    R.table(pd.DataFrame([{"Regime": r, "When": f"{q} {u} {cell(C['th'], 4)}", f"Δ{s} =": c(m.b[g], n) + same, "Periods": int(w.sum())} for r, u, g, w in (("Low", "<", slice(0, a), C["low"]), ("High", "≥", slice(a, 2 * a), ~C["low"]))]), "The estimated model")
    W = [{"Coefficient": n[j], "Low": m.b[j], "Error, low": m.se[j], "High": m.b[a + j], "Error, high": m.se[a + j]} for j in range(a)]
    d = pd.DataFrame(W)
    h = pd.DataFrame([{"Coefficient": w["Coefficient"], "Low regime": f"{cell(w['Low'], 4)}{star(2 * stats.t.sf(abs(w['Low'] / w['Error, low']), m.df))} ({cell(w['Error, low'], 4)})", "High regime": f"{cell(w['High'], 4)}{star(2 * stats.t.sf(abs(w['High'] / w['Error, high']), m.df))} ({cell(w['Error, high'], 4)})", "Difference": cell(w["High"] - w["Low"], 4)} for w in W])
    R.table(h, "The regimes side by side", STARS + f" Standard errors in parentheses. For {s}(-1) the stars use the usual distribution, which does not hold with a unit root: read the tab Unit root.", numbers=d)
    coeftab(R, m.names, m.b, m.se, "All the coefficients", f"Dependent variable: Δ{s}. The threshold is taken as known.", df=m.df)
    l = z["l"]
    N = C["n"]
    f = lambda e, k_: (N * np.log(e.ssr / N) + 2 * k_, N * np.log(e.ssr / N) + k_ * np.log(N))
    A, B = f(l, l.k), f(m, m.k + 1)
    R.table(pd.DataFrame([{"Model": u, "Sum of squares": e.ssr, "Residual standard deviation": np.sqrt(e.ssr / e.df), "R²": e.r2, "Parameters": k_, "AIC": v[0], "BIC": v[1]} for u, e, k_, v in (("One regime", l, l.k, A), ("Threshold", m, m.k + 1, B))]), "Against one regime", "The threshold counts as one parameter.")
    # ---- persistence
    r0 = 1 + C["trend"]
    rows, ro = [], []
    full = {"Low": 0, "High": a}
    for r, g in full.items():
        ph = np.zeros(z["lag"])
        for j, w in enumerate(C["sw"]):
            if w > r0:
                ph[w - r0 - 1] = m.b[g + j]
        for j, w in enumerate(C["ns"]):
            ph[w - r0 - 1] = m.b[2 * a + j]
        rho = m.b[g + r0]
        A_ = E.levels_of(rho, ph)
        e = np.roots(np.r_[1, -A_])
        ro.append(e)
        top = np.abs(e).max()
        rows.append({"Regime": r, f"Coefficient of {s}(-1)": rho, "Sum of the autoregressive coefficients": 1 + rho, "Largest root": top, "Half-life, periods": cell(np.log(.5) / np.log(top), 1) if top < 1 else "none", "Level it returns to": -m.b[g] / rho if rho < 0 and not C["trend"] else np.nan})
    R.table(pd.DataFrame(rows), "Persistence in each regime", "Half-life: if the series stayed in the regime. A largest root of one or more: no return in that regime alone.")
    u = np.linspace(0, 2 * np.pi, 200)
    f = go.Figure(go.Scatter(x=np.cos(u), y=np.sin(u), mode="lines", line=dict(color=pl.INK, width=1.2), name="Unit circle", hoverinfo="skip"))
    for j, (r, e) in enumerate(zip(full, ro)):
        f.add_scatter(x=e.real, y=e.imag, mode="markers", marker=dict(size=11, color=CAT[j + 1], symbol=["circle", "diamond"][j], line=dict(color="white", width=1)), name=r + " regime", hovertemplate="%{x:.3f}, %{y:.3f}")
    f.update_xaxes(title_text="Real part")
    f.update_yaxes(title_text="Imaginary part", scaleanchor="x")
    R.fig(pl.finish(f, 460, True, False), "Roots of the two regimes", "On the circle: a unit root. Inside: stationary.")


def regimes(R, z, x, p):
    C, s = z["C"], z["nm"]
    R.fig(regfig(z, p), "The series and its regimes")
    q = {0: f"{s}(-1) − {s}(-{C['m'] + 1})", 1: f"Δ{s}(-{C['m']})", 2: f"{s}(-{C['m']})"}[x["kind"]]
    f = pl.lines(p.time(z["tm"]), [C["q"]], [q], q)
    f.add_hline(y=C["th"], line=dict(color=pl.main()[2], width=2, dash="dash"))
    R.fig(f, "The switching variable and the threshold")
    lo = C["low"]
    g = np.r_[0, np.flatnonzero(np.diff(lo.astype(int))) + 1, len(lo)]
    v = [(lo[a], b - a) for a, b in zip(g[:-1], g[1:])]
    y = z["y"][len(z["y"]) - C["n"]:]
    rows = []
    for n, w, k in (("Low", lo, True), ("High", ~lo, False)):
        L = [b for a, b in v if a == k]
        rows.append({"Regime": n, "Periods": int(w.sum()), "Share, %": 100 * w.mean(), "Visits": len(L), "Mean length": np.mean(L), "Longest": max(L), f"Mean of {s}": y[w].mean(), f"Mean of Δ{s}": C["d"][w].mean(), f"Standard deviation of Δ{s}": C["d"][w].std(ddof=1), "of the residuals": z["m"].e[w].std(ddof=1)})
    R.table(pd.DataFrame(rows), "The two regimes")
    f = go.Figure()
    l = C["X"][:, 1 + C["trend"]]
    for j, (n, w) in enumerate((("Low", lo), ("High", ~lo))):
        c = CAT[j + 1]
        f.add_scatter(x=l[w], y=C["d"][w], mode="markers", marker=dict(size=6, color=c, opacity=.6), name=n + " regime", hovertemplate="%{x:.4g}, %{y:.4g}")
        b = z["m"].b[[0, 1 + C["trend"]]] if j == 0 else z["m"].b[[len(C["sw"]), len(C["sw"]) + 1 + C["trend"]]]
        u = np.array([l[w].min(), l[w].max()])
        f.add_scatter(x=u, y=C["d"][w].mean() + b[1] * (u - l[w].mean()), mode="lines", line=dict(color=c, width=3), name=n + ", fitted", hoverinfo="skip")
    f.update_xaxes(title_text=f"{s}(-1)")
    f.update_yaxes(title_text=f"Δ{s}")
    R.fig(pl.finish(f, 420, True, False), "Does the change depend on the level?", "A line that falls: the series is pulled back in that regime. A flat line: a unit root.")
    R.fig(fitfig(p, z["tm"], C["d"], z["m"].fit, f"Δ{s}", more={"One regime": z["l"].fit}), "Observed and fitted changes")


def surface(R, F, G_, title, note):
    f = go.Figure(go.Heatmap(x=G_, y=G_, z=F.T, colorscale=pl.scale(), colorbar=dict(title=dict(text="Wald", side="right"), thickness=14), hovertemplate="lower %{x:.4g}, upper %{y:.4g}: %{z:.2f}<extra></extra>"))
    i, j = np.unravel_index(int(np.nanargmax(F)), F.shape)
    f.add_scatter(x=[G_[i]], y=[G_[j]], mode="markers", marker=dict(size=14, symbol="x", color="white", line=dict(color=pl.INK, width=1.5)), hoverinfo="skip")
    f.update_xaxes(title_text="Lower threshold")
    f.update_yaxes(title_text="Upper threshold")
    R.fig(pl.finish(f, 430, unified=False), title, note)


def bandfig(z, p, v, lo, hi):
    f = pl.lines(p.time(z["t"]), [v], [z["nm"] + ", less its deterministic terms"], z["nm"], colors=[pl.INK])
    for h in dict.fromkeys((lo, hi)):
        f.add_hline(y=h, line=dict(color=pl.main()[2], width=1.8, dash="dash"))
    if hi > lo:
        f.add_hrect(y0=lo, y1=hi, fillcolor=pl.rgba(pl.main()[2], .1), line_width=0)
    return f


def bands(R, z, x, p):
    O = z["O"]
    if not set(O) & {"ks", "bbc", "seo2", "seo3"}:
        st.info("Choose at least one test with the level as threshold in the options.")
        return
    share = lambda v, a, b: 100 * float(((v > a) & (v <= b)).mean())
    rows = []
    if "ks" in O:
        k = O["ks"]
        for j, n in enumerate(("Sup", "Average", "Exponential average, in logs")):
            pv, c = k["pv"][j]
            a = k["cv"][j]
            rows.append({"Statistic": n, "Value": cell(k["stat"][j], 3) + star(pv), "Bootstrap p": pval(pv), "5%, bootstrap": c, "10%, asymptotic": a[0], "5%, asymptotic": a[1], "1%, asymptotic": a[2]})
        R.table(pd.DataFrame(rows), "Kapetanios and Shin (2006)", STARS + " Stars follow the bootstrap. Null hypothesis: unit root. Alternative: a random walk inside a band and return outside it. In samples of a few hundred periods the asymptotic values reject a true unit root too often, so the bootstrap is the one to read.")
        surface(R, k["F"], k["G"], "Kapetanios-Shin: Wald statistic for the two thresholds", "Cross: the largest value.")
        R.fig(bandfig(z, p, k["x"], k["r1"], k["r2"]), "Kapetanios-Shin: the band", f"Shaded: the band without adjustment, {share(k['x'], k['r1'], k['r2']):.0f}% of the periods." if k["r2"] > k["r1"] else "The two thresholds are equal: the largest statistic needs no band.")
    if "bbc" in O:
        b = O["bbc"]
        R.table(pd.DataFrame([{"Sup Wald": cell(b["stat"], 3) + star(b["pv"][0]), "Bootstrap p": pval(b["pv"][0]), "5%, bootstrap": b["pv"][1], "Half-width of the band": b["th"], "Periods inside, %": share(np.abs(b["x"]), -1, b["th"])}]), "Bec, Ben Salem and Carrasco (2004)", STARS + " A band of the same width on both sides, with its own slope inside, above and below.")
        f = pl.lines(b["G"], [b["W"]], ["Wald"], "Wald statistic", "Half-width of the band")
        f.add_hline(y=b["pv"][1], line=dict(color=pl.main()[2], width=1.6, dash="dash"), annotation_text="5% critical value")
        R.fig(f, "Bec-Ben Salem-Carrasco: Wald statistic by width")
        R.fig(bandfig(z, p, b["x"], -b["th"], b["th"]), "Bec-Ben Salem-Carrasco: the band")
    S = [(n, O[k]) for k, n in (("seo2", "Two regimes"), ("seo3", "Random walk inside a band")) if k in O]
    if S:
        R.table(pd.DataFrame([{"Alternative": n, "Sup Wald": cell(r["stat"], 3) + star(r["pv"][0]), "Bootstrap p": pval(r["pv"][0]), "5%, bootstrap": r["pv"][1], "Lower threshold": r["r1"], "Upper threshold": r["r2"], "Slope below": r["a"][0], "Slope above": r["a"][1], "Block": r["block"]} for n, r in S]), "Seo (2008)", STARS + " The series less its mean. Residual-based block bootstrap, valid with autocorrelated and nonlinear errors; the thresholds stay inside the range of the data.")
        if "seo2" in O:
            r = O["seo2"]
            f = pl.lines(r["G"], [r["F"][:, 0]], ["Wald"], "Wald statistic", f"Threshold of {z['nm']}, less its mean")
            f.add_hline(y=r["pv"][1], line=dict(color=pl.main()[2], width=1.6, dash="dash"), annotation_text="5% critical value")
            f.add_vline(x=r["r1"], line=dict(color=pl.INK, width=1.3, dash="dot"))
            R.fig(f, "Seo: Wald statistic for every threshold")
        if "seo3" in O:
            r = O["seo3"]
            surface(R, r["F"], r["G"], "Seo: Wald statistic for the two thresholds of the band", "Cross: the largest value.")
            R.fig(bandfig(z, p, r["x"], r["r1"], r["r2"]), "Seo: the band")
    D = [("Kapetanios-Shin, sup", O["ks"]["draws"][:, 0], O["ks"]["stat"][0], O["ks"]["pv"][0][1])] if "ks" in O else []
    D += [(n, O[k]["draws"], O[k]["stat"], O[k]["pv"][1]) for k, n in (("bbc", "Bec-Ben Salem-Carrasco"), ("seo2", "Seo, two regimes"), ("seo3", "Seo, band")) if k in O]
    R.fig(draws_fig([(n, d[np.isfinite(d)], s, c) for n, d, s, c in D]), "Bootstrap distributions with a unit root")


def tarma(R, z, x, p):
    r = z["O"].get("tarma")
    if not r:
        st.info("Choose the threshold ARMA test in the options.")
        return
    R.table(pd.DataFrame([{"Sup LM": cell(r["stat"], 3) + star(r["pv"][0]), "Bootstrap p": pval(r["pv"][0]), "5%, bootstrap": r["pv"][1], "At the threshold": r["th"], "Moving-average coefficient": r["ma"], "Drift": r["drift"], "Error variance": r["s2"]}]), "Unit root with a moving average against threshold ARMA", STARS + f" Null hypothesis: Δ{z['nm']} is a moving average of order one. A moving average distorts the autoregressive tests; this one keeps its level with it.")
    if abs(r["ma"]) > .95:
        R.note("The moving-average coefficient is close to one in absolute value: the series may have been differenced once too often.", "warning")
    f = pl.lines(r["G"], [r["F"]], ["LM"], "Lagrange multiplier statistic", f"Threshold of {z['nm']}(-1)")
    f.add_hline(y=r["pv"][1], line=dict(color=pl.main()[2], width=1.6, dash="dash"), annotation_text="5% critical value")
    f.add_vline(x=r["th"], line=dict(color=pl.INK, width=1.3, dash="dot"))
    R.fig(f, "The statistic for every threshold")
    d = r["draws"]
    R.fig(draws_fig([("Sup LM", d[np.isfinite(d)], r["stat"], r["pv"][1])]), "Bootstrap distribution with a unit root")


def checks(R, z, x, p):
    dg.tabs(R, z["m"], p, z["tm"], z["bd"])
