"""Foresight with data: probabilistic scenarios, stress tests, cones for decades, substitution, learning, backcasting, trend impact, early warnings.

Developed by Dr Merwan Roudane (merwanroudane920@gmail.com, https://github.com/merwanroudane).
"""
import warnings
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from scipy import optimize, stats
from engine import fores as F
from engine.base import ModelError
from engine.cond import Var, solve
from ui import cp, fp, plots as pl
from ui.colors import CAT
from .foresight import GREY, INK, NC
from .page import EX, T, page
from .sheet import clean, sheet


def ur(z, name):
    """ADF and KPSS in one place."""
    from statsmodels.tsa.stattools import adfuller, kpss
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        a = adfuller(z, regression="ct", autolag="AIC")
        k = kpss(z, regression="ct", nlags="auto")
    return [T(f"{name}: ADF with trend", "Unit root", a[0], f"{a[2]} lags", a[1], "Trend with stationary deviations", "A unit root is not rejected"),
            T(f"{name}: KPSS with trend", "Trend with stationary deviations", k[0], f"{k[2]} lags", k[1], "Shocks last", "Not rejected")]


def lb(e, m=None):
    n = len(e)
    m = m or min(10, max(2, n // 5))
    e = e - e.mean()
    r = np.array([e[k:] @ e[:-k] for k in range(1, m + 1)]) / (e @ e)
    q = n * (n + 2) * (r ** 2 / (n - np.arange(1, m + 1))).sum()
    return q, m, stats.chi2.sf(q, m)


def dates(x, t, H):
    f = np.arange(t[-1] + 1, t[-1] + 1 + H)
    return f, x.time(t), x.time(f), [x.tlab(k) for k in f]


def one(o, x, c, n, label, default=None, skip=()):
    vs = [v for v in x.vars if v not in skip]
    return o.sel(c, n, label, vs, index=vs.index(default) if default in vs else 0)


def past(f, xp, y, name, k=0):
    f.add_scatter(x=xp, y=y, mode="lines", name=name, line=dict(color=INK, width=2.2))


def band(f, x, lo, hi, c, name, op=.16):
    f.add_scatter(x=np.r_[x, x[::-1]] if not hasattr(x, "append") else list(x) + list(x)[::-1], y=np.r_[hi, lo[::-1]], fill="toself", fillcolor=pl.rgba(c, op), line=dict(width=0), hoverinfo="skip", name=name)


# ==================================================================== common VAR
def var_opts(o, x, n0, h):
    e = EX.get(getattr(x, "example", None) or "", {})
    vs = list(x.vars)
    c = st.columns([4, 1, 1, 1])
    d = [v for v in n0 if v in vs] or [v for v in [e.get("target")] + list(e.get("x", [])) if v in vs][:4] or vs[:4]
    v = o.multi(c[0], "v", "Series of the system", vs, d, "Two to eight series. The first is the main one.")
    if len(v) < 2 or len(v) > 8:
        st.warning("Choose two to eight series.")
        st.stop()
    a = dict(v=list(v))
    a["p"] = o.int(c[1], "p", "Lags", 2, 1, 12)
    a["H"] = o.int(c[2], "H", "Periods ahead", h, 2, 60)
    a["lam"] = o.num(c[3], "lam", "Tightness of the prior", .2, 0., 10., "0: no prior. Small: close to a random walk or to white noise.", .05)
    return a


def var_diag(out, M, v):
    r = M.stable(M.B)
    te = []
    U = M.U
    for i, k in enumerate(v):
        q, m, p = lb(U[:, i])
        te.append(T(f"{k}: Ljung-Box", "No memory left in the errors", q, f"χ²({m})", p, "Add lags", "Fine"))
        q, m, p = lb(U[:, i] ** 2)
        te.append(T(f"{k}: ARCH (McLeod-Li)", "Constant variance", q, f"χ²({m})", p, "Bands are too narrow in stormy times", "Fine"))
        jb = stats.jarque_bera(U[:, i])
        te.append(T(f"{k}: Jarque-Bera", "Normal errors", jb[0], "χ²(2)", jb[1], "Extreme values are more likely than assumed", "Fine"))
    out.tests(te, "Tests of the errors of the system")
    out.note(f"Largest root of the system: {r:.3f}. " + ("Shocks last for ever." if r >= .999 else f"Half of a shock is gone after about {np.log(.5) / np.log(r):.0f} periods." if r > .05 else ""), "info" if r < 1.01 else "warning")
    out.fig(lambda: pl.heat(np.corrcoef(U.T), v, v, "Correlation", -1, 1, mid=0), "Errors that come together")


# ==================================================================== scenarios with a model
def _o1(o, x):
    a = var_opts(o, x, ["growth", "inflation", "interest", "unemployment"] if getattr(x, "example", None) == "macro" else [], 12)
    v = a["v"]
    Y, t = x.get(v)
    if len(Y) < 30:
        st.warning("At least 30 periods in common are needed.")
        st.stop()
    m, s, l = Y.mean(0), Y.std(0), Y[-1]
    r = lambda q: float(f"{q:.3g}")
    R = [{"Scenario": "Baseline", "Probability": .5} | {k: None for k in v}, {"Scenario": "Strong upswing", "Probability": .25} | {k: None for k in v}, {"Scenario": "Crisis", "Probability": .25} | {k: None for k in v}]
    R[1][v[0]], R[2][v[0]] = r(l[0] + .9 * s[0]), r(l[0] - 1.6 * s[0])
    if len(v) > 2:
        R[2][v[-1]] = r(l[-1] + 1.2 * s[-1])
    a["S"] = sheet(o, "S", "Scenarios: value of each series at the end of the shock", pd.DataFrame(R).astype({k: float for k in v}), tuple(v), rows="dynamic", help="Empty: free, the model decides. The way from today is a straight line.")
    c = st.columns(4)
    a["h1"] = o.int(c[0], "h1", "The value is reached after … periods", min(4, a["H"]), 1, a["H"])
    a["hold"] = o.sel(c[1], "hold", "Afterwards", {"free": "The model decides", "keep": "The value is kept"})
    a["lim"] = o.text(c[2], "lim", "Limit of interest for the first series", "", "Optional: probability of being below it.")
    a["B"] = o.int(c[3], "B", "Simulations", 2000, 200, 20000, step=200)
    try:
        a["lim"] = float(a["lim"]) if a["lim"].strip() else None
    except ValueError:
        st.error("The limit must be a number.")
        st.stop()
    return a


def _c1(out, x, a, cb):
    v, H, p = a["v"], a["H"], a["p"]
    Y, t = x.get(v)
    m = len(v)
    S = clean(a["S"], "Scenario", [], 1)
    for k in v + ["Probability"]:
        S[k] = pd.to_numeric(S[k], errors="coerce")
    pr = S["Probability"].fillna(0).clip(lower=0).to_numpy(float)
    if pr.sum() <= 0:
        raise ModelError("Give at least one scenario a probability above zero.")
    pr = pr / pr.sum()
    N = list(S["Scenario"].astype(str))
    M = Var(Y, p, lam=a["lam"])
    f, xp, xf, lf = dates(x, t, H)
    out.tab("Before: the system")
    out.table(pd.DataFrame({"Series": v, "Today": Y[-1], "Mean": Y.mean(0), "Std. deviation": Y.std(0, ddof=1), "Lowest": Y.min(0), "Highest": Y.max(0)}), "Series", f"{x.tlab(t[0])} to {x.tlab(t[-1])}, {len(Y)} periods.")
    te = []
    for i, k in enumerate(v):
        te += ur(Y[:, i], k)
    out.tests(te, "Do shocks last?")
    var_diag(out, M, v)
    cb(.1)
    y0, R = M.path(M.B, H), M.load(M.B, M.V, H)
    G = np.random.default_rng(1)
    P, D, rows, Cs = {}, {}, [], []
    dr = [M.draw(G) for _ in range(40)]
    dr = [d for d in dr if M.stable(d[0]) < 1.02] or [(M.B, M.V)]
    for i, k in enumerate(N):
        C = np.full((H, m), np.nan)
        for j, c in enumerate(v):
            z = S[c].iloc[i]
            if np.isfinite(z):
                C[:a["h1"], j] = Y[-1, j] + (z - Y[-1, j]) * np.arange(1, a["h1"] + 1) / a["h1"]
                if a["hold"] == "keep":
                    C[a["h1"]:, j] = z
        mean, V, e, q, nc = solve(y0, R, C)
        P[k] = mean
        Z = []
        for B_, V_ in dr:
            mm, VV, *_ = solve(M.path(B_, H), M.load(B_, V_, H), C)
            w, U = np.linalg.eigh((VV + VV.T) / 2)
            Z.append(mm.ravel()[None] + (G.standard_normal((max(a["B"] // len(dr), 5), H * m)) * np.sqrt(np.maximum(w, 0))) @ U.T)
        D[k] = np.vstack(Z).reshape(-1, H, m)
        Cs.append(C)
        big = np.abs(e.reshape(H, m)).max() if nc else 0
        rows.append({"Scenario": k, "Probability": pr[i], "Conditions": nc, "Distance": q, "p-value of the distance": stats.chi2.sf(q, nc) if nc else np.nan, "Largest shock (std. deviations)": big, "Reading": "The forecast of the model" if not nc else "Extreme: outside of what the past knows" if stats.chi2.sf(q, nc) < .01 else "Unusual" if stats.chi2.sf(q, nc) < .1 else "Plausible"})
        cb(.1 + .5 * (i + 1) / len(N))
    out.tab("Scenarios")
    ix = max(0, len(Y) - 5 * H)
    for j, c in enumerate(v):
        def fig(j=j):
            f_ = go.Figure()
            past(f_, xp[ix:], Y[ix:, j], c)
            for i, k in enumerate(N):
                q = np.quantile(D[k][:, :, j], [.1, .9], axis=0)
                band(f_, xf, q[0], q[1], CAT[i % len(CAT)], f"{k}, 80%", .12)
                f_.add_scatter(x=xf, y=P[k][:, j], mode="lines+markers", name=k, line=dict(color=CAT[i % len(CAT)], width=2.5), marker=dict(size=5))
            return pl.finish(f_, 420, True)
        out.fig(fig, f"{v[j]}")
    e = [min(3, H - 1), H - 1]
    out.table(pd.DataFrame([{"Scenario": k, "Series": c} | {f"{lf[q]}": P[k][q, j] for q in dict.fromkeys(e)} | {"Mean over the horizon": P[k][:, j].mean(), "Difference to the free forecast at the end": P[k][-1, j] - y0[-1, j]} for k in N for j, c in enumerate(v)]), "Values")
    out.table(pd.DataFrame({"Period": lf} | {f"{k}: {c}": P[k][:, j] for k in N for j, c in enumerate(v)}), "All paths")
    out.tab("Plausibility")
    out.table(pd.DataFrame(rows), "How far is each scenario from what the past suggests?", "Distance: sum of the squared shocks that are needed. Improbable scenarios are allowed in a stress test, but their probability above should be small.")
    Hs = []
    for j, c in enumerate(v):
        d = Y[a["h1"]:, j] - Y[:-a["h1"], j]
        for i, k in enumerate(N):
            z = S[c].iloc[i]
            if np.isfinite(z):
                w = z - Y[-1, j]
                Hs.append({"Scenario": k, "Series": c, f"Change over {a['h1']} periods": w, "Such a change or larger in the past, %": 100 * ((d >= w) if w > 0 else (d <= w)).mean(), "Largest in the past, same direction": d.max() if w > 0 else d.min()})
    if Hs:
        out.table(pd.DataFrame(Hs), "Compared with history")
    out.tab("All scenarios together")
    n1 = 6000
    mix = np.vstack([D[k][G.integers(0, len(D[k]), max(1, int(round(n1 * w))))] for k, w in zip(N, pr) if w > 0])
    ta = [.05, .1, .25, .75, .9, .95]
    out.fig(lambda: fp.fan(xp[ix:], Y[ix:, 0], xf, mix[:, :, 0].mean(0), np.quantile(mix[:, :, 0], ta, axis=0).T, ta, v[0], median=np.quantile(mix[:, :, 0], .5, axis=0)), f"{v[0]}: mixture of the scenarios", "Weights: the probabilities.")
    out.fig(lambda: cp.dens({k: D[k][:, -1, 0] for k in N} | {"Mixture": mix[:, -1, 0]}, f"{v[0]}, {lf[-1]}"), "Distributions at the end")
    q = [.05, .25, .5, .75, .95]
    t1 = [{"Distribution": k} | {f"{100 * u:.0f}%": w for u, w in zip(q, np.quantile(Z[:, -1, 0], q))} | {"Mean": Z[:, -1, 0].mean()} | ({f"Probability below {a['lim']:g}, %": 100 * (Z[:, -1, 0] < a["lim"]).mean()} if a["lim"] is not None else {}) for k, Z in list(D.items()) + [("Mixture", mix)]]
    out.table(pd.DataFrame(t1), f"{v[0]} at the end")
    u = np.array([D[k][:, -1, 0].mean() for k in N])
    s = np.array([D[k][:, -1, 0].var() for k in N])
    tot = pr @ s + pr @ (u - pr @ u) ** 2
    out.note(f"Uncertainty at the end: {100 * (pr @ (u - pr @ u) ** 2) / tot:.0f}% comes from not knowing which scenario, the rest from the range within the scenarios.")
    cb(.7)
    out.tab("After: does conditioning help?")
    use = [j for j in range(1, m) if S[v[j]].notna().any()] or [m - 1]
    h = min(4, H)
    first = max(int(.6 * len(Y)), p + 2 * m + 12)
    E = {"free": [], "cond": [], "last": []}
    for i in range(first, len(Y) - h + 1):
        Mi = Var(Y[:i], p, lam=a["lam"])
        yy, RR = Mi.path(Mi.B, h), Mi.load(Mi.B, Mi.V, h)
        C = np.full((h, m), np.nan)
        C[:, use] = Y[i:i + h][:, use]
        E["free"].append(Y[i:i + h, 0] - yy[:, 0]), E["cond"].append(Y[i:i + h, 0] - solve(yy, RR, C)[0][:, 0]), E["last"].append(Y[i:i + h, 0] - Y[i - 1, 0])
        cb(.7 + .3 * (i - first + 1) / (len(Y) - h + 1 - first))
    E = {k: np.array(w) for k, w in E.items()}
    if len(E["free"]) >= 5:
        r_ = {k: np.sqrt((w ** 2).mean(0)) for k, w in E.items()}
        out.table(pd.DataFrame({"Horizon": np.arange(1, h + 1), "Last value": r_["last"], "Free forecast": r_["free"], "With the true path of " + ", ".join(v[j] for j in use): r_["cond"], "Gain, %": 100 * (1 - r_["cond"] / r_["free"])}), f"RMSE for {v[0]}, {len(E['free'])} past dates", "If the conditions had been known: a gain shows that the scenario variables carry information on the first series.")
        d = (E["free"] ** 2 - E["cond"] ** 2)[:, -1]
        L = max(h - 1, 1)
        g = d - d.mean()
        w = g @ g / len(d) + 2 * sum((1 - k / (L + 1)) * (g[k:] @ g[:-k]) / len(d) for k in range(1, min(L, len(d) - 1) + 1))
        z = d.mean() / np.sqrt(max(w, 1e-300) / len(d))
        out.tests([T(f"Diebold-Mariano, {h} periods ahead", "The conditions do not help", z, "normal", stats.norm.sf(z), "They help", "No clear gain")], "Test")
    b = int(np.argmax(pr))
    out.head().cards({"Scenarios": len(N), "Series": m, "Most likely": N[b], f"{v[0]} at the end, mixture": mix[:, -1, 0].mean(), "90% range": f"{np.quantile(mix[:, -1, 0], .05):.3g} to {np.quantile(mix[:, -1, 0], .95):.3g}"})
    out.good(f"{v[0]} by {lf[-1]}: " + "; ".join(f"{k} {P[k][-1, 0]:.3g}" for k in N) + f". Weighted: {pr @ u:.3g}.")


page("fsmodel", "Scenarios with probabilities and a model", "stacked_line_chart", "Conditional paths, plausibility, mixture of the scenarios, test of the conditions", "Writes scenarios as numbers, lets a model fill in the other series, measures how plausible each one is and joins them by their probabilities.", "Waggoner and Zha (1999); Antolín-Díaz, Petrella and Rubio-Ramírez (2021); Doan, Litterman and Sims (1984)", "", "macro", _o1, _c1, "Run the scenarios")


# ==================================================================== stress test
def _o2(o, x):
    a = var_opts(o, x, ["growth", "unemployment", "interest", "spread"] if getattr(x, "example", None) == "macro" else [], 12)
    v = a["v"]
    c = st.columns(5)
    a["y"] = o.sel(c[0], "y", "Series at risk", v)
    a["bad"] = o.sel(c[1], "bad", "Bad is", {-1: "low", 1: "high"})
    Y, t = x.get(v)
    j = v.index(a["y"])
    a["lim"] = o.num(c[2], "lim", "Critical value", float(f"{np.quantile(Y[:, j], .05 if a['bad'] < 0 else .95):.3g}"), None, None, "For the reverse stress test: what must happen to reach it?")
    a["pl"] = o.sel(c[3], "pl", "Plausibility of the worst case", {.25: "1 in 4", .1: "1 in 10", .05: "1 in 20", .01: "1 in 100", .001: "1 in 1000"}, index=2)
    a["at"] = o.int(c[4], "at", "Worst value after … periods", min(4, a["H"]), 1, a["H"])
    d = pd.DataFrame({"Series": v, "Shock in std. deviations": [0.] * (len(v) - 1) + [3.]})
    a["S"] = sheet(o, "S", "Own shock today", d, tuple(v), cfg={"Series": NC.TextColumn(disabled=True)}, load=False)
    a["how"] = o.sel(st.columns(3)[0], "how", "The other series today", {"gen": "Move as they usually do together", "alone": "Stay as they are"})
    return a


def _c2(out, x, a, cb):
    v, H, p, b = a["v"], a["H"], a["p"], a["bad"]
    Y, t = x.get(v)
    m, j = len(v), v.index(a["y"])
    M = Var(Y, p, lam=a["lam"])
    f, xp, xf, lf = dates(x, t, H)
    out.tab("Before: the system")
    var_diag(out, M, v)
    sd = np.sqrt(np.diag(M.V))
    U = M.U / sd
    out.table(pd.DataFrame({"Series": v, "Std. deviation of a shock": sd, "Largest fall (std. dev.)": U.min(0), "When": [x.tlab(t[p + i]) for i in U.argmin(0)], "Largest rise (std. dev.)": U.max(0), "When ": [x.tlab(t[p + i]) for i in U.argmax(0)], "Beyond 2 std. dev., %": 100 * (np.abs(U) > 2).mean(0)}), "Shocks of the past", "Normal errors: 4.6% beyond two.")
    y0, R = M.path(M.B, H), M.load(M.B, M.V, H)
    Pc = np.linalg.cholesky(M.V)
    first = np.linalg.solve(Pc, np.eye(m))
    ph = R[:, :m] @ first                                                      # effect of errors of the first period
    res = lambda u: (ph @ u).reshape(H, m)
    z = pd.to_numeric(a["S"]["Shock in std. deviations"], errors="coerce").fillna(0).to_numpy(float) * sd
    k = np.flatnonzero(z)
    if not len(k):
        raise ModelError("Give at least one series a shock different from zero.")
    u = z.copy()
    if a["how"] == "gen" and len(k) < m:
        o = np.setdiff1d(np.arange(m), k)
        u[o] = M.V[np.ix_(o, k)] @ np.linalg.solve(M.V[np.ix_(k, k)], z[k])
    md = float(u @ np.linalg.solve(M.V, u))
    X1 = y0 + res(u)
    # worst case with shocks along the path until a["at"]
    r_ = R[(a["at"] - 1) * m + j]
    rad = np.sqrt(stats.chi2.ppf(1 - a["pl"], a["at"] * m))
    s1 = np.linalg.norm(r_)
    e = b * r_ / s1 * stats.norm.ppf(1 - a["pl"])
    X2 = y0 + (R @ e).reshape(H, m)
    gap = a["lim"] - y0[a["at"] - 1, j]
    need = gap / s1
    e3 = r_ / s1 * need
    X3 = y0 + (R @ e3).reshape(H, m)
    cb(.3)
    out.tab("Stress")
    L = {"Without stress": y0, "Own shock": X1, f"Worst case, {100 * a['pl']:g}%": X2, "Way to the critical value": X3}
    ix = max(0, len(Y) - 5 * H)
    for i in [j] + [q for q in range(m) if q != j]:
        def fig(i=i):
            g = go.Figure()
            past(g, xp[ix:], Y[ix:, i], v[i])
            for q, (n, Z) in enumerate(L.items()):
                g.add_scatter(x=xf, y=Z[:, i], mode="lines", name=n, line=dict(color=(GREY, CAT[0], CAT[1], CAT[2 % len(CAT)])[q], width=2.5, dash="dash" if q == 0 else "solid"))
            if i == j:
                g.add_hline(y=a["lim"], line=dict(color="#C0392B", dash="dot"), annotation_text="critical value")
            return pl.finish(g, 420, True)
        out.fig(fig, v[i])
    w = np.argmin if b < 0 else np.argmax
    out.table(pd.DataFrame([{"Case": n, "Worst value": Z[w(Z[:, j]), j], "Reached": lf[w(Z[:, j])], "At the end": Z[-1, j], "Loss against no stress, worst": (Z - y0)[w((Z - y0)[:, j]), j], "Periods beyond the critical value": int((b * (Z[:, j] - a["lim"]) >= 0).sum())} for n, Z in L.items()]), a["y"])
    out.table(pd.DataFrame({"Series": v, "Own shock": u, "In std. deviations": u / sd}), "Shock of today", f"Distance {md:.1f}; a shock as large or larger comes once in {1 / max(stats.chi2.sf(md, m), 1e-12):,.0f} periods if the errors are normal.")
    out.tab("Worst case")
    En = e.reshape(H, m)[:a["at"]]
    out.table(pd.DataFrame({"Period": lf[:a["at"]]} | {f"{c}, shock in std. dev.": (En @ Pc.T / sd)[:, i] for i, c in enumerate(v)}), f"Worst path with probability {100 * a['pl']:g}%", f"The most likely way in which {a['y']} becomes as bad as its {100 * a['pl']:g}% quantile in {lf[a['at'] - 1]}.")
    out.fig(lambda: pl.heat(np.abs(En @ Pc.T / sd).T, lf[:a["at"]], v, "|Shock|"), "Where do the shocks come?")
    pv = stats.norm.sf(b * need) if b * gap > 0 else 1.
    out.table(pd.DataFrame({"Item": ["Critical value", f"Forecast for {lf[a['at'] - 1]}", "Std. deviation of the forecast", "Distance in std. deviations", "Probability of reaching it, %"], "Value": [a["lim"], y0[a["at"] - 1, j], s1, abs(need), 100 * stats.norm.sf(b * need)]}), "Reverse stress test")
    q = pd.DataFrame([{"Probability": s, a["y"]: y0[a["at"] - 1, j] + b * s1 * stats.norm.ppf(1 - s)} for s in (.25, .1, .05, .01, .001)])
    out.table(q, "How bad at which probability?")
    out.tab("Sources of risk")
    V = np.array([[(R[h * m + j].reshape(H, m)[:, i] ** 2).sum() for i in range(m)] for h in range(H)])
    V = 100 * V / V.sum(1, keepdims=True)
    out.fig(lambda: cp.groups(xf, {c: V[:, i] for i, c in enumerate(v)}, "%"), f"Share of the uncertainty of {a['y']} by shock", "Recursive order: a series reacts at once only to those before it in the list.")
    I = np.array([res(np.where(np.arange(m) == i, sd[i], 0) if a["how"] == "alone" else M.V[:, i] / sd[i])[:, j] for i in range(m)])
    out.fig(lambda: cp.groups(np.arange(1, H + 1), {c: I[i] for i, c in enumerate(v)}, a["y"], "Periods after the shock"), f"Reaction of {a['y']} to one std. deviation of each series")
    out.table(pd.DataFrame({"Shock of one std. deviation to": v, "Largest effect": [I[i][np.abs(I[i]).argmax()] for i in range(m)], "After periods": [int(np.abs(I[i]).argmax()) + 1 for i in range(m)], "Std. deviations needed for the critical value": [np.nan if b * gap <= 0 else abs(gap / I[i][np.abs(I[i]).argmax()]) for i in range(m)]}), "Single shocks")
    cb(.5)
    out.tab("History repeated")
    n = len(U)
    rows, best = [], None
    for i in range(n - a["at"] + 1):
        Z = np.zeros((H, m))
        Z[:a["at"]] = np.linalg.solve(Pc, M.U[i:i + a["at"]].T).T
        W = y0 + (R @ Z.ravel()).reshape(H, m)
        rows.append((i, W[a["at"] - 1, j], W))
    rows.sort(key=lambda r: -b * r[1])
    out.table(pd.DataFrame([{"Shocks of": f"{x.tlab(t[p + i])} to {x.tlab(t[p + i + a['at'] - 1])}", f"{a['y']} in {lf[a['at'] - 1]}": q, "Beyond the critical value": "yes" if b * (q - a["lim"]) >= 0 else "no"} for i, q, _ in rows[:10]]), "The worst episodes of the past, if they came again now")
    al = np.array([r[1] for r in rows])
    out.fig(lambda: cp.hist(al, f"{a['y']} in {lf[a['at'] - 1]}", vline=a["lim"]), "Result with the shocks of each past episode", "Vertical line: the critical value.")
    hp = 100 * (b * (al - a["lim"]) >= 0).mean()
    out.note(f"Beyond the critical value: {hp:.1f}% of the past episodes, {100 * stats.norm.sf(b * need):.1f}% with normal errors.")
    out.tab("After: were the tails right?")
    h, first = a["at"], max(int(.5 * len(Y)), p + 2 * m + 12)
    Z = []
    for i in range(first, len(Y) - h + 1):
        Mi = Var(Y[:i], p, lam=a["lam"])
        yy, RR = Mi.path(Mi.B, h), Mi.load(Mi.B, Mi.V, h)
        Z.append((Y[i + h - 1, j] - yy[-1, j]) / np.linalg.norm(RR[(h - 1) * m + j]))
        cb(.5 + .5 * (i - first + 1) / (len(Y) - h + 1 - first))
    Z = np.array(Z)
    if len(Z) >= 20:
        rw = []
        for q in (.25, .1, .05, .01):
            c = int((b * Z > stats.norm.ppf(1 - q)).sum())
            rw.append({"Level, %": 100 * q, "Expected cases": q * len(Z), "Cases": c, "Share, %": 100 * c / len(Z), "p-value (binomial)": stats.binomtest(c, len(Z), q).pvalue})
        out.table(pd.DataFrame(rw), f"Values worse than the quantile, {h} periods ahead, {len(Z)} past dates", "Too many cases: the stress test understates the danger. With several periods ahead the cases overlap, so the p-values are only a guide.")
        out.fig(lambda: cp.hist(Z, "Forecast error / its std. deviation"), "Errors in std. deviations")
    out.head().cards({"Series at risk": a["y"], "Own shock, worst value": L["Own shock"][w(X1[:, j]), j], f"Worst case {100 * a['pl']:g}%": X2[a["at"] - 1, j], "Critical value": a["lim"], "Probability of reaching it, %": f"{100 * stats.norm.sf(b * need):.1f}"})
    out.good(f"Without stress {a['y']} would be {y0[a['at'] - 1, j]:.3g} in {lf[a['at'] - 1]}. " + (f"The critical value {a['lim']:g} is {abs(need):.1f} standard deviations away." if b * gap > 0 else f"The forecast itself is already beyond the critical value {a['lim']:g}."))


page("fsstress", "Stress tests", "crisis_alert", "Own shocks, worst case at a given plausibility, reverse stress test, repeated history", "What happens to a series under a hard shock, how bad can it get, and what would have to happen to reach a critical value?", "Breuer, Jandačka, Rheinberger and Summer (2009); Kilian and Lütkepohl (2017)", "", "macro", _o2, _c2, "Run the stress test")


# ==================================================================== cones for decades
def _o3(o, x):
    e = EX.get(getattr(x, "example", None) or "", {})
    c = st.columns(5)
    a = dict(y=one(o, x, c[0], "y", "Series", e.get("target")))
    Y, _ = x.get([a["y"]])
    pos = bool((Y > 0).all())
    a["g"] = o.sel(c[1], "g", "Look at", ({"log": "Growth rates (logarithm)"} if pos else {}) | {"dif": "Changes", "lev": "The level itself"})
    a["H"] = o.int(c[2], "H", "Periods ahead", 25 if x.freq == "Y" else 40, 2, 200)
    a["q"] = o.int(c[3], "q", "Slow waves used (Müller-Watson)", 10, 4, 30, "Low-frequency averages. More waves: more information, but more noise of the business cycle.")
    a["lv"] = o.sel(c[4], "lv", "Range, %", [50, 67, 80, 90], index=2)
    c = st.columns(3)
    a["blk"] = o.int(c[0], "blk", "Block length of the bootstrap", 5, 1, 50)
    a["B"] = o.int(c[1], "B", "Draws", 5000, 1000, 50000, step=1000)
    a["tar"] = o.text(c[2], "tar", "Value of interest at the end", "", "Optional: probability of being above it.")
    try:
        a["tar"] = float(a["tar"]) if a["tar"].strip() else None
    except ValueError:
        st.error("The value must be a number.")
        st.stop()
    return a


def cones(d, H, q, blk, B, seed=1, only=None):
    """Draws of the mean of the next H values of d. Returns {method: draws}."""
    g = np.random.default_rng(seed)
    n = len(d)
    o = {}
    if only is None or "mw" in only:
        o["Low frequencies (Müller-Watson)"] = F.longrun(d, H, min(q, n // 3), B=B, seed=seed)[2]
    s = d.std(ddof=1)
    o["Independent draws around the mean"] = d.mean() + s * np.sqrt(1 / H + 1 / n) * g.standard_t(n - 1, B)
    L = min(blk, n // 3)
    k = int(np.ceil(H / L))
    i = g.integers(0, n, (B, k))
    c = np.cumsum(np.r_[d, d])
    c = np.r_[0, c]
    r = H - (k - 1) * L
    S = (c[i[:, :-1] + L] - c[i[:, :-1]]).sum(1) + c[i[:, -1] + r] - c[i[:, -1]]
    j = g.integers(0, n, (B, max(n // L, 1)))
    m = (c[j + L] - c[j]).sum(1) / (j.shape[1] * L)
    o["Block bootstrap"] = S / H + (m - d.mean())
    a = np.corrcoef(d[1:], d[:-1])[0, 1]
    a = float(np.clip(a + (1 + 3 * a) / n, -.95, .98))
    e = (d[1:] - d.mean()) - a * (d[:-1] - d.mean())
    w = (1 - a ** np.arange(H, 0, -1)) / (1 - a)
    v = e.var(ddof=2) * (w @ w) / H ** 2 + e.var(ddof=2) / (1 - a) ** 2 / n
    o["Autoregression of order one"] = d.mean() + (d[-1] - d.mean()) * a * (1 - a ** H) / (1 - a) / H + np.sqrt(v) * g.standard_t(n - 2, B)
    return o


def _c3(out, x, a, cb):
    Y, t = x.get([a["y"]])
    y = Y[:, 0]
    H = a["H"]
    z = np.log(y) if a["g"] == "log" else y
    d = np.diff(z) if a["g"] != "lev" else z
    n = len(d)
    if n < 30:
        raise ModelError("At least 31 periods are needed.")
    f, xp, xf, lf = dates(x, t, H)
    un = 100 if a["g"] == "log" else 1
    ut = "% a period" if un == 100 else "a period" if a["g"] == "dif" else ""
    out.tab("Before: the long run")
    out.tests(ur(z, a["y"]) + ([T("Mean growth is zero" if a["g"] == "log" else "Mean change is zero", "No drift", *(lambda r: (r.statistic, f"t({n - 1})", r.pvalue))(stats.ttest_1samp(d, 0)), "There is a drift", "Not clear")] if a["g"] != "lev" else []), "Persistence and drift")
    W = [w for w in (10, 20, 30, H) if w <= n // 2] if x.freq == "Y" else [w for w in (n // 10, n // 5, n // 3) if w > 1]
    rows = []
    for w in dict.fromkeys(W):
        c = np.convolve(d, np.ones(w) / w, "valid") * un
        rows.append({"Window (periods)": w, "Lowest mean": c.min(), "Median": np.median(c), "Highest mean": c.max(), "Range": np.ptp(c), "Range expected without memory": 3.3 * un * d.std(ddof=1) / np.sqrt(w)})
    if rows:
        out.table(pd.DataFrame(rows), "Means over long windows of the past", "Slow swings: the longer window does not shrink the range as fast as it would without memory.")
    w = max(3, n // 8)
    out.fig(lambda: cp.groups(x.time(t[-n:]), {"Each period": un * d, f"Mean of {w} periods": np.r_[np.full(w - 1, np.nan), un * np.convolve(d, np.ones(w) / w, "valid")]}, ut, markers=False), "Changes and their slow movement")
    R, ww, _ = F.longrun(d, H, min(a["q"], n // 3))
    lab = {"i0": "No memory in the long run", "i1": "The mean wanders like a random walk", "ll": "The mean moves slowly"}
    t0 = pd.DataFrame([{"Model of the long run": lab[r[0]] + (f" (c = {r[1]:g})" if r[1] else ""), "Weight": u, "Mean, next periods": un * r[2], "Std. error": un * r[3]} for r, u in zip(R, ww)])
    out.table(t0, "What the slow waves say", "Weights: how well each kind of long run explains the slow waves, with equal chances before. The final range averages them.")
    cb(.2)
    G = cones(d, H, a["q"], a["blk"], a["B"])
    lo, hi = (1 - a["lv"] / 100) / 2, 1 - (1 - a["lv"] / 100) / 2
    out.tab("The cone")
    rows, En = [], {}
    base = z[-1]
    conv = (lambda m, h: np.exp(base + h * m)) if a["g"] == "log" else (lambda m, h: base + h * m) if a["g"] == "dif" else (lambda m, h: m)
    for k, m in G.items():
        q = np.quantile(m, [lo, .5, hi])
        En[k] = conv(m, H)
        rows.append({"Method": k, f"Mean {ut or 'level'}, median": un * q[1], f"{100 * lo:.0f}%": un * q[0], f"{100 * hi:.0f}%": un * q[2], "Width": un * (q[2] - q[0])} | ({f"Value in {lf[-1]}, median": conv(q[1], H), "from": conv(q[0], H), "to": conv(q[2], H)} if a["g"] != "lev" else {}) | ({f"Probability above {a['tar']:g}, %": 100 * (En[k] > a["tar"]).mean()} if a["tar"] is not None else {}))
    out.table(pd.DataFrame(rows), f"Mean over the next {H} periods", "The bands hold for the mean of the whole horizon" + (" and so for the value at its end." if a["g"] != "lev" else "."))
    hs = np.unique(np.round(np.linspace(1, H, min(H, 14))).astype(int))
    Q = {}
    for k in ("Low frequencies (Müller-Watson)", "Independent draws around the mean"):
        Q[k] = []
    for i, h in enumerate(hs):
        c = cones(d, int(h), a["q"], a["blk"], 3000) if h >= 3 else cones(d, int(h), a["q"], a["blk"], 3000, only=())
        for k in Q:
            m = c.get(k, c["Autoregression of order one"])
            Q[k].append(np.quantile(conv(m, h), [lo, .5, hi]))
        cb(.2 + .3 * (i + 1) / len(hs))
    Q = {k: np.array(q) for k, q in Q.items()}
    nx = [xf[h - 1] for h in hs]

    def cone():
        g = go.Figure()
        if a["g"] == "lev":
            past(g, xp, y, a["y"])
        else:
            past(g, xp, y, a["y"])
        for i, (k, q) in enumerate(Q.items()):
            band(g, nx, q[:, 0], q[:, 2], CAT[i], f"{k}, {a['lv']}%", .15)
            g.add_scatter(x=nx, y=q[:, 1], mode="lines", line=dict(color=CAT[i], width=2.4), name=k)
        if a["tar"] is not None:
            g.add_hline(y=a["tar"], line=dict(color="#C0392B", dash="dot"))
        if a["g"] == "log":
            g.update_yaxes(type="log")
        g.update_yaxes(title_text=a["y"])
        return pl.finish(g, 480, True)
    out.fig(cone, f"{a['y']}: the next {H} periods", "Logarithmic scale." if a["g"] == "log" else "")
    out.fig(lambda: cp.dens({k: un * np.clip(m, *np.quantile(m, [.005, .995])) for k, m in G.items()}, f"Mean {ut or 'level'} over the next {H} periods"), "Distributions of the long-run mean")
    out.tab("After: did cones hold before?")
    hb = min(H, max(5, n // 4))
    st0 = max(25, n // 3)
    O = list(range(st0, n - hb + 1, max(1, (n - hb - st0) // 24)))
    K = {k: [] for k in G}
    if len(O) >= 3:
        for i, s in enumerate(O):
            tr = d[s:s + hb].mean()
            for k, m in cones(d[:s], hb, a["q"], a["blk"], 1500).items():
                q = np.quantile(m, [lo, hi, .5])
                K[k].append((q[0] <= tr <= q[1], tr < q[0], un * (q[1] - q[0]), un * abs(tr - q[2]), un * tr, un * q[0], un * q[1], un * q[2]))
            cb(.5 + .5 * (i + 1) / len(O))
        out.table(pd.DataFrame([{"Method": k, "Held, %": 100 * np.mean([r[0] for r in v]), "Outcome below, %": 100 * np.mean([r[1] for r in v]), "Mean width": np.mean([r[2] for r in v]), "Mean absolute error": np.mean([r[3] for r in v])} for k, v in K.items()]), f"Ranges of {a['lv']}% made at {len(O)} past dates for {hb} periods", f"Expected: {a['lv']}% held. The dates overlap strongly: about {max(1, (n - st0) // hb)} independent cases, so this is a rough check.")
        k = "Low frequencies (Müller-Watson)"
        b = np.array([r[4:] for r in K[k]], float)
        out.fig(lambda: cp.curve(np.array(x.time(t[-n:][np.array(O)])), b[:, 3], b[:, 1], b[:, 2], "Made in", ut, markers=True, name="Range and median", more={"What happened": (np.array(x.time(t[-n:][np.array(O)])), b[:, 0])}), f"{k}: ranges and what happened")
    else:
        out.note("Too few periods for a check on the past.")
    r = rows[0]
    v1, v2 = r[f"{100 * lo:.0f}%"], r[f"{100 * hi:.0f}%"]
    out.head().cards({"Periods": len(y), "Horizon": H, f"Mean {ut or 'level'}, median": list(r.values())[1], f"{a['lv']}% range": f"{v1:.3g} to {v2:.3g}", "Weight of a wandering mean": f"{ww[-1]:.2f}"} | ({"Value at the end": f"{r['from']:.4g} to {r['to']:.4g}"} if "from" in r else {}))
    out.good(f"With {a['lv']}% probability the mean over the next {H} periods lies between {v1:.3g} and {v2:.3g}{'%' if un == 100 else ''}. Assuming that nothing slow is going on would give {rows[1][f'{100 * lo:.0f}%']:.3g} to {rows[1][f'{100 * hi:.0f}%']:.3g}.")


page("fscone", "Cones for the next decades", "signal_cellular_alt", "Low-frequency (Müller-Watson), bootstrap, autoregression; ranges checked on the past", "How wide is the range of the mean over the next 10, 25 or 50 years, when the mean itself may move?", "Müller and Watson (2016)", "Replication files of Müller and Watson (MATLAB)", "energy", _o3, _c3, "Draw the cone")


# ==================================================================== substitution
def _o4(o, x):
    own = getattr(x, "example", None) == "energy"
    c = st.columns([4, 1, 1])
    v = o.multi(c[0], "v", "Shares, or amounts of the competing technologies", x.vars, ["coal_share", "oil_gas_share", "renewables_share"] if own else x.vars[:3], "Two to seven series. They are divided by their sum.")
    if not 2 <= len(v) <= 7:
        st.warning("Choose two to seven series.")
        st.stop()
    a = dict(v=list(v))
    a["H"] = o.int(c[1], "H", "Periods ahead", 25, 2, 100)
    a["w"] = o.int(c[2], "w", "Use the last … periods", 0, 0, 1000, "0: all.")
    c = st.columns(3)
    a["new"] = o.sel(c[0], "new", "Technology to look at", list(v), index=len(v) - 1)
    a["cap"] = o.num(c[1], "cap", "Its highest possible share, %", 100., 1., 100., None, 5.)
    a["B"] = o.int(c[2], "B", "Bootstrap samples", 500, 100, 5000, step=100)
    return a


def _mlogit(S, t, tf, ref):
    """Log ratios to the reference on time."""
    X = np.column_stack([np.ones(len(t)), t])
    Xf = np.column_stack([np.ones(len(tf)), tf])
    k = S.shape[1]
    B, E = np.zeros((2, k)), np.zeros(S.shape)
    for j in range(k):
        if j != ref:
            z = np.log(S[:, j] / S[:, ref])
            B[:, j] = np.linalg.lstsq(X, z, rcond=None)[0]
            E[:, j] = z - X @ B[:, j]
    def sh(Z):
        q = np.exp(Z - Z.max(1, keepdims=True))
        return q / q.sum(1, keepdims=True)
    return sh(Xf @ B), sh(X @ B), B, E, sh


def _lvsim(S, B, H):
    y = S[-1].copy()
    o = []
    for _ in range(H):
        y = y * np.exp(np.clip(B[:, 0] + B[:, 1:] @ y, -1, 1))
        y = y / y.sum()
        o.append(y.copy())
    return np.array(o)


def _c4(out, x, a, cb):
    v, H = a["v"], a["H"]
    Y, t = x.get(v)
    if a["w"]:
        Y, t = Y[-a["w"]:], t[-a["w"]:]
    n, k = Y.shape
    if n < 12:
        raise ModelError("At least 12 periods are needed.")
    if (Y < 0).any() or (Y.sum(1) <= 0).any():
        raise ModelError("Shares and amounts must not be negative.")
    S = np.maximum(Y / Y.sum(1, keepdims=True), 1e-5)
    S = S / S.sum(1, keepdims=True)
    f, xp, xf, lf = dates(x, t, H)
    tt, tf = np.arange(n) / 10., (n + np.arange(H)) / 10.
    j = v.index(a["new"])
    cap = a["cap"] / 100
    if S[:, j].max() >= cap:
        raise ModelError(f"The share of {a['new']} has already been {100 * S[:, j].max():.1f}%. Raise the highest possible share.")
    out.tab("Before: the shares")
    out.fig(lambda: fp.stack(xp, 100 * S, v, "%"), "Shares")
    out.table(pd.DataFrame({"Technology": v, "First, %": 100 * S[0], "Last, %": 100 * S[-1], "Highest, %": 100 * S.max(0), "Change of the last ten periods, points": 100 * (S[-1] - S[-min(11, n)]), "Phase": ["Growing" if S[-1, i] > S[-min(11, n), i] and S[-1, i] >= .97 * S[:, i].max() else "Past its peak" if S[-1, i] < .97 * S[:, i].max() else "Stable" for i in range(k)]}), "Technologies")
    u = S[:, j] / cap
    b, V, s, r, g, e, r2 = F.fisherpry(tt, u)
    if g.sum() < 6:
        raise ModelError(f"{a['new']} needs at least six periods with a share between 0.5% and 99.5% of its limit.")
    out.fig(lambda: cp.scatter(tt[g] * 10 + 1, np.log(u[g] / (1 - u[g])), "Period", "log(share / (limit − share))", fit=True), f"{a['new']}: a straight line means logistic substitution", f"R² {r2:.3f}. A bend says that the speed has changed.")
    te = []
    q, m, p = lb(e)
    te.append(T("Ljung-Box", "No memory in the deviations", q, f"χ²({m})", p, "Slow waves around the curve: ranges are widened", "Fine"))
    tq = tt[g] - tt[g].mean()
    X = np.column_stack([np.ones(len(tq)), tq, tq ** 2])
    zz = np.log(u[g] / (1 - u[g]))
    bb = np.linalg.lstsq(X, zz, rcond=None)[0]
    ee = zz - X @ bb
    if len(tq) > 5:
        F_ = (e @ e - ee @ ee) / (ee @ ee / (len(tq) - 3)) / max((1 + r) / max(1 - r, .05), 1)
        te.append(T("Speed is constant", "No bend of the line", F_, f"F(1, {len(tq) - 3}), corrected for memory", stats.f.sf(F_, 1, len(tq) - 3), "Speeds up" if bb[2] > 0 else "Slows down", "Constant speed"))
    out.tests(te, "Does the logistic law hold?")
    cb(.1)
    ref = int(np.argmax(S.min(0)))
    P, fit, B, E, sh = _mlogit(S, tt, tf, ref)
    # start at the last observed shares: the last deviation fades
    ph = np.array([np.clip(np.corrcoef(E[1:, i], E[:-1, i])[0, 1], 0, .98) if i != ref else 0 for i in range(k)])
    Zf = np.column_stack([np.ones(H), tf]) @ B + E[-1] * ph ** np.arange(1, H + 1)[:, None]
    PL = sh(Zf)
    LB, LS, LE = F.lotka(S)
    LV = _lvsim(S, LB, H)
    fpz = lambda b_, z0=0.: cap / (1 + np.exp(-(b_[0] + b_[1] * tf) - z0))
    rho = float(np.clip(r, 0, .98))
    f1 = fpz(b, (np.log(u[-1] / (1 - u[-1])) - b[0] - b[1] * tt[-1]) * rho ** np.arange(1, H + 1))
    G = np.random.default_rng(1)
    inn = e[1:] - rho * e[:-1]
    D = np.empty((a["B"], H))
    Xg = np.column_stack([np.ones(g.sum()), tt[g]])
    PX = np.linalg.pinv(Xg)
    for q in range(a["B"]):
        ee = np.empty(g.sum())
        ee[0] = G.choice(e)
        w = G.choice(inn, g.sum())
        for i in range(1, len(ee)):
            ee[i] = rho * ee[i - 1] + w[i]
        b_ = PX @ (Xg @ b + ee)
        z = np.empty(H)
        c = np.log(u[-1] / (1 - u[-1])) - b_[0] - b_[1] * tt[-1]
        w = G.choice(inn, H)
        for h in range(H):
            c = rho * c + w[h]
            z[h] = c
        D[q] = cap / (1 + np.exp(-(b_[0] + b_[1] * tf) - z))
    cb(.4)
    out.tab("Forecast")
    out.fig(lambda: fp.stack(list(xp) + list(xf), 100 * np.vstack([S, PL]), v, "%"), "Shares, past and forecast", f"Forecast from {lf[0]}: logit curves of all technologies.")
    ALL = {"Logit curves": PL, "Lotka-Volterra": LV}
    lo, hi = np.quantile(D, [.05, .95], axis=0)

    def nf():
        g_ = go.Figure()
        past(g_, xp, 100 * S[:, j], a["new"])
        band(g_, xf, 100 * lo, 100 * hi, CAT[0], "90%")
        for i, (nm, z) in enumerate((("Fisher-Pry", f1), ("Logit curves of all", PL[:, j]), ("Lotka-Volterra", LV[:, j]))):
            g_.add_scatter(x=xf, y=100 * z, mode="lines", name=nm, line=dict(color=CAT[i], width=2.6))
        g_.update_yaxes(title_text="Share, %")
        return pl.finish(g_, 440, True)
    out.fig(nf, a["new"])
    out.table(pd.DataFrame({"Period": lf, "Fisher-Pry": 100 * f1, "5%": 100 * lo, "95%": 100 * hi, "Logit curves of all": 100 * PL[:, j], "Lotka-Volterra": 100 * LV[:, j]}), f"Share of {a['new']}, %")
    out.table(pd.DataFrame({"Period": lf} | {c: 100 * PL[:, i] for i, c in enumerate(v)}), "All shares, logit curves, %")
    T10 = np.log(81) / b[1] * 10 if b[1] else np.nan
    mid = -b[0] / b[1] * 10
    seT = abs(np.log(81) / b[1] ** 2 * 10) * np.sqrt(V[1, 1] * (1 + rho) / max(1 - rho, .02))
    ye = lambda k_: x.tlab(int(t[0] + round(k_))) if 0 <= round(k_) < n + 390 else "beyond the horizon"
    out.table(pd.DataFrame({"Item": ["Time from 10% to 90% of its limit, periods", "Std. error", "Half of its limit", "Speed: change of the logit in ten periods"], "Value": [f"{T10:.1f}", f"{seT:.1f}", ye(mid), f"{b[1]:.3f}"]}), "Speed of the substitution")
    cr = []
    for q in (.1, .25, .5, .75, .9):
        i = np.argmax(D > q * cap, 1) + 1.
        i[~(D > q * cap).any(1)] = np.inf
        done = S[-1, j] > q * cap
        ys = [lf[int(z) - 1] if np.isfinite(z) else f"after {lf[-1]}" for z in np.quantile(i, [.05, .5, .95], method="higher")] if not done else ["done"] * 3
        cr.append({"Share, %": 100 * q * cap, "Early (5%)": ys[0], "Median": ys[1], "Late (95%)": ys[2]})
    out.table(pd.DataFrame(cr), f"When does {a['new']} reach …?")
    out.tab("Who takes from whom?")
    tz = LB / np.where(LS > 0, LS, np.nan)
    df = n - 1 - (k + 1)
    out.fig(lambda: pl.heat(LB[:, 1:], v, v, "Effect", mid=0, xtitle="Share of", fmt=".2f"), "Effect of the share of the column on the growth of the row", "Lotka-Volterra model. Negative off the diagonal: competition.")
    rw = []
    for i in range(k):
        for q in range(i + 1, k):
            c1, c2 = LB[i, q + 1], LB[q, i + 1]
            p1, p2 = 2 * stats.t.sf(abs(tz[i, q + 1]), df), 2 * stats.t.sf(abs(tz[q, i + 1]), df)
            s1, s2 = np.sign(c1) * (p1 < .1), np.sign(c2) * (p2 < .1)
            rw.append({"Pair": f"{v[i]} – {v[q]}", f"Second on first": c1, "p-value": p1, "First on second": c2, "p-value ": p2, "Relation": "Competition" if s1 < 0 and s2 < 0 else "Mutual support" if s1 > 0 and s2 > 0 else "One lives from the other" if s1 * s2 < 0 else "One-sided" if s1 or s2 else "Not clear"})
    out.table(pd.DataFrame(rw), "Relations", "Shares add up to 100, so the effects are strongly correlated: read the signs with care.")
    cb(.5)
    out.tab("After: check on the past")
    hb = min(H, max(3, n // 5))
    O = list(range(max(12, n // 2), n - hb + 1))
    R = {"Fisher-Pry": [], "Logit curves of all": [], "Lotka-Volterra": [], "Shares stay as they are": [], "Same change as before": []}
    for q, s_ in enumerate(O):
        S0, tr = S[:s_], S[s_:s_ + hb, j]
        t0, t1 = tt[:s_], tt[s_:s_ + hb]
        h_ = np.arange(1, hb + 1)
        try:
            b_, _, _, _, g_, _, _ = F.fisherpry(t0, S0[:, j] / cap)
            z0 = np.log(S0[-1, j] / cap / (1 - S0[-1, j] / cap)) - b_[0] - b_[1] * t0[-1]
            w0 = cap / (1 + np.exp(-(b_[0] + b_[1] * t1) - z0 * .8 ** h_)) if g_.sum() >= 5 else np.full(hb, np.nan)
        except (np.linalg.LinAlgError, ValueError):
            w0 = np.full(hb, np.nan)
        P_, _, B_, E_, sh_ = _mlogit(S0, t0, t1, ref)
        w1 = sh_(np.column_stack([np.ones(hb), t1]) @ B_ + E_[-1] * .8 ** h_[:, None])[:, j]
        w2 = _lvsim(S0, F.lotka(S0)[0], hb)[:, j]
        w4 = np.clip(S0[-1, j] + h_ * (S0[-1, j] - S0[-min(6, s_), j]) / (min(6, s_) - 1), 0, 1)
        for nm, w in zip(R, (w0, w1, w2, np.full(hb, S0[-1, j]), w4)):
            R[nm].append(100 * (tr - w))
        cb(.5 + .5 * (q + 1) / len(O))
    if len(O) >= 3:
        R = {k_: np.array(w) for k_, w in R.items()}
        ok = np.isfinite(R["Fisher-Pry"]).all(1)
        if ok.sum() < 3:
            R.pop("Fisher-Pry")
            ok[:] = True
        t2 = pd.DataFrame([{"Method": k_, "RMSE, points": np.sqrt((w[ok] ** 2).mean()), "Mean error, points": w[ok].mean(), f"RMSE {hb} periods ahead": np.sqrt((w[ok][:, -1] ** 2).mean())} for k_, w in R.items()]).sort_values("RMSE, points")
        out.table(t2, f"Forecasts of the share of {a['new']} at {int(ok.sum())} past dates, up to {hb} periods ahead")
        out.fig(lambda: cp.groups(np.arange(1, hb + 1), {k_: np.sqrt((w[ok] ** 2).mean(0)) for k_, w in R.items()}, "RMSE, points", "Periods ahead"), "Errors by horizon")
        best = t2.iloc[0]["Method"]
    else:
        best = "–"
    out.head().cards({"Technology": a["new"], "Share today, %": 100 * S[-1, j], f"Share in {lf[-1]}, %": 100 * f1[-1], "90% range": f"{100 * lo[-1]:.0f} to {100 * hi[-1]:.0f}", "10% to 90%, periods": f"{T10:.0f}", "Best on the past": best})
    out.good(f"{a['new']} goes from {100 * S[-1, j]:.1f}% to {100 * f1[-1]:.0f}% by {lf[-1]} if the past speed and the limit of {a['cap']:g}% hold.")


page("fssub", "Technological substitution", "swap_horiz", "Fisher-Pry, logit curves of all shares, Lotka-Volterra, dates of crossing, check on the past", "How fast does the new replace the old? S-curves of shares, and who competes with whom.", "Fisher and Pry (1971); Marchetti and Nakicenovic (1979); Morris and Pratt (2003)", "", "energy", _o4, _c4, "Follow the substitution")


# ==================================================================== learning curves
def _o5(o, x):
    own = getattr(x, "example", None) == "energy"
    c = st.columns(5)
    a = dict(c=one(o, x, c[0], "c", "Unit cost or price", "unit_cost" if own else None))
    a["q"] = one(o, x, c[1], "q", "Production of each period", "new_capacity" if own else None, skip=(a["c"],))
    a["cum"] = o.sel(c[2], "cum", "This series is", {0: "Production of the period", 1: "Already cumulative"})
    a["init"] = o.num(c[3], "init", "Production before the first period", 0., 0., None, "Experience at the start. 0: estimated from the first years of growth.")
    a["H"] = o.int(c[4], "H", "Periods ahead", 20, 2, 60)
    c = st.columns(4)
    a["g"] = o.text(c[0], "g", "Growth of production ahead, % a period", "", "Empty: the mean of the last ten periods, fading by a tenth each period.")
    a["tar"] = o.text(c[1], "tar", "Cost of interest", "", "Optional: when is it reached? For example the cost of the old technology.")
    try:
        a["g"], a["tar"] = (float(v) if v.strip() else None for v in (a["g"], a["tar"]))
    except ValueError:
        st.error("Growth and cost must be numbers.")
        st.stop()
    return a


def _c5(out, x, a, cb):
    Y, t = x.get([a["c"], a["q"]])
    c, q = Y.T
    n, H = len(c), a["H"]
    if (Y <= 0).any():
        raise ModelError("Cost and production must be above zero.")
    if n < 12:
        raise ModelError("At least 12 periods are needed.")
    f, xp, xf, lf = dates(x, t, H)
    if a["cum"]:
        if (np.diff(q) <= 0).any():
            raise ModelError("A cumulative series must rise in every period.")
        E, q = q, np.r_[np.diff(q)[0], np.diff(q)]
    else:
        g0 = max(np.polyfit(np.arange(min(10, n)), np.log(q[:min(10, n)]), 1)[0], .02)
        E = np.cumsum(q) + (a["init"] or q[0] / (np.exp(g0) - 1))
    y, w, m, k = np.log(c), np.log(E), np.arange(n) / 1., np.log(q)
    dy, dw = np.diff(y), np.diff(w)
    out.tab("Before: the data")
    out.fig(lambda: cp.scatter(np.log10(E), np.log10(c), "Cumulative production, log₁₀", "Cost, log₁₀", fit=True), "Experience curve", "A straight line: Wright's law.")
    out.fig(lambda: cp.groups(xp, {"Cost, first = 100": 100 * c / c[0]}, ""), "Cost")
    sg = np.polyfit(m, k, 1)[0]
    ek = k - np.polyval(np.polyfit(m, k, 1), m)
    out.table(pd.DataFrame({"Item": ["Periods", "Cost, first", "Cost, last", "Fall of the cost, % a period", "Growth of production, % a period", "Doublings of cumulative production"], "Value": [n, c[0], c[-1], -100 * (np.exp(dy.mean()) - 1), 100 * (np.exp(np.diff(k).mean()) - 1), np.log2(E[-1] / E[0])]}), "Data")
    out.tests(ur(y, "Cost (log)") + ur(w, "Cumulative production (log)"), "Do the series wander?", "Both usually do. The first differences below avoid false relations between trends.")
    cb(.1)
    M = {"Wright: cumulative production": np.column_stack([w]), "Moore: time": np.column_stack([m]), "Goddard: production of the period": np.column_stack([k]), "Nordhaus: production and time": np.column_stack([w, m]), "Cumulative and current production": np.column_stack([w, k])}
    lr = lambda b: 100 * (1 - 2. ** b)
    rows, fits = [], {}
    for nm, X in M.items():
        Z = np.column_stack([np.ones(n), X])
        G = np.linalg.pinv(Z.T @ Z)
        b = G @ Z.T @ y
        e = y - Z @ b
        L = int(4 * (n / 100) ** (2 / 9)) + 1
        u = Z * e[:, None]
        S = u.T @ u + sum((1 - l / (L + 1)) * (u[l:].T @ u[:-l] + u[:-l].T @ u[l:]) for l in range(1, L + 1))
        se = np.sqrt(np.diag(G @ S @ G))
        dw_ = (np.diff(e) ** 2).sum() / (e @ e)
        fits[nm] = b, e
        rows.append({"Law": nm, "Coefficient": b[1], "Std. error (HAC)": se[1], "Second coefficient": b[2] if len(b) > 2 else np.nan, "Learning rate, %": lr(b[1]) if "Moore" not in nm else np.nan, "Fall a period, %": -100 * (np.exp(b[1]) - 1) if "Moore" in nm else np.nan, "R²": 1 - e @ e / ((y - y.mean()) ** 2).sum(), "Durbin-Watson": dw_, "BIC": n * np.log(e @ e / n) + len(b) * np.log(n)})
    out.tab("Laws of learning")
    out.table(pd.DataFrame(rows), "Regressions in levels", "Learning rate: fall of the cost with each doubling. A Durbin-Watson value far below 2 means that the differences below are safer.")
    # first differences, as in Farmer and Lafond
    ww = float(dy @ dw / (dw @ dw))
    ew = dy - ww * dw
    mu = dy.mean()
    em = dy - mu
    sw, sm = np.sqrt(ew @ ew / (n - 2)), dy.std(ddof=1)
    seb = sw / np.sqrt(dw @ dw)
    th = lambda e: float(np.clip(np.corrcoef(e[1:], e[:-1])[0, 1], -.6, .6))
    out.table(pd.DataFrame([{"Law": "Wright", "Coefficient": ww, "Std. error": seb, "Learning rate, %": lr(ww), "Low (5%)": lr(ww + 1.645 * seb), "High (95%)": lr(ww - 1.645 * seb), "Noise a period": sw, "Memory of the noise": th(ew)}, {"Law": "Moore", "Coefficient": mu, "Std. error": sm / np.sqrt(n - 1), "Learning rate, %": np.nan, "Low (5%)": np.nan, "High (95%)": np.nan, "Noise a period": sm, "Memory of the noise": th(em)}]), "In first differences", "The random walk version of both laws, used for the forecasts.")
    qs = []
    for nm, e in (("Wright", ew), ("Moore", em)):
        u, l, p = lb(e)
        qs.append(T(f"{nm}: Ljung-Box", "No memory in the errors", u, f"χ²({l})", p, "Some memory", "Fine"))
        s = stats.shapiro(e)
        qs.append(T(f"{nm}: Shapiro-Wilk", "Normal errors", s.statistic, "W", s.pvalue, "Fat tails or a skew", "Fine"))
    h2 = n // 2
    b1, b2 = (float(dy[s] @ dw[s] / (dw[s] @ dw[s])) for s in (slice(0, h2), slice(h2, None)))
    v1, v2 = (((dy[s] - b * dw[s]) ** 2).sum() / (len(dy[s]) - 1) / (dw[s] @ dw[s]) for s, b in ((slice(0, h2), b1), (slice(h2, None), b2)))
    zb = (b2 - b1) / np.sqrt(v1 + v2)
    qs.append(T("Same learning rate in both halves", "No change", zb, "normal", 2 * stats.norm.sf(abs(zb)), f"From {lr(b1):.0f}% to {lr(b2):.0f}%", f"{lr(b1):.0f}% and {lr(b2):.0f}%"))
    g1 = n * 1. - 2
    enc = np.linalg.lstsq(np.column_stack([np.ones(n - 1), dw]), dy, rcond=None)
    ex = dy - np.column_stack([np.ones(n - 1), dw]) @ enc[0]
    Gx = np.linalg.pinv(np.column_stack([np.ones(n - 1), dw]).T @ np.column_stack([np.ones(n - 1), dw]))
    se2 = np.sqrt(np.diag(Gx) * (ex @ ex) / (n - 3))
    qs.append(T("Time beyond experience", "Wright's law is enough", enc[0][0] / se2[0], f"t({n - 3})", 2 * stats.t.sf(abs(enc[0][0] / se2[0]), n - 3), "Costs also change with time alone", "No additional trend"))
    qs.append(T("Experience beyond time", "Moore's law is enough", enc[0][1] / se2[1], f"t({n - 3})", 2 * stats.t.sf(abs(enc[0][1] / se2[1]), n - 3), "Production matters", "Cannot be told apart from time"))
    out.tests(qs, "Tests of the laws", f"When production grows at a steady rate the two laws are nearly the same: variation of the growth of experience {100 * dw.std() / dw.mean():.0f}% of its mean.")
    W_ = max(8, n // 4)
    rl = np.array([dy[i - W_:i] @ dw[i - W_:i] / (dw[i - W_:i] @ dw[i - W_:i]) for i in range(W_, n)])
    out.fig(lambda: cp.groups(xp[W_:], {f"Window of {W_} periods": lr(rl)}, "Learning rate, %", markers=False), "Learning rate over time")
    cb(.3)
    # forecasts
    ga = a["g"] / 100 if a["g"] is not None else np.exp(np.diff(k)[-min(10, n - 1):].mean()) - 1
    gr = np.full(H, ga) if a["g"] is not None else ga * .9 ** np.arange(H)
    qf = q[-1] * np.cumprod(1 + gr)
    Ef = E[-1] + np.cumsum(qf)
    wf = np.log(Ef / E[-1])
    h = np.arange(1, H + 1)
    tw, tm = max(th(ew), 0), max(th(em), 0)
    inf = lambda r: (1 + r) / (1 - r) if r else 1.
    sW = np.sqrt(sw ** 2 * h * np.minimum(inf(tw), 3) + (seb * wf) ** 2)
    sM = sm * np.sqrt(np.minimum(inf(tm), 3) * h + h ** 2 / (n - 1))
    mW, mM = y[-1] + ww * wf, y[-1] + mu * h
    out.tab("Forecast")
    tq = stats.t.ppf(.95, n - 2)

    def fig():
        g = go.Figure()
        past(g, xp, c, a["c"])
        for i, (nm, mm, ss) in enumerate((("Wright", mW, sW), ("Moore", mM, sM))):
            band(g, xf, np.exp(mm - tq * ss), np.exp(mm + tq * ss), CAT[i], f"{nm}, 90%", .15)
            g.add_scatter(x=xf, y=np.exp(mm), mode="lines", name=nm, line=dict(color=CAT[i], width=2.6))
        if a["tar"]:
            g.add_hline(y=a["tar"], line=dict(color="#C0392B", dash="dot"), annotation_text="cost of interest")
        g.update_yaxes(type="log", title_text=a["c"])
        return pl.finish(g, 460, True)
    out.fig(fig, "Cost ahead", "Logarithmic scale.")
    out.table(pd.DataFrame({"Period": lf, "Production": qf, "Cumulative": Ef, "Wright": np.exp(mW), "5%": np.exp(mW - tq * sW), "95%": np.exp(mW + tq * sW), "Moore": np.exp(mM), "5% ": np.exp(mM - tq * sM), "95% ": np.exp(mM + tq * sM)}), "Forecasts", f"Production grows by {100 * gr[0]:.1f}% in the first period and {100 * gr[-1]:.1f}% in the last.")
    S = {}
    for nm, z in (("Half as fast", .5), ("As assumed", 1.), ("One and a half times as fast", 1.5)):
        S[nm] = np.exp(y[-1] + ww * np.log((E[-1] + np.cumsum(q[-1] * np.cumprod(1 + z * gr))) / E[-1]))
    out.fig(lambda: cp.groups(xf, S, a["c"], markers=False), "What faster growth of production brings", "Wright's law: a policy that speeds up use also lowers the cost.")
    if a["tar"]:
        z = stats.t.cdf((np.log(a["tar"]) - mW) / sW, n - 2)
        out.table(pd.DataFrame({"Period": lf, "Probability of being below, Wright, %": 100 * z, "Moore, %": 100 * stats.t.cdf((np.log(a["tar"]) - mM) / sM, n - 2)}), f"Cost below {a['tar']:g}")
        if ww < 0:
            Eb = E[-1] * (a["tar"] / c[-1]) ** (1 / ww)
            if Eb > E[-1]:
                inv = c[-1] * E[-1] ** -ww * (Eb ** (1 + ww) - E[-1] ** (1 + ww)) / (1 + ww) - a["tar"] * (Eb - E[-1]) if ww > -1 else np.nan
                out.table(pd.DataFrame({"Item": ["Cumulative production needed", "As a multiple of today", "Learning investment: additional cost until then"], "Value": [Eb, Eb / E[-1], inv]}), "Break-even with the cost of interest", "The sum paid above the cost of interest until experience has brought the cost down.")
    cb(.4)
    out.tab("After: check on the past")
    hb = min(H, max(3, n // 4))
    O = list(range(max(8, n // 3), n - 1))
    R = {k_: {i: [] for i in range(1, hb + 1)} for k_ in ("Wright", "Moore", "No change")}
    Zs = {"Wright": [], "Moore": []}
    for s in O:
        d1, d2 = dy[:s - 1], dw[:s - 1]
        b = d1 @ d2 / (d2 @ d2)
        sW_, sM_ = np.sqrt(((d1 - b * d2) ** 2).sum() / (s - 2)), d1.std(ddof=1)
        for i in range(1, min(hb, n - s) + 1):
            tr = y[s - 1 + i] - y[s - 1]
            wg = w[s - 1 + i] - w[s - 1]
            R["Wright"][i].append(tr - b * wg), R["Moore"][i].append(tr - d1.mean() * i), R["No change"][i].append(tr)
            Zs["Wright"].append((tr - b * wg) / np.sqrt(sW_ ** 2 * i + sW_ ** 2 / (d2 @ d2) * wg ** 2))
            Zs["Moore"].append((tr - d1.mean() * i) / (sM_ * np.sqrt(i + i ** 2 / (s - 1))))
    rm = {k_: np.array([np.sqrt(np.mean(np.square(v[i]))) for i in range(1, hb + 1)]) for k_, v in R.items()}
    out.table(pd.DataFrame({"Periods ahead": np.arange(1, hb + 1)} | {f"{k_}, error in %": 100 * v for k_, v in rm.items()}), f"Errors at {len(O)} past dates", "Root mean squared error of the logarithm. Wright is given the true production, Moore needs none.")
    out.fig(lambda: cp.groups(np.arange(1, hb + 1), {k_: 100 * v for k_, v in rm.items()}, "Error, %", "Periods ahead"), "Errors by horizon")
    gx = np.linspace(-4, 4, 200)
    out.fig(lambda: cp.dens({k_: np.clip(v, -6, 6) for k_, v in Zs.items()} | {"Normal": stats.norm.ppf(np.linspace(.001, .999, 999))}, "Error / its expected size"), "Were the ranges honest?", "Wider than the normal curve: too sure.")
    cv = {k_: 100 * np.mean(np.abs(v) < 1.645) for k_, v in Zs.items()}
    out.note("90% ranges held in " + ", ".join(f"{v:.0f}% ({k_})" for k_, v in cv.items()) + " of the cases.")
    bs = min(("Wright", "Moore"), key=lambda k_: rm[k_].mean())
    out.head().cards({"Learning rate, %": lr(ww), "90% range": f"{lr(ww + 1.645 * seb):.0f} to {lr(ww - 1.645 * seb):.0f}", "Fall a period, %": -100 * (np.exp(mu) - 1), f"Cost in {lf[-1]}, Wright": float(np.exp(mW[-1])), "Moore": float(np.exp(mM[-1])), "Better on the past": bs})
    out.good(f"Each doubling of cumulative production has lowered the cost by {lr(ww):.0f}%. By {lf[-1]} the cost would be {np.exp(mW[-1]):.3g} (90%: {np.exp(mW[-1] - tq * sW[-1]):.3g} to {np.exp(mW[-1] + tq * sW[-1]):.3g}), against {c[-1]:.3g} today.")


page("fslearn", "Learning curves", "school", "Wright, Moore, Goddard, Nordhaus; learning rate, honest ranges, break-even, check on the past", "How fast does the cost of a technology fall with experience or with time, and when will it be cheap enough?", "Wright (1936); Nagy et al. (2013); Farmer and Lafond (2016)", "", "energy", _o5, _c5, "Estimate the learning")


# ==================================================================== backcasting from a goal
WE = pd.DataFrame([("Renewable power", 18., 2026, 12), ("Efficient buildings", 9., 2026, 10), ("Rail and electric buses", 7., 2028, 12), ("Forests", 4., 2027, 15)], columns=["Measure", "Effect when complete, % of today", "Start", "Periods until complete"])


def _o6(o, x):
    own = getattr(x, "example", None) == "energy"
    c = st.columns(5)
    a = dict(y=one(o, x, c[0], "y", "Series", "emissions" if own else EX.get(getattr(x, "example", None) or "", {}).get("target")))
    Y, t = x.get([a["y"]])
    if (Y <= 0).any():
        st.warning("This page works with growth rates: all values must be above zero.")
        st.stop()
    a["H"] = o.int(c[1], "H", "Periods until the goal", 20, 2, 150)
    a["goal"] = o.num(c[2], "goal", "Goal, % of today", 55. if own else 150., .1, 100000., "50: half of today. 200: twice today.", 5.)
    a["shape"] = o.sel(c[3], "shape", "Way to the goal", {"geo": "Same % every period", "lin": "Same amount every period", "s": "Slow, fast, slow (S-curve)", "late": "Slow at first", "early": "Fast at first"})
    a["delay"] = o.int(c[4], "delay", "Largest delay to look at", 10, 1, 60)
    d = WE.copy()
    try:
        d["Start"] = [int(str(x.tlab(int(t[-1]) + k))[:4]) if x.freq == "Y" else k for k in (2, 2, 4, 3)]
    except ValueError:
        d["Start"] = [2, 2, 4, 3]
    if a["goal"] >= 100:
        d["Measure"], d[d.columns[1]] = ["Investment", "Education", "Exports", "Institutions"], [15., 10., 8., 7.]
    d = d.rename(columns={"Start": "Start (year)" if x.freq == "Y" else "Start (periods from now)"})
    a["W"] = sheet(o, "W", "Measures", d, (a["goal"] >= 100, x.freq, a["y"]), rows="dynamic", help="Effect in the direction of the goal, compared with going on as before.", load=False)
    return a


def _way(y0, g, H, shape):
    u = np.arange(1, H + 1) / H
    if shape == "geo":
        return y0 * (g / y0) ** u
    if shape == "s":
        z = 1 / (1 + np.exp(-8 * (np.r_[0, u] - .5)))
        w = (z[1:] - z[0]) / (z[-1] - z[0])
    else:
        w = u if shape == "lin" else u ** 2 if shape == "late" else 1 - (1 - u) ** 2
    return y0 + (g - y0) * w


def _c6(out, x, a, cb):
    Y, t = x.get([a["y"]])
    y, H = Y[:, 0], a["H"]
    n = len(y)
    if n < 15:
        raise ModelError("At least 15 periods are needed.")
    f, xp, xf, lf = dates(x, t, H)
    d = np.diff(np.log(y))
    goal = y[-1] * a["goal"] / 100
    need = np.log(goal / y[-1]) / H
    s = np.sign(need) or 1.
    h1 = min(10, n // 3)
    now, rec = d.mean(), d[-h1:].mean()
    out.tab("Before: the past")
    out.tests(ur(np.log(y), a["y"]), "Does the series wander?")
    rows = []
    for w in dict.fromkeys(q for q in (1, 5, 10, H, 2 * H) if q <= n - 1):
        c = np.convolve(d, np.ones(w) / w, "valid")
        i = int(np.argmax(s * c))
        rows.append({"Window (periods)": w, "Best mean change, % a period": 100 * (np.exp(c[i]) - 1), "From": x.tlab(t[i]), "To": x.tlab(t[i + w]), "Windows at least as fast as needed, %": 100 * (s * c >= abs(need)).mean()})
    out.table(pd.DataFrame(rows), "How fast was it ever?", f"Needed: {100 * (np.exp(need) - 1):.2f}% a period for {H} periods.")
    w = min(H, max(5, n // 5))
    cw = np.convolve(d, np.ones(w) / w, "valid")
    out.fig(lambda: cp.hist(100 * cw, f"Mean change over {w} periods, %", vline=float(100 * need)), "Needed change against the past", "Vertical line: needed.")
    out.tab("Way to the goal")
    P = _way(y[-1], goal, H, a["shape"])
    B = y[-1] * np.exp(now * np.arange(1, H + 1))
    Br = y[-1] * np.exp(rec * np.arange(1, H + 1))
    G = np.random.default_rng(1)
    L = min(4, n // 5)
    k = int(np.ceil(H / L))
    i = G.integers(0, n - 1 - L + 1, (4000, k))
    Z = np.stack([d[i + q] for q in range(L)], 2).reshape(4000, -1)[:, :H]
    mm = d[G.integers(0, n - 1, (4000, n - 1))].mean(1) - now
    S = y[-1] * np.exp(np.cumsum(Z + mm[:, None], 1))
    lo, hi = np.quantile(S, [.05, .95], axis=0)
    hit = (s * (S[:, -1] - goal) >= 0).mean()

    def way():
        g = go.Figure()
        past(g, xp, y, a["y"])
        band(g, xf, lo, hi, GREY, "Going on as before, 90%", .22)
        g.add_scatter(x=xf, y=B, mode="lines", name="Going on as before", line=dict(color=GREY, width=2, dash="dash"))
        g.add_scatter(x=xf, y=P, mode="lines", name="Way to the goal", line=dict(color=pl.main()[0], width=3))
        g.add_scatter(x=[xf[-1]], y=[goal], mode="markers+text", text=["Goal"], textposition="top center", marker=dict(symbol="star", size=16, color="#C0392B"), name="Goal", showlegend=False)
        g.update_yaxes(title_text=a["y"])
        return pl.finish(g, 460, True)
    out.fig(way, f"{a['y']}: from the goal back to today")
    ms = [q for q in dict.fromkeys(np.unique(np.round(np.linspace(H / 4, H, 4)).astype(int)))]
    out.table(pd.DataFrame({"Milestone": [lf[q - 1] for q in ms], "Value needed": P[np.array(ms) - 1], "Going on as before": B[np.array(ms) - 1], "Gap": P[np.array(ms) - 1] - B[np.array(ms) - 1], "Change needed until then, %": 100 * (P[np.array(ms) - 1] / y[-1] - 1)}), "Milestones", "If a milestone is missed, the remaining way becomes steeper.")
    out.table(pd.DataFrame({"Period": lf, "Way to the goal": P, "Change, %": 100 * (P / np.r_[y[-1], P[:-1]] - 1), "Going on as before": B, "5%": lo, "95%": hi}), "Path in numbers")
    out.fig(lambda: cp.hbars(["Needed", "Mean of the past", f"Last {h1} periods"][::-1], np.array([100 * need, 100 * now, 100 * rec])[::-1], "% a period", ref=0, fmt=".2f"), "Speed")
    out.tab("What if action comes later?")
    dl = np.arange(0, min(a["delay"], H - 1) + 1)
    nd = np.array([100 * (np.exp(np.log(goal / (y[-1] * np.exp(now * q))) / (H - q)) - 1) for q in dl])
    be = [np.convolve(d, np.ones(H - q) / (H - q), "valid") if H - q <= n - 1 else d for q in dl]
    out.fig(lambda: cp.groups(dl, {"Needed afterwards": nd}, "% a period", "Periods of delay"), "Price of waiting")
    cu = np.array([np.sum(y[-1] * np.exp(now * np.arange(1, q + 1))) + np.sum(y[-1] * np.exp(now * q) * (goal / (y[-1] * np.exp(now * q))) ** (np.arange(1, H - q + 1) / (H - q))) for q in dl])
    out.table(pd.DataFrame({"Delay": dl, "Needed afterwards, % a period": nd, "Such a speed in the past, % of the windows": [100 * (s * c >= s * np.log1p(z / 100)).mean() for c, z in zip(be, nd)], "Sum over the horizon against no delay, %": 100 * (cu / cu[0] - 1)}), "Delay", "The sum matters when the stock counts, as for emissions or debt.")
    cb(.6)
    W = None
    if a["W"] is not None:
        cs = list(a["W"].columns)
        try:
            W = clean(a["W"], cs[0], cs[1:], 1)
        except ModelError:
            W = None
    cov = None
    if W is not None:
        out.tab("Measures")
        h = np.arange(1, H + 1)
        ef, st_, du = (W[k_].to_numpy(float) for k_ in cs[1:])
        if x.freq == "Y":
            st_ = st_ - float(str(x.tlab(int(t[-1])))[:4])
        E = np.array([e / 100 * y[-1] * np.clip((h - s0 + 1) / max(q, 1), 0, 1) for e, s0, q in zip(ef, st_, du)])
        tot = E.sum(0)
        gp = s * (P - B)

        def wed():
            g = go.Figure()
            past(g, xp[-min(n, H):], y[-min(n, H):], a["y"])
            cur = B.copy()
            g.add_scatter(x=xf, y=B, mode="lines", line=dict(color=GREY, width=2, dash="dash"), name="Going on as before")
            for i in range(len(W)):
                nx = cur + s * E[i]
                band(g, xf, np.minimum(cur, nx), np.maximum(cur, nx), CAT[i % len(CAT)], str(W[cs[0]][i]), .55)
                cur = nx
            g.add_scatter(x=xf, y=P, mode="lines", line=dict(color=INK, width=3), name="Way to the goal")
            return pl.finish(g, 480, True)
        out.fig(wed, "Wedges", "Each measure moves the path from going on as before towards the goal.")
        cov = 100 * tot[-1] / gp[-1] if gp[-1] > 0 else np.nan
        out.table(pd.DataFrame({"Measure": W[cs[0]], "Effect in the goal period": E[:, -1], "Share of the gap, %": 100 * E[:, -1] / gp[-1] if gp[-1] > 0 else np.nan, "Sum over the horizon": E.sum(1), "Complete": ["yes" if e >= .999 * q / 100 * y[-1] else "not yet" for e, q in zip(E[:, -1], ef)]}), "Measures", f"Gap in {lf[-1]}: {gp[-1]:.4g}. Covered: {cov:.0f}%.")
        out.table(pd.DataFrame({"Period": lf, "Gap": gp, "Effect of all measures": tot, "Still missing": np.maximum(gp - tot, 0)}), "Gap and measures")
        if cov < 100:
            out.bad(f"The measures cover {cov:.0f}% of the gap. {gp[-1] - tot[-1]:.4g} are missing in {lf[-1]}.")
        loo = pd.DataFrame({"Without": W[cs[0]], "Covered, %": [100 * (tot[-1] - E[i, -1]) / gp[-1] for i in range(len(W))]})
        out.table(loo, "If one measure fails")
    cb(1.)
    sp = 100 * (s * np.convolve(d, np.ones(w) / w, "valid") >= abs(need)).mean()
    out.head().cards({"Today": y[-1], f"Goal in {lf[-1]}": goal, "Needed, % a period": 100 * (np.exp(need) - 1), "Mean of the past, %": 100 * (np.exp(now) - 1), "Probability without a change, %": f"{100 * hit:.1f}"} | ({"Gap covered by the measures, %": f"{cov:.0f}"} if cov is not None and np.isfinite(cov) else {}))
    out.good(f"The goal needs {100 * (np.exp(need) - 1):.2f}% a period, against {100 * (np.exp(now) - 1):.2f}% in the past. " + (f"Windows of {w} periods with at least this speed: {sp:.0f}% of the past." if sp > 0 else f"No window of {w} periods in the past was as fast.") + f" Without a change the goal is reached with probability {100 * hit:.0f}%.")


page("fsback", "Backcasting from a goal", "flag", "Way back from the goal, milestones, speed against the past, delay, wedges of measures", "Starts with the wanted future and works back: what is needed, was it ever done, what does waiting cost, and do the measures suffice?", "Robinson (1982); Dreborg (1996); Pacala and Socolow (2004)", "", "energy", _o6, _c6, "Work back from the goal")


# ==================================================================== trend impact analysis
def _o7(o, x):
    e = EX.get(getattr(x, "example", None) or "", {})
    c = st.columns(4)
    a = dict(y=one(o, x, c[0], "y", "Series", "energy_use" if getattr(x, "example", None) == "energy" else e.get("target")))
    a["H"] = o.int(c[1], "H", "Periods ahead", 20, 3, 100)
    a["m"] = o.sel(c[2], "m", "Trend without surprises", {"auto": "Best on the past", "lin": "Straight line", "exp": "Constant growth", "drift": "Random walk with drift", "damp": "Trend that fades", "quad": "Curve of second order"})
    a["B"] = o.int(c[3], "B", "Simulations", 5000, 500, 50000, step=500)
    H = a["H"]
    d = pd.DataFrame([("New efficient technology", 60., 5, 3, 8, -15., -10.), ("Fast growth of industry", 35., 4, 1, 5, 12., 8.), ("Supply crisis", 25., 8, 0, 2, -18., -2.), ("Large new consumers (data centres)", 50., 3, 2, 6, 9., 9.)], columns=["Event", "Probability until the horizon, %", "Most likely after … periods", "Periods until the first effect", "Periods from first to largest effect", "Largest effect, %", "Lasting effect, %"])
    a["E"] = sheet(o, "E", "Events that the past does not know", d, rows="dynamic", help="Effects in % of the trend.", load=False)
    return a


def _tr(y, H, m):
    n = len(y)
    t, tf = np.arange(n), np.arange(n, n + H)
    ex = m in ("exp", "drift", "damp") and (y > 0).all()
    z = np.log(y) if ex else y
    if m in ("lin", "exp"):
        b = np.polyfit(t, z, 1)
        r = np.polyval(b, tf) + (z[-1] - np.polyval(b, n - 1)) * .8 ** np.arange(1, H + 1)
        fit = np.polyval(b, t)
    elif m == "quad":
        b = np.polyfit(t, z, 2)
        r = np.polyval(b, tf) + (z[-1] - np.polyval(b, n - 1)) * .8 ** np.arange(1, H + 1)
        fit = np.polyval(b, t)
    else:
        d = np.diff(z)
        g = d.mean() if m == "drift" else d[-min(10, n - 1):].mean()
        r = z[-1] + g * (np.arange(1, H + 1) if m == "drift" else np.cumsum(.93 ** np.arange(1, H + 1)))
        fit = np.r_[z[0], z[:-1] + g]
    return (np.exp(r), np.exp(fit)) if ex else (r, fit)


NM = {"lin": "Straight line", "exp": "Constant growth", "drift": "Random walk with drift", "damp": "Trend that fades", "quad": "Curve of second order"}


def _c7(out, x, a, cb):
    Y, t = x.get([a["y"]])
    y, H = Y[:, 0], a["H"]
    n = len(y)
    if n < 20:
        raise ModelError("At least 20 periods are needed.")
    C = list(a["E"].columns)
    D = clean(a["E"], "Event", C[1:], 1)
    f, xp, xf, lf = dates(x, t, H)
    hb = min(H, max(4, n // 4))
    O = range(max(12, n // 2), n - hb + 1)
    R = {k: np.array([y[s:s + hb] - _tr(y[:s], hb, k)[0] for s in O]) for k in NM}
    R["none"] = np.array([y[s:s + hb] - y[s - 1] for s in O])
    rm = {k: float(np.sqrt((v ** 2).mean())) for k, v in R.items()}
    m = min(NM, key=rm.get) if a["m"] == "auto" else a["m"]
    out.tab("Before: the trend")
    out.tests(ur(np.log(y) if (y > 0).all() else y, a["y"]), "Trend or random walk?")
    out.table(pd.DataFrame([{"Trend": NM.get(k, "No change"), "RMSE": v, "Mean error": R[k].mean(), "In use": "●" if k == m else ""} for k, v in sorted(rm.items(), key=lambda q: q[1])]), f"Trends on the past: {len(O)} dates, up to {hb} periods ahead")
    b, fit = _tr(y, H, m)
    e = R[m]
    rel = e / np.maximum(np.abs(np.array([y[s:s + hb] for s in O])), 1e-9)
    sh = np.sqrt((rel ** 2).mean(0))
    g_ = np.polyfit(np.log(np.arange(1, hb + 1)), np.log(np.maximum(sh, 1e-6)), 1)
    sd = np.exp(np.polyval([np.clip(g_[0], .3, 1.2), g_[1] + (g_[0] - np.clip(g_[0], .3, 1.2)) * np.log(hb)], np.log(np.arange(1, H + 1))))
    out.fig(lambda: fp.fitted(xp, y, fit, a["y"]), f"{NM[m]}: fit")
    cb(.3)
    G = np.random.default_rng(1)
    N = a["B"]
    K = len(D)
    p, mo, l1, l2, big, last = (D[c].to_numpy(float) for c in C[1:])
    p = np.clip(p / 100, 0, 1)
    h = np.arange(1, H + 1)
    J = np.zeros((N, K, H))
    W = np.zeros((N, K), bool)
    for k in range(K):
        W[:, k] = G.random(N) < p[k]
        c = float(np.clip(mo[k], 1, H))
        at = np.ceil(G.triangular(0, c, H, N) if H > 1 else np.ones(N))
        q = h[None] - at[:, None] - l1[k]
        r = max(l2[k], 1e-9)
        up = np.clip((q + 1) / r if l2[k] > 0 else (q >= 0) * 1., 0, 1)
        dn = np.clip((q + 1 - r) / max(r, 1), 0, 1)
        J[:, k] = W[:, k, None] * np.where(q < 0, 0, big[k] * up + (last[k] - big[k]) * dn) / 100
    u = G.standard_normal(N)[:, None] * sd
    M = np.prod(1 + J, 1)
    S = b * M * (1 + u)
    S0 = b * (1 + u)
    q0, q1 = np.quantile(S0, [.05, .5, .95], axis=0), np.quantile(S, [.05, .25, .5, .75, .95], axis=0)
    out.tab("With the events")

    def fig():
        g = go.Figure()
        past(g, xp, y, a["y"])
        band(g, xf, q0[0], q0[2], GREY, "Trend alone, 90%", .2)
        band(g, xf, q1[0], q1[4], CAT[0], "With events, 90%", .18)
        band(g, xf, q1[1], q1[3], CAT[0], "With events, 50%", .2)
        g.add_scatter(x=xf, y=b, mode="lines", name="Trend alone", line=dict(color=GREY, width=2.2, dash="dash"))
        g.add_scatter(x=xf, y=q1[2], mode="lines", name="With events, median", line=dict(color=CAT[0], width=3))
        g.update_yaxes(title_text=a["y"])
        return pl.finish(g, 470, True)
    out.fig(fig, "Trend impact analysis")
    out.table(pd.DataFrame({"Period": lf, "Trend alone": b, "With events, mean": S.mean(0), "Median": q1[2], "5%": q1[0], "25%": q1[1], "75%": q1[3], "95%": q1[4], "Difference of the means, %": 100 * (S.mean(0) / b - 1)}), "Forecast")
    out.fig(lambda: cp.dens({"Trend alone": S0[:, -1], "With events": S[:, -1]}, f"{a['y']} in {lf[-1]}"), "Distributions at the end")
    out.tab("The events")
    pk = []
    for k in range(K):
        pr = np.where(h - 1 < l1[k], 0, np.where(h - l1[k] <= max(l2[k], 1), big[k] * np.minimum((h - l1[k]) / max(l2[k], 1), 1), big[k] + (last[k] - big[k]) * np.minimum((h - l1[k] - max(l2[k], 1)) / max(l2[k], 1), 1)))
        pk.append(pr)
    out.fig(lambda: cp.groups(h, {str(D["Event"][k]): pk[k] for k in range(K)}, "% of the trend", "Periods after the event", markers=False), "Effect of each event over time")
    rw = []
    for k in range(K):
        w = W[:, k]
        z = S[:, -1]
        o = np.prod(1 + np.delete(J, k, 1), 1)[:, -1] * b[-1] * (1 + u[:, -1])
        rw.append({"Event": D["Event"][k], "Probability, %": 100 * p[k], "Mean effect at the end, %": 100 * (z.mean() / o.mean() - 1), "Value if it happens": z[w].mean() if w.any() else np.nan, "Value if not": z[~w].mean() if (~w).any() else np.nan, "Share of the variance, %": 100 * max(0, 1 - o.var() / z.var())})
    T1 = pd.DataFrame(rw).sort_values("Mean effect at the end, %", key=lambda s: -s.abs())
    out.table(T1, "Which event matters?")
    o1 = T1.iloc[::-1]
    out.fig(lambda: cp.hbars(list(o1["Event"]), o1["Mean effect at the end, %"].to_numpy(float), "Mean effect at the end, %", ref=0, fmt=".1f", colors=["#4C9F70" if v > 0 else "#C0392B" for v in o1["Mean effect at the end, %"]]), "Mean effects")
    ct = W.sum(1)
    out.table(pd.DataFrame([{"Events that happen": i, "Probability, %": 100 * (ct == i).mean(), "Mean value at the end": S[ct == i, -1].mean() if (ct == i).any() else np.nan} for i in range(K + 1)]), "How many events?")
    se = []
    for k in range(K):
        for z in (-20, 20):
            pp = np.clip(p[k] + z / 100, 0, 1)
            ef = 1 + (J[W[:, k], k, -1].mean() if W[:, k].any() else 0) * pp
            e0 = 1 + J[:, k, -1].mean()
            se.append((D["Event"][k], z, 100 * (ef / e0 - 1)))
    out.table(pd.DataFrame([{"Event": D["Event"][k], "Probability 20 points lower, change of the mean in %": se[2 * k][2], "20 points higher, %": se[2 * k + 1][2]} for k in range(K)]), "If the probabilities are wrong")
    cb(1.)
    z = 100 * (S[:, -1].mean() / b[-1] - 1)
    out.head().cards({"Trend": NM[m], f"Trend alone, {lf[-1]}": b[-1], "With events, median": q1[2, -1], "90% range": f"{q1[0, -1]:.4g} to {q1[4, -1]:.4g}", "Mean effect of the events, %": f"{z:.1f}", "Most important": str(T1.iloc[0]["Event"])})
    out.good(f"The events move the mean in {lf[-1]} by {z:.1f}% and widen the 90% range from {q0[2, -1] - q0[0, -1]:.3g} to {q1[4, -1] - q1[0, -1]:.3g}.")


page("fstrend", "Trend impact analysis", "show_chart", "Trend without surprises, events with probability, delay and effect, simulation", "The past gives the trend, people give the events that the past does not know. Both together give a wider and more honest range.", "Gordon (1994); Agami et al. (2008)", "", "energy", _o7, _c7, "Add the events")


# ==================================================================== early warnings
def _o8(o, x):
    own = getattr(x, "example", None) == "energy"
    c = st.columns(4)
    a = dict(y=one(o, x, c[0], "y", "Series", "water_stress" if own else None))
    a["w"] = o.int(c[1], "w", "Window, % of the series", 50, 20, 80)
    a["bw"] = o.int(c[2], "bw", "Smoothing of the trend, % of the series", 10, 2, 50, "Small: a flexible trend is taken out. Large: slow movements stay in.")
    a["B"] = o.int(c[3], "B", "Simulations", 300, 100, 5000, step=100)
    return a


def _c8(out, x, a, cb):
    Y, t = x.get([a["y"]])
    y = Y[:, 0]
    n = len(y)
    if n < 40:
        raise ModelError("At least 40 periods are needed.")
    w = max(10, int(n * a["w"] / 100))
    bw = max(1., n * a["bw"] / 100)
    tr, e, o, k, p = F.earlytest(y, w, bw, a["B"])
    cb(.5)
    xp = x.time(t)
    out.tab("Before: the series")
    out.fig(lambda: cp.groups(xp, {a["y"]: y, "Trend": tr}, a["y"], markers=False), "Series and trend")
    out.fig(lambda: cp.groups(xp, {"Deviation": e}, "", markers=False, shade=None), "Deviations from the trend")
    q, m, pv = lb(e)
    jb = stats.jarque_bera(e)
    out.tests([T("Ljung-Box", "No memory in the deviations", q, f"χ²({m})", pv, "There is memory to be measured", "No memory: signals will be weak")] + [T("Jarque-Bera", "Normal deviations", jb[0], "χ²(2)", jb[1], "Extreme values: check outliers", "Fine")] + ur(e, "Deviations")[:1], "Deviations")
    out.tab("Signals")
    want = {"Autocorrelation": "rises: slower return after shocks", "Std. deviation": "rises: larger swings", "Skewness": "moves away from zero: one side is preferred", "Low-frequency share": "rises: slow movements dominate"}
    xw = xp[w - 1:]
    for q in o:
        out.fig(lambda q=q: cp.groups(xw, {q: o[q]}, q, markers=False, height=300), q, f"Kendall trend {k[q]:.2f}, p-value {p[q]:.3f}. Before a turn it {want[q]}.")
    out.tests([T(q, "No trend, as in a stable process with the same memory", k[q], "Kendall τ, simulated", p[q], "Warning", "No signal") for q in o], "Tests of the signals", f"p-values from {a['B']} series without any change.")
    s = 1 / np.maximum(-np.log(np.clip(o["Autocorrelation"], .01, .999)), .01)
    out.table(pd.DataFrame({"Measure": list(o), "First window": [v[0] for v in o.values()], "Last window": [v[-1] for v in o.values()], "Kendall τ": list(k.values()), "p-value": list(p.values())}), "First and last window", f"Time to forget two thirds of a shock: from {s[0]:.1f} to {s[-1]:.1f} periods.")
    out.tab("After: does it depend on the choices?")
    WW, BB = [30, 40, 50, 60, 70], [5, 8, 10, 15, 20, 30]
    Z1, Z2 = np.empty((len(BB), len(WW))), np.empty((len(BB), len(WW)))
    for i, b in enumerate(BB):
        for j, v in enumerate(WW):
            r = F.early(y, max(10, int(n * v / 100)), n * b / 100)[3]
            Z1[i, j], Z2[i, j] = r["Autocorrelation"], r["Std. deviation"]
        cb(.5 + .25 * (i + 1) / len(BB))
    out.fig(lambda: pl.heat(Z1, [f"{v}%" for v in WW], [f"{b}%" for b in BB], "Kendall τ", -1, 1, mid=0, xtitle="Window", ytitle="Smoothing"), "Trend of the autocorrelation for other windows and smoothing")
    out.fig(lambda: pl.heat(Z2, [f"{v}%" for v in WW], [f"{b}%" for b in BB], "Kendall τ", -1, 1, mid=0, xtitle="Window", ytitle="Smoothing"), "Trend of the standard deviation")
    sh = 100 * (Z1 > 0).mean(), 100 * (Z2 > 0).mean()
    hit = sum(p[q] < .1 for q in o)
    out.table(pd.DataFrame({"Measure": ["Autocorrelation", "Std. deviation"], "Settings with a rising trend, %": sh, "Mean Kendall τ": [Z1.mean(), Z2.mean()]}), "Over all settings")
    lead = p["Autocorrelation"] < .1 and p["Std. deviation"] < .1
    v = "Strong warning" if lead and min(sh) > 80 else "Warning" if hit >= 1 and max(sh) > 70 else "No warning"
    out.head().cards({"Verdict": v, "Signals at 10%": f"{hit} of {len(o)}", "Autocorrelation, last window": o["Autocorrelation"][-1], "Its trend (Kendall)": k["Autocorrelation"], "p-value": p["Autocorrelation"]})
    if v == "No warning":
        out.good("The series shows no loss of stability. Turns that come from a sudden shock give no such signs, so this is no proof of safety.")
    else:
        out.bad("The series returns more slowly to its trend or swings more than before. Such signs can come before a turn. They say nothing about when, and some of them are false alarms.")
    out.links(["fsscan", "bp", "events"], "Go on with")


page("fsearly", "Early warnings of a turn", "notifications_active", "Rising memory and variance, skewness, spectrum; simulated tests, all settings", "Systems close to a turning point recover more slowly from shocks. Looks for this loss of stability in one series.", "Scheffer et al. (2009); Dakos et al. (2012)", "earlywarnings, EWS (R)", "energy", _o8, _c8, "Look for warnings")
