"""Types of forecast, fourth part: scenarios, conditional forecasts, judgment, backcasts."""
import numpy as np
import pandas as pd
import streamlit as st
from scipy import stats
from engine import cond, fc, fceval as fe, kinds as kd, score as sc
from engine.base import ModelError
from engine.fc import METHODS, TAUS, Fc
from ui import cp, fp, plots as pl
from ui.colors import CAT
from ui.report import cell
from .frame import Box, before, data_opts, forecast
from .page import EX, T, page
from .types_ import ALL, LV, crit, picks

XM = ["arimax", "tslm", "dhr", "adl", "ucm", "bsts", "tvpar", "prophet", "ridge", "lasso", "robreg", "gpr", "rf", "xgb", "lgbm"]


def grid(o, n, label, d, tag="", rows="fixed", help=None, cfg=None, height="content", hide=True):
    """A table that the reader fills in; its values are part of the options."""
    if label:
        st.markdown(f"**{label}**" + (f"  \n{help}" if help else ""))
    r = st.data_editor(d, key=o.k(f"{n}_{abs(hash((tag, tuple(d.columns), len(d)))) % 10 ** 7}"), num_rows=rows, hide_index=hide, column_config=cfg, height=height, width="stretch")
    o._r(n, label or n, tuple(map(tuple, r.astype(object).where(r.notna(), None).to_numpy())), "table")
    return r


def fan2(b, S, ytitle, lohi=None, height=440, tail=None):
    n, H = len(b.y), b.H
    k = min(n, tail or max(4 * H, 3 * b.s, 30))
    f = lambda v: np.r_[np.full(k - 1, np.nan), b.y[-1], v]
    return cp.groups(b.all[n - k:], {"Data": np.r_[b.y[-k:], np.full(H, np.nan)]} | {q: f(v) for q, v in S.items()}, ytitle, "", shade=None, markers=False, height=height, colors={"Data": "#3b2f1e"}, bands=None if not lohi else {q: (f(u), f(v)) for q, (u, v) in lohi.items()})


# ==================================================================== scenarios
SH = {"step": "At once, and it stays", "ramp": "Grows step by step", "pulse": "First third only", "late": "From the middle on"}


def shape(k, H):
    t = np.arange(1, H + 1)
    return {"step": np.ones(H), "ramp": t / H, "pulse": (t <= max(1, H // 3)).astype(float), "late": (t > H // 2).astype(float)}[k]


def _o1(o, x):
    a = data_opts(o, x, "sales", 2, False, 12, "sales", ["promotion", "price", "web_index"])
    c = st.columns(4)
    a["m"] = o.sel(c[0], "m", "Model", {k: METHODS[k].name for k in XM})
    a["base"] = o.sel(c[1], "base", "Predictors in the baseline", {"known": "From the file, else forecast", "fc": "Forecast one by one", "last": "Stay at the last value"})
    a["k"] = o.int(c[2], "k", "Past forecast dates", 12, 4, 100, "Sizes of past errors give the intervals.")
    a["level"] = o.sel(c[3], "level", "Interval level, %", LV, index=LV.index(80))
    d = x.df[[a["y"]] + a["X"]].dropna().to_numpy(float)
    X = d[:, 1:]
    n = len(d)
    Z = np.column_stack([np.ones(n), np.arange(n) / n, X] + ([np.arange(n) % a["s"] == j for j in range(1, a["s"])] if a["s"] > 1 and n > 4 * a["s"] else []))
    b = np.linalg.lstsq(Z, d[:, 0], rcond=None)[0][2:2 + X.shape[1]]
    h = min(a["H"], n // 3)
    u = np.array([np.std(X[h:, j] - X[:-h, j]) if len(np.unique(X[:, j])) > 3 else 1. for j in range(X.shape[1])])
    u = np.array([float(f"{v:.2g}") for v in u])
    up = np.sign(np.where(b == 0, 1, b)) * u
    d0 = pd.DataFrame([{"Scenario": "Baseline", "Probability, %": 50., "When": SH["step"]} | {k: 0. for k in a["X"]}, {"Scenario": "Favourable", "Probability, %": 25., "When": SH["ramp"]} | dict(zip(a["X"], up)), {"Scenario": "Unfavourable", "Probability, %": 25., "When": SH["ramp"]} | dict(zip(a["X"], -up))])
    g = grid(o, "sc", "Scenarios: change of each predictor against the baseline, in its own units", d0, f"{a['y']}{a['H']}", "dynamic", "Change the numbers, or add rows. The first numbers are one usual change over the horizon, in the direction that raises or lowers the target.", {"When": st.column_config.SelectboxColumn(options=list(SH.values()), required=True), "Scenario": st.column_config.TextColumn(required=True)})
    g = g.dropna(subset=["Scenario"]).fillna({"Probability, %": 0., "When": SH["step"]} | {k: 0. for k in a["X"]})
    a["sc"] = g.to_dict("records")
    c = st.columns([1.2, 2])
    lv = o.text(c[0], "goal", "Goal: value of the target at the end", "", "Empty: 5% above the baseline. The page finds the change of each predictor that reaches it.")
    try:
        a["goal"] = float(lv.replace(",", ".")) if lv.strip() else None
    except ValueError:
        st.error("The goal must be a number.")
        st.stop()
    if o.tog(st, "edit", "Edit the baseline of the predictors period by period"):
        B = Box(x, a)
        F = fc.future(B.X, B.xn, B.H, a["base"], B.s, B.given)
        q = grid(o, "bx", "Baseline of the predictors", pd.DataFrame({"Period": B.xl} | {k: np.round(F[:, j], 4) for j, k in enumerate(B.xn)}), f"{a['y']}{a['H']}{a['base']}", cfg={"Period": st.column_config.TextColumn(disabled=True)})
        a["bx"] = q[B.xn].to_numpy(float)
    if not a["sc"]:
        st.warning("Write at least one scenario.")
        st.stop()
    return a


def _c1(out, x, a, cb):
    b = Box(x, a)
    y, H, s, n, d = b.y, b.H, b.s, len(b.y), len(b.xn)
    F0 = a.get("bx")
    if F0 is None:
        F0 = fc.future(b.X, b.xn, H, a["base"], s, b.given)
    if not np.isfinite(F0).all():
        raise ModelError("The baseline of the predictors has empty cells.")
    nm = [str(r["Scenario"]) for r in a["sc"]]
    if len(set(nm)) < len(nm):
        raise ModelError("Two scenarios have the same name.")
    back = {v: k for k, v in SH.items()}
    run = lambda Xf: kd.do(a["m"], y, H, s, b.X, Xf, b.xn)
    memo = {}

    def f(Xf):
        k = np.round(Xf, 10).tobytes()
        if k not in memo:
            memo[k] = run(Xf)
        return memo[k].mean
    P = {}
    for r in a["sc"]:
        P[str(r["Scenario"])] = F0 + np.outer(shape(back.get(r["When"], "step"), H), [float(r[k] or 0) for k in b.xn])
    f0 = f(F0)
    M = {k: f(v) for k, v in P.items()}
    cb(.3)
    E = fc.origins(n, H, a["k"], 1, max(3 * s, 30, 3 * d + 15), True)
    tr = kd.roll(a["m"], y, H, s, E, X=b.X, cb=lambda v: cb(.3 + .5 * v))
    w = np.array([max(float(r["Probability, %"] or 0), 0) for r in a["sc"]])
    w = w / w.sum() if w.sum() > 0 else np.ones(len(w)) / len(w)
    Q = {k: np.maximum.accumulate(fc.conformal(v, tr.E), 1) for k, v in M.items()}
    band = {k: fc.interval(q, a["level"]) for k, q in Q.items()}
    G = np.random.default_rng(1)
    U = G.random((4000, H))
    pick = G.choice(len(nm), 4000, p=w)
    mix = np.empty((4000, H))
    for j, k in enumerate(nm):
        i = pick == j
        for h in range(H):
            mix[i, h] = np.interp(U[i, h], TAUS, Q[k][h])
    out.head()
    out.cards({k: M[k][-1] for k in nm[:4]} | {"Mean over the scenarios": float(sum(w[j] * M[k][-1] for j, k in enumerate(nm)))} | {"RMSE when the predictors are known": float(np.sqrt(np.nanmean(tr.E ** 2)))})
    hi_, lo_ = max(nm, key=lambda k: M[k][-1]), min(nm, key=lambda k: M[k][-1])
    out.good(f"In {b.xl[-1]} the forecast goes from {cell(M[lo_][-1], 3)} ({lo_}) to {cell(M[hi_][-1], 3)} ({hi_}).")
    out.tab("Scenarios")
    out.fig(lambda: fan2(b, M, b.name, band if len(nm) <= 3 else None), "Forecast by scenario", f"Bands: {a['level']}%, given that the scenario comes true. From past errors with known predictors.")
    out.table(pd.DataFrame({"Period": b.xl} | M | {"Weighted mean": sum(w[j] * M[k] for j, k in enumerate(nm))}), "Forecasts", digits=3)
    rf = nm[0]
    out.table(pd.DataFrame([{"Scenario": k, "Probability, %": 100 * w[j], "At the end": M[k][-1], f"{a['level']}% low": band[k][0][-1], f"{a['level']}% high": band[k][1][-1], "Sum over the horizon": M[k].sum(), f"Sum against {rf}, %": 100 * (M[k].sum() / M[rf].sum() - 1) if M[rf].sum() else np.nan, "Largest distance": (M[k] - M[rf])[np.argmax(np.abs(M[k] - M[rf]))]} for j, k in enumerate(nm)]), "Summary", digits=3)
    if len(nm) > 1:
        out.fig(lambda: cp.groups(b.xf, {k: M[k] - M[rf] for k in nm[1:]}, "Difference", "", shade=None), f"Difference from {rf}")
    qq = np.quantile(mix, TAUS, axis=0).T
    out.fig(lambda: fp.fan(b.tm, y, b.xf, mix.mean(0), qq, TAUS, b.name), "All scenarios together", "The distributions of the scenarios, weighted by their probabilities. Shades: 50, 80, 95 and 99%.")
    out.tab("What drives them")
    rows = []
    for k in nm:
        t_ = M[k][-1] - f0[-1]
        z = {q: f(np.where(np.arange(d) == j, P[k], F0))[-1] - f0[-1] for j, q in enumerate(b.xn)}
        if any(abs(v) > 1e-12 for v in z.values()):
            rows.append({"Scenario": k, "Whole effect": t_} | z | {"Together, beyond the sum": t_ - sum(z.values())})
    cb(.88)
    if rows:
        R = pd.DataFrame(rows)
        out.table(R, f"Effect of each predictor in {b.xl[-1]}", "Each predictor is moved alone; what remains comes from their joint effect.", digits=4)
        out.fig(lambda: fp.stack(R["Scenario"], R[b.xn].to_numpy(float), b.xn, "Effect") if (R[b.xn].to_numpy() >= 0).all() else _bars(R, b.xn), "Effects by scenario")
    sd = np.array([np.std(b.X[:, j]) for j in range(d)])
    To = []
    for j, q in enumerate(b.xn):
        e = np.eye(d)[j] * sd[j]
        To.append((q, f(F0 - e)[-1] - f0[-1], f(F0 + e)[-1] - f0[-1]))
    To.sort(key=lambda r: abs(r[2] - r[1]))
    out.fig(lambda: _torn(To), "Which predictor matters most", f"Change of the forecast for {b.xl[-1]} when a predictor is one standard deviation lower or higher all the time.")
    out.tab("Reach a goal")
    goal = a["goal"] if a["goal"] is not None else f0[-1] + .05 * abs(f0[-1])
    rw = []
    for j, q in enumerate(b.xn):
        g = lambda v: f(F0 + np.eye(d)[j] * v)[-1] - goal
        v0, v1, g0, g1 = 0., sd[j], g(0.), g(sd[j])
        for _ in range(5):
            if abs(g1 - g0) < 1e-12 or abs(g1) < 1e-6 * max(abs(goal), 1):
                break
            v0, v1, g0 = v1, v1 - g1 * (v1 - v0) / (g1 - g0), g1
            if abs(v1) > 50 * sd[j]:
                break
            g1 = g(v1)
        ok = abs(g1) < 1e-3 * max(abs(goal), 1) and abs(v1) <= 50 * sd[j]
        nx = F0[:, j] + v1
        rw.append({"Predictor": q, "Change needed, all periods": v1 if ok else np.nan, "In standard deviations": v1 / sd[j] if ok and sd[j] else np.nan, "Value at the end": nx[-1] if ok else np.nan, "Seen in the past": "–" if not ok else "yes" if b.X[:, j].min() <= nx.min() and nx.max() <= b.X[:, j].max() else "no, outside the data"})
    out.table(pd.DataFrame(rw), f"What would bring {b.name} to {cell(goal, 3)} in {b.xl[-1]}?", "One predictor moves, the others stay at their baseline. Empty: it cannot do it alone.", digits=3)
    cb(.95)
    out.tab("Are they plausible?")
    h = min(H, n // 3)
    D = b.X[h:] - b.X[:-h]
    S = np.cov(D.T).reshape(d, d) + 1e-9 * np.eye(d) * np.trace(np.atleast_2d(np.cov(D.T))) / d
    rr, tt = [], []
    for k in nm:
        v = P[k][-1] - b.X[-1] - D.mean(0)
        q = float(v @ np.linalg.solve(S, v))
        far = [b.xn[j] for j in range(d) if P[k][:, j].min() < b.X[:, j].min() or P[k][:, j].max() > b.X[:, j].max()]
        rr.append({"Scenario": k, "Distance to usual changes": np.sqrt(q)} | {f"{z}, at the end": P[k][-1, j] for j, z in enumerate(b.xn)} | {"Outside the data": ", ".join(far) or "none"})
        tt.append(T(k, f"Changes of the predictors over {h} periods as usual", q, f"χ²({d})", stats.chi2.sf(q, d), "Rare in the past", "Seen before"))
    out.table(pd.DataFrame(rr), "Scenarios of the predictors", digits=3)
    out.tests(tt, "How rare are such changes?", "Mahalanobis distance of the change of all predictors, against changes of the same length in the past.")
    for j, q in enumerate(b.xn):
        k_ = min(n, max(4 * H, 3 * s))
        out.fig(lambda j=j: cp.groups(b.all[n - k_:], {"Data": np.r_[b.X[-k_:, j], np.full(H, np.nan)]} | {k: np.r_[np.full(k_ - 1, np.nan), b.X[-1, j], P[k][:, j]] for k in nm}, b.xn[j], "", shade=None, markers=False, colors={"Data": "#3b2f1e"}), "Predictor: " + q)
    out.tab("Can the model be trusted?")
    F_ = {METHODS[a["m"]].name + ", predictors known": tr.F}
    for k in ("theta", "naive"):
        F_[kd.QUICK[k] + ", no predictors"] = kd.roll(k, y, H, s, E).F
    crit(out, b, E, tr.A, F_, a | {"step": 1}, "Do the predictors help?", "If a method without predictors does as well, scenarios of these predictors say little about the target.")
    out.note("A scenario answers “what if”. It assumes that the link between the predictors and the target stays as it was, and that the predictors cause the change. A link that comes from a third cause misleads here.", "info")
    before(out, b)


def _bars(R, N):
    import plotly.graph_objects as go
    f = go.Figure()
    for j, q in enumerate(N):
        f.add_bar(x=R["Scenario"], y=R[q], name=q, marker_color=CAT[j % 8])
    f.update_layout(barmode="relative")
    f.update_yaxes(title_text="Effect")
    return pl.finish(f, 400, True)


def _torn(To):
    import plotly.graph_objects as go
    f = go.Figure()
    f.add_bar(y=[t[0] for t in To], x=[t[1] for t in To], orientation="h", name="One std. deviation lower", marker_color=CAT[1])
    f.add_bar(y=[t[0] for t in To], x=[t[2] for t in To], orientation="h", name="One std. deviation higher", marker_color=CAT[0])
    f.update_layout(barmode="overlay")
    f.update_traces(opacity=.85)
    f.update_xaxes(title_text="Change of the forecast", zeroline=True)
    return pl.finish(f, 160 + 44 * len(To), True)


page("scenario", "Scenarios of the predictors", "alt_route", "What if? Editable scenarios, drivers, goal seeking, plausibility", "The target is forecast under several futures of its predictors. You write the scenarios in a table and give their probabilities.", "Pankratz (1991); Harvey (1989); Box and Tiao (1975); Lei et al. (2018) for the intervals", "R: forecast::Arima with xreg; Stata: arima, forecast adjust", "sales", _o1, _c1, "Compare the scenarios", also=ALL)


# ==================================================================== conditional forecasts
def _o2(o, x):
    a = data_opts(o, x, "macro", 2, True, 8, "growth", ["inflation", "interest", "unemployment"])
    N = [a["y"]] + a["X"]
    c = st.columns(4)
    a["p"] = o.int(c[0], "p", "Lags", 2 if a["s"] < 5 else 3, 1, 24)
    a["lam"] = o.num(c[1], "lam", "Tightness of the Minnesota prior", .2, 0., 5., "0: no prior, ordinary least squares.", .05)
    a["seas"] = o.tog(c[2], "seas", "Season dummies", False, off=a["s"] < 2)
    a["trend"] = o.tog(c[3], "trend", "Linear trend", False)
    B = Box(x, a)
    vs = a["X"][min(1, len(a["X"]) - 1)] if a["X"] else N[0]
    z = x.df[vs].dropna().to_numpy(float)
    d0 = pd.DataFrame({"Period": B.xl} | {k: np.full(a["H"], np.nan) for k in N})
    d0.loc[:min(3, a["H"] - 1), vs] = float(f"{z[-1] + z.std():.3g}")
    g = grid(o, "cn", "Conditions: write the values that you want to impose; leave the others empty", d0, f"{a['y']}", help=f"As a start, {vs} is held one standard deviation above its last value for four periods.", cfg={"Period": st.column_config.TextColumn(disabled=True)} | {k: st.column_config.NumberColumn(k) for k in N})
    a["C"] = g[N].astype(float).to_numpy()
    c = st.columns(4)
    a["soft"] = o.num(c[0], "soft", "Uncertainty of the conditions", 0., 0., 10., "0: exact. 0.5: the standard deviation of a condition is half that of the model's own forecast.", .1)
    a["by"] = o.sel(c[1], "by", "Which shocks bring it about", {"all": "Any: the most likely ones", "own": "Only shocks of the conditioned series"} | {f"s{j}": f"Only shocks of {k}" for j, k in enumerate(N)}, "Recursive order: the first series is hit within the period only by its own shock.")
    a["B"] = o.int(c[2], "B", "Draws", 400, 100, 5000)
    a["k"] = o.int(c[3], "k", "Past forecast dates", 30, 8, 200)
    a["level"], a["seed"], a["step"] = 90, 1, 1
    if not np.isfinite(a["C"]).any():
        st.warning("Write at least one condition in the table.")
        st.stop()
    return a


def _c2(out, x, a, cb):
    b = Box(x, a)
    N = [b.name] + b.xn
    Y = np.column_stack([b.y, b.X])
    n, m = Y.shape
    H, p = b.H, a["p"]
    v = cond.Var(Y, p, b.s, a["seas"], a["lam"], a["trend"])
    C = a["C"]
    cs = [j for j in range(m) if np.isfinite(C[:, j]).any()]
    use = None if a["by"] == "all" else np.concatenate([np.arange(j, H * m, m) for j in (cs if a["by"] == "own" else [int(a["by"][1:])])])
    use = None if use is None else np.sort(use)
    y0, R = v.path(v.B, H), v.load(v.B, v.V, H)
    sd0 = np.sqrt(np.diag(R @ R.T)).reshape(H, m)
    soft = a["soft"] * sd0 if a["soft"] else None
    mc, V, e, stt, q = cond.solve(y0, R, C, soft, use)
    g = np.random.default_rng(a["seed"])
    U, W, sh = [], [], []
    tries = 0
    while len(U) < a["B"] and tries < 6 * a["B"]:
        tries += 1
        B_, V_ = v.draw(g)
        if v.stable(B_) > 1.02:
            continue
        yb, R_ = v.path(B_, H), v.load(B_, V_, H)
        try:
            mm, VV, ee, _, _ = cond.solve(yb, R_, C, soft, use)
        except (ModelError, np.linalg.LinAlgError):
            continue
        L = np.linalg.cholesky(VV + 1e-10 * np.trace(VV) / len(VV) * np.eye(len(VV)))
        U.append(yb + (R_ @ g.standard_normal(H * m)).reshape(H, m)), W.append(mm + (L @ g.standard_normal(H * m)).reshape(H, m)), sh.append(ee)
        if tries % 20 == 0:
            cb(.55 * len(U) / a["B"])
    if len(U) < 50:
        raise ModelError("Nearly all draws of the system explode. Use fewer lags, a tighter prior, or changes of the series.")
    U, W, sh = np.array(U), np.array(W), np.array(sh)
    lo, hi = np.quantile(W, [.05, .95], 0)
    l0, h0 = np.quantile(U, [.05, .95], 0)
    out.head()
    pv = stats.chi2.sf(stt, q)
    out.cards({"Conditions": q, f"{b.name}, end, conditional": W[:, -1, 0].mean(), f"{b.name}, end, without conditions": U[:, -1, 0].mean(), "Size of the shocks needed": float(np.sqrt(stt)), "Probability of shocks that large": f"{100 * pv:.1f}%"})
    (out.good if pv > .1 else out.bad)(f"The conditions change the forecast of {b.name} by {cell(W[:, :, 0].mean() - U[:, :, 0].mean(), 3)} on average over the horizon. " + ("The shocks that they need are of a usual size." if pv > .1 else "They need shocks that are rarely so large, so read the result with care."))
    out.tab("Conditional forecast")
    k = min(n, max(4 * H, 24))
    ax = b.all[n - k:]
    pre = np.full(k - 1, np.nan)
    for j, w in enumerate(N):
        z = lambda M: np.r_[pre, Y[-1, j], M[:, j]]
        out.fig(lambda j=j: cp.groups(ax, {"Data": np.r_[Y[-k:, j], np.full(H, np.nan)], "Without conditions": np.r_[pre, Y[-1, j], U[:, :, j].mean(0)], "Conditional": np.r_[pre, Y[-1, j], W[:, :, j].mean(0)], "Imposed": np.r_[np.full(k, np.nan), C[:, j]]}, N[j], "", shade=None, markers=False, colors={"Data": "#3b2f1e", "Without conditions": CAT[3], "Conditional": CAT[0], "Imposed": CAT[1]}, dash={"Without conditions": "dash", "Imposed": "dot"}, bands={"Conditional": (np.r_[pre, Y[-1, j], lo[:, j]], np.r_[pre, Y[-1, j], hi[:, j]]), "Without conditions": (np.r_[pre, Y[-1, j], l0[:, j]], np.r_[pre, Y[-1, j], h0[:, j]])}), w + (", conditioned" if j in cs else ""), "Bands: 90%, with the uncertainty of the coefficients.")
    D = {"Period": b.xl}
    for j, w in enumerate(N):
        D |= {w: W[:, :, j].mean(0), f"{w}, 5%": lo[:, j], f"{w}, 95%": hi[:, j]}
    out.table(pd.DataFrame(D), "Conditional forecasts", digits=3)
    out.table(pd.DataFrame({"Period": b.xl} | {w: (W[:, :, j].mean(0) - U[:, :, j].mean(0)) for j, w in enumerate(N)}), "Conditional minus unconditional", digits=3)
    out.fig(lambda: pl.heat((W.mean(0) - U.mean(0)).T / sd0.mean(0)[:, None], b.xl, N, "Std. deviations", mid=0, height=140 + 40 * m), "What the conditions change", "In standard deviations of the forecast without conditions.")
    out.tab("Shocks and plausibility")
    S = e.reshape(H, m)
    out.fig(lambda: _sh(b.xl, S, N), "Shocks that bring the conditions about", "Recursive shocks in standard deviations: the smallest set that meets the conditions.")
    out.table(pd.DataFrame({"Period": b.xl} | {f"Shock of {w}": S[:, j] for j, w in enumerate(N)}), "Shocks", digits=3)
    tt = [T("All conditions (Leeper and Zha)", "The shocks are of a usual size", stt, f"χ²({q})", pv, "Unlikely in this system", "Modest")]
    for j in range(m):
        if abs(S[:, j]).max() > 1e-9:
            i = min(H, max(1, int((np.abs(S[:, j]) > 1e-9).sum())))
            tt.append(T(f"Largest shock of {N[j]}", "Usual size", np.abs(S[:, j]).max(), "Largest of normal values", 1 - (1 - 2 * stats.norm.sf(np.abs(S[:, j]).max())) ** i, "Unusual", "Usual"))
    out.tests(tt, "Are the conditions plausible?", "Large shocks also mean that people may change their behaviour, so the system itself may change (Lucas critique).")
    al = []
    for u_, lb in [(None, "Any shocks")] + [(np.arange(j, H * m, m), f"Only shocks of {N[j]}") for j in range(m)]:
        try:
            r = cond.solve(y0, R, C, soft, u_)
            al.append({"Shocks": lb, f"{b.name}, mean": r[0][:, 0].mean(), f"{b.name}, end": r[0][-1, 0], "Size": np.sqrt(r[3]), "Probability of shocks that large, %": 100 * stats.chi2.sf(r[3], r[4])})
        except (ModelError, np.linalg.LinAlgError):
            al.append({"Shocks": lb, f"{b.name}, mean": np.nan, f"{b.name}, end": np.nan, "Size": np.nan, "Probability of shocks that large, %": np.nan})
    out.table(pd.DataFrame(al), "Does it matter where the change comes from?", "The same path has other effects when other shocks cause it (Antolín-Díaz, Petrella and Rubio-Ramírez 2021). The names of the shocks follow the order of the series; empty: they cannot do it.", digits=3)
    pr = []
    for j, w in enumerate(N):
        l = Y[-1, j]
        pr.append({"Series": w, "Last value": l, "Below it at the end, %": 100 * (W[:, -1, j] < l).mean(), "Without conditions, %": 100 * (U[:, -1, j] < l).mean(), "Std. deviation at the end": W[:, -1, j].std(), "Without": U[:, -1, j].std()})
    out.table(pd.DataFrame(pr), "Probabilities", digits=2)
    out.tab("Does knowing help?")
    E = fc.origins(n, H, a["k"], 1, max(4 * p * m, 40, n // 3), True)
    Fu, Fc_, A = [], [], []
    ob = np.isfinite(C)
    ob[:, 0] = False
    if ob.any() and len(E) >= 5:
        for i, t in enumerate(E):
            w = cond.Var(Y[:t], p, b.s, a["seas"], a["lam"], a["trend"])
            yb, Rr = w.path(w.B, H), w.load(w.B, w.V, H)
            Cc = np.where(ob, Y[t:t + H], np.nan)
            Fu.append(yb[:, 0]), Fc_.append(cond.solve(yb, Rr, Cc)[0][:, 0]), A.append(Y[t:t + H, 0])
            cb(.6 + .35 * (i + 1) / len(E))
        out.note(f"At {len(E)} past dates the true future values of the conditioned series are given to the system. If this does not lower the error of {b.name}, conditions on them say little.", "info")
        crit(out, b, E, np.array(A), {"With the true values of the conditions": np.array(Fc_), "Without conditions": np.array(Fu), "Last value": np.repeat(b.y[E - 1][:, None], H, 1)}, a)
    else:
        out.note("Only the target itself is conditioned, or the series is short: there is nothing to test.", "info")
    out.tab("The system")
    rt = v.stable(v.B)
    out.cards({"Lags": p, "Series": m, "Largest root": rt, "Observations": n - p, "Prior mean, random walk": int(v.rw.sum())})
    from statsmodels.stats.diagnostic import acorr_ljungbox
    out.tests([T(f"Ljung and Box, errors of {w}", "No memory left", *(lambda r: (float(r["lb_stat"].iloc[0]), "χ²", float(r["lb_pvalue"].iloc[0])))(acorr_ljungbox(v.U[:, j], [min(10, n // 5)], model_df=0)), "Memory is left: add lags", "Fine") for j, w in enumerate(N)] + [T(f"Jarque and Bera, errors of {w}", "Normal", *(lambda r: (float(r.statistic), "χ²(2)", float(r.pvalue)))(stats.jarque_bera(v.U[:, j])), "Not normal: the bands are approximate", "Fine") for j, w in enumerate(N)], "Tests of the errors")
    cr = np.corrcoef(v.U.T)
    out.fig(lambda: pl.heat(cr, N, N, "Correlation", -1, 1, height=170 + 40 * m), "Correlation of the errors")
    before(out, b)


def _sh(xl, S, N):
    import plotly.graph_objects as go
    f = go.Figure()
    for j, w in enumerate(N):
        f.add_bar(x=xl, y=S[:, j], name=w, marker_color=CAT[j % 8])
    f.add_hline(y=2, line=dict(color="#8a7a5c", dash="dot"))
    f.add_hline(y=-2, line=dict(color="#8a7a5c", dash="dot"))
    f.update_layout(barmode="group")
    f.update_yaxes(title_text="Std. deviations")
    return pl.finish(f, 380, True)


page("conditional", "Conditional forecasts", "tune", "Fix the path of some series and forecast the others: exact, soft, by shock", "A vector autoregression forecasts all series given that some of them follow a path that you write, such as an interest rate.", "Doan, Litterman and Sims (1984); Waggoner and Zha (1999); Leeper and Zha (2003); Antolín-Díaz, Petrella and Rubio-Ramírez (2021)", "R: BVAR, bvarsv; MATLAB: BEAR toolbox; Stata: forecast adjust", "macro", _o2, _c2, "Forecast under the conditions", also=ALL)


# ==================================================================== judgment
def _o3(o, x):
    vs = list(x.vars)
    own = getattr(x, "example", None) == "planner"
    a = data_opts(o, x, "planner", 0, False, 6, "demand")
    r = [v for v in vs if v != a["y"]]
    c = st.columns(4)
    no = {"": "None"}
    a["ex"] = o.sel(c[0], "ex", "Forecasts of the expert, in the file", no | {v: v for v in r}, "One column: the forecast made for each period.", index=1 + r.index("planner_forecast") if own else 0)
    a["sy"] = o.sel(c[1], "sy", "Forecasts of the program, in the file", no | {v: v for v in r}, "The forecast before the expert changed it.", index=1 + r.index("program_forecast") if own else 0)
    a["m"] = o.sel(c[2], "m", "Statistical forecast", picks(a["s"], "ets"))
    a["w"] = o.num(c[3], "w", "Weight of your adjustment", 1., 0., 1., "1: as you wrote it. 0.5: half of it.", .05)
    a["X"] = []
    b = Box(x, a)
    r_ = kd.do(a["m"], b.y, b.H, b.s)
    a["f0"] = r_.mean
    g = grid(o, "adj", "Your changes of the forecast", pd.DataFrame({"Period": b.xl, "Statistical forecast": np.round(r_.mean, 3), "Change": np.zeros(b.H), "Unit": ["units"] * b.H, "Reason": [""] * b.H}), f"{a['y']}{a['H']}{a['m']}", help="Write the change and why you make it. Written reasons make it possible to judge the changes later.", cfg={"Period": st.column_config.TextColumn(disabled=True), "Statistical forecast": st.column_config.NumberColumn(disabled=True), "Unit": st.column_config.SelectboxColumn(options=["units", "%"], required=True)})
    a["adj"] = g["Change"].fillna(0).to_numpy(float)
    a["adj"] = np.where(g["Unit"] == "%", a["f0"] * a["adj"] / 100, a["adj"])
    a["why"] = [str(v or "") for v in g["Reason"]]
    a["k"] = 12
    a["level"] = o._r("level", "Interval level, %", st.select_slider("Interval level, %", LV, 80, key=o.k("lv")))
    a["thr"], a["step"], a["seed"] = None, 1, 1
    return a


def _bias(A, F, name):
    """Theil's parts of the error and the line outcome = a + b forecast."""
    e = A - F
    ms = np.mean(e ** 2)
    X = np.column_stack([np.ones(len(F)), F])
    B = np.linalg.lstsq(X, A, rcond=None)[0]
    r = np.corrcoef(A, F)[0, 1]
    return {"Forecast": name, "Mean error": e.mean(), "Root mean squared error": np.sqrt(ms), "Mean absolute error": np.abs(e).mean(), "From bias, %": 100 * e.mean() ** 2 / ms, "From the slope, %": 100 * (F.std() - r * A.std()) ** 2 / ms, "Unsystematic, %": 100 * (1 - r ** 2) * A.var() / ms, "Constant": B[0], "Slope": B[1]}


def _c3(out, x, a, cb):
    b = Box(x, a)
    y, H, s, n = b.y, b.H, b.s, len(b.y)
    E = fc.origins(n, H, a["k"], 1, max(3 * s, 20))
    tr = kd.roll(a["m"], y, H, s, E, cb=lambda v: cb(.6 * v))
    f0 = a["f0"]
    f1 = f0 + a["w"] * a["adj"]
    Q = np.maximum.accumulate(fc.conformal(f1, tr.E), 1)
    out.head()
    out.cards({"Statistical forecast, end": f0[-1], "After your changes, end": f1[-1], "Periods changed": int((a["adj"] != 0).sum()), "Change of the sum": f"{100 * (f1.sum() / f0.sum() - 1):+.1f}%" if f0.sum() else "–"})
    forecast(out, b, Fc(f1, label=""), Q, "The intervals come from the errors of the statistical forecast; your changes shift them.", "Adjusted forecast", a, tr)
    if (a["adj"] != 0).any():
        out.fig(lambda: fan2(b, {"Statistical": f0, "Adjusted": f1}, b.name), "Before and after your changes")
        z = np.abs(a["w"] * a["adj"]) / fc.scales(tr.E)
        out.table(pd.DataFrame({"Period": b.xl, "Statistical": f0, "Change": a["w"] * a["adj"], "Adjusted": f1, "Change over the usual error": z, "Reason": a["why"]}), "Record of the changes", "A change much smaller than the usual error cannot be told from chance, and in practice small changes often do harm (Fildes, Goodwin, Lawrence and Nikolopoulos 2009).", digits=3)
    else:
        out.note("No change was written in the table, so the statistical forecast is shown as it is.", "info")
    cols = [c for c in (a["sy"], a["ex"]) if c]
    if not a["ex"]:
        out.note("Choose a column with past forecasts of an expert to test whether judgment helped so far.", "info")
        return before(out, b)
    d = x.df[[a["y"]] + list(dict.fromkeys(cols))].to_numpy(float)
    d = d[:, [0] + [1 + list(dict.fromkeys(cols)).index(c) for c in cols]]
    t = x.df["_t"].to_numpy()
    lag = np.r_[np.full(max(s, 1), np.nan), d[:-max(s, 1), 0]]
    ok = np.isfinite(d).all(1) & np.isfinite(lag)
    if ok.sum() < 15:
        raise ModelError("At least 15 periods with the outcome and all forecasts are needed.")
    A, X_ = d[ok, 0], d[ok, -1]
    S = d[ok, 1] if a["sy"] else None
    tl, tm = [x.tlab(v) for v in t[ok]], x.time(t[ok])
    m = len(A)
    e1 = S if S is not None else lag[ok]
    en = a["sy"] or "Naive"
    F = {"Seasonal naive" if s > 1 else "Naive": lag[ok]} | ({a["sy"]: S} if S is not None else {}) | {a["ex"]: X_, "Half program, half expert" if S is not None else "Half naive, half expert": (e1 + X_) / 2}
    # corrections known at each date
    W = 12
    cor, opt = np.full(m, np.nan), np.full(m, np.nan)
    for i in range(W, m):
        Z = np.column_stack([np.ones(i), X_[:i]])
        cor[i] = np.array([1, X_[i]]) @ np.linalg.lstsq(Z, A[:i], rcond=None)[0]
        u, w = A[:i] - e1[:i], A[:i] - X_[:i]
        k = np.clip((u @ u - u @ w) / max(((u - w) ** 2).sum(), 1e-300), 0, 1)
        opt[i] = (1 - k) * e1[i] + k * X_[i]
    F["Expert, corrected for past bias (Theil)"] = np.where(np.isfinite(cor), cor, X_)
    F["Best weights so far"] = np.where(np.isfinite(opt), opt, (e1 + X_) / 2)
    out.tab("Has judgment helped?")
    R = pd.DataFrame([_bias(A, f, k) for k, f in F.items()])
    base = R["Root mean squared error"].iloc[0]
    q = R.sort_values("Root mean squared error")
    out.table(q[["Forecast", "Mean error", "Root mean squared error", "Mean absolute error"]].assign(**{"Gain over the naive, %": 100 * (1 - q["Root mean squared error"] / base)}), f"Errors in {m} periods", "Corrected forecasts use only what was known before each period; the first 12 periods are uncorrected.", digits=3)
    st_ = [list(F)[0]] + ([a["sy"]] if S is not None else []) + [a["ex"]]
    rm = {k: float(np.sqrt(np.mean((A - F[k]) ** 2))) for k in F}
    ad = [{"Step": f"{u} → {v}", "Error before": rm[u], "Error after": rm[v], "Value added, %": 100 * (1 - rm[v] / rm[u])} for u, v in zip(st_, st_[1:])]
    out.table(pd.DataFrame(ad), "Forecast value added", "Each step of the process should lower the error (Gilliland 2010). A negative number means that the step does harm.", digits=2)
    (out.good if rm[a["ex"]] < rm[st_[-2]] else out.bad)(f"The expert {'lowered' if rm[a['ex']] < rm[st_[-2]] else 'raised'} the error by {abs(ad[-1]['Value added, %']):.1f}% against {st_[-2]}.")
    out.fig(lambda: cp.groups(tm, {"What happened": A} | {k: F[k] for k in st_[1:]}, b.name, "", shade=None, markers=False, colors={"What happened": "#3b2f1e"}), "Forecasts and outcomes")
    out.fig(lambda: cp.groups(tm, {k: np.cumsum((A - F[st_[0]]) ** 2 - (A - F[k]) ** 2) for k in F if k != st_[0]}, "Sum of the gains in squared error", "", shade=None, markers=False), "Gain over the naive forecast through time", "Rising: better than the naive forecast in that period.")
    out.tests([T(f"{a['ex']}, against {k}", "Equal accuracy", *(lambda r: (r[0], "t", r[1]))(sc.dm((A - X_) ** 2, (A - F[k]) ** 2, 1)), "The expert is better" if rm[a["ex"]] < rm[k] else "The expert is worse", "No clear difference") for k in F if k != a["ex"]], "Diebold and Mariano tests")
    out.tab("Bias of the expert")
    out.table(R[["Forecast", "Mean error", "From bias, %", "From the slope, %", "Unsystematic, %", "Constant", "Slope"]], "Where do the errors come from?", "Theil's parts: a good forecaster has only unsystematic errors, constant 0 and slope 1.", digits=3)
    import statsmodels.api as sm
    tt = []
    for k in st_[1:]:
        e = A - F[k]
        q_ = sm.OLS(e, np.ones(m)).fit(cov_type="HAC", cov_kwds={"maxlags": 3})
        tt.append(T(f"Bias of {k}", "Mean error is zero", float(q_.tvalues[0]), "Normal, HAC", float(q_.pvalues[0]), "Forecasts too " + ("low" if e.mean() > 0 else "high"), "No bias shown"))
        z = sm.OLS(A, sm.add_constant(F[k])).fit(cov_type="HAC", cov_kwds={"maxlags": 3}).wald_test((np.eye(2), np.array([0, 1])), scalar=True, use_f=False)
        tt.append(T(f"Mincer and Zarnowitz: {k}", "Constant 0 and slope 1", float(z.statistic), "χ²(2)", float(z.pvalue), "Can be corrected", "No fault found"))
        z = sm.OLS(e[1:], sm.add_constant(e[:-1])).fit(cov_type="HAC", cov_kwds={"maxlags": 3})
        tt.append(T(f"Memory in the errors of {k}", "Errors do not follow each other", float(z.tvalues[1]), "Normal, HAC", float(z.pvalues[1]), "The last error is not used", "No memory shown"))
    enc = sm.OLS(A - e1, np.column_stack([X_ - e1, np.ones(m)])).fit(cov_type="HAC", cov_kwds={"maxlags": 3})
    tt.append(T(f"Does the expert know more than {en}?", "Weight of the expert is zero", float(enc.tvalues[0]), "Normal, HAC", float(enc.pvalues[0]), f"Yes: weight {enc.params[0]:.2f}", "Not shown"))
    tt.append(T(f"Does {en} still know more than the expert?", "Weight of the expert is one", float((enc.params[0] - 1) / enc.bse[0]), "Normal, HAC", float(2 * stats.norm.sf(abs((enc.params[0] - 1) / enc.bse[0]))), "Combine the two", "Not shown"))
    out.tests(tt, "Tests")
    out.fig(lambda: cp.scatter(X_, A, a["ex"], b.name, fit=True), "Forecast and outcome", "On the diagonal the forecast is right.")
    if S is not None:
        out.tab("When does it help?")
        J = X_ - S
        i = np.abs(J) > 1e-9
        g = np.abs(A - S) - np.abs(A - X_)
        rw = []
        cut = np.quantile(np.abs(J[i]), [1 / 3, 2 / 3]) if i.sum() > 8 else [0, 0]
        for lb, u in (("No change", ~i), ("Upwards", i & (J > 0)), ("Downwards", i & (J < 0)), ("Small changes", i & (np.abs(J) <= cut[0])), ("Middle changes", i & (np.abs(J) > cut[0]) & (np.abs(J) <= cut[1])), ("Large changes", i & (np.abs(J) > cut[1]))):
            if u.sum():
                rw.append({"Changes by the expert": lb, "Periods": int(u.sum()), "Error lowered in, %": 100 * (g[u] > 0).mean() if lb != "No change" else np.nan, "Mean gain in absolute error": g[u].mean(), "Right direction, %": 100 * (np.sign(J[u]) == np.sign(A[u] - S[u])).mean() if lb != "No change" else np.nan, "Went too far, %": 100 * ((np.sign(J[u]) == np.sign(A[u] - S[u])) & (np.abs(J[u]) > np.abs(A[u] - S[u]))).mean() if lb != "No change" else np.nan})
        out.table(pd.DataFrame(rw), "Which changes help?", digits=2)
        out.fig(lambda: cp.scatter(J[i], (A - S)[i], "Change by the expert", "Change that was needed", fit=True, zero=True), "Change made and change needed", "On the diagonal the expert changed the forecast by just what was needed.")
        if i.sum() > 8:
            w = sm.OLS((A - S)[i], sm.add_constant(J[i])).fit()
            out.note(f"On average {100 * w.params[1]:.0f}% of a change was justified. Use this share as the weight of your adjustment above.", "info")
            bt = stats.binomtest(int((g[i] > 0).sum()), int(i.sum()))
            out.tests([T("Sign test", "Changes help as often as they harm", (g[i] > 0).mean(), "Binomial", bt.pvalue, "Not by chance", "Not shown"), T("Optimism", "As many changes up as down", (J[i] > 0).mean(), "Binomial", stats.binomtest(int((J[i] > 0).sum()), int(i.sum())).pvalue, "One direction is preferred", "Not shown")], "Tests of the changes")
    before(out, b)


page("judgment", "Judgment and forecast value added", "psychology", "Adjust a forecast by hand, test an expert's past forecasts, correct their bias", "Knowledge that is not in the data can be added to a forecast. The page keeps a record and shows whether judgment helped in the past.", "Fildes, Goodwin, Lawrence and Nikolopoulos (2009); Blattberg and Hoch (1990); Theil (1966); Mincer and Zarnowitz (1969); Gilliland (2010)", "SAS and Forecast Pro (value added)", "planner", _o3, _c3, "Judge the forecast", also=ALL)


# ==================================================================== backcast
BW = {"rev": "The series turned around in time", "reg": "Regression on longer series", "regar": "Regression on longer series, with autoregressive errors", "gro": "Growth rates of a longer series (splice)", "ratio": "Level of a longer series times the ratio in the overlap"}


def _o4(o, x):
    vs = list(x.vars)
    a = data_opts(o, x, "splice", 1, False, None, "new_index", ["old_index", "industry"], "Longer series that are related")
    c = st.columns(4)
    y = x.df[a["y"]]
    first = int(np.argmax(y.notna().to_numpy())) if y.notna().any() else 0
    a["P"] = o.int(c[0], "P", "Periods to add before the first value", first or a["H"], 1, 2000)
    a["m"] = o.sel(c[1], "m", "Method for the turned series", picks(a["s"], "ar"))
    a["k"] = o.int(c[2], "k", "Test dates", 16, 4, 200, "First values are hidden and estimated from the later ones.")
    a["fin"] = o.sel(c[3], "fin", "Final method", {"auto": "The one that did best"} | BW)
    a["level"] = o._r("level", "Interval level, %", st.select_slider("Interval level, %", LV, 90, key=o.k("lv")))
    a["seed"] = 1
    return a


def _back(w, y, X, Z, m, s, nx):
    """y: known part (first value is the earliest), X: longer series in the same periods, Z: longer series in the P periods before. Returns the P earlier values."""
    P = len(Z) if Z is not None else nx
    if w == "rev":
        return kd.do(m, y[::-1], P, s).mean[::-1]
    ok = np.isfinite(X).all(1)
    if ok.sum() < X.shape[1] * 2 + 6 or not np.isfinite(Z).all():
        raise ModelError("The longer series has gaps.")
    if w in ("reg", "regar"):
        n = len(y)
        D = lambda V, t: np.column_stack([np.ones(len(V)), V] + ([(t % s == j) for j in range(1, s)] if s > 1 and n > 4 * s else []))
        t = np.arange(P, P + n)
        G, G0 = D(X, t)[ok], D(Z, np.arange(P))
        B = np.linalg.lstsq(G, y[ok], rcond=None)[0]
        e = np.full(n, np.nan)
        e[ok] = y[ok] - G @ B
        f = G0 @ B
        if w == "regar":
            r = 0.
            for _ in range(8):                                                 # Cochrane and Orcutt
                q = np.isfinite(e[1:]) & np.isfinite(e[:-1])
                r = float(np.clip((e[1:][q] @ e[:-1][q]) / max(e[:-1][q] @ e[:-1][q], 1e-300), 0, .995))
                Ga = np.full((n, G.shape[1]), np.nan)
                Ga[ok] = G
                Y_, X_ = y[1:] - r * y[:-1], Ga[1:] - r * Ga[:-1]
                i = np.isfinite(X_).all(1)
                B = np.linalg.lstsq(X_[i], Y_[i], rcond=None)[0]
                e[ok] = y[ok] - G @ B
            f = G0 @ B + (e[np.flatnonzero(ok)[0]] * r ** np.arange(P, 0, -1.) if ok[0] else 0)
        return f
    x, z = X[:, 0], Z[:, 0]
    if (x[ok] <= 0).any() or (z <= 0).any() or (y <= 0).any():                 # differences where growth rates have no meaning
        return y[0] + (z - x[0]) if w == "gro" else z - np.nanmean(x[:4 * s]) + np.nanmean(y[:4 * s])
    if w == "gro":
        k = s if s > 1 and len(y) > 2 * s else 1
        full = np.r_[z, x]
        v = np.r_[np.full(P, np.nan), y]
        for i in range(P - 1, -1, -1):
            v[i] = v[i + k] * full[i] / full[i + k]
        return v[:P]
    i = np.flatnonzero(ok)[:max(8, 3 * s)]
    return z * np.mean(y[i]) / np.mean(x[i])


def _c4(out, x, a, cb):
    d = x.df[["_t", a["y"]] + a["X"]].reset_index(drop=True)
    y0 = d[a["y"]].to_numpy(float)
    k = np.flatnonzero(np.isfinite(y0))
    if len(k) < 20:
        raise ModelError("The series needs at least 20 values.")
    i0, i1 = k[0], k[-1] + 1
    y = pd.Series(y0[i0:i1]).interpolate().to_numpy()
    P, s, N = a["P"], a["s"], a["X"]
    X = d[N].to_numpy(float) if N else None
    if X is not None:
        good = []
        for j in range(X.shape[1]):
            if P <= i0 and np.isfinite(X[i0 - P:i0, j]).all():
                good.append(j)
        bad = [N[j] for j in range(len(N)) if j not in good]
        if bad:
            out.note("Not used, because they do not cover the periods to be added: " + ", ".join(bad) + ".", "info")
        N, X = [N[j] for j in good], X[:, good] if good else None
    ws = ["rev"] + (list(BW)[1:] if X is not None else [])
    n = len(y)
    first = d["_t"].iloc[i0]
    tt_ = first - np.arange(P, 0, -1)
    t1 = d["_t"].to_numpy()[i0:i1]
    lb, tb = [x.tlab(v) for v in tt_], x.time(tt_)
    ov = X[i0:i1] if X is not None else None
    Z = X[i0 - P:i0] if X is not None else None
    now = {}
    for w in ws:
        now[w] = _back(w, y, ov, Z, a["m"], s, P)
    # test: hide the first values
    mx = n - max(20, 3 * s, 3 * len(N) + 8)
    if ov is not None:                                                         # hidden values need the longer series, and an overlap after them
        g_ = np.isfinite(ov).all(1)
        mx = min(mx, (len(g_) if g_.all() else int(np.argmin(g_))) - max(15, 3 * s, 3 * len(N) + 8))
    h = min(P, max(1, mx - a["k"] + 1), max(1, n // 3))
    st_ = np.unique(np.linspace(h, mx, min(a["k"], mx - h + 1)).astype(int)) if mx >= h else np.array([], int)
    R, A = {w: [] for w in ws}, []
    for j, c in enumerate(st_):
        A.append(y[c - h:c])
        for w in ws:
            try:
                R[w].append(_back(w, y[c:], ov[c:] if ov is not None else None, ov[c - h:c] if ov is not None else None, a["m"], s, h))
            except (ModelError, np.linalg.LinAlgError, ValueError):
                R[w].append(np.full(h, np.nan))
        cb((j + 1) / len(st_))
    A = np.array(A)
    R = {w: np.array(v) for w, v in R.items()}
    R = {w: v for w, v in R.items() if len(v) and np.isfinite(v).all()}
    rm = {w: float(np.sqrt(np.mean((A - v) ** 2))) for w, v in R.items()}
    fin = a["fin"] if a["fin"] in ws else min(rm, key=rm.get) if rm else ws[-1]
    f = now[fin]
    if fin in R:                                                                # distance from the first known value: 1 is the nearest
        E = (A - R[fin])[:, ::-1]
        if h < P:
            E = np.hstack([E, np.repeat(E[:, -1:], P - h, 1)]) * np.r_[np.ones(h), np.sqrt(np.arange(h + 1, P + 1) / h) if fin == "rev" else np.ones(P - h)]
        q = np.maximum.accumulate(fc.conformal(f[::-1], E), 1)[::-1]
        lo, hi = fc.interval(q, a["level"])
    else:
        lo, hi = np.full(P, np.nan), np.full(P, np.nan)
    out.head()
    out.cards({"Periods added": P, "From": lb[0], "To": lb[-1], "Method": BW[fin], "Test error (RMSE)": rm.get(fin, np.nan), "Error, % of the mean": f"{100 * rm[fin] / abs(y.mean()):.1f}%" if fin in rm and y.mean() else "–"})
    out.good(f"{a['y']} is carried back from {x.tlab(first)} to {lb[0]}. The first estimate is {cell(f[0], 3)}.")
    out.tab("The longer series")
    ax = np.concatenate([np.asarray(tb), np.asarray(x.time(t1))])
    fl = lambda v: np.r_[v, y[0], np.full(n - 1, np.nan)]
    out.fig(lambda: cp.groups(ax, {"Data": np.r_[np.full(P, np.nan), y], "Backcast": fl(f)}, a["y"], "", shade=None, markers=False, colors={"Data": "#3b2f1e", "Backcast": CAT[0]}, bands={"Backcast": (fl(lo), fl(hi))} if np.isfinite(lo).all() else None), "The series and its estimated past", f"Band: {a['level']}%, from the errors when first values are hidden.")
    out.table(pd.DataFrame({"Period": lb, "Estimate": f, f"{a['level']}% low": lo, f"{a['level']}% high": hi} | {BW[w]: v for w, v in now.items() if w != fin}), "Estimated values", digits=3)
    out.table(pd.DataFrame({"Period": lb + [x.tlab(v) for v in t1], a["y"]: np.r_[f, y], "Source": ["estimated"] * P + ["data"] * n}), "The joined series, ready to save", digits=4)
    out.fig(lambda: cp.groups(ax, {"Data": np.r_[np.full(P, np.nan), y]} | {BW[w]: fl(v) for w, v in now.items()}, a["y"], "", shade=None, markers=False, colors={"Data": "#3b2f1e"}), "All methods")
    out.tab("How good are they?")
    if rm:
        r0 = {w: rm[w] for w in sorted(rm, key=rm.get)}
        nv = np.sqrt(np.mean((A - y[st_][:, None]) ** 2))
        out.table(pd.DataFrame([{"Method": BW[w], "RMSE": v, "MAE": np.abs(A - R[w]).mean(), "Mean error": (A - R[w]).mean(), "Against holding the first value, %": 100 * (1 - v / nv)} for w, v in r0.items()]), f"{len(st_)} tests: {h} known values are hidden and estimated from later ones", digits=3)
        if h > 1:
            out.fig(lambda: fp.horizons([np.sqrt(np.mean((A - R[w])[:, ::-1] ** 2, 0)) for w in r0], [BW[w] for w in r0]), "Errors by distance", "1: the period just before the first known value.")
        best = next(iter(r0))
        out.tests([T(f"{BW[best]}, against {BW[w]}", "Equal accuracy", *(lambda r: (r[0], "t", r[1]))(sc.dm(np.mean((A - R[best]) ** 2, 1), np.mean((A - R[w]) ** 2, 1), h)), f"{BW[best]} is better", "No clear difference") for w in r0 if w != best and len(st_) >= 6], "Diebold and Mariano tests")
        i = [0, len(st_) // 2, len(st_) - 1]
        out.fig(lambda: cp.groups(x.time(t1), {"Data": y} | {f"Hidden before {x.tlab(t1[st_[j]])}": np.r_[np.full(st_[j] - h, np.nan), R[fin][j], np.full(n - st_[j], np.nan)] for j in sorted(set(i))}, a["y"], "", shade=None, markers=False, colors={"Data": "#9b8d74"}), "Some of the tests: " + BW[fin])
    else:
        out.note("The series is too short to hide values and test the methods.", "info")
    if X is not None:
        out.tab("Is the link stable?")
        i = np.isfinite(ov).all(1)
        rows = []
        import statsmodels.api as sm
        for j, w in enumerate(N):
            u, v = ov[i, j], y[i]
            du, dv = np.diff(u), np.diff(v)
            rows.append({"Longer series": w, "Common periods": int(i.sum()), "Correlation, levels": np.corrcoef(u, v)[0, 1], "Correlation, changes": np.corrcoef(du, dv)[0, 1], "Mean ratio": np.mean(v / u) if (u != 0).all() else np.nan, "Std. deviation of the ratio": np.std(v / u) if (u != 0).all() else np.nan})
        out.table(pd.DataFrame(rows), "The overlap", digits=3)
        from statsmodels.tsa.stattools import coint
        G = sm.add_constant(ov[i])
        yy = y[i]
        r = sm.OLS(yy, G).fit()
        c = len(yy) // 2
        r1, r2 = sm.OLS(yy[:c], G[:c]).fit(), sm.OLS(yy[c:], G[c:]).fit()
        kk = G.shape[1]
        ch = (r.ssr - r1.ssr - r2.ssr) / kk / ((r1.ssr + r2.ssr) / (len(yy) - 2 * kk))
        ct = coint(yy, ov[i], autolag="aic")
        out.tests([T("Engle and Granger", "The series drift apart", ct[0], "MacKinnon", ct[1], "They move together in the long run", "No lasting link shown"), T("Chow, middle of the overlap", "The same link in both halves", ch, f"F({kk}, {len(yy) - 2 * kk})", stats.f.sf(ch, kk, len(yy) - 2 * kk), "The link changed", "No change shown")], "Tests of the link", "A backcast assumes that the link of the overlap also held before. Errors with memory make the Chow test reject too often.")
        for j, w in enumerate(N):
            out.fig(lambda j=j: cp.scatter(ov[i, j], yy, N[j], a["y"]), f"{a['y']} and {w} in the overlap")
        out.fig(lambda: cp.groups(ax, {a["y"]: np.r_[np.full(P, np.nan), _z(y, y)]} | {w: _z(np.r_[Z[:, j], ov[:, j]], ov[:, j]) for j, w in enumerate(N)}, "Standard deviations", "", shade=None, markers=False), "All series on one scale")
    pa = np.std(np.diff(f)), np.std(np.diff(y))
    out.note(f"Period-to-period changes have a standard deviation of {pa[0]:.3g} in the estimated part and {pa[1]:.3g} in the data. Estimated values are smoother than real ones; do not use them to study volatility.", "info")
    a = a | {"X": []}
    before(out, Box(x, a))


def _z(v, r):
    return (v - np.nanmean(r)) / np.nanstd(r)


page("backcast", "Backcasting: a series before its first value", "history", "Turned series, regression on longer series, splicing; tested on hidden values", "Estimates values before a series begins, from its own later values and from related series that start earlier, and joins an old and a new index.", "Box and Jenkins (1970); Chow and Lin (1971); de la Fuente (2014); Cochrane and Orcutt (1949)", "R: forecast on a reversed series, tempdisagg; Stata: splice", "splice", _o4, _c4, "Estimate the past", also=ALL)
