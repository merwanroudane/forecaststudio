"""Automatic search over the algorithms; tail risk; foundation models run elsewhere; guide to the foundation models.

Developed by Dr Merwan Roudane (merwanroudane920@gmail.com, https://github.com/merwanroudane).
"""
import time
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from scipy import optimize, stats
from engine import fc, fceval as fe, found, garch as gh, gtest, race, risk as K, score as sc
from engine.base import ModelError
from engine.fc import METHODS, TAUS, Data, Fc
from ui import cp, fp, plots as pl
from ui.colors import CAT
from ui.report import cell
from .foresight import GREY
from .foresight2 import lb
from .frame import FAMN, SEA, TRN, XH, Box, before, data_opts, forecast
from .page import EX, T, page


# ==================================================================== automatic search
def draw(m, g):
    """One random set of options near the ready ones."""
    o = {}
    for v in m.opts:
        d = v.value("quick")
        if v.n in ("tune", "down", "dtype", "model", "seed") or v.kind in ("text", "multi"):
            o[v.n] = d
        elif v.kind == "sel":
            o[v.n] = list(v.a)[g.integers(len(v.a))] if g.random() < .5 else d
        elif v.kind == "tog":
            o[v.n] = bool(g.random() < .5) if g.random() < .4 else d
        elif not d:
            o[v.n] = d
        else:
            z = float(d) * np.exp(g.uniform(-1, 1) * np.log(3))
            lo, hi = v.a if v.a is not None else -np.inf, v.b if v.b is not None else np.inf
            z = float(np.clip(z, lo, hi))
            o[v.n] = int(round(z)) if v.kind == "int" else z
    return o


WHO = {"ml": "Machine learning", "dl": "Deep learning", "fuz": "Fuzzy and neuro-fuzzy", "hyb": "Hybrids with econometrics"}


def _o1(o, x):
    a = data_opts(o, x, "sales", 1, False, None, "sales", ["promotion", "price"], "Predictors, for the algorithms that use them")
    c = st.columns([3, 1, 1])
    a["fam"] = o.multi(c[0], "fam", "Search among", list(WHO), ["ml", "dl"], names=WHO)
    a["bud"] = 60 * o.num(c[1], "bud", "Time limit, minutes", 2., .5, 240., None, .5)
    a["goal"] = o.sel(c[2], "goal", "Criterion", {"rmse": "Squared error", "mae": "Absolute error"})
    if not a["fam"]:
        st.warning("Choose at least one family.")
        st.stop()
    with st.expander("More options", icon=":material/tune:"):
        c = st.columns(4)
        a["kv"] = o.int(c[0], "kv", "Dates for the choice", 6, 3, 100)
        a["k"] = o.int(c[1], "k", "Untouched dates for the test", 8, 3, 100)
        a["step"] = o.int(c[2], "step", "Periods between dates", 1, 1, 60)
        a["top"] = o.int(c[3], "top", "Algorithms that reach the fine search", 4, 1, 20)
        c = st.columns(4)
        a["trans"] = o.sel(c[0], "trans", "Transformation", TRN)
        a["seas"] = o.sel(c[1], "seas", "Season, for algorithms without one", SEA, index=0)
        a["xhow"] = o.sel(c[2], "xhow", "Predictors in the future", XH, off=not a["X"])
        a["level"] = o.sel(c[3], "level", "Interval level, %", [80, 90, 95, 99], index=2)
        a["seed"] = o.int(st.columns(4)[0], "seed", "Random seed", 1, 0, 2 ** 31 - 1)
        a["thr"] = None
    st.caption("First every algorithm is tried with its ready options. The best ones are then tuned with random options. The winner is measured on dates that took no part in the choice.")
    return a


def _c1(out, x, a, cb):
    b = Box(x, a)
    y, H, n = b.y, b.H, len(b.y)
    mn = max(12, 2 * b.s if n > 5 * b.s else 12)
    Et = fc.origins(n, H, a["k"], a["step"], mn + 4)
    Ev = fc.origins(int(Et[0]), H, a["kv"], a["step"], mn)
    L = race.sets(y, b.s, bool(a["X"]), 2)
    ks = sorted((k for k in L if METHODS[k].fam in a["fam"]), key=lambda k: (METHODS[k].slow, a["fam"].index(METHODS[k].fam)))
    if a["fam"] != ["ml"] and "ml" in a["fam"]:                                # families take turns, so that the time does not end before the last one
        G = [[k for k in ks if METHODS[k].fam == f] for f in a["fam"]]
        ks = [g[i] for i in range(max(map(len, G))) for g in G if i < len(g)]
    if not ks:
        raise ModelError("No algorithm of these families fits this series.")
    d = Data(b.s, b.X, b.given, b.xn, b.t, b.t[-1] + np.arange(1, H + 1), a["seed"], None, None, False, x.freq)
    lose = (lambda e: float(np.sqrt(np.nanmean(e ** 2)))) if a["goal"] == "rmse" else (lambda e: float(np.nanmean(np.abs(e))))
    t0, g = time.time(), np.random.default_rng(a["seed"])

    def dat(m):
        return Data(b.s, d.X if m.x else None, d.Xf if m.x else None, d.xn if m.x else [], d.t, d.tf, d.seed, None, None, False, d.freq)

    def run(k, o, at):
        m = METHODS[k]
        plain = m.fam == "hyb" and m.key in ("hygarch", "hyhar") or "raw" in m.tags
        A, B = ("none", "none") if plain else (a["trans"], "none" if m.can["season"] else a["seas"])
        tr = fc.backtest(m, y, H, dat(m), o, A, B, at=at, xhow=a["xhow"], refit=True)
        if len(tr.ends) < len(at):
            raise ModelError("not every date")
        return tr
    rows, S1, left = [], {}, {}

    def one(k, o, stage):
        t1 = time.time()
        try:
            tr = run(k, o, Ev)
            v = lose(tr.E)
        except (ModelError, np.linalg.LinAlgError, ValueError, IndexError, FloatingPointError, ZeroDivisionError, OverflowError, TypeError, KeyError, AttributeError, RuntimeError) as e:
            left.setdefault(k, str(e)[:120] or type(e).__name__)
            return None
        rows.append((k, o, v, time.time() - t1, stage, tr))
        return v
    for j, k in enumerate(ks):
        u = time.time() - t0
        if u > .5 * a["bud"]:
            left[k] = "No time left"
            continue
        S1[k] = one(k, METHODS[k].defaults("quick"), "First round")
        cb(.5 * max((j + 1) / len(ks), min(u / a["bud"] / .5, 1)))
    ok = sorted((k for k in S1 if S1[k] is not None), key=S1.get)
    if not ok:
        raise ModelError("No algorithm could be tested. Give more time or fewer dates.")
    top, i = ok[:a["top"]], 0
    while time.time() - t0 < .85 * a["bud"] and i < 400:
        k = top[i % len(top)]
        if METHODS[k].opts:
            one(k, draw(METHODS[k], g), "Fine search")
        i += 1
        cb(min(.9, .5 + .4 * (time.time() - t0 - .5 * a["bud"]) / (.35 * a["bud"])))
    rows.sort(key=lambda r: r[2])
    best = {}
    for r in rows:
        best.setdefault(r[0], r)
    fin = list(best.values())[:max(3, min(a["top"], 6))]
    A = fin[0][5].A
    # weights of the stack: not negative, sum one, from the dates of the choice
    F = np.array([r[5].F for r in fin])
    ok_ = np.isfinite(A)
    P = F[:, ok_]
    q = len(P)
    f = lambda w: ((A[ok_] - w @ P) ** 2).sum() / max((A[ok_] ** 2).sum(), 1e-300)
    w = optimize.minimize(f, np.full(q, 1 / q), bounds=[(0, 1)] * q, constraints=[dict(type="eq", fun=lambda w: w.sum() - 1)], method="SLSQP").x if q > 1 else np.ones(1)
    w = np.clip(w, 0, 1)
    w = .5 * w / w.sum() + .5 / q                                              # half way to equal weights: few dates
    R, C = {}, {}
    for r in fin:
        try:
            R[r[0]] = run(r[0], r[1], Et)
        except (ModelError, np.linalg.LinAlgError, ValueError, IndexError, FloatingPointError, RuntimeError) as e:
            left[r[0]] = "Failed on the test dates"
    keep = [r for r in fin if r[0] in R]
    if not keep:
        raise ModelError("The chosen algorithms failed on the test dates. Give a longer series or a shorter horizon.")
    w = np.array([v for r, v in zip(fin, w) if r[0] in R])
    w /= w.sum()
    At, last = R[keep[0][0]].A, R[keep[0][0]].last
    Ft = np.array([R[r[0]].F for r in keep])
    N = {r[0]: METHODS[r[0]].name for r in keep}
    if len(keep) > 1:
        C["Mean of the finalists"] = Ft.mean(0)
        C["Stack: learned weights"] = np.einsum("k,koh->oh", w, Ft)
    for k in ("naive", "snaive", "theta", "ets"):
        if k in L or k == "naive":
            try:
                C[METHODS[k].name + " (simple)"] = fc.backtest(METHODS[k], y, H, Data(b.s), METHODS[k].defaults("quick"), "none", "none", at=Et).F
            except ModelError:
                pass
    cb(.95)
    res = [(N[r[0]], R[r[0]].F, r[2]) for r in keep] + [(k, v, np.nan) for k, v in C.items()]
    tst = np.array([lose(At - v) for _, v, _ in res])
    sa, sb = sc.basis(y, b.s, Et)
    win = keep[0]
    m = METHODS[win[0]]
    # the final forecast: winner of the choice, or the stack
    st_ = len(keep) > 1
    Z = []
    for r in keep:
        mm = METHODS[r[0]]
        try:
            Z.append(fc.once(mm, y, H, Data(b.s, d.X if mm.x else None, fc.future(d.X, d.xn, H, a["xhow"], b.s, d.Xf) if mm.x and d.X is not None else None, d.xn if mm.x else [], d.t, d.tf, d.seed, None, None, False, d.freq), r[1], a["trans"], "none" if mm.can["season"] else a["seas"]).mean)
        except ModelError:
            Z.append(np.full(H, np.nan))
    Z = np.array(Z)
    g_ = np.isfinite(Z).all(1)
    if not g_.any():
        raise ModelError("The final models could not be estimated on the whole sample.")
    fm = (w[g_] / w[g_].sum()) @ Z[g_]
    tr = fc.Track(Et, C["Stack: learned weights"] if st_ else Ft[0], At, None, last)
    nm = "Stack of the finalists" if st_ else m.name
    r_ = Fc(fm, label="")
    Q = np.maximum.accumulate(fc.conformal(fm, tr.E), 1)
    out.head()
    s0 = min((v for (k, _, _), v in zip(res, tst) if k.endswith("(simple)")), default=np.nan)
    j = len(keep) + 1 if st_ else 0
    out.cards({"Algorithms tried": len(S1), "Sets of options tried": len(rows), "Winner of the choice": m.name, "Error of the final forecast, test": tst[j], "Best simple method, test": s0, "Gain, %": f"{100 * (1 - tst[j] / s0):.0f}"})
    if tst[j] > s0:
        out.bad("On the untouched dates a simple method was at least as good. Prefer it, or give the search more time and a longer series.")
    forecast(out, b, r_, Q, "The intervals come from the errors on the test dates, horizon by horizon.", nm, a, tr)
    out.tab("Test on untouched dates")
    i = np.argsort(tst)
    dm = [sc.dm(sc.losses(v, At), sc.losses(res[j][1], At), max(1, H // a["step"])) for _, v, _ in res]
    out.table(pd.DataFrame([{"Rank": q + 1, "Method": res[z][0], "Error, choice": res[z][2], "Error, test": tst[z]} | {k_: v_ for k_, v_ in sc.point(res[z][1], At, last, sa, sb).items() if k_ in ("MASE", "Symmetric MAPE, %", "Theil U2", "Right direction, %", "Mean error")} | {"p-value against the final forecast": dm[z][1] if z != j else np.nan} for q, z in enumerate(i)]), f"{len(Et)} dates that took no part in the choice", "An error that is much larger in the test than in the choice is a sign of luck in the search. p-values of Diebold and Mariano, two-sided.")
    out.fig(lambda: cp.hbars([res[z][0] for z in i[::-1]], tst[i[::-1]], "Error on the test dates", colors=["#B8C0CC" if res[z][0].endswith("(simple)") else CAT[1] if z >= len(keep) else CAT[0] for z in i[::-1]], fmt=".4g"), "Finalists, combinations and simple methods")
    if H > 1:
        out.fig(lambda: cp.groups(np.arange(1, H + 1), {res[z][0]: np.sqrt(np.nanmean((At - res[z][1]) ** 2, 0)) for z in i[:6]}, "RMSE", "Periods ahead"), "Errors by horizon")
    e1 = tr.E[:, 0]
    te = [T("Bias, one period ahead", "Mean error is zero", *(lambda r: (r.statistic, f"t({len(e1) - 1})", r.pvalue))(stats.ttest_1samp(e1, 0)), "One-sided errors", "Fine")]
    if len(e1) >= 8:
        q_, m_, p_ = lb(e1)
        te.append(T("Ljung-Box, one period ahead", "No memory in the errors", q_, f"χ²({m_})", p_, "Something is left to forecast", "Fine"))
        te.append(T("Shapiro-Wilk", "Normal errors", stats.shapiro(e1).statistic, "W", stats.shapiro(e1).pvalue, "Trust the empirical intervals", "Fine"))
    out.tests(te, "Errors of the final forecast")
    out.tab("The search")
    out.table(pd.DataFrame([{"Rank": q + 1, "Algorithm": METHODS[r[0]].name, "Family": FAMN.get(METHODS[r[0]].fam, ""), "Error, choice": r[2], "Sets tried": sum(z[0] == r[0] for z in rows), "Gain from tuning, %": 100 * (1 - r[2] / S1[r[0]]), "Seconds": r[3]} for q, r in enumerate(best.values())]), f"All algorithms on {len(Ev)} dates of the choice")
    top_ = [k for k in best][:8]
    out.fig(lambda: cp.forest([METHODS[k].name for k in top_][::-1], [best[k][2] for k in top_][::-1], [min(z[2] for z in rows if z[0] == k) for k in top_][::-1], [np.quantile([z[2] for z in rows if z[0] == k], .9) for k in top_][::-1], "Error, choice: best and 90% of the sets of options", ref=None), "How much do the options matter?", "Long lines: the algorithm needs tuning.")
    if len(keep) > 1:
        out.table(pd.DataFrame({"Algorithm": [N[r[0]] for r in keep], "Weight, %": 100 * w}), "Weights of the final forecast", "Learned on the dates of the choice, not negative, and moved half way to equal weights.", digits=1)
        cc = np.corrcoef(np.array([(At - v)[np.isfinite(At)] for v in Ft]))
        out.fig(lambda: pl.heat(cc, list(N.values()), list(N.values()), "Correlation", -1, 1), "Correlation of the errors of the finalists")
    for r in keep[:4]:
        mm = METHODS[r[0]]
        lab = lambda v, z: ", ".join(map(str, z)) if isinstance(z, (list, tuple)) else (v.a or {}).get(z, z) if v.kind == "sel" and isinstance(v.a, dict) else "yes" if z is True else "no" if z is False else z
        if mm.opts:
            out.table(pd.DataFrame([{"Option": v.label, "Ready value": str(lab(v, v.value("quick"))), "Chosen": (lambda z: f"{z:.4g}" if isinstance(z, float) else str(z))(lab(v, r[1].get(v.n)))} for v in mm.opts]), f"{mm.name}: chosen options", "Copy them to the page of the algorithm to study it in depth.")
    out.links([r[0] for r in keep], "Pages of the finalists")
    if left:
        out.table(pd.DataFrame([{"Algorithm": METHODS[k].name, "Reason": v} for k, v in left.items()]), "Left out")
    before(out, b)
    cb(1.)


page("autoai", "Automatic search: AI in one button", "auto_awesome", "All learners and networks, tuning by itself, a stack of the best, honest test", "Give the series and the time you have. The page tries the algorithms, tunes the best, joins them and measures the result on dates that it did not use.", "Feurer et al. (2015); Bergstra and Bengio (2012); Wolpert (1992)", "AutoGluon, H2O AutoML, FLAML", "sales", _o1, _c1, "Search and forecast")


# ==================================================================== value at risk
def _o2(o, x):
    e = EX.get(getattr(x, "example", None) or "", {})
    vs = list(x.vars)
    c = st.columns([1.4, 1.4, 1, 1, 1])
    a = dict(y=o.sel(c[0], "y", "Series", vs, index=vs.index(e["target"]) if e.get("target") in vs else 0))
    Y, _ = x.get([a["y"]])
    a["ret"] = o.sel(c[1], "ret", "It contains", {"r": "Returns or changes"} | ({"log": "Prices: use growth rates in %"} if (Y > 0).all() else {}) | {"dif": "Levels: use changes"})
    a["side"] = o.sel(c[2], "side", "Danger", {1: "Falls", -1: "Rises"})
    a["al"] = o.sel(c[3], "al", "Probability", {.01: "1%", .025: "2.5%", .05: "5%", .1: "10%"}, index=2)
    a["H"] = o.int(c[4], "H", "Periods ahead", 10, 1, 60)
    a["keys"] = o.multi(st, "keys", "Methods", list(K.NAMES), ["hs", "vwhs", "cf", "rm", "gt", "gjr", "fhs", "evt", "sav", "as"], names=K.NAMES)
    if len(a["keys"]) < 1:
        st.stop()
    with st.expander("More options", icon=":material/tune:"):
        c = st.columns(5)
        a["test"] = o.int(c[0], "test", "Dates in the test, % of the sample", 50, 10, 80)
        a["W"] = o.int(c[1], "W", "Moving window", 500, 50, 5000)
        a["every"] = o.int(c[2], "every", "Estimate again after … periods", 60, 5, 1000)
        a["val"] = o.num(c[3], "val", "Amount invested", 100000., 0., None)
        a["lam"] = o.num(c[4], "lam", "Smoothing of RiskMetrics", .94, .5, .999, None, .01)
    return a


def _c2(out, x, a, cb):
    Y, t = x.get([a["y"]])
    y = Y[:, 0]
    y, t = (100 * np.diff(np.log(y)), t[1:]) if a["ret"] == "log" else (np.diff(y), t[1:]) if a["ret"] == "dif" else (y, t)
    y = a["side"] * y
    n, al = len(y), a["al"]
    first = max(int(n * (1 - a["test"] / 100)), 100, int(12 / al))
    if n - first < 50:
        raise ModelError(f"Too few periods: at least {max(100, int(12 / al)) + 50} are needed for this probability.")
    if (y < 0).mean() < 2 * al:
        raise ModelError("Almost no value is below zero. Say that the series contains prices or levels, or choose the other side of danger.")
    W = min(a["W"], first)
    lab, sg = K.NAMES | {"mean": "Mean of the methods"}, a["side"]
    TT, F, info = K.forecasts(y, al, a["keys"], first, W, a["every"], a["lam"], lambda v: cb(.8 * v))
    yy = y[TT[:-1]]
    xp = x.time(t)
    xt = x.time(t[TT[:-1]])
    m = len(yy)
    # tests
    rows, L1, L2 = [], {}, {}
    for k, (v, e) in F.items():
        v0, e0 = v[:-1], e[:-1]
        I = yy < v0
        kp = gh.kupiec(I, al) if I.any() and not I.all() else (np.nan,) * 6
        q = K.dqsim(I, v0, al)
        du = gtest.duration(I)
        es = gh.estest(yy, v0, e0)
        nz = K.calib(yy, v0, e0, al)
        L1[k], L2[k] = (al - I) * (yy - v0), K.fz0(yy, v0, e0, al)
        rows.append(dict(k=k, n=int(I.sum()), sh=I.mean(), kup=kp[1], ind=kp[3], cc=kp[5], dq=q[1], du=du[1], es=es[1], nz=nz[1], tick=L1[k].mean(), fz=L2[k].mean(), r=(yy[I].mean() / e0[I].mean()) if I.any() else np.nan, l250=int((yy < v0)[-250:].sum())))
    D = pd.DataFrame(rows).sort_values("fz").reset_index(drop=True)
    ps = D[["kup", "cc", "dq", "nz"]].to_numpy(float)
    few = m * al < 20                                                          # the joint test needs more cases
    D["ok"] = (np.nan_to_num(ps[:, :3] if few else ps, nan=1) > .05).all(1)
    bk = D["k"][D["ok"]].iloc[0] if D["ok"].any() else D["k"].iloc[0]
    v, e = F[bk]
    unit = "%" if a["ret"] == "log" or "return" in a["y"].lower() else ""
    out.tab("Risk of the next period")
    out.table(pd.DataFrame([{"Method": lab[k], "Value at risk": sg * F[k][0][-1], "Expected shortfall": sg * F[k][1][-1]} | ({"Value at risk, amount": -F[k][0][-1] / 100 * a["val"], "Expected shortfall, amount": -F[k][1][-1] / 100 * a["val"]} if unit else {}) | {"Passes the tests": "yes" if o else "no"} for k, o in zip(D["k"], D["ok"])]), f"Probability {100 * al:g}%", f"With probability {100 * al:g}% the next value is worse than the value at risk; the expected shortfall is the mean of these bad cases. Best methods first.")
    i = D["k"][::-1]
    out.fig(lambda: dumb([lab[k] for k in i], np.array([-F[k][0][-1] for k in i]), np.array([-F[k][1][-1] for k in i])), "Value at risk and expected shortfall, as losses")
    out.tab("The past")

    def hist(v=v, e=e, k=bk):
        f = go.Figure()
        f.add_bar(x=xt, y=sg * yy, marker_color="#C9D2E3", name=a["y"])
        f.add_scatter(x=xt, y=sg * v[:-1], mode="lines", line=dict(color=CAT[0], width=2), name="Value at risk")
        f.add_scatter(x=xt, y=sg * e[:-1], mode="lines", line=dict(color=CAT[1], width=1.6, dash="dot"), name="Expected shortfall")
        b_ = yy < v[:-1]
        f.add_scatter(x=np.asarray(xt)[b_], y=sg * yy[b_], mode="markers", marker=dict(color="#C0392B", size=7), name="Beyond the value at risk")
        f.update_layout(bargap=0)
        return pl.finish(f, 460, True)
    out.fig(hist, f"{lab[bk]}: {int((yy < v[:-1]).sum())} cases beyond, {al * m:.0f} expected")
    top = list(D["k"][:5])
    out.fig(lambda: cp.groups(xt, {lab[k]: sg * F[k][0][:-1] for k in top}, "Value at risk", markers=False), "Value at risk, five best methods")
    out.fig(lambda: cp.groups(xt, {lab[k]: np.cumsum(yy < F[k][0][:-1]) for k in top} | {"Expected": al * np.arange(1, m + 1)}, "Cases", markers=False), "Cases beyond the value at risk, added up", "A steep stretch: the method was too slow when the storm came.")
    out.tab("Tests")
    nn = D["k"].map(lab)
    out.table(pd.DataFrame({"Method": nn, "Cases": D["n"], "Expected": al * m, "Share, %": 100 * D["sh"], "Kupiec: right share": D["kup"], "Christoffersen: no clusters": D["ind"], "Both": D["cc"], "Dynamic quantile": D["dq"], "Duration": D["du"], "Verdict": np.where(D["ok"], "Passes", "Fails")}), f"Value at risk: p-values on {m} dates", "Below 0.05: rejected. Dynamic quantile: p-value from 499 simulations. Verdict from Kupiec, both, dynamic quantile" + (". Too few cases are expected for the joint test of the next table." if few else ", and the joint test of the next table."), digits=3)
    out.table(pd.DataFrame({"Method": nn, "Loss when beyond / expected shortfall": D["r"], "McNeil-Frey": D["es"], "Nolde-Ziegel, joint": D["nz"]}), "Expected shortfall: p-values", "Ratio above 1: the bad cases were worse than the expected shortfall said.", digits=3)
    if al == .01 and m >= 250:
        z = [K.light(c) for c in D["l250"]]
        out.table(pd.DataFrame({"Method": nn, "Cases in the last 250 dates": D["l250"], "Zone": [q[0] for q in z], "Multiplier": [q[1] for q in z]}), "Traffic light of the Basel Committee")
    out.fig(lambda: pl.heat(D[["kup", "ind", "cc", "dq", "du", "es", "nz"]].to_numpy(float), ["Kupiec", "Clusters", "Both", "Dynamic quantile", "Duration", "McNeil-Frey", "Joint"], list(nn), "p-value", 0, .2, fmt=".2f", height=140 + 30 * len(D)), "All tests", "Dark: rejected.")
    out.tab("Which method is best?")
    M = np.column_stack([L2[k] for k in D["k"]])
    mc = fe.mcs(M, 999, 10) if len(D) > 1 and m >= 60 else np.full(len(D), np.nan)
    M1 = np.column_stack([L1[k] for k in D["k"]])
    mc1 = fe.mcs(M1, 999, 10) if len(D) > 1 and m >= 60 else mc
    out.table(pd.DataFrame({"Method": nn, "Joint loss (FZ0)": D["fz"], "In the 90% set": np.where(np.nan_to_num(mc, nan=1) >= .1, "yes", "no"), "p-value": mc, "Quantile loss": D["tick"], "In the 90% set ": np.where(np.nan_to_num(mc1, nan=1) >= .1, "yes", "no"), "p-value ": mc1}), "Losses and model confidence set", "Joint loss: judges value at risk and expected shortfall together. Small is good.")
    ref = "hs" if "hs" in F else D["k"].iloc[-1]
    out.fig(lambda: cp.groups(xt, {lab[k]: np.cumsum(L2[ref] - L2[k]) for k in top if k != ref}, "Advantage", markers=False), f"Advantage over “{lab[ref]}”, added up", "Rising: better than the reference in this stretch.")
    cb(.85)
    out.tab("Several periods ahead")
    H = a["H"]
    kw = dict(model="gjr", dist="sstd", p=1, q=1, ar=0, ma=0)
    try:
        g_ = gh.Garch(y, **kw).fit()
        Y_, _ = g_.forecast(H, 10000, 1)
        S = np.cumsum(np.asarray(Y_).reshape(-1, H) if np.asarray(Y_).shape[-1] == H else np.asarray(Y_).T, 1)
        q = np.quantile(S, al, axis=0)
        es = np.array([S[S[:, h] <= q[h], h].mean() for h in range(H)])
        rt = np.sqrt(np.arange(1, H + 1))
        ov = [np.quantile(np.convolve(y, np.ones(h), "valid"), al) for h in range(1, H + 1)]
        mi = np.quantile(np.minimum.accumulate(S, 1), al, axis=0)
        out.fig(lambda: cp.groups(np.arange(1, H + 1), {"Simulation, value at risk": -q, "Simulation, expected shortfall": -es, "Square root of time": -q[0] * rt, "Past sums": -np.array(ov)}, "Loss", "Periods"), "Loss over the whole horizon", "GJR-GARCH with skewed t errors, 10,000 paths.")
        out.table(pd.DataFrame({"Periods": np.arange(1, H + 1), "Value at risk": -q, "Expected shortfall": -es, "Square root of time": -q[0] * rt, "Past sums": -np.array(ov), "Worst point on the way": -mi}), "Losses by horizon", "Worst point on the way: the loss may be larger before the end.")
    except (ModelError, ValueError, np.linalg.LinAlgError) as z_:
        out.note(f"The simulation for several periods could not be made ({type(z_).__name__}).")
    out.tab("Before: the tail")
    jb = stats.jarque_bera(y)
    q1, m1, p1 = lb(y)
    q2, m2, p2 = lb((y - y.mean()) ** 2)
    out.tests([T("Jarque-Bera", "Normal values", jb[0], "χ²(2)", jb[1], "Fat tails or a skew: the normal law understates the risk", "Normal"), T("Ljung-Box", "No memory in the values", q1, f"χ²({m1})", p1, "The mean can be forecast a little", "None"), T("Ljung-Box, squares", "Constant volatility", q2, f"χ²({m2})", p2, "Calm and stormy times: use a method with moving volatility", "Constant")], "The series")
    ls = -y[y < 0]
    kk = np.arange(max(10, len(ls) // 50), max(20, len(ls) // 4))
    hl = np.array([K.hill(ls, int(k)) for k in kk])
    k0 = int(max(15, .1 * n))
    k0 = min(k0, len(ls) - 2)
    ai = K.hill(ls, k0)
    out.table(pd.DataFrame({"Item": ["Periods", "Mean", "Std. deviation", "Skewness", "Kurtosis", "Worst value", "Tail index (Hill)", "Worst value in std. deviations"], "Value": [n, sg * y.mean(), y.std(ddof=1), sg * stats.skew(y), stats.kurtosis(y, fisher=False), sg * y.min(), ai, (y.min() - y.mean()) / y.std()]}), "Description", "Tail index below 4: the fourth moment does not exist; normal rules fail in the tail.")
    out.fig(lambda: cp.curve(kk, hl, hl * (1 - 1.96 / np.sqrt(kk)), hl * (1 + 1.96 / np.sqrt(kk)), "Values used", "Tail index", name="Hill"), "Tail index by number of values", "Look for a flat stretch.")
    u = np.sort(ls)[: -5]
    me = np.array([(ls[ls > c] - c).mean() for c in u[len(u) // 2:]])
    out.fig(lambda: cp.curve(u[len(u) // 2:], me, xtitle="Threshold", ytitle="Mean excess", name="Mean excess"), "Mean excess", "Rising: a fat tail of the Pareto type. Flat: exponential.")
    z = np.sort((y - y.mean()) / y.std())
    pp = stats.norm.ppf((np.arange(1, n + 1) - .5) / n)

    def qq():
        f = go.Figure()
        f.add_scatter(x=pp, y=z, mode="markers", marker=dict(size=5, color=CAT[0]), showlegend=False)
        f.add_scatter(x=[pp[0], pp[-1]], y=[pp[0], pp[-1]], mode="lines", line=dict(color=GREY, dash="dash"), showlegend=False)
        f.update_xaxes(title_text="Normal quantile")
        f.update_yaxes(title_text="Data")
        return pl.finish(f, 380, unified=False)
    out.fig(qq, "Against the normal law")
    out.head().cards({"Best method that passes" if D["ok"].any() else "Best method, but no method passes": lab[bk], f"Value at risk, {100 * al:g}%": sg * v[-1], "Expected shortfall": sg * e[-1], "Cases beyond": f"{int((yy < v[:-1]).sum())} of {al * m:.0f} expected", "Methods that pass": f"{int(D['ok'].sum())} of {len(D)}"})
    out.good(f"{lab[bk]}: with probability {100 * al:g}% the next value is {'below' if sg > 0 else 'above'} {sg * v[-1]:.2f}{unit}; the mean of these cases is {sg * e[-1]:.2f}{unit}." + (f" For {a['val']:,.0f} invested: {-v[-1] / 100 * a['val']:,.0f} and {-e[-1] / 100 * a['val']:,.0f}." if unit else ""))
    if m * al < 10:
        out.bad(f"Only {m * al:.0f} cases are expected in the test period. The tests have little power.")
    out.links(["garch", "extremes", "gar", "evdens"], "Go on with")


def dumb(n, v, e):
    f = go.Figure()
    for i, k in enumerate(n):
        f.add_scatter(x=[v[i], e[i]], y=[k, k], mode="lines", line=dict(color="#C9D2E3", width=5), showlegend=False)
    f.add_scatter(x=v, y=n, mode="markers", marker=dict(size=13, color=CAT[0]), name="Value at risk")
    f.add_scatter(x=e, y=n, mode="markers", marker=dict(size=13, color=CAT[1]), name="Expected shortfall")
    f.update_xaxes(title_text="Loss")
    return pl.finish(f, 130 + 30 * len(n), True, unified=False)


page("risk", "Value at risk and expected shortfall", "gpp_maybe", "13 methods, tests of coverage, clusters and shortfall, joint loss, several periods", "How much can be lost in the next period? Compares simulation, volatility models, extreme values and quantile models on past dates.", "Engle and Manganelli (2004); McNeil and Frey (2000); Patton, Ziegel and Chen (2019)", "rugarch, GAS, esback (R)", "market", _o2, _c2, "Measure the risk")


# ==================================================================== foundation models run elsewhere
CODE = {
    "sundial": ("Sundial", "!pip install -q transformers==4.40.1", """from transformers import AutoModelForCausalLM
import torch
model = AutoModelForCausalLM.from_pretrained("thuml/sundial-base-128m", trust_remote_code=True)

def predict(y):
    x = torch.tensor(y[-2880:], dtype=torch.float32)[None]
    z = model.generate(x, max_new_tokens=H, num_samples=100).detach().numpy().reshape(100, -1)[:, :H]
    return z.mean(0), np.quantile(z, LEVELS, axis=0).T"""),
    "timer": ("Timer", "!pip install -q transformers==4.40.1", """from transformers import AutoModelForCausalLM
import torch
model = AutoModelForCausalLM.from_pretrained("thuml/timer-base-84m", trust_remote_code=True)

def predict(y):                       # needs at least 96 periods
    n = len(y) // 96 * 96
    y = np.asarray(y[-n:]); m, s = y.mean(), y.std()
    x = torch.tensor((y - m) / s, dtype=torch.float32)[None]
    z = model.generate(x, max_new_tokens=H).detach().numpy().ravel()[-H:]
    return z * s + m, None"""),
    "tirex": ("TiRex", "!pip install -q tirex-ts", """from tirex import load_model
import torch
model = load_model("NX-AI/TiRex")

def predict(y):
    q, mean = model.forecast(context=torch.tensor(y, dtype=torch.float32)[None], prediction_length=H)
    return np.asarray(mean).ravel()[:H], None"""),
    "toto": ("Toto", "!pip install -q toto-ts", """import torch
from toto.data.util.dataset import MaskedTimeseries
from toto.inference.forecaster import TotoForecaster
from toto.model.toto import Toto
dev = "cuda" if torch.cuda.is_available() else "cpu"
fc = TotoForecaster(Toto.from_pretrained("Datadog/Toto-Open-Base-1.0").to(dev).model)

def predict(y):
    x = torch.tensor(y, dtype=torch.float32, device=dev)[None]
    m = MaskedTimeseries(series=x, padding_mask=torch.full_like(x, True, dtype=torch.bool), id_mask=torch.zeros_like(x),
                         timestamp_seconds=torch.zeros_like(x), time_interval_seconds=torch.full((1,), 86400, device=dev))
    f = fc.forecast(m, prediction_length=H, num_samples=256, samples_per_batch=256)
    c = lambda z: z.detach().cpu().numpy().reshape(-1)[:H]
    return c(f.median), np.column_stack([c(f.quantile(q)) for q in LEVELS])"""),
    "flowstate": ("FlowState", "!pip install -q granite-tsfm", """from tsfm_public import FlowStateForPrediction
import torch
model = FlowStateForPrediction.from_pretrained("ibm-granite/granite-timeseries-flowstate-r1", revision="r1.1")

def predict(y):
    x = torch.tensor(y, dtype=torch.float32)[:, None, None]
    f = model(x, scale_factor=24 / max(SEASON, 1) if SEASON > 1 else 1.0, prediction_length=H, batch_first=False)
    q = f.prediction_outputs.detach().numpy()[0, :, :H, 0]      # one row for each quantile
    return q[q.shape[0] // 2], None"""),
    "chronos": ("Chronos-2 (large machine)", "!pip install -q chronos-forecasting", """from chronos import BaseChronosPipeline
import torch
model = BaseChronosPipeline.from_pretrained("amazon/chronos-2", device_map="cuda" if torch.cuda.is_available() else "cpu")

def predict(y):
    q, m = model.predict_quantiles([torch.tensor(y, dtype=torch.float32)], prediction_length=H, quantile_levels=LEVELS)
    return np.asarray(m[0]).ravel()[:H], np.asarray(q[0]).reshape(H, len(LEVELS))"""),
    "timegpt": ("TimeGPT (paid service)", "!pip install -q nixtla", """from nixtla import NixtlaClient
client = NixtlaClient(api_key="WRITE YOUR KEY HERE")            # your series is sent to the servers of the service

def predict(y):
    d = pd.DataFrame({"unique_id": "y", "ds": pd.date_range("2000-01-01", periods=len(y), freq="D"), "y": y})
    f = client.forecast(d, h=H, freq="D")
    return f["TimeGPT"].to_numpy(), None"""),
    "own": ("Another model", "# install the package of the model here", """def predict(y):
    # y: the values known at this date. Return H forecasts and, if the model has them, H x len(LEVELS) quantiles (else None).
    raise NotImplementedError"""),
}


def _o3(o, x):
    a = data_opts(o, x, "sales")
    c = st.columns(4)
    a["mod"] = o.sel(c[0], "mod", "Model", {k: v[0] for k, v in CODE.items()})
    a["k"] = o.int(c[1], "k", "Past forecast dates", 12, 3, 200)
    a["step"] = o.int(c[2], "step", "Periods between dates", 1, 1, 60)
    a["level"] = o.sel(c[3], "level", "Interval level, %", [80, 90, 95, 99], index=0)
    b = Box(x, a)
    E = fc.origins(len(b.y), b.H, a["k"], a["step"], max(12, 2 * b.s if len(b.y) > 5 * b.s else 12))
    W = [int(v) for v in E] + [len(b.y)]
    nm, pip, code = CODE[a["mod"]]
    src = f'''# {nm}: forecasts for Forecast Studio. Run it on a machine with enough memory, for example a free online notebook.
{pip}
import numpy as np, pandas as pd
Y = {[float(f"{v:.8g}") for v in b.y]}
ORIGINS = {W}
H, SEASON = {b.H}, {b.s}
LEVELS = [0.1, 0.25, 0.5, 0.75, 0.9]

{code}

rows = []
for e in ORIGINS:
    m, q = predict(np.array(Y[:e]))
    for h in range(H):
        rows.append(dict(origin=e, h=h + 1, forecast=float(m[h]), **({{f"q{{int(100 * l)}}": float(q[h][j]) for j, l in enumerate(LEVELS)}} if q is not None else {{}})))
pd.DataFrame(rows).to_csv("forecasts.csv", index=False)
print("Done. Download forecasts.csv and load it on the page.")
'''
    st.markdown("**1.** Copy the program into a notebook and run it. **2.** Download `forecasts.csv`. **3.** Load it here.")
    with st.expander("The program for the notebook, with your series inside", icon=":material/code:"):
        st.code(src, language="python", height=340)
        st.caption("Written from the public pages of the models. Their packages change: compare with the page of the model if a line fails." + (" The series leaves your computer when the program runs on another machine." if a["mod"] != "timegpt" else " The series is sent to a paid service."))
    c = st.columns(2)
    u = c[0].file_uploader("forecasts.csv", ["csv"], key=o.k("up"), help="Columns: origin (number of known periods), h, forecast, and optionally q10, q25, q50, q75, q90.")
    demo = o.tog(c[1], "demo", "Show the page with stand-in forecasts (exponential smoothing)", u is None and getattr(x, "example", None) is not None, "Only to see what the page does. These are not forecasts of the model.")
    if u is not None:
        try:
            D = pd.read_csv(u)
            D.columns = [str(z).strip().lower() for z in D.columns]
            a["D"] = D[[z for z in D.columns if z in ("origin", "h", "forecast", "q10", "q25", "q50", "q75", "q90")]].apply(pd.to_numeric, errors="coerce").dropna(subset=["origin", "h", "forecast"])
        except (ValueError, KeyError, pd.errors.ParserError):
            st.error("The file must have the columns origin, h and forecast.")
            st.stop()
        a["name"], a["sig"] = nm, float(a["D"]["forecast"].sum())
        o._r("sig", "Uploaded forecasts", f"{len(D)} rows, checksum {a['sig']:.6g}")
    elif demo:
        a["D"], a["name"] = None, "Stand-in: exponential smoothing"
    else:
        st.info("Load the file with the forecasts to go on.")
        st.stop()
    a["thr"], a["E"] = None, W
    return a


def _c3(out, x, a, cb):
    b = Box(x, a)
    y, H, n = b.y, b.H, len(b.y)
    E = np.array(a["E"][:-1])
    if a["D"] is None:
        m = METHODS["ets"]
        R = fc.backtest(m, y, H, Data(b.s), m.defaults("quick"), "none", "none", at=E)
        r = fc.once(m, y, H, Data(b.s), m.defaults("quick"))
        F, Q, f, q = R.F, None, r.mean, None
        out.bad("These are stand-in forecasts from exponential smoothing. They only show how the page works.")
    else:
        D = a["D"]
        need = {(int(e), h) for e in list(E) + [n] for h in range(1, H + 1)}
        have = {(int(p), int(q)) for p, q in zip(D["origin"], D["h"])}
        if need - have:
            raise ModelError(f"{len(need - have)} of {len(need)} forecasts are missing in the file. Use the program with the same series, horizon and dates as on this page.")
        G = D.drop_duplicates(["origin", "h"]).set_index(["origin", "h"])
        P = G.loc[[(e, h) for e in E for h in range(1, H + 1)]]
        F = P["forecast"].to_numpy(float).reshape(len(E), H)
        Z = G.loc[[(n, h) for h in range(1, H + 1)]]
        f = Z["forecast"].to_numpy(float)
        qs = [c for c in ("q10", "q25", "q50", "q75", "q90") if c in G and G[c].notna().all()]
        lv = np.array([int(c[1:]) / 100 for c in qs])
        Q = P[qs].to_numpy(float).reshape(len(E), H, len(qs)) if len(qs) >= 3 else None
        q = Z[qs].to_numpy(float) if len(qs) >= 3 else None
    A = np.full((len(E), H), np.nan)
    for i, e in enumerate(E):
        g = y[e:e + H]
        A[i, :len(g)] = g
    tr = fc.Track(E, F, A, None, y[E - 1])
    C = {a["name"]: tr}
    for k in ("naive", "snaive", "theta", "ets", "autoarima"):
        if k == "snaive" and b.s < 2:
            continue
        try:
            C[METHODS[k].name] = fc.backtest(METHODS[k], y, H, Data(b.s), METHODS[k].defaults("quick"), "none", "none", at=E)
        except ModelError:
            pass
        cb(.6)
    C["Mean of this model and the theta method"] = fc.Track(E, (F + C[METHODS["theta"].name].F) / 2, A, None, y[E - 1]) if METHODS["theta"].name in C else tr
    QQ = np.maximum.accumulate(fc.conformal(f, tr.E), 1)
    forecast(out, b, Fc(f, label=""), QQ, "The intervals come from the errors on the past dates.", a["name"], a, tr)
    out.tab("Is it better than simple methods?")
    sa, sb = sc.basis(y, b.s, E)
    P = {k: sc.point(v.F, A, tr.last, sa, sb) for k, v in C.items()}
    o = sorted(P, key=lambda k: P[k]["RMSE"])
    rows = []
    for k in o:
        s, p = sc.dm(sc.losses(C[k].F, A), sc.losses(F, A), H) if k != a["name"] else (np.nan, np.nan)
        rows.append({"Method": k} | {c: P[k][c] for c in ("RMSE", "MAE", "MASE", "Symmetric MAPE, %", "Theil U2", "Right direction, %", "Mean error") if c in P[k]} | {"p-value against the model": p})
    out.table(pd.DataFrame(rows), f"{len(E)} past dates", "p-values of Diebold and Mariano, two-sided.")
    out.fig(lambda: cp.hbars(o[::-1], np.array([P[k]["RMSE"] for k in o])[::-1], "RMSE", fmt=".4g", colors=[CAT[1] if k == a["name"] else CAT[0] for k in o[::-1]]), "Errors")
    if H > 1:
        out.fig(lambda: cp.groups(np.arange(1, H + 1), {k: np.sqrt(np.nanmean((A - C[k].F) ** 2, 0)) for k in o[:6]}, "RMSE", "Periods ahead"), "Errors by horizon")
    out.fig(lambda: fp.options(b.tm, y, b.xf, {a["name"]: f} | {METHODS[k].name: fc.once(METHODS[k], y, H, Data(b.s), METHODS[k].defaults("quick")).mean for k in ("theta", "ets")}, b.name), "Forecast next to simple methods")
    e1 = tr.E[:, 0]
    te = [T("Bias, one period ahead", "Mean error is zero", *(lambda r: (r.statistic, f"t({len(e1) - 1})", r.pvalue))(stats.ttest_1samp(e1, 0)), "One-sided errors", "Fine")]
    if len(e1) >= 8:
        q_, m_, p_ = lb(e1)
        te.append(T("Ljung-Box, one period ahead", "No memory in the errors", q_, f"χ²({m_})", p_, "Something is left to forecast", "Fine"))
    out.tests(te, "Errors")
    if Q is not None:
        out.tab("Quantiles of the model")
        cv = [[100 * np.nanmean(np.where(np.isfinite(A), A <= Q[:, :, j], np.nan)), 100 * l] for j, l in enumerate(lv)]
        out.table(pd.DataFrame({"Quantile, %": [c[1] for c in cv], "Values below it, %": [c[0] for c in cv], "Quantile loss": [np.nanmean((l - (A < Q[:, :, j])) * (A - Q[:, :, j])) for j, l in enumerate(lv)]}), "Do the quantiles hold?", "Both columns should agree.")
        out.fig(lambda: cp.groups(np.array([c[1] for c in cv]), {"Model": np.array([c[0] for c in cv]), "Ideal": np.array([c[1] for c in cv])}, "Values below, %", "Quantile, %"), "Calibration")
        out.table(pd.DataFrame({"Period": b.xl} | {f"{c[1:]}%": q[:, j] for j, c in enumerate(qs)}), "Quantiles of the forecast, given by the model")
    out.head()
    s0 = min(P[k]["RMSE"] for k in P if k in [METHODS[z].name for z in ("naive", "snaive", "theta", "ets", "autoarima")])
    out.cards({"Model": a["name"], "Past dates": len(E), "RMSE": P[a["name"]]["RMSE"], "Best simple method": s0, "Gain, %": f"{100 * (1 - P[a['name']]['RMSE'] / s0):.0f}"})
    out.note("The model may have seen this series during its training if the series is public. The dates after its release are the only fair test.")
    before(out, b)


page("fmothers", "Large models on another machine", "cloud_sync", "Sundial, Timer, TiRex, Toto, FlowState, Chronos-2, TimeGPT or any model: program, file, full evaluation", "Models that do not fit into the memory of this computer run in an online notebook. The page writes the program, reads the file of forecasts and evaluates it like every other method.", "Liu et al. (2025); Auer et al. (2025); Cohen et al. (2025)", "transformers, tirex-ts, toto-ts, granite-tsfm, nixtla", "sales", _o3, _c3, "Evaluate the forecasts")


# ==================================================================== guide
def _o4(o, x):
    c = st.columns(4)
    a = dict(com=o.tog(c[0], "com", "Commercial use", False), cov=o.tog(c[1], "cov", "I have predictors", False), dist=o.tog(c[2], "dist", "I need a distribution", True))
    a["n"] = o.int(c[3], "n", "Length of the series", 200, 10, 1000000)
    a["free"] = round(found.free(), -2)
    o._r("free", "Free memory", f"{a['free']:.0f} MB")
    return a


def _c4(out, x, a, cb):
    rows = []
    for k, (id_, kind, mb, mem, cov, nm, lic) in found.MODELS.items():
        h, f = found.here(k), a["free"] - found.RESERVE >= mem
        s = 3 * f + 2 * h + (2 if a["cov"] and cov else 0) - (2 if a["cov"] and not cov else 0) + {"chronos2": 2, "bolt": 1, "timesfm": 1.5, "t5": 0}[kind]
        rows.append({"Model": nm, "Size, MB": mb, "Memory needed, MB": mem, "Fits now": "yes" if f else "no", "On this computer": "yes" if h else "no", "Predictors": "yes" if cov else "no", "Distribution": "yes", "Licence": lic, "Source": id_, "_s": s})
    D = pd.DataFrame(rows).sort_values("_s", ascending=False)
    best = D.iloc[0]
    out.tab("Models that run here")
    out.table(D.drop(columns="_s"), "Best match for your answers first", f"Free memory now: about {a['free']:.0f} MB; {found.RESERVE} MB are kept as a reserve. Each model runs in its own process and gives the memory back.")
    i = np.argsort(D["Memory needed, MB"].to_numpy())
    N, M = D["Model"].to_numpy()[i], D["Memory needed, MB"].to_numpy(float)[i]
    out.fig(lambda: cp.hbars(list(N[::-1]), M[::-1], "MB", colors=["#4C9F70" if m <= a["free"] - found.RESERVE else "#C0392B" for m in M[::-1]], fmt=".0f", ref=max(a["free"] - found.RESERVE, 0)), "Memory needed and memory free", "Vertical line: free memory without the reserve.")
    out.links(["fmchronos", "fmtimesfm"], "Open")
    out.tab("Models for another machine")
    O = pd.DataFrame(found.OTHERS, columns=["Model", "Size, MB", "Package", "Licence", "Year", "Remark"])
    if a["com"]:
        O = O[~O["Licence"].str.contains("NC")]
    out.table(O.sort_values("Year", ascending=False), "Other foundation models", "Licences change: read the page of the model before commercial use. 'Own licence': conditions of the publisher.")
    out.links(["fmothers"], "Run one of them")
    out.fig(lambda: cp.hbars(list(O.dropna()["Model"])[::-1], O.dropna()["Size, MB"].to_numpy(float)[::-1], "Size of the weights, MB", fmt=".0f"), "Size on disk")
    out.tab("When are they useful?")
    out.table(pd.DataFrame([
        ("Short series, no time to tune", "Good", "They bring patterns learned from other series"), ("Many different series", "Good", "One model for all, no estimation"), ("Clear season and trend", "Good, often no better than simple methods", "Compare with ETS and the theta method"),
        ("Random walk, exchange rates, shares", "Weak", "There is little to forecast; no model changes that"), ("Structural break just happened", "Weak", "The model sees only the numbers, not the reason"), ("Important predictors", "Only Chronos-2 and TabPFN-TS take them", "A regression with predictors is often better"),
        ("Explanation is needed", "Weak", "Use an econometric model"), ("Publication", "Useful as a benchmark", "Report version, context, precision and date of release")], columns=["Situation", "Foundation model", "Why"]), "Use and limits")
    out.table(pd.DataFrame([("1", "Compare with naive, seasonal naive, theta and ETS on the same past dates"), ("2", "Test only on dates after the release of the model when the series is public"), ("3", "Check the coverage of the intervals; several models know only the quantiles from 10 to 90%"), ("4", "Try several lengths of the past: more is not always better"), ("5", "Combine with a simple method: the mean is hard to beat"), ("6", "Write down the exact name and version of the model")], columns=["Step", "What to do"]), "Six rules")
    if a["n"] < 30:
        out.bad("With fewer than 30 periods even these models have little to go on. The interval will be wide.")
    out.head().cards({"Free memory, MB": f"{a['free']:.0f}", "Models that fit now": f"{int((D['Fits now'] == 'yes').sum())} of {len(D)}", "Already on this computer": int((D["On this computer"] == "yes").sum()), "Best match": best["Model"]})
    if best["Fits now"] == "yes":
        out.good(f"Start with {best['Model']}." + ("" if best["On this computer"] == "yes" else f" It must be downloaded first ({best['Size, MB']} MB): the page of the model asks before it does so."))
    else:
        out.bad("No model fits into the free memory now. Close other programs, or run a model on another machine.")


page("fmguide", "Which foundation model?", "explore", "Size, memory, licence, what fits now, when they help and when not", "Reads the free memory of this computer and shows which ready-made models can run, which must run elsewhere, and what to watch for.", "Ansari et al. (2024); Das et al. (2024); Woo et al. (2024)", "", None, _o4, _c4, "Show the models")
