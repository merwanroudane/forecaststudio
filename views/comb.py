"""Combination of forecasts, pools of distributions, stacking, FFORMA."""
import numpy as np
import pandas as pd
import streamlit as st
from engine import comb as cb_, fc, fceval as fe, race, score as sc
from engine.base import ModelError
from engine.fc import METHODS, TAUS, Data, Fc
from ui import cp, fp, plots as pl
from ui.colors import CAT
from ui.report import cell
from .frame import FAMN, SEA, TRN, XH, Box, before, cumul, data_opts, forecast
from .page import EX, T, page

SET = {"fast": "Eight quick and different methods", "econ": "Six econometric models", "mix": "Econometrics and machine learning", "own": "My own choice"}
PICK = {"fast": ["theta", "ets", "autoarima", "snaive", "drift", "ar", "hw", "ridge"], "econ": ["ets", "autoarima", "theta", "tslm", "ucm", "ar"], "mix": ["theta", "ets", "autoarima", "ridge", "lgbm", "svr", "rf", "nnar"]}


def common(o, x, k=24, what="Methods to combine"):
    a = data_opts(o, x, "sales", 1, False, None, "sales", ["promotion", "price"], "Predictors, for the methods that use them")
    y = x.df[a["y"]].dropna().to_numpy(float)
    c = st.columns([2.2, 1, 1, 1])
    w = o.sel(c[0], "set", what, SET)
    a["k"] = o.int(c[1], "k", "Past forecast dates", k, 8, 300, help="Weights are learned from these dates. More dates, better weights.")
    a["step"] = o.int(c[2], "step", "Periods between dates", 1, 1, 60)
    a["bud"] = 60 * o.num(c[3], "bud", "Time limit, minutes", 3., .5, 60., None, .5)
    L = race.sets(y, a["s"], bool(a["X"]), 2)
    pick = [k_ for k_ in PICK.get(w, []) if k_ in L]
    if w == "own":
        pick = o.multi(st, "own", what, list(L), [k_ for k_ in PICK["fast"] if k_ in L][:5], names={k_: f"{METHODS[k_].name} [{FAMN.get(METHODS[k_].fam, '').lower()}]" for k_ in L})
    if len(pick) < 2:
        st.warning("Choose at least two methods.")
        st.stop()
    a["keys"] = pick
    return a


def more(o, a):
    with st.expander("More options", icon=":material/tune:"):
        c = st.columns(4)
        a["trans"] = o.sel(c[0], "trans", "Transformation", TRN)
        a["seas"] = o.sel(c[1], "seas", "Season, for methods without one", SEA, index=0)
        a["xhow"] = o.sel(c[2], "xhow", "Predictors in the future", XH, off=not a["X"])
        a["pre"] = o.sel(c[3], "pre", "Effort of each method", {"quick": "Quick", "mid": "Balanced", "deep": "Thorough"})
        c = st.columns(4)
        a["moving"] = o.int(c[0], "moving", "Moving window of the methods", 0, 0, 100000, help="0 uses all the past.")
        a["level"] = o.sel(c[1], "level", "Interval level, %", [80, 90, 95, 99], index=2)
        a["seed"] = o.int(c[2], "seed", "Random seed", 1, 0, 2 ** 31 - 1)
        a["thr"] = None
    return a


def trial(x, a, cb):
    b = Box(x, a)
    d = Data(b.s, b.X, b.given, b.xn, b.t, b.t[-1] + np.arange(1, b.H + 1), a["seed"], None, None, False, x.freq)
    E, R, left = race.go(b.y, d, b.H, a["keys"], a["k"], a["step"], a["trans"], a["seas"], a["moving"], a["xhow"], a["pre"], a["bud"], lambda v, t="": cb(v))
    ks = list(R)
    F, f, A = np.array([R[k][1].F for k in ks]), np.array([R[k][0].mean for k in ks]), R[ks[0]][1].A
    return b, E, R, left, ks, F, f, A, [METHODS[k].name for k in ks]


def rows(b, tr0, D, eval_from=0):
    """Criteria of a dictionary name -> forecasts at the dates."""
    sa, sb = sc.basis(b.y, b.s, tr0.ends[eval_from:])
    return [{"Forecast": n} | {k: v for k, v in sc.point(G[eval_from:], tr0.A[eval_from:], tr0.last[eval_from:], sa, sb).items() if k in ("RMSE", "MAE", "MASE", "Symmetric MAPE, %", "Theil U2", "Right direction, %", "Mean error")} for n, G in D.items()]


def lost(out, left):
    if left:
        out.table(pd.DataFrame([{"Method": METHODS[k].name, "Reason": {"time": "No time left", "dates": "Could not be estimated at every date"}.get(v, v)} for k, v in left.items()]), "Methods that were left out")


def pre(out, b, F, f, A, N, h):
    """Is there anything to gain from combining?"""
    out.tab("Before combining")
    e = np.array([(A - g)[np.isfinite(A)] for g in F])
    K = len(N)
    C = np.corrcoef(e)
    m = (e ** 2).mean(1)
    S = e @ e.T / e.shape[1]
    w = np.linalg.solve(S + 1e-9 * np.trace(S) * np.eye(K), np.ones(K))
    w /= w.sum()
    off = C[np.triu_indices(K, 1)]
    out.cards({"Methods": K, "Mean correlation of the errors": float(off.mean()), "RMSE of the best": float(np.sqrt(m.min())), "Mean RMSE": float(np.sqrt(m).mean()), "Lowest RMSE that fixed weights could reach": float(np.sqrt(max(w @ S @ w, 0)))})
    out.note("The last figure uses the outcomes themselves, so no real forecast reaches it. It shows how much room there is." + (" The errors are very alike: little can be gained." if off.mean() > .9 else ""), "info")
    out.fig(lambda: pl.heat(C, N, N, "Correlation", -1, 1, fmt=".2f", height=160 + 42 * K), "Correlation of the errors", "Combining helps most where good methods make different errors.")
    r = []
    e1 = np.array([(A - g)[:, 0] for g in F])
    ok = np.isfinite(e1).all(0)
    for i in np.argsort(m)[:5]:
        for j in np.argsort(m)[:5]:
            if i != j and ok.sum() >= 10:
                s, p = fe.encompass(e1[i][ok], e1[j][ok])
                r.append(T(f"{N[i]}, against {N[j]}", "The first contains all the second knows", s, "t", p, "The second adds information", "The second adds nothing"))
    out.tests(r, "Encompassing tests, one step ahead", "Harvey, Leybourne and Newbold (1998). When many are rejected, combine.")
    x = np.sqrt(m)
    amb = np.array([((g - F.mean(0)) ** 2)[np.isfinite(A)].mean() for g in F])
    out.table(pd.DataFrame({"Method": N, "RMSE": x, "Mean error": e.mean(1), "Distance from the mean of all (diversity)": np.sqrt(amb), "Largest correlation with another": [np.max(np.delete(C[i], i)) for i in range(K)]}), "The methods", f"Mean squared error of the mean = mean of the errors {cell(m.mean(), 3)} minus the diversity {cell(amb.mean(), 3)} (Krogh and Vedelsby 1995).", digits=3)


# ==================================================================== weights
def _o1(o, x):
    a = common(o, x)
    c = st.columns([3, 1, 1])
    a["ways"] = o.multi(c[0], "ways", "Ways to combine", list(cb_.WAYS), list(cb_.WAYS), names=cb_.WAYS)
    a["fin"] = o.sel(c[1], "fin", "Final forecast", {"auto": "The way that did best"} | cb_.WAYS)
    a["win"] = o.int(c[2], "win", "Weights from the last … dates", 0, 0, 300, help="0: from all dates.")
    if not a["ways"]:
        st.warning("Choose at least one way.")
        st.stop()
    return more(o, a)


def _c1(out, x, a, cb):
    b, E, R, left, ks, F, f, A, N = trial(x, a, lambda v: cb(.8 * v))
    tr0 = R[ks[0]][1]
    D = {}
    W = dict.fromkeys(["mean"] + a["ways"] + ([a["fin"]] if a["fin"] != "auto" else []))
    for j, h in enumerate(W):
        D[h] = cb_.combine(E, A, F, f, h, 4, a["win"])
        cb(.8 + .15 * (j + 1) / len(W))
    st0 = min(8, len(E) // 3)                                                  # the first dates only teach the weights
    q = {h: np.sqrt(np.nanmean((A - G)[st0:] ** 2)) for h, (G, _, _) in D.items()}
    ms = {k: np.sqrt(np.nanmean((A - F[i])[st0:] ** 2)) for i, k in enumerate(ks)}
    fin = min(q, key=q.get) if a["fin"] == "auto" else a["fin"]
    G, g, w = D[fin]
    tr = fc.Track(E, G, A, None, tr0.last)
    r = Fc(g, label=f"{len(ks)} methods")
    out.head()
    bk = min(ms, key=ms.get)
    out.cards({"Methods": len(ks), "Dates that teach / that judge": f"{st0} / {len(E) - st0}", "Way to combine": cb_.WAYS[fin], "Its RMSE": q[fin], "Best single method": METHODS[bk].name, "RMSE of that method": ms[bk], "RMSE of the simple mean": q["mean"]})
    forecast(out, b, r, np.maximum.accumulate(fc.conformal(g, tr.E), 1), "The intervals come from the errors of the combination in the test period (conformal prediction).", "Combination: " + cb_.WAYS[fin].lower(), a, tr)
    pre(out, b, F, f, A, N, a["step"])
    out.tab("Ways to combine")
    h_ = max(1, b.H // a["step"])
    s, p = sc.dm(sc.losses(G[st0:], A[st0:]), sc.losses(D["mean"][0][st0:], A[st0:]), h_)
    if fin != "mean":
        out.note(f"{cb_.WAYS[fin]}: RMSE {cell(q[fin], 3)}; the simple mean: {cell(q['mean'], 3)}" + (f" (Diebold and Mariano p = {p:.3f})." if np.isfinite(p) else ".") + " Weights that must be estimated often lose to the simple mean when dates are few: the forecast combination puzzle." + (" It was picked with the same dates that measure it, so its error looks a little too small." if a["fin"] == "auto" else ""), "info")
    al = {cb_.WAYS[h]: D[h][0] for h in D} | {f"{n} alone": F[i] for i, n in enumerate(N)}
    t = pd.DataFrame(rows(b, tr0, al, st0))
    gk = {cb_.WAYS[h]: n for n, v in cb_.GROUPS.items() for h in v}
    t.insert(1, "Kind", [gk.get(n, "Single method") for n in t["Forecast"]])
    m_ = np.nanmean((A - D["mean"][0])[st0:] ** 2)
    t["Gain over the simple mean, %"] = [100 * (1 - np.sqrt(np.nanmean((A - v)[st0:] ** 2) / m_)) for v in al.values()]
    t = t.sort_values("RMSE").reset_index(drop=True)
    out.table(t, "All ways and all single methods, on the dates that judge", "At every date the weights use only outcomes that were known then.", digits=3)
    u = t.iloc[::-1]
    out.fig(lambda: cp.hbars(list(u["Forecast"]), u["RMSE"].to_numpy(), "RMSE", colors=[CAT[3] if k == "Single method" else CAT[0] for k in u["Kind"]], fmt=".4g"), "Errors", "Another colour: a single method.")
    if b.H > 1:
        z = sorted(q, key=q.get)[:5]
        z = z + ["mean"] * ("mean" not in z)
        out.fig(lambda: fp.horizons([np.sqrt(np.nanmean((A - D[h][0])[st0:] ** 2, 0)) for h in z] + [np.sqrt(np.nanmean((A - F[ks.index(bk)])[st0:] ** 2, 0))], [cb_.WAYS[h] for h in z] + [METHODS[bk].name + " alone"]), "Errors by horizon")
    zz = list(D)
    LL = np.column_stack([sc.losses(D[h][0][st0:], A[st0:]) for h in zz] + [sc.losses(F[ks.index(bk)][st0:], A[st0:])])
    if len(LL) >= 8:
        p = fe.mcs(LL, 999, max(2, h_ + 1))
        i = np.argsort(-np.asarray(p))
        nz = [cb_.WAYS[h] for h in zz] + [METHODS[bk].name + " alone"]
        out.table(pd.DataFrame({"Forecast": [nz[j] for j in i], "Mean squared error": LL.mean(0)[i], "p-value": np.asarray(p)[i], "In the 90% set": ["yes" if p[j] >= .1 else "no" for j in i]}), "Model confidence set")
        tt = []
        for j, h in enumerate(zz):
            if h != "mean":
                s, p = sc.dm(LL[:, j], sc.losses(D["mean"][0][st0:], A[st0:]), h_)
                if np.isfinite(s):
                    tt.append(T(cb_.WAYS[h], "As accurate as the simple mean", s, "t", p, "Better than the mean" if s < 0 else "Worse than the mean", "No clear difference"))
        out.tests(tt, "Does anything beat the simple mean?", "Diebold and Mariano, all horizons.")
    out.tab("Weights")
    hv = [h for h in D if D[h][2] is not None and h != "mean"]
    M = np.array([D[h][2][-1] for h in hv])
    out.fig(lambda: pl.heat(100 * M, N, [cb_.WAYS[h] for h in hv], "%", -100, 100, fmt=".0f", height=140 + 26 * len(hv)), "Weights for the forecast of today, %")
    out.table(pd.DataFrame(100 * M, columns=N).assign(Way=[cb_.WAYS[h] for h in hv])[["Way"] + N], "Weights, %", digits=1)
    tl = [b.tm[e - 1] for e in E] + [b.tm[-1]]
    for h in dict.fromkeys(([fin] if fin in hv else []) + [h for h in ("nnls", "boa", "imse") if h in hv]):
        Z = D[h][2]
        out.fig(lambda Z=Z: cp.groups(tl, {n: 100 * Z[:, j] for j, n in enumerate(N)}, "Weight, %", "Forecast date", shade=None), "Weights through time: " + cb_.WAYS[h].lower(), "Unstable weights are a sign that they are hard to estimate.")
    out.tab("Forecasts")
    top = sorted(q, key=q.get)[:6]
    out.fig(lambda: fp.options(b.tm, b.y, b.xf, {n: v for n, v in zip(N, f)} | {"Combination": g}, b.name), "The single methods and the combination")
    if b.H > 1:
        out.table(pd.DataFrame({"Period": b.xl} | {cb_.WAYS[h]: D[h][1] for h in top} | {n: v for n, v in zip(N, f)}), "Forecasts of the best ways and of each method", digits=3)
    out.fig(lambda: cumul([np.nanmean((A - v)[st0:] ** 2, 1) for v in [G, D["mean"][0]] + [F[ks.index(bk)]]], tl[st0:-1], ["", "The simple mean", METHODS[bk].name]), "Where the combination gains", "Sum of the squared errors of the combination minus those of the other forecast. Falling: the combination gains.")
    lost(out, left)
    before(out, b)


REF1 = "Bates and Granger (1969); Granger and Ramanathan (1984); Timmermann (2006); Cesa-Bianchi and Lugosi (2006); Diebold and Shin (2019); Wang, Hyndman, Li and Kang (2023)"
page("combo", "Combination of forecasts", "join_full", "25 ways to weigh several forecasts, tested on past dates", "Joins the forecasts of several methods. Weights come from past errors, regressions or online learning; at every date only known outcomes count.", REF1, "R: ForecastComb, opera, forecastHybrid", "sales", _o1, _c1, "Combine", also=tuple(EX))


# ==================================================================== distributions
def _o2(o, x):
    a = common(o, x, 30, "Methods whose distributions are joined")
    c = st.columns(3)
    a["pool"] = o.sel(c[0], "pool", "Final pool", {"auto": "The pool that did best"} | cb_.POOL)
    a["w"] = o.sel(c[1], "w", "Final weights", {"auto": "The weights that did best"} | cb_.WT)
    a["min"] = o.int(c[2], "min", "Past cases before weights are estimated", 10, 4, 200)
    return more(o, a)


def _c2(out, x, a, cb):
    b, E, R, left, ks, F, f, A, N = trial(x, a, lambda v: cb(.6 * v))
    K, O, H = F.shape
    QT = []
    for k in ks:                                                               # distributions at past dates: of the model, or from errors known then
        tr = R[k][1]
        QT.append(tr.Q if tr.Q is not None else fc.pastq(tr))
    QT = np.array(QT)
    now = np.array([np.maximum.accumulate(R[k][0].quant() if R[k][0].quant() is not None else fc.conformal(R[k][0].mean, R[k][1].E), 1) for k in ks])
    ok = np.isfinite(QT).all((0, 3)) & np.isfinite(A)
    i0 = np.flatnonzero(ok.any(1))
    if len(i0) < 6:
        raise ModelError("Too few dates with distributions. Raise the number of past forecast dates.")
    ts = E[:, None] + np.arange(1, H + 1)
    combos = [(p, w) for p in cb_.POOL for w in cb_.WT if not (p == "med" and w != "eq")]
    G = {c: np.full((O, H, len(TAUS)), np.nan) for c in combos}
    WW = {w: np.full((O + 1, K), 1 / K) for w in cb_.WT}
    sd = np.nanstd(A - F.mean(0), 0)
    sd = np.where(sd > 0, sd, 1)
    ab = {}
    for i in list(i0) + [O]:
        kn = ok & (ts <= (E[i] if i < O else 10 ** 9))
        u, h = np.nonzero(kn)
        if len(u) >= a["min"]:
            c0 = F[:, u, h].mean(0)
            Qk, yk = (QT[:, u, h] - c0[None, :, None]) / sd[h][None, :, None], (A[u, h] - c0) / sd[h]
            for w in cb_.WT:
                WW[w][i] = cb_.dweights(Qk, yk, w)
        for w in cb_.WT:
            past = [cb_.pit_of(G["lin", w][p_, q_], A[p_, q_]) for p_, q_ in zip(u, h) if np.isfinite(G["lin", w][p_, q_, 0])]
            ab[w] = cb_.beta_ab(np.array(past))
            if i < O:
                for j in np.flatnonzero(ok[i]):
                    for p in cb_.POOL:
                        if (p, w) in G:
                            G[p, w][i, j] = cb_.pool(QT[:, i, j], WW[w][i], p, ab[w])
        cb(.6 + .35 * (min(i, O) + 1) / (O + 1))
    nm = lambda c: cb_.POOL[c[0]] + ("" if c[0] == "med" else ", weights: " + cb_.WT[c[1]].lower())
    D = {nm(c): G[c] for c in combos} | {n + " alone": np.where(ok[None, :, :, None], QT, np.nan)[j] for j, n in enumerate(N)}
    cut = i0[min(len(i0) // 4, 6)]
    AA = np.where(ok, A, np.nan)
    sa, sb = sc.basis(b.y, b.s, E[cut:])
    S = {n: sc.density(q[cut:], AA[cut:], sa, a["level"]) for n, q in D.items()}
    ls = {}
    for n, q in D.items():
        z = [np.log(cb_.dens_at(q[i, j], A[i, j])) for i, j in zip(*np.nonzero(ok)) if i >= cut and np.isfinite(q[i, j, 0])]
        ls[n] = float(np.mean(z))
    crps = {c: S[nm(c)]["CRPS"] for c in combos}
    cc = {c: v for c, v in crps.items() if (a["pool"] in ("auto", c[0])) and (a["w"] in ("auto", c[1]) or c[0] == "med")}
    fin = min(cc or crps, key=(cc or crps).get)
    Qn = np.array([cb_.pool(now[:, h], WW[fin[1]][O], fin[0], ab[fin[1]]) for h in range(H)])
    mean = np.trapezoid(Qn, TAUS, axis=1) + Qn[:, 0] * TAUS[0] + Qn[:, -1] * (1 - TAUS[-1])
    out.head()
    si = {n: S[n + " alone"]["CRPS"] for n in N}
    bk = min(si, key=si.get)
    out.cards({"Methods": K, "Dates that judge": O - cut, "Pool": cb_.POOL[fin[0]], "Weights": cb_.WT[fin[1]], "Its CRPS": crps[fin], "Best single method": bk, "CRPS of that method": si[bk]})
    tr = fc.Track(E, F.mean(0), A, None, R[ks[0]][1].last)
    forecast(out, b, Fc(mean, q=Qn, label=f"{K} methods"), Qn, "The distribution is the pool.", nm(fin), a, tr)
    pre(out, b, F, f, A, N, a["step"])
    out.tab("Pools")
    (out.good if crps[fin] < si[bk] else out.bad)(f"The pool has a CRPS of {cell(crps[fin], 3)}; the best single distribution, {bk}, has {cell(si[bk], 3)}.")
    t = pd.DataFrame([{"Distribution": n} | S[n] | {"Log score": ls[n]} for n in D]).sort_values("CRPS").reset_index(drop=True)
    out.table(t, "Criteria of the distributions, on the dates that judge", "CRPS: smaller is better. Log score: larger is better. Coverage should be near the level.", digits=3)
    u = t.iloc[::-1]
    out.fig(lambda: cp.hbars(list(u["Distribution"]), u["CRPS"].to_numpy(), "CRPS", colors=[CAT[3] if n.endswith("alone") else CAT[0] for n in u["Distribution"]], fmt=".4g"), "CRPS of the pools and of the single methods")
    l, cv = sc.coverages(D[nm(fin)][cut:], AA[cut:])
    z = sc.pit(D[nm(fin)][cut:], AA[cut:])
    out.fig(lambda: fp.calibration(l, cv, z), "Calibration of the pool", "Left: the line should follow the diagonal. Right: the bars should have the same height.")
    out.table(pd.DataFrame([{"Distribution": n} | {f"{v:.0f}%": c for v, c in zip(*sc.coverages(D[n][cut:], AA[cut:]))} for n in [nm(fin), nm(("lin", "eq")), nm(("vin", "eq")), bk + " alone"]]).drop_duplicates(), "Observed coverage by level, %", digits=1)
    pc = {n: np.nanmean(cb_.pin(D[n][cut:], AA[cut:]), 1) for n in D}
    rr = []
    for n in list(t["Distribution"][:6]):
        for m in (nm(("lin", "eq")), bk + " alone"):
            if n != m:
                s, p = sc.dm(pc[n], pc[m], max(1, H // a["step"]))
                if np.isfinite(s):
                    rr.append(T(f"{n}, against {m[:1].lower() + m[1:]}", "Equal CRPS", s, "t", p, "Better" if s < 0 else "Worse", "No clear difference"))
    out.tests(rr, "Diebold and Mariano tests on the CRPS")
    out.tab("Weights")
    out.table(pd.DataFrame([{"Weights": cb_.WT[w]} | dict(zip(N, 100 * WW[w][-1])) | {"Beta transformation, α": ab[w][0], "β": ab[w][1]} for w in cb_.WT]), "Weights for today, %", "α and β above 1 make the pool sharper, below 1 wider.", digits=2)
    tl = [b.tm[e - 1] for e in E] + [b.tm[-1]]
    for w in ("log", "opt", "crps"):
        Z = WW[w]
        out.fig(lambda Z=Z: cp.groups(tl, {n: 100 * Z[:, j] for j, n in enumerate(N)}, "Weight, %", "Forecast date", shade=None), "Weights through time: " + cb_.WT[w].lower())
    out.tab("Distributions")
    for h in dict.fromkeys([0, H - 1]):
        g = cb_.grid(np.vstack([now[:, h], Qn[h][None]]))
        dn = lambda q: np.maximum(np.gradient(np.convolve(np.pad(cb_._cdf(q, g), 6, mode="edge"), np.ones(13) / 13, "valid"), g), 0)
        out.fig(lambda h=h, g=g, dn=dn: cp.groups(g, {n: dn(now[j, h]) for j, n in enumerate(N)} | {"The pool": dn(Qn[h])}, "Density", b.name, shade=None, markers=False), f"Distributions for {b.xl[h]}")
    lost(out, left)
    before(out, b)


page("density", "Pools of distributions", "blur_on", "Linear, logarithmic, quantile and beta pools with four kinds of weights", "Joins whole distributions, not only points. Weights are learned from past log scores or CRPS.", "Hall and Mitchell (2007); Geweke and Amisano (2011); Ranjan and Gneiting (2010); Lichtendahl, Grushka-Cockayne and Winkler (2013); Conflitti, De Mol and Giannone (2015)", "R: scoringRules, scoringutils", "sales", _o2, _c2, "Join the distributions", also=tuple(EX))


# ==================================================================== stacking
META = {"nnls": "Positive weights that sum to one", "ridge": "Ridge regression", "lasso": "Lasso", "rf": "Random forest", "gbm": "Gradient boosting", "lgbm": "LightGBM", "svr": "Support vector regression", "mlp": "Small neural network"}


def _o3(o, x):
    a = common(o, x, 48, "First level: methods")
    c = st.columns([2, 1, 1, 1])
    a["meta"] = o.multi(c[0], "meta", "Second level: learners to compare", list(META), list(META), names=META)
    a["fin"] = o.sel(c[1], "fin", "Final learner", {"auto": "The one that did best"} | META)
    a["feat"] = o.tog(c[2], "feat", "Also horizon, season and last level", True, help="The learner can then trust one method at short horizons and another at long ones.")
    a["first"] = o.int(c[3], "first", "Dates before the first learning", 16, 6, 300)
    if not a["meta"]:
        st.warning("Choose at least one learner.")
        st.stop()
    return more(o, a)


def _meta(k, X, y, seed):
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    if k == "ridge":
        from sklearn.linear_model import RidgeCV
        m = make_pipeline(StandardScaler(), RidgeCV(np.geomspace(.01, 1000, 12)))
    elif k == "lasso":
        from sklearn.linear_model import LassoCV
        m = make_pipeline(StandardScaler(), LassoCV(cv=5, max_iter=5000))
    elif k == "rf":
        from sklearn.ensemble import RandomForestRegressor
        m = RandomForestRegressor(200, min_samples_leaf=5, max_features=.5, random_state=seed, n_jobs=2)
    elif k == "gbm":
        from sklearn.ensemble import GradientBoostingRegressor
        m = GradientBoostingRegressor(n_estimators=120, max_depth=2, learning_rate=.05, subsample=.7, min_samples_leaf=5, random_state=seed)
    elif k == "lgbm":
        from lightgbm import LGBMRegressor
        m = LGBMRegressor(n_estimators=120, num_leaves=7, learning_rate=.05, min_child_samples=8, subsample=.7, subsample_freq=1, random_state=seed, n_jobs=2, verbose=-1)
    elif k == "svr":
        from sklearn.svm import SVR
        m = make_pipeline(StandardScaler(), SVR(C=1., epsilon=.1))
    else:
        from sklearn.neural_network import MLPRegressor
        m = make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(16,), alpha=1., max_iter=600, random_state=seed))
    return m.fit(X, y)


def _c3(out, x, a, cb):
    b, E, R, left, ks, F, f, A, N = trial(x, a, lambda v: cb(.6 * v))
    K, O, H = F.shape
    if a["first"] > O - 5:
        a["first"] = max(6, O // 2)
        out.note(f"The learners start after {a['first']} dates, because only {O} dates are available.", "info")
    last = R[ks[0]][1].last
    sd = np.nanstd(A - F.mean(0)) or 1.
    s = b.s

    def feats(G, l, e, h):
        """Methods as distances from their mean; the target is the distance of the outcome from that mean."""
        c = G.mean(0)
        Z = [(G - c).T / sd]
        if a["feat"]:
            Z += [((c - l) / sd)[:, None], (h[:, None] + 1) / H, G.std(0)[:, None] / sd] + ([np.sin(2 * np.pi * (e + h) / s)[:, None], np.cos(2 * np.pi * (e + h) / s)[:, None]] if s > 1 else [])
        return np.hstack(Z), c
    u, h = np.nonzero(np.isfinite(A))
    X, c = feats(F[:, u, h], last[u], E[u], h)
    y = (A[u, h] - c) / sd
    t = E[u] + h + 1
    hh = np.arange(H)
    Xn, cn = feats(f, np.full(H, b.y[-1]), np.full(H, len(b.y)), hh)
    fn = [f"{n}, distance from the mean" for n in N] + (["Mean forecast minus last value", "Horizon", "Disagreement"] + (["Season, sin", "Season, cos"] if s > 1 else []) if a["feat"] else [])
    P = {k: np.full((O, H), np.nan) for k in a["meta"]}
    now, mod = {}, {}
    every = max(1, (O - a["first"]) // 12)
    for j, k in enumerate(a["meta"]):
        for i in range(a["first"], O + 1):
            kn = t <= (E[i] if i < O else 10 ** 9)
            if kn.sum() < 12:
                continue
            if k == "nnls":
                w = cb_._batch("nnls", F[:, u, h][:, kn].T, A[u, h][kn], t[kn], K)[1]
                g = (lambda G, w=w: w @ G)
                if i < O:
                    P[k][i] = g(F[:, i])
                else:
                    now[k], mod[k] = g(f), w
                continue
            if (i - a["first"]) % every == 0 or i == O:
                m = _meta(k, X[kn], y[kn], a["seed"])
            if i < O:
                Q, c_ = feats(F[:, i], np.full(H, last[i]), np.full(H, E[i]), hh)
                P[k][i] = c_ + sd * np.clip(m.predict(Q), -4, 4)
            else:
                now[k], mod[k] = cn + sd * np.clip(m.predict(Xn), -4, 4), m
        cb(.6 + .35 * (j + 1) / len(a["meta"]))
    ev = np.arange(O) >= a["first"]
    for k in P:
        ev &= np.isfinite(P[k]).all(1)
    ev = np.flatnonzero(ev)
    if len(ev) < 4:
        raise ModelError("Too few dates are left to judge the learners. Raise the number of past forecast dates.")
    rm = lambda G: np.sqrt(np.nanmean((A - G)[ev] ** 2))
    q = {k: rm(P[k]) for k in P}
    fin = min(q, key=q.get) if a["fin"] == "auto" or a["fin"] not in q else a["fin"]
    tr0 = R[ks[0]][1]
    tr = fc.Track(E[ev], P[fin][ev], A[ev], None, last[ev])
    out.head()
    ms = {n: rm(F[i]) for i, n in enumerate(N)}
    bk = min(ms, key=ms.get)
    mm = rm(F.mean(0))
    out.cards({"First level": f"{K} methods", "Second level": META[fin], "Dates that judge": len(ev), "RMSE of the stack": q[fin], "RMSE of the simple mean": mm, "Best single method": bk, "Its RMSE": ms[bk]})
    forecast(out, b, Fc(now[fin], label=f"{K} methods"), np.maximum.accumulate(fc.conformal(now[fin], tr.E), 1), "The intervals come from the errors of the stack in the test period (conformal prediction).", "Stacking: " + META[fin].lower(), a, tr)
    pre(out, b, F, f, A, N, a["step"])
    out.tab("Stacking")
    (out.good if q[fin] < min(mm, ms[bk]) else out.bad)(f"The stack has an RMSE of {cell(q[fin], 3)}, the simple mean {cell(mm, 3)}, the best single method {cell(ms[bk], 3)}." + ("" if q[fin] < min(mm, ms[bk]) else " Here the second level does not pay: use the mean or the single method."))
    al = {META[k]: P[k] for k in P} | {"Simple mean": F.mean(0), "Median": np.median(F, 0)} | {n + " alone": F[i] for i, n in enumerate(N)}
    sa, sb = sc.basis(b.y, b.s, E[ev])
    tb = pd.DataFrame([{"Forecast": n} | {z: v for z, v in sc.point(G[ev], A[ev], last[ev], sa, sb).items() if z in ("RMSE", "MAE", "MASE", "Symmetric MAPE, %", "Theil U2", "Right direction, %")} for n, G in al.items()]).sort_values("RMSE").reset_index(drop=True)
    out.table(tb, "Criteria on the dates that judge", f"The learners are estimated again {'at each date' if every == 1 else f'every {every} dates'}, with outcomes known then.", digits=3)
    v = tb.iloc[::-1]
    out.fig(lambda: cp.hbars(list(v["Forecast"]), v["RMSE"].to_numpy(), "RMSE", colors=[CAT[0] if n in META.values() else CAT[3] for n in v["Forecast"]], fmt=".4g"), "Errors", "Another colour: without a second level.")
    if H > 1:
        z = sorted(P, key=q.get)[:4]
        out.fig(lambda: fp.horizons([np.sqrt(np.nanmean((A - G)[ev] ** 2, 0)) for G in [P[k] for k in z] + [F.mean(0), F[N.index(bk)]]], [META[k] for k in z] + ["Simple mean", bk + " alone"]), "Errors by horizon")
    rr = []
    for k in P:
        for n, G in (("the simple mean", F.mean(0)), (bk, F[N.index(bk)])):
            s_, p = sc.dm(sc.losses(P[k][ev], A[ev]), sc.losses(G[ev], A[ev]), max(1, H // a["step"]))
            if np.isfinite(s_):
                rr.append(T(f"{META[k]}, against {n}", "Equal accuracy", s_, "t", p, "The stack is better" if s_ < 0 else "The stack is worse", "No clear difference"))
    out.tests(rr, "Diebold and Mariano tests")
    if len(ev) >= 8:
        nz = list(al)
        LL = np.column_stack([sc.losses(G[ev], A[ev]) for G in al.values()])
        p = np.asarray(fe.mcs(LL, 999, max(2, H // a["step"] + 1)))
        i = np.argsort(-p)
        out.table(pd.DataFrame({"Forecast": [nz[j] for j in i], "Mean squared error": LL.mean(0)[i], "p-value": p[i], "In the 90% set": ["yes" if p[j] >= .1 else "no" for j in i]}), "Model confidence set")
    out.tab("What the learner uses")
    if fin == "nnls":
        out.table(pd.DataFrame({"Method": N, "Weight, %": 100 * mod[fin]}), "Weights", digits=1)
    fl = fin if fin != "nnls" else next((k for k in P if k != "nnls"), None)
    if fl:
        rg = np.random.default_rng(1)
        m = mod[fl]
        b0 = ((y - m.predict(X)) ** 2).mean()
        im = []
        for j in range(X.shape[1]):
            v_ = []
            for _ in range(5):
                Z = X.copy()
                Z[:, j] = rg.permutation(Z[:, j])
                v_.append(((y - m.predict(Z)) ** 2).mean() - b0)
            im.append(100 * np.mean(v_) / max(b0, 1e-12))
        o_ = np.argsort(im)
        out.fig(lambda: cp.hbars([fn[j] for j in o_], np.array(im)[o_], "Rise of the squared error, %", fmt=".1f"), f"Importance of each input: {META[fl].lower()}", "An input is shuffled; the more the error rises, the more the learner relies on it.")
    out.fig(lambda: fp.options(b.tm, b.y, b.xf, {n: g for n, g in zip(N, f)} | {"The stack": now[fin]}, b.name), "First level and second level")
    out.table(pd.DataFrame({"Period": b.xl} | {META[k]: now[k] for k in now} | {n: g for n, g in zip(N, f)}), "Forecasts", digits=3)
    lost(out, left)
    before(out, b)


page("stacking", "Stacking", "stacks", "A learner decides how to use the forecasts of other methods", "The forecasts of the first level become the inputs of a learner. All learning is done with outcomes known at each date.", "Wolpert (1992); Breiman (1996); van der Laan, Polley and Hubbard (2007)", "R: SuperLearner; Python: StackingRegressor", "sales", _o3, _c3, "Stack", also=tuple(EX))


# ==================================================================== FFORMA
PM = {"naive": "Naive", "snaive": "Seasonal naive", "drift": "Random walk with drift", "mean": "Mean", "ses": "Simple exponential smoothing", "theta": "Theta", "holt": "Holt, damped", "hw": "Holt-Winters", "ar": "Autoregression", "ets": "ETS (slow)", "autoarima": "Automatic ARIMA (slow)", "tbats": "TBATS (slow)"}


def _o4(o, x):
    a = data_opts(o, x, "sales", 0, False, None, "sales")
    c = st.columns([3, 1, 1])
    dv = ["naive", "drift", "ses", "theta", "holt", "ar"] + (["snaive", "hw"] if a["s"] > 1 else [])
    a["keys"] = o.multi(c[0], "pool", "Methods of the pool", [k for k in PM if a["s"] > 1 or k not in ("snaive", "hw")], dv, names=PM)
    a["nsim"] = o.int(c[1], "nsim", "Simulated series for learning", 200, 0, 3000, help="More series, better weights, more time.")
    a["k"] = o.int(c[2], "k", "Past forecast dates", 16, 6, 200)
    c = st.columns(4)
    a["trees"] = o.int(c[0], "trees", "Trees", 100, 20, 1000, None, 10)
    a["others"] = o.tog(c[1], "others", "Learn also from the other series of the file", True)
    a["level"] = o.sel(c[2], "level", "Interval level, %", [80, 90, 95, 99], index=2)
    a["seed"] = o.int(c[3], "seed", "Random seed", 1, 0, 2 ** 31 - 1)
    a["thr"] = None
    if len(a["keys"]) < 2:
        st.warning("Choose at least two methods.")
        st.stop()
    return a


def _c4(out, x, a, cb):
    b = Box(x, a)
    y, H, s, ks = b.y, b.H, b.s, a["keys"]
    O = [v for v in (x.df[q].dropna().to_numpy(float) for q in x.vars if q != a["y"]) if len(v) > 40 and np.ptp(v) > 0 and len(np.unique(v)) > 10] if a["others"] else []
    E = fc.origins(len(y), H, a["k"], 1, max(3 * s, 20))
    cut = E[0]                                                                 # learning stops before the test dates
    w, V, imp, X = cb_.fforma(y[:cut] if cut > 40 else y, H, s, ks, [v[:cut] for v in O], a["nsim"], a["seed"], a["trees"], lambda v: cb(.7 * v))
    F = np.array([cb_.pool_methods(y[:e], H, s, ks) for e in E]).transpose(1, 0, 2)
    W = np.array([w(y[:e]) for e in E] + [w(y)])
    f = cb_.pool_methods(y, H, s, ks)
    A = np.array([np.r_[y[e:e + H], np.full(max(0, e + H - len(y)), np.nan)] for e in E])
    G, g = np.einsum("ok,koh->oh", W[:-1], F), W[-1] @ f
    tr = fc.Track(E, G, A, None, y[E - 1])
    cb(.9)
    N = [PM[k].replace(" (slow)", "") for k in ks]
    out.head()
    rm = lambda Z: float(np.sqrt(np.nanmean((A - Z) ** 2)))
    si = {n: rm(F[i]) for i, n in enumerate(N)}
    bk = min(si, key=si.get)
    out.cards({"Methods": len(ks), "Learning cases": V["n"], "RMSE of FFORMA": rm(G), "RMSE of the simple mean": rm(F.mean(0)), "Best single method": bk, "Its RMSE": si[bk]})
    r = Fc(g, label=f"{len(ks)} methods")
    forecast(out, b, r, np.maximum.accumulate(fc.conformal(g, tr.E), 1), "The intervals come from the errors of the test period (conformal prediction).", "FFORMA", a, tr)
    out.tab("Weights and test")
    top = np.argsort(-W[-1])
    out.good(f"For this series the learner trusts {N[top[0]]} most ({100 * W[-1][top[0]]:.0f}%), then {N[top[1]]} ({100 * W[-1][top[1]]:.0f}%).")
    out.fig(lambda: cp.hbars([N[i] for i in top[::-1]], 100 * W[-1][top[::-1]], "Weight, %", fmt=".1f"), "Weights for the forecast of today")
    al = {"FFORMA": G, "Simple mean": F.mean(0), "Median": np.median(F, 0)} | {n: F[i] for i, n in enumerate(N)}
    tb = pd.DataFrame(rows(b, tr, al)).sort_values("RMSE").reset_index(drop=True)
    out.table(tb, "Criteria at the past dates", "The learner never saw these dates.", digits=3)
    if H > 1:
        out.fig(lambda: fp.horizons([np.sqrt(np.nanmean((A - v) ** 2, 0)) for v in al.values()], list(al)), "Errors by horizon")
    rr = []
    for n, v in al.items():
        if n != "FFORMA":
            s_, p = sc.dm(sc.losses(G, A), sc.losses(v, A), max(1, H))
            if np.isfinite(s_):
                rr.append(T(f"Against {n}", "Equal accuracy", s_, "t", p, "FFORMA better" if s_ < 0 else f"{n} better", "No clear difference"))
    out.tests(rr, "Diebold and Mariano tests")
    out.fig(lambda: cp.groups([b.tm[e - 1] for e in E] + [b.tm[-1]], {n: 100 * W[:, j] for j, n in enumerate(N)}, "Weight, %", "Forecast date", shade=None), "Weights through time")
    out.tab("How it learned")
    out.table(pd.DataFrame([["Cases from this series", V["src"]["own"]], ["Cases from the other series of the file", V["src"]["other"]], ["Simulated series", V["src"]["sim"]], ["Trees kept", V["rounds"]], ["Loss of FFORMA on held-out cases", f"{V['fforma']:.3f}"], ["Loss of the simple mean", f"{V['mean']:.3f}"], ["Loss of the method that is best on average", f"{V['best']:.3f}"], ["Loss when the best method is always known", f"{V['oracle']:.3f}"]], columns=["Item", "Value"]).astype(str), "Learning", "Loss: absolute error over that of the seasonal naive forecast. In the M4 competition the learner was trained on 100,000 series; here the simulated series take their place.")
    out.fig(lambda: cp.curve(np.array(V["curve"][0]), np.array(V["curve"][1]), xtitle="Trees", ytitle="Loss on held-out cases", markers=True), "Learning curve")
    o_ = np.argsort(imp)
    out.fig(lambda: cp.hbars([cb_.FEAT[j] for j in o_], 100 * imp[o_], "Share of the gain, %", fmt=".1f"), "Features that decide the weights")
    z = cb_.features(y, s)
    out.table(pd.DataFrame({"Feature": cb_.FEAT, "This series": z, "Percentile among the learning cases, %": [100 * (X[:, j] <= z[j]).mean() for j in range(len(z))], "Importance, %": 100 * imp}), "Features of the series", "A series far outside the learning cases (0 or 100%) gets less reliable weights.", digits=3)
    before(out, b)


page("fforma", "FFORMA: weights from the features of the series", "psychology_alt", "Boosting reads the features of a series and gives each method its weight", "Second place in the M4 competition. A learner is trained on many series to foresee which method will err least, given trend, season, memory and noise.", "Montero-Manso, Athanasopoulos, Hyndman and Talagala (2020); Kang, Hyndman and Li (2020)", "R: M4metalearning, tsfeatures, gratis", "sales", _o4, _c4, "Learn the weights", also=tuple(EX))
