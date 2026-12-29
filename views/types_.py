"""Types of forecast, first part: strategies, windows, intervals and bands, quantiles."""
import time
import numpy as np
import pandas as pd
import streamlit as st
from scipy import stats
from engine import fc, fceval as fe, kinds as kd, pretest, score as sc
from engine.base import ModelError
from engine.fc import TAUS, Fc
from ui import cp, fp, plots as pl
from ui.colors import CAT
from ui.report import cell
from .frame import Box, before, cumul, data_opts, forecast
from .page import EX, T, page

ALL = tuple(EX)
LV = [80, 90, 95, 99]


def picks(s, first="theta"):
    return {first: kd.QUICK[first]} | {k: v for k, v in kd.QUICK.items() if k != first and (s > 1 or k not in ("hw", "snaive"))}


def crit(out, b, E, A, D, a, title="Criteria on the same dates", note="", ref=None):
    """Table, bars, horizons and tests for forecasts D: name -> dates x horizons."""
    sa, sb = sc.basis(b.y, b.s, E)
    last = b.y[np.asarray(E) - 1]
    t = pd.DataFrame([{"Forecast": n} | {k: v for k, v in sc.point(F, A, last, sa, sb).items() if k in ("RMSE", "MAE", "MASE", "Symmetric MAPE, %", "Theil U2", "Right direction, %", "Mean error")} for n, F in D.items()]).sort_values("RMSE").reset_index(drop=True)
    out.table(t, title, note, digits=3)
    u = t.iloc[::-1]
    out.fig(lambda: cp.hbars(list(u["Forecast"]), u["RMSE"].to_numpy(), "RMSE", fmt=".4g"), "Errors")
    H = A.shape[1]
    if H > 1:
        z = list(t["Forecast"][:8])
        out.fig(lambda: fp.horizons([np.sqrt(np.nanmean((A - D[n]) ** 2, 0)) for n in z], z), "Size of the errors by horizon")
    r = ref or t["Forecast"][0]
    rows = []
    for n in t["Forecast"]:
        if n != r:
            s, p = sc.dm(sc.losses(D[r], A), sc.losses(D[n], A), max(1, H // a.get("step", 1)))
            if np.isfinite(s):
                rows.append(T(f"{r}, against {n}", "Equal accuracy", s, "t", p, f"{r if s < 0 else n} better", "No clear difference"))
    out.tests(rows, "Diebold and Mariano tests, all horizons together")
    if len(E) >= 8 and len(D) > 2:
        L = np.column_stack([sc.losses(F, A) for F in D.values()])
        p = np.asarray(fe.mcs(L, 999, max(2, H // a.get("step", 1) + 1)))
        i = np.argsort(-p)
        N = list(D)
        out.table(pd.DataFrame({"Forecast": [N[j] for j in i], "Mean squared error": L.mean(0)[i], "p-value": p[i], "In the 90% set": ["yes" if p[j] >= .1 else "no" for j in i]}), "Model confidence set")
    return t


# ==================================================================== strategies
def _o1(o, x):
    a = data_opts(o, x, "sales", 0, False, None, "sales")
    c = st.columns([2, 1, 1, 1])
    a["how"] = o.multi(c[0], "how", "Strategies", list(kd.STR), list(kd.STR), names=kd.STR)
    a["base"] = o.sel(c[1], "base", "Learner", kd.BASE)
    a["L"] = o.int(c[2], "L", "Lags", 0, 0, 120, "0: one season and one more, or 6")
    a["k"] = o.int(c[3], "k", "Past forecast dates", 20, 6, 200)
    c = st.columns(4)
    a["blk"] = o.int(c[0], "blk", "Block length of DIRMO", 3, 1, 60)
    a["all"] = o.tog(c[1], "all", "Compare the learners as well", False)
    a["level"] = o.sel(c[2], "level", "Interval level, %", LV, index=2)
    a["seed"] = o.int(c[3], "seed", "Random seed", 1, 0, 2 ** 31 - 1)
    a["thr"], a["step"] = None, 1
    if len(a["how"]) < 1:
        st.warning("Choose at least one strategy.")
        st.stop()
    return a


def _c1(out, x, a, cb):
    b = Box(x, a)
    y, H, s = b.y, b.H, b.s
    n = len(y)
    L = a["L"] or (s + 1 if s > 1 and n > 5 * s else 6)
    if H < 2:
        raise ModelError("With one period ahead all strategies are the same. Choose a longer horizon.")
    E = fc.origins(n, H, a["k"], 1, max(L + H + 25, n // 3))
    A = np.array([np.r_[y[e:e + H], np.full(max(0, e + H - n), np.nan)] for e in E])
    bs = list(kd.BASE) if a["all"] else [a["base"]]
    D, G, info = {}, {}, []
    tot = len(bs) * len(a["how"])
    for j, (k, h) in enumerate([(k, h) for k in bs for h in a["how"]]):
        t0 = time.time()
        q = kd.STR[h] + (", " + kd.BASE[k].lower() if a["all"] else "")
        S = kd.Strat(y, H, L, s, k, a["seed"])
        G[q] = S.run(h, a["blk"])
        info.append({"Strategy": q, "Models estimated": S.models, "Cases of the first model": S.cases[0], "Cases of the last model": S.cases[-1], "Seconds for one forecast": time.time() - t0})
        D[q] = np.array([kd.Strat(y[:e], H, L, s, k, a["seed"]).run(h, a["blk"]) for e in E])
        cb((j + 1) / tot * .9)
    rm = {q: float(np.sqrt(np.nanmean((A - F) ** 2))) for q, F in D.items()}
    w = min(rm, key=rm.get)
    tr = fc.Track(E, D[w], A, None, y[E - 1])
    out.head()
    out.cards({"Learner": kd.BASE[a["base"]] if not a["all"] else "All", "Lags": L, "Best strategy": w, "Its RMSE": rm[w], "RMSE of the last": max(rm.values())})
    forecast(out, b, Fc(G[w], label=f"{L} lags"), fc.conformal(G[w], tr.E), "The intervals come from the errors of the test period (conformal prediction).", w, a, tr)
    out.tab("Strategies")
    D |= {"Naive": fc.rivals(tr, y, s, ["naive"])["naive"]} | ({"Seasonal naive": fc.rivals(tr, y, s, ["snaive"])["snaive"]} if s > 1 else {})
    crit(out, b, E, A, D, a)
    out.table(pd.DataFrame(info), "What each strategy needs", "Recursive: one model, but its errors feed the next steps. Direct: unbiased at each horizon, but fewer cases and no link between horizons.", digits=2)
    bi = [{"Strategy": q} | {f"h = {h + 1}": float(np.nanmean((A - D[q])[:, h])) for h in np.unique(np.linspace(0, H - 1, min(H, 6)).astype(int))} for q in G]
    out.table(pd.DataFrame(bi), "Mean error by horizon", "A mean error that grows with the horizon is the sign of the bias of the recursive strategy.", digits=3)
    if H > 2:
        out.table(pd.DataFrame([{"Strategy": q, "Roughness of the forecast path": float(np.mean(np.abs(np.diff(np.diff(np.column_stack([y[E - 1], D[q]]), axis=1), axis=1)))), "Roughness of the data": float(np.nanmean(np.abs(np.diff(np.diff(np.column_stack([y[E - 1], A]), axis=1), axis=1))))} for q in G]), "Smoothness of the paths", "Direct forecasts may jump from one horizon to the next, because each has its own model.", digits=3)
    out.fig(lambda: fp.options(b.tm, b.y, b.xf, dict(list(G.items())[:8]), b.name), "The forecasts of the strategies")
    before(out, b)


page("strategies", "Several periods ahead: seven strategies", "alt_route", "Recursive, direct, DirRec, MIMO, DIRMO, rectify and their mean, with any learner", "A model that looks one period ahead can be used for many periods in several ways. The page compares them on the same past dates.", "Taieb, Bontempi, Atiya and Sorjamaa (2012); Taieb and Hyndman (2014); Marcellino, Stock and Watson (2006)", "Python: skforecast, sktime", "sales", _o1, _c1, "Compare the strategies", also=ALL)


# ==================================================================== rolling, recursive, fixed
def _o2(o, x):
    a = data_opts(o, x, "macro", 0, False, 4, "inflation")
    n = int(x.df[a["y"]].notna().sum())
    c = st.columns([1.4, 2, 1, 1])
    a["m"] = o.sel(c[0], "m", "Method", picks(a["s"], "ar"))
    ws = sorted({max(12, int(n * f)) for f in (.15, .25, .4, .6)})
    t = o.text(c[1], "wins", "Lengths of the moving window", " ".join(map(str, ws)))
    a["k"] = o.int(c[2], "k", "Past forecast dates", min(60, max(12, n // 3)), 10, 500)
    a["ref"] = o.int(c[3], "ref", "Fixed scheme: estimate again every …", 12, 1, 500, help="Periods between two estimations.")
    c = st.columns(4)
    a["level"] = o.sel(c[0], "level", "Interval level, %", LV, index=2)
    a["seed"] = 1
    a["thr"], a["step"] = None, 1
    try:
        a["wins"] = sorted({int(v) for v in t.replace(",", " ").split()})
    except ValueError:
        st.error("Window lengths must be whole numbers.")
        st.stop()
    a["wins"] = [w for w in a["wins"] if 10 <= w < n]
    if not a["wins"]:
        st.warning("Give at least one window of 10 or more periods.")
        st.stop()
    return a


def _fluct(d, w):
    """Giacomini and Rossi (2010): test of equal accuracy inside a moving window of dates."""
    n = len(d)
    s = np.sqrt(fe._lrv(d, max(1, int(n ** .25)))) or np.nan
    return np.array([np.sum(d[i - w:i]) / (s * np.sqrt(w)) for i in range(w, n + 1)])


CVGR = {.1: 3.393, .2: 3.179, .3: 3.012, .4: 2.890, .5: 2.779, .6: 2.634, .7: 2.560, .8: 2.433, .9: 2.248}


def _c2(out, x, a, cb):
    b = Box(x, a)
    y, H, s, m = b.y, b.H, b.s, a["m"]
    n = len(y)
    E = fc.origins(n, H, a["k"], 1, max(a["wins"][0], 3 * s, 20))
    ws = [w for w in a["wins"] if w <= E[0]]
    if len(ws) < len(a["wins"]):
        out.note(f"Windows longer than {E[0]} periods were left out: they do not fit before the first forecast date.", "info")
    D, tot = {}, len(ws) + 2
    tr = kd.roll(m, y, H, s, E, 0, cb=lambda v: cb(.9 * v / tot))
    D["Recursive: all the past"] = tr.F
    for j, w in enumerate(ws):
        D[f"Rolling: last {w} periods"] = kd.roll(m, y, H, s, E, w, cb=lambda v: cb(.9 * (j + 1 + v) / tot)).F
    F = np.empty_like(tr.F)                                                    # fixed: longer horizons from an old estimate
    dates = []
    for i, e in enumerate(E):
        k = i - i % a["ref"]
        if i % a["ref"] == 0:
            G = kd.do(m, y[:e], H + a["ref"], s).mean
            dates.append(e)
        F[i] = G[i - k:i - k + H]
    D[f"Fixed origin, moved every {a['ref']} periods"] = F
    R = [D[k] for k in D if k.startswith(("Rolling", "Recursive"))]
    if len(R) > 1:
        D["Mean over all windows (Pesaran and Timmermann)"] = np.mean(R, 0)
    A = tr.A
    rm = {q: float(np.sqrt(np.nanmean((A - v) ** 2))) for q, v in D.items()}
    w = min(rm, key=rm.get)
    now = {"Recursive: all the past": kd.do(m, y, H, s).mean} | {f"Rolling: last {q} periods": kd.do(m, y[-q:], H, s).mean for q in ws}
    now["Mean over all windows (Pesaran and Timmermann)"] = np.mean(list(now.values()), 0)
    now[f"Fixed origin, moved every {a['ref']} periods"] = now["Recursive: all the past"]
    out.head()
    out.cards({"Method": kd.QUICK[m], "Forecast dates": len(E), "Best scheme": w, "Its RMSE": rm[w], "RMSE with all the past": rm["Recursive: all the past"]})
    t2 = fc.Track(E, D[w], A, None, y[E - 1])
    forecast(out, b, Fc(now[w], label=w[:1].lower() + w[1:]), fc.conformal(now[w], t2.E), "The intervals come from the errors of the test period (conformal prediction).", kd.QUICK[m], a, t2)
    out.tab("Schemes")
    out.note("A short window forgets old data: good after a break, noisy otherwise. All the past is best when nothing has changed.", "info")
    crit(out, b, E, A, D, a, ref="Recursive: all the past")
    out.fig(lambda: fp.origins(b.tm, b.y, D[w], E, H, b.all, b.name), "The forecasts made from each past date: " + w)
    if len(ws) > 1:
        out.fig(lambda: cp.curve(np.array(ws + [n]), np.array([rm[f"Rolling: last {q} periods"] for q in ws] + [rm["Recursive: all the past"]]), xtitle="Length of the window (last point: all the past)", ytitle="RMSE", markers=True, name="RMSE"), "Error by length of the window")
    out.tab("Has the best scheme changed?")
    e0 = np.nanmean((A - D["Recursive: all the past"]) ** 2, 1)
    tl = [b.tm[e - 1] for e in E]
    nm = [q for q in D if q != "Recursive: all the past"]
    out.fig(lambda: cumul([e0] + [np.nanmean((A - D[q]) ** 2, 1) for q in nm], tl, ["All the past"] + nm), "Sum of the squared errors: all the past minus the other scheme", "Rising: the other scheme gains.")
    if len(E) >= 24:
        mu = .3
        W = max(8, int(mu * len(E)))
        rows, S = [], {}
        for q in nm:
            d = e0 - np.nanmean((A - D[q]) ** 2, 1)
            if np.ptp(d) > 0:
                S[q] = _fluct(d, W)
                k = np.nanmax(np.abs(S[q]))
                rows.append([f"All the past, against {q[:1].lower() + q[1:]}", "Equal accuracy at every date", float(k), "Largest value", f"{CVGR[mu]:.2f}", "The ranking changed over time" if k > CVGR[mu] else "No clear change"])
        out.table(pd.DataFrame(rows, columns=["Comparison", "Null hypothesis", "Statistic", "Distribution", "Limit, 5%", "Reading"]), "Fluctuation test of Giacomini and Rossi (2010)", f"Windows of {W} forecast dates.")
        out.fig(lambda: cp.groups(tl[W - 1:], S | {"Limit, 5%": np.full(len(E) - W + 1, CVGR[mu]), "−Limit": np.full(len(E) - W + 1, -CVGR[mu])}, "Statistic", "Date", shade=None, markers=False, colors={"Limit, 5%": "#8a7a5c", "−Limit": "#8a7a5c"}, dash={"Limit, 5%": "dash", "−Limit": "dash"}), "Test statistic through time", "Above the upper line: the other scheme was clearly better in that window.")
    before(out, b)


page("rolling", "Rolling, recursive and fixed forecasts", "autorenew", "All the past, moving windows, a fixed origin and the mean over windows", "How much of the past should a model see, and how often should it be estimated again? The page compares the schemes and tests whether the best one has changed over time.", "West (1996); Pesaran and Timmermann (2007); Giacomini and Rossi (2010); Tashman (2000)", "Stata: rolling; R: forecast::tsCV", "macro", _o2, _c2, "Compare the schemes", also=ALL)


# ==================================================================== intervals
def _o3(o, x):
    a = data_opts(o, x, "sales", 0, False, None, "sales")
    n = int(x.df[a["y"]].notna().sum())
    c = st.columns([1.2, 2.4, .8, 1])
    a["m"] = o.sel(c[0], "m", "Point forecast", picks(a["s"], "theta"))
    a["ways"] = o.multi(c[1], "ways", "Kinds of interval", list(kd.IV), list(kd.IV), names=kd.IV)
    a["level"] = o.sel(c[2], "level", "Level, %", LV, index=1)
    a["k"] = o.int(c[3], "k", "Past forecast dates", min(100, max(20, n // 2)), 16, 1000, help="Intervals are learned from past errors: more dates, more honest intervals.")
    c = st.columns(4)
    a["fin"] = o.sel(c[0], "fin", "Final interval", {"auto": "The smallest Winkler score"} | kd.IV)
    a["gam"] = o.num(c[1], "gam", "Step of the adaptive method", .03, .001, .3, None, .01)
    a["half"] = o.num(c[2], "half", "Memory of the weighted method", .98, .5, 1., "Weight of an error, relative to the next more recent one.", .01)
    a["first"] = o.int(c[3], "first", "Errors before the first interval", 12, 8, 200)
    a["thr"], a["seed"], a["step"] = None, 1, 1
    if not a["ways"]:
        st.warning("Choose at least one kind of interval.")
        st.stop()
    return a


def _c3(out, x, a, cb):
    b = Box(x, a)
    y, H, s = b.y, b.H, b.s
    n = len(y)
    E = fc.origins(n, H, a["k"], 1, max(3 * s, 20))
    tr = kd.roll(a["m"], y, H, s, E, cb=lambda v: cb(.7 * v))
    r = kd.do(a["m"], y, H, s)
    q0 = r.quant()
    al = 1 - a["level"] / 100
    # today is one more date, without outcomes
    Q = None if tr.Q is None or q0 is None else np.concatenate([tr.Q, q0[None]])
    t2 = fc.Track(np.r_[E, n], np.vstack([tr.F, r.mean]), np.vstack([tr.A, np.full(H, np.nan)]), Q, np.r_[tr.last, y[-1]])
    ws = [w for w in dict.fromkeys(a["ways"] + ([a["fin"]] if a["fin"] != "auto" else [])) if w != "own" or Q is not None]
    I = kd.intervals(t2, y, al, ws, a["first"], a["gam"], a["half"])
    cb(.9)
    sc_ = float(np.nanmean(np.abs(tr.A - tr.F)))
    # the same dates for all
    ok = np.logical_and.reduce([np.isfinite(I[w][:-1, :, 0]) for w in ws]) & np.isfinite(tr.A)
    if ok.sum() < 10:
        raise ModelError("Too few intervals can be checked. Raise the number of past forecast dates.")
    A = np.where(ok, tr.A, np.nan)
    C = {w: kd.ivcrit(I[w][:-1], A, al, 1.) for w in ws}
    fin = min(C, key=lambda w: C[w]["wink"]) if a["fin"] == "auto" or a["fin"] not in C else a["fin"]
    lo, hi = I[fin][-1].T
    out.head()
    out.cards({"Point forecast": kd.QUICK[a["m"]], "Interval": kd.IV[fin], f"Observed coverage of {a['level']}%": f"{C[fin]['cov']:.1f}%", "Mean width": C[fin]["width"], "Winkler score": C[fin]["wink"], "Intervals checked": int(ok.sum())})
    u = stats.norm.ppf(TAUS) / stats.norm.ppf(1 - al / 2)
    Qf = r.mean[:, None] + np.where(u < 0, (r.mean - lo)[:, None], (hi - r.mean)[:, None]) * u
    out.tab("Forecast")
    out.table(pd.DataFrame({"Period": b.xl, "Forecast": r.mean, f"{a['level']}% low": lo, f"{a['level']}% high": hi, "Width": hi - lo, "Width, % of the forecast": 100 * (hi - lo) / np.where(np.abs(r.mean) > 0, np.abs(r.mean), np.nan)}), "Forecast and interval: " + kd.IV[fin], digits=3)
    out.fig(lambda: fp.fan(b.tm, b.y, b.xf, r.mean, Qf, TAUS, b.name, r.fit), "Forecast and interval", f"The {a['level']}% interval is the chosen one; the other shades are scaled from it with normal quantiles.")
    out.table(pd.DataFrame([{"Kind": kd.IV[w]} | {f"{l}, {e}": v for l, h in dict.fromkeys([(b.xl[0], 0), (b.xl[-1], H - 1)]) for e, v in zip(("low", "high"), I[w][-1, h])} for w in ws]), "The same forecast with every kind of interval", digits=3)
    out.tab("Which intervals are honest?")
    t = pd.DataFrame([{"Kind": kd.IV[w], "Observed coverage, %": C[w]["cov"], "Missed below, %": C[w]["below"], "Missed above, %": C[w]["above"], "Mean width": C[w]["width"], "Winkler score": C[w]["wink"]} for w in ws]).sort_values("Winkler score").reset_index(drop=True)
    d = abs(C[fin]["cov"] - a["level"])
    (out.good if d < 5 else out.bad)(f"{kd.IV[fin]}: {C[fin]['cov']:.1f}% of the outcomes fell inside, for a level of {a['level']}%.")
    out.table(t, "Criteria, all horizons", "The best interval is narrow and holds the promised share. The Winkler score joins both: smaller is better.", digits=3)
    out.fig(lambda: cp.scatter(t["Mean width"].to_numpy(), t["Observed coverage, %"].to_numpy(), "Mean width", "Observed coverage, %", fit=False, text=list(t["Kind"])), "Coverage and width", "Aim: at the level, as far left as possible.")
    out.table(pd.DataFrame([{"Kind": kd.IV[w]} | {f"h = {h + 1}": 100 * np.nanmean(np.where(ok[:, h], (tr.A[:, h] >= I[w][:-1, h, 0]) & (tr.A[:, h] <= I[w][:-1, h, 1]), np.nan)) for h in np.unique(np.linspace(0, H - 1, min(H, 6)).astype(int))} for w in ws]), "Coverage by horizon, %", digits=1)
    rows = []
    for w in ws:
        g = C[w]["tests"]
        if g:
            rows.append(T(f"Kupiec: {kd.IV[w]}", f"{a['level']}% fall inside", g[0], "χ²(1)", g[1], "Wrong coverage", "No fault found"))
            rows.append(T(f"Christoffersen: {kd.IV[w]}", "Misses do not come in groups", g[2], "χ²(1)", g[3], "Misses in groups", "No fault found"))
    out.tests(rows, "Tests, one step ahead", "Kupiec (1995); Christoffersen (1998).")
    out.tab("Through time")
    tl = [b.tm[min(e, n - 1)] for e in E]
    i = np.flatnonzero(ok[:, 0])
    sh = [w for w in dict.fromkeys([fin, "aci", "nex", "own", "norm"]) if w in ws][:4]
    out.fig(lambda: _over([tl[j] for j in i], tr.A[i, 0], I[fin][:-1][i, 0], b.name), "One-step intervals and what happened: " + kd.IV[fin], "Red points fell outside.")
    out.fig(lambda: cp.groups([tl[j] for j in i], {kd.IV[w]: (I[w][:-1][i, 0, 1] - I[w][:-1][i, 0, 0]) for w in sh}, "Width", "Date", shade=None, markers=False), "Width through time, one step ahead", "Adaptive intervals widen after misses and narrow in quiet times.")
    W = max(10, len(i) // 4)
    if len(i) > W + 5:
        run = lambda w: pd.Series(((tr.A[i, 0] >= I[w][:-1][i, 0, 0]) & (tr.A[i, 0] <= I[w][:-1][i, 0, 1])).astype(float) * 100).rolling(W).mean().to_numpy()[W - 1:]
        out.fig(lambda: cp.groups([tl[j] for j in i][W - 1:], {kd.IV[w]: run(w) for w in sh} | {"The level": np.full(len(i) - W + 1, float(a["level"]))}, "Coverage, %", "Date", shade=None, markers=False, dash={"The level": "dash"}, colors={"The level": "#8a7a5c"}), f"Coverage in the last {W} dates")
    if H > 1:
        out.tab("The whole path")
        EE = tr.E[np.isfinite(tr.E).all(1)]
        if len(EE) >= max(8, 3):
            R, S = kd.bands(EE, r.mean, al, np.random.default_rng(1))
            out.note("An interval for each period does not hold the whole path with the same probability. These bands do.", "info")
            out.table(pd.DataFrame([{"Band": k, "Past paths fully inside, %": v[2], "Simulated paths fully inside, %": v[3], "Mean width": float(np.mean(v[1] - v[0]))} for k, v in R.items()]), f"Bands for the whole path, {a['level']}%", f"From {len(EE)} complete past paths of errors.", digits=2)
            z = R["Largest deviation, simulated"]
            out.fig(lambda: cp.curve(np.asarray(b.xf), r.mean, R["Point by point"][0], R["Point by point"][1], ulo=z[0], uhi=z[1], ytitle=b.name, markers=True, name="Forecast"), "Intervals period by period and the band for the whole path")
            c = S / np.sqrt(np.outer(np.diag(S), np.diag(S)))
            out.fig(lambda: pl.heat(c, [str(h + 1) for h in range(H)], [str(h + 1) for h in range(H)], "Correlation", -1, 1, height=480, xtitle="Horizon", ytitle="Horizon"), "Correlation of the errors between horizons")
            out.table(pd.DataFrame({"Period": b.xl} | {f"{k}, {e}": v[j] for k, v in R.items() for j, e in enumerate(("low", "high"))}), "The bands", digits=3)
        else:
            out.note("Fewer than eight complete paths: no band for the whole path.", "info")
    before(out, b)


def _over(t, y, I, name):
    import plotly.graph_objects as go
    f = go.Figure()
    pl.band(f, t, I[:, 0], I[:, 1], pl.rgba(CAT[0], .2), "Interval", show=True)
    o = (y < I[:, 0]) | (y > I[:, 1])
    f.add_scatter(x=t, y=y, mode="lines+markers", name="What happened", line=dict(color="#3b2f1e", width=1.6), marker=dict(size=6, color=["#c0392b" if v else "#3b2f1e" for v in o]))
    f.update_yaxes(title_text=name)
    return pl.finish(f, 420, True)


page("intervals", "Intervals and bands", "height", "13 kinds of interval, conformal prediction, and bands for the whole path", "Builds the interval of a point forecast in every known way, counts how often each one held the outcome, and tests it.", "Chatfield (1993); Vovk, Gammerman and Shafer (2005); Gibbs and Candès (2021); Barber et al. (2023); Zaffran et al. (2022); Angelopoulos, Candès and Tibshirani (2023); Romano, Patterson and Candès (2019); Jordà and Marcellino (2010); Staszewska-Bystrova (2011)", "R: conformalForecast; Python: MAPIE", "sales", _o3, _c3, "Build and check the intervals", also=ALL)


# ==================================================================== quantiles
def _o4(o, x):
    a = data_opts(o, x, "macro", 1, False, 4, "inflation", ["growth", "interest"], "Predictors (their values today are used)")
    c = st.columns([2, 1.4, 1, 1])
    a["ways"] = o.multi(c[0], "ways", "Methods", list(kd.QM), list(kd.QM), names=kd.QM)
    a["fin"] = o.sel(c[1], "fin", "Final method", {"auto": "The smallest CRPS"} | kd.QM)
    a["L"] = o.int(c[2], "L", "Lags", 3, 1, 60)
    a["k"] = o.int(c[3], "k", "Past forecast dates", 24, 8, 300)
    c = st.columns(4)
    a["mode"] = o.sel(c[0], "mode", "What is forecast", {"auto": "Chosen by a unit root test", "dif": "The change from today", "lev": "The level"})
    a["seas"] = o.tog(c[1], "seas", "Season terms", a["s"] > 1)
    a["level"] = o.sel(c[2], "level", "Interval level, %", LV, index=1)
    a["tau"] = o.sel(c[3], "tau", "Quantile of special interest", [.05, .1, .25, .5, .75, .9, .95], index=0)
    a["thr"], a["seed"], a["step"] = None, 1, 1
    if not a["ways"]:
        st.warning("Choose at least one method.")
        st.stop()
    return a


TQ = np.array([.025, .05, .1, .25, .5, .75, .9, .95, .975])


def widen(P):
    """From the estimated quantiles to the grid of the app; tails continue with the last slope of the normal scale."""
    z, u = stats.norm.ppf(TQ), stats.norm.ppf(TAUS)
    o = np.array([np.interp(u, z, p) for p in P])
    for j in range(len(P)):
        a, b = max((P[j][1] - P[j][0]) / (z[1] - z[0]), 0), max((P[j][-1] - P[j][-2]) / (z[-1] - z[-2]), 0)
        o[j] = np.where(u < z[0], P[j][0] + a * (u - z[0]), np.where(u > z[-1], P[j][-1] + b * (u - z[-1]), o[j]))
    return np.maximum.accumulate(o, 1)


def _c4(out, x, a, cb):
    from engine import arima as am
    b = Box(x, a)
    y, H, n = b.y, b.H, len(b.y)
    s = b.s if a["seas"] else 1
    mode = a["mode"] if a["mode"] != "auto" else "dif" if am.ndiffs(y)[0] else "lev"
    E = fc.origins(n, H, a["k"], 1, max(40, n // 3))
    M = [kd.qmat(y, b.X, a["L"], h + 1, s, mode, b.xn) for h in range(H)]
    base = np.arange(a["L"] - 1, n) + 1                                        # periods known at each row
    ws = list(dict.fromkeys(a["ways"] + ([a["fin"]] if a["fin"] != "auto" else [])))
    R, now, cf = {w: np.full((len(E), H, len(TQ)), np.nan) for w in ws}, {}, {}
    for j, w in enumerate(ws):
        N_ = []
        for h, (V, bs, Y, ok, nm) in enumerate(M):
            for i, e in enumerate(E):
                tr_ = base + h + 1 <= e
                if tr_.sum() < 25:
                    continue
                if i % 4 == 0 or w in ("hs", "qknn"):                          # estimated again every fourth date
                    hold = np.flatnonzero(np.isin(base, E[i:i + (4 if w not in ("hs", "qknn") else 1)]))
                    P, _ = kd.qfore(w, V[tr_], Y[tr_], V[hold], TQ, a["seed"])
                    for q, r_ in zip(hold, P):
                        R[w][np.flatnonzero(E == base[q])[0], h] = r_ + bs[q]
            P, B = kd.qfore(w, V[ok], Y[ok], V[-1:], TQ, a["seed"])
            N_.append(P[0] + bs[-1])
            if h in (0, H - 1) and B is not None:
                cf[w, h] = (nm, B)
        now[w] = np.array(N_)
        cb(.9 * (j + 1) / len(ws))
    A = np.array([np.r_[y[e:e + H], np.full(max(0, e + H - n), np.nan)] for e in E])
    good = [w for w in ws if np.isfinite(R[w]).any()]
    if not good:
        raise ModelError("Too few cases for quantiles. Shorten the horizon or the lags.")
    ok = np.logical_and.reduce([np.isfinite(R[w][..., 0]) for w in good]) & np.isfinite(A)
    A = np.where(ok, A, np.nan)
    pin = lambda P: np.where(ok[..., None], np.maximum(TQ * (A[..., None] - P), (TQ - 1) * (A[..., None] - P)), np.nan)
    L = {w: pin(R[w]) for w in good}
    crps = {w: 2 * float(np.nanmean(L[w])) for w in good}
    fin = min(crps, key=crps.get) if a["fin"] == "auto" or a["fin"] not in good else a["fin"]
    Q = widen(now[fin])
    mean = np.trapezoid(Q, TAUS, axis=1) + Q[:, 0] * TAUS[0] + Q[:, -1] * (1 - TAUS[-1])
    tr = fc.Track(E, R[fin][..., 4], A, None, y[E - 1])
    out.head()
    jt = int(np.argmin(np.abs(TQ - a["tau"])))
    out.cards({"Method": kd.QM[fin], "Forecasts of": "the change from today" if mode == "dif" else "the level", "CRPS": crps[fin], "Gain over historical quantiles": f"{100 * (1 - crps[fin] / crps['hs']):.0f}%" if "hs" in crps else "–", f"{100 * a['tau']:.3g}% quantile, {b.xl[-1]}": now[fin][-1, jt]})
    forecast(out, b, Fc(mean, q=Q, label=f"{a['L']} lags"), Q, "Each quantile has its own model, for every horizon.", kd.QM[fin], a, tr)
    out.table(pd.DataFrame({"Period": b.xl} | {f"{100 * t:.3g}%": now[fin][:, j] for j, t in enumerate(TQ)}), "Forecast quantiles", digits=3)
    out.tab("Which quantiles are right?")
    out.table(pd.DataFrame([{"Method": kd.QM[w], "CRPS": crps[w]} | {f"Pinball loss, {100 * t:.3g}%": float(np.nanmean(L[w][..., j])) for j, t in enumerate(TQ) if t in (.05, .25, .5, .75, .95)} for w in sorted(good, key=crps.get)]), "Losses", "Smaller is better.", digits=4)
    cv = {w: [100 * np.nanmean(np.where(ok, A <= R[w][..., j], np.nan)) for j in range(len(TQ))] for w in good}
    out.fig(lambda: cp.groups(100 * TQ, {"Right": 100 * TQ} | {kd.QM[w]: cv[w] for w in good}, "Outcomes below the quantile, %", "Quantile, %", shade=None, dash={"Right": "dash"}, colors={"Right": "#8a7a5c"}), "Calibration of the quantiles", "The nearer to the dashed line, the better.")
    out.table(pd.DataFrame([{"Method": kd.QM[w]} | {f"{100 * t:.3g}%": cv[w][j] for j, t in enumerate(TQ)} for w in good]), "Outcomes below each quantile, %", digits=1)
    rows = []
    for w in good:
        if w != "hs" and "hs" in good:
            for j, nm in ((None, "all quantiles"), (jt, f"the {100 * a['tau']:.3g}% quantile")):
                g = lambda q: np.nanmean(L[q] if j is None else L[q][..., j], axis=(1, 2) if j is None else 1)
                s_, p = sc.dm(g(w), g("hs"), H)
                if np.isfinite(s_):
                    rows.append(T(f"{kd.QM[w]}, against historical quantiles: {nm}", "Equal loss", s_, "t", p, "Better" if s_ < 0 else "Worse", "No clear difference"))
        z = ok[:, 0]
        if z.sum() >= 12:
            I = (A[z, 0] <= R[w][z, 0, jt]).astype(int)
            from engine.garch import kupiec
            g = kupiec(I, TQ[jt])
            rows.append(T(f"Kupiec, {100 * TQ[jt]:.3g}% quantile, one step: {kd.QM[w]}", "The right share falls below", g[0], "χ²(1)", g[1], "Wrong share", "No fault found"))
    out.tests(rows, "Tests")
    if len(good) > 2:
        R1 = 1 - np.array([[np.nanmean(L[w][..., j]) for j in range(len(TQ))] for w in good if w != "hs"]) / np.array([np.nanmean(L["hs"][..., j]) for j in range(len(TQ))]) if "hs" in good else None
        if R1 is not None:
            out.fig(lambda: pl.heat(100 * R1, [f"{100 * t:.3g}%" for t in TQ], [kd.QM[w] for w in good if w != "hs"], "%", fmt=".0f", mid=0), "Gain over historical quantiles by quantile, % (R¹ of Koenker and Machado, out of sample)", "Predictors often help in one tail and not in the middle.")
    if cf:
        out.tab("What moves each quantile")
        for (w, h), (nm, B) in cf.items():
            if w == "qr":
                sd = M[h][0][M[h][3]].std(0)
                out.fig(lambda B=B, nm=nm: pl.heat(B[:, 1:].T, [f"{100 * t:.3g}%" for t in TQ], nm, "Effect", mid=0, height=150 + 30 * len(nm)), f"Effect of one standard deviation on each quantile, {h + 1} period{'s' if h else ''} ahead", "A row that changes colour: the predictor moves the tails differently from the middle.")
                k = min(len(nm), 6)
                o_ = np.argsort(-np.ptp(B[:, 1:], axis=0))[:k]
                out.fig(lambda B=B, nm=nm, o_=o_: cp.groups(100 * TQ, {nm[q]: B[:, 1 + q] for q in o_}, "Effect of one std. deviation", "Quantile, %", shade=None), f"Coefficients by quantile, {h + 1} ahead")
        from engine.qr import rqs
        V, bs, Y, ok1, nm = M[0]
        Z = (V[ok1] - V[ok1].mean(0)) / np.where(V[ok1].std(0) > 0, V[ok1].std(0), 1)
        Z = np.column_stack([np.ones(len(Z)), Z])
        rg = np.random.default_rng(1)
        lb = max(2, int(len(Z) ** (1 / 3)))
        D = []
        for _ in range(200):
            i = (rg.integers(0, len(Z) - lb, len(Z) // lb + 1)[:, None] + np.arange(lb)).ravel()[:len(Z)]
            q = np.asarray(rqs(Z[i], Y[ok1][i], [.1, .9]))
            q = q if q.shape[0] == 2 else q.T
            D.append(q[1] - q[0])
        q = np.asarray(rqs(Z, Y[ok1], [.1, .9]))
        q = q if q.shape[0] == 2 else q.T
        d, se = q[1] - q[0], np.std(D, 0)
        out.tests([T(nm[j], "Same effect at 10% and at 90%", d[1 + j] / se[1 + j], "Normal, block bootstrap", 2 * stats.norm.sf(abs(d[1 + j] / se[1 + j])), "Effect differs between the tails", "No difference shown") for j in range(len(nm)) if se[1 + j] > 0], "Do the tails react differently? One step ahead", "200 samples of blocks.")
    before(out, b)


page("quantf", "Quantile forecasts", "stacked_line_chart", "Each quantile has its own model: regression, lasso, forest, boosting, neighbours", "Forecasts the quantiles directly, so that risk may move while the middle stays. Tests every quantile on past dates.", "Koenker and Bassett (1978); Meinshausen (2006); Koenker and Machado (1999); Gaglianone and Lima (2012)", "R: quantreg, quantregForest; Stata: qreg", "macro", _o4, _c4, "Forecast the quantiles", also=ALL)
