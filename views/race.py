"""One button: many methods on the same past dates, the ranking, and the forecast of the best."""
import numpy as np
import pandas as pd
import streamlit as st
from engine import fc, fceval as fe, race, score as sc
from engine.fc import METHODS, Data, Fc
from ui import cp, fp, plots as pl
from ui.colors import CAT
from ui.report import cell
from .frame import FAMN, SEA, TRN, XH, Box, before, data_opts, forecast
from .page import EX, T, page

SETS = {"fast": "Quick set: 22 methods of all kinds", "econ": "Econometric models", "ml": "Machine learning", "dl": "Deep learning", "all": "Everything that fits into the time", "own": "My own choice"}
FIN = {"best": "The method that did best", "best3": "Mean of the three best", "imse": "All, weighted by accuracy", "median": "Median of all"}


def names(k, kind="m"):
    return METHODS[k].name if kind == "m" else "Combination: " + race.COMBO[k].lower()


def _opts(o, x):
    a = data_opts(o, x, "sales", 1, False, None, "sales", ["promotion", "price"], "Predictors, for the methods that use them")
    y = x.df[a["y"]].dropna().to_numpy(float)
    c = st.columns([2.2, 1, 1, 1])
    w = o.sel(c[0], "set", "Methods", SETS)
    bud = o.num(c[1], "bud", "Time limit, minutes", 2., .5, 60., "Methods that do not fit into the time are left out and named.", .5)
    a["k"] = o.int(c[2], "k", "Past forecast dates", 12, 4, 200)
    a["step"] = o.int(c[3], "step", "Periods between dates", 1, 1, 60)
    L = race.sets(y, a["s"], bool(a["X"]), 2)
    econ = [k for k in L if METHODS[k].fam not in ("ml", "dl", "fm", "hyb")]
    pick = [k for k in race.FAST if k in L] if w == "fast" else sorted(econ, key=lambda k: METHODS[k].slow) if w == "econ" else sorted((k for k in L if METHODS[k].fam == w), key=lambda k: METHODS[k].slow) if w in ("ml", "dl") else sorted(L, key=lambda k: METHODS[k].slow)
    if w == "own":
        pick = o.multi(st, "own", "Methods to compare", list(L), [k for k in ("theta", "ets", "autoarima", "ridge", "lgbm") if k in L], names={k: f"{METHODS[k].name} [{FAMN.get(METHODS[k].fam, '').lower()}]" for k in L})
        if len(pick) < 2:
            st.warning("Choose at least two methods.")
            st.stop()
    a["keys"], a["bud"] = pick, bud * 60
    with st.expander("More options", icon=":material/tune:"):
        c = st.columns(4)
        a["fin"] = o.sel(c[0], "fin", "Final forecast", FIN)
        a["trans"] = o.sel(c[1], "trans", "Transformation", TRN)
        a["seas"] = o.sel(c[2], "seas", "Season, for methods without one", SEA, index=0)
        a["xhow"] = o.sel(c[3], "xhow", "Predictors in the future", XH, off=not a["X"])
        c = st.columns(4)
        a["moving"] = o.int(c[0], "moving", "Moving window, periods", 0, 0, 100000, help="0 uses all the past.")
        a["pre"] = o.sel(c[1], "pre", "Effort of each method", {"quick": "Quick", "mid": "Balanced", "deep": "Thorough"})
        a["level"] = o.sel(c[2], "level", "Interval level, %", [80, 90, 95, 99], index=2)
        a["seed"] = o.int(c[3], "seed", "Random seed", 1, 0, 2 ** 31 - 1)
        a["thr"] = None
    st.caption(f"{len(pick)} methods will be tried.")
    return a


def _calc(out, x, a, cb):
    b = Box(x, a)
    d = Data(b.s, b.X, b.given, b.xn, b.t, b.t[-1] + np.arange(1, b.H + 1), a["seed"], None, None, False, x.freq)
    E, R, left = race.go(b.y, d, b.H, a["keys"], a["k"], a["step"], a["trans"], a["seas"], a["moving"], a["xhow"], a["pre"], a["bud"], lambda v, t="": cb(.9 * v))
    C = race.combos(E, R, b.y, b.H)
    K = race.ranking(R, C, b.y, b.s, a["level"])
    rm = np.array([p["RMSE"] for _, _, p, _, _ in K])
    o = np.argsort(rm)
    N = [names(k, kd) for kd, k, *_ in K]
    im = [i for i in o if K[i][0] == "m"]
    win = K[im[0]][1]
    A = R[win][1].A
    ks = list(R)
    if a["fin"] == "best":
        r, tr, nm = R[win][0], R[win][1], METHODS[win].name
    else:
        g, tr, w = C[a["fin"]]
        r, nm = Fc(g, label=""), "Combination: " + race.COMBO[a["fin"]].lower()
    Q = r.quant()
    src = "The intervals are those of the model."
    if Q is None:
        Q, src = fc.conformal(r.mean, tr.E), "The intervals come from the errors of the test period, horizon by horizon (conformal prediction)."
    out.head()
    nb = K[[i for i in range(len(K)) if K[i][1] == "best"][0]][2]["RMSE"]
    nv = min((K[i][2]["RMSE"] for i in range(len(K)) if K[i][1] in ("naive", "snaive")), default=np.nan)
    out.cards({"Methods compared": len(R), "Forecast dates": len(E), "Best single method": METHODS[win].name, "Its RMSE": rm[im[0]], "Its MASE": K[im[0]][2]["MASE"]} | ({"Gain over the naive forecast": f"{100 * (1 - rm[im[0]] / nv):.0f}%"} if np.isfinite(nv) else {}))
    forecast(out, b, r, np.maximum.accumulate(Q, 1), src, nm, a, tr)
    out.tab("Ranking")
    out.good(f"Best on these {len(E)} dates: {N[o[0]]} (RMSE {cell(rm[o[0]], 3)}), then {N[o[1]]} ({cell(rm[o[1]], 3)}).")
    out.note(f"The winner was picked with the same dates that measure it, so its error looks a little too small. The honest figure is the row “{N[[i for i in range(len(K)) if K[i][1] == 'best'][0]]}”, which chose at every date with what was known then: RMSE {cell(nb, 3)}.")
    rows = []
    for j, i in enumerate(o):
        kd, k, p, q, t = K[i]
        rows.append({"Rank": j + 1, "Method": N[i], "Family": FAMN.get(METHODS[k].fam, "") if kd == "m" else "Combination"} | {z: p[z] for z in ("RMSE", "MAE", "MASE", "RMSSE", "Symmetric MAPE, %", "Theil U2", "Right direction, %", "Mean error") if z in p} | ({"CRPS": q["CRPS"], f"Coverage of {a['level']}%": q["Coverage, %"]} if q else {"CRPS": np.nan, f"Coverage of {a['level']}%": np.nan}) | {"Seconds": t})
    out.table(pd.DataFrame(rows), "All methods, all horizons together", "MASE below 1: better than the naive forecast inside the sample. Coverage uses the intervals of the model, or the past errors when it has none.", digits=3)
    top = o[:25][::-1]
    out.fig(lambda: cp.hbars([N[i] for i in top], rm[top], "RMSE in the test period", colors=[CAT[4] if K[i][0] == "c" else CAT[0] for i in top], fmt=".4g"), "Errors, from the best", "Another colour: combinations.")
    out.links([k for k in (K[i][1] for i in im[:6])], "Pages of the best methods, with all their options, tests and figures")
    if left:
        out.table(pd.DataFrame([{"Method": METHODS[k].name, "Reason": "No time left" if v == "time" else "Could not be estimated at every date" if v == "dates" else v} for k, v in left.items()]), "Methods that were left out")
    out.tab("By horizon")
    M = np.array([[np.sqrt(np.nanmean((A[:, h] - (R[k][1].F if kd == "m" else C[k][1].F)[:, h]) ** 2)) for h in range(b.H)] for kd, k, *_ in K])
    if b.H > 1:
        t5 = o[:8]
        out.fig(lambda: fp.horizons([M[i] for i in t5], [N[i] for i in t5]), "Errors by horizon, the best eight")
        Z = M[o[:30]] / np.nanmin(M, 0)
        out.fig(lambda: pl.heat(Z, [str(h + 1) for h in range(b.H)], [N[i] for i in o[:30]], "Ratio", 1, min(np.nanmax(Z), 3), text=b.H <= 14, height=120 + 24 * len(Z), xtitle="Horizon"), "Error divided by the smallest error at that horizon", "1: the best at this horizon.")
        out.table(pd.DataFrame([{"Horizon": h + 1, "Best": N[np.nanargmin(M[:, h])], "RMSE": np.nanmin(M[:, h]), "Second": N[np.argsort(M[:, h])[1]], "RMSE of the second": np.sort(M[:, h])[1]} for h in range(b.H)]), "Best method at each horizon", digits=3)
    out.tab("Tests")
    F = np.array([R[k][1].F for k in ks])
    L = np.array([sc.losses(f, A) for f in F]).T
    nk = [METHODS[k].name for k in ks]
    if len(E) >= 6 and len(ks) > 2:
        mr, s, p, cd = race.friedman(L)
        i = np.argsort(mr)
        out.tests([T("Friedman", "All methods have the same mean rank", s, f"χ²({len(ks) - 1})", p, "Some methods are better", "No clear order")], "Do the methods differ?", f"Critical distance of Nemenyi, 5%: {cd:.2f} ranks. Methods closer than this cannot be told apart.")
        out.fig(lambda: _ranks([nk[j] for j in i], mr[i], cd), "Mean ranks over the forecast dates", "Shaded: not clearly worse than the best (Nemenyi).")
    if len(E) >= 8:
        p = fe.mcs(L, 999, max(2, b.H // a["step"] + 1))
        i = np.argsort(-np.asarray(p))
        out.table(pd.DataFrame({"Method": [nk[j] for j in i], "Mean squared error": L.mean(0)[i], "p-value": np.asarray(p)[i], "In the 90% set": ["yes" if p[j] >= .1 else "no" for j in i]}), "Model confidence set", "Hansen, Lunde and Nason (2011): the methods that contain the best one with 90% confidence.")
        q = [ks.index(K[z][1]) for z in im[:12]]
        P = race.dmmat(F[q], A, max(1, b.H // a["step"]))
        out.fig(lambda: pl.heat(P, [nk[j] for j in q], [nk[j] for j in q], "p", 0, .2, fmt=".2f", height=520), "Is the method in the row better than the one in the column?", "p-values of Diebold and Mariano, one-sided. Small values: yes.")
    out.tab("All forecasts")
    D = {METHODS[K[i][1]].name: R[K[i][1]][0].mean for i in im[:10]}
    out.fig(lambda: fp.options(b.tm, b.y, b.xf, D, b.name), "Forecasts of the ten best methods")
    al = np.array([R[k][0].mean for k in ks])
    out.table(pd.DataFrame({"Period": b.xl, "Mean of all": al.mean(0), "Median of all": np.median(al, 0), "Lowest": al.min(0), "Highest": al.max(0), "Std. deviation between methods": al.std(0)} | {METHODS[K[i][1]].name: R[K[i][1]][0].mean for i in im[:6]}), "Agreement between the methods", digits=3)
    out.table(pd.DataFrame([{"Method": METHODS[k].name, "Weight, %": 100 * w} for k, w in sorted(zip(ks, C["imse"][2]), key=lambda z: -z[1])]), "Weights by past accuracy", "Inverse of the mean squared error.", digits=1)
    c = np.corrcoef(np.array([(A - f)[np.isfinite(A)] for f in F]))
    q = [ks.index(K[z][1]) for z in im[:15]]
    out.fig(lambda: pl.heat(c[np.ix_(q, q)], [nk[j] for j in q], [nk[j] for j in q], "Correlation", -1, 1, height=560), "Correlation of the errors", "Combining helps most when the errors of good methods are not alike.")
    before(out, b)
    cb(1.)


def _ranks(n, r, cd):
    import plotly.graph_objects as go
    f = go.Figure()
    f.add_vrect(x0=r[0] - .001, x1=r[0] + cd, fillcolor=pl.rgba(CAT[1], .15), line_width=0)
    f.add_scatter(x=r[::-1], y=n[::-1], mode="markers", marker=dict(size=11, color=[CAT[0] if v <= r[0] + cd else "#8a7a5c" for v in r[::-1]]), hovertemplate="%{y}: %{x:.2f}<extra></extra>")
    f.update_xaxes(title_text="Mean rank, 1 is best")
    return pl.finish(f, 130 + 22 * len(n), False, False)


page("race", "Compare many methods", "emoji_events", "One button: every kind of method on the same past dates, ranking, tests, combinations and the final forecast",
     "Runs many methods with ready options on the same past dates, ranks them, tests the differences, combines them, and forecasts with the best.", "Makridakis, Spiliotis and Assimakopoulos (2020); Hansen, Lunde and Nason (2011); Demšar (2006)", "", "sales", _opts, _calc, "Compare and forecast", also=tuple(EX))
