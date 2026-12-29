"""Types of forecast, second part: events, direction and turning points, extremes, growth at risk."""
import numpy as np
import pandas as pd
import streamlit as st
from scipy import stats
from engine import desc, evprob as ev, fc, fceval as fe, garch, kinds as kd, score as sc
from engine.base import ModelError
from engine.fc import TAUS, Fc
from ui import cp, fp, plots as pl
from ui.colors import CAT
from ui.report import cell
from .frame import Box, before, data_opts, forecast
from .page import EX, T, page
from .types_ import ALL, LV, picks

HOW = {"any": "At least once in the coming periods", "end": "Exactly at that horizon"}


# ==================================================================== events
def _o1(o, x):
    a = data_opts(o, x, "macro", 1, False, 4, "growth", ["spread", "survey", "unemployment"], "Predictors (their values today are used)")
    y = x.df[a["y"]].dropna().to_numpy(float)
    c = st.columns([1.6, 1, 1.4, 1])
    k = [q for q in ev.EV if (q != "bigfall" or (y > 0).all()) and (q != "own" or set(np.unique(y)) <= {0., 1.})]
    a["kind"] = o.sel(c[0], "kind", "Event", {q: ev.EV[q] for q in k}, index=len(k) - 1 if "own" in k else 0)
    dv = {"below": round(float(np.quantile(y, .15)), 3), "above": round(float(np.quantile(y, .85)), 3), "bigfall": 5.}.get(a["kind"], 0.)
    a["c"] = o.num(c[1], "c_" + a["kind"], "Level" if a["kind"] != "bigfall" else "Size, %", dv, None, None) if a["kind"] in ("below", "above", "bigfall") else 0.
    a["how"] = o.sel(c[2], "how", "When", HOW)
    a["L"] = o.int(c[3], "L", "Changes used as inputs", 2, 0, 24)
    c = st.columns([2.4, 1, 1, 1])
    a["ways"] = o.multi(c[0], "ways", "Models", list(ev.PM), list(ev.PM), names=ev.PM)
    a["fin"] = o.sel(c[1], "fin", "Final model", {"auto": "The best Brier score"} | ev.PM)
    a["k"] = o.int(c[2], "k", "Past forecast dates", min(100, max(20, len(y) // 2)), 15, 1000)
    a["cost"] = o.num(c[3], "cost", "A missed event costs … false alarms", 3., .1, 100., "Sets the probability at which an alarm pays.", .5)
    a["seed"], a["step"] = 1, 1
    if not a["ways"]:
        st.warning("Choose at least one model.")
        st.stop()
    return a


def _c1(out, x, a, cb):
    b = Box(x, a)
    y, h, n = b.y, b.H, len(b.y)
    e = ev.event(y, a["kind"], a["c"], b.s)
    f = np.nanmean(e)
    if not 0 < f < 1:
        raise ModelError("This event never happens in the data, or always. Choose another level.")
    L = max(a["L"], 0)
    t, V, Z = ev.design(y, e, b.X, max(L, 1), h, a["how"])
    if L == 0:
        V = np.delete(V, 1, 1)
    nm = ["Level today"] + [f"Change, lag {j}" for j in range(L)] + b.xn
    ok = np.isfinite(Z)
    if Z[ok].sum() < 5 or (1 - Z[ok]).sum() < 5:
        raise ModelError(f"Only {int(Z[ok].sum())} of {int(ok.sum())} cases contain the event. At least five of each kind are needed.")
    E = np.arange(max(30, n - h - a["k"]), n - h)                              # last known period of each forecast
    if len(E) < 10:
        raise ModelError("The series is too short for a test period.")
    ws = list(dict.fromkeys(a["ways"] + ([a["fin"]] if a["fin"] != "auto" else [])))
    ws = [w for w in ws if not (w == "sim" and a["kind"] in ("top", "own"))]
    P = {w: np.full(len(E), np.nan) for w in ws}
    ee = np.nan_to_num(e)
    slow = {"rf": 6, "gbm": 6, "lasso": 6, "svm": 3}
    for j, w in enumerate(ws):
        for i in range(0, len(E), slow.get(w, 1)):
            g = E[i:i + slow.get(w, 1)]
            tr = ok & (t + h <= g[0])
            q = np.isin(t, g)
            if w == "sim":
                P[w][i] = ev.simprob(y[:g[0] + 1], a["kind"], a["c"], h, a["how"], b.s, 400, i)
            elif 0 < Z[tr].sum() < tr.sum():
                P[w][i:i + len(g)] = ev.pfit(w, V[tr], Z[tr], V[q], ee[t[tr]], ee[t[q]], a["seed"])[0]
            else:
                P[w][i:i + len(g)] = Z[tr].mean()
        cb(.85 * (j + 1) / len(ws))
    A = Z[np.isin(t, E)]
    now, cf = {}, {}
    for w in ws:
        if w == "sim":
            now[w] = ev.simprob(y, a["kind"], a["c"], h, a["how"], b.s, 4000, 1)
        else:
            p, c = ev.pfit(w, V[ok], Z[ok], V[-1:], ee[t[ok]], ee[t[-1:]], a["seed"])
            now[w], cf[w] = float(p[0]), c
    B = {w: ev.brier(P[w], A) for w in ws}
    U = {w: ev.auc(P[w], A) for w in ws}
    ll = {w: float(-np.mean(A * np.log(np.clip(P[w], .005, .995)) + (1 - A) * np.log(1 - np.clip(P[w], .005, .995)))) for w in ws}
    fin = min(ws, key=lambda w: B[w][0]) if a["fin"] == "auto" or a["fin"] not in ws else a["fin"]
    th = 1 / (1 + a["cost"])
    what = ev.EV[a["kind"]].lower().replace("the series", b.name).replace("a level", cell(a["c"], 3)).replace("…", f"{a['c']:g} ") + (f" at least once in the next {h} periods" if a["how"] == "any" else f" in {h} periods")
    out.head()
    out.cards({"Probability of the event": f"{100 * now[fin]:.1f}%", "Model": ev.PM[fin], "Past frequency": f"{100 * Z[ok].mean():.1f}%", "AUC in the test period": U[fin][0], "Brier score": B[fin][0], "Alarm above": f"{100 * th:.0f}%"})
    (out.bad if now[fin] >= th else out.good)(f"Event: {what}. Probability {100 * now[fin]:.1f}%, " + (f"above {100 * th:.0f}%: with these costs an alarm pays." if now[fin] >= th else f"below {100 * th:.0f}%: with these costs no alarm."))
    out.tab("Probability")
    o_ = sorted(ws, key=now.get)
    out.fig(lambda: cp.hbars([ev.PM[w] for w in o_], [100 * now[w] for w in o_], "Probability, %", colors=[CAT[0] if w == fin else CAT[3] for w in o_], fmt=".1f"), "Probability from today, by model")
    tl = [b.tm[i] for i in E]
    out.fig(lambda: _prob(b, e, tl, P[fin], A), "Probability given at each past date: " + ev.PM[fin], "Shaded: the event took place in the announced time. Good probabilities rise before.")
    out.fig(lambda: cp.groups(tl, {ev.PM[w]: 100 * P[w] for w in ws[:6]}, "Probability, %", "Date of the forecast", shade=None, markers=False), "All models")
    out.table(pd.DataFrame({"Date": [b.tl[i] for i in E], "Probability, %": 100 * P[fin], "Event": np.where(A == 1, "yes", "no")}).iloc[::-1].head(60), "The last probabilities and what happened", digits=1)
    out.tab("Are the probabilities good?")
    rows = [{"Model": ev.PM[w], "Brier score": B[w][0], "Skill against the past frequency, %": 100 * (1 - B[w][0] / np.mean((np.array([Z[ok & (t + h <= g)].mean() for g in E]) - A) ** 2)), "Log score": ll[w], "AUC": U[w][0], "Std. error of the AUC": U[w][1], "Calibration error": B[w][1], "Resolution": B[w][2]} for w in ws]
    out.table(pd.DataFrame(rows).sort_values("Brier score"), "Criteria", f"Brier score = calibration error − resolution + uncertainty ({cell(B[fin][3], 3)}). AUC: 0.5 is chance, 1 perfect.", digits=4)
    out.fig(lambda: _roc({ev.PM[w]: (ev.roc(P[w], A), U[w][0]) for w in sorted(ws, key=lambda w: -np.nan_to_num(U[w][0]))[:6]}, 0), "ROC curve", "How many events are caught for each share of false alarms.")
    out.fig(lambda: _roc({ev.PM[w]: (ev.roc(P[w], A), U[w][0]) for w in sorted(ws, key=lambda w: -np.nan_to_num(U[w][0]))[:6]}, 1, A.mean()), "Precision and recall", "More telling than the ROC curve when events are rare.")
    out.fig(lambda: _rel(B[fin][4], P[fin], A), "Reliability: " + ev.PM[fin], "When 30% is announced, the event should come in 30% of the cases. Size of the points: number of forecasts.")
    q = np.linspace(.02, .98, 49)
    mur = lambda p: np.array([np.mean(2 * np.where(A == 1, (1 - v) * (p <= v), v * (p > v))) for v in q])
    out.fig(lambda: cp.groups(q, {ev.PM[w]: mur(P[w]) for w in ws[:6]}, "Loss", "Cost share of a false alarm: 1/(1 + cost of a miss)", vline=th, vtext="your costs", shade=None, markers=False), "Murphy diagram", "A model whose curve is below at every point is better whatever the costs (Ehm, Gneiting, Jordan and Krüger 2016).")
    rr = []
    for w in ws:
        if w != "base" and "base" in ws:
            s, p = sc.dm((P[w] - A) ** 2, (P["base"] - A) ** 2, h)
            if np.isfinite(s):
                rr.append(T(f"{ev.PM[w]}, against the past frequency", "Equal Brier score", s, "t", p, "Better" if s < 0 else "Worse", "No clear difference"))
        if np.isfinite(U[w][1]) and U[w][1] > 0:
            s = (U[w][0] - .5) / U[w][1]
            rr.append(T(f"AUC of {ev.PM[w]}", "No better than chance", s, "Normal (DeLong)", stats.norm.sf(s), "Tells events apart", "Not shown"))
        if P[w].std() > 1e-6 and len(A) > 20:
            z = np.log(np.clip(P[w], .01, .99) / (1 - np.clip(P[w], .01, .99)))
            c, C, pr = ev._irls(np.column_stack([np.ones(len(z)), z]), A)
            l1 = np.sum(A * np.log(pr) + (1 - A) * np.log(1 - pr))
            l0 = np.sum(A * np.log(np.clip(P[w], .01, .99)) + (1 - A) * np.log(1 - np.clip(P[w], .01, .99)))
            rr.append(T(f"Calibration (Cox) of {ev.PM[w]}", "The probabilities are right", 2 * (l1 - l0), "χ²(2)", stats.chi2.sf(max(2 * (l1 - l0), 0), 2), "Probabilities are off", "No fault found"))
    out.tests(rr, "Tests", "With several periods ahead neighbouring cases overlap: read the p-values of the AUC and of the calibration with care.")
    out.tab("Alarms")
    fx, tx, px, cut = ev.roc(P[fin], A)
    c_ = np.r_[1.01, cut]
    N1, N0 = A.sum(), (1 - A).sum()
    cost = (a["cost"] * (1 - tx) * N1 + fx * N0) / len(A)
    k = int(np.argmin(cost))
    j = int(np.argmax(tx - fx))
    g = [("By the costs", th), ("Cheapest in the test period", c_[k]), ("Largest distance to chance (Youden)", c_[j]), ("One half", .5)]
    rw = []
    for q_, v in g:
        s_ = P[fin] >= v
        tp, fp_ = (s_ & (A == 1)).sum(), (s_ & (A == 0)).sum()
        rw.append({"Threshold": q_, "Probability, %": 100 * min(v, 1), "Events caught, %": 100 * tp / max(N1, 1), "False alarms, % of quiet cases": 100 * fp_ / max(N0, 1), "Alarms that were right, %": 100 * tp / max(tp + fp_, 1), "Cost per case": (a["cost"] * (N1 - tp) + fp_) / len(A)})
    out.table(pd.DataFrame(rw), "When to give the alarm: " + ev.PM[fin], f"A missed event costs {a['cost']:g} times a false alarm.", digits=2)
    out.fig(lambda: cp.curve(np.clip(c_, 0, 1), cost, xtitle="Threshold", ytitle="Cost per case", vline=th, name="Cost"), "Cost by threshold", "Line: the threshold that the costs imply when the probabilities are right.")
    al = P[fin] >= th
    st_ = np.flatnonzero((A == 1) & (np.r_[0, A[:-1]] == 0))
    out.note(f"{len(st_)} separate episodes in the test period; {sum(al[i:min(i + h, len(al))].any() for i in st_)} of them were announced with the threshold of the costs.", "info")
    out.tab("What the probability depends on")
    for w in ("logit", "probit", "dyn", "firth", "cloglog"):
        c = cf.get(w)
        if c and c.get("se") is not None:
            N_ = ["Constant"] + nm + (["Event today"] if w == "dyn" else [])
            z = c["b"] / c["se"]
            out.table(pd.DataFrame({"Input, per std. deviation": N_, "Coefficient": c["b"], "Std. error": c["se"], "z": z, "p-value": 2 * stats.norm.sf(np.abs(z))} | ({"Odds ratio": np.exp(c["b"])} if w in ("logit", "dyn", "firth") else {})), ev.PM[w], f"McFadden R² {c['r2']:.3f}; likelihood ratio {c['lr']:.2f}, p = {stats.chi2.sf(max(c['lr'], 0), c['k']):.4f}. Overlapping horizons make the standard errors too small.")
    c = cf.get("lasso")
    if c:
        out.table(pd.DataFrame({"Input": nm, "Coefficient": c["b"][1:], "Kept": np.where(np.abs(c["b"][1:]) > 1e-8, "yes", "no")}), "Inputs kept by the lasso")
    w = fin if fin not in ("sim", "base") else "logit" if "logit" in ws else None
    if w:
        m0 = np.repeat(np.median(V[ok], 0)[None], 41, 0)
        cur = {}
        for j in range(min(V.shape[1], 6)):
            G = m0.copy()
            G[:, j] = np.quantile(V[ok][:, j], np.linspace(.02, .98, 41))
            cur[nm[j]] = 100 * ev.pfit(w, V[ok], Z[ok], G, ee[t[ok]], np.zeros(41), a["seed"])[0]
        out.fig(lambda: cp.groups(np.linspace(2, 98, 41), cur, "Probability, %", "Percentile of the input", shade=None, markers=False), "Probability by level of each input: " + ev.PM[w], "The other inputs stay at their medians.")
    before(out, b)


def _prob(b, e, tl, p, A):
    import plotly.graph_objects as go
    f = go.Figure()
    f.add_bar(x=tl, y=100 * A, marker=dict(color=pl.rgba(CAT[1], .28), line_width=0), name="Event took place", hoverinfo="skip", width=None)
    f.add_scatter(x=tl, y=100 * p, mode="lines", name="Probability", line=dict(color=CAT[0], width=2.4), hovertemplate="%{y:.1f}%")
    f.update_layout(bargap=0)
    f.update_yaxes(title_text="Probability, %", range=[0, 101])
    return pl.finish(f, 400, True)


def _roc(D, kind, base=None):
    import plotly.graph_objects as go
    f = go.Figure()
    for j, (n, ((fx, tx, px, _), u)) in enumerate(D.items()):
        f.add_scatter(x=100 * (fx if not kind else tx), y=100 * (tx if not kind else px), mode="lines", name=f"{n} ({u:.2f})" if not kind else n, line=dict(color=CAT[j % 8], width=2.3))
    f.add_scatter(x=[0, 100], y=[0, 100] if not kind else [100 * base] * 2, mode="lines", name="Chance", line=dict(color="#8a7a5c", dash="dash", width=1.4))
    f.update_xaxes(title_text="False alarms, %" if not kind else "Events caught, %", range=[0, 101])
    f.update_yaxes(title_text="Events caught, %" if not kind else "Alarms that were right, %", range=[0, 102])
    return pl.finish(f, 460, True)


def _rel(B, p, A):
    import plotly.graph_objects as go
    f = go.Figure()
    f.add_scatter(x=[0, 100], y=[0, 100], mode="lines", name="Right", line=dict(color="#8a7a5c", dash="dash"))
    x, y, n = (np.array(v, float) for v in zip(*B))
    se = 1.96 * np.sqrt(np.maximum(y * (1 - y), .02) / n)
    f.add_scatter(x=100 * x, y=100 * y, mode="lines+markers", name="Observed", line=dict(color=CAT[0]), marker=dict(size=8 + 22 * n / n.max()), error_y=dict(type="data", array=100 * np.minimum(se, 1 - y), arrayminus=100 * np.minimum(se, y), color=pl.rgba(CAT[0], .4)))
    f.update_xaxes(title_text="Announced probability, %", range=[-2, 102])
    f.update_yaxes(title_text="Observed frequency, %", range=[-2, 102])
    return pl.finish(f, 430, True)


page("events", "Probability of an event", "crisis_alert", "Recession, crossing of a level, large fall: 12 models, ROC, reliability, alarms", "Gives the probability that something happens within the horizon, such as a recession or a crossing of a level, and judges past probabilities.", "Estrella and Mishkin (1998); Kauppi and Saikkonen (2008); Firth (1993); Murphy (1973); DeLong, DeLong and Clarke-Pearson (1988); Berge and Jordà (2011)", "Stata: probit, firthlogit, roctab; R: glm, pROC, verification", "macro", _o1, _c1, "Work out the probability", also=ALL)


# ==================================================================== direction
def _o2(o, x):
    a = data_opts(o, x, "sales", 1, False, 6, "sales", ["promotion"], "Predictors (their values today are used)")
    n = int(x.df[a["y"]].notna().sum())
    pk = picks(a["s"])
    c = st.columns([2.2, 1, 1, 1])
    a["ways"] = o.multi(c[0], "ways", "Point forecasts whose sign is used", list(pk), [k for k in ("theta", "ets", "ar", "drift", "snaive") if k in pk], names=pk)
    a["ref"] = o.sel(c[1], "ref", "Direction against", {"last": "The last value"} | ({"seas": "The same season a year ago"} if a["s"] > 1 else {}))
    a["k"] = o.int(c[2], "k", "Past forecast dates", min(60, max(20, n // 3)), 12, 500)
    a["cost"] = o.num(c[3], "cost", "Cost of a change of position, %", 0., 0., 10., "For the value of the signal.", .05)
    a["seed"], a["step"] = 1, 1
    return a


def _hm(u, v):
    """Henriksson and Merton (1981): exact hypergeometric test."""
    n11, n1, m1, n = (u & v).sum(), u.sum(), v.sum(), len(u)
    return n11 / max(n1, 1) + (~u & ~v).sum() / max((~u).sum(), 1), stats.hypergeom.sf(n11 - 1, n, n1, m1)


def _c2(out, x, a, cb):
    b = Box(x, a)
    y, H, s, n = b.y, b.H, b.s, len(b.y)
    E = fc.origins(n, H, a["k"], 1, max(3 * s, 30))
    A = np.array([np.r_[y[e:e + H], np.full(max(0, e + H - n), np.nan)] for e in E])
    lag = lambda e: np.array([y[e - 1] if a["ref"] == "last" else y[e + h - s * (h // s + 1)] for h in range(H)])
    R = np.array([lag(e) for e in E])
    UP = np.where(np.isfinite(A), A > R, np.nan)
    D, P, now = {}, {}, {}
    for j, k in enumerate(a["ways"]):
        tr = kd.roll(k, y, H, s, E)
        D[kd.QUICK[k]] = tr.F > R
        r = kd.do(k, y, H, s)
        now[kd.QUICK[k]] = r.mean > lag(n)
        Q = tr.Q if tr.Q is not None else fc.pastq(tr)
        P[kd.QUICK[k]] = np.array([[1 - np.interp(R[i, h], np.maximum.accumulate(Q[i, h]) + np.arange(len(TAUS)) * 1e-12, TAUS, 0, 1) if np.isfinite(Q[i, h, 0]) else np.nan for h in range(H)] for i in range(len(E))])
        cb(.6 * (j + 1) / len(a["ways"]))
    # logit on lagged changes, season, predictors
    L = min(4, n // 15)
    t = np.arange(max(L, s if a["ref"] == "seas" else 1), n)
    d = np.diff(y, prepend=y[0]) / (np.std(np.diff(y)) or 1)
    pl_, nw = np.full((len(E), H), np.nan), np.full(H, np.nan)
    for h in range(H):
        rf = np.array([y[i] if a["ref"] == "last" else y[i + 1 + h - s * (h // s + 1)] for i in t])
        V = np.column_stack([d[t - j] for j in range(L)] + [(y[t] - rf) / (np.std(y) or 1)] + ([np.sin(2 * np.pi * (t + 1 + h) / s), np.cos(2 * np.pi * (t + 1 + h) / s)] if s > 1 else []) + ([b.X[t]] if b.X is not None else []))
        V = V[:, V.std(0) > 1e-9]
        q = t + 1 + h
        ok = q < n
        Z = np.where(ok, y[np.minimum(q, n - 1)] > rf, 0).astype(float)
        for i, e in enumerate(E):
            tr_ = q < e
            if 4 < Z[tr_].sum() < tr_.sum() - 4:
                pl_[i, h] = ev.pfit("firth", V[tr_], Z[tr_], V[t == e - 1])[0][0]
        if 4 < Z[ok].sum() < ok.sum() - 4:
            nw[h] = ev.pfit("firth", V[ok], Z[ok], V[-1:])[0][0]
    if np.isfinite(pl_).all():
        D["Logit for the sign"], P["Logit for the sign"], now["Logit for the sign"] = pl_ > .5, pl_, nw > .5
    D["Always the more frequent direction"] = np.array([np.repeat(np.mean(np.diff(y[:e]) > 0) > .5, H) for e in E])
    now["Always the more frequent direction"] = np.repeat(np.mean(np.diff(y) > 0) > .5, H)
    V_ = np.mean([v for k, v in D.items() if k != "Always the more frequent direction"], 0)
    if len(D) > 3:
        D["Majority"], now["Majority"] = V_ > .5, np.mean([v for k, v in now.items() if k != "Always the more frequent direction"], 0) > .5
    ok = np.isfinite(UP)
    hit = {k: 100 * np.mean((v == UP)[ok]) for k, v in D.items()}
    fin = max((k for k in hit if k != "Always the more frequent direction"), key=hit.get)
    out.head()
    out.cards({"Next period": "up" if now[fin][0] else "down", f"In {H} periods": "up" if now[fin][-1] else "down", "Method": fin, "Right directions": f"{hit[fin]:.1f}%", "Always the more frequent direction": f"{hit['Always the more frequent direction']:.1f}%"})
    out.tab("Direction")
    out.table(pd.DataFrame({"Period": b.xl, "Compared with": lag(n)} | {k: np.where(v, "up", "down") for k, v in now.items()}), "Forecast direction")
    if np.isfinite(nw).all():
        out.fig(lambda: cp.groups(np.arange(1, H + 1), {"Probability of a rise": 100 * nw, "One half": np.full(H, 50.)}, "Probability, %", "Horizon", shade=None, dash={"One half": "dash"}, colors={"One half": "#8a7a5c"}), "Probability of a rise, logit")
    out.tab("Is the direction found?")
    b0 = hit["Always the more frequent direction"]
    (out.good if hit[fin] > b0 else out.bad)(f"{fin} finds the direction in {hit[fin]:.1f}% of the cases; always naming the more frequent direction gives {b0:.1f}%.")
    rows, tt = [], []
    for k, v in D.items():
        u, w = v[ok].astype(bool), UP[ok].astype(bool)
        pq = P.get(k)
        z = ok & np.isfinite(pq) if pq is not None else ok & False
        rows.append({"Method": k, "Right, %": hit[k], "Right when up, %": 100 * np.mean(u[w]) if w.any() else np.nan, "Right when down, %": 100 * np.mean(~u[~w]) if (~w).any() else np.nan, "Says up, %": 100 * u.mean(), "Kuipers score": np.mean(u[w]) - np.mean(u[~w]) if w.any() and (~w).any() else np.nan, "AUC": ev.auc(pq[z], UP[z])[0] if z.sum() > 10 else np.nan, "Brier score": np.mean((pq[z] - UP[z]) ** 2) if z.sum() > 10 else np.nan})
        o1 = ok[:, 0]
        u1, w1 = v[o1, 0].astype(bool), UP[o1, 0].astype(bool)
        if 0 < u1.sum() < len(u1) and 0 < w1.sum() < len(w1):
            p_, s_, pv = fe.direction(np.where(w1, 1., -1.), np.where(u1, 1., -1.), np.zeros(len(u1)))
            tt.append(T(f"Pesaran and Timmermann: {k}", "Direction no better than chance", s_, "Normal", pv, "Finds the direction", "Not shown"))
            s_, pv = _hm(u1, w1)
            tt.append(T(f"Henriksson and Merton: {k}", "No ability to time", s_, "Hypergeometric", pv, "Finds the direction", "Not shown"))
            g = np.diff(y)[np.asarray(E)[o1] - 1] if a["ref"] == "last" else (A[o1, 0] - R[o1, 0])
            r_ = np.where(u1, 1, -1) * g
            pu = u1.mean()
            m_ = (2 * pu - 1) * g.mean()
            vv = 4 * pu * (1 - pu) * g.var() / len(g)
            s_ = (r_.mean() - m_) / np.sqrt(vv) if vv > 0 else np.nan
            tt.append(T(f"Anatolyev and Gerko: {k}", "The signal has no value", s_, "Normal", stats.norm.sf(s_), "The signal has value", "Not shown"))
    out.table(pd.DataFrame(rows).sort_values("Right, %", ascending=False), "Hits, all horizons", "Kuipers: share of rises caught minus share of false rises; 0 is chance.", digits=2)
    if H > 1:
        out.fig(lambda: cp.groups(np.arange(1, H + 1), {k: 100 * np.nanmean(np.where(ok, v == UP, np.nan), 0) for k, v in D.items()}, "Right directions, %", "Horizon", shade=None), "Hits by horizon")
    out.tests(tt, "Tests of the direction, one step ahead", "Pesaran and Timmermann (1992); Henriksson and Merton (1981); Anatolyev and Gerko (2005).")
    o1 = np.flatnonzero(ok[:, 0])
    C = pd.crosstab(np.where(D[fin][o1, 0], "says up", "says down"), np.where(UP[o1, 0] == 1, "went up", "went down")).reset_index().rename(columns={"row_0": fin})
    C.columns.name = None
    out.table(C, "Forecast and outcome, one step ahead: " + fin, digits=0)
    out.tab("Value of the signal")
    if (y > 0).all() and a["ref"] == "last":
        g = 100 * (A[o1, 0] / y[E[o1] - 1] - 1)
        cu = {}
        rw = []
        for k in list(D):
            p_ = np.where(D[k][o1, 0], 1., -1.)
            r_ = p_ * g - a["cost"] * np.abs(np.diff(np.r_[0, p_])) / 2
            cu[k] = np.cumsum(r_)
            rw.append({"Method": k, "Mean gain per period, %": r_.mean(), "Std. deviation": r_.std(), "Mean over std. deviation": r_.mean() / r_.std() if r_.std() > 0 else np.nan, "Total, %": r_.sum(), "Largest fall from a peak, %": (np.maximum.accumulate(cu[k]) - cu[k]).max(), "Changes of position": int((np.diff(p_) != 0).sum())})
        cu["Always up"] = np.cumsum(g)
        out.note("The figure asks what a rule that follows the direction would have gained. It is a way to weigh large moves more than small ones, not advice to trade.", "info")
        out.fig(lambda: cp.groups([b.tm[E[i] - 1] for i in o1], cu, "Sum of the gains, %", "Date", shade=None, markers=False), "Following the direction")
        out.table(pd.DataFrame(rw), "Gains", digits=3)
    else:
        w = np.abs(A - R)
        out.table(pd.DataFrame([{"Method": k, "Hits weighted by the size of the move, %": 100 * np.nansum(np.where(ok, w * (v == UP), 0)) / np.nansum(np.where(ok, w, 0))} for k, v in D.items()]), "Large moves count more", digits=1)
    out.tab("Turning points")
    try:
        P_ = desc.bry(y, max(s, 1))
        pk, tr_ = [int(t) for t, k in P_ if k > 0], [int(t) for t, k in P_ if k < 0]
    except (ModelError, ValueError, IndexError):
        P_, pk, tr_ = [], [], []
    if len(P_) >= 3:
        out.fig(lambda: _turn(b, pk, tr_), "Peaks and troughs of the past", "Bry and Boschan (1971) rules.")
        q = sorted((int(t), int(k)) for t, k in P_)
        du = [{"From": b.tl[i], "To": b.tl[j], "Phase": "fall" if k > 0 else "rise", "Periods": j - i, "Change": y[j] - y[i]} for (i, k), (j, _) in zip(q, q[1:])]
        out.table(pd.DataFrame(du), "Phases", digits=2)
        i, k = q[-1]
        ph = "fall" if k > 0 else "rise"
        z = np.array([r["Periods"] for r in du if r["Phase"] == ph], float)
        age = n - 1 - i
        if len(z) > 1:
            hz = [np.mean((z > age + h) & (z >= 1)) / max(np.mean(z > age), 1e-9) if (z > age).any() else np.nan for h in range(1, H + 1)]
            p1 = 1 / z.mean()
            out.table(pd.DataFrame({"Periods from now": range(1, H + 1), f"The {ph} has ended, constant hazard, %": 100 * (1 - (1 - p1) ** np.arange(1, H + 1)), "From the length of past phases, %": 100 * (1 - np.array(hz))}), f"How likely is a turn? The present {ph} is {age} periods old; past ones lasted {z.mean():.1f} on average", digits=1)
        g = V_[:, 0] > .5
        tn = [int(E[i]) for i in range(1, len(E)) if g[i] != g[i - 1]]
        out.note(f"In the test period the majority of the methods changed its direction {len(tn)} times" + (": " + ", ".join(b.tl[min(i, n - 1)] for i in tn[-8:]) + "." if tn else "."), "info")
    else:
        out.note("Fewer than three turning points were found by the rules of Bry and Boschan.", "info")
    before(out, b)


def _turn(b, pk, tr):
    import plotly.graph_objects as go
    f = go.Figure()
    f.add_scatter(x=b.tm, y=b.y, mode="lines", name=b.name, line=dict(color="#3b2f1e", width=1.8))
    f.add_scatter(x=[b.tm[i] for i in pk], y=b.y[pk], mode="markers", name="Peak", marker=dict(size=12, symbol="triangle-down", color=CAT[1]))
    f.add_scatter(x=[b.tm[i] for i in tr], y=b.y[tr], mode="markers", name="Trough", marker=dict(size=12, symbol="triangle-up", color=CAT[2]))
    return pl.finish(f, 420, True)


page("direction", "Direction and turning points", "swap_vert", "Up or down: hits, tests of timing, value of the signal, phases", "Forecasts the sign of the change with point methods and with a logit, tests whether it beats chance, and dates peaks and troughs.", "Pesaran and Timmermann (1992); Henriksson and Merton (1981); Anatolyev and Gerko (2005); Bry and Boschan (1971)", "R: rugarch::DACTest, BCDating", "sales", _o2, _c2, "Forecast the direction", also=ALL)


# ==================================================================== extremes
def _o3(o, x):
    a = data_opts(o, x, "market", 0, False, 20, "returns")
    c = st.columns(4)
    a["side"] = o.sel(c[0], "side", "Which extremes", {"low": "Low values", "high": "High values"})
    a["what"] = o.sel(c[1], "what", "Series", {"lev": "As it is", "dif": "Changes", "log": "Growth rates, %"})
    a["q"] = o.num(c[2], "q", "Threshold, percentile", 90., 75., 99., "Values beyond it are the extremes.", 1.)
    a["blk"] = o.int(c[3], "blk", "Block length for block maxima", 0, 0, 1000, "0: about 25 blocks or more")
    c = st.columns(4)
    a["dyn"] = o.sel(c[0], "dyn", "Changing volatility", {"garch": "GARCH first, extremes of the shocks (McNeil and Frey)", "no": "None: constant"})
    a["p"] = o.num(c[1], "p", "Probability of the quantile, %", 1., .01, 10., None, .5)
    a["ret"] = o.text(c[2], "ret", "Return periods", "20 50 100 250 500")
    a["c"] = o.text(c[3], "c", "A level of interest", "", help="Probability of passing it within the horizon.")
    a["sim"] = 5000
    a["seed"] = 1
    try:
        a["ret"] = sorted({int(float(v)) for v in a["ret"].replace(",", " ").split() if float(v) > 1})
        a["c"] = float(a["c"].replace(",", ".")) if a["c"].strip() else None
    except ValueError:
        st.error("Return periods and the level must be numbers.")
        st.stop()
    return a


def _c3(out, x, a, cb):
    b = Box(x, a)
    y = b.y
    if a["what"] == "log" and (y <= 0).any():
        raise ModelError("Growth rates need positive values.")
    z = y if a["what"] == "lev" else np.diff(y) if a["what"] == "dif" else 100 * np.diff(np.log(y))
    tm, tl = b.tm[len(b.tm) - len(z):], b.tl[len(b.tl) - len(z):]
    sg = 1 if a["side"] == "high" else -1
    v = sg * z
    n, H = len(z), b.H
    if n < 80:
        raise ModelError("Extremes need at least 80 periods.")
    u = float(np.percentile(v, a["q"]))
    ex = v[v > u] - u
    if len(ex) < 15:
        raise ModelError("Fewer than 15 values lie beyond the threshold. Lower the percentile.")
    k, s, C, ll = ev.gpd(ex)
    se = np.sqrt(np.diag(C))
    th, cl = ev.extremal(v, u)
    zu = len(ex) / n

    def level(m, k=k, s=s, zu=zu):
        r = m * zu
        return u + (s * np.log(r) if abs(k) < 1e-6 else s / k * (r ** k - 1))

    def ret_ci(m):
        g = np.array([(level(m, k + d1, s + d2, zu + d3) - level(m, k - d1, s - d2, zu - d3)) / 2e-4 for d1, d2, d3 in np.eye(3) * 1e-4])
        V = np.zeros((3, 3))
        V[:2, :2], V[2, 2] = C, zu * (1 - zu) / n
        w = 1.96 * np.sqrt(max(g @ V @ g, 0))
        return level(m) - w, level(m) + w
    p = a["p"] / 100
    qv = level(1 / p) if p < zu else float(np.quantile(v, 1 - p))
    es = (qv + s - k * u) / (1 - k) if k < 1 else np.inf
    g = np.random.default_rng(a["seed"])
    nm = b.name if a["what"] == "lev" else ("Change of " if a["what"] == "dif" else "Growth of ") + b.name + (", %" if a["what"] == "log" else "")
    if a["dyn"] == "garch":
        sd0 = z.std()
        m = garch.Garch(v / sd0, "garch", "std", 1, 1, 1, 0).fit()
        e = np.asarray(m.e, float) / np.sqrt(np.asarray(m.h, float))
        uz = float(np.percentile(e, a["q"]))
        kz, sz, Cz, _ = ev.gpd(e[e > uz] - uz)
        zz = (e > uz).mean()

        def shocks(shape):
            r = g.choice(e, shape)
            t_ = r > uz
            r[t_] = uz + stats.genpareto.rvs(kz, scale=sz, size=int(t_.sum()), random_state=g)
            return r
        _, V1 = m.forecast(H, 200, 1)
        nb = dict(zip(getattr(m, "names", []), m.b))
        # recursion with drawn shocks
        S0, h0 = m.forecast(H, a["sim"], a["seed"])
        U = shocks((a["sim"], H))
        P = S0.mean(0) + np.sqrt(h0) * U
        P *= sd0
        ez = sz / (1 - kz) if kz < 1 else np.nan
        qz = uz + (sz / kz * ((p / zz) ** -kz - 1) if abs(kz) > 1e-6 else -sz * np.log(p / zz)) if p < zz else np.quantile(e, 1 - p)
        now = (S0.mean(0)[0] + np.sqrt(h0[:, 0].mean()) * qz) * sd0
        nes = (S0.mean(0)[0] + np.sqrt(h0[:, 0].mean()) * ((qz + sz - kz * uz) / (1 - kz))) * sd0 if kz < 1 else np.nan
        vol = np.sqrt(np.asarray(m.h)) * sd0
    else:
        P = g.choice(v, (a["sim"], H))
        t_ = P > u
        P[t_] = u + stats.genpareto.rvs(k, scale=s, size=int(t_.sum()), random_state=g)
        now, nes, vol = qv, es, None
    M = P.max(1)
    cb(.5)
    side = "above" if sg > 0 else "below"
    out.head()
    out.cards({f"Quantile {a['p']:g}%, next period": sg * now, "Mean beyond it": sg * nes, "Shape of the tail ξ": k, "Extremes": len(ex), "Extremal index": th, f"Expected extreme in {H} periods": sg * M.mean()})
    tail = "heavy: very large values are possible" if k > .05 else "bounded" if k < -.05 else "thin, like the exponential"
    out.good(f"The tail is {tail} (ξ = {k:.3f}, standard error {se[0]:.3f}). With probability {a['p']:g}% the next value lies {side} {cell(sg * now, 3)}.")
    out.tab("Forecast of extremes")
    qs = [.05, .25, .5, .75, .95, .99]
    out.table(pd.DataFrame([{"Quantity": f"Largest value in {H} periods" if sg > 0 else f"Smallest value in {H} periods", "Mean": sg * M.mean()} | {f"{100 * q:g}%": sg * np.quantile(M, q) for q in qs}]), "Distribution of the extreme within the horizon", "From simulated futures" + (" with changing volatility and extreme shocks." if a["dyn"] == "garch" else "; extremes come from the fitted tail."), digits=3)
    out.fig(lambda: cp.hist(sg * M, f"Extreme of {nm} within {H} periods", 60), "The extreme within the horizon")
    c0 = a["c"]
    lv = sorted({float(f"{sg * level(m):.3g}") for m in a["ret"] if m * zu > 1} | ({c0} if c0 is not None else set()))
    run = np.maximum.accumulate(P, 1)
    out.table(pd.DataFrame([{"Level": l} | {f"Within {h}": 100 * (run[:, h - 1] > sg * l).mean() for h in sorted({1, max(1, H // 4), max(1, H // 2), H})} for l in lv]), f"Probability of passing a level, %", digits=2)
    if vol is not None:
        out.fig(lambda: cp.groups(tm, {"Values": z, f"Quantile {a['p']:g}% known one period before": np.r_[np.full(len(z) - len(vol), np.nan), sg * (np.r_[np.full(1, np.nan), (v / sd0 - np.asarray(m.e))[1:] * sd0][-len(vol):] + vol * qz)]}, nm, "", shade=None, markers=False, colors={"Values": "#9b8d74"}), "Values and moving quantile")
    out.tab("Return levels")
    rl = [{"Once in … periods": m, "Level": sg * level(m), "95% low": sg * (ret_ci(m)[0] if sg > 0 else ret_ci(m)[1]), "95% high": sg * (ret_ci(m)[1] if sg > 0 else ret_ci(m)[0]), "Times it was passed": int((v > level(m)).sum()), "Expected times": n / m} for m in a["ret"] if m * zu > 1]
    out.table(pd.DataFrame(rl), "Return levels from the tail", "Levels passed once in so many periods on average.", digits=3)
    R = np.geomspace(1.2 / zu, max(5 * n, 1000), 60)
    vs = np.sort(v)[::-1][:len(ex)]
    out.fig(lambda: cp.curve(R, sg * np.array([level(m) for m in R]), sg * np.array([ret_ci(m)[0 if sg > 0 else 1] for m in R]), sg * np.array([ret_ci(m)[1 if sg > 0 else 0] for m in R]), "Return period", nm, logx=True, name="Level", more={"Observed": ((n + 1) / np.arange(1, len(vs) + 1), sg * vs)}), "Return level plot")
    B = a["blk"] or max(5, min(n // 25, 60))
    nb_ = n // B
    X = v[-nb_ * B:].reshape(nb_, B).max(1)
    if nb_ >= 12:
        w, Cg, lg = ev.gev(X)
        w2, C2, l2 = ev.gev(X, np.linspace(-1, 1, nb_))
        sg_ = np.sqrt(np.diag(Cg))
        out.table(pd.DataFrame({"Parameter": ["Location μ", "Scale σ", "Shape ξ"], "Estimate": w, "Std. error": sg_}), f"Block maxima: generalised extreme value distribution, {nb_} blocks of {B}", "" if sg > 0 else "Estimated on the values with the sign turned.")
        ks = stats.kstest(X, lambda q: stats.genextreme.cdf(q, -w[2], w[0], w[1]))
        w0 = optimize_gumbel(X)
        out.tests([T("Likelihood ratio: Gumbel", "ξ = 0", 2 * (lg - w0), "χ²(1)", stats.chi2.sf(max(2 * (lg - w0), 0), 1), "The tail is not exponential", "Gumbel is enough"), T("Likelihood ratio: trend in the location", "The extremes do not change over time", 2 * (l2 - lg), "χ²(1)", stats.chi2.sf(max(2 * (l2 - lg), 0), 1), "Extremes change over time", "No trend shown"), T("Kolmogorov and Smirnov", "The distribution is right", ks.statistic, "KS", ks.pvalue, "It does not fit", "No fault found")], "Tests on block maxima")
        out.table(pd.DataFrame([{"Once in … blocks": m, "Level": sg * ev.gevq(*w, 1 - 1 / m)} for m in (5, 10, 20, 50, 100)]), "Return levels from block maxima", digits=3)
    out.tab("Is the threshold right?")
    U = np.quantile(v, np.linspace(.7, .985, 24))
    me = [(q, (v[v > q] - q).mean(), 1.96 * (v[v > q] - q).std() / np.sqrt((v > q).sum())) for q in U if (v > q).sum() > 5]
    out.fig(lambda: cp.curve(np.array([q[0] for q in me]), np.array([q[1] for q in me]), np.array([q[1] - q[2] for q in me]), np.array([q[1] + q[2] for q in me]), "Threshold" + (" (sign turned)" if sg < 0 else ""), "Mean excess", vline=u, name="Mean excess"), "Mean excess", "Choose a threshold after which the line is straight. Rising: heavy tail.")
    K = []
    for q in U:
        w = v[v > q] - q
        if len(w) >= 15:
            kk, ss, CC, _ = ev.gpd(w)
            K.append((q, kk, 1.96 * np.sqrt(CC[0, 0]), ss - kk * q))
    out.fig(lambda: cp.curve(np.array([q[0] for q in K]), np.array([q[1] for q in K]), np.array([q[1] - q[2] for q in K]), np.array([q[1] + q[2] for q in K]), "Threshold", "Shape ξ", vline=u, zero=True, name="ξ"), "Shape by threshold", "It should be stable to the right of the chosen threshold.")
    if (v > 0).sum() > 30:
        J = np.arange(5, max(8, min(int((v > 0).sum() * .3), 200)))
        hh = np.array([ev.hill(v, j) for j in J])
        out.fig(lambda: cp.curve(J.astype(float), hh, hh * (1 - 1.96 / np.sqrt(J)), hh * (1 + 1.96 / np.sqrt(J)), "Number of extremes used", "Hill estimate of ξ", name="Hill"), "Hill plot", "For heavy tails only.")
    out.tab("Does the tail fit?")
    out.table(pd.DataFrame({"Parameter": ["Shape ξ", "Scale σ"], "Estimate": [k, s], "Std. error": se, "95% low": [k - 1.96 * se[0], s - 1.96 * se[1]], "95% high": [k + 1.96 * se[0], s + 1.96 * se[1]]}), "Generalised Pareto distribution of the extremes")
    F = stats.genpareto.cdf(np.sort(ex), k, scale=s)
    i = (np.arange(len(ex)) + .5) / len(ex)
    ad = -len(ex) - np.mean((2 * np.arange(1, len(ex) + 1) - 1) * (np.log(np.clip(F, 1e-12, 1)) + np.log(np.clip(1 - F[::-1], 1e-12, 1))))
    sim = []
    for _ in range(199):
        r = np.sort(stats.genpareto.rvs(k, scale=s, size=len(ex), random_state=g))
        try:
            k1, s1, _, _ = ev.gpd(r)
        except (ValueError, ModelError):
            continue
        G = stats.genpareto.cdf(r, k1, scale=s1)
        sim.append(-len(r) - np.mean((2 * np.arange(1, len(r) + 1) - 1) * (np.log(np.clip(G, 1e-12, 1)) + np.log(np.clip(1 - G[::-1], 1e-12, 1)))))
    ex0 = -len(ex) * (np.log(ex.mean()) + 1)
    gp = np.diff(np.flatnonzero(v > u))
    out.tests([T("Anderson and Darling", "The tail is generalised Pareto", ad, "Bootstrap, 199 samples", (1 + np.sum(np.array(sim) >= ad)) / (len(sim) + 1), "It does not fit", "No fault found"), T("Likelihood ratio: exponential tail", "ξ = 0", 2 * (ll - ex0), "χ²(1)", stats.chi2.sf(max(2 * (ll - ex0), 0), 1), "Not exponential", "Exponential is enough"), T("Kolmogorov and Smirnov on the times between extremes", "Extremes arrive at random", *(lambda r: (r.statistic, "KS", r.pvalue))(stats.kstest(gp * zu, "expon")), "They come in clusters or at regular times", "No pattern shown")], "Tests")
    out.fig(lambda: cp.scatter(stats.genpareto.ppf(i, k, scale=s), np.sort(ex), "Quantiles of the model", "Observed excess", fit=False, zero=False), "Quantile plot of the tail", "Points should lie on the diagonal.")
    out.fig(lambda: _ext(tm, z, sg * u, v > u, nm), "The extremes in time", f"{len(cl)} clusters. Extremal index {th:.2f}: 1 means that extremes come alone; {th:.2f} means about {1 / th:.1f} in a row.")
    j = np.argsort(-v)[:15]
    out.table(pd.DataFrame({"Period": [tl[i] for i in j], "Value": z[j], "Return period by the model": [1 / (zu * stats.genpareto.sf(v[i] - u, k, scale=s)) if v[i] > u else np.nan for i in j]}), "The 15 largest extremes", digits=3)
    if n > 300:
        out.tab("Past quantiles")
        m0 = max(250, n // 2)
        h_ = np.zeros(n - m0)
        qh = np.empty(n - m0)
        for r, t_ in enumerate(range(m0, n)):
            if r % 20 == 0:
                w = v[:t_]
                if a["dyn"] == "garch":
                    mm = garch.Garch(w / sd0, "garch", "std", 1, 1, 1, 0).fit()
                    bb = mm
                uu = np.percentile(w, a["q"])
                k1, s1, _, _ = ev.gpd(w[w > uu] - uu)
                z1 = (w > uu).mean()
            qh[r] = uu + s1 / k1 * ((p / z1) ** -k1 - 1) if p < z1 and abs(k1) > 1e-6 else np.quantile(w, 1 - p)
            h_[r] = v[t_] > qh[r]
        S = {"Constant tail": (qh, h_)}
        if a["dyn"] == "garch":
            q1 = np.r_[np.full(n - len(vol), np.nan), (v / sd0 - np.asarray(m.e))[-len(vol):] * sd0 + vol * qz][m0:]
            S["GARCH and extreme shocks (parameters of the whole sample)"] = (q1, (v[m0:] > q1).astype(float))
        rr = []
        for q_, (_, I) in S.items():
            w = garch.kupiec(I, p)
            rr += [T(f"Kupiec: {q_}", f"Passed in {a['p']:g}% of the periods", w[0], "χ²(1)", w[1], "Wrong share", "No fault found"), T(f"Christoffersen: {q_}", "No groups of misses", w[2], "χ²(1)", w[3], "Misses in groups", "No fault found")]
        out.table(pd.DataFrame([{"Model": q_, "Periods": n - m0, "Times passed": int(I.sum()), "Expected": p * (n - m0), "Share, %": 100 * I.mean()} for q_, (_, I) in S.items()]), "How often the quantile was passed", digits=2)
        out.tests(rr, "Tests of the quantile")
        out.fig(lambda: cp.groups(tm[m0:], {"Values": z[m0:]} | {q_: sg * w[0] for q_, w in S.items()}, nm, "", shade=None, markers=False, colors={"Values": "#9b8d74"}), "Quantiles given at each date")
    before(out, b)


def optimize_gumbel(X):
    from scipy import optimize
    f = lambda v: len(X) * v[1] + ((X - v[0]) / np.exp(v[1]) + np.exp(-(X - v[0]) / np.exp(v[1]))).sum()
    s = np.sqrt(6) / np.pi * X.std()
    return -optimize.minimize(f, [X.mean() - .5772 * s, np.log(s)], method="Nelder-Mead", options=dict(maxiter=4000)).fun


def _ext(t, z, u, o, nm):
    import plotly.graph_objects as go
    f = go.Figure()
    f.add_scatter(x=t, y=z, mode="lines", name=nm, line=dict(color="#9b8d74", width=1.2))
    i = np.flatnonzero(o)
    f.add_scatter(x=[t[j] for j in i], y=z[i], mode="markers", name="Extreme", marker=dict(size=7, color=CAT[1]))
    f.add_hline(y=u, line=dict(color=CAT[0], dash="dash"))
    f.update_yaxes(title_text=nm)
    return pl.finish(f, 400, True)


page("extremes", "Extreme values", "thunderstorm", "Peaks over a threshold, block maxima, return levels, extremes within the horizon", "Forecasts values that are rarely seen: how large the largest fall or rise within the horizon may be, and how often a level is passed.", "Coles (2001); Pickands (1975); McNeil and Frey (2000); Ferro and Segers (2003); Hill (1975)", "R: extRemes, ismev, evir, POT; Stata: extreme", "market", _o3, _c3, "Study the extremes", also=ALL)


# ==================================================================== growth at risk
def _o4(o, x):
    a = data_opts(o, x, "macro", 1, False, 4, "growth", ["spread", "unemployment"], "Conditions today (financial and economic)")
    c = st.columns(4)
    a["avg"] = o.sel(c[0], "avg", "What is forecast", {"mean": "The mean over the horizon", "end": "The value at the horizon"})
    a["lev"] = o.sel(c[1], "lev", "Risk level, %", [1, 5, 10], index=1)
    a["L"] = o.int(c[2], "L", "Lags of the target", 1, 0, 8)
    a["k"] = o.int(c[3], "k", "Past forecast dates", 60, 15, 400)
    a["seed"], a["step"] = 1, 1
    if not a["X"]:
        st.warning("Choose at least one condition.")
        st.stop()
    return a


PQ = np.array([.05, .25, .5, .75, .95])


def _c4(out, x, a, cb):
    from engine.qr import rqs
    b = Box(x, a)
    y, h, n = b.y, b.H, len(b.y)
    L = max(a["L"], 0)
    t = np.arange(max(L - 1, 0), n)
    V = np.column_stack([y[t - j] for j in range(L)] + [b.X[t]])
    nm = [f"{b.name}, today" if j == 0 else f"{b.name}, {j} before" for j in range(L)] + b.xn
    Z = np.array([np.nan if q + h >= n else y[q + 1:q + h + 1].mean() if a["avg"] == "mean" else y[q + h] for q in t])
    ok = np.isfinite(Z)
    if ok.sum() < 40:
        raise ModelError("Growth at risk needs at least 40 complete cases.")
    lev = a["lev"] / 100
    m, s = V[ok].mean(0), np.where(V[ok].std(0) > 0, V[ok].std(0), 1)
    D = lambda W, m=m, s=s: np.column_stack([np.ones(len(W)), (W - m) / s])

    def qrf(X, Y, W, p=PQ):
        B = np.asarray(rqs(X, Y, p))
        B = B if B.shape[0] == len(p) else B.T
        return np.sort(W @ B.T, 1), B
    Qc, B = qrf(D(V[ok]), Z[ok], D(V))
    Qu = np.quantile(Z[ok], PQ)
    use = [0, 1, 3, 4]
    G = [ev.gar(q[use], PQ[use], lev) for q in Qc]
    cb(.45)
    U = ev.gar(Qu[use], PQ[use], lev)
    now = G[-1]
    ql = lambda g: float(np.interp(lev, TAUS, g["Q"]))
    out.head()
    what = f"Mean {b.name} over the next {h} periods" if a["avg"] == "mean" else f"{b.name} in {h} periods"
    out.cards({f"{a['lev']}% quantile (at risk)": ql(now), "Expected shortfall": now["es"], "Median": now["med"], f"{100 - a['lev']}% quantile": float(np.interp(1 - lev, TAUS, now["Q"])), "Expected longrise": now["lr"], "Probability below zero": f"{100 * now['cdf'](0):.1f}%"})
    w = ql(now) < ql(U)
    (out.bad if w else out.good)(f"{what}: with probability {a['lev']}% it falls below {cell(ql(now), 3)}. Without looking at the conditions the figure is {cell(ql(U), 3)}, so the risk today is {'higher' if w else 'lower'} than usual.")
    out.tab("Risk today")
    lo, hi = min(now["Q"][0], U["Q"][0]), max(now["Q"][-1], U["Q"][-1])
    g = np.linspace(lo - .1 * (hi - lo), hi + .1 * (hi - lo), 300)
    out.fig(lambda: _dens(g, {"Today": now["pdf"](g), "Without conditions": U["pdf"](g)}, ql(now), what), "Distribution today", f"Shaded: the worst {a['lev']}%.")
    P = {"Today": now, "Without conditions": U}
    kl = lambda p, q: np.trapezoid(np.maximum(p(g), 1e-12) * np.log(np.maximum(p(g), 1e-12) / np.maximum(q(g), 1e-12)) * (g < now["med"]), g)
    ku = lambda p, q: np.trapezoid(np.maximum(p(g), 1e-12) * np.log(np.maximum(p(g), 1e-12) / np.maximum(q(g), 1e-12)) * (g >= now["med"]), g)
    out.table(pd.DataFrame([{"Distribution": k, "Mean": v["mean"], "Median": v["med"], f"{a['lev']}% quantile": ql(v), "Expected shortfall": v["es"], "Expected longrise": v["lr"], "Probability below zero, %": 100 * v["cdf"](0), "Location": v["par"][0], "Scale": v["par"][1], "Skewness parameter": v["par"][2], "Degrees of freedom": v["par"][3]} for k, v in P.items()]), "Skewed t distributions", digits=3)
    out.cards({"Downside entropy": float(kl(now["pdf"], U["pdf"])), "Upside entropy": float(ku(now["pdf"], U["pdf"]))})
    out.note("Downside entropy: how much more weight than usual lies below the median. Positive: more risk of low values.", "info")
    if True:
        TS = []
        for q in sorted({1, max(1, h // 2), h, 2 * h}):
            z = np.array([np.nan if c + q >= n else y[c + 1:c + q + 1].mean() if a["avg"] == "mean" else y[c + q] for c in t])
            o_ = np.isfinite(z)
            if o_.sum() >= 40:
                Q1, _ = qrf(D(V[o_]), z[o_], D(V[-1:]))
                r = ev.gar(Q1[0][use], PQ[use], lev)
                TS.append({"Horizon": q, f"{a['lev']}% quantile": ql(r), "Expected shortfall": r["es"], "Median": r["med"], f"{100 - a['lev']}% quantile": float(np.interp(1 - lev, TAUS, r["Q"]))})
        TS = pd.DataFrame(TS)
        out.table(TS, "Term structure of the risk", digits=3)
        if len(TS) > 1:
            out.fig(lambda: cp.groups(TS["Horizon"], {c: TS[c] for c in TS.columns[1:]}, what.split(" over")[0].split(" in ")[0], "Horizon", shade=None), "Risk by horizon")
    out.tab("Risk through time")
    tt = [b.tm[i] for i in t]
    S = {"Median": [r["med"] for r in G], f"{a['lev']}% quantile": [ql(r) for r in G], f"{100 - a['lev']}% quantile": [float(np.interp(1 - lev, TAUS, r["Q"])) for r in G]}
    out.fig(lambda: cp.groups(tt, S | {"What happened": Z}, what, "Date of the forecast", shade=None, markers=False, colors={"What happened": "#3b2f1e"}), "Quantiles given the conditions of each date", "Estimated with the whole sample. When the lower line falls and the upper one stays, the risk is on one side.")
    out.fig(lambda: cp.groups(tt, {"Expected shortfall": [r["es"] for r in G], "Expected longrise": [r["lr"] for r in G]}, what, "Date", shade=None, markers=False), "Expected shortfall and longrise")
    ent = [np.trapezoid(np.maximum(r["pdf"](g), 1e-12) * np.log(np.maximum(r["pdf"](g), 1e-12) / np.maximum(U["pdf"](g), 1e-12)) * (g < r["med"]), g) for r in G]
    out.fig(lambda: cp.groups(tt, {"Downside entropy": ent}, "Entropy", "Date", shade=None, markers=False), "Downside entropy", "Peaks: more weight than usual on low values.")
    pr = [100 * r["cdf"](0) for r in G]
    out.fig(lambda: cp.groups(tt, {"Probability below zero": pr}, "%", "Date", shade=None, markers=False), "Probability of a value below zero")
    xs = [i for i in np.linspace(0, len(G) - 1, 60).astype(int)]
    gg = np.linspace(np.quantile(Z[ok], .001) - Z[ok].std(), np.quantile(Z[ok], .999) + Z[ok].std(), 80)
    out.fig(lambda: _surf([str(b.tl[t[i]]) for i in xs], gg, np.array([G[i]["pdf"](gg) for i in xs]), what), "The distribution through time")
    out.table(pd.DataFrame({"Date": [b.tl[i] for i in t], "Expected shortfall": [r["es"] for r in G], f"{a['lev']}% quantile": S[f"{a['lev']}% quantile"], "Median": S["Median"], "Probability below zero, %": pr, "What happened": Z}).iloc[::-1].head(40), "The last dates", digits=3)
    out.tab("What moves the risk")
    pp = np.array([.05, .1, .2, .3, .4, .5, .6, .7, .8, .9, .95])
    _, B9 = qrf(D(V[ok]), Z[ok], D(V[-1:]), pp)
    ols = np.linalg.lstsq(D(V[ok]), Z[ok], rcond=None)[0]
    rg = np.random.default_rng(1)
    lb = max(h, int(ok.sum() ** (1 / 3)))
    X0, Z0 = D(V[ok]), Z[ok]
    BB = []
    for _ in range(200):
        i = (rg.integers(0, len(X0) - lb, len(X0) // lb + 1)[:, None] + np.arange(lb)).ravel()[:len(X0)]
        BB.append(qrf(X0[i], Z0[i], X0[:1], pp)[1])
    se = np.std(BB, 0)
    cb(.65)
    for j, q in enumerate(nm):
        out.fig(lambda j=j: cp.curve(100 * pp, B9[:, 1 + j], B9[:, 1 + j] - 1.645 * se[:, 1 + j], B9[:, 1 + j] + 1.645 * se[:, 1 + j], "Quantile, %", "Effect of one std. deviation", zero=True, hline=ols[1 + j], markers=True, name="Quantile regression"), "Effect on each quantile: " + q, "Band: 90%, block bootstrap. Dashed: least squares. An effect that is larger on the left moves the risk more than the middle.")
    d = np.array([q[0] - q[-1] for q in BB])
    out.tests([T(q, "Same effect at 5% and at 95%", (B9[0, 1 + j] - B9[-1, 1 + j]) / d[:, 1 + j].std(), "Normal, block bootstrap", 2 * stats.norm.sf(abs(B9[0, 1 + j] - B9[-1, 1 + j]) / d[:, 1 + j].std()), "The two tails react differently", "No difference shown") for j, q in enumerate(nm)], "Do the tails react differently?")
    sc_ = np.array([-2, -1, 0, 1, 2.])
    rows = []
    for j, q in enumerate(nm):
        for k in sc_:
            W = V[-1:].copy()
            W[0, j] = m[j] + k * s[j]
            r = ev.gar(qrf(X0, Z0, D(W))[0][0][use], PQ[use], lev)
            rows.append({"Condition": q, "Its value": f"mean {k:+.0f} std. dev." if k else "mean", f"{a['lev']}% quantile": ql(r), "Median": r["med"], "Expected shortfall": r["es"], "Probability below zero, %": 100 * r["cdf"](0)})
    out.table(pd.DataFrame(rows), "What if one condition changes?", "The others keep the value of today.", digits=3)
    out.tab("Test period")
    K = np.arange(max(40, n - h - a["k"]), n - h)
    K = K[K >= t[0]]
    if len(K) >= 12:
        A = np.array([Z[np.flatnonzero(t == q)[0]] for q in K])
        q1, q0, pits, p0 = [], [], [], []
        full = np.array([.05, .1, .25, .5, .75, .9, .95])
        for i, q in enumerate(K):
            tr = t + h <= q
            mm, ss = V[tr].mean(0), np.where(V[tr].std(0) > 0, V[tr].std(0), 1)
            c, _ = qrf(D(V[tr], mm, ss), Z[tr], D(V[t == q], mm, ss), np.unique(np.r_[lev, full]))
            q1.append(c[0]), q0.append(np.quantile(Z[tr], np.unique(np.r_[lev, full])))
            r = ev.gar(np.interp(PQ[use], np.unique(np.r_[lev, full]), c[0]), PQ[use], lev)
            pits.append(r["cdf"](A[i]))
        q1, q0, tp = np.array(q1), np.array(q0), np.unique(np.r_[lev, full])
        pin = lambda Q: np.maximum(tp * (A[:, None] - Q), (tp - 1) * (A[:, None] - Q))
        l1, l0 = pin(q1), pin(q0)
        j = int(np.argmin(np.abs(tp - lev)))
        gain = 100 * (1 - l1[:, j].mean() / l0[:, j].mean())
        (out.good if gain > 0 else out.bad)(f"At past dates the conditions {'lowered' if gain > 0 else 'raised'} the loss of the {a['lev']}% quantile by {abs(gain):.1f}%.")
        out.table(pd.DataFrame([{"Quantile, %": 100 * v, "Loss with conditions": l1[:, i].mean(), "Loss without": l0[:, i].mean(), "Gain, %": 100 * (1 - l1[:, i].mean() / l0[:, i].mean()), "Outcomes below, %": 100 * (A <= q1[:, i]).mean()} for i, v in enumerate(tp)]), "Quantile losses out of sample", digits=4)
        rr = []
        for i, v in enumerate(tp):
            s_, p = sc.dm(l1[:, i], l0[:, i], h)
            if np.isfinite(s_):
                rr.append(T(f"Diebold and Mariano, {100 * v:g}% quantile", "The conditions do not matter", s_, "t", p, "Better with conditions" if s_ < 0 else "Worse with conditions", "No clear difference"))
        I = (A <= q1[:, j]).astype(int)
        w_ = garch.kupiec(I, lev)
        rr.append(T("Kupiec, quantile at risk", "The right share falls below", w_[0], "χ²(1)", w_[1], "Wrong share", "No fault found"))
        out.tests(rr, "Tests", "Horizons overlap, so the variance allows for memory.")
        out.fig(lambda: cp.groups([b.tm[i] for i in K], {f"{a['lev']}% quantile with conditions": q1[:, j], "Without conditions": q0[:, j], "What happened": A}, what, "Date of the forecast", shade=None, markers=False, colors={"What happened": "#3b2f1e"}), "Quantile at risk given at each date")
        z = np.sort(np.array(pits))
        c = 1.34 / np.sqrt(len(z))
        gx = np.linspace(0, 1, 101)
        out.fig(lambda: cp.curve(gx, np.searchsorted(z, gx, side="right") / len(z), np.clip(gx - c, 0, 1), np.clip(gx + c, 0, 1), "Probability given by the model", "Share of the outcomes", name="Outcomes"), "Calibration of the distribution", "The line should stay inside the band (Rossi and Sekhposyan 2019).")
    else:
        out.note("The series is too short for a test period.", "info")
    before(out, b)


def _dens(g, D, q, what):
    import plotly.graph_objects as go
    f = go.Figure()
    for j, (n, d) in enumerate(D.items()):
        f.add_scatter(x=g, y=d, mode="lines", name=n, line=dict(color=CAT[0] if j == 0 else "#8a7a5c", width=2.6, dash=None if j == 0 else "dash"))
    i = g <= q
    f.add_scatter(x=np.r_[g[i], g[i][::-1]], y=np.r_[next(iter(D.values()))[i], np.zeros(i.sum())], fill="toself", mode="lines", line=dict(width=0), fillcolor=pl.rgba(CAT[1], .35), name="At risk")
    f.update_xaxes(title_text=what)
    f.update_yaxes(title_text="Density")
    return pl.finish(f, 420, True)


def _surf(t, g, Z, what):
    import plotly.graph_objects as go
    from ui.plots import scale
    f = go.Figure(go.Surface(x=np.arange(len(t)), y=g, z=Z.T, colorscale=scale(), showscale=False))
    k = np.linspace(0, len(t) - 1, 6).astype(int)
    f.update_layout(scene=dict(xaxis=dict(title="", tickvals=k, ticktext=[t[i] for i in k]), yaxis=dict(title=what[:28]), zaxis=dict(title="Density"), camera=dict(eye=dict(x=-1.6, y=-1.5, z=.9)), aspectratio=dict(x=1.7, y=1, z=.7)))
    return pl.finish(f, 560, False, False)


page("gar", "Growth at risk", "trending_down", "The whole distribution given today's conditions: quantile at risk, shortfall, term structure", "Quantile regressions on the conditions of today give the distribution of future growth; a skewed t joins the quantiles.", "Adrian, Boyarchenko and Giannone (2019); Azzalini and Capitanio (2003); Rossi and Sekhposyan (2019)", "IMF GaR tool; R: quantreg", "macro", _o4, _c4, "Measure the risk", also=ALL)
