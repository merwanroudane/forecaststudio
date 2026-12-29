"""Foresight, second part: Delphi, expert distributions, horizon scanning, futures wheel, robust decisions, long-run growth, population, reference class.

Developed by Dr Merwan Roudane (merwanroudane920@gmail.com, https://github.com/merwanroudane).
"""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from scipy import stats
from engine import fores as F
from engine.base import ModelError
from ui import cp, plots as pl
from ui.colors import CAT
from .foresight import GREY, INK, NC, dots
from .page import T, page
from .sheet import clean, names, sheet, square


# ==================================================================== Delphi
def _dl0():
    g = np.random.default_rng(7)
    q = [("Share of renewables in 2040, %", 35, 14, .45), ("Non-oil exports in 2040, % of all", 30, 10, .5), ("Year of the peak in oil demand", 2036, 6, .35), ("Unemployment in 2040, %", 9, 3, .15)]
    r = []
    for t, m, s, pull in q:
        a = np.round(g.normal(m, s, 12), 0)
        b = np.round(a + pull * (np.median(a) - a) * g.uniform(.4, 1.6, 12), 0)
        c = np.round(b + .6 * pull * (np.median(b) - b) * g.uniform(.3, 1.6, 12), 0)
        r += [(t, f"Expert {i + 1}", a[i], b[i], c[i], int(g.integers(2, 6))) for i in range(12)]
    return pd.DataFrame(r, columns=["Question", "Expert", "Round 1", "Round 2", "Round 3", "Confidence (1 to 5)"])


def _o1(o, x):
    a = {}
    a["D"] = sheet(o, "D", "Answers", _dl0(), rows="dynamic", height=330, help="One row for each expert and question. Leave Round 3 empty when there were two rounds. Confidence is optional.")
    c = st.columns(4)
    a["iqr"] = o.num(c[0], "iqr", "Consensus: middle half within, % of the median", 25., 1., 200., "Spread between the quartiles divided by the median.", 5.)
    a["st"] = o.num(c[1], "st", "Stable: change of the median below, %", 10., 1., 100., None, 5.)
    a["out"] = o.num(c[2], "out", "Outlier beyond … times the middle half", 1.5, .5, 5., None, .5)
    return a


def _box(G, xt, ref=None):
    f = go.Figure()
    for j, (k, v) in enumerate(G.items()):
        f.add_box(x=v, name=k, boxpoints="all", jitter=.4, pointpos=0, marker=dict(color=CAT[j % len(CAT)], size=7), line=dict(width=2), fillcolor=pl.rgba(CAT[j % len(CAT)], .15), orientation="h", showlegend=False)
    f.update_xaxes(title_text=xt)
    f.update_yaxes(autorange="reversed")
    return pl.finish(f, 90 + 70 * len(G), unified=False)


def _c1(out, x, a, cb):
    D = a["D"].copy()
    RR = ["Round 1", "Round 2", "Round 3"]
    for k in RR + ["Confidence (1 to 5)"]:
        D[k] = pd.to_numeric(D[k], errors="coerce")
    D = D[D["Question"].notna() & D["Round 1"].notna()]
    rounds = [k for k in RR if D[k].notna().sum() >= 3]
    if not len(D) or len(rounds) < 1:
        raise ModelError("At least one question with three answers is needed.")
    last = rounds[-1]
    rows, te, ol, fin = [], [], [], []
    for q, g in D.groupby("Question", sort=False):
        V = {k: g[k].dropna().to_numpy(float) for k in rounds}
        if len(V[last]) < 3:
            continue
        for k, v in V.items():
            q1, m, q3 = np.quantile(v, [.25, .5, .75])
            ag = np.mean(np.abs(v - m) <= .1 * abs(m)) if m else np.nan
            rows.append({"Question": q, "Round": k, "Experts": len(v), "Median": m, "Lower quartile": q1, "Upper quartile": q3, "Middle half / median, %": 100 * (q3 - q1) / abs(m) if m else np.nan, "Mean": v.mean(), "Std. deviation": v.std(ddof=1), "Coefficient of variation, %": 100 * v.std(ddof=1) / abs(v.mean()) if v.mean() else np.nan, "Within 10% of the median, %": 100 * ag})
        v = V[last]
        q1, m, q3 = np.quantile(v, [.25, .5, .75])
        rel = 100 * (q3 - q1) / abs(m) if m else np.nan
        chg = np.nan
        if len(rounds) > 1:
            w = g[[rounds[-2], last]].dropna()
            d = (w[last] - w[rounds[-2]]).to_numpy(float)
            m0 = np.median(w[rounds[-2]])
            chg = 100 * abs(np.median(w[last]) - m0) / abs(m0) if m0 else np.nan
            if (d != 0).sum() >= 4:
                z = stats.wilcoxon(d[d != 0])
                te.append(T(f"{q}: {rounds[-2]} against {last}", "The answers did not move in one direction", z.statistic, "Wilcoxon", z.pvalue, "They moved: one more round may help", "Stable"))
            u = g[[rounds[0], last]].dropna()
            z = stats.levene(u[rounds[0]], u[last])
            te.append(T(f"{q}: spread, {rounds[0]} against {last}", "Same spread", z.statistic, "Levene (median)", z.pvalue, "The views came closer" if u[last].std() < u[rounds[0]].std() else "The views moved apart", "No clear change"))
        n = len(v)
        if n >= 8:
            sk, ku = stats.skew(v), stats.kurtosis(v, fisher=True)
            bc = (sk ** 2 + 1) / (ku + 3 * (n - 1) ** 2 / ((n - 2) * (n - 3)))
        else:
            bc = np.nan
        w = g["Confidence (1 to 5)"].to_numpy(float) if g["Confidence (1 to 5)"].notna().any() else None
        ok = g[last].notna().to_numpy()
        wm = np.average(g[last][ok], weights=np.nan_to_num(w[ok], nan=np.nanmean(w))) if w is not None else np.nan
        lo, hi = q1 - a["out"] * (q3 - q1), q3 + a["out"] * (q3 - q1)
        for e, z in zip(g["Expert"], g[last]):
            if np.isfinite(z) and not lo <= z <= hi:
                ol.append({"Question": q, "Expert": e, "Answer": z, "Median": m, "Ask": "What do you know that the others do not?"})
        fin.append({"Question": q, "Median": m, "Weighted by confidence": wm, "Middle half": f"{q1:g} to {q3:g}", "Middle half / median, %": rel, "Consensus": "yes" if rel <= a["iqr"] else "no", "Change of the median, %": chg, "Stable": "–" if not np.isfinite(chg) else "yes" if chg <= a["st"] else "no", "Two camps? (bimodality above 0.56)": bc, "Next step": "Finished" if rel <= a["iqr"] and not chg > a["st"] else "Stable without consensus: report both views" if np.isfinite(chg) and chg <= a["st"] else "Another round"})
    S, R = pd.DataFrame(fin), pd.DataFrame(rows)
    out.tab("Result")
    out.table(S, "Result of each question", "Consensus is not the same as truth: a stable disagreement is a result, too.")
    for q, g in list(D.groupby("Question", sort=False))[:8]:
        out.fig(lambda g=g: _box({k: g[k].dropna().to_numpy(float) for k in rounds}, ""), str(q))
    out.tab("Rounds")
    out.table(R, "Statistics by round")
    if len(rounds) > 1:
        P = R.pivot(index="Question", columns="Round", values="Middle half / median, %").reindex(columns=rounds)
        out.fig(lambda: cp.groups(np.arange(1, len(rounds) + 1), {k: P.loc[k].to_numpy() for k in P.index}, "Middle half / median, %", "Round"), "Do the views come closer?")
        out.tests(te, "Stability and convergence")
        mv = []
        for q, g in D.groupby("Question", sort=False):
            m = g[rounds[0]].median()
            u = g[[rounds[0], last]].dropna()
            d0, d1 = (u[rounds[0]] - m).abs(), (u[last] - m).abs()
            mv.append({"Question": q, "Closer to the first median, %": 100 * (d1 < d0).mean(), "Unchanged, %": 100 * (d1 == d0).mean(), "Further away, %": 100 * (d1 > d0).mean()})
        out.table(pd.DataFrame(mv), "Who moved?", "Many who move to the median without new reasons: pressure of the group rather than learning.")
    out.tab("Experts")
    W = D.pivot_table(index="Expert", columns="Question", values=last, sort=False)
    if len(W) > 2 and W.shape[1] > 1:
        Z = (W - W.median()) / (W.quantile(.75) - W.quantile(.25)).replace(0, np.nan)
        out.fig(lambda: pl.heat(Z.to_numpy(float), [str(c) for c in Z.columns], [str(i) for i in Z.index], "Distance from the median", mid=0, fmt=".1f"), "Position of each expert", "In units of the middle half. A row of one colour: an optimist or a pessimist.")
        c = W.dropna()
        if len(c) >= 3 and W.shape[1] >= 3:
            w, q, d, p = F.kendallw(c.to_numpy(float))
            out.tests([T("Concordance of Kendall over the questions", "The experts order the questions at random", q, f"χ²({d})", p, f"They agree on the order (W = {w:.2f})", f"No agreement shown (W = {w:.2f})")], "Do the experts agree on the order?", "Only useful when all questions have the same scale, as in ratings of importance.")
    if ol:
        out.table(pd.DataFrame(ol), "Answers far from the others", "Ask for the reasons before the next round. Do not delete them.")
    c = S["Consensus"].eq("yes").sum()
    out.head().cards({"Questions": len(S), "Experts": D["Expert"].nunique(), "Rounds": len(rounds), "Consensus": f"{c} of {len(S)}", "Need another round": int(S["Next step"].eq("Another round").sum()), "Answers far away": len(ol)})
    out.good(f"Consensus on {c} of {len(S)} questions. " + "; ".join(f"{r['Question']}: {r['Median']:g}" for r in fin[:4]) + ".")


page("fsdelphi", "Delphi rounds", "forum", "Median, consensus, stability, convergence, outliers, concordance", "Follows a group of experts through the rounds: do the views come closer, are they stable, and what should be asked next?", "Dalkey and Helmer (1963); von der Gracht (2012); Kendall and Babington Smith (1939)", "", None, _o1, _c1, "Analyse the rounds")


# ==================================================================== distributions of experts
def _se0():
    r = [("Expert A", "Target: growth in 2030, %", 1.5, 3., 4.6, None), ("Expert B", "Target: growth in 2030, %", 2.2, 2.6, 3., None), ("Expert C", "Target: growth in 2030, %", .2, 2., 4.5, None)]
    tr = [2.4, 5.1, 11.2, 63., 1.9, 8.8, 3.4, 27., 4.6, 14.]
    A = [(1.5, 2.5, 3.6), (3.5, 5., 6.8), (9., 11.5, 14.), (52., 60., 70.), (1., 2.2, 3.4), (7., 9.5, 11.5), (2.6, 3.8, 5.), (20., 25., 33.), (3.9, 5., 6.2), (10., 13., 15.5)]
    B = [(2.5, 2.7, 2.9), (4.8, 5., 5.2), (12., 12.4, 13.), (64., 66., 68.), (1.8, 2., 2.2), (9., 9.4, 9.8), (3.9, 4.1, 4.3), (22., 23., 24.), (4.2, 4.5, 4.7), (15., 15.5, 16.)]
    C = [(1., 3., 5.5), (2., 6., 9.), (6., 13., 20.), (40., 55., 75.), (.5, 2.5, 4.), (5., 11., 15.), (1.5, 3., 6.), (15., 30., 45.), (2., 4., 8.), (8., 16., 22.)]
    for n, Q in (("Expert A", A), ("Expert B", B), ("Expert C", C)):
        r += [(n, f"Known {i + 1}", *q, t) for i, (q, t) in enumerate(zip(Q, tr))]
    return pd.DataFrame(r, columns=["Expert", "Question", "5%", "50%", "95%", "True value"])


def _o2(o, x):
    a = {}
    a["D"] = sheet(o, "D", "Quantiles of the experts", _se0(), rows="dynamic", height=330, help="Questions with a true value test the experts (at least 5, better 10). Questions without one are the targets.")
    c = st.columns(4)
    a["kind"] = o.sel(c[0], "kind", "Shape", {"auto": "Best for each expert"} | F.FIT)
    a["w"] = o.sel(c[1], "w", "Weights", {"cooke": "Tested on known questions (Cooke)", "eq": "Equal"})
    lo = o.text(c[2], "lo", "Lowest possible value", "", "Optional, for the beta and the piecewise shape.")
    hi = o.text(c[3], "hi", "Highest possible value", "")
    try:
        a["lo"], a["hi"] = (float(v) if v.strip() else None for v in (lo, hi))
    except ValueError:
        st.error("The limits must be numbers.")
        st.stop()
    return a


def _c2(out, x, a, cb):
    D = clean(a["D"], "Expert", ["5%", "50%", "95%"], 1)
    D["True value"] = pd.to_numeric(D["True value"], errors="coerce")
    if (np.diff(D[["5%", "50%", "95%"]].to_numpy(float), axis=1) <= 0).any():
        raise ModelError("In each row the 5% value must be below the 50% value, and this below the 95% value.")
    E = list(dict.fromkeys(D["Expert"]))
    ks = [q for q, g in D.groupby("Question", sort=False) if g["True value"].notna().any() and set(E) <= set(g["Expert"])]
    tg = [q for q, g in D.groupby("Question", sort=False) if g["True value"].isna().all()]
    if not tg:
        raise ModelError("Give at least one question without a true value: the target.")
    we = np.ones(len(E)) / len(E)
    r = None
    if len(ks) >= 3:
        G = D.set_index(["Expert", "Question"])
        G = G[~G.index.duplicated()]
        Q = np.array([[G.loc[(e, q), ["5%", "50%", "95%"]].to_numpy(float) for q in ks] for e in E])
        y = np.array([float(G.loc[(E[0], q), "True value"]) if np.isfinite(G.loc[(E[0], q), "True value"]) else np.nanmax([G.loc[(e, q), "True value"] for e in E]) for q in ks])
        r = F.cooke(Q, y)
        out.tab("Test of the experts")
        out.table(pd.DataFrame({"Expert": E, "Calibration (p-value)": r["cal"], "Information": r["info"], "Score": r["cal"] * r["info"], "Weight": r["weights"], "Below 5%": r["share"][:, 0], "5% to 50%": r["share"][:, 1], "50% to 95%": r["share"][:, 2], "Above 95%": r["share"][:, 3]}), f"Classical model of Cooke, {len(ks)} known questions", "Calibration: how likely are such misses if the expert is honest about the uncertainty? Close to 0: too sure. Expected shares: 0.05, 0.45, 0.45, 0.05. Information: how narrow the answers are.")
        L = lambda: _ranges(E, ks, Q, y)
        out.fig(L, "Answers and true values", "Lines: 5 to 95%. Diamonds: true values.")
        cv = r["curve"]
        out.table(pd.DataFrame([{"Experts kept with calibration of at least": c, "Experts": int((w > 0).sum()), "Calibration of the group": u, "Information": v, "Score": s} for c, w, u, v, s in cv] + [{"Experts kept with calibration of at least": "equal weights", "Experts": len(E), "Calibration of the group": r["equal"][0], "Information": r["equal"][1], "Score": r["equal"][2]}]), "Which cut-off is best?", "The cut-off with the highest score is used.")
        out.fig(lambda: dots(r["info"], r["cal"], E, "Information", "Calibration", lines=False), "Calibration and information", "Best: upper right. High information with calibration near zero: precise and wrong.")
        if a["w"] == "cooke":
            we = r["weights"]
    elif a["w"] == "cooke":
        out.note("Fewer than three known questions that all experts answered: the experts get equal weights.", "warning")
    cb(.4)
    head = None
    for q in tg:
        g = D[D["Question"] == q].drop_duplicates("Expert").set_index("Expert")
        ex = [e for e in E if e in g.index]
        w = np.array([we[E.index(e)] for e in ex])
        w = w / w.sum() if w.sum() > 0 else np.ones(len(ex)) / len(ex)
        fits, rows = {}, []
        for e in ex:
            v = g.loc[e, ["5%", "50%", "95%"]].to_numpy(float)
            best = None
            for k in ([k for k in F.FIT if k != "pw"] if a["kind"] == "auto" else [a["kind"]]):
                try:
                    f = F.fitq([.05, .5, .95], v, k, a["lo"], a["hi"])
                except ModelError:
                    continue
                if best is None or f[3] < best[1][3] - 1e-9:
                    best = k, f
            if best is None:
                best = "pw", F.fitq([.05, .5, .95], v, "pw", a["lo"], a["hi"])
            fits[e] = best
            z = best[1][0](np.array([.05, .25, .5, .75, .95]))
            rows.append({"Expert": e, "Weight": w[ex.index(e)], "Shape": F.FIT[best[0]]} | {f"Given {c}": u for c, u in zip(("5%", "50%", "95%"), v)} | {"Fitted 5%": z[0], "Fitted 50%": z[2], "Fitted 95%": z[4], "Largest gap in probability": float(np.abs(best[1][1](v) - [.05, .5, .95]).max())})
        A = np.array([fits[e][1][0](np.array([.001, .999])) for e in ex])
        gr = np.linspace(A[:, 0].min(), A[:, 1].max(), 1200)
        den = np.array([np.nan_to_num(fits[e][1][2](gr)) for e in ex])
        cdf = np.array([fits[e][1][1](gr) for e in ex])
        dx = gr[1] - gr[0]
        P = w @ den
        P = P / (P.sum() * dx)
        lg = np.exp((w[:, None] * np.log(np.maximum(den, 1e-300))).sum(0))
        lg = lg / max(lg.sum() * dx, 1e-300)
        PC, LC = w @ cdf, np.cumsum(lg) * dx
        eq = np.mean(cdf, 0)
        pp = np.array([.05, .25, .5, .75, .95])
        vi = sum(v * fits[e][1][0](np.arange(.005, 1, .005)) for v, e in zip(w, ex))
        out.tab(q if len(q) < 32 else q[:30] + "…")
        out.table(pd.DataFrame(rows), "Distributions of the experts")

        def fig(den=den, P=P, lg=lg, gr=gr, ex=ex):
            f = go.Figure()
            for j, e in enumerate(ex):
                f.add_scatter(x=gr, y=den[j], mode="lines", name=e, line=dict(color=CAT[j % len(CAT)], width=1.6, dash="dot"))
            f.add_scatter(x=gr, y=P, mode="lines", name="Group, linear pool", line=dict(color=INK, width=3), fill="tozeroy", fillcolor=pl.rgba(pl.main()[0], .15))
            f.add_scatter(x=gr, y=lg, mode="lines", name="Group, logarithmic pool", line=dict(color=INK, width=1.6, dash="dash"))
            top = max(P.max(), lg.max()) * 1.25
            f.update_yaxes(title_text="Density", range=[0, top])
            f.update_xaxes(title_text=q)
            return pl.finish(f, 430, True, unified=False)
        out.fig(fig, "Experts and group")
        iq = lambda C, p: np.interp(p, C + np.arange(len(C)) * 1e-13, gr)
        t = pd.DataFrame([{"Group": n} | {f"{100 * p:.0f}%": v for p, v in zip(pp, z)} for n, z in (("Linear pool", iq(PC, pp)), ("Logarithmic pool", iq(LC, pp)), ("Linear pool, equal weights", iq(eq, pp)), ("Mean of the quantiles", np.interp(pp, np.arange(.005, 1, .005), vi)))])
        out.table(t, "Quantiles of the group", "Linear pool: keeps all views, wide. Logarithmic pool and mean of quantiles: narrower, close to what the experts share.")
        vq = [iq(PC, .5), *np.quantile(g[["5%", "50%", "95%"]].to_numpy(float), [.25, .75])]
        th = np.unique(np.round(np.linspace(*iq(PC, np.array([.05, .95])), 7), 3))
        out.table(pd.DataFrame({"Value": th, "Probability below, %": 100 * np.interp(th, gr, PC), "Probability above, %": 100 * (1 - np.interp(th, gr, PC))}), "Probabilities from the group")
        if len(ex) > 2:
            o = []
            for j, e in enumerate(ex):
                z = np.delete(w, j)
                if z.sum() > 0:
                    C = z / z.sum() @ np.delete(cdf, j, 0)
                    o.append({"Without": e, "5%": iq(C, .05), "50%": iq(C, .5), "95%": iq(C, .95)})
            out.table(pd.DataFrame(o), "Group without one expert", "Large changes: the result rests on this person.")
        if head is None:
            head = q, iq(PC, pp)
        cb(.4 + .6 * (tg.index(q) + 1) / len(tg))
    q, z = head
    out.head().cards({"Experts": len(E), "Known questions": len(ks), "Target": q, "Median of the group": z[2], "90% range": f"{z[0]:.3g} to {z[4]:.3g}"} | ({"Best calibrated": E[int(np.argmax(r["cal"]))]} if r else {}))
    out.good(f"{q}: the group puts the median at {z[2]:.3g} and 90% between {z[0]:.3g} and {z[4]:.3g}." + (f" Weights: " + ", ".join(f"{e} {v:.2f}" for e, v in zip(E, we)) + "." if r else ""))


def _ranges(E, ks, Q, y):
    k = min(len(ks), 12)
    f = pl.grid(1, 1, [""])
    lo, hi = np.minimum(Q[:, :, 0].min(0), y), np.maximum(Q[:, :, 2].max(0), y)
    z = lambda v, i: (v - lo[i]) / (hi[i] - lo[i])
    for j, e in enumerate(E):
        for i in range(k):
            yy = -i - (j - (len(E) - 1) / 2) * .22
            f.add_scatter(x=[z(Q[j, i, 0], i), z(Q[j, i, 2], i)], y=[yy, yy], mode="lines", line=dict(color=CAT[j % len(CAT)], width=3), name=e, showlegend=i == 0, legendgroup=e)
            f.add_scatter(x=[z(Q[j, i, 1], i)], y=[yy], mode="markers", marker=dict(color=CAT[j % len(CAT)], size=8), showlegend=False, legendgroup=e)
    f.add_scatter(x=[z(y[i], i) for i in range(k)], y=[-i for i in range(k)], mode="markers", marker=dict(symbol="diamond", size=11, color=INK), name="True value")
    f.update_yaxes(tickvals=[-i for i in range(k)], ticktext=ks[:k])
    f.update_xaxes(title_text="Scale of each question, from the lowest to the highest value", showticklabels=False)
    return pl.finish(f, 120 + 44 * k, True, unified=False)


page("fselicit", "Distributions from experts", "psychology_alt", "Fits, linear and logarithmic pools, test on known questions (Cooke), influence of each expert", "Turns three numbers from each expert into a distribution, weighs the experts by a test, and joins them.", "Cooke (1991); O'Hagan et al. (2006); Lichtendahl, Grushka-Cockayne and Winkler (2013)", "SHELF, expert (R); EXCALIBUR; ANDURIL", None, _o2, _c2, "Join the experts")


# ==================================================================== horizon scanning
SC0 = pd.DataFrame([("Cheap solar and storage", "Technology", 8, 8, 4, 3, "Rising"), ("Artificial intelligence at work", "Technology", 9, 8, 6, 2, "Rising"), ("Ageing of the neighbours", "Society", 9, 5, 3, 10, "Rising"), ("Water shortage", "Environment", 7, 9, 4, 8, "Rising"), ("Carbon border taxes", "Politics", 7, 7, 5, 4, "Rising"),
                    ("Trade blocs", "Politics", 6, 7, 5, 5, "Stable"), ("Public debt crisis", "Economy", 4, 9, 4, 6, "Stable"), ("Digital money", "Economy", 6, 5, 7, 5, "Rising"), ("New pandemic", "Society", 3, 9, 3, 8, "Unclear"), ("Green hydrogen exports", "Economy", 4, 7, 8, 9, "Rising"), ("Biodiversity loss", "Environment", 7, 6, 5, 12, "Rising"), ("Brain drain", "Society", 7, 7, 2, 3, "Stable")],
                   columns=["Signal", "Field", "Likelihood (1 to 10)", "Impact (1 to 10)", "Novelty (1 to 10)", "Years until it matters", "Direction"])
WT0 = pd.DataFrame([("Oil price, 12-month mean", 72., 75., 60., "low"), ("Youth unemployment, %", 27., 28., 33., "high"), ("Import cover, months", 12., 6., 3., "low"), ("Inflation, %", 6.2, 6., 10., "high")], columns=["Early sign", "Value today", "Watch from", "Alarm from", "Bad when"])


def _o3(o, x):
    a = {}
    a["D"] = sheet(o, "D", "Signals", SC0, rows="dynamic", help="Fields can be those of STEEP: society, technology, economy, environment, politics.", cfg={"Direction": NC.SelectboxColumn(options=["Rising", "Stable", "Falling", "Unclear"])})
    a["W"] = sheet(o, "W", "Early signs with limits (optional)", WT0, rows="dynamic", cfg={"Bad when": NC.SelectboxColumn(options=["low", "high"])})
    c = st.columns(3)
    a["wl"] = o.num(c[0], "wl", "Weight of the likelihood", 1., 0., 5., None, .5)
    a["wi"] = o.num(c[1], "wi", "Weight of the impact", 1., 0., 5., None, .5)
    a["wn"] = o.num(c[2], "wn", "Weight of the novelty", .5, 0., 5., None, .5)
    return a


def _c3(out, x, a, cb):
    li, im, no, ye = "Likelihood (1 to 10)", "Impact (1 to 10)", "Novelty (1 to 10)", "Years until it matters"
    D = clean(a["D"], "Signal", [li, im, no, ye], 3)
    D["Field"] = D["Field"].fillna("Other").astype(str)
    w = a["wl"] + a["wi"] + a["wn"]
    if w <= 0:
        raise ModelError("At least one weight must be above zero.")
    s = lambda u, v, q: np.exp((u * np.log(D[li].clip(lower=.1)) + v * np.log(D[im].clip(lower=.1)) + q * np.log(D[no].clip(lower=.1))) / (u + v + q))
    D["Priority"] = s(a["wl"], a["wi"], a["wn"])
    D["Kind"] = np.where((D[li] <= 4) & (D[im] >= 8), "Wild card", np.where((D[no] >= 6) & (D[li] < 7), "Weak signal", np.where((D[li] >= 7) & (D[im] >= 7), "Strong trend", "Trend")))
    o = D.sort_values("Priority", ascending=False).reset_index(drop=True)
    out.tab("Map")
    out.fig(lambda: dots(D[li], D[im], list(D["Signal"]), "Likelihood", "Impact", size=12 + 2.6 * D[no].to_numpy(float), mid=(5.5, 5.5), group=list(D["Field"]), legend=True), "Signals", "Size: novelty. Upper right: prepare now. Upper left: wild cards.")
    out.fig(lambda: _radar(D, ye), "Radar", "Distance from the centre: years until it matters. Each sector is a field.")
    out.tab("Priorities")
    out.table(o[["Signal", "Field", "Kind", li, im, no, ye, "Direction", "Priority"]], "Signals by priority")
    out.fig(lambda: cp.hbars(list(o["Signal"])[::-1], o["Priority"].to_numpy()[::-1], "Priority", colors=[{"Wild card": CAT[1], "Weak signal": CAT[2 % len(CAT)], "Strong trend": pl.main()[0]}.get(k, "#B8C0CC") for k in o["Kind"]][::-1], fmt=".1f"), "Priority", "Colours: wild cards, weak signals, strong trends, other trends.")
    g = np.random.default_rng(1)
    R = np.array([F.rank(s(*np.maximum(g.dirichlet([2, 2, 2]), .02))) for _ in range(1000)])
    i = np.argsort(R.mean(0))[::-1]
    out.fig(lambda: cp.forest([D["Signal"][k] for k in i], R.mean(0)[i], np.quantile(R, .05, 0)[i], np.quantile(R, .95, 0)[i], "Rank, 90% range", ref=None), "Rank with any weights", "Weights drawn at random: signals that stay at the bottom of the scale matter for everybody.")
    t = D.groupby("Field").agg(Signals=("Signal", "size"), Likelihood=(li, "mean"), Impact=(im, "mean"), Novelty=(no, "mean"), Years=(ye, "mean")).reset_index()
    out.table(t, "Fields", "Fields with few signals may have been overlooked.")
    miss = [k for k in ("Society", "Technology", "Economy", "Environment", "Politics") if k not in set(D["Field"])]
    if miss:
        out.note("No signals from: " + ", ".join(miss) + ".")
    tm = pd.cut(D[ye], [-1, 3, 7, 200], labels=["Up to 3 years: act", "4 to 7 years: prepare", "Later: watch"])
    out.table(pd.DataFrame([{"When": k, "Signals": "; ".join(D["Signal"][tm == k]) or "–"} for k in tm.cat.categories]), "Calendar")
    try:
        W = clean(a["W"], "Early sign", ["Value today", "Watch from", "Alarm from"])
    except ModelError:
        W = None
    if W is not None:
        out.tab("Early signs")
        hi = W["Bad when"].eq("high")
        v, u, z = (W[k].to_numpy(float) for k in ("Value today", "Watch from", "Alarm from"))
        q = np.where(hi, 1, -1)
        st_ = np.where(q * (v - z) >= 0, "Alarm", np.where(q * (v - u) >= 0, "Watch", "Quiet"))
        W["State"], W["Way to the alarm, %"] = st_, np.round(100 * np.clip(1 - q * (z - v) / np.maximum(np.abs(z - u) * 2, 1e-9), 0, 1), 0)
        out.table(W, "State of the early signs")
        out.fig(lambda: cp.hbars(list(W["Early sign"])[::-1], W["Way to the alarm, %"].to_numpy(float)[::-1], "Way to the alarm, %", colors=[{"Alarm": "#C0392B", "Watch": "#E8A33D", "Quiet": "#4C9F70"}[k] for k in st_[::-1]], fmt=".0f", ref=100), "How close to the alarm?")
    out.head().cards({"Signals": len(D), "Fields": D["Field"].nunique(), "First": o["Signal"][0], "Wild cards": int((D["Kind"] == "Wild card").sum()), "Weak signals": int((D["Kind"] == "Weak signal").sum())} | ({"Early signs in alarm or watch": int((st_ != "Quiet").sum())} if W is not None else {}))
    out.good("Look first at: " + ", ".join(o["Signal"][:3]) + ". Wild cards: " + (", ".join(D.loc[D["Kind"] == "Wild card", "Signal"]) or "none") + ".")
    out.links(["fsaxes", "fswheel", "fsmicmac", "fstrend"], "Go on with")


def _radar(D, ye):
    f = go.Figure()
    fs = list(dict.fromkeys(D["Field"]))
    w = 360 / len(fs)
    for j, k in enumerate(fs):
        i = np.flatnonzero(D["Field"] == k)
        th = j * w + w * (np.arange(len(i)) + 1) / (len(i) + 1)
        f.add_scatterpolar(r=D[ye].to_numpy(float)[i], theta=th, mode="markers+text", text=[cp._wrap(D["Signal"][q], 18) for q in i], textposition="top center", textfont=dict(size=11, color=INK), marker=dict(size=8 + 1.8 * D["Impact (1 to 10)"].to_numpy(float)[i], color=CAT[j % len(CAT)], line=dict(color="white", width=1)), name=k)
    f.update_layout(polar=dict(angularaxis=dict(tickvals=[j * w for j in range(len(fs))], ticktext=["" for _ in fs], showline=False, gridcolor="#C9D2E3"), radialaxis=dict(title="years", gridcolor="#E3E8F0", angle=0, range=[0, 1.12 * float(D[ye].max())])))
    return pl.finish(f, 560, True, unified=False)


page("fsscan", "Horizon scanning and early signs", "radar", "STEEP map, radar, wild cards, weak signals, robust ranks, limits for warnings", "Collects signals of change, orders them by likelihood, impact and novelty, and says which early signs have passed their limits.", "Ansoff (1975); Hiltunen (2008); Popper (2008)", "", None, _o3, _c3, "Scan the horizon")


# ==================================================================== futures wheel
FW0 = pd.DataFrame([("Oil demand falls fast", "", 1., -6), ("Public revenue falls", "Oil demand falls fast", .9, -8), ("New industries are supported", "Oil demand falls fast", .6, 6), ("Rigs and jobs are closed", "Oil demand falls fast", .8, -5), ("Public investment is cut", "Public revenue falls", .7, -6), ("Taxes are reformed", "Public revenue falls", .5, 4), ("Subsidies are lowered", "Public revenue falls", .6, 1),
                    ("Exports become broader", "New industries are supported", .5, 8), ("Skills are in demand", "New industries are supported", .6, 5), ("Regions of the south lose people", "Rigs and jobs are closed", .5, -4), ("Slower growth", "Public investment is cut", .6, -7), ("Broader tax base", "Taxes are reformed", .7, 6), ("Protests", "Subsidies are lowered", .4, -5)], columns=["Consequence", "Follows from", "Probability if its cause happens", "Value (−10 to 10)"])


def _o4(o, x):
    a = {}
    a["D"] = sheet(o, "D", "Consequences", FW0, rows="dynamic", help="The first row is the change itself. In the second column write the name of the row it follows from.")
    c = st.columns(3)
    a["disc"] = o.num(c[0], "disc", "Weight of each further circle", .8, .1, 1., "Later consequences are less certain and further away.", .1)
    a["B"] = o.int(c[1], "B", "Simulations", 5000, 500, 100000, step=500)
    return a


def _c4(out, x, a, cb):
    D = a["D"].copy()
    D.columns = ["n", "p", "q", "v"]
    D["n"], D["p"] = (D[k].astype(object).where(D[k].notna(), "").astype(str).str.strip() for k in "np")
    D = D[D["n"] != ""].reset_index(drop=True)
    D["q"], D["v"] = pd.to_numeric(D["q"], errors="coerce").fillna(1.).clip(0, 1), pd.to_numeric(D["v"], errors="coerce").fillna(0.)
    N = list(D["n"])
    if len(set(N)) < len(N):
        raise ModelError("Two consequences have the same name.")
    par = []
    for i, p in enumerate(D["p"]):
        if not p and i:
            raise ModelError(f"Say what '{N[i]}' follows from.")
        if p and p not in N:
            raise ModelError(f"'{p}' is not in the first column.")
        par.append(N.index(p) if p else -1)
    lev = np.full(len(N), -1)
    lev[0] = 0
    if par[0] != -1:
        raise ModelError("The first row is the change itself and has no cause.")
    for _ in N:
        for i, p in enumerate(par):
            if p >= 0 and lev[p] >= 0:
                lev[i] = lev[p] + 1
    if (lev < 0).any():
        raise ModelError("Some consequences follow from each other in a circle.")
    n = len(N)
    q, v = D["q"].to_numpy(), D["v"].to_numpy()
    P = np.ones(n)
    for i in np.argsort(lev, kind="stable"):
        P[i] = q[i] * (P[par[i]] if par[i] >= 0 else 1)
    ch = [[j for j in range(n) if par[j] == i] for i in range(n)]
    lf = lambda i: sum(lf(j) for j in ch[i]) if ch[i] else 1
    ang = np.zeros((n, 2))
    ang[0] = 0, 2 * np.pi
    for i in np.argsort(lev, kind="stable"):
        s, tot = ang[i, 0], lf(i)
        for j in ch[i]:
            w = (ang[i, 1] - ang[i, 0]) * lf(j) / tot
            ang[j] = s, s + w
            s += w
    th = np.where(lev == 0, 0, ang.mean(1))
    X, Y = lev * np.cos(th), lev * np.sin(th)
    m = max(np.abs(v).max(), 1)

    def wheel():
        f = go.Figure()
        for r in range(1, lev.max() + 1):
            t = np.linspace(0, 2 * np.pi, 200)
            f.add_scatter(x=r * np.cos(t), y=r * np.sin(t), mode="lines", line=dict(color="#E3E8F0", width=1.5), hoverinfo="skip", showlegend=False)
        for i in range(n):
            if par[i] >= 0:
                f.add_scatter(x=[X[par[i]], X[i]], y=[Y[par[i]], Y[i]], mode="lines", line=dict(color="#9AA3B2", width=1 + 5 * q[i]), hoverinfo="skip", showlegend=False)
        c = [f"rgba(76,159,112,{.35 + .6 * u / m})" if u > 0 else f"rgba(192,57,43,{.35 - .6 * u / m})" if u < 0 else "#B8C0CC" for u in v]
        f.add_scatter(x=X, y=Y, mode="markers+text", text=[cp._wrap(k, 16) for k in N], textposition=["top center" if y >= 0 else "bottom center" for y in Y], textfont=dict(size=12, color=INK), marker=dict(size=18 + 26 * P, color=c, line=dict(color="white", width=2)), showlegend=False, customdata=np.column_stack([P, v]), hovertemplate="%{text}<br>probability %{customdata[0]:.2f}<br>value %{customdata[1]}<extra></extra>")
        r = lev.max() + .45
        f.update_xaxes(visible=False, range=[-r * 1.15, r * 1.15])
        f.update_yaxes(visible=False, range=[-r, r])
        return pl.finish(f, 640, unified=False)
    out.tab("Wheel")
    out.fig(wheel, N[0], "Size: probability along the whole chain. Green: good, red: bad. Circles: first, second, third consequences.")
    w = a["disc"] ** np.maximum(lev - 1, 0)
    ev = P * v * w
    path = lambda i: (path(par[i]) + " → " if par[i] > 0 else "") + N[i] if i else N[0]
    t = pd.DataFrame({"Consequence": N, "Circle": lev, "Probability if its cause happens": q, "Probability along the chain": P, "Value": v, "Expected value, weighted": ev, "Chain": [path(i) for i in range(n)]})
    out.tab("Consequences")
    out.table(t.sort_values("Expected value, weighted", key=lambda s: -s.abs()), "Consequences by weight")
    i = np.argsort(ev)
    out.fig(lambda: cp.hbars([N[k] for k in i], ev[i], "Expected value, weighted", colors=["#4C9F70" if ev[k] > 0 else "#C0392B" for k in i], ref=0), "Chances and risks")
    r = [{"Circle": k, "Consequences": int((lev == k).sum()), "Sum of the expected values": ev[lev == k].sum(), "Good": ev[(lev == k) & (ev > 0)].sum(), "Bad": ev[(lev == k) & (ev < 0)].sum()} for k in range(1, lev.max() + 1)]
    out.table(pd.DataFrame(r), "By circle", "The sign often changes in the second circle: first pain, later gain, or the other way round.")
    br = [i for i in range(n) if par[i] == 0]

    def sub(i):
        return [i] + [k for j in ch[i] for k in sub(j)]
    out.table(pd.DataFrame([{"Branch": N[i], "Consequences": len(sub(i)), "Sum of the expected values": ev[sub(i)].sum()} for i in br]).sort_values("Sum of the expected values"), "By branch")
    cb(.5)
    out.tab("Range of results")
    g = np.random.default_rng(1)
    Z = np.ones((a["B"], n), bool)
    for i in np.argsort(lev, kind="stable"):
        Z[:, i] = (g.random(a["B"]) < q[i]) & (Z[:, par[i]] if par[i] >= 0 else True)
    S = Z @ (v * w)
    out.fig(lambda: cp.hist(S, "Sum of the values of what happens", vline=float(S.mean())), "Distribution of the total", "Every consequence happens or not with its probability.")
    out.table(pd.DataFrame({"Item": ["Mean", "5%", "Median", "95%", "Probability of a total below zero, %"], "Value": [S.mean(), *np.quantile(S, [.05, .5, .95]), 100 * (S < 0).mean()]}), "Total")
    rows = []
    for i in range(1, n):
        u = S[Z[:, i]].mean() - S[~Z[:, i]].mean() if Z[:, i].any() and (~Z[:, i]).any() else 0
        rows.append({"Consequence": N[i], "Total if it happens minus if not": u})
    out.table(pd.DataFrame(rows).sort_values("Total if it happens minus if not", key=lambda s: -s.abs()), "Where a policy would matter most", "Difference with all consequences that follow.")
    b, c = N[int(np.argmin(ev))], N[int(np.argmax(ev))]
    out.head().cards({"Consequences": n - 1, "Circles": int(lev.max()), "Largest risk": b, "Largest chance": c, "Expected total": S.mean(), "Probability of a total below zero, %": f"{100 * (S < 0).mean():.0f}"})
    out.good(f"Largest risk: {b}. Largest chance: {c}. The total is negative in {100 * (S < 0).mean():.0f}% of the simulations.")


page("fswheel", "Futures wheel", "trip_origin", "Consequences of consequences, probabilities along the chains, chances and risks", "What follows from a change, and what follows from that? Draws the wheel and adds up the chains.", "Glenn (1972)", "", None, _o4, _c4, "Draw the wheel")


# ==================================================================== robust decisions
RS, RC = ["Stay the course", "Bet on hydrogen", "Broad diversification", "Cut spending first"], ["High oil price", "Slow decline", "Fast transition", "Crisis"]
RV = [[9, 4, -6, -8], [3, 5, 10, -4], [5, 6, 6, -1], [2, 3, 1, 3]]


def _o5(o, x):
    c = st.columns(2)
    s, k = names(o, c[0], "s", "Strategies", RS, 2, 15), names(o, c[1], "k", "Scenarios", RC, 2, 15)
    V = square(o, "V", "Result of each strategy in each scenario", s, np.array(RV) if s == RS and k == RC else lambda i, j: 0, k, "Any unit; more is better.", lo=None, hi=None, step=None)
    d = pd.DataFrame({"Scenario": k, "Probability": [.25, .35, .25, .15] if k == RC else [round(1 / len(k), 3)] * len(k)})
    p = sheet(o, "p", "Probabilities (only for some rules)", d, tuple(k), cfg={"Scenario": NC.TextColumn(disabled=True)}, load=False)
    a = dict(s=s, k=k, V=V, p=pd.to_numeric(p["Probability"], errors="coerce").fillna(0).clip(lower=0).to_numpy(float))
    c = st.columns(3)
    a["al"] = o.num(c[0], "al", "Optimism (Hurwicz)", .5, 0., 1., "1: only the best case counts, 0: only the worst.", .1)
    a["min"] = o.num(c[1], "min", "Result that is good enough", 0., None, None)
    a["ra"] = o.num(c[2], "ra", "Risk aversion", .05, 0., 5., "For the certainty equivalent: exponential utility.", .05)
    return a


def _c5(out, x, a, cb):
    s, k, V, p = a["s"], a["k"], a["V"], a["p"]
    if p.sum() <= 0:
        raise ModelError("The probabilities must not all be zero.")
    p = p / p.sum()
    if np.ptp(V) == 0:
        raise ModelError("Fill in the results first.")
    n, m = V.shape
    R = V.max(0) - V
    out.tab("Results")
    out.fig(lambda: pl.heat(V, k, s, "Result", fmt=".1f", mid=0 if V.min() < 0 < V.max() else None), "Results")
    out.fig(lambda: pl.heat(R, k, s, "Regret", fmt=".1f"), "Regret", "Distance to the strategy that would have been best in this scenario.")
    dom = []
    for i in range(n):
        for j in range(n):
            if i != j and (V[i] >= V[j]).all() and (V[i] > V[j]).any():
                dom.append({"Strategy": s[j], "Is never better than": s[i]})
    if dom:
        out.table(pd.DataFrame(dom), "Dominated strategies", "These can be dropped.")
    out.tab("Rules")
    ra = a["ra"]
    ce = -np.log(np.exp(-ra * (V - V.max())) @ p) / ra + V.max() if ra > 0 else V @ p
    Q = {"Expected value": V @ p, "Worst case (Wald)": V.min(1), "Best case": V.max(1), f"Hurwicz, optimism {a['al']:g}": a["al"] * V.max(1) + (1 - a["al"]) * V.min(1), "Equal weights (Laplace)": V.mean(1), "Largest regret (Savage)": -R.max(1), "Expected regret": -(R @ p), "Good enough in, % of the scenarios": 100 * (V >= a["min"]).mean(1), "Probability of a good enough result, %": 100 * ((V >= a["min"]) @ p), "Certainty equivalent": ce}
    t = pd.DataFrame({"Strategy": s} | {q: (-v if "egret" in q else v) for q, v in Q.items()})
    out.table(t, "Value of each rule", "Regret: small is good. All others: large is good.")
    W = pd.DataFrame([{"Rule": q, "Best strategy": " / ".join(s[i] for i in np.flatnonzero(v >= v.max() - 1e-9))} for q, v in Q.items()])
    out.table(W, "Choice by rule")
    K = np.array([stats.rankdata(-v, method="min") for v in Q.values()]).T
    out.fig(lambda: pl.heat(K, list(Q), s, "Rank", fmt=".0f"), "Rank by rule", "A robust strategy is near the front under all rules.")
    sd = np.sqrt(np.maximum((V ** 2) @ p - (V @ p) ** 2, 0))
    out.fig(lambda: dots(sd, V @ p, s, "Risk (std. deviation)", "Expected result", lines=False), "Expected result and risk")
    cb(.4)
    out.tab("If the probabilities are wrong")
    g = np.random.default_rng(1)
    A = g.dirichlet(np.ones(m), 20000)
    B = (A @ V.T).argmax(1)
    N = g.dirichlet(np.maximum(20 * p, .2), 20000)
    BN = (N @ V.T).argmax(1)
    out.table(pd.DataFrame({"Strategy": s, "Best for this share of all probabilities, %": [100 * (B == i).mean() for i in range(n)], "Best near the given probabilities, %": [100 * (BN == i).mean() for i in range(n)], "Mean loss against the best, all probabilities": [((A @ V.T).max(1) - A @ V[i]).mean() for i in range(n)]}), "How often is each strategy best?")
    rows = []
    b = int(np.argmax(V @ p))
    for j in range(m):
        q = np.linspace(0, 1, 201)
        o = np.delete(p, j)
        o = o / o.sum() if o.sum() > 0 else np.ones(m - 1) / (m - 1)
        E = np.array([np.insert(o * (1 - u), j, u) @ V.T for u in q])
        w = E.argmax(1)
        c = np.flatnonzero(w != w[int(round(200 * p[j]))])
        near = c[np.argmin(np.abs(q[c] - p[j]))] if len(c) else None
        rows.append({"Scenario": k[j], "Probability now": p[j], "Best strategy changes at": q[near] if near is not None else np.nan, "to": s[w[near]] if near is not None else "never"})
        if j < 4:
            out.fig(lambda E=E, j=j, q=q: cp.groups(q, {s[i]: E[:, i] for i in range(n)}, "Expected result", f"Probability of: {k[j]}", markers=False, vline=float(p[j]), vtext="now"), f"Expected results if '{k[j]}' becomes more or less likely")
    out.table(pd.DataFrame(rows), "Break-even probabilities", "The other scenarios keep their proportions.")
    out.tab("What is information worth?")
    pf = V.max(0) @ p
    vi = [{"Knowing for sure whether it is": k[j], "Value": p[j] * V[:, j].max() + ((V @ p - p[j] * V[:, j]).max()) - (V @ p).max()} for j in range(m)]
    out.table(pd.DataFrame({"Item": ["Expected result with the best strategy", "Expected result if the scenario were known", "Value of perfect information"], "Value": [(V @ p).max(), pf, pf - (V @ p).max()]}), "Value of information", "The most one should pay for a perfect study of the future.")
    out.table(pd.DataFrame(vi).sort_values("Value", ascending=False), "Value of knowing one scenario")
    mx = None
    if n > 1:                                                                  # mixture of strategies with the smallest largest regret
        from scipy.optimize import linprog
        r = linprog(np.r_[np.zeros(n), 1], A_ub=np.column_stack([R.T, -np.ones(m)]), b_ub=np.zeros(m), A_eq=np.r_[np.ones(n), 0][None], b_eq=[1], bounds=[(0, 1)] * n + [(None, None)])
        if r.success:
            mx = r.x[:n]
            out.table(pd.DataFrame({"Strategy": s, "Share, %": 100 * mx}), "Mixture with the smallest largest regret", f"Largest regret {r.x[-1]:.2f}, against {R.max(1).min():.2f} for the best single strategy. Only sensible when the strategies can be combined.")
    vt = W["Best strategy"].str.split(" / ").explode().value_counts()
    rb = s[int(np.argmin(R.max(1)))]
    out.head().cards({"Strategies": n, "Scenarios": m, "Best expected result": s[b], "Smallest largest regret": rb, "Chosen by most rules": f"{vt.index[0]} ({vt.iloc[0]} of {len(Q)})", "Value of perfect information": pf - (V @ p).max()})
    out.good((f"{s[b]} is best by expected value and also has the smallest largest regret." if rb == s[b] else f"{s[b]} has the best expected result, {rb} the smallest largest regret.") + f" {s[b]} stays best for {100 * (BN == b).mean():.0f}% of the probabilities close to the given ones.")


page("fsrobust", "Robust decisions over the scenarios", "rule", "Regret, worst case, Hurwicz, satisficing, break-even probabilities, value of information", "Which strategy holds in all futures? Ten rules, and what happens when the probabilities are wrong.", "Savage (1951); Wald (1950); Hurwicz (1951); Lempert, Popper and Bankes (2003)", "", None, _o5, _c5, "Test the strategies")


# ==================================================================== growth
GR0 = pd.DataFrame([("Reference", 36., 34., 1.2, .4, 1., .5), ("Reform", 36., 38., 1.6, .7, 1.4, 1.3), ("Stagnation", 36., 26., .8, .1, .6, 0.)], columns=["Scenario", "Investment today, % of GDP", "Investment in the long run, % of GDP", "Working-age population, % a year", "Employment rate, % a year", "Skills (human capital), % a year", "Productivity, % a year"])


def _o6(o, x):
    a = {}
    a["D"] = sheet(o, "D", "Scenarios", GR0, rows="dynamic", load=False)
    c = st.columns(5)
    a["Y"] = o.num(c[0], "Y", "GDP today", 240., .001, None, "Any unit, for example billions.")
    a["KY"] = o.num(c[1], "KY", "Capital / GDP", 3., .3, 12., None, .1)
    a["al"] = o.num(c[2], "al", "Share of capital", .4, .1, .8, None, .05)
    a["de"] = o.num(c[3], "de", "Depreciation, % a year", 5., .5, 20., None, .5)
    a["pop"] = o.num(c[4], "pop", "Population growth, % a year", 1.4, -3., 5., None, .1)
    c = st.columns(5)
    a["y0"] = o.int(c[0], "y0", "Year today", 2025, 1900, 2100)
    a["T"] = o.int(c[1], "T", "Years ahead", 25, 5, 75)
    a["hl"] = o.num(c[2], "hl", "Half-life of the change of investment, years", 5., .5, 50., None, 1.)
    a["sg"] = o.num(c[3], "sg", "Uncertainty of productivity growth, points", .7, 0., 5., "Standard deviation of the long-run mean over the whole horizon.", .1)
    a["B"] = o.int(c[4], "B", "Simulations", 3000, 500, 50000, step=500)
    return a


def _solow(a, r, g=None, sh=None, al=None, de=None):
    T_, al, de = a["T"], al if al is not None else a["al"], (de if de is not None else a["de"]) / 100
    s0, s1 = r[0] / 100, r[1] / 100
    n = np.log1p(r[2] / 100) + np.log1p(r[3] / 100) + np.log1p(r[4] / 100)
    g = r[5] / 100 if g is None else g
    g = np.asarray(g, float)
    shp = g.shape
    K, L, A = np.full(shp, float(a["KY"])), np.ones(shp), np.ones(shp)
    c = 1 / K ** al
    Y = [np.ones(shp)]
    Ks = [K]
    for t in range(1, T_ + 1):
        s = s1 + (s0 - s1) * .5 ** (t / a["hl"])
        K = K * (1 - de) + s * Y[-1]
        L, A = L * np.exp(n), A * np.exp(g)
        Y.append(c * A * K ** al * L ** (1 - al))
        Ks.append(K)
    return np.array(Y), np.array(Ks), n


def _c6(out, x, a, cb):
    cols = list(GR0.columns[1:])
    D = clean(a["D"], "Scenario", cols, 1)
    yr = a["y0"] + np.arange(a["T"] + 1)
    P = np.exp(np.log1p(a["pop"] / 100) * np.arange(a["T"] + 1))
    R, rows, dec = {}, [], []
    al = a["al"]
    for _, r in D.iterrows():
        v = r[cols].to_numpy(float)
        Y, K, n = _solow(a, v)
        R[r["Scenario"]] = Y, K, v
        gy = np.log(Y[-1] / Y[0]) / a["T"]
        gk = np.log(K[-1] / K[0]) / a["T"]
        ss = v[5] / 100 / (1 - al) + n
        kstar = v[1] / 100 / (np.exp(ss) - 1 + a["de"] / 100)
        rows.append({"Scenario": r["Scenario"], f"GDP in {yr[-1]}": a["Y"] * Y[-1], "Times today": Y[-1], "Growth, % a year": 100 * (np.exp(gy) - 1), "Growth per head, % a year": 100 * (np.exp(gy - np.log1p(a["pop"] / 100)) - 1), "Growth in the last ten years, %": 100 * ((Y[-1] / Y[-11]) ** .1 - 1) if a["T"] >= 10 else np.nan, "Growth in the very long run, %": 100 * (np.exp(ss) - 1), "Capital / GDP at the end": K[-1] / Y[-1], "Capital / GDP in the very long run": kstar})
        dec.append({"Scenario": r["Scenario"], "Capital": 100 * al * gk, "Working-age population": 100 * (1 - al) * np.log1p(v[2] / 100), "Employment rate": 100 * (1 - al) * np.log1p(v[3] / 100), "Skills": 100 * (1 - al) * np.log1p(v[4] / 100), "Productivity": v[5], "Growth": 100 * gy})
    out.tab("Paths")
    t = pd.DataFrame(rows)
    out.table(t, "Scenarios")
    out.fig(lambda: cp.groups(yr, {k: a["Y"] * v[0] for k, v in R.items()}, "GDP", markers=False), "GDP")
    out.fig(lambda: cp.groups(yr, {k: 100 * v[0] / P for k, v in R.items()}, "Today = 100", markers=False), "GDP per head")
    out.fig(lambda: cp.groups(yr[1:], {k: 100 * (v[0][1:] / v[0][:-1] - 1) for k, v in R.items()}, "% a year", markers=False), "Growth", "Growth fades when capital per worker has caught up: only productivity, skills and people carry it for ever.")
    out.fig(lambda: cp.groups(yr, {k: v[1] / v[0] for k, v in R.items()}, "Capital / GDP", markers=False), "Capital in relation to GDP", "A rising line: more and more capital for the same output.")
    if any(v[1][-1] / v[0][-1] > 6 for v in R.values()):
        out.bad("Capital grows to more than six times GDP in a scenario. Such high investment with so little productivity is rare in history: check the numbers.")
    out.tab("Where does growth come from?")
    d = pd.DataFrame(dec)
    out.table(d, "Contributions, % points a year")

    def bars():
        f = go.Figure()
        for j, c in enumerate(["Capital", "Working-age population", "Employment rate", "Skills", "Productivity"]):
            f.add_bar(x=d["Scenario"], y=d[c], name=c, marker_color=CAT[j % len(CAT)])
        f.update_layout(barmode="relative")
        f.update_yaxes(title_text="% points a year")
        return pl.finish(f, 420, True)
    out.fig(bars, "Contributions to growth")
    cb(.3)
    out.tab("Uncertainty")
    g = np.random.default_rng(1)
    Z = {}
    rows = []
    for k, (Y, K, v) in R.items():
        q = _solow(a, v, v[5] / 100 + g.normal(0, a["sg"] / 100, a["B"]))[0] * a["Y"]
        Z[k] = q
        e = q[-1]
        rows.append({"Scenario": k, "5%": np.quantile(e, .05), "25%": np.quantile(e, .25), "Median": np.median(e), "75%": np.quantile(e, .75), "95%": np.quantile(e, .95), "Probability that GDP doubles, %": 100 * (e > 2 * a["Y"]).mean()})
    out.table(pd.DataFrame(rows), f"GDP in {yr[-1]}")
    k0 = list(Z)[0]
    out.fig(lambda: cp.curve(yr, np.median(Z[k0], 1), np.quantile(Z[k0], .05, 1), np.quantile(Z[k0], .95, 1), "", "GDP", name=k0), f"{k0}: 90% band")
    out.fig(lambda: cp.dens({k: z[-1] for k, z in list(Z.items())[:5]}, f"GDP in {yr[-1]}"), "Distributions at the end")
    out.tab("What matters most?")
    v = R[k0][2]
    b0 = R[k0][0][-1]
    To = []
    for j, (c, s) in enumerate(zip(cols, (5, 5, .3, .3, .5, .5))):
        u, w = v.copy(), v.copy()
        u[j] -= s
        w[j] += s
        To.append((f"{c.split(',')[0]} ± {s:g}", 100 * (_solow(a, u)[0][-1] / b0 - 1), 100 * (_solow(a, w)[0][-1] / b0 - 1)))
    To.append(("Share of capital ± 0.05", 100 * (_solow(a, v, al=al - .05)[0][-1] / b0 - 1), 100 * (_solow(a, v, al=al + .05)[0][-1] / b0 - 1)))
    To.append(("Depreciation ± 1", 100 * (_solow(a, v, de=a["de"] + 1)[0][-1] / b0 - 1), 100 * (_solow(a, v, de=a["de"] - 1)[0][-1] / b0 - 1)))
    To.sort(key=lambda q: abs(q[2] - q[1]))

    def tor():
        f = go.Figure()
        f.add_bar(y=[q[0] for q in To], x=[q[1] for q in To], orientation="h", name="Lower", marker_color=CAT[1])
        f.add_bar(y=[q[0] for q in To], x=[q[2] for q in To], orientation="h", name="Higher", marker_color=pl.main()[0])
        f.update_layout(barmode="overlay")
        f.update_xaxes(title_text=f"Change of GDP in {yr[-1]}, %")
        return pl.finish(f, 120 + 38 * len(To), True, unified=False)
    out.fig(tor, f"{k0}: change of one number at a time")
    out.table(pd.DataFrame(To[::-1], columns=["Change", "Lower, %", "Higher, %"]), "In numbers")
    out.head().cards({"Scenarios": len(D), f"{k0}: growth, % a year": t["Growth, % a year"][0], "Growth per head, % a year": t["Growth per head, % a year"][0], f"GDP in {yr[-1]}, times today": t["Times today"][0], "Matters most": To[-1][0].split(" ±")[0]})
    out.good("; ".join(f"{q['Scenario']}: {q['Growth, % a year']:.1f}% a year" for q in rows_(t)) + f". In the very long run only people, skills and productivity count: {t['Growth in the very long run, %'][0]:.1f}% in {k0.lower()}.")


def rows_(t):
    return t.to_dict("records")


page("fsgrowth", "Long-run growth", "landscape", "Capital, people, skills and productivity; scenarios, contributions, uncertainty, sensitivity", "Projects GDP decades ahead from its sources in place of extrapolating a line.", "Solow (1956); Mankiw, Romer and Weil (1992); Loayza and Pennings (2022)", "World Bank Long Term Growth Model", None, _o6, _c6, "Project growth")


# ==================================================================== population
def _pop0():
    ag = [f"{5 * i} to {5 * i + 4}" for i in range(17)] + ["85 and over"]
    w = np.array([2480, 2380, 2050, 1700, 1560, 1690, 1830, 1810, 1610, 1330, 1130, 960, 780, 590, 390, 250, 150, 95.])
    s = np.array([.975, .998, .9985, .998, .9975, .997, .9965, .9955, .994, .991, .986, .978, .965, .943, .90, .83, .72, .45])
    f = np.array([0, 0, 0, .012, .085, .150, .155, .110, .045, .006, 0, 0, 0, 0, 0, 0, 0, 0])
    return pd.DataFrame({"Age": ag, "Women, thousands": w, "Men, thousands": np.round(w * np.linspace(1.05, .87, 18)), "Women: share that survives five years": s, "Men: share that survives five years": np.round(np.clip(s - np.linspace(.002, .05, 18), 0, 1), 4), "Births per woman and year": f, "Net migration in five years, thousands": np.r_[-2, -2, -2, -6, -14, -14, -9, -5, -3, -2, np.zeros(8)]})


def _o7(o, x):
    a = {}
    a["D"] = sheet(o, "D", "Population by age", _pop0(), height=330, help="Five-year groups. The example is fictitious. The last column is for women and men together.", cfg={"Age": NC.TextColumn(disabled=True)})
    c = st.columns(5)
    a["y0"] = o.int(c[0], "y0", "Year of the table", 2025, 1900, 2100)
    a["T"] = o.int(c[1], "T", "Steps of five years", 7, 1, 20)
    a["f1"] = o.num(c[2], "f1", "Births per woman in the end", 2.1, .5, 8., "The change runs in a straight line.", .1)
    a["fv"] = o.num(c[3], "fv", "High and low variant ±", .5, 0., 3., None, .1)
    a["imp"] = o.num(c[4], "imp", "Fall of mortality, % a year", 1., -2., 5., None, .25)
    return a


def _c7(out, x, a, cb):
    D = a["D"].copy()
    V = D.iloc[:, 1:].apply(pd.to_numeric, errors="coerce").fillna(0).to_numpy(float)
    ag = list(D["Age"].astype(str))
    P, S, f, M = V[:, :2], np.clip(V[:, 2:4], 0, 1), 5 * V[:, 4], np.column_stack([V[:, 5] / 2] * 2)
    if P.sum() <= 0 or f.sum() <= 0:
        raise ModelError("Population and births must be above zero.")
    T_, F0 = a["T"], f.sum()
    path = lambda e: F0 + (e - F0) * np.arange(1, T_ + 1) / T_
    run = lambda e=a["f1"], imp=a["imp"] / 100, mig=1.: F.cohort(P, S, f, M * mig, T_, imp, path(e))
    X, B = run()
    A = {"Middle": X, "High births": run(a["f1"] + a["fv"])[0], "Low births": run(max(a["f1"] - a["fv"], .3))[0], "No migration": run(mig=0.)[0], "Constant births": run(F0)[0], "Constant mortality": run(imp=0.)[0]}
    yr = a["y0"] + 5 * np.arange(T_ + 1)
    n = len(ag)
    y_, w_, o_ = slice(0, 3), slice(3, 13), slice(13, n)
    tot = lambda Z: Z.sum((1, 2)) / 1000
    dep = lambda Z: 100 * (Z[:, y_].sum((1, 2)) + Z[:, o_].sum((1, 2))) / Z[:, w_].sum((1, 2))
    mid = np.arange(n) * 5 + 2.5

    def med(z):
        c = np.r_[0, np.cumsum(z.sum(1))] / z.sum()
        return float(np.interp(.5, c, np.arange(n + 1) * 5.))
    out.tab("Projection")
    t = pd.DataFrame({"Year": yr, "Population, millions": tot(X), "Growth, % a year": np.r_[np.nan, 100 * ((tot(X)[1:] / tot(X)[:-1]) ** .2 - 1)], "Under 15, %": 100 * X[:, y_].sum((1, 2)) / X.sum((1, 2)), "15 to 64, %": 100 * X[:, w_].sum((1, 2)) / X.sum((1, 2)), "65 and over, %": 100 * X[:, o_].sum((1, 2)) / X.sum((1, 2)), "Dependants for 100 of working age": dep(X), "Median age": [med(z) for z in X], "Births in five years, millions": np.r_[np.nan, B / 1000], "Births per woman": np.r_[F0, path(a["f1"])]})
    out.table(t, "Population")
    out.fig(lambda: cp.groups(yr, {k: tot(v) for k, v in A.items()}, "Millions"), "Total population by variant")

    def pyr(i):
        def g():
            f_ = go.Figure()
            for j, (nm, c, s) in enumerate((("Men", pl.main()[0], -1), ("Women", CAT[1], 1))):
                z = X[i, :, 1 - j] / 1000
                f_.add_bar(y=ag, x=s * z, orientation="h", name=nm, marker_color=c, customdata=z, hovertemplate="%{y}: %{customdata:.3f} million<extra></extra>")
                z0 = X[0, :, 1 - j] / 1000
                f_.add_scatter(y=ag, x=s * z0, mode="lines", line=dict(color=INK, width=1.4, dash="dot"), name=f"{yr[0]}", showlegend=j == 0)
            m = X.max() / 1000 * 1.05
            k = np.round(np.linspace(0, m, 4), 1 if m > 1 else 2)
            f_.update_layout(barmode="overlay", bargap=.08)
            f_.update_xaxes(title_text="Millions", range=[-m, m], tickvals=np.r_[-k[::-1], k[1:]], ticktext=[f"{abs(v):g}" for v in np.r_[-k[::-1], k[1:]]])
            return pl.finish(f_, 500, True, unified=False)
        return g
    for i in dict.fromkeys((0, T_ // 2, T_)):
        out.fig(pyr(i), f"Pyramid {yr[i]}", "Dotted: the first year." if i else "")
    out.tab("Structure")
    out.fig(lambda: cp.groups(yr, {"Under 15": X[:, y_].sum((1, 2)) / 1000, "15 to 64": X[:, w_].sum((1, 2)) / 1000, "65 and over": X[:, o_].sum((1, 2)) / 1000}, "Millions"), "Age groups")
    out.fig(lambda: cp.groups(yr, {k: dep(v) for k, v in A.items()}, "Dependants for 100 of working age"), "Dependency by variant", "A falling line is the demographic window: fewer dependants for each worker.")
    out.fig(lambda: pl.heat(100 * X.sum(2).T / X.sum((1, 2)), [str(v) for v in yr], ag, "Share, %", fmt=".1f"), "Share of each age group")
    w15 = X[:, w_].sum((1, 2))
    g_ = 100 * ((w15[1:] / w15[:-1]) ** .2 - 1)
    out.table(pd.DataFrame({"From": yr[:-1], "To": yr[1:], "Working-age population, % a year": g_, "Total population, % a year": t["Growth, % a year"].to_numpy()[1:], "Demographic dividend, points a year": g_ - t["Growth, % a year"].to_numpy()[1:]}), "Demographic dividend", "Growth of the working age minus growth of the population: the push for income per head if the additional people find work.")
    cb(.6)
    out.tab("What drives the result?")
    b0 = tot(X)[-1]
    ch = pd.DataFrame([{"Change": k, f"Population in {yr[-1]}, millions": tot(v)[-1], "Difference, %": 100 * (tot(v)[-1] / b0 - 1), "Dependants for 100": dep(v)[-1], "Median age": med(v[-1])} for k, v in A.items()])
    out.table(ch, "Variants")
    mo = F.cohort(P, S, f, M * 0, T_, 0, np.full(T_, 2.1))[0]
    out.note(f"Momentum: with 2.1 births per woman from today on, no migration and constant mortality the population would still change by {100 * (tot(mo)[-1] / tot(mo)[0] - 1):.0f}% by {yr[-1]}, only because of its age structure.")
    b, d_ = B.sum(), None
    mg = M.sum() * T_
    out.table(pd.DataFrame({"Item": [f"Population {yr[0]}", "Births", "Deaths", "Net migration", f"Population {yr[-1]}"], "Millions": [X[0].sum() / 1000, b / 1000, -(X[0].sum() + b + mg - X[-1].sum()) / 1000, mg / 1000, X[-1].sum() / 1000]}), "Balance of the whole period")
    e0 = lambda Sx: 5 * (np.cumprod(np.r_[1, Sx[:-1]]).sum() + np.prod(Sx[:-1]) * Sx[-1] / (1 - Sx[-1])) - 2.5 if Sx[-1] < 1 else np.nan
    out.table(pd.DataFrame({"": ["Women", "Men"], f"Life expectancy in the table of {yr[0]}, about": [e0(S[:, 0]), e0(S[:, 1])]}), "Check of the survival table", "If these numbers do not look like the country, correct the survival columns.")
    pk = int(np.argmin(dep(X)))
    out.head().cards({f"Population {yr[0]}, millions": tot(X)[0], f"Population {yr[-1]}, millions": tot(X)[-1], "Range of the variants, millions": f"{min(tot(v)[-1] for v in A.values()):.1f} to {max(tot(v)[-1] for v in A.values()):.1f}", f"Median age {yr[-1]}": t["Median age"].iloc[-1], "Fewest dependants": str(yr[pk])})
    out.good(f"From {tot(X)[0]:.1f} to {tot(X)[-1]:.1f} million by {yr[-1]}. The share of people of 65 and over goes from {t['65 and over, %'][0]:.1f}% to {t['65 and over, %'].iloc[-1]:.1f}%.")


page("fspop", "Population by age", "family_restroom", "Cohort-component projection, pyramids, dependency, dividend, momentum, variants", "Moves every age group forward with births, deaths and migration. The surest part of any long-term view.", "Leslie (1945); Preston, Heuveline and Guillot (2001)", "demography, bayesPop (R); Spectrum", None, _o7, _c7, "Project the population")


# ==================================================================== reference class
def _ref0():
    g = np.random.default_rng(3)
    p = np.round(g.lognormal(4, .8, 24), 0)
    c = np.round(p * np.exp(g.normal(.22, .28, 24)), 0)
    d = np.round(g.uniform(2, 8, 24), 1)
    return pd.DataFrame({"Project": [f"Project {i + 1}" for i in range(24)], "Planned cost": p, "Real cost": c, "Planned years": d, "Real years": np.round(d * np.exp(g.normal(.25, .25, 24)), 1)})


def _o8(o, x):
    a = {}
    a["D"] = sheet(o, "D", "Finished projects of the same kind", _ref0(), rows="dynamic", height=300, help="Plans and outcomes. Years are optional. The example is fictitious.")
    c = st.columns(4)
    a["c"] = o.num(c[0], "c", "Planned cost of the new project", 120., .0001, None)
    a["d"] = o.num(c[1], "d", "Its planned years", 5., .01, None)
    a["p"] = o.int(c[2], "p", "Accepted risk of exceeding the budget, %", 20, 1, 50)
    a["w"] = o.num(c[3], "w", "Trust in the own plan", 0., 0., 1., "0: only the reference class counts. 1: only the plan.", .1)
    return a


def _c8(out, x, a, cb):
    D = clean(a["D"], "Project", ["Planned cost", "Real cost"], 6)
    G = {"cost": (D["Real cost"] / D["Planned cost"]).to_numpy(float)}
    y = D[["Planned years", "Real years"]].apply(pd.to_numeric, errors="coerce").dropna()
    if len(y) >= 6:
        G["time"] = (y["Real years"] / y["Planned years"]).to_numpy(float)
    if any((v <= 0).any() or not np.isfinite(v).all() for v in G.values()):
        raise ModelError("All plans and outcomes must be above zero.")
    pl_ = {"cost": a["c"], "time": a["d"]}
    unit = {"cost": "Cost", "time": "Years"}
    H = {}
    for k, r in G.items():
        out.tab(unit[k])
        n = len(r)
        l = np.log(r)
        q = np.array([.05, .2, .5, .8, .95])
        t = l.mean() / (l.std(ddof=1) / np.sqrt(n))
        out.table(pd.DataFrame({"Item": ["Projects", "Mean outcome / plan", "Median", "Lowest", "Highest", "Above the plan, %", "More than 20% above, %"], "Value": [n, r.mean(), np.median(r), r.min(), r.max(), 100 * (r > 1).mean(), 100 * (r > 1.2).mean()]}), "How good were earlier plans?")
        e = np.sort(r)
        z = np.exp(l.mean() + stats.norm.ppf(np.linspace(.005, .995, 200)) * l.std(ddof=1))

        def ecdf(e=e, z=z, n=n):
            f = go.Figure()
            f.add_scatter(x=np.repeat(e, 2)[1:], y=np.repeat(np.arange(1, n + 1) / n, 2)[:-1], mode="lines", name="Projects", line=dict(color=INK, width=2.4))
            f.add_scatter(x=z, y=np.linspace(.005, .995, 200), mode="lines", name="Lognormal", line=dict(color=pl.main()[0], width=2, dash="dash"))
            f.add_vline(x=1, line=dict(color=GREY, dash="dot"))
            f.add_hline(y=1 - a["p"] / 100, line=dict(color=CAT[1], dash="dash"))
            f.update_xaxes(title_text="Outcome / plan")
            f.update_yaxes(title_text="Share of the projects")
            return pl.finish(f, 400, True, unified=False)
        out.fig(ecdf, "Distribution of the overruns", "Horizontal line: the accepted risk. Where it meets the curve, the uplift can be read.")
        s = stats.binomtest(int((r > 1).sum()), n)
        sh = stats.shapiro(l)
        out.tests([T("Plans are right on average", "Mean of the logarithm is zero", t, f"t({n - 1})", 2 * stats.t.sf(abs(t), n - 1), "Too low" if t > 0 else "Too high", "No bias shown"), T("As many above as below", "Half of the projects exceed the plan", (r > 1).mean(), "Binomial", s.pvalue, "One-sided errors", "Balanced"), T("Logarithm of the ratio is normal", "Normal (Shapiro and Wilk)", sh.statistic, "W", sh.pvalue, "Use the empirical quantiles", "The lognormal line fits")], "Are the plans biased?")
        g = np.random.default_rng(1)
        B = r[g.integers(0, n, (4000, n))]
        u = lambda p: float(np.quantile(r, p))
        A = 1 - a["p"] / 100
        w = a["w"]
        up = np.exp((1 - w) * np.log(u(A)))
        ci = np.quantile(np.quantile(B, A, axis=1), [.05, .95])
        H[k] = pl_[k] * up, pl_[k] * np.exp((1 - w) * np.log(u(.5)))
        out.table(pd.DataFrame({"Risk of being above, %": 100 * (1 - q), "Uplift on the plan, %": [100 * (np.exp((1 - w) * np.log(u(v))) - 1) for v in q], unit[k]: [pl_[k] * np.exp((1 - w) * np.log(u(v))) for v in q], "Lognormal, uplift %": [100 * (np.exp((1 - w) * (l.mean() + stats.norm.ppf(v) * l.std(ddof=1))) - 1) for v in q]}), "New project", f"At {a['p']}% risk: {H[k][0]:.3g}, uplift {100 * (up - 1):.0f}% (90% interval of the uplift from the sample of projects: {100 * (ci[0] - 1):.0f} to {100 * (ci[1] - 1):.0f}%).")
        if k == "cost":
            P = D["Planned cost"].to_numpy(float)
            c = stats.spearmanr(P, r)
            out.fig(lambda P=P, r=r: cp.scatter(np.log10(P), r, "Planned cost, log₁₀", "Outcome / plan", fit=True), "Do large projects overrun more?", f"Rank correlation {c[0]:.2f}, p-value {c[1]:.3f}.")
        # leave-one-out
        e0, e1 = [], []
        for i in range(n):
            m = np.exp(np.mean(np.delete(l, i)))
            e0.append(abs(r[i] - 1)), e1.append(abs(r[i] / m - 1))
        cv = np.mean([r[i] <= np.quantile(np.delete(r, i), A) for i in range(n)])
        out.table(pd.DataFrame({"Item": ["Mean error of the plans, %", "Mean error after the correction, %", f"Within the {100 * A:.0f}% budget when each project was left out, %"], "Value": [100 * np.mean(e0), 100 * np.mean(e1), 100 * cv]}), "Check: each project forecast from the others")
    if len(G) > 1:
        i = D.index.isin(y.index)
        out.tab("Cost and time")
        c = stats.spearmanr(G["cost"][i], G["time"])
        out.fig(lambda: cp.scatter(G["time"], G["cost"][i], "Real / planned years", "Real / planned cost", fit=True), "Do late projects also cost more?", f"Rank correlation {c[0]:.2f}, p-value {c[1]:.3f}.")
    c = H["cost"]
    out.head().cards({"Projects": len(D), "Planned cost": a["c"], "Expected (median)": c[1], f"Budget at {a['p']}% risk": c[0], "Uplift, %": f"{100 * (c[0] / a['c'] - 1):.0f}"} | ({f"Years at {a['p']}% risk": H["time"][0]} if "time" in H else {}))
    out.good(f"Projects of this kind ended at {np.median(G['cost']):.2f} times the plan (median). For a {a['p']}% risk of exceeding the budget plan {c[0]:.4g} in place of {a['c']:g}.")


page("fsref", "Reference class forecast", "account_tree", "Outside view for plans: overruns of similar projects, uplift, bias tests", "Plans are too optimistic. The outcomes of similar finished projects tell how much must be added.", "Kahneman and Tversky (1979); Flyvbjerg (2008)", "", None, _o8, _c8, "Correct the plan")
