"""Asymmetric and multiple-threshold ARDL: options, computation and tabs of the analyses that need split regressors."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from engine import ardl as A, mtn as MT, nk as K
from engine.base import ModelError
from ui import plots as pl
from ui.colors import CAT, parula_colors
from ui.kit import advanced
from ui.report import cell, pval
from .common import draws_fig, star

RJ = "***, **, *: the null hypothesis is rejected at 1, 5 and 10%."
SCH = {"gs": "Wild, residuals under symmetry (Golitsis and Szamosi 2026)", "syg": "Resampled, residuals of the free model (Shin, Yu and Greenwood-Nimmo 2014)", "cho": "Resampled, linear model as the null (Cho 2026)"}
MORE = {"symb": "Bootstrap tests of symmetry", "num": "Number of thresholds", "thr": "Best threshold and its confidence set", "comb": "Models with and without symmetry", "prot": "Is the asymmetry a drift?", "innov": "Signed innovations", "lp": "Local projections", "roll": "Moving windows"}
S0 = {"lr": "Long run", "add": "Short run, sums", "pair": "Short run, lag by lag", "imp": "First period", "all": "Long and short run", "prim": "Long run, static equation"}


# ================================================================ options
def options(o, kind, T):
    df = ["num"] if kind == "mt" else ["symb", "comb"]
    m = o.multi(st, "more", "Further analyses", list(MORE), df, names=MORE, help="Each one takes a few seconds. The results are in their own tabs.")
    on = lambda *k: not any(a in m for a in k)
    with advanced("Settings of the further analyses"):
        c = st.columns([2.8, 1.6, 1.6, 1])
        s = o.sel(c[0], "sch", "Bootstrap of the symmetry tests", SCH, off=on("symb"))
        o.sel(c[1], "snull", "Null hypothesis", {"own": "Each test its own", "linear": "Linear model"}, off=on("symb") or s == "cho")
        o.sel(c[2], "sdr", "Residuals drawn ", {"auto": "As in the scheme", **A.DRAWS}, off=on("symb"))
        o.int(c[3], "sB", "Replications  ", 499, 99, 9999, step=100, off=on("symb", "num", "thr", "prot", "innov"))
        c = st.columns([1.3, 1.3, 1.3, 1.6, 1.5])
        o.int(c[0], "tmax", "Largest number of thresholds", 2, 1, 4, off=on("num"))
        o.num(c[1], "ttr", "Smallest share of a regime", .15, .02, .3, step=.01, off=on("num", "thr"))
        o.int(c[2], "tng", "Points of the search", 60, 20, 300, step=10, off=on("num", "thr"))
        o.int(c[3], "gridB", "Samples of the interval of the root", 199, 0, 999, step=100, off=on("prot"), help="Grid bootstrap of Hansen (1999) for the sum of the autoregressive coefficients. Zero: no interval.")
        o.int(c[4], "rw", "Window, periods (0: automatic)", 0, 0, 5000, off=on("roll"))
        q = max(2, min(12, T // 20))
        c = st.columns([1.2, 1.2, 1.2, 1.3, 1.1, 1.4])
        o.int(c[0], "iP", "Most lags of y", q, 0, 24, off=on("innov"))
        o.int(c[1], "iQ", "Most lags of the innovations", q, 0, 24, off=on("innov"))
        o.int(c[2], "iar", "Lags of the regressor (0: BIC)", 0, 0, 24, off=on("innov", "lp"))
        o.sel(c[3], "iic", "Choice of the lags  ", {"aic": "Akaike (AIC)", "bic": "Schwarz (BIC)"}, off=on("innov"))
        o.int(c[4], "iH", "Horizon", 24, 4, 120, off=on("innov", "lp"))
        o.int(c[5], "lpl", "Lags in the projections", 2, 1, 24, off=on("lp"))
        c = st.columns([1.7, 1.7, 1.5, 1.2])
        o.tog(c[0], "ihyb", "Add the lagged levels", False, off=on("innov"), help="An error correction form next to the innovations.")
        o.tog(c[1], "idep", "Bootstrap for dependent errors", False, off=on("innov"), help="Wild weights that change slowly over time.")
        g = o.tog(c[2], "ist", "Split by the level", False, off=on("innov"), help="Above and below a level of the regressor instead of positive and negative innovations.")
        o.num(c[3], "itau", "Level", 0., off=not g)


# ================================================================ computation
def compute(z, x, cb=None):
    M, m = z["M"], x.get("more") or []
    if not M.pairs() or not m:
        return
    say, V = {}, M.pairs()
    B, seed, dr, bl = x.get("sB", 499), x.get("seed", 1), x.get("draw", "iid"), x.get("bblk", 0)
    go_ = {}

    def do(k, f):
        try:
            go_[k] = f()
        except (ModelError, np.linalg.LinAlgError, ValueError, IndexError) as e:
            say[k] = str(e) if isinstance(e, ModelError) else "It could not be computed with these lags and this sample."
        if cb:
            cb((m.index(k) + 1) / len(m))
    for k in m:
        if k == "symb":
            h = x["sdr"]
            do(k, lambda: K.symboot(M, B, seed, x["sch"], None if h == "auto" else h, x["snull"], bl))
        elif k == "comb":
            do(k, lambda: K.combos(M.like(rest=None)))
        elif k == "thr":
            do(k, lambda: [K.threshold(M, M.src[J[0]], x["ttr"], x["tng"], B, seed, dr, bl) for _, J in V])
        elif k == "num":
            do(k, lambda: [(v, MT.number(M, M.src[J[0]], x["tmax"], x["ttr"], x["tng"], B, seed, dr, bl), MT.compare(M, M.src[J[0]], extra=("This model", sorted(float(M.lo[j]) for j in J)[1:]))) for v, J in V])
        elif k == "prot":
            do(k, lambda: K.protocol(M, B, x["gridB"], seed))
        elif k == "roll":
            do(k, lambda: K.rolling(M, x["rw"], max(1, M.T // 150)))
        elif k in ("innov", "lp"):
            L = []
            for v, J in V:
                s = int(M.src[J[0]])
                Z = np.delete(M.X, s, 1)
                Z = Z if Z.shape[1] else None
                L.append((v, lambda s=s, Z=Z: K.innov(M.y, M.X[:, s], Z, x["iP"], x["iQ"], ar=x["iar"], ic=x["iic"], H=x["iH"], reps=B, dep=x["idep"], hyb=x["ihyb"], tau=x["itau"] if x["ist"] else None, level=x["cl"] / 100, seed=seed) if k == "innov" else K.lp(M.y, M.X[:, s], Z, x["iar"], lags=x["lpl"], H=x["iH"])))
            do(k, lambda: [(v, f()) for v, f in L])
    z["nk"], z["nks"] = go_, say


def tabs(z):
    """Extra tabs of this run: name -> function(R, z, p)."""
    q, s = z.get("nk") or {}, z.get("nks") or {}
    T = {}
    for n, ks, f in (("Thresholds", ("num", "thr"), tab_thr), ("Restricted models", ("comb",), tab_comb), ("Drift", ("prot",), tab_prot), ("Innovations", ("innov", "lp"), tab_inn), ("Moving windows", ("roll",), tab_roll)):
        if any(k in q or k in s for k in ks) or (n == "Restricted models" and z.get("path") is not None):
            T[n] = f
    return T


def failed(R, z, *ks):
    for k in ks:
        if k in (z.get("nks") or {}):
            st.info(f"{MORE[k]}: {z['nks'][k]}")


# ================================================================ asymmetry
def rng(r):
    f = lambda v: f"{v:.4g}"
    return "above " + f(r["lo"]) if r["hi"] > 1e299 else "up to " + f(r["hi"]) if r["lo"] < -1e299 else f"{f(r['lo'])} to {f(r['hi'])}"


def regimes(R, z):
    D = K.regimes(z["M"])
    if not D:
        return
    n = pd.DataFrame([{"Part": r["part"], "Changes": rng(r), "Number": r["n"], "Share, %": 100 * r["share"], "Mean": r["mean"], "Std. deviation": r["sd"], "Smallest": r["min"], "Largest": r["max"], "Sum": r["sum"], "In the regression": r["used"]} for r in D])
    R.table(n, "Changes in each part", "The parts add up to the change of the variable, so their running sums add up to its movement since the first period.")
    M = z["M"]
    k = [r for r in D if r["share"] < (.2 if sum(q["var"] == r["var"] for q in D) == 2 else .05) or r["n"] < 10]
    if k:
        R.note(f"Few changes in {', '.join(r['part'] for r in k)}: their coefficients rest on little information. " + ("Consider the average change as the threshold." if len(M.pairs()[0][1]) == 2 else "Use fewer bands."), "warning")


def symmetry(R, z):
    failed(R, z, "symb")
    q = (z.get("nk") or {}).get("symb")
    if not q:
        return
    d = pd.DataFrame([{"Variable": r["Variable"], "Null hypothesis": r["Null"], "Wald": cell(r["W"], 3) + star(r["pb"]), "Degrees of freedom": r["df"], "p-value, χ²": pval(r["pchi"]) if np.isfinite(r["pchi"]) else "", "p-value, F": pval(r["pF"]) if np.isfinite(r["pF"]) else "", "Bootstrap p": pval(r["pb"]), "10%": cell(r["cv"][0], 3), "5%": cell(r["cv"][1], 3), "1%": cell(r["cv"][2], 3), "At 5%": "Asymmetric" if r["pb"] < .05 else "Symmetric"} for r in q["rows"]])
    prim = any(r["key"] == "prim" for r in q["rows"])
    R.table(d, "Bootstrap tests of symmetry", f"{SCH[z['x']['sch']]}. {q['B']:,} samples; residuals drawn: {A.DRAWS[q['how']].lower()}. The stars follow the bootstrap." + (" With a trend the running sums and the trend are close to collinear, so the usual tables do not hold; the static equation has no table at all." if prim else ""), numbers=pd.DataFrame([{k: v for k, v in r.items() if k not in ("draws", "cv", "key")} for r in q["rows"]]))
    g = [r for r in q["rows"] if r["Variable"] == q["rows"][0]["Variable"]][:6]
    R.fig(draws_fig([(S0[r["key"]], r["draws"], r["W"], r["cv"][1]) for r in g]), f"Bootstrap distributions under symmetry: {q['rows'][0]['Variable'].lower() if ' ' in q['rows'][0]['Variable'] else q['rows'][0]['Variable']}")


def searched(R, z):
    """Search of the estimated thresholds that define the model."""
    for v, S in z["srch"].items():
        c = z["cuts"][v]
        f = pl.grid(1, len(S), [f"Threshold {i + 1}: {c[i]:.4g}" for i in range(len(S))])
        lim = -2 * np.log(1 - np.sqrt(.95))
        for i, (g, L) in enumerate(S):
            f.add_scatter(x=g, y=L, mode="lines+markers", line=dict(color=pl.main()[0], width=1.8), marker=dict(size=5), showlegend=False, hovertemplate="%{x:.4g}: %{y:.3f}<extra></extra>", row=1, col=i + 1)
            f.add_hline(y=lim, line=dict(color=pl.main()[2], width=1.4, dash="dash"), row=1, col=i + 1)
            f.add_vline(x=c[i], line=dict(color=pl.INK, width=1.4, dash="dot"), row=1, col=i + 1)
        f.update_yaxes(title_text="Likelihood ratio", col=1)
        f.update_xaxes(title_text=f"Change of {v}")
        R.fig(pl.finish(f, 350, unified=False), f"Search of the thresholds of {v}", "Each threshold given the others. Values under the dashed line form the 95% confidence set of Hansen (2000), a guide when the series are integrated.")


def longboot(R, z):
    if not z.get("mb"):
        return
    M, (B, ok) = z["M"], z["mb"]
    D = K.longboot(M, B, z["x"]["cl"] / 100)
    n = pd.DataFrame([{"Coefficient": r["name"], "Estimate": r["b"], "Bootstrap std. error": r["se"], "Robust std. error": r["rob"], "Lower": r["lo"], "Upper": r["hi"], "p-value": r["p"]} for r in D])
    d = n.astype(object)
    d["Estimate"], d["p-value"] = [cell(r["b"]) + star(r["p"]) for r in D], [pval(r["p"]) for r in D]
    R.table(d, f"Bootstrap errors and {z['x']['cl']}% percentile intervals", f"{B.shape[1]:,} samples made from the estimated model ({100 * ok:.0f}% adjust to the long run and are used). Robust error: from the interquartile range, for ratios with long tails.", numbers=n)


# ================================================================ multipliers
def multi(R, z, J, D, cl):
    """All regimes of one variable together: responses, differences, heat map and surface."""
    from .qhelp import surface
    M, a, k = z["M"], .5 - cl / 200, len(J)
    H = D.shape[1]
    h, nm, v = np.arange(H), [M.names[j] for j in J], M.regs[J[0]]["var"]
    col = parula_colors(k + 1)[:k][::-1]
    f = pl.lines(h, [D[j][:, 0] for j in J], nm, "Response", "Periods after the change", colors=col, zero=True, height=420)
    R.fig(f, f"Cumulative multipliers of all regimes of {v}", "Response to a lasting one-unit change in each regime. First regime in the list: the largest changes.", data=pd.DataFrame({"Period": h, **{n: D[j][:, 0] for n, j in zip(nm, J)}}))
    b1 = np.diff(D[:, :, 0], axis=1, prepend=0)
    show = [t for t in (0, 1, 2, 3, 4, 5, 10, 15, 20, 30, 50, H - 1) if t < H]
    show = list(dict.fromkeys(show))
    R.table(pd.DataFrame([{"Period": t, **{n: D[j][t, 0] for n, j in zip(nm, J)}} for t in show] + [{"Period": "Long run", **{n: r["b"] for n, r in zip(nm, [M.longrun()[j] for j in J])}}]), f"Cumulative multipliers of {v}", numbers=pd.DataFrame({"Period": h, **{f"{n}, cumulative": D[j][:, 0] for n, j in zip(nm, J)}, **{f"{n}, each period": b1[j] for n, j in zip(nm, J)}}))
    c = st.columns([1.5, 1.5, 3])
    A1 = c[0].selectbox("First regime", nm, 0, key=f"{R.key}_da{J[0]}")
    A2 = c[1].selectbox("Second regime", nm, k - 1, key=f"{R.key}_db{J[0]}")
    if A1 != A2:
        d = D[J[nm.index(A1)]] - D[J[nm.index(A2)]]
        R.fig(pl.lines(h, [d[:, 0]], ["Difference"], "Difference of the responses", "Periods after the change", [(np.quantile(d[:, 1:], a, 1), np.quantile(d[:, 1:], 1 - a, 1))], zero=True, height=340), f"{A1} minus {A2}, {cl}% band", "The band away from zero: the two regimes have different effects.")
    S = D[J][:, :, 0]
    R.fig(pl.heat(S, h, nm, "Response", text=False, xtitle="Periods after the change", ytitle="Regime", height=150 + 30 * k), f"Responses by regime and horizon: {v}")
    R.fig(surface(S, h, np.arange(k), "Response", "Periods after the change", "Regime", names=(None, nm)), f"Surface of the responses: {v}")


def steps(R, z, H, b):
    """Multipliers of the one-step and two-step estimates."""
    M = z["M"]
    try:
        D = M.multipliers(H, b=K.twocoef(M, z["two"])[:, None])[:, :, 0]
    except (KeyError, IndexError):
        return
    f = pl.grid(int(np.ceil(M.m / 3)), min(3, M.m), M.names)
    for j in range(M.m):
        for y, n, c in ((b[j], "One step", pl.main()[0]), (D[j], "Two steps", pl.main()[2])):
            f.add_scatter(x=np.arange(H + 1), y=y, mode="lines", name=n, legendgroup=n, showlegend=j == 0, line=dict(color=c, width=2.2), hovertemplate="%{y:.4g}", row=j // 3 + 1, col=j % 3 + 1)
    f.update_yaxes(title_text="Response", col=1)
    f.update_xaxes(title_text="Periods after the change", row=int(np.ceil(M.m / 3)))
    R.fig(pl.finish(f, 90 + 270 * int(np.ceil(M.m / 3)), True), "Multipliers, one step and two steps")


# ================================================================ regimes of the multiple-threshold model
def tab_regimes(R, z):
    M, x = z["M"], z["x"]
    E, G = MT.effects(M, x["cl"] / 100), MT.groups(M)
    R.cards({"Regimes": ", ".join(str(len(J)) for _, J in M.pairs()), "Periods used": str(M.n), "Adjustment speed": M.ls.b[0], **{f"Largest to smallest effect, {g['var']}": g["ratio"] for g in G if g["null"] == "ratio"}})
    regimes(R, z)
    for v, J in M.pairs():
        dx = np.diff(M.X[:, M.src[J[0]]])
        q = [E[i] for i in range(len(E)) if E[i]["var"] == v]
        k = len(J)
        col = parula_colors(k + 1)[:k][::-1]
        lo, hi = np.quantile(dx, [.002, .998])
        e = np.linspace(lo, hi, 41)
        f = go.Figure()
        for i, j in enumerate(J):
            h, _ = np.histogram(dx[(dx > M.lo[j]) & (dx <= M.hi[j])], e)
            f.add_bar(x=(e[1:] + e[:-1]) / 2, y=h, width=(e[1] - e[0]) * .94, marker_color=col[i], name=M.names[j], hovertemplate="%{x:.3g}: %{y}<extra>" + M.names[j] + "</extra>")
        for a in sorted(float(M.lo[j]) for j in J)[1:]:
            f.add_vline(x=a, line=dict(color=pl.INK, width=1.1, dash="dot"))
        f.update_layout(barmode="stack")
        f.update_xaxes(title_text=f"Change of {v}")
        f.update_yaxes(title_text="Periods")
        R.fig(pl.finish(f, 330, True, False), f"Changes of {v} by regime")
        L, B, L2 = pl.main()
        f = go.Figure(go.Bar(x=[a["part"] for a in q], y=[a["b"] for a in q], marker_color=[CAT[0] if a["b"] > 0 else CAT[1] for a in q], error_y=dict(type="data", symmetric=False, array=[a["hi"] - a["b"] for a in q], arrayminus=[a["b"] - a["lo"] for a in q], color=pl.INK, thickness=1.4, width=4), hovertemplate="%{x}: %{y:.4g}<extra></extra>"))
        f.add_hline(y=0, line=dict(color="#8a7a5c", width=1))
        f.update_yaxes(title_text="Long-run coefficient")
        f.update_layout(bargap=.35)
        R.fig(pl.finish(f, 340, unified=False), f"Long-run effect of each regime of {v}, {x['cl']}% intervals", "From the largest changes to the smallest.")
        W = {r["part"]: r for r in K.regimes(M)}
        d = pd.DataFrame([{"Regime": a["part"], "Changes": rng(W[a["part"]]), "Long run": cell(a["b"]) + star(a["p"]), "Std. error": cell(a["se"]), "Share of the largest effect, %": f"{100 * a['rel']:.0f}", "Short run, sum": cell(a["sr"]), "Std. error ": cell(a["srse"]), "First period": cell(a["imp"]), "Std. error  ": cell(a["impse"])} for a in q])
        R.table(d, f"Effects of the regimes of {v}", "***, **, *: significant at 1, 5 and 10%.", numbers=pd.DataFrame(q))
        T = [g for g in G if g["var"] == v and g["null"] != "ratio"]
        R.table(pd.DataFrame([{"Null hypothesis": g["null"], "F": cell(g["F"], 3) + star(g["p"]), "χ²": cell(g["chi2"], 3), "Degrees of freedom": f"{g['df']}, {M.res.df}", "p-value": pval(g["p"]), "At 5%": "Rejected" if g["p"] < .05 else "Not rejected"} for g in T]), f"Joint tests on the regimes of {v}", RJ, numbers=pd.DataFrame(T))
        g = next(g for g in G if g["var"] == v and g["null"] == "ratio")
        bb = [a["b"] for a in q]
        R.table(pd.DataFrame([{"Regimes": f"{g['hi']} / {g['lo']}", "Ratio of the effects": g["ratio"], "Asymmetry": MT.strength(g["ratio"])}] + [{"Regimes": f"{q[i]['part']} / {q[i + 1]['part']}", "Ratio of the effects": abs(bb[i] / bb[i + 1]) if bb[i + 1] else np.nan, "Asymmetry": "" if not bb[i + 1] else "first larger" if abs(bb[i] / bb[i + 1]) > 1.05 else "second larger" if abs(bb[i] / bb[i + 1]) < .95 else "about equal"} for i in range(k - 1)]), f"How strong is the asymmetry of {v}?", "First line: largest effect over the smallest, strong above 2, moderate above 1.5, mild above 1.1. Then neighbouring regimes.")
        N, Df, P, H = MT.pairwise(M, M.src[J[0]])
        R.fig(pl.heat(H, N, N, "p-value", 0, .2, fmt=".3f", height=160 + 34 * k), f"Long-run differences between regimes of {v}: p-values", "Holm (1979) correction for all pairs. The table of the differences is in the tab “Asymmetry”.", data=pd.DataFrame(Df, columns=[f"difference with {n}" for n in N]).assign(**{"Regime": N}, **{f"p with {n}": P[:, i] for i, n in enumerate(N)}))
        if all(M.ldw[j] for j in J):
            N, Df, P, H = MT.pairwise(M, M.src[J[0]], "short")
            R.fig(pl.heat(H, N, N, "p-value", 0, .2, fmt=".3f", height=160 + 34 * k), f"Short-run differences between regimes of {v}: p-values", "Sums of the short-run coefficients, Holm (1979) correction.", data=pd.DataFrame(Df, columns=N).assign(Regime=N))


# ================================================================ thresholds
def tab_thr(R, z, p):
    failed(R, z, "num", "thr")
    q = z["nk"]
    if "num" in q:
        rows = [(v, r) for v, N, _ in q["num"] for r in N]
        if rows:
            R.table(pd.DataFrame([{"Variable": v, "Null": f"{r['l']} threshold{'s' * (r['l'] != 1)}", "Alternative": f"{r['l'] + 1} threshold{'s' * (r['l'] > 0)}", "Largest F": cell(r["F"], 3) + star(r["p"]), "10%": cell(r["cv"][0], 3), "5%": cell(r["cv"][1], 3), "1%": cell(r["cv"][2], 3), "Bootstrap p": pval(r["p"])} for v, r in rows]), "How many thresholds?", "Tests of l against l + 1 thresholds. The samples come from the model with l thresholds, and the search is repeated in each. Read down until the first test that does not reject. " + RJ)
            R.fig(draws_fig([(f"{v}: {r['l']} against {r['l'] + 1}", r["draws"], r["F"], r["cv"][1]) for v, r in rows[:6]]), "Bootstrap distributions of the tests")
        for v, _, C in q["num"]:
            if C:
                R.table(pd.DataFrame([{"Partition": c["name"], "Regimes": c["bands"], "Coefficients": c["k"], "R², adjusted": c["ar2"], "AIC": c["AIC"], "BIC": c["BIC"], "HQ": c["HQ"], "p: equal long run": pval(c["p"]) if np.isfinite(c["p"]) else "", "Joint F": c["F"], "t": c["t"], "Adjustment speed": c["phi"]} for c in C]), f"Partitions of {v} side by side", "Same lags and same periods. Smaller criteria are better.")
                i = [int(np.argmin([c[k] for c in C])) for k in ("AIC", "BIC", "HQ")]
                st.caption(f"Best partition of {v}: " + ", ".join(f"{k} {C[j]['name'].lower() if C[j]['name'][:2] != 'Th' else C[j]['name']}" for k, j in zip(("AIC", "BIC", "HQ"), i)) + ".")
                b = {k: min(c[k] for c in C) for k in ("AIC", "BIC", "HQ")}
                R.fig(pl.bars([c["name"] for c in C], [[c[k] - b[k] for c in C] for k in b], "Distance from the best", names=list(b), height=350), f"Criteria of the partitions of {v}")
    if "thr" in q:
        T = q["thr"]
        R.table(pd.DataFrame([{"Variable": t["var"], "Threshold": t["est"], "95% confidence set": f"[{t['ci'][0]:.4g}, {t['ci'][1]:.4g}]" + (" with gaps" if t["holes"] else ""), "Changes above, %": 100 * t["above"], "LR at zero": t["zero"], "LR at the mean change": t["mean"], "Mean change": t["mu"]} for t in T]), "Best single threshold", f"Least squares on the whole equation. A value belongs to the set when its likelihood ratio is under {T[0]['crit']:.2f} (Hansen 2000). Zero in the set: rises and falls are as good a split as any other.")
        R.table(pd.DataFrame([{"Variable": t["var"], "Largest F": cell(t["sup"], 3) + star(t["p"]), "10%": cell(t["cv"][0], 3), "5%": cell(t["cv"][1], 3), "1%": cell(t["cv"][2], 3), "Bootstrap p": pval(t["p"])} for t in T]), "A split at an unknown threshold against no split", RJ)
        for t in T:
            f = pl.lines(t["g"], [t["LR"]], ["Likelihood ratio"], "Likelihood ratio", f"Threshold of the change of {t['var']}", height=340)
            f.add_hline(y=t["crit"], line=dict(color=pl.main()[2], width=1.5, dash="dash"))
            f.add_vline(x=0, line=dict(color="#8a7a5c", width=1.3, dash="dot"))
            f.add_vline(x=t["est"], line=dict(color=pl.INK, width=1.5))
            R.fig(f, f"Likelihood ratio of every threshold of {t['var']}", "Under the dashed line: the 95% confidence set. Solid: estimate. Dotted: zero.")


# ================================================================ restrictions
def tab_comb(R, z, p):
    failed(R, z, "comb")
    P = z.get("path")
    if P is not None:
        if P:
            R.table(pd.DataFrame([{"Step": i + 1, "Term left out": a, "p-value": pval(b), "AIC before": c["AIC"], "BIC before": c["BIC"]} for i, (a, b, c) in enumerate(P)]), "Short-run terms left out", f"One at a time, the weakest first, until all are significant at {100 * z['x']['dal']:g}%.")
        else:
            st.caption("Every short-run term is significant, so none was left out.")
    C = (z.get("nk") or {}).get("comb")
    if not C:
        return
    k = [m.ls.ic() for _, m in C]
    g0 = C[0][1].ls
    q, w = [], []
    for (n, m), i in zip(C, k):
        nr = g0.k - m.res.k
        F = (m.ls.ssr - g0.ssr) / max(nr, 1) / (g0.ssr / g0.df)
        from scipy import stats
        q.append({"Model": n, "Restrictions": nr, "F against the first": cell(F, 3) + star(stats.f.sf(F, nr, g0.df)) if nr else "", "p-value": pval(stats.f.sf(F, nr, g0.df)) if nr else "", "R², adjusted": m.ls.ar2, "AIC": i["AIC"], "BIC": i["BIC"], "Joint F": m.tests()["F"], "t": m.tests()["t"], "Adjustment speed": m.ls.b[0]})
        w.append({"Model": n, **{r["name"]: cell(r["b"]) + star(r["p"]) for r in m.longrun()[:m.m]}})
    R.table(pd.DataFrame(q), "With and without symmetry", "The same lags and periods. An F test that rejects speaks against the restriction. " + RJ)
    if len(w[0]) < 12:
        R.table(pd.DataFrame(w), "Long-run coefficients with and without symmetry", "***, **, *: significant at 1, 5 and 10%.")
    b = {a: min(i[a] for i in k) for a in ("AIC", "BIC", "HQ")}
    R.fig(pl.bars([n for n, _ in C], [[i[a] - b[a] for i in k] for a in b], "Distance from the best", names=list(b), height=370), "Criteria of the restricted models")


# ================================================================ drift
def tab_prot(R, z, p):
    failed(R, z, "prot")
    q = (z.get("nk") or {}).get("prot")
    if not q:
        return
    B, C = q["branch"], q["cases"]
    for v in dict.fromkeys(c["var"] for c in C):
        c = {a["case"]: a["pb"] < .05 for a in C if a["var"] == v}
        if len(c) == 2:
            t = "the asymmetry disappears once the model has a trend. It was the drift of the series." if c[3] and not c[5] else "the asymmetry survives the trend and the bootstrap." if c[3] else "the asymmetry appears only with a trend." if c[5] else "no long-run asymmetry in either model."
            R.note(f"{v}: {t}", "success" if c[3] and c[5] else "info")
    if B:
        R.table(pd.DataFrame([{"Variable": b["var"], "Correlation of rises and falls": b["corr"], "Variance inflation": b["vif"], "Engle-Granger t between them": b["eg"], "ADF t of the variable": b["adf"], "Sum of the AR coefficients": b["ar"], "95% interval": f"[{b['lo']:.3f}, {b['hi']:.3f}]" if np.isfinite(b["lo"]) else ""} for b in B]), "Rises and falls as regressors", "5% values: about -3.34 for the Engle-Granger test and -2.86 for ADF. Interval by the grid bootstrap of Hansen (1999): below one, the variable is stationary, and then its two running sums share one drift.")
        M = z["M"]
        for v, J in M.pairs():
            if len(J) == 2:
                R.fig(pl.lines(R.x, [M.W[:, J[0]], -M.W[:, J[1]]], ["Rises", "Falls, sign changed"], "Running sum", colors=[CAT[2], CAT[1]], height=330), f"The two running sums of {v}", "Lines that move together leave little information to tell them apart.")
    if C:
        R.table(pd.DataFrame([{"Variable": c["var"], "Model": "Without a trend (III)" if c["case"] == 3 else "With a trend (V)", "Estimated asymmetry": c["est"], "Asymmetry from a drift alone": c["bench"], "Ratio": c["ratio"], "Wald": cell(c["W"], 3) + star(c["pb"]), "p-value, χ²": pval(c["p"]), "Bootstrap p": pval(c["pb"])} for c in C]), "Is the asymmetry a drift?", "Golitsis and Szamosi (2026), section 2.6. Newey-West errors; recursive wild bootstrap under symmetry. A ratio close to one and a test that no longer rejects with a trend both point to the drift. " + RJ)


# ================================================================ innovations and projections
def tab_inn(R, z, p):
    failed(R, z, "innov", "lp")
    q, cl = z.get("nk") or {}, z["x"]["cl"]
    from scipy import stats
    zc = stats.norm.ppf(.5 + cl / 200)

    def show(v, E, lo, hi, title, note, two):
        h = np.arange(E.shape[1])
        f = pl.grid(1, 2, ["Responses", "Difference"])
        for i, (n, c) in enumerate((("After a rise", CAT[2]), ("After a fall, sign changed", CAT[1])) if not two else (("Above the level", CAT[2]), ("Below the level", CAT[1]))):
            pl.band(f, h, lo[i], hi[i], pl.rgba(c, .15), n + " band", 1, 1)
            f.add_scatter(x=h, y=E[i], mode="lines", name=n, line=dict(color=c, width=2.4), hovertemplate="%{y:.4g}", row=1, col=1)
        pl.band(f, h, lo[2], hi[2], pl.main()[1], f"{cl}% band", 1, 2, True)
        f.add_scatter(x=h, y=E[2], mode="lines", name="Difference", line=dict(color=pl.main()[0], width=2.4), hovertemplate="%{y:.4g}", row=1, col=2)
        for j in (1, 2):
            f.add_hline(y=0, line=dict(color="#8a7a5c", width=1), row=1, col=j)
        f.update_xaxes(title_text="Periods after the change")
        f.update_yaxes(title_text="Response", col=1)
        R.fig(pl.finish(f, 400, True), title, note, data=pd.DataFrame({"Period": h, **{f"{n} {k}": a[i] for i, n in enumerate(("first", "second", "difference")) for k, a in (("estimate", E), ("lower", lo), ("upper", hi))}}))
        return h
    for v, r in q.get("innov", []):
        E, S = r["est"], r["se"]
        lo, hi = (r["lo"], r["hi"]) if "lo" in r else (E - zc * S, E + zc * S)
        two = r["tau"] is not None
        R.cards({"Variable": v, "Lags": f"{r['p']}, {r['q']}", "Lags of the regressor": str(r["ar"]), "One std. deviation": r["sig"], "Positive / negative": f"{r['npos']} / {r['nneg']}", "Periods": str(r["n"])})
        h = show(v, E, lo, hi, f"Responses to innovations of {v}, {cl}% bands", ("Regressor above and below the level, one-unit change." if two else "Innovations of one standard deviation: the part of the change that the past of the regressor does not explain.") + (" Bands from the wild bootstrap." if "lo" in r else " Newey-West bands."), two)
        k = [t for t in dict.fromkeys((0, 1, 3, 6, 12, 18, 24, 36, 48, len(h) - 1)) if t < len(h)]
        pz = lambda t: 2 * stats.norm.sf(abs(E[2, t] / S[2, t])) if S[2, t] > 0 else np.nan
        R.table(pd.DataFrame([{"Period": t, ("Above the level" if two else "After a rise"): E[0, t], ("Below the level" if two else "After a fall, sign changed"): E[1, t], "Difference": cell(E[2, t]) + star(pz(t)), "Std. error": S[2, t], "p-value": pval(pz(t)), f"{cl}% band": f"[{lo[2, t]:.4g}, {hi[2, t]:.4g}]"} for t in k]), f"Responses to innovations of {v}", "Newey-West errors by the delta method. " + RJ, numbers=pd.DataFrame({"Period": h, "First": E[0], "Second": E[1], "Difference": E[2], "Std. error": S[2], "Lower": lo[2], "Upper": hi[2]}))
        R.table(pd.DataFrame([{"Null hypothesis": n, "F": cell(w["F"], 3) + star(w["p"]), "Degrees of freedom": f"{w['df']}, {r['reg'].df}", "p-value": pval(w["p"])} for n, w in (("Equal sums of the coefficients", r["sum"]), ("Equal coefficients at every lag", r["all"]))]), f"Symmetry of the innovations of {v}", f"Effect after all lags: {r['pulse'][0]:.4g} and {r['pulse'][1]:.4g}. " + RJ)
        g = r["reg"]
        from .ardl import ST, ctab
        d, n = ctab(g.names, g.b, g.se, g.df)
        with st.expander(f"Regression of the innovations of {v}"):
            R.table(d, f"Regression on signed innovations of {v}", ST + f" Newey-West errors, adjusted R² {g.ar2:.3f}.", numbers=n)
            if r["top"]:
                R.table(pd.DataFrame([{"Lags of y": a, "Lags of the innovations": b, "Criterion": c, "Distance from the best": c - r["top"][0][0]} for c, a, b in r["top"][:10]]), f"Best lags, innovations of {v}")
        from . import diagtabs as dg
        dg.tests(R, g, p.per, max(1, min(4, g.n // 10)))
    for v, r in q.get("lp", []):
        E, S = r["est"], r["se"]
        h = show(v, E, E - zc * S, E + zc * S, f"Local projections on innovations of {v}, {cl}% bands", "One regression for each horizon, Newey-West errors. Innovations of one standard deviation.", False)
        k = [t for t in dict.fromkeys((0, 1, 3, 6, 12, 18, 24, 36, 48, len(h) - 1)) if t < len(h) and np.isfinite(E[2, t])]
        R.table(pd.DataFrame([{"Period": t, "After a rise": E[0, t], "After a fall, sign changed": E[1, t], "Difference": cell(E[2, t]) + star(r["p"][t]), "Std. error": S[2, t], "p-value": pval(r["p"][t])} for t in k]), f"Local projections, {v}", RJ, numbers=pd.DataFrame({"Period": h, "First": E[0], "Second": E[1], "Difference": E[2], "Std. error": S[2], "p-value": r["p"]}))


# ================================================================ moving windows
def tab_roll(R, z, p):
    failed(R, z, "roll")
    if "roll" not in (z.get("nk") or {}):
        return
    (O, w), M = z["nk"]["roll"], z["M"]
    x = p.time(z["t"][[o["end"] for o in O]])
    b, s = np.array([o["b"] for o in O]).T, np.array([o["se"] for o in O]).T
    lim = lambda y: (np.clip(y, *(np.quantile(y, [.03, .97]) + np.array([-1, 1]) * 2 * np.ptp(np.quantile(y, [.1, .9])))))
    R.fig(pl.panels(x, list(b), M.names, "Long run", "", [(lim(a - 1.96 * c), lim(a + 1.96 * c)) for a, c in zip(b, s)]), f"Long-run coefficients in windows of {w} periods, 95% bands", "Dated at the last period of each window. A description of stability, not a formal test.", data=pd.DataFrame({"Period": [p.tlab(z["t"][o["end"]]) for o in O], **{f"{n} {k}": v[j] for j, n in enumerate(M.names) for k, v in (("estimate", b), ("std. error", s))}}))
    f, ph = pl.grid(1, 2, ["Adjustment speed", "p-value of long-run symmetry"]), np.array([o["phi"] for o in O])
    sp = np.array([o["sphi"] for o in O])
    pl.band(f, x, ph - 1.96 * sp, ph + 1.96 * sp, pl.main()[1], "95% band", 1, 1)
    f.add_scatter(x=x, y=ph, mode="lines", line=dict(color=pl.main()[0], width=2.2), name="Adjustment speed", showlegend=False, hovertemplate="%{y:.4g}", row=1, col=1)
    for i, (v, _) in enumerate(M.pairs()):
        f.add_scatter(x=x, y=[o["p"][i] for o in O], mode="lines", line=dict(color=CAT[i], width=2.2), name=v, hovertemplate="%{y:.3f}", row=1, col=2)
    f.add_hline(y=.05, line=dict(color=pl.main()[2], width=1.3, dash="dash"), row=1, col=2)
    f.update_yaxes(range=[-.03, 1.03], row=1, col=2)
    R.fig(pl.finish(f, 380, True), "Adjustment and symmetry over time", "Dashed: 5%.")
    q = [(n, b[j]) for j, n in enumerate(M.names)] + [("Adjustment speed", ph)] + [(f"p, long-run symmetry of {v}", np.array([o["p"][i] for o in O])) for i, (v, _) in enumerate(M.pairs())]
    R.table(pd.DataFrame([{"": n, "Smallest": a.min(), "Median": np.median(a), "Largest": a.max()} for n, a in q]), f"{len(O)} windows of {w} periods")
