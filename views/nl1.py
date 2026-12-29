"""Tests of linearity: threshold, smooth transition, neglected nonlinearity, general dependence."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from engine import lsq, nonlin as E, tsw as S
from engine.base import ModelError
from ui import plots as pl
from ui.colors import CAT
from ui.kit import Opt, header, panel, report, run
from ui.report import cell, pval
from . import surf, sysdiag
from .common import draws_fig, star
from .qhelp import surface
from .regkit import HOW, IC, STARS, data, fixed, one, order, testtab
from .swkit import lintab, rgrid

P_ = "session"
FC = {"thr": CAT[0], "str": CAT[1], "neg": CAT[2], "dep": CAT[3]}
NULL = {"thr": "one regime", "str": "linear, no transition", "neg": "linear mean", "dep": "independent errors"}


def page():
    header("Nonlinearity tests", "troubleshoot", "Before a threshold, smooth transition or other nonlinear model: does the series need it, and which one? Forty tests of four families, with bootstrap p-values, the variable that switches, and pictures of the nonlinearity.",
           "Keenan (1985); Tsay (1986, 1989); Petruccelli and Davies (1986); Luukkonen, Saikkonen and Teräsvirta (1988); Hansen (1996); Teräsvirta, Lin and Granger (1993); Lee, White and Granger (1993); Hamilton (2001); Castle and Hendry (2010); Brock, Dechert, Scheinkman and LeBaron (1996); Goracci, Giannerini, Chan and Tong (2023)",
           "threshkit: thnltest, thtest, thtarma, thsearch, thstrtype; R packages NTS, TSA, nonlinearTseries, tseriesTARMA")
    p = panel()
    o = Opt("nltest", p)
    with st.container(border=True, key="opt_nltest"):
        c = st.columns([1.8, 2, 1.6, 1, 1.2, 1.5])
        y = o.sel(c[0], "y", "Series", p.vars)
        o.sel(c[1], "how", "It enters as", HOW, index=list(HOW).index("auto"), help="These tests need a stationary series. A trend or a unit root is easily taken for nonlinearity.")
        a = o.sel(c[2], "ic", "Lags of the linear model by", {k: IC[k] for k in ("aic", "bic", "hq", "aicc")} | {"typed": "Typed by me"})
        o.int(c[3], "p", "Lags" if a == "typed" else "Largest lag", 2 if a == "typed" else min(6, max(2, len(p.df) // 25)), 0 if a == "typed" else 1, 24)
        o.int(c[4], "d", "Largest delay", 3, 1, 12, help="The switching variable is the series itself, 1 up to this number of periods before.")
        o.num(c[5], "trim", "Smallest share in a regime", .15, .05, .4, step=.01)
        c = st.columns([2.4, 1.6, 1, 1.5, 2])
        rest = [v for v in p.vars if v != y]
        o.multi(c[0], "sw", "Other candidates for the switching variable", rest, [], mx=6, help="Outside series, one period before.")
        o.sel(c[1], "swh", "They enter as", HOW, index=list(HOW).index("auto"))
        o.int(c[2], "B", "Samples", 199, 0, 4999, step=100, help="Bootstrap samples made by the linear model. Zero: only the usual p-values.")
        o.sel(c[3], "bk", "Errors", {"wild": "Wild", "iid": "Resampled"}, help="Wild keeps a variance that changes through time, so that ARCH is not taken for a nonlinear mean. The tests of dependence always use resampled errors.")
        o.tog(c[4], "heavy", "Kernel and random-field tests", True, help="Their time grows with the square of the number of periods; above 1,200 periods they are left out, above 600 they are not repeated in the samples.")
        c = st.columns([1.8, 1, 1.8, 1.1, 2.6])
        t = o.tog(c[0], "ta", "Threshold ARMA test", True, help="Goracci, Giannerini, Chan and Tong (2023): moving-average terms under the null, so that they are not taken for a threshold.")
        o.int(c[1], "q", "MA terms", 1, 1, 2, off=not t)
        w = o.tog(c[2], "roll", "Tests in moving windows", True)
        o.int(c[3], "w", "Window", max(50, len(p.df) // 3), 40, 5000, off=not w)
        o.multi(c[4], "sys", "Test these series together with it", rest, rest[:1], mx=5, help="Multivariate versions: Harvill and Ray (1999), Teräsvirta and Yang (2014).")
        fixed(o, p, [y], dets=("c", "ct"), label="Other regressors of the linear model, dummies, seasons")

    def go_(cb):
        x = o.val
        D, t, N, F, Fn = data(p, x, [x["y"]], mn=40)
        v = D[:, 0]
        ix = [i for i, n in enumerate(Fn) if n != "Constant"]
        Xe = F[:, ix] if ix else None
        L = E.orders(v, max(x["p"], 6 if x["ic"] == "typed" else 1), Xe)
        k = x["p"] if x["ic"] == "typed" else min(L, key=lambda q: q[x["ic"]])["p"]
        if x["ic"] != "typed":
            k = max(k, 1)
        k0 = max(k, x["d"])
        # every candidate uses the same periods: the sample starts after the largest delay
        M = E.Linear(v[k0 - k:], k, None if Xe is None else Xe[k0 - k:])
        tm = t[k0:]
        ext = []
        for s in x["sw"]:
            a, ta = p.get([s])
            u, nm = one(s, a[:, 0], x["swh"])
            q = pd.Series(u, index=np.asarray(ta)[len(ta) - len(u):]).reindex(tm - 1).to_numpy(float)
            if not np.isfinite(q).all():
                raise ModelError(f"{s} is not complete over the periods of the test. Remove it from the candidates.")
            ext.append((f"{nm}, 1 period before", q))
        full = v
        cl = lambda d, y=None, q=None: [(f"{j} period{'s' if j > 1 else ''} before", (np.r_[full[:k0 - k], M.y if y is None else y])[k0 - j:len(full) - j]) for j in range(1, d + 1)]
        M.cands = cl
        cb(.03)
        Z = E.battery(M, x["d"], x["trim"], x["B"], x["bk"], x["heavy"], ext, cb=lambda a: cb(.03 + .55 * a))
        z = dict(D=D, t=t, N=N, F=F, Fn=Fn, M=M, L=L, k=k, tm=tm, Z=Z, v=v, x=dict(case=3))
        j = next(r["best"] for r in Z["rows"] if r["key"] == "lst3")
        z["seq"] = [(a, E.sequences(M.Y, M.X, q)) for a, q in zip(Z["C"], Z["Cv"])]
        z["ta"] = E.tarma(v, max(k, 1), x["q"], 1, .25, x["B"] or 99, x["bk"] == "wild") if x["ta"] else None
        cb(.7)
        K = min(12, len(v) // 8)
        z["rev"] = E.reversible(v, K)
        z["sur"] = E.surrogate(v, 99 if len(v) > 500 else 199)
        z["bis"] = E.bispectrum(v)
        z["mi"] = E.mutual(v, K)
        try:
            z["lya"] = [(m, E.lyapunov((v - v.mean()) / v.std(), m)) for m in (2, 3, 4, 5)] if len(v) <= 3000 else None
        except (ValueError, np.linalg.LinAlgError):
            z["lya"] = None
        cb(.8)
        z["roll"] = None
        if x["roll"]:
            if x["w"] > len(v) - 5:
                raise ModelError(f"The moving window is as long as the sample ({len(v)} periods). Use a shorter one.")
            st_ = max(1, (len(v) - x["w"]) // 60)
            z["roll"] = E.rolling(E.Linear(v, k, Xe), x["w"], min(x["d"], 2), st_, x["trim"], cb=lambda a: cb(.8 + .15 * a))
        z["mv"] = None
        if x["sys"]:
            Y, ty, NN, G, Gn = data(p, x, [x["y"], *x["sys"]], mn=40)
            q = max(k, 1)
            q = min(q, max(1, (len(Y) // 6 - G.shape[1]) // Y.shape[1]))
            s = S.Switch(Y, G, q, None, np.eye(1, Y.shape[1]))
            T = E.multivariate(s.Y, s.W, s.W[:, s.d:])
            ts = []
            for i, n in enumerate(NN):
                u = S.Switch(Y, G, q, None, np.eye(Y.shape[1])[[i]])
                ts.append((n, S.tsay(u), S.linearity(u.Y, u.W, u.q, 3 if u.n > 4 * u.K + 2 * u.k + 10 else 1)[0][1]))
            z["mv"] = dict(T=T, ts=ts, N=NN, q=q)
        return z
    r = run(o, go_, "Run the tests")
    if not r:
        return
    z, x = r["out"], r["val"]
    M, Z = z["M"], z["Z"]
    R = report(o, r, "Nonlinearity tests")
    rows = Z["rows"]
    best = lambda q: q["pall"] if q.get("pall") is not None and np.isfinite(q.get("pall")) else q["pb"] if np.isfinite(q["pb"]) else q["p"]
    fam = {f: [q for q in rows if q["fam"] == f and np.isfinite(best(q))] for f in E.FAM}
    hit = {f: sum(best(q) < .05 for q in v) for f, v in fam.items()}
    R.cards({"Periods": str(M.n), "Lags of the linear model": str(z["k"]), **{E.FAM[f] + ": rejections": f"{hit[f]} of {len(fam[f])}" for f in E.FAM}})
    verdict(R, fam, hit)
    T = ["All the tests", "Threshold", "Smooth transition", "Neglected nonlinearity", "Dependence of the errors", "Time reversal and surrogates", "Pictures of the nonlinearity", "Through time", "Several series", "The linear model", "Order of integration"]
    W = dict(zip(T, st.tabs(T)))
    with W[T[0]]:
        tab_all(R, rows, best, bool(x["B"]), z)
    with W[T[1]]:
        tab_thr(o, R, z, p)
    with W[T[2]]:
        tab_str(o, R, z, p)
    with W[T[3]]:
        tab_neg(R, fam, rows, z)
    with W[T[4]]:
        tab_dep(o, R, z, rows)
    with W[T[5]]:
        tab_rev(R, z)
    with W[T[6]]:
        tab_look(o, R, z, p)
    with W[T[7]]:
        tab_roll(R, z, p, x)
    with W[T[8]]:
        tab_mv(R, z)
    with W[T[9]]:
        tab_lin(R, z, p)
    with W[T[10]]:
        order(R, z, p, z["N"], z["D"], z["t"])


def verdict(R, fam, hit):
    s = {f: hit[f] / max(len(fam[f]), 1) for f in fam}
    if s["thr"] < .34 and s["str"] < .34 and s["neg"] < .34:
        t = "The mean looks linear."
        t += " The errors are not independent, though: their variance or their higher moments move. A GARCH model is the natural next step." if s["dep"] >= .4 else " No family of tests rejects often: a linear model is enough."
        R.note(t, "success")
        return
    m = []
    if s["thr"] >= .5:
        m.append("a threshold model (page “Threshold regression”)")
    if s["str"] >= .5:
        m.append("a smooth transition (page “Smooth transition”)")
    if not m:
        m.append("a flexible nonlinear mean" if s["neg"] >= .34 else "a nonlinear model, with care")
    R.note("The linear model misses something in the mean. The tests point to " + " or ".join(m) + "." + (" The errors also show dependence in their variance; keep the wild bootstrap." if s["dep"] >= .4 else ""), "warning")


def tab_all(R, rows, best, boot, z):
    A, B = [], []
    for q in rows:
        c = z["Z"]["C"][q["best"]] if "best" in q else ""
        d = "" if not np.isfinite(q["d1"]) or not q["d1"] or q["key"] in ("sup", "ave", "exp") else f"{q['d1']:.4g}" + (f", {q['d2']:.0f}" if np.isfinite(q["d2"]) and q["d2"] else "")
        w = {"Family": E.FAM[q["fam"]], "Test": q["name"], "Statistic": cell(q["stat"], 3) + star(best(q)), "Degrees of freedom": d, "Usual p": pval(q["p"]) if np.isfinite(q["p"]) else ""}
        if boot:
            w |= {"Bootstrap p": pval(q["pb"]), "p, search repeated": pval(q["pall"]) if "pall" in q else ""}
        A.append(w | {"Best switching variable": c, "Null at 5%": ("Rejected" if best(q) < .05 else "Not rejected") if np.isfinite(best(q)) else ""})
        B.append({"Family": E.FAM[q["fam"]], "Test": q["name"], "Statistic": q["stat"], "Usual p": q["p"], "Bootstrap p": q["pb"], "p, search repeated": q.get("pall", np.nan)})
    R.table(pd.DataFrame(A), "Tests of linearity", STARS + " Null hypotheses: " + "; ".join(f"{E.FAM[f].lower()}: {v}" for f, v in NULL.items()) + "." + (" Stars from the bootstrap p-value; for the first two families from the one that repeats the search of the switching variable in every sample." if boot else " Usual p-values; the likelihood ratio tests of a threshold need samples."), numbers=pd.DataFrame(B))
    f = go.Figure()
    for a in E.FAM:
        q = [r for r in rows if r["fam"] == a and np.isfinite(best(r))]
        f.add_bar(y=[r["name"] for r in q], x=[-np.log10(max(best(r), 1e-6)) for r in q], orientation="h", marker_color=FC[a], name=E.FAM[a], customdata=[best(r) for r in q], hovertemplate="p-value %{customdata:.4f}")
    f.add_vline(x=-np.log10(.05), line=dict(color="#8a7a5c", dash="dash", width=1.6))
    f.update_yaxes(autorange="reversed", automargin=True)
    f.update_xaxes(title_text="−log10 of the p-value")
    R.fig(pl.finish(f, 130 + 23 * len(rows), True, False), "Strength of the evidence against linearity", "Dashed: 5%. Bars beyond the line reject.")


def tab_thr(o, R, z, p):
    Z, M = z["Z"], z["M"]
    G = {q["key"]: q for q in Z["rows"] if q["fam"] == "thr"}
    C = Z["C"]
    A = [{"Switching variable": c, **{k: v for a, q in G.items() for k, v in ((E.DEL[a][0], cell(q["all"][i, 0], 3) + star(q["pball"][i] if np.isfinite(q["pball"][i]) else q["all"][i, 3])), ("p" + " " * (1 + list(G).index(a)), pval(q["pball"][i] if np.isfinite(q["pball"][i]) else q["all"][i, 3]) if np.isfinite(q["pball"][i]) or np.isfinite(q["all"][i, 3]) else ""))}, "Threshold": Z["ex"][i]["th"]} for i, c in enumerate(C)]
    R.table(pd.DataFrame(A), "Threshold tests for every switching variable", STARS + " Likelihood ratios: Hansen (1996), over all the thresholds. Tsay (1989) and the CUSUM of Petruccelli and Davies (1986): the periods are ordered by the switching variable and the model is estimated recursively." + (" Bootstrap p-values." if len(G["sup"]["draws"]) else ""))
    if len(C) > 1:
        P = np.array([[q["pball"][i] if np.isfinite(q["pball"][i]) else q["all"][i, 3] for i in range(len(C))] for q in G.values()])
        ok = np.isfinite(P).any(1)
        R.fig(pl.heat(-np.log10(np.clip(P[ok], 1e-6, 1)), C, [E.DEL[a][0] for a, b in zip(G, ok) if b], "−log10 p", 0, 3, fmt=".2f"), "Evidence by switching variable", "Above 1.3: rejection at 5%. The strongest column is the best choice of the variable and of the delay.")
    i = st.selectbox("Switching variable of the figures", list(range(len(C))), G["tsay89"]["best"], format_func=lambda i: C[i], key=o.k("sv"), persist_state=P_)
    e = Z["ex"][i]
    f = pl.lines(e["x"], [e["L"]], ["Likelihood ratio"], "Likelihood ratio", "Threshold")
    f.add_vline(x=e["th"], line=dict(color=pl.main()[2], dash="dash", width=1.8))
    R.fig(f, "Likelihood ratio for every threshold", f"Largest at {cell(e['th'], 4)}. One clear peak speaks for a threshold; a flat hill for a gradual change.")
    if e["arr"] is not None:
        u, X, q = e["arr"]
        s = E.cusum(u)[2]
        f = pl.lines(q, [s], ["CUSUM"], "Centred cumulated errors", C[i], zero=True)
        for b in (1.358, -1.358):
            f.add_hline(y=b, line=dict(color="#8a7a5c", dash="dash", width=1.4))
        R.fig(f, "CUSUM of the arranged errors", "Dashed: 5% limits. The path turns where the recursion meets another regime.")
        n = ["Constant"] + [f"Lag {j}" for j in range(1, z["k"] + 1)] + z["Fn"][1:]
        b, t = recursive(M.Y, M.X, z["Z"]["Cv"][i])
        w = b[2]
        it = [(n[j], w, [(b[0][:, j], b[0][:, j] - 2 * b[1][:, j], b[0][:, j] + 2 * b[1][:, j])]) for j in range(min(len(n), 6))]
        R.fig(rgrid(it, ["Estimate"], "Switching variable up to", "Coefficient"), "Coefficients as periods with higher values enter", "Tsay (1989): the periods are added from the lowest to the highest value of the switching variable. A path that starts to move marks a threshold. Band: two standard errors.")
    d = [(E.DEL[a][0], q["draws"], q["ref"], float(np.nanquantile(q["draws"], .95))) for a, q in G.items() if len(q["draws"])]
    if d:
        R.fig(draws_fig(d), "Bootstrap distributions, best switching variable of each test")
    T = z["ta"]
    if T:
        rows = [{"Alternative": r["name"], "Statistic": cell(r["stat"], 3) + star(r["pb"]), "At the threshold": r["th"], "Bootstrap p": pval(r["pb"]), **({"10%": r["cv"][0], "5%": r["cv"][1], "1%": r["cv"][2]} if r["cv"] else {})} for r in T["rows"]]
        q = len(T["b"]) - 1 - max(z["k"], 1)
        R.table(pd.DataFrame(rows), f"ARMA({max(z['k'], 1)}, {q}) against a threshold ARMA", STARS + " Goracci, Giannerini, Chan and Tong (2023), delay of one period, thresholds between the quartiles. The bootstrap estimates the ARMA and searches the threshold again in every sample (Giannerini, Goracci and Rahbek 2024); the values on the right are asymptotic.")
        R.fig(pl.lines(T["grid"], T["path"], [r["name"] for r in T["rows"]], "Lagrange multiplier statistic", "Threshold"), "Threshold ARMA statistic for every threshold")
        R.fig(draws_fig([(r["name"], r["draws"], r["ref"], float(np.quantile(r["draws"], .95))) for r in T["rows"] if len(r["draws"])]), "Bootstrap distributions, threshold ARMA")


def recursive(Y, X, q):
    """Least squares on the periods with the lowest values of q, one more at a time."""
    o = np.argsort(q, kind="mergesort")
    n, k = X.shape
    m = max(n // 10 + k, k + 3)
    B, V, x = [], [], []
    for t in range(m, n + 1, max(1, n // 150)):
        A = X[o[:t]]
        G = np.linalg.pinv(A.T @ A)
        b = G @ A.T @ Y[o[:t]]
        e = Y[o[:t]] - A @ b
        B.append(b)
        V.append(np.sqrt(np.maximum(np.diag(G) * (e @ e) / max(t - k, 1), 0)))
        x.append(q[o[t - 1]])
    return (np.array(B), np.array(V), np.array(x)), None


def tab_str(o, R, z, p):
    Z = z["Z"]
    G = {q["key"]: q for q in Z["rows"] if q["fam"] == "str"}
    A = []
    for i, (c, (s, ej, a, b)) in enumerate(z["seq"]):
        w = {"Switching variable": c}
        for k, q in G.items():
            pp = q["pball"][i] if np.isfinite(q["pball"][i]) else q["all"][i, 3]
            w[E.DEL[k][0]] = cell(q["all"][i, 0], 3) + star(pp)
            w["p" + " " * (1 + list(G).index(k))] = pval(pp) if np.isfinite(pp) else ""
        w["Shape, Teräsvirta"], w["Shape, Escribano-Jordá"] = a, b or ""
        A.append(w)
    R.table(pd.DataFrame(A), "Linearity against a smooth transition", STARS + " Luukkonen, Saikkonen and Teräsvirta (1988): powers of the switching variable times the regressors. The first order has power against a logistic, the third and fourth against every shape.")
    i = st.selectbox("Switching variable of the sequence", list(range(len(Z["C"]))), G["lst3"]["best"], format_func=lambda i: Z["C"][i], key=o.k("sq"), persist_state=P_)
    s, ej, a, b = z["seq"][i][1]
    testtab(R, [(n, v[0], v[3], "") for n, v in s + ej], "Logistic or exponential?", f"{STARS} Teräsvirta (1994): exponential when H03 rejects most strongly, here {a}." + (f" Escribano and Jordá (1999): exponential when the even powers reject more strongly, here {b}." if b else ""))
    R.fig(pl.bars([n for n, _ in s + ej], [[-np.log10(max(v[3], 1e-10)) for _, v in s + ej]], "−log10 of the p-value", ""), "Which powers matter", "Above 1.3: rejection at 5%.")
    d = [(E.DEL[a][0], q["draws"], q["ref"], float(np.nanquantile(q["draws"], .95))) for a, q in G.items() if len(q["draws"]) and np.isfinite(q["draws"]).any()]
    if d:
        R.fig(draws_fig(d), "Bootstrap distributions, best switching variable of each test")


def tab_neg(R, fam, rows, z):
    G = [q for q in rows if q["fam"] == "neg"]
    n = pd.DataFrame([{"Test": q["name"], "What it adds": q["src"], "Statistic": q["stat"], "Law": f"F({q['d1']:.0f}, {q['d2']:.0f})" if np.isfinite(q["d2"]) else "N(0, 1)" if q["key"] == "kernel" else f"χ²({q['d1']:.0f})", "Usual p": q["p"], "Bootstrap p": q["pb"]} for q in G])
    d = n.astype(object)
    d["Statistic"] = [cell(q["stat"], 3) + star(q["pb"] if np.isfinite(q["pb"]) else q["p"]) for q in G]
    for c in ("Usual p", "Bootstrap p"):
        d[c] = [pval(v) if np.isfinite(v) else "" for v in n[c]]
    R.table(d, "Neglected nonlinearity", STARS + " They ask whether any function of the regressors is left in the errors of the linear model, without naming a model. Keenan's test and RESET with the square of the fit are the same number. The kernel test rejects too seldom with its normal law; prefer the bootstrap.", numbers=n)
    if any(np.isfinite(q["pb"]) for q in G):
        R.fig(pl.bars([q["name"] for q in G], [[q["p"] for q in G], [q["pb"] for q in G]], "p-value", "", names=["Usual", "Bootstrap"]), "Usual and bootstrap p-values", "A large gap means that a changing variance or a short sample misleads the usual law.")
        d = [(q["name"], q["draws"][np.isfinite(q["draws"])], q["ref"], float(np.nanquantile(q["draws"], .95))) for q in G if len(q["draws"]) and np.isfinite(q["draws"]).any()]
        R.fig(draws_fig(d), "Bootstrap distributions, neglected nonlinearity")
    M = z["M"]
    f = M.Y - M.e
    g, s, se, b = E.smoother(f, M.e)
    h = go.Figure()
    h.add_scatter(x=f, y=M.e, mode="markers", marker=dict(size=6, color=CAT[1], opacity=.5), name="Errors", hovertemplate="%{x:.4g}, %{y:.4g}")
    pl.band(h, g, s - 1.96 * se, s + 1.96 * se, pl.main()[1], "95% band", show=True)
    h.add_scatter(x=g, y=s, mode="lines", line=dict(color=pl.main()[0], width=2.8), name="Local mean")
    h.add_hline(y=0, line=dict(color="#8a7a5c", width=1))
    h.update_xaxes(title_text="Fitted value of the linear model")
    h.update_yaxes(title_text="Error")
    R.fig(pl.finish(h, 380, True, False), "What the linear model leaves in its errors", "The local mean stays at zero when the linear form is right.")


def tab_dep(o, R, z, rows):
    Z, M = z["Z"], z["M"]
    G = [q for q in rows if q["fam"] == "dep"]
    testtab(R, [(q["name"], q["stat"], q["pb"] if np.isfinite(q["pb"]) else q["p"], q["src"]) for q in G], "Is anything left in the errors of the linear model?", STARS + " These tests also react to a changing variance: a rejection here without a rejection in the mean points to GARCH, not to a threshold.")
    B, P = Z["bds"], Z["pbds"]
    ep = (.5, 1., 1.5)
    from scipy.stats import norm
    P = P if np.isfinite(P).all() else 2 * norm.sf(np.abs(B))
    R.table(pd.DataFrame([{"Distance, standard deviations": ep[i], **{f"Dimension {m + 2}": cell(B[i, m], 3) + star(P[i, m]) + f" ({pval(P[i, m])})" for m in range(B.shape[1])}} for i in range(3)]), "BDS test", STARS + " Brock, Dechert, Scheinkman and LeBaron (1996). p-values in brackets, from the samples when they were made: the normal law is poor below 500 periods.")
    R.fig(pl.heat(B, [str(m + 2) for m in range(B.shape[1])], [f"{e:g}" for e in ep], "BDS", mid=0, xtitle="Dimension", ytitle="Distance"), "BDS statistics", "Beyond 1.96 in absolute value: rejection at 5% by the normal law.")
    e = (M.e - M.e.mean()) / M.e.std()
    K = min(24, M.n // 5)
    f = pl.grid(1, 3, ["Errors", "Squared errors", "Absolute errors"])
    for j, u in enumerate((e, e ** 2, np.abs(e))):
        f.add_bar(x=list(range(1, K + 1)), y=E._acf(u, K), marker_color=CAT[j], showlegend=False, hovertemplate="lag %{x}: %{y:.3f}", row=1, col=j + 1)
        for s in (1, -1):
            f.add_hline(y=s * 1.96 / np.sqrt(M.n), line=dict(color="#8a7a5c", dash="dash", width=1.2), row=1, col=j + 1)
    f.update_xaxes(title_text="Lag")
    R.fig(pl.finish(f, 330, False, False), "Autocorrelations of the errors, their squares and their size", "Dashed: 95% limits. Flat errors with correlated squares: nonlinear in the variance.")
    H = Z["bic"]
    L = len(H)
    A = np.where(np.triu(np.ones((L, L)), 1) > 0, H, np.nan)
    R.fig(pl.heat(A[:-1, 1:], [str(s) for s in range(2, L + 1)], [str(r) for r in range(1, L)], "z", -4, 4, text=L < 13, fmt=".1f", xtitle="Lag s", ytitle="Lag r"), "Third-order correlations (Hinich 1996)", "Mean of e(t) e(t−r) e(t−s), as a standard normal value. Beyond 2: a link that no linear model can give.")
    d = [(q["name"], q["draws"], q["ref"], float(np.nanquantile(q["draws"], .95))) for q in G if len(q["draws"])]
    if d:
        R.fig(draws_fig(d), "Bootstrap distributions, dependence of the errors")


def tab_rev(R, z):
    v = z["rev"]
    k = np.arange(1, len(v["stat"]) + 1)
    testtab(R, [(n, v["joint"][i], v["pj"][i], "the same seen forwards and backwards") for i, n in enumerate(("Ramsey-Rothman, all the lags", "Chen-Chou-Kuan, all the lags"))], "Does the series look the same when time runs backwards?", STARS + " Ramsey and Rothman (1996), Chen, Chou and Kuan (2000). Every linear Gaussian series is reversible; slow rises and sharp falls are not. p-values from series with the same values and the same spectrum.")
    it = [(n, k, [(v["stat"][:, i], v["lo"][:, i], v["hi"][:, i])]) for i, n in enumerate(("Ramsey-Rothman", "Chen-Chou-Kuan"))]
    f = pl.grid(1, 2, [i[0] for i in it])
    for j, (n, x, L) in enumerate(it):
        pl.band(f, x, L[0][1], L[0][2], pl.main()[1], "95% of the reversible series", 1, j + 1, j == 0)
        f.add_scatter(x=x, y=L[0][0], mode="lines+markers", line=dict(color=pl.main()[0], width=2.4), name="Observed", showlegend=j == 0, hovertemplate="%{y:.4g}", row=1, col=j + 1)
        f.add_hline(y=0, line=dict(color="#8a7a5c", width=1), row=1, col=j + 1)
    f.update_xaxes(title_text="Lag")
    R.fig(pl.finish(f, 380, True), "Asymmetry in time, by lag", data=pd.DataFrame({"Lag": k, **{f"{n}{s}": w[:, i] for i, n in enumerate(("Ramsey-Rothman", "Chen-Chou-Kuan")) for s, w in (("", v["stat"]), (", lower", v["lo"]), (", upper", v["hi"]), (", p", v["p"]))}}))
    T, s = z["sur"]
    testtab(R, [(a, b, c, "a linear Gaussian series, seen through any monotone curve") for a, b, c, _ in T], "Surrogate data", f"{STARS} Theiler and others (1992), Schreiber and Schmitz (1996): {len(T[0][3])} artificial series keep the values and the spectrum and lose everything nonlinear.")
    f = pl.grid(1, len(T), [a if len(a) < 34 else a[:31] + "…" for a, *_ in T])
    for j, (a, b, c, d) in enumerate(T):
        f.add_histogram(x=d, marker_color=pl.main()[0], opacity=.6, showlegend=False, nbinsx=24, row=1, col=j + 1)
        f.add_vline(x=b, line=dict(color=pl.INK, width=2.4), row=1, col=j + 1)
    R.fig(pl.finish(f, 330, False, False), "The series among its surrogates", "Black line: the series. Bars: the surrogates.", data=pd.DataFrame({a: d for a, _, _, d in T}))
    q = (z["v"] - z["v"].mean()) / z["v"].std()
    R.fig(pl.panels(np.arange(len(q)), [q, s], ["The series, standardised", "One surrogate"], nc=1, h=170), "The series and one linear copy of it", "Same values, same spectrum. What the eye sees above and not below is nonlinear.")
    b = z["bis"]
    if b:
        testtab(R, [("A Gaussian process", b["gauss"][0], b["gauss"][2], "the bispectrum is zero"), ("A linear process", b["lin"][0], b["lin"][1], "the bispectrum is flat")], "Hinich's tests in the frequency domain", f"{STARS} Hinich (1982), squares of {b['M']} frequencies, {b['P']} of them. The second test has little power in short samples, so a value that does not reject says little.")
        V = b["V"]
        R.fig(surface(np.nan_to_num(V), b["f"], b["f"], "2 |B|²", "Second frequency", "First frequency", surf.shades()), "Bispectrum: surface", "Peaks: two cycles that act together on a third one. Values around 2 are usual without such links. Drag to turn the surface.")
        R.fig(pl.heat(V, [round(a, 3) for a in b["f"]], [round(a, 3) for a in b["f"]], "2 |B|²", text=len(b["f"]) < 12, fmt=".1f", xtitle="Second frequency", ytitle="First frequency"), "Bispectrum: heat map")


def tab_look(o, R, z, p):
    v, N = z["v"], z["N"][0]
    K = min(6, max(z["k"], 3))
    f = pl.grid(int(np.ceil(K / 3)), min(3, K), [f"Lag {j}" for j in range(1, K + 1)])
    for j in range(1, K + 1):
        a, b = v[:-j], v[j:]
        ro, co = (j - 1) // 3 + 1, (j - 1) % 3 + 1
        g, s, e, c = E.smoother(a, b)
        f.add_scatter(x=a, y=b, mode="markers", marker=dict(size=4, color=CAT[1], opacity=.45), name="Periods", showlegend=j == 1, hoverinfo="skip", row=ro, col=co)
        pl.band(f, g, s - 1.96 * e, s + 1.96 * e, pl.main()[1], "95% band", ro, co, j == 1)
        f.add_scatter(x=g, y=s, mode="lines", line=dict(color=pl.main()[0], width=2.6), name="Local mean", showlegend=j == 1, hovertemplate="%{y:.4g}", row=ro, col=co)
        f.add_scatter(x=g, y=np.polyval(c, g), mode="lines", line=dict(color=pl.main()[2], width=1.8, dash="dash"), name="Straight line", showlegend=j == 1, hoverinfo="skip", row=ro, col=co)
    f.update_yaxes(title_text=N, col=1)
    R.fig(pl.finish(f, 100 + 290 * int(np.ceil(K / 3)), True, False), "The series against its own past", "Local linear means. A curve that bends or breaks away from the dashed line shows the kind of nonlinearity: two slopes for a threshold, an S or a U for a smooth transition.")
    M, g, lim = z["mi"]
    k = list(range(1, len(M) + 1))
    f = go.Figure()
    f.add_bar(x=k, y=M, name="Mutual information", marker_color=CAT[0], hovertemplate="%{y:.4f}")
    f.add_scatter(x=k, y=g, mode="lines+markers", name="What a Gaussian link gives", line=dict(color=CAT[1], width=2.4), hovertemplate="%{y:.4f}")
    f.add_hline(y=lim, line=dict(color="#8a7a5c", dash="dash", width=1.4))
    f.update_xaxes(title_text="Lag")
    R.fig(pl.finish(f, 340, True), "All the dependence, and the linear part of it", "Mutual information of the series and its lags, corrected for the short sample, so that it can fall below zero. Dashed: 95% limit without any link. Bars far above the line: dependence that correlations do not see.")
    n = len(v)
    s = max(1, n // 260)
    u = ((v - v.mean()) / v.std())
    W = np.column_stack([u[:-1], u[1:]])[::s]
    D = np.sqrt(((W[:, None] - W[None]) ** 2).sum(2))
    x = [p.tlab(c) for c in z["t"][1:][::s]]
    f = go.Figure(go.Heatmap(z=D, x=x, y=x, colorscale=pl.scale(), reversescale=True, colorbar=dict(title="Distance", thickness=14), hovertemplate="%{x} and %{y}: %{z:.2f}<extra></extra>"))
    R.fig(pl.finish(f, 560, False, False), "Recurrence plot", "Distance between the states of the series (two periods) at every pair of dates. Bright blocks: long stays in one regime. Diagonal lines: the same path followed twice.", data=pd.DataFrame(D[:60, :60]))
    if n > 60:
        f = go.Figure(go.Scatter3d(x=v[2:], y=v[1:-1], z=v[:-2], mode="lines+markers", marker=dict(size=2.6, color=np.arange(n - 2), colorscale=pl.scale()), line=dict(color="rgba(90,80,60,.35)", width=2), hovertemplate="%{x:.3g}, %{y:.3g}, %{z:.3g}<extra></extra>"))
        f.update_layout(scene=dict(xaxis_title="Now", yaxis_title="One before", zaxis_title="Two before"))
        R.fig(pl.finish(f, 560, False, False), "Path of the series in three dimensions", "Colour: time. A linear series fills a cloud with the shape of an egg; regimes and cycles leave holes and arms. Drag to turn it.")
    if z["lya"]:
        f = go.Figure()
        for j, (m, (L, s, w)) in enumerate(z["lya"]):
            f.add_scatter(y=L, mode="lines+markers", name=f"Dimension {m}", line=dict(color=CAT[j], width=2.2), hovertemplate="%{y:.3f}")
        f.update_xaxes(title_text="Periods")
        f.update_yaxes(title_text="Mean log distance")
        R.fig(pl.finish(f, 360, True), "How fast do near paths separate?", "Rosenstein, Collins and De Luca (1993). A straight rise at the start is the mark of chaos; a jump to a flat line is the mark of noise.")
        R.table(pd.DataFrame([{"Dimension": m, "Slope at the start, per period": a[1], "Neighbours closer in time than this are left out": a[2]} for m, a in z["lya"]]), "Largest Lyapunov exponent, estimate", "Noise also gives positive numbers in short economic series, so this value alone does not prove chaos.")


def tab_roll(R, z, p, x):
    if z["roll"] is None:
        st.info("Switch on “Tests in moving windows” in the options.")
        return
    n, e, P = z["roll"]
    t = p.time(z["t"][e])
    lab = [p.tlab(a) for a in z["t"][e]]
    f = go.Figure(go.Heatmap(z=-np.log10(np.clip(P.T, 1e-4, 1)), x=t, y=n, colorscale=pl.scale(), zmin=0, zmax=3, customdata=P.T, colorbar=dict(title="−log10 p", thickness=14), hovertemplate="%{x}, %{y}: p = %{customdata:.4f}<extra></extra>"))
    f.update_yaxes(autorange="reversed", automargin=True)
    f.update_xaxes(title_text="End of the window")
    R.fig(pl.finish(f, 460, False, False), f"p-values in moving windows of {x['w']} periods", "Above 1.3: rejection at 5%. The first three tests take the smallest p-value over the delays times their number.", data=pd.DataFrame(P, columns=n).assign(End=lab))
    s = np.nanmean(P < .05, 0) * 100
    m = np.nanmean(P[:, :9] < .05, 1) * 100
    R.fig(pl.lines(t, [m], ["Share"], "Share of the tests of the mean that reject, %"), "When is the series nonlinear?", "A share that jumps in one stretch of time points to an episode or to a break, not to a lasting nonlinearity.")
    R.table(pd.DataFrame({"Test": n, "Windows that reject at 5%, %": s, "Smallest p-value": np.nanmin(P, 0), "In the window that ends": [lab[int(np.nanargmin(P[:, i]))] if np.isfinite(P[:, i]).any() else "" for i in range(len(n))]}), "Moving windows")


def tab_mv(R, z):
    q = z["mv"]
    if q is None:
        st.info("Choose the series that are tested together in the options.")
        return
    s, d, n = lintab(R, q["T"], f"Vector autoregression with {q['q']} lag{'s' if q['q'] > 1 else ''} of {', '.join(q['N'])}. Harvill and Ray (1999), Teräsvirta and Yang (2014). Read the F form of Rao.")
    R.table(s, "Neglected nonlinearity of the system", n, numbers=d)
    R.table(pd.DataFrame([{"Test": a, **{m: cell(e[0], 3) + star(e[3]) for m, e in zip(q["N"], b["eq"])}} for a, b in q["T"]]), "The same tests, equation by equation", STARS + " F tests: which equation needs nonlinear terms.")
    n = pd.DataFrame([{"Switching variable, 1 before": a, "Tsay (1998), C(d)": b[0] if b else np.nan, "p": b[2] if b else np.nan, "Smooth transition, F": c["F"], "p ": c["p"]} for a, b, c in q["ts"]])
    d = n.astype(object)
    d["Tsay (1998), C(d)"] = [cell(b[0], 3) + star(b[2]) if b else "" for _, b, _ in q["ts"]]
    d["Smooth transition, F"] = [cell(c["F"], 3) + star(c["p"]) for *_, c in q["ts"]]
    d["p"], d["p "] = [pval(v) if np.isfinite(v) else "" for v in n["p"]], [pval(v) if np.isfinite(v) else "" for v in n["p "]]
    R.table(d, "Threshold and smooth transition of the system", STARS + " The pages “Threshold VAR” and “Smooth transition VAR” estimate these systems.", numbers=n)
    R.fig(pl.heat(np.array([[-np.log10(max(e[3], 1e-6)) if np.isfinite(e[3]) else 0 for e in b["eq"]] for _, b in q["T"]]), q["N"], [a for a, _ in q["T"]], "−log10 p", 0, 4, fmt=".1f"), "Evidence by equation", "Above 1.3: rejection at 5%.")


def tab_lin(R, z, p):
    M = z["M"]
    n = {"aic": "AIC", "bic": "BIC", "hq": "Hannan-Quinn", "aicc": "AIC, short samples"}
    d = pd.DataFrame(z["L"]).rename(columns=dict(n, p="Lags"))
    s = d.astype(object)
    for c in n.values():
        s[c] = [cell(v, 2) + (" ◄" if v == d[c].min() else "") for v in d[c]]
    R.table(s[["Lags", *n.values()]], "Lags of the linear model", f"◄ smallest value. Used: {z['k']}. Too few lags look like nonlinearity.", numbers=d)
    nm = ["Constant"] + [f"{z['N'][0]}(-{j})" for j in range(1, z["k"] + 1)] + z["Fn"][1:]
    m = lsq.LS(M.Y, M.X, nm)
    from .regkit import coeftab
    se = np.sqrt(np.diag(np.linalg.pinv(M.X.T @ M.X)) * (M.e @ M.e) / (M.n - M.k))
    coeftab(R, nm, M.b, se, "The linear model", f"R² = {M.r2:.4f}.", df=M.n - M.k)
    sysdiag.reg(R, m, p, z["tm"])
