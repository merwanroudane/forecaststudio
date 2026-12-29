"""Autocorrelations: ordinary, robust to outliers and to a changing variance, tests, orders, two series, over time."""
import numpy as np
import pandas as pd
import streamlit as st
from scipy import stats
from engine import acorr as A
from engine.base import ModelError
from ui import plots as pl
from ui.colors import CAT
from ui.kit import Opt, advanced, header, panel, report, run
from ui.report import cell, pval, peq
from .common import SHORT, TR, star, transform
from .regkit import STARS, testtab
from . import residkit as RK

BAND = {"wn": "No dependence: ± z / √T", "ma": "Bartlett: moving average up to the lag before", "het": "Robust to a changing variance (Dalla, Giraitis and Phillips 2022)", "all": "The three together"}
DIF = {"0": "No", "1": "Once", "2": "Twice"}


def stems(f, x, y, row=None, col=None, color=None, name="", show=False, w=.55, off=0.):
    f.add_bar(x=np.asarray(x, float) + off, y=y, width=w, marker=dict(color=color or pl.main()[0], line=dict(width=0)), name=name, showlegend=show, legendgroup=name, hovertemplate="lag %{x:.0f}: %{y:.3f}<extra>" + name + "</extra>", row=row, col=col)


def edge(f, x, b, row, col, name, color, dash="dash", show=False, lower=None):
    for s, v in ((1, b), (-1, -np.asarray(b) if lower is None else lower)):
        f.add_scatter(x=x, y=v, mode="lines", line=dict(color=color, width=1.7, dash=dash), name=name, legendgroup=name, showlegend=show and s == 1, hoverinfo="skip", row=row, col=col)


def corfig(k, items, bands, title2=None, height=None, seasons=1, overlay=None):
    """items: (title, values). bands: per item, list of (name, colour, dash, upper, lower or None)."""
    nc = 2 if len(items) > 1 else 1
    nr = int(np.ceil(len(items) / nc))
    f = pl.grid(nr, nc, [i[0] for i in items])
    seen = set()
    for j, (n, v) in enumerate(items):
        ro, co = j // nc + 1, j % nc + 1
        c = [CAT[1] if seasons > 1 and int(a) % seasons == 0 else pl.main()[0] for a in k]
        stems(f, k, v, ro, co, c, "Sample")
        if overlay and overlay[j] is not None:
            f.add_scatter(x=k, y=overlay[j][1], mode="markers", marker=dict(size=8, color=CAT[4], symbol="diamond", line=dict(color="white", width=1)), name=overlay[j][0], legendgroup=overlay[j][0], showlegend=overlay[j][0] not in seen, hovertemplate="%{y:.3f}", row=ro, col=co)
            seen.add(overlay[j][0])
        for nm, co2, da, u, lo in bands[j]:
            edge(f, k, u, ro, co, nm, co2, da, nm not in seen, lo)
            seen.add(nm)
        f.add_hline(y=0, line=dict(color="#8a7a5c", width=1), row=ro, col=co)
    f.update_xaxes(title_text="Lag", row=nr)
    return pl.finish(f, height or 90 + (250 if nr > 1 else 300) * nr, True, unified=False)


def link(keys):
    c = st.columns(len(keys))
    for a, (k, t) in zip(c, keys):
        if k in st.session_state.get("pages", {}):
            a.page_link(st.session_state["pages"][k], label=t, icon=":material/arrow_forward:")


def prepare(x, how, d, D, s):
    y = transform(x, how)
    for _ in range(D):
        y = y[s:] - y[:-s]
    return np.diff(y, d) if d else y


def page():
    header("Autocorrelations", "bar_chart", "Autocorrelation and partial autocorrelation functions: ordinary, robust to outliers and robust to a changing variance, with tests, the choice of ARMA orders, cross-correlations and maps over time.",
           "Box and Jenkins (1970); Ma and Genton (2000); Dürre, Fried and Liboschik (2015); Dalla, Giraitis and Phillips (2022); Tsay and Tiao (1984)")
    p = panel()
    o = Opt("acf", p)
    n = len(p.df)
    with st.container(border=True, key="opt_acf"):
        c = st.columns([2.4, 1.7, 1, 1, 1])
        vs = o.multi(c[0], "vars", "Series", p.vars, p.vars[:1], mx=6)
        o.sel(c[1], "how", "Transformation", TR)
        o.sel(c[2], "d", "Differenced", DIF)
        o.sel(c[3], "D", "Seasonal difference", {"0": "No", "1": "Once"}, off=p.per < 2 and n < 30)
        o.int(c[4], "s", "Season length", max(p.per, 1), 1, 366)
        c = st.columns([1, 2.6, 2.6, .9])
        m = o.int(c[0], "m", "Lags", min(max(10, int(10 * np.log10(n)), min(2 * p.per, 24)), max(4, n // 3)), 2, max(4, n // 2))
        o.sel(c[1], "band", "Bands of the ordinary functions", BAND, index=3)
        rk = o.sel(c[2], "rob", "Robust to outliers", A.ROB, help="Up to half of the observations can be wrong with the pairwise scales and the quadrant method, less with ranks and trimming.")
        o.sel(c[3], "level", "Level, %", [90, 95, 99], index=1)
        with advanced("Partial autocorrelations, permutations, trimming, two series, moving windows"):
            c = st.columns([2, 2, 1, 1, 1])
            o.sel(c[0], "pac", "Partial autocorrelations", A.PAC)
            o.sel(c[1], "rpac", "Robust partial autocorrelations", {"dl": "Durbin-Levinson on the robust autocorrelations", "reg": "Robust regression on the lags, last coefficient"})
            o.num(c[2], "trim", "Trimmed on each side", .05, .005, .25, step=.01, off=rk != "trim")
            o.int(c[3], "B", "Permutations", 199, 0, 1999, step=100, help="Bands and tests of the robust functions come from the same observations in random order. 0 leaves them out.")
            o.int(c[4], "seed", "Random seed", 1, 0, 10 ** 6)
            c = st.columns([1.6, 1.6, 1, 1.2, 1.2])
            o.sel(c[0], "x2", "Second series", ["None"] + [v for v in p.vars if v not in vs[:1]], index=1 if len(p.vars) > 1 else 0, help="For the cross-correlations with the first series.")
            o.tog(c[1], "pw", "Prewhiten both", True, help="Both series go through the autoregression of the second one first (Box and Jenkins). Without it, two unrelated series with memory look related.")
            o.int(c[2], "w", "Moving window", min(max(40, n // 4), max(20, n - 5)), 20, max(20, n - 2))
            o.int(c[3], "P", "Largest AR order", 5, 1, 12)
            o.int(c[4], "Q", "Largest MA order", 5, 1, 12)
        RK.opts(o, n, p.per if p.per <= 24 else 1, "Joint tests: random weights and distance correlation")
    if not vs:
        st.warning("Choose at least one series.")
        st.stop()

    def go_(cb):
        x = o.val
        d, D, s = int(x["d"]), int(x["D"]), int(x["s"])
        if D and s < 2:
            raise ModelError("A seasonal difference needs a season of at least two periods.")
        L = []
        for i, v in enumerate(x["vars"]):
            z, t = p.get([v])
            y = prepare(z[:, 0], x["how"], d, D, s)
            if len(y) < 20:
                raise ModelError(f"{v} has {len(y)} periods in a row after the transformation. This page needs at least 20.")
            if np.ptp(y) < 1e-12 * (1 + np.abs(y).max()):
                raise ModelError(f"{v} does not vary after the transformation.")
            k = min(x["m"], len(y) // 2)
            nm = ("Δ" * d if d < 2 else "Δ²") + (f"Δ{s}" if D else "") + " " * bool(d or D) + SHORT[x["how"]].format(v)
            r = A.acf(y, k)
            q = dict(v=v, nm=nm, y=y, t=t[len(t) - len(y):], r=r, pr=A.pacf(y, k, x["pac"], r), bart=A.bartlett(r, len(y)), het=A.hetero(y, k), port=A.portmanteau(y, k), auto=A.autoq(y, k), r2=A.acf((y - y.mean()) ** 2, k), ra=A.acf(np.abs(y - y.mean()), k))
            R = {}
            for h in A.ROB:
                a, b = A.racf(y, k, h, x["trim"])
                R[h] = a, b if b is not None and x["rpac"] == "dl" else A.rpacf(y, k, a, x["rpac"])
            q["rob"] = R
            q["fix"] = {h: A.psd(R[h][0])[1] for h in R}
            if x["B"] >= 19:
                q["perm"] = A.permbands(y, k, x["rob"], x["B"], x["seed"], x["trim"], x["rpac"], x["level"] / 100, lambda a: cb((i + .15 + .7 * a) / len(x["vars"])))
            q["diag"] = RK.compute(dict(x, tmc=0), y - y.mean(), s=s if s <= 24 else 1, cb=lambda a: cb((i + .85 + .1 * a) / len(x["vars"])))
            P, Q = min(x["P"], len(y) // 10), min(x["Q"], len(y) // 10)
            q["ident"] = dict(P=P, Q=Q, e=A.eacf(y, P, Q) if P >= 1 and len(y) > 3 * (P + Q) + 10 else None, m=A.minic(y, P, Q), ia=A.iacf(y, k))
            if i == 0 and len(y) >= x["w"] + 5:
                kk = min(k, x["w"] // 3)
                st_ = max(1, (len(y) - x["w"]) // 120)
                q["mov"] = A.moving(y, kk, x["w"], "ols", step=st_), A.moving(y, kk, x["w"], x["rob"] if x["rob"] not in ("flt", "qn") else "tau", x["trim"], st_)
            L.append(q)
            cb((i + 1) / len(x["vars"]))
        z = dict(L=L)
        if x["x2"] != "None" and x["x2"] in p.vars and x["x2"] != x["vars"][0]:
            X, t = p.get([x["vars"][0], x["x2"]])
            a, b = (prepare(X[:, j], x["how"], d, D, s) for j in (0, 1))
            if len(a) >= 25 and np.ptp(a) > 0 and np.ptp(b) > 0:
                u, w, k = A.prewhiten(a, b) if x["pw"] else (a, b, 0)
                k2 = min(x["m"], len(u) // 3)
                h1, h2 = A.hetero(u, k2, y=w), A.hetero(w, k2, y=u)
                se = np.r_[h2["wse"][1:][::-1], h1["wse"]]
                z["cc"] = dict(a=x["vars"][0], b=x["x2"], n=len(u), k=k, m=k2, r=A.ccf(u, w, k2), raw=A.ccf(a, b, k2), rr=A.ccf(u, w, k2, x["rob"] if x["rob"] not in ("trim", "flt") else "qn"), se=se, tests=A.cross_tests(A.ccf(u, w, k2), len(u), k2))
        return z
    r = run(o, go_, "Compute the autocorrelations")
    if not r:
        return
    z, x = r["out"], r["val"]
    R = report(o, r, "Autocorrelations")
    zq = float(stats.norm.ppf(.5 + x["level"] / 200))
    s = int(x["s"])
    L2 = pl.main()[2]
    q0 = z["L"][0]
    sig = lambda q: [int(a) + 1 for a in np.flatnonzero(np.abs(q["r"]) > zq * q["het"]["wse"])]
    R.cards({"Series": q0["nm"], "Periods": str(len(q0["y"])), "First autocorrelation": cell(q0["r"][0], 3), f"Robust, {A.ROB[x['rob']].split(' (')[0].lower()}": cell(q0["rob"][x["rob"]][0][0], 3),
             "Automatic test, p": peq(q0["auto"][2]), "Lags that differ from zero, robust bands": str(len(sig(q0)))})
    T = ["Autocorrelations", "Robust to outliers", "Changing variance", "Tests", "ARMA orders", "Squares and absolute values"] + (["Two series"] if "cc" in z else []) + (["Over time"] if "mov" in q0 else [])
    W = dict(zip(T, st.tabs(T)))

    def bands(q, k, part=False):
        n = len(q["y"])
        B = []
        if x["band"] in ("wn", "all") or part:
            B.append(("No dependence", L2, "dash", np.full(len(k), zq / np.sqrt(n)), None))
        if x["band"] in ("ma", "all") and not part:
            B.append(("Bartlett", CAT[4], "dot", zq * q["bart"], None))
        if x["band"] in ("het", "all") and not part:
            B.append(("Robust to a changing variance", CAT[3], "solid", zq * q["het"]["wse"], None))
        return B
    with W["Autocorrelations"]:
        for q in z["L"]:
            k = np.arange(1, len(q["r"]) + 1)
            R.fig(corfig(k, [("Autocorrelation", q["r"]), ("Partial autocorrelation", q["pr"])], [bands(q, k), bands(q, k, True)], seasons=s), q["nm"], f"{x['level']}% bands. " + (f"The other colour marks the seasonal lags, multiples of {s}." if s > 1 and len(k) >= s else ""))
            d = pd.DataFrame({"Lag": k, "Autocorrelation": q["r"], "Partial": q["pr"], "Limit, no dependence": zq / np.sqrt(len(q["y"])), "Limit, Bartlett": zq * q["bart"], "Limit, changing variance": zq * q["het"]["wse"], "Ljung-Box": q["port"]["Ljung and Box (1978)"][0], "p-value": q["port"]["Ljung and Box (1978)"][2]})
            R.table(d, f"{q['nm']}: autocorrelations", "An autocorrelation differs from zero when its size is above the limit.", digits=3)
        def cut(v, b):
            """Last lag that matters: after it, 95% of the values are inside the limits and none is far outside."""
            u = np.abs(v) / b
            return next((i for i in range(len(v)) if (u[i:] <= 1).mean() >= .95 and u[i:].max() < 1.5), len(v))
        q = q0
        a, b = cut(q["r"], zq * q["bart"]), cut(q["pr"], zq / np.sqrt(len(q["y"])))
        say = "Nothing to model: the series looks like white noise." if a == 0 and b == 0 else f"The partial autocorrelations stop after lag {b} and the autocorrelations after lag {a}." + (" The autocorrelations fade very slowly, a sign of a unit root: difference the series or test it first." if q["r"][0] > .9 and a > len(q["r"]) // 3 else
              f" An autoregression of order {b} is a natural start." if b < a else f" A moving average of order {a} is a natural start." if a < b else " A mixed model may be shorter than either.")
        R.note(f"{q['nm']}. {say}")
        link([("arima", "Estimate an ARIMA model"), ("rarima", "Robust ARIMA model"), ("urclassic", "Test for a unit root")])
    with W["Robust to outliers"]:
        for q in z["L"]:
            a, b = q["rob"][x["rob"]]
            k = np.arange(1, len(a) + 1)
            pm = q.get("perm")
            B = [[("Permutation band", CAT[3], "solid", pm[i][1], pm[i][0])] if pm else [("No dependence", L2, "dash", np.full(len(k), zq / np.sqrt(len(q["y"]))), None)] for i in ("r", "p")]
            R.fig(corfig(k, [("Robust autocorrelation", a), ("Robust partial autocorrelation", b)], B, seasons=s, overlay=[("Ordinary", q["r"]), ("Ordinary", q["pr"])]), f"{q['nm']}: {A.ROB[x['rob']]}",
                  "Bars: robust. Diamonds: ordinary. A clear distance between the two points to outliers." + (f" {x['level']}% bands from {x['B']} random orders of the same observations." if pm else ""))
            d = pd.DataFrame({"Lag": k, "Robust": a, "Ordinary": q["r"], "Robust partial": b, "Ordinary partial": q["pr"]})
            if pm:
                pp = lambda S, v: (1 + (np.abs(S) >= np.abs(v)).sum(0)) / (len(S) + 1)
                d.insert(2, "p-value", pp(pm["R"], a))
                d["p-value, partial"] = pp(pm["P"], b)
            R.table(d, f"{q['nm']}: robust autocorrelations", "p-values from the permutations." if pm else "", digits=3)
            if pm:
                m_ = sorted({min(j, len(k)) for j in (1, 2, 4, 8, 12, s, len(k))})
                rows = []
                for j in m_:
                    S0, S1 = float((a[:j] ** 2).sum()) * len(q["y"]), (pm["R"][:, :j] ** 2).sum(1) * len(q["y"])
                    rows.append((f"Lags 1 to {j}", S0, float((1 + (S1 >= S0).sum()) / (len(S1) + 1)), "no serial correlation"))
                testtab(R, rows, f"{q['nm']}: robust portmanteau test", "Sum of the squared robust autocorrelations times T, p-values from the permutations.")
            if q["fix"][x["rob"]] and x["rpac"] == "dl":
                st.caption("These robust autocorrelations do not form a valid correlation matrix as they are, so the partial ones come from the nearest valid set.")
            g = min(len(k), 12)
            M = np.array([q["r"][:g]] + [q["rob"][h][0][:g] for h in A.ROB])
            R.fig(pl.heat(M, k[:g], ["Ordinary"] + [A.ROB[h].split(" (")[0] for h in A.ROB], "Autocorrelation", -1, 1, xtitle="Lag", mid=0), f"{q['nm']}: all the methods side by side", data=pd.DataFrame(M, columns=[f"Lag {i}" for i in k[:g]]).assign(Method=["Ordinary"] + list(A.ROB.values())).iloc[:, ::-1])
        link([("outliers", "Find and date the outliers"), ("rarima", "Robust ARIMA model"), ("cq", "Cross-quantilogram, dependence between quantiles")])
    with W["Changing variance"]:
        st.caption("The usual bands assume independent observations with the same variance. Volatility clusters make them too narrow. These tests stay valid.")
        for q in z["L"]:
            h, k = q["het"], np.arange(1, len(q["r"]) + 1)
            f = pl.grid(1, 2, ["Robust t statistic of each lag", "Cumulative test, p-value"])
            stems(f, k, h["t"], 1, 1, [CAT[1] if abs(v) > zq else pl.main()[0] for v in h["t"]], "t")
            for v in (-zq, zq):
                f.add_hline(y=v, line=dict(color=L2, width=1.5, dash="dash"), row=1, col=1)
            f.add_scatter(x=k, y=h["pQ"], mode="lines+markers", line=dict(color=CAT[3], width=2), name="Robust", row=1, col=2)
            f.add_scatter(x=k, y=q["port"]["Ljung and Box (1978)"][2], mode="lines+markers", line=dict(color=L2, width=2, dash="dot"), name="Ljung-Box", row=1, col=2)
            f.add_hline(y=1 - x["level"] / 100, line=dict(color="#8a7a5c", width=1.2, dash="dash"), row=1, col=2)
            f.update_yaxes(range=[-.02, 1.02], row=1, col=2)
            f.update_xaxes(title_text="Lag")
            R.fig(pl.finish(f, 370, True, unified=False), f"{q['nm']}: tests robust to a changing variance")
            R.table(pd.DataFrame({"Lag": k, "Autocorrelation": q["r"], "Robust limit": zq * h["wse"], "Robust t": h["t"], "p-value": h["p"], "Cumulative statistic": h["Q"], "p-value, cumulative": h["pQ"]}), f"{q['nm']}: robust tests", "Dalla, Giraitis and Phillips (2022): t statistics that need neither independence nor equal variances, and their cumulative version.", digits=3)
    with W["Tests"]:
        for q in z["L"]:
            nm = f"{q['nm']}: " if len(z["L"]) > 1 else ""
            if len(z["L"]) > 1:
                st.subheader(q["nm"])
            t = q["t"]
            RK.show(R, q["diag"], p.time(t), lambda i, t=t: p.tlab(t[int(i)]), nm)
    with W["ARMA orders"]:
        for q in z["L"]:
            I = q["ident"]
            c = st.columns(2)
            G = I["m"]
            i, j = np.unravel_index(np.argmin(G), G.shape)
            with c[0]:
                R.fig(pl.heat(G, range(I["Q"] + 1), range(I["P"] + 1), "Criterion", fmt=".3f", xtitle="MA order", ytitle="AR order"), f"{q['nm']}: Bayesian criterion of every order", f"Smallest value: AR {i}, MA {j}. Two regressions, as Hannan and Rissanen (1982).")
            if I["e"] is not None:
                E, se = I["e"]
                S = np.abs(E) > 2 * se
                with c[1]:
                    f = pl.heat(E, range(E.shape[1]), range(E.shape[0]), "Extended autocorrelation", -1, 1, text=False, xtitle="MA order", ytitle="AR order", mid=0)
                    f.update_traces(text=np.where(S, "x", "o"), texttemplate="%{text}")
                    R.fig(f, f"{q['nm']}: extended autocorrelations", "x: above two standard errors. o: below. The corner of a triangle of o gives the orders (Tsay and Tiao 1984).")
                tri = [(pp, qq) for pp in range(E.shape[0]) for qq in range(E.shape[1] - 1) if not any(S[a, b] for a in range(pp, E.shape[0]) for b in range(qq + a - pp, E.shape[1])) ]
                if tri:
                    t = min(tri, key=lambda v: (v[0] + v[1], v[0]))
                    R.note(f"{q['nm']}: the triangle of o begins at AR {t[0]}, MA {t[1]}. The criterion chooses AR {i}, MA {j}.")
            k = np.arange(1, len(I["ia"]) + 1)
            lim = np.full(len(k), zq / np.sqrt(len(q["y"])))
            R.fig(corfig(k, [("Inverse autocorrelation", I["ia"]), ("Partial autocorrelation", q["pr"])], [[("No dependence", L2, "dash", lim, None)]] * 2, seasons=s), f"{q['nm']}: inverse autocorrelations", "They stop after the order of an autoregression, and fade slowly when the series was differenced too often.",
                  data=pd.DataFrame({"Lag": k, "Inverse autocorrelation": I["ia"]}))
        link([("arima", "Automatic choice by Hyndman and Khandakar")])
    with W["Squares and absolute values"]:
        for q in z["L"]:
            k = np.arange(1, len(q["r"]) + 1)
            lim = np.full(len(k), zq / np.sqrt(len(q["y"])))
            v = q["port"]["McLeod and Li (1983), squares"]
            R.fig(corfig(k, [("Squared deviations", q["r2"]), ("Absolute deviations", q["ra"])], [[("No dependence", L2, "dash", lim, None)]] * 2, seasons=s), f"{q['nm']}: dependence of the variance", f"McLeod and Li, {len(k)} lags: {v[0][-1]:.2f}, p {peq(v[2][-1])}.", data=pd.DataFrame({"Lag": k, "Squares": q["r2"], "Absolute values": q["ra"]}))
        link([("garch", "Volatility models"), ("cq", "Cross-quantilogram")])
    if "cc" in z:
        with W["Two series"]:
            C = z["cc"]
            k = np.arange(-C["m"], C["m"] + 1)
            lim = np.full(len(k), zq / np.sqrt(C["n"]))
            f = pl.grid(1, 2, ["Ordinary", "Robust to outliers"])
            for j, v in enumerate((C["r"], C["rr"]), 1):
                stems(f, k, v, 1, j, name="Correlation")
                edge(f, k, lim, 1, j, "No relation", L2, "dash", j == 1)
                if j == 1:
                    edge(f, k, zq * C["se"], 1, j, "Robust to a changing variance", CAT[3], "solid", True)
                f.add_vline(x=0, line=dict(color="#8a7a5c", width=1), row=1, col=j)
            f.update_xaxes(title_text="Lag")
            R.fig(pl.finish(f, 380, True, unified=False), f"{C['a']} and {C['b']}: cross-correlations",
                  f"At lag k: {C['a']} today with {C['b']} k periods earlier. Bars on the right: {C['b']} leads. Bars on the left: {C['a']} leads." + (f" Both series were prewhitened with an autoregression of order {C['k']}." if x["pw"] else " Without prewhitening, memory in the series alone can produce large values."),
                  data=pd.DataFrame({"Lag": k, "Correlation": C["r"], "Robust to outliers": C["rr"], "Without prewhitening": C["raw"], "Limit": lim, "Limit, changing variance": zq * C["se"]}))
            i = int(np.argmax(np.abs(C["r"])))
            R.note(f"The largest correlation is {C['r'][i]:.3f}" + (f", with {C['b']} {k[i]} period{'s' * (k[i] > 1)} ahead." if k[i] > 0 else f", with {C['a']} {-k[i]} period{'s' * (k[i] < -1)} ahead." if k[i] < 0 else ", in the same period.") + ("" if abs(C["r"][i]) > lim[0] else " It is inside the band."))
            testtab(R, [(a.replace("Second series", C["b"]).replace("First series", C["a"]), v, pv, "no relation") for a, v, _, pv in C["tests"]], "Tests of the cross-correlations", "Haugh (1976) for sums over lags, Hong (1996) for declining weights. They need prewhitened series.")
            R.fig(pl.lines(k, [C["raw"], C["r"]], ["Series as they are", "Prewhitened" if x["pw"] else "Used"], "Correlation", "Lag", zero=True, height=320), "What prewhitening changes")
            link([("gcau", "Granger causality"), ("cq", "Cross-quantilogram between the two series"), ("wcoh", "Wavelet coherence")])
    if "mov" in q0:
        with W["Over time"]:
            for (e, M), nm in zip(q0["mov"], ("ordinary", "robust to outliers")):
                f = pl.heat(M[::-1], [p.tlab(q0["t"][i]) for i in e], np.arange(len(M), 0, -1), "Autocorrelation", -1, 1, text=False, xtitle="End of the window", ytitle="Lag", height=380, mid=0)
                f.update_traces(xgap=0, ygap=0)
                f.update_xaxes(nticks=12)
                f.update_yaxes(autorange="reversed")
                R.fig(f, f"{q0['nm']}: autocorrelations in moving windows, {nm}", f"Windows of {x['w']} periods.")
            e, M = q0["mov"][0]
            h = [0, 1] + ([s - 1] if 2 < s <= len(M) else [])
            f = pl.panels(p.time(q0["t"][e]), [M[i] for i in h], [f"Lag {i + 1}" for i in h], "Autocorrelation", overlay=None)
            R.fig(f, "First lags over time", data=pd.DataFrame({"End of the window": [p.tlab(q0["t"][i]) for i in e], **{f"Lag {i + 1}": M[i] for i in range(min(len(M), 12))}}))
    R.export()
