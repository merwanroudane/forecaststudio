"""Unit-root pages."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from engine import ur, urnew as un, urnl, urmore as um
from engine.base import ModelError
from ui import plots as pl
from ui.colors import CAT
from ui.kit import Opt, advanced, header, panel, report, run
from ui.report import cell, pval
from .common import (DET, SHORT, STAR, cvstar, dates, draws_fig, level_fig, path_fig, ratio, reads, series_data, series_opts, show_tests, test_table, transform)

KN = {"bartlett": "Bartlett", "qs": "Quadratic spectral", "spc": "Autoregressive, prewhitened (Sul, Phillips and Choi 2005)", "kurozumi": "Bartlett, Kurozumi bandwidth", "iid": "None (no serial correlation)"}


def _lag(o):
    v = o.val
    return dict(pmax=v["pmax"], ic=v["ic"], common=v["common"])


def _each(L, fn, cb):
    """Runs fn(y) for every series; returns (label, result, codes)."""
    R = []
    for i, (n, y, t) in enumerate(L):
        r = fn(y)
        R += [(n, q, t) for q in (r if isinstance(r, list) else [r])]
        cb((i + 1) / len(L))
    return R


# ================================================================ classical tests
CL = {"adf": "ADF", "dfgls": "DF-GLS", "pp": "Phillips-Perron", "ngp": "Ng-Perron and ERS", "lm": "Schmidt-Phillips LM", "kpss": "KPSS", "hlm": "Harris-Leybourne-McCabe", "vr": "Variance ratio", "max": "ADF max (Leybourne)", "ao": "ADF free of outliers"}


def _one(q):
    """The same name for every series, so that the order of integration can be read across differences."""
    q["extra"]["found"] = q["name"]
    q["name"] = "ADF free of additive outliers"
    return q


def _classic(y, k, d, v):
    lg = dict(pmax=v["pmax"], ic=v["ic"], common=v["common"])
    bw = v["bw"] or None
    return {"adf": lambda: ur.t_adf(y, d, **lg), "dfgls": lambda: ur.t_dfgls(y, d, **lg), "pp": lambda: ur.t_pp(y, d, v["kern"], bw), "ngp": lambda: ur.t_ngp(y, d, v["pmax"], v["ic"]),
            "lm": lambda: ur.t_lm(y, **lg), "kpss": lambda: ur.t_kpss(y, d, v["kern"], bw), "hlm": lambda: ur.t_hlm(y, d), "vr": lambda: ur.t_vr(y)[1],
            "max": lambda: un.t_max(y, d, **lg), "ao": lambda: _one(un.t_ao(y, d, **lg))}[k]()


def page_classic():
    header("Classical unit-root tests", "trending_flat", "Unit-root and stationarity tests side by side, in levels and in differences, with the order of integration each one implies.",
           "Dickey and Fuller (1979), Phillips and Perron (1988), Elliott, Rothenberg and Stock (1996), Ng and Perron (2001), Kwiatkowski et al. (1992), Leybourne (1995), Franses and Haldrup (1994)", "tsurcoint, urtable, adfmaxur, dfao")
    p = panel()
    o = Opt("urclassic", p)
    with st.container(border=True, key="opt_urclassic"):
        v = series_opts(o, p, 4, dets=())
        c = st.columns([2.2, 1.6, 1.6])
        o.multi(c[0], "tests", "Tests", list(CL), ["adf", "dfgls", "pp", "ngp", "kpss"], names=CL)
        o.multi(c[1], "dets", "Deterministic terms", list(DET), ["c", "ct"], names=DET)
        o.sel(c[2], "alpha", "Level for the order of integration", {.05: "5%", .1: "10%", .01: "1%"})
        with advanced():
            c = st.columns(3)
            o.sel(c[0], "kern", "Long-run variance", KN)
            o.int(c[1], "bw", "Bandwidth (0: automatic)", 0, 0, 60)
            o.int(c[2], "dmax", "Highest order of differences", 2, 1, 2)

    def go_(cb):
        x = o.val
        if not x["tests"] or not x["dets"]:
            raise ModelError("Choose at least one test and one set of deterministic terms.")
        L, R, n = series_data(p, v, x["how"]), [], 0
        for s, y, t in L:
            for k in range(x["dmax"] + 1):
                z = np.diff(y, k) if k else y
                for a in x["tests"]:
                    for d in x["dets"]:
                        n += 1
                        cb(n / (len(L) * (x["dmax"] + 1) * len(x["tests"]) * len(x["dets"])))
                        if (d == "n" and a in ("dfgls", "ngp", "lm", "kpss", "hlm")) or (a in ("lm", "vr") and d != x["dets"][0]):
                            continue
                        r = _classic(z, a, d, x)
                        R += [(s, k, d, q, t[k:]) for q in (r if isinstance(r, list) else [r])]
        return dict(R=R, L=L)
    r = run(o, go_, "Run the tests")
    if not r:
        return
    x, R0, L = r["val"], r["out"]["R"], r["out"]["L"]
    R = report(o, r, "Classical unit-root tests")
    N = [l[0] for l in L]
    t = st.tabs(["Order of integration", "All tests", "Figures", "Variance ratios"])
    with t[0]:
        q, fam = [], {}
        for s in N:
            for a in dict.fromkeys((r_["name"], d) for _, _, d, r_, _ in R0):
                e = {k: r_ for s_, k, d, r_, _ in R0 if s_ == s and (r_["name"], d) == a}
                if not e or 0 not in e:
                    continue
                st_ = lambda r_: ur.verdict(r_, x["alpha"]) != (r_["null"] == ur.ST)            # True: evidence for stationarity
                w = next((k for k in sorted(e) if st_(e[k])), None)
                q.append({"Series": s, "Test": a[0], "Terms": DET[a[1]]} | {("Level", "First difference", "Second difference")[k]: cell(e[k]["stat"], 3) + cvstar(e[k]) for k in sorted(e)} | {"Order": f"I({w})" if w is not None else f"above I({max(e)})"})
                if a[0] != "Variance ratio, Chow-Denning maximum":
                    fam.setdefault(s, []).append(w if w is not None else max(e) + 1)
        R.cards({s: "I(%d) in %d of %d tests" % (max(set(w), key=w.count), max(w.count(i) for i in set(w)), len(w)) for s, w in fam.items()})
        R.table(pd.DataFrame(q), "Order of integration by test", STAR + " KPSS and Harris-Leybourne-McCabe have stationarity as their null, so there a star speaks against stationarity. Order: the first difference at which the test points to stationarity.")
        ks = sorted({i for w in fam.values() for i in w})
        f = go.Figure()
        for i in ks:
            f.add_bar(x=list(fam), y=[w.count(i) for w in fam.values()], name=f"I({i})" if i <= x["dmax"] else f"above I({x['dmax']})", marker=dict(color=CAT[i], line=dict(color="white", width=1.5)), hovertemplate="%{y} tests")
        f.update_layout(barmode="stack", bargap=.45)
        f.update_yaxes(title_text="Number of tests")
        R.fig(pl.finish(f, 340, True), "How many tests point to each order", "Tests that share a statistic are not independent votes. Read the figure as a summary, not as a test.")
    with t[1]:
        for k in range(x["dmax"] + 1):
            w = [(f"{s}", dict(r_, name=r_["name"] + ("" if r_["name"].startswith(("Schmidt", "Variance")) else f", {DET[d].lower()}")), t_) for s, k_, d, r_, t_ in R0 if k_ == k]
            show_tests(R, w, ("Levels", "First differences", "Second differences")[k])
    with t[2]:
        w = [(s, dict(r_, name=r_["name"] + f", {DET[d].lower()}"), t_) for s, k, d, r_, t_ in R0 if k == 0]
        ratio(R, w, "Levels: statistics against their 5% critical values")
        R.fig(level_fig(p, [(s, y, t_, y - ur.dem(y, "ct"), None) for s, y, t_ in L]), "Series and their linear trends")
        R.fig(level_fig(p, [("Δ " + s, np.diff(y), t_[1:], None, None) for s, y, t_ in L]), "First differences")
        if "ao" in x["tests"]:
            w = [(s, y, t_, un.outliers(y)) for s, y, t_ in L]
            R.fig(level_fig(p, [(s, y, t_, None, [t_[i] for i in a]) for s, y, t_, a in w]), "Additive outliers", "Dashed: periods that jump away and return at once.")
            R.table(pd.DataFrame([(s, p.tlab(t_[i]), y[i]) for s, y, t_, a in w for i in a] or [("None", "", np.nan)], columns=["Series", "Period", "Value"]), "Additive outliers found")
    with t[3]:
        q = []
        for s, y, _ in L:
            q += [{"Series": s, "Horizon": a[0], "Variance ratio": a[1], "z, constant variance": a[2], "z, robust": a[3]} for a in ur.t_vr(y)[0]]
        q = pd.DataFrame(q)
        R.table(q, "Lo-MacKinlay variance ratios", "A random walk has a ratio of one at every horizon. Below one: returns that revert; above one: returns that persist.", numbers=q)
        f = go.Figure()
        for j, s in enumerate(N):
            a = q[q.Series == s]
            f.add_scatter(x=a.Horizon, y=a["Variance ratio"], name=s, mode="lines+markers", line=dict(color=CAT[j % 8], width=2.2), marker_size=8, hovertemplate="%{y:.3f}")
        f.add_hline(y=1, line=dict(color="#8a7a5c", width=1.2, dash="dash"))
        f.update_xaxes(title_text="Horizon, periods", tickvals=sorted(set(q.Horizon)))
        f.update_yaxes(title_text="Variance ratio")
        R.fig(pl.finish(f, 360, len(N) > 1), "Variance ratios by horizon")
    R.export()


# ================================================================ sharp breaks
BR = {"za": "Zivot-Andrews (1992): 1", "pe": "Perron (1997): 1", "pv1": "Perron-Vogelsang (1992): 1 in the mean", "pv2": "Clemente-Montañés-Reyes (1998): 2 in the mean", "ls1": "Lee-Strazicich LM (2004): 1", "ls2": "Lee-Strazicich LM (2003): 2",
      "lp": "Lumsdaine-Papell (1997): 2", "np": "Narayan-Popp (2010): 2", "ka": "Kapetanios (2005): up to m", "ckp": "GLS and M tests with m breaks (Carrion et al. 2009)", "mdf": "GLS with m trend breaks (Harvey et al. 2013)", "k1": "KPSS with 1 break", "k2": "KPSS with 2 breaks"}


def _breaks(y, k, v):
    lg = dict(pmax=v["pmax"], ic=v["ic"], common=v["common"])
    M = v["model"]
    tr = v["trim"] or {"za": .15, "np": .2, "pv1": .05, "pv2": .05}.get(k, .1)
    if k == "za":
        return ur.t_za(y, M, trim=tr, **lg)
    if k == "pe":
        return ur.t_perron(y, {"A": "IO1", "B": "AO", "C": "IO2"}[M], trim=tr, sel=v["sel"], **lg)
    if k in ("pv1", "pv2"):
        return [ur.t_pv(y, a, int(k[2]), trim=tr, **lg) for a in ("IO", "AO")]
    if k in ("ls1", "ls2"):
        return ur.t_ls(y, int(k[2]), "A" if M == "A" else "C", trim=tr, tr=v["ktr"] and M != "A", **lg)
    if k == "lp":
        return ur.t_lp(y, M, trim=tr, **lg)
    if k == "np":
        return ur.t_np(y, "A" if M == "A" else "C", trim=tr, **lg)
    if k == "ka":
        return ur.t_kapet(y, v["m"], M, trim=tr, **lg)
    if k == "mdf":
        return un.t_mdf(y, min(v["m"], 3), v["pmax"], v["ic"] if v["ic"] != "tsig" else "maic")
    if k == "ckp":
        return ur.t_ckp(y, v["m"], M, v["pmax"], v["ic"], tr)
    return ur.t_kpssb(y, M, int(k[1]), v["kern"], None, tr)


def page_breaks():
    header("Unit roots with structural breaks", "broken_image", "The null of a unit root when the level or the trend shifts at dates found in the data, with one, two or up to five breaks.",
           "Perron (1989, 1997), Zivot and Andrews (1992), Lumsdaine and Papell (1997), Lee and Strazicich (2003, 2004), Kapetanios (2005), Carrion-i-Silvestre, Kim and Perron (2009), Narayan and Popp (2010), Harvey, Leybourne and Taylor (2013)", "tsurcoint, kapetanios, narayanp, ckptest, clemao2")
    p = panel()
    o = Opt("urbreak", p)
    with st.container(border=True, key="opt_urbreak"):
        v = series_opts(o, p, 2, dets=())
        c = st.columns([2.6, 1.4, 1])
        o.multi(c[0], "tests", "Tests (number of breaks)", list(BR), ["za", "ls1", "ls2", "np", "ckp"], names=BR)
        o.sel(c[1], "model", "What breaks", {"C": "Level and trend slope", "A": "Level", "B": "Trend slope"})
        o.int(c[2], "m", "Breaks, m", 2, 1, 5, help="For the Kapetanios test and the GLS tests. The test of Harvey, Leybourne and Taylor stops at three.")
        with advanced():
            c = st.columns(4)
            o.sel(c[0], "trim", "Periods kept away from each end", {0: "As in each article", .05: "5%", .1: "10%", .15: "15%", .2: "20%"}, help="The critical values belong to the choice of each article: 15% for Zivot-Andrews, 20% for Narayan-Popp, 5% for Perron-Vogelsang and Clemente et al., 10% for the others. With another choice, use the bootstrap.")
            o.sel(c[1], "sel", "Date in the Perron test", {"mint": "Smallest t of the unit root", "maxt": "Most significant break"})
            o.tog(c[2], "ktr", "LM test free of the break position", True, help="The transformation of Lee, Strazicich and Meng (2012): the critical values then depend on the number of breaks only.")
            o.sel(c[3], "kern", "Long-run variance (KPSS)", KN)
            c = st.columns([1.4, 1, 1])
            o.tog(c[0], "boot", "Bootstrap p-values", False, help="Simulates the series under a unit root with its own short-run dynamics and repeats the whole search. Slower.")
            o.int(c[1], "B", "Replications", 199, 99, 2000, off=not o.val["boot"])
            o.int(c[2], "seed", "Random seed", 1, 0, 10 ** 6, off=not o.val["boot"])

    def go_(cb):
        x = o.val
        if not x["tests"]:
            raise ModelError("Choose at least one test.")
        L, R = series_data(p, v, x["how"], 22), []
        n = len(L) * len(x["tests"])
        for i, (s, y, t) in enumerate(L):
            for j, k in enumerate(x["tests"]):
                a = i * len(x["tests"]) + j
                r = _breaks(y, k, x)
                r = r if isinstance(r, list) else [r]
                if x["boot"]:
                    g = _bootall(lambda z: [q["stat"] for q in (lambda w: w if isinstance(w, list) else [w])(_breaks(z, k, x))], r, y, x["B"], x["seed"], lambda u: cb((a + u) / n))
                    r = g
                R += [(s, q, t) for q in r]
                cb((a + 1) / n)
        return dict(R=R, L=L)
    r = run(o, go_, "Run the tests", "Tests with two breaks look at every pair of dates.")
    if not r:
        return
    x, rows, L = r["val"], r["out"]["R"], r["out"]["L"]
    R = report(o, r, "Unit roots with structural breaks")
    t = st.tabs(["Tests", "Break dates", "Search paths", "Steps"])
    bd = lambda q, c: dates(p, c, q["extra"].get("breaks") or [])
    with t[0]:
        show_tests(R, rows, "Unit-root tests with structural breaks", "A date is the first period of the new regime. With breaks chosen by the data, a rejection speaks against a unit root with or without breaks only for the LM, Narayan-Popp and GLS tests.", {"Breaks": bd})
        ratio(R, rows)
    with t[1]:
        for s, y, c in L:
            I = [(q["name"], y, c, ur.fitted(y, q), [c[min(b, len(c) - 1)] for b in q["extra"]["breaks"]]) for s_, q, _ in rows if s_ == s and q["extra"].get("breaks")]
            u = []
            for i in I:                                     # tests of one family share their dates
                if not any(a[4] == i[4] for a in u):
                    u.append(i)
            if u:
                R.fig(level_fig(p, u[:9]), f"{s}: estimated breaks")
        w = {}
        for s, q, c in rows:
            for b in q["extra"].get("breaks") or []:
                w.setdefault((s, c[min(b, len(c) - 1)]), set()).add(q["name"])
        if w:
            d = pd.DataFrame([(s, p.tlab(b), len(n), ", ".join(sorted(n))) for (s, b), n in sorted(w.items())], columns=["Series", "Date", "Tests", "Found by"])
            R.table(d, "Dates by the number of tests that chose them")
    with t[2]:
        I, M = [], []
        for s, q, c in rows:
            z = q["extra"].get("path")
            if z is None:
                continue
            if isinstance(z, tuple):                        # two breaks: rows are the first date, columns the second
                g = np.where(np.isfinite(z[1]) & (np.abs(z[1]) < 1e6), z[1], np.nan)
                M.append((s, q, c, z[0], g))
                w = np.full(len(c), np.nan)
                ok = np.isfinite(g).any(1)
                w[z[0]:z[0] + len(g)][ok[:len(c) - z[0]]] = np.nanmin(g[ok], 1)
                z = w
            I.append((f"{s}: {q['name']}", c, np.asarray(z, float)[:len(c)], q["cv"][1] if q["cv"] else None))
        if I:
            R.fig(path_fig(p, I[:12]), "Statistic at every possible date", "With two breaks: the first date, and the smallest value over the second.")
        else:
            st.info("The tests you chose do not produce a path over the dates.")
        for s, q, c, lo, g in M[:6]:
            j = np.flatnonzero(np.isfinite(g).any(0))
            f = go.Figure(go.Heatmap(z=g[:, j[0]:min(j[-1] + 1, len(c))], x=p.time(c[j[0]:min(j[-1] + 1, len(c))]), y=p.time(c[lo:lo + len(g)]), colorscale=pl.scale(), reversescale=True, colorbar=dict(title=dict(text="t", side="right"), thickness=14, outlinewidth=0), hovertemplate="first %{y}<br>second %{x}<br>t = %{z:.3f}<extra></extra>"))
            b = q["extra"]["breaks"]
            f.add_scatter(x=p.time(c[[b[1]]]), y=p.time(c[[b[0]]]), mode="markers", marker=dict(size=14, symbol="x", color="#ec4647", line=dict(color="white", width=1.5)), hoverinfo="skip", showlegend=False)
            f.update_xaxes(title_text="Second break")
            f.update_yaxes(title_text="First break")
            R.fig(pl.finish(f, 430, False, False), f"{s}: {q['name']}, all pairs of dates", "The cross marks the chosen pair.")
    with t[3]:
        w = [(s, q["name"], j, p.tlab(c[min(int(b), len(c) - 1)]), a) for s, q, c in rows for j, b, a in q["extra"].get("steps", [])]
        if w:
            R.table(pd.DataFrame(w, columns=["Series", "Test", "Break added", "Date", "Smallest t so far"]), "Kapetanios test, step by step", "Breaks are added one at a time, where the sum of squared residuals is smallest.")
        w = [(s, q["name"], q["extra"]["cbar"]) for s, q, _ in rows if "cbar" in q["extra"]]
        if w:
            R.table(pd.DataFrame(w, columns=["Series", "Test", "Noncentrality parameter"]).drop_duplicates(["Series", "Noncentrality parameter"]), "GLS detrending parameter at the estimated dates")
        st.caption("This tab fills when the Kapetanios or the GLS tests are chosen.")
    R.export()


def _bootall(fn, rs, y, B, seed, cb, wild=False):
    """Bootstrap for several statistics that come from one search; replaces critical values and p-values."""
    S = um._draws(lambda z: np.array(fn(z), float), ur.sieve(y, B, seed, wild), B, cb)
    o = []
    for i, r in enumerate(rs):
        g, left = S[:, i], r["side"] == "left"
        if r["null"] == ur.ST:
            o.append(r)
            continue
        o.append(dict(r, cv=[float(a) for a in np.quantile(g, [.01, .05, .1] if left else [.99, .95, .9])], p=float((1 + ((g <= r["stat"]) if left else (g >= r["stat"])).sum()) / (len(g) + 1)), src="Bootstrap", extra=r["extra"] | dict(draws=g)))
    return o


# ================================================================ Fourier and wavelets
FO = {"fadf": "Enders-Lee ADF", "flm": "Enders-Lee LM", "fgls": "Rodrigues-Taylor GLS", "fkpss": "Becker-Enders-Lee KPSS", "fkss": "Fourier KSS", "fkruse": "Fourier Kruse", "fsollis": "Fourier Sollis", "fadf2": "Double frequency (Cai-Omay)", "cum": "Cumulative frequencies",
      "wadf": "Wavelet ADF", "wkss": "Wavelet KSS", "fwadf": "Fourier wavelet ADF", "fwkss": "Fourier wavelet KSS", "fg": "Fan-Gençay wavelet ratio", "rfadf": "RALS Fourier ADF"}


def _fourier(y, k, v):
    lg = dict(pmax=v["pmax"], ic=v["ic"], common=v["common"])
    d, fr, K = v["det"], v["frac"], v["kmax"]
    if k == "fadf":
        return ur.t_fadf(y, d, kmax=K, frac=fr, **lg)
    if k == "cum":
        return ur.t_fadf(y, d, kmax=K, cum=True, **lg)
    if k == "flm":
        return ur.t_flm(y, kmax=K, frac=fr, **lg)
    if k == "fgls":
        return ur.t_fgls(y, d, kmax=K, **lg)
    if k == "fkpss":
        return ur.t_fkpss(y, d, K, v["kern"])
    if k == "fadf2":
        return ur.t_dfadf(y, d, kmax=min(K, 3), **lg)
    if k in ("fkss", "fkruse", "fsollis"):
        return urnl.t_fnl(y, k[1:], d, kmax=K, frac=fr, **lg)
    if k == "fg":
        return urnl.t_fg(y, d)
    if k == "rfadf":
        return urnl.t_rals(y, "fadf", d, kmax=K, **lg)
    return urnl.t_wav(y, "kss" if k.endswith("kss") else "adf", d, fourier=k[0] == "f", kmax=K, **lg)


def page_fourier():
    header("Fourier and wavelet unit-root tests", "waves", "Smooth or repeated breaks of unknown form, approximated by a sine and a cosine; and tests on the low-frequency part of the series.",
           "Becker, Enders and Lee (2006), Enders and Lee (2012a, 2012b), Rodrigues and Taylor (2012), Christopoulos and León-Ledesma (2010), Fan and Gençay (2010), Omay (2015)", "tsurcoint, fourierur, flexur, fwadf")
    p = panel()
    o = Opt("urfourier", p)
    with st.container(border=True, key="opt_urfourier"):
        v = series_opts(o, p, 2, dets=("c", "ct"))
        c = st.columns([3, 1, 1.4])
        o.multi(c[0], "tests", "Tests", list(FO), ["fadf", "flm", "fgls", "fkpss", "fkss", "wadf", "fwadf"], names=FO)
        o.int(c[1], "kmax", "Highest frequency", 5, 1, 5)
        o.tog(c[2], "frac", "Fractional frequencies (0.1, 0.2, …)", False)
        with advanced():
            c = st.columns([1.6, 1.4, 1, 1])
            o.sel(c[0], "kern", "Long-run variance (KPSS)", KN)
            o.tog(c[1], "boot", "Bootstrap p-values", False, help="Repeats the choice of the frequency in every sample. The double-frequency test needs it.")
            o.int(c[2], "B", "Replications", 199, 99, 2000, off=not o.val["boot"])
            o.int(c[3], "seed", "Random seed", 1, 0, 10 ** 6, off=not o.val["boot"])

    def go_(cb):
        x = o.val
        if not x["tests"]:
            raise ModelError("Choose at least one test.")
        L, R, n = series_data(p, v, x["how"], 22), [], len(v) * len(x["tests"])
        for i, (s, y, t) in enumerate(L):
            for j, k in enumerate(x["tests"]):
                a, r = i * len(x["tests"]) + j, _fourier(y, k, x)
                if x["boot"] and r["null"] != ur.ST:
                    r = _bootall(lambda z: [_fourier(z, k, x)["stat"]], [r], y, x["B"], x["seed"], lambda u: cb((a + u) / n))[0]
                R.append((s, r, t))
                cb((a + 1) / n)
        return dict(R=R, L=L)
    r = run(o, go_, "Run the tests")
    if not r:
        return
    x, rows, L = r["val"], r["out"]["R"], r["out"]["L"]
    R = report(o, r, "Fourier and wavelet unit-root tests")
    K = lambda k: "" if k is None else f"{k:g}"
    t = st.tabs(["Tests", "Fitted Fourier terms", "Frequencies", "Wavelet decomposition"])
    with t[0]:
        show_tests(R, rows, "Fourier and wavelet unit-root tests", "Critical values are those of the chosen frequency.", {"Frequency": lambda q, c: K(q["extra"].get("k")) if "ks" not in q["extra"] else f"{q['extra']['ks']:g}, {q['extra']['kc']:g}"})
        w = [(s, q["name"], K(q["extra"].get("k")) if "ks" not in q["extra"] else f"{q['extra']['ks']:g}, {q['extra']['kc']:g}", q["extra"]["F"], *[cell(a, 2) for a in (q["extra"].get("Fcv") if q["extra"].get("Fcv") is not None else [np.nan] * 3)]) for s, q, _ in rows if "F" in q["extra"]]
        if w:
            R.table(pd.DataFrame(w, columns=["Series", "Test", "Frequency", "F", "1%", "5%", "10%"]), "Are the Fourier terms needed?", "F test of the sine and the cosine. If they are not significant, use the test without them, which has more power.")
        ratio(R, rows)
    with t[1]:
        for s, y, c in L:
            I = [(q["name"], y, c, ur.fitted(y, q), None) for s_, q, _ in rows if s_ == s and "fit" in q["extra"]]
            u = [a for i, a in enumerate(I) if not any(np.allclose(a[3], b[3]) for b in I[:i])]
            if u:
                R.fig(level_fig(p, u[:9]), f"{s}: smooth breaks")
    with t[2]:
        I = [(f"{s}: {q['name']}", np.asarray(q["extra"]["freq"][0], float), np.asarray(q["extra"]["freq"][1], float)) for s, q, _ in rows if "freq" in q["extra"]]
        if I:
            f = pl.panels([a[1] for a in I[:12]], [a[2] / np.min(a[2]) if np.min(a[2]) > 0 else a[2] for a in I[:12]], [a[0] for a in I[:12]], "Relative to the best", "Frequency", zero=False)
            f.update_traces(mode="lines+markers")
            R.fig(f, "Fit by frequency", "Sum of squared residuals divided by its smallest value (cumulative test: the information criterion). The chosen frequency has the lowest point.")
    with t[3]:
        I = []
        for s, y, c in L:
            a, b = urnl.haar(y)
            n = len(a)
            I += [(f"{s}: low frequencies", a, c[len(c) - 2 * n + 1::2], None, None), (f"{s}: high frequencies", b, c[len(c) - 2 * n + 1::2], None, None)]
        R.fig(level_fig(p, I[:12]), "Haar decomposition, first level", "The wavelet tests use the left-hand part.")
    R.export()


# ================================================================ nonlinear
NLT = {"kss": "KSS", "kruse": "Kruse", "sollis": "Sollis 2009", "huchen": "Hu-Chen", "pascalau": "Pascalau", "cg": "Cuestas-Garratt", "tar": "Enders-Granger TAR", "mtar": "Enders-Granger M-TAR", "bbc": "Bec-Ben Salem-Carrasco", "kilic": "Kiliç", "ps": "Park-Shintani",
       "lnv": "Leybourne-Newbold-Vougas", "hm": "Harvey-Mills", "s04": "Sollis 2004", "cv": "Cook-Vougas", "co": "Cuestas-Ordóñez", "rkss": "RALS-KSS"}


def _nonlin(y, k, v):
    lg, d = dict(pmax=v["pmax"], ic=v["ic"], common=v["common"]), v["det"]
    if k in urnl.PW:
        return urnl.t_nl(y, k, d, **lg)
    if k in ("tar", "mtar"):
        return urnl.t_tar(y, k == "mtar", d, search=v["search"], **lg)
    if k == "bbc":
        return urnl.t_bbc(y, d, v["pmax"], v["ic"], common=v["common"])
    if k in ("kilic", "ps"):
        return urnl.t_inft(y, k, d, **lg)
    if k == "rkss":
        return urnl.t_rals(y, "kss", d, **lg)
    return urnl.t_lstr(y, v["tr"], {"lnv": "adf", "hm": "adf", "s04": "tar", "cv": "mtar", "co": "kss"}[k], k == "hm", **lg)


def page_nonlin():
    header("Nonlinear unit-root tests", "ssid_chart", "Mean reversion that depends on how far the series is from its equilibrium or on its direction, and smooth transitions of the trend.",
           "Kapetanios, Shin and Snell (2003), Kruse (2011), Sollis (2004, 2009), Enders and Granger (1998), Leybourne, Newbold and Vougas (1998), Bec, Ben Salem and Carrasco (2004), Park and Shintani (2016)", "tarur, nltestkss, tsurcoint")
    p = panel()
    o = Opt("urnonlin", p)
    with st.container(border=True, key="opt_urnonlin"):
        v = series_opts(o, p, 2, dets=("c", "ct"))
        c = st.columns([3, 1.6])
        o.multi(c[0], "tests", "Tests", list(NLT), ["kss", "kruse", "sollis", "huchen", "mtar", "kilic", "lnv", "s04"], names=NLT)
        o.sel(c[1], "tr", "Smooth transition in", {k: a[0].upper() + a[1:] for k, a in urnl.MD.items()}, help="For the tests with a logistic trend: Leybourne-Newbold-Vougas, Harvey-Mills, Sollis 2004, Cook-Vougas and Cuestas-Ordóñez.")
        with advanced():
            c = st.columns([1.4, 1.3, 1, 1])
            o.tog(c[0], "search", "Estimate the threshold of TAR and M-TAR", True, help="Chan (1993): the threshold with the smallest sum of squares. Otherwise zero.")
            o.tog(c[1], "boot", "Bootstrap p-values", False)
            o.int(c[2], "B", "Replications", 199, 99, 2000, off=not o.val["boot"])
            o.int(c[3], "seed", "Random seed", 1, 0, 10 ** 6, off=not o.val["boot"])

    def go_(cb):
        x = o.val
        if not x["tests"]:
            raise ModelError("Choose at least one test.")
        L, R, n = series_data(p, v, x["how"], 22), [], len(v) * len(x["tests"])
        for i, (s, y, t) in enumerate(L):
            for j, k in enumerate(x["tests"]):
                a, r = i * len(x["tests"]) + j, _nonlin(y, k, x)
                if x["boot"]:
                    r = _bootall(lambda z: [_nonlin(z, k, x)["stat"]], [r], y, x["B"], x["seed"], lambda u: cb((a + u) / n))[0]
                R.append((s, r, t))
                cb((a + 1) / n)
        return dict(R=R, L=L)
    r = run(o, go_, "Run the tests")
    if not r:
        return
    x, rows, L = r["val"], r["out"]["R"], r["out"]["L"]
    R = report(o, r, "Nonlinear unit-root tests")
    t = st.tabs(["Tests", "Asymmetry and thresholds", "Transitions", "Speed of adjustment"])
    with t[0]:
        show_tests(R, rows, "Nonlinear unit-root tests", "Critical values without a source come from simulations for this sample size.", src=False)
        ratio(R, rows)
    with t[1]:
        w = [(s, q["name"], q["extra"].get("th"), *(q["extra"]["b"][:2] if q["extra"].get("b") is not None and "TAR" in q["name"] else (np.nan, np.nan)), q["extra"]["sym"][0], pval(q["extra"]["sym"][1])) for s, q, _ in rows if "sym" in q["extra"]]
        if w:
            R.table(pd.DataFrame(w, columns=["Series", "Test", "Threshold", "ρ above", "ρ below", "F, symmetry", "p-value"]), "Is the adjustment symmetric?", "Read this only when the unit root is rejected.")
        else:
            st.info("Choose a TAR, M-TAR or Sollis test to see its symmetry test.")
        for s, q, _ in rows:
            if "path2" in q["extra"]:
                R.fig(pl.lines(q["extra"]["path2"][0], [q["extra"]["path2"][1]], ["Wald"], "Wald statistic", "Width of the band"), f"{s}: Wald statistic by threshold")
    with t[2]:
        I = [(f"{s}: {q['name']}", next(y for n, y, _ in L if n == s), c, q["extra"]["fitv"], [c[min(int(m * len(c)), len(c) - 1)] for m in q["extra"]["mid"]]) for s, q, c in rows if "fitv" in q["extra"]]
        u = [a for i, a in enumerate(I) if not any(np.shape(a[3]) == np.shape(b[3]) and np.allclose(a[3], b[3]) for b in I[:i])]
        if u:
            R.fig(level_fig(p, u[:9]), "Smooth transitions of the trend", "Dashed: the middle of the transition.")
            R.table(pd.DataFrame([(s, q["name"], dates(p, c, [int(m * len(c)) for m in q["extra"]["mid"]]), ", ".join(cell(a, 3) for a in q["extra"]["speed"])) for s, q, c in rows if "fitv" in q["extra"]], columns=["Series", "Test", "Middle of the transition", "Speed"]), "Estimated transitions")
        else:
            st.info("Choose a test with a smooth transition of the trend.")
    with t[3]:
        I, N = [], []
        for s, y, c in L:                                   # change per period implied by the ESTAR regression and by the linear one
            z = ur.dem(y, x["det"]) / np.std(ur.dem(y, x["det"]))
            g = np.linspace(z.min(), z.max(), 80)
            _, r3 = urnl.nlstat(z, "kss", x["pmax"], ur.IC[x["ic"]], x["common"])
            _, r1 = urnl.nlstat(z, "adf", x["pmax"], ur.IC[x["ic"]], x["common"])
            I.append((g, r3[0][0] * g ** 3, r1[0][0] * g))
            N.append(s)
        f = pl.panels([i[0] for i in I], [i[1] for i in I], N, "Expected change", "Distance from equilibrium, standard deviations")
        nc = min(3, len(N))
        for j, i in enumerate(I):
            f.add_scatter(x=i[0], y=i[2], mode="lines", line=dict(color=pl.main()[2], width=1.8, dash="dash"), name="Linear adjustment", showlegend=j == 0, row=j // nc + 1, col=j % nc + 1)
        f.data[0].update(name="ESTAR adjustment", showlegend=True)
        R.fig(pl.finish(f, f.layout.height + 40, True), "Adjustment towards equilibrium", "The nonlinear curve is flat near zero, so small deviations hardly correct, and steep far away.")
    R.export()
