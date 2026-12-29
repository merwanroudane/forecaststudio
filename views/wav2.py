"""Variance and correlation by scale, denoising and packets, scaling and long memory."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from scipy import stats
from engine import wave as W
from engine.base import ModelError
from engine.lsq import LS
from ui import plots as pl
from ui.colors import CAT
from ui.kit import Opt, header, panel, report, run
from ui.report import cell, pval
from . import wavkit as K
from .common import star
from .regkit import STARS
from .wavkit import ST

BLUE = "#0072bd"


def _family(o, p, c1, c2, n, index=0):
    w = o.sel(c1, "w", "Wavelet", W.FAM, index=index, help="Symlet 4, also called LA8, is the usual choice for economic series.")
    m = W.maxlevel(n, w)
    o.int(c2, "J", "Levels", min(5, m), 1, max(1, min(m + 2, int(np.log2(n)))), help=f"Up to {m} levels keep coefficients that are free of the ends of the sample.")


def _own(p, x):
    return K.unit(p, x)


def _unit(o, c, p):
    if p.per > 1:
        o.sel(c, "unit", "Cycles measured in", {"y": "Years", "p": K.UN.get(p.freq, "periods").capitalize()}, index=1)
    else:
        o.val["unit"] = "p"


# ================================================================ variance and correlation by scale
def page_wmod():
    header("Variance and correlation by scale", "stacked_line_chart", "Splits each series into components by length of cycle that add up to it, and compares them: variance, change of variance, correlation, cross-correlation, multiple correlation, correlation over time and regression, one result for each scale.",
           "Percival and Walden (2000); Whitcher, Guttorp and Percival (2000); Whitcher et al. (2002); Fernández-Macho (2012, 2018)")
    p = panel()
    o = Opt("wmod", p)
    with st.container(border=True, key="opt_wmod"):
        c = st.columns([3.4, 2.2])
        vs = o.multi(c[0], "vars", "Series, the first one is explained in the regressions", p.vars, p.vars[:3], mx=8)
        K.howsel(o, c[1])
        if not vs:
            st.warning("Choose at least one series.")
            st.stop()
        n = len(p.span(vs)) - 1
        c = st.columns([1.6, 1, 1.4, 1.2, 1.2, 1.4])
        _family(o, p, c[0], c[1], n)
        _unit(o, c[2], p)
        o.sel(c[3], "level", "Confidence", {.95: "95%", .9: "90%", .99: "99%"})
        o.int(c[4], "H", "Largest lead and lag", min(12, max(3, n // 8)), 1, 60)
        o.int(c[5], "win", "Window over time", min(60, max(12, n // 5)), 8, 400, help="Periods of the Gaussian window of the local correlation; its standard deviation is a quarter of this number.")
        c = st.columns([2, 2, 2])
        o.sel(c[0], "ci", "Intervals of the variances", {"chi": "Chi-squared, from the number of scales", "norm": "Normal, from the spectrum of the squares"})
        o.sel(c[1], "vce", "Standard errors of the regressions", {"hac": "Robust to autocorrelation (Newey-West)", "ols": "Ordinary"})

    def go_(cb):
        x = o.val
        vs = list(x["vars"])
        D, t, N = K.ready(p, vs, x)
        w, J = x["w"], x["J"]
        L = len(W.filters(w)[0])
        if len(D) - (2 ** J - 1) * (L - 1) < 2:
            raise ModelError(f"{len(D)} periods are too few for {J} levels with this wavelet: no coefficient at the last level is free of the ends. Use at most {W.maxlevel(len(D), w)} levels or a shorter wavelet.")
        C = W.modwt(D, w, J)
        z = dict(D=D, t=t, N=N, C=C, M=W.mra(C, w), v=W.wvar(C, w, J, x["level"], x["ci"]), hom=W.homog(C, w, J))
        k = len(vs)
        if k > 1:
            z["r"] = W.wcor(C, w, J, x["level"])
            z["cc"] = {(i, j): W.wccf(C, w, J, i, j, x["H"]) for i in range(k) for j in range(i + 1, k)}
            z["loc"] = {(i, j): W.local(C[:, :, [i, j]], w, J, x["win"]) for i in range(k) for j in range(i + 1, k)}
            z["reg"] = []
            for j in range(-1, J + 1):
                A = D if j < 0 else z["M"][j]
                try:
                    z["reg"].append(LS(A[:, 0], np.column_stack([A[:, 1:], np.ones(len(A))]) if j < 0 or j == J else A[:, 1:], N[1:] + (["Constant"] if j < 0 or j == J else []), x["vce"]))
                except ModelError:
                    z["reg"].append(None)
        if k > 2:
            z["mu"] = [W.multi(a) for a, _ in z["r"]]
            z["mc"], z["mw"] = W.multiccf(C, w, J, x["H"])
            z["ml"] = W.local(C, w, J, x["win"], True)
        return z
    r = run(o, go_, "Compute by scale")
    if not r:
        return
    z, x = r["out"], r["val"]
    N, D, J, k = z["N"], z["D"], x["J"], len(z["N"])
    u, un = _own(p, x)
    S = K.scales(J, u, un)
    tm, lab = p.time(z["t"]), [p.tlab(a) for a in z["t"]]
    n = len(D)
    R = report(o, r, "Variance and correlation by scale")
    R.cards({"Periods": str(n), "Series": str(k), "Wavelet": W.FAM[x["w"]], "Levels": str(J), "Largest gap in the sum of the components": f"{np.abs(z['M'].sum(0) - D).max():.1e}"})
    K.sample(R, n)
    lv = f"{100 * x['level']:g}%"
    T = ["Decomposition", "Variance", "Change of variance"] + (["Correlation", "Leads and lags", "Over time", "Regression by scale"] if k > 1 else []) + (["Multiple correlation"] if k > 2 else [])
    H = dict(zip(T, st.tabs(T)))
    pick = lambda key, lab="Series": st.selectbox(lab, list(range(k)), format_func=lambda i: N[i], key=o.k(key), persist_state=ST) if k > 1 else 0
    pairs = [(i, j) for i in range(k) for j in range(i + 1, k)]

    def pickp(key):
        g = st.selectbox("Pair", pairs, format_func=lambda a: f"{N[a[0]]} and {N[a[1]]}", key=o.k(key), persist_state=ST) if len(pairs) > 1 else pairs[0]
        return g if g in pairs else pairs[0]
    with H["Decomposition"]:
        i = pick("i1")
        i = i if i < k else 0
        f = pl.grid(J + 2, 1, [N[i]] + [f"D{j + 1}: {S[j]}" for j in range(J)] + [f"S{J}: {S[J]}"])
        for j, y in enumerate([D[:, i]] + list(z["M"][:, :, i])):
            f.add_scatter(x=tm, y=y, mode="lines", line=dict(color="#333" if j == 0 else "#d95319" if j == J + 1 else BLUE, width=1.7), row=j + 1, col=1, showlegend=False)
        C = [f"D{j + 1}" for j in range(J)] + [f"S{J}"]
        R.fig(pl.finish(f, 90 + 112 * (J + 2)), f"Multiresolution analysis: {N[i]}", "The details and the smooth add up to the series.", data=pd.DataFrame(np.column_stack([D[:, i], z["M"][:, :, i].T]), columns=["Series"] + C).assign(Date=lab)[["Date", "Series"] + C])
        e = np.array([[np.sum((z["C"][j][:, a] - (D[:, a].mean() if j == J else 0)) ** 2) for a in range(k)] for j in range(J + 1)])
        e = e / e.sum(0)
        R.table(pd.DataFrame(e, columns=N).assign(Scale=S)[["Scale"] + N], "Share of the energy at each scale", "Energy of the coefficients over the energy of the series around its mean.")
        f = go.Figure()
        for j in range(J + 1):
            f.add_bar(x=N, y=100 * e[j], name=S[j], marker=dict(color=CAT[j % len(CAT)], line=dict(color="white", width=1)))
        f.update_layout(barmode="stack")
        f.update_yaxes(title_text="Share, %")
        R.fig(pl.finish(f, 380, True, False), "Energy by scale")
    with H["Variance"]:
        i = pick("i2")
        i = i if i < k else 0
        R.fig(K.errbars(z["v"][:, i], S, "", "Variance"), f"Wavelet variance by scale: {N[i]}", f"Crosses: estimates without the coefficients that touch the ends. Bars: {lv} intervals.")
        if k > 1:
            f = go.Figure()
            for a in range(k):
                f.add_scatter(x=S, y=z["v"][:, a, 0] / D[:, a].var(), mode="lines+markers", name=N[a], line=dict(color=CAT[a % len(CAT)], width=2.2), marker=dict(size=8))
            f.update_yaxes(title_text="Variance over total variance")
            R.fig(pl.finish(f, 360, True, False), "Variance by scale, all series")
        d = pd.DataFrame([{"Series": N[a], "Scale": S[j], "Variance": z["v"][j, a, 0], "Lower": z["v"][j, a, 1], "Upper": z["v"][j, a, 2], "Coefficients": n - (2 ** min(j + 1, J) - 1) * (len(W.filters(x["w"])[0]) - 1)} for a in range(k) for j in range(J + 1)])
        R.table(d, "Wavelet variances", f"{lv} intervals.")
    with H["Change of variance"]:
        d = pd.DataFrame([{"Series": N[a], "Scale": S[j], "Statistic": z["hom"][j][a][0], "p-value": z["hom"][j][a][1], "Most likely date": lab[min(z["hom"][j][a][2], n - 1)] if np.isfinite(z["hom"][j][a][0]) else "–"} for a in range(k) for j in range(J)])
        s = d.astype(object)
        s["Statistic"] = [cell(a, 3) + star(b) for a, b in zip(d["Statistic"], d["p-value"])]
        s["p-value"] = [pval(b) for b in d["p-value"]]
        R.table(s, "Is the variance constant at each scale?", "Null hypothesis: constant variance. Largest distance between the cumulated squares and a straight line, computed on coefficients that are nearly independent. " + STARS + " A dash: too few coefficients at that scale.", numbers=d)
        i = pick("i3")
        i = i if i < k else 0
        q = [z["hom"][j][i][3] for j in range(J)]
        g = [j for j in range(J) if len(q[j]) > 1]
        if g:
            R.fig(pl.panels([tm[n - len(q[j]):] for j in g], [q[j] for j in g], [S[j] for j in g], "Distance", nc=2), f"Cumulated squares against a straight line: {N[i]}", "The largest distance marks the likely date of the change. Rising: more variance than on average.")
    if k > 1:
        Rm = [a for a, _ in z["r"]]
        Ne = [b for _, b in z["r"]]
        with H["Correlation"]:
            i, j = pickp("p1")
            v = np.array([[Rm[a][i, j], *W.fisher(Rm[a][i, j], Ne[a], x["level"])[:2]] for a in range(J + 1)])
            R.fig(K.errbars(v, S, "", "Correlation coefficient", True, rng=[-1.05, 1.05]), f"Correlation by scale: {N[i]} and {N[j]}", f"Bars: {lv} intervals of Fisher's transformation.")
            d = []
            for a, b in pairs:
                for s_ in range(J + 1):
                    lo, hi, pv = W.fisher(Rm[s_][a, b], Ne[s_], x["level"])
                    d.append({"Pair": f"{N[a]}, {N[b]}", "Scale": S[s_], "Correlation": Rm[s_][a, b], "Lower": lo, "Upper": hi, "p-value": pv})
                q = np.corrcoef(D[:, a], D[:, b])[0, 1]
                lo, hi, pv = W.fisher(q, n, x["level"])
                d.append({"Pair": f"{N[a]}, {N[b]}", "Scale": "All cycles together", "Correlation": q, "Lower": lo, "Upper": hi, "p-value": pv})
            d = pd.DataFrame(d)
            s = d.astype(object)
            s["Correlation"] = [cell(a, 3) + star(b) for a, b in zip(d["Correlation"], d["p-value"])]
            s["Lower"], s["Upper"], s["p-value"] = d["Lower"].map(lambda a: cell(a, 3)), d["Upper"].map(lambda a: cell(a, 3)), d["p-value"].map(pval)
            R.table(s, "Correlations by scale", STARS + " At scale j about T/2ʲ coefficients count as independent, so the intervals widen quickly.", numbers=d)
            if len(pairs) > 1:
                A = np.array([[Rm[s_][a, b] for s_ in range(J + 1)] for a, b in pairs])
                R.fig(pl.heat(A, S, [f"{N[a]}, {N[b]}" for a, b in pairs], "Correlation", -1, 1, xtitle="Scale"), "Correlation of every pair by scale")
        with H["Leads and lags"]:
            g = pickp("p2")
            h = np.arange(-x["H"], x["H"] + 1)
            Z = z["cc"][g]
            i, j = g
            f = pl.panels(h, Z, S, "Correlation", "Lead of " + N[i], nc=2, h=215)
            for a in range(J + 1):
                if np.isfinite(Z[a]).any():
                    lim = np.tanh(stats.norm.ppf(.5 + x["level"] / 2) / np.sqrt(max(Ne[a] - 3, .5)))
                    for s_ in (-lim, lim):
                        f.add_hline(y=s_, line=dict(color="red", width=1.4, dash="dash"), row=a // 2 + 1, col=a % min(2, J + 1) + 1)
            f.update_yaxes(range=[-1.02, 1.02])
            R.fig(f, f"Cross-correlation by scale: {N[i]} and {N[j]}", f"Right of zero: {N[i]} moves first. Left of zero: {N[j]} moves first. Red dashes: {lv} limits of no correlation.", data=pd.DataFrame(Z.T, columns=S).assign(Lead=h)[["Lead"] + S])
            R.fig(pl.heat(Z, [str(a) for a in h], S, "Correlation", -1, 1, text=False, xtitle="Lead of " + N[i]), "Cross-correlation by scale: map")
            d = []
            for q in pairs:
                for a in range(J + 1):
                    if np.isfinite(z["cc"][q][a]).any():
                        m = int(np.nanargmax(np.abs(z["cc"][q][a])))
                        d.append({"Pair": f"{N[q[0]]}, {N[q[1]]}", "Scale": S[a], "At lead 0": z["cc"][q][a][x["H"]], "Strongest": z["cc"][q][a][m], "Lead of the first": int(h[m]), "Who moves first": N[q[0]] if h[m] > 0 else N[q[1]] if h[m] < 0 else "Neither"})
            R.table(pd.DataFrame(d), "Strongest correlation at each scale")
        with H["Over time"]:
            i, j = pickp("p3")
            Z, ne = z["loc"][(i, j)]
            with np.errstate(all="ignore"):
                lim = np.tanh(stats.norm.ppf(.5 + x["level"] / 2) / np.sqrt(np.maximum(ne - 3, .25)))
            f = go.Figure(go.Heatmap(z=Z, x=tm, y=S, colorscale=pl.scale(), zmin=-1, zmax=1, colorbar=dict(title=dict(text="Correlation", side="right"), thickness=16), hovertemplate="%{x}<br>%{y}<br>%{z:.3f}<extra></extra>"))
            R.fig(pl.finish(f, 380, unified=False), f"Correlation over time and scale: {N[i]} and {N[j]}", "Gaussian window around each date, on the components of the decomposition.", data=pd.DataFrame(Z.T, columns=S).assign(Date=lab)[["Date"] + S])
            bd = []
            for a in range(J + 1):
                s_ = 1 / np.sqrt(np.maximum(ne[a] - 3, .25))
                y = np.arctanh(np.clip(Z[a], -.9999, .9999))
                q = stats.norm.ppf(.5 + x["level"] / 2)
                bd.append((np.tanh(y - q * s_), np.tanh(y + q * s_)))
            f = pl.panels(tm, Z, S, "Correlation", bands=bd, nc=2, h=215)
            f.update_yaxes(range=[-1.02, 1.02])
            R.fig(f, "The same paths with intervals", f"{lv} intervals.")
            R.table(pd.DataFrame([{"Scale": S[a], "Average": Z[a].mean(), "Lowest": Z[a].min(), "Date of the lowest": lab[int(np.argmin(Z[a]))], "Highest": Z[a].max(), "Date of the highest": lab[int(np.argmax(Z[a]))], "Significant part": float((np.abs(Z[a]) > lim[a]).mean())} for a in range(J + 1)]), "Summary of the paths")
        with H["Regression by scale"]:
            nm = ["Series as they are"] + S
            f = pl.grid(1, k - 1, [N[a] for a in range(1, k)])
            q = stats.norm.ppf(.5 + x["level"] / 2)
            for a in range(k - 1):
                g = [m for m in range(J + 2) if z["reg"][m] is not None]
                b, s_ = np.array([z["reg"][m].b[a] for m in g]), np.array([z["reg"][m].se[a] for m in g])
                f.add_scatter(x=[nm[m] for m in g], y=b, mode="markers", marker=dict(size=10, color=[("#d95319" if m == 0 else BLUE) for m in g]), error_y=dict(type="data", array=q * s_, color="#667", thickness=1.4), row=1, col=a + 1, showlegend=False)
                f.add_hline(y=0, line=dict(color="red", width=1.6, dash="dash"), row=1, col=a + 1)
            f.update_yaxes(title_text="Coefficient", col=1)
            R.fig(pl.finish(f, 420, unified=False), f"Effect on {N[0]} at each scale", f"Orange: regression without separating the scales. Bars: {lv} intervals.")
            d = pd.DataFrame([{"Scale": nm[m], **{e: v for a in range(k - 1) for e, v in ((N[a + 1], G.b[a]), (f"SE, {N[a + 1]}", G.se[a]), (f"p-value, {N[a + 1]}", G.p[a]))}, "R²": 1 - G.ssr / max(((G.y - (G.y.mean() if m in (0, J + 1) else 0)) ** 2).sum(), 1e-300)} for m, G in enumerate(z["reg"]) if G is not None])
            s = d.astype(object)
            for a in range(1, k):
                s[N[a]] = [cell(b, 4) + star(q) for b, q in zip(d[N[a]], d[f"p-value, {N[a]}"])]
                s[f"p-value, {N[a]}"] = d[f"p-value, {N[a]}"].map(pval)
            R.table(s, f"Regression of {N[0]} at each scale", STARS + " Each row uses the components of one scale. At long scales the components are very smooth, so the standard errors are only a guide.", numbers=d)
    if k > 2:
        with H["Multiple correlation"]:
            v = []
            for a, (m, w_) in enumerate(z["mu"]):
                lo, hi, _ = W.fisher(m, Ne[a], x["level"])
                v.append([m, max(lo, 0) if np.isfinite(lo) else np.nan, hi])
            v = np.array(v)
            R.fig(K.errbars(v, S, "", "Multiple correlation", rng=[0, 1.05]), "Multiple correlation of all the series by scale", "Square root of the R² of the regression, at each scale, of the series that the others explain best.")
            R.table(pd.DataFrame([{"Scale": S[a], "Multiple correlation": v[a, 0], "Lower": v[a, 1], "Upper": v[a, 2], "Best explained series": N[z["mu"][a][1]]} for a in range(J + 1)]), "Multiple correlation by scale", f"{lv} intervals.")
            h = np.arange(-x["H"], x["H"] + 1)
            R.fig(pl.heat(z["mc"], [str(a) for a in h], [f"{S[a]} ({N[z['mw'][a]]})" for a in range(J + 1)], "Correlation", 0, 1, text=False, xtitle="Lead of the series in brackets"), "Multiple cross-correlation", "In brackets, the series that the others explain best. Right of zero it moves before the others.")
            Z = z["ml"][0]
            f = go.Figure(go.Heatmap(z=Z, x=tm, y=S, colorscale=pl.scale(), zmin=0, zmax=1, colorbar=dict(title=dict(text="Correlation", side="right"), thickness=16)))
            R.fig(pl.finish(f, 380, unified=False), "Multiple correlation over time and scale", "Local multiple correlation of Fernández-Macho (2018), Gaussian window.", data=pd.DataFrame(Z.T, columns=S).assign(Date=lab)[["Date"] + S])


# ================================================================ denoising and packets
def page_wden():
    header("Wavelet denoising and packets", "auto_fix_high", "Separates the signal of a series from its noise with eleven versions of the threshold rules, and shows how its energy is spread over equal bands of frequency with maximal overlap packets.",
           "Donoho and Johnstone (1994, 1995); Johnstone and Silverman (2005); Abramovich et al. (2006); Cai (1999); Walden and Contreras Cristan (1998)")
    p = panel()
    o = Opt("wden", p)
    F = {a: b for a, b in W.FAM.items() if a != "fk8"}
    with st.container(border=True, key="opt_wden"):
        c = st.columns([1.6, 2.2, 1.8, 1.2])
        v = o.sel(c[0], "v", "Series", p.vars)
        K.howsel(o, c[1], 1)
        w = o.sel(c[2], "w", "Wavelet", F)
        n = len(p.span([v]))
        o.int(c[3], "J", "Levels", max(1, min(5, int(np.log2(n / 7)))), 1, max(1, int(np.log2(n)) - 1))
        c = st.columns([2, 1.8, 2, 1.8])
        h = o.sel(c[0], "how2", "Threshold", W.THR)
        o.sel(c[1], "rule", "Rule", {"soft": "Soft", "hard": "Hard", "garrote": "Garrote"}, off=h in ("bayes", "block"), help="Soft pulls every coefficient toward zero, hard keeps the large ones as they are, garrote is in between. The Bayes and block methods have their own rule.")
        o.sel(c[2], "nz", "Noise", {"one": "The same at all levels", "lev": "One variance at each level"})
        o.tog(c[3], "sh", "Average over starting points", False, help="Removes artefacts near jumps (Coifman and Donoho 1995). Slower.")
        c = st.columns([1.2, 1.6, 3])
        o.int(c[0], "Jp", "Packet levels", max(1, min(4, int(np.log2(n / 7)))), 1, 6)
        _unit(o, c[1], p)

    def go_(cb):
        x = o.val
        D, t, N = K.ready(p, [x["v"]], x)
        y = D[:, 0]
        z = dict(y=y, t=t, N=N[0], all={})
        lv = x["nz"] == "lev"
        for m in W.THR:
            for q in (("soft",) if m in ("bayes", "block") else ("soft", "hard", "garrote")):
                z["all"][(m, q)] = W.denoise(y, x["w"], x["J"], m, q, lv)[0]
        q = x["rule"] if x["how2"] not in ("bayes", "block") else "soft"
        z["d"], z["s"] = W.denoise(y, x["w"], x["J"], x["how2"], q, lv, x["sh"])
        z["sel"] = (x["how2"], q)
        z["P"] = W.packets(y - y.mean(), "sym4", x["Jp"])
        import pywt
        z["c0"], z["c1"] = pywt.wavedec(y, x["w"], "symmetric", x["J"]), pywt.wavedec(z["d"], x["w"], "symmetric", x["J"])
        return z
    r = run(o, go_, "Remove the noise")
    if not r:
        return
    z, x = r["out"], r["val"]
    R = report(o, r, "Wavelet denoising")
    y, d, nm = z["y"], z["d"], z["N"]
    n = len(y)
    u, un = _own(p, x)
    tm, lab = p.time(z["t"]), [p.tlab(a) for a in z["t"]]
    e = y - d
    snr = lambda a: 10 * np.log10(np.var(a) / max(np.var(y - a), 1e-300))
    lb = lambda e: _lb(e, min(10, n // 5))
    R.cards({"Series": nm, "Periods": str(n), "Noise, standard deviation": cell(z["s"], 4), "Variance kept": f"{100 * (1 - np.var(e) / np.var(y)):.1f}%", "Signal over noise": f"{snr(d):.1f} dB"})
    T = ["Signal and noise", "Methods compared", "Coefficients", "Packets"]
    H = dict(zip(T, st.tabs(T)))
    name = lambda k: W.THR[k[0]] + ("" if k[0] in ("bayes", "block") else f", {k[1]}")
    with H["Signal and noise"]:
        f = go.Figure()
        f.add_scatter(x=tm, y=y, mode="lines", name="Series", line=dict(color="#9aa3b2", width=1.6))
        f.add_scatter(x=tm, y=d, mode="lines", name="Without noise", line=dict(color="#d95319", width=2.6))
        f.update_yaxes(title_text=nm)
        R.fig(pl.finish(f, 430, True), f"Original and denoised: {nm}", name(z["sel"]) + ".", data=pd.DataFrame({"Date": lab, "Series": y, "Without noise": d, "Noise": e}))
        R.fig(pl.lines(tm, [e], ["Noise"], "Noise", colors=[BLUE], zero=True, height=260), "The part removed")
        k = min(24, n // 3)
        ac = np.array([1. if j == 0 else np.corrcoef(e[j:], e[:-j])[0, 1] for j in range(1, k + 1)]) if np.ptp(e) > 0 else np.zeros(k)
        f = pl.bars(list(range(1, k + 1)), [ac], "Autocorrelation", "Lag", colors=[BLUE])
        for s in (-1.96, 1.96):
            f.add_hline(y=s / np.sqrt(n), line=dict(color="red", dash="dash", width=1.4))
        R.fig(f, "Autocorrelations of the part removed", "Pure noise stays between the red lines. If it does not, the rule removed part of the signal.")
    with H["Methods compared"]:
        q = []
        for k_, a in z["all"].items():
            ee = y - a
            s_, pv = lb(ee)
            q.append({"Method": name(k_), "Standard deviation of the part removed": ee.std(), "Variance kept": 1 - ee.var() / y.var(), "Signal over noise, dB": snr(a), "Roughness against the series": np.sum(np.diff(a, 2) ** 2) / np.sum(np.diff(y, 2) ** 2), "Ljung-Box of the part removed": s_, "p-value": pv})
        R.table(pd.DataFrame(q), "All the rules on this series", "Good denoising gives a small roughness and a removed part without autocorrelation (large p-value). The averaging over starting points is not used here.")
        g = st.multiselect("Rules drawn", list(z["all"]), [("bayes", "soft"), ("univ", "soft"), ("sure", "soft"), ("block", "soft")], format_func=name, key=o.k("g"), persist_state=ST)
        if g:
            R.fig(pl.lines(tm, [y] + [z["all"][a] for a in g], ["Series"] + [name(a) for a in g], nm, colors=["#b9c0cc"] + list(CAT)), "Denoised series compared")
    with H["Coefficients"]:
        J = x["J"]
        f = pl.grid(J, 1, [f"Level {j}: {a}" for j, a in zip(range(1, J + 1), K.scales(J, u, un, False))])
        q = []
        for j in range(1, J + 1):
            a, b = z["c0"][-j], z["c1"][-j]
            pos = tm[np.clip(((np.arange(len(a)) + .5) / len(a) * n).astype(int), 0, n - 1)]
            f.add_scatter(x=pos, y=a, mode="markers", marker=dict(color="#b9c0cc", size=6), name="Before", showlegend=j == 1, row=j, col=1)
            f.add_scatter(x=pos, y=b, mode="markers", marker=dict(color="#d95319", size=5), name="After", showlegend=j == 1, row=j, col=1)
            q.append({"Level": j, "Cycles": K.scales(J, u, un, False)[j - 1], "Coefficients": len(a), "Left after the rule": int((np.abs(b) > 1e-6 * z["s"]).sum()), "Energy kept": (b @ b) / max(a @ a, 1e-300)})
        R.fig(pl.finish(f, 100 + 130 * J, True), "Coefficients before and after the rule")
        R.table(pd.DataFrame(q), "What each level keeps", "The coefficients after the rule are those of the denoised series.")
    with H["Packets"]:
        A, fr, sh = z["P"]
        Jp = x["Jp"]
        yy = fr * u
        f = go.Figure(go.Heatmap(z=np.abs(A), x=tm, y=yy, colorscale=pl.scale(), zmin=0, zmax=np.quantile(np.abs(A), .995), colorbar=dict(title=dict(text="Magnitude", side="right"), thickness=16)))
        f.update_yaxes(title_text=f"Frequency (cycles per {un[:-1]})", showgrid=False)
        R.fig(pl.finish(f, 440, unified=False), f"Wavelet packets: {nm}", "Each row is one of the bands of frequency of the same width at the last level.")
        d = pd.DataFrame({"Band": np.arange(1, len(fr) + 1), "Lowest frequency": (fr - fr[0]) * u, "Highest frequency": (fr + fr[0]) * u, f"Cycles, {un}": [f"{1 / (a + fr[0]) / u:.3g} to {1 / (a - fr[0]) / u:.3g}" if a > 1.5 * fr[0] else f"over {1 / (a + fr[0]) / u:.3g}" for a in fr], "Share of the energy": sh})
        R.fig(pl.bars([f"{a * u:.3g}" for a in fr], [100 * sh], "Share of the energy, %", f"Frequency (cycles per {un[:-1]})", colors=[BLUE]), "Energy of each band")
        en = -np.sum(sh[sh > 0] * np.log(sh[sh > 0])) / np.log(len(sh))
        R.table(d, "Energy by band", f"Entropy of the shares: {en:.3f}. One: energy spread evenly, as in white noise. Near zero: energy in a single band.")


def _lb(e, m):
    n = len(e)
    if np.ptp(e) < 1e-12:
        return np.nan, np.nan
    e = e - e.mean()
    q = n * (n + 2) * sum(((e[j:] @ e[:-j]) / (e @ e)) ** 2 / (n - j) for j in range(1, m + 1))
    return q, float(stats.chi2.sf(q, m))


# ================================================================ scaling
def page_wsca():
    header("Scaling and long memory", "timeline", "How the size of the fluctuations grows with the length of the cycle: memory parameter from the wavelet variances, detrended fluctuation analysis, and the multifractal spectrum with a comparison against shuffled and Gaussian series.",
           "Abry and Veitch (1998); Peng et al. (1994); Kantelhardt et al. (2002); Percival and Walden (2000)")
    p = panel()
    o = Opt("wsca", p)
    with st.container(border=True, key="opt_wsca"):
        c = st.columns([3, 2.4, 1.6])
        vs = o.multi(c[0], "vars", "Series", p.vars, p.vars[:3], mx=8)
        K.howsel(o, c[1])
        if not vs:
            st.warning("Choose at least one series.")
            st.stop()
        n = len(p.span(vs)) - 1
        o.sel(c[2], "w", "Wavelet", W.FAM)
        c = st.columns([1, 1.3, 1.3, 1.2, 1])
        o.int(c[0], "J", "Levels", min(6, W.maxlevel(n, o.val["w"])), 2, max(2, W.maxlevel(n, o.val["w"])))
        o.sel(c[1], "deg", "Trend inside the windows", {1: "Line", 2: "Parabola", 3: "Cubic"})
        o.num(c[2], "q", "Largest moment", 4., 1., 8., step=1., help="The multifractal analysis uses the moments from −q to q.")
        o.int(c[3], "B", "Shuffled series", 100, 20, 1000, step=20)
        o.int(c[4], "seed", "Random seed", 1, 0, 10 ** 6)

    def go_(cb):
        x = o.val
        D, t, N = K.ready(p, list(x["vars"]), x, 24)
        J = x["J"]
        C = W.modwt(D, x["w"], J)
        v = W.wvar(C, x["w"], J)
        qs = np.unique(np.r_[np.arange(-x["q"], x["q"] + .01, .5)])
        rng = np.random.default_rng(x["seed"])
        out = []
        for i in range(D.shape[1]):
            y = D[:, i]
            m = W.multifractal(y, qs, x["deg"])
            wd = lambda m: float(m["alpha"].max() - m["alpha"].min())
            S = [W.multifractal(rng.permutation(y), qs, x["deg"]) for _ in range(x["B"])]
            A = np.abs(np.fft.rfft(y - y.mean()))
            G = []
            srt = np.sort(stats.norm.ppf((np.argsort(np.argsort(y)) + .5) / len(y)))
            for _ in range(x["B"]):
                e = np.fft.irfft(A * np.exp(1j * rng.uniform(0, 2 * np.pi, len(A))), len(y))
                G.append(W.multifractal(e, qs, x["deg"]))
            q2 = int(np.argmin(np.abs(qs - 2)))
            out.append(dict(m=m, w=wd(m), v=v[:, i], sl=W.slope(v[:, i], J, len(y), x["w"]), h2=m["h"][q2], s2=m["se"][q2], q2=q2, sw=np.array([wd(a) for a in S]), gw=np.array([wd(a) for a in G]),
                            sh=np.array([a["h"] for a in S]), gh=np.array([a["h"] for a in G]), s2b=np.array([a["h"][q2] for a in S])))
            cb((i + 1) / D.shape[1])
        return dict(o=out, qs=qs, t=t, N=N, n=len(D))
    r = run(o, go_, "Measure the scaling")
    if not r:
        return
    z, x = r["out"], r["val"]
    R = report(o, r, "Scaling and long memory")
    N, qs, Q = z["N"], z["qs"], z["o"]
    J = x["J"]
    K.sample(R, z["n"])
    rd = lambda h: "Reverts to its mean faster than noise" if h < .45 else "Close to noise without memory" if h < .55 else "Long memory" if h < 1 else "Not stationary"
    d = pd.DataFrame([{"Series": N[i], "d, wavelets": a["sl"][0], "Standard error": a["sl"][1], "p-value of d = 0": 2 * stats.norm.sf(abs(a["sl"][0]) / a["sl"][1]), "Hurst exponent": a["h2"], "Shuffled, 2.5%": np.quantile(a["s2b"], .025), "Shuffled, 97.5%": np.quantile(a["s2b"], .975), "d from Hurst": a["h2"] - .5, "Width of the spectrum": a["w"], "p-value, no multifractality": (1 + (a["sw"] >= a["w"]).sum()) / (len(a["sw"]) + 1), "Reading": rd(a["h2"])} for i, a in enumerate(Q)])
    R.cards({"Series": str(len(N)), "Periods": str(z["n"]), "Long memory by the Hurst exponent": str(sum(a["h2"] > np.quantile(a["s2b"], .975) for a in Q)), "Multifractal at 5%": str(int((d["p-value, no multifractality"] < .05).sum()))})
    T = ["Memory", "Wavelet variances", "Fluctuations", "Multifractal", "Sources"]
    H = dict(zip(T, st.tabs(T)))
    i = st.session_state.get(o.k("i"), 0)
    with H["Memory"]:
        R.table(d[["Series", "d, wavelets", "Standard error", "p-value of d = 0", "Hurst exponent", "Shuffled, 2.5%", "Shuffled, 97.5%", "Reading"]], "Memory of each series", "d is 0 for short memory, between 0 and 0.5 for stationary long memory, 1 for a unit root. The Hurst exponent is 0.5 without memory; less 0.5 it is another estimate of d. The shuffled series have the same values in random order, so their exponents show what chance alone gives.")
        f = go.Figure()
        f.add_scatter(x=N, y=[a["sl"][0] for a in Q], mode="markers", name="Wavelets", marker=dict(size=11, color=BLUE), error_y=dict(type="data", array=[1.96 * a["sl"][1] for a in Q], color=BLUE))
        f.add_scatter(x=N, y=[a["h2"] - .5 for a in Q], mode="markers", name="Fluctuation analysis", marker=dict(size=11, symbol="diamond", color="#d95319"), error_y=dict(type="data", array=[1.96 * a["s2"] for a in Q], color="#d95319"))
        f.add_hline(y=0, line=dict(color="red", dash="dash", width=1.6))
        f.update_yaxes(title_text="Memory parameter d")
        R.fig(pl.finish(f, 380, True, False), "Two estimates of the memory parameter", "Bars: 95% intervals of the slopes.")
    pick = lambda key: (st.selectbox("Series", list(range(len(N))), format_func=lambda i: N[i], key=o.k(key), persist_state=ST) if len(N) > 1 else 0) % len(N)
    with H["Wavelet variances"]:
        i = pick("i1")
        a = Q[i]
        f = go.Figure()
        j = np.arange(1, J + 1)
        v = a["v"][:J]
        f.add_scatter(x=j, y=np.log2(v[:, 0]), mode="markers", marker=dict(symbol="x-thin", size=13, line=dict(color="#0000ff", width=2)), name="Log₂ variance", error_y=dict(type="data", array=np.log2(v[:, 2] / v[:, 0]), arrayminus=np.log2(v[:, 0] / v[:, 1]), color="#0000ff"))
        f.add_scatter(x=j, y=a["sl"][2], mode="lines", name="Fitted line", line=dict(color="#d95319", width=2.2))
        f.update_xaxes(title_text="Log₂ of the scale", dtick=1)
        f.update_yaxes(title_text="Log₂ of the wavelet variance")
        R.fig(pl.finish(f, 400, True, False), f"Variance against scale: {N[i]}", f"The slope is 2d − 1, so d = {a['sl'][0]:.3f}. Weights: precision of each variance.")
    with H["Fluctuations"]:
        i = pick("i2")
        a = Q[i]["m"]
        f = go.Figure()
        for c, g in zip(CAT, sorted({0, len(qs) // 4, len(qs) // 2, 3 * len(qs) // 4, len(qs) - 1, Q[i]["q2"]})):
            f.add_scatter(x=np.log2(a["s"]), y=np.log2(a["F"][:, g]), mode="markers", marker=dict(color=c, size=8), name=f"q = {qs[g]:g}, slope {a['h'][g]:.2f}")
            f.add_scatter(x=np.log2(a["s"]), y=a["fit"][:, g], mode="lines", line=dict(color=c, width=1.5), showlegend=False)
        f.update_xaxes(title_text="Log₂ of the window")
        f.update_yaxes(title_text="Log₂ of the fluctuation")
        R.fig(pl.finish(f, 440, True, False), f"Fluctuation functions: {N[i]}", "Points on a line: the series scales. Lines that are parallel: one exponent is enough.", data=pd.DataFrame(a["F"], columns=[f"q = {g:g}" for g in qs]).assign(Window=a["s"])[["Window"] + [f"q = {g:g}" for g in qs]])
    with H["Multifractal"]:
        i = pick("i3")
        a = Q[i]["m"]
        f = pl.grid(1, 3, ["Generalised Hurst exponent", "Scaling exponent τ(q)", "Spectrum of singularities"])
        pl.band(f, qs, np.quantile(Q[i]["sh"], .025, 0), np.quantile(Q[i]["sh"], .975, 0), "rgba(0,114,189,.16)", "Shuffled, 95%", 1, 1, True)
        f.add_scatter(x=qs, y=a["h"], mode="lines+markers", line=dict(color="#d95319", width=2.2), name=N[i], row=1, col=1)
        f.add_scatter(x=qs, y=a["tau"], mode="lines+markers", line=dict(color="#d95319", width=2.2), showlegend=False, row=1, col=2)
        f.add_scatter(x=a["alpha"], y=a["f"], mode="lines+markers", line=dict(color="#d95319", width=2.2), showlegend=False, row=1, col=3)
        for c, s in enumerate(("q", "q", "α")):
            f.update_xaxes(title_text=s, row=1, col=c + 1)
        R.fig(pl.finish(f, 400, True, False), f"Multifractal analysis: {N[i]}", "A flat first curve and a narrow spectrum mean one kind of scaling. A wide spectrum means that small and large fluctuations scale differently.")
        R.table(pd.DataFrame({"q": qs, "h(q)": a["h"], "Standard error": a["se"], "τ(q)": a["tau"], "α": a["alpha"], "f(α)": a["f"]}), "Exponents by moment")
    with H["Sources"]:
        d = pd.DataFrame([{"Series": N[i], "Width": a["w"], "Shuffled, average": a["sw"].mean(), "Gaussian with the same spectrum, average": a["gw"].mean(), "p-value, shuffled": (1 + (a["sw"] >= a["w"]).sum()) / (len(a["sw"]) + 1), "p-value, Gaussian": (1 + (a["gw"] >= a["w"]).sum()) / (len(a["gw"]) + 1)} for i, a in enumerate(Q)])
        R.table(d, "Where the multifractality comes from", "Shuffling destroys the memory and keeps the distribution; the Gaussian series keep the linear memory and lose the heavy tails. If the width falls after shuffling, memory is a source; if it falls with the Gaussian series, the tails or nonlinear dependence are a source.")
        f = go.Figure()
        for nm, c, g in (("Series", "#d95319", [a["w"] for a in Q]), ("Shuffled", BLUE, [a["sw"].mean() for a in Q]), ("Gaussian", "#77ac30", [a["gw"].mean() for a in Q])):
            f.add_bar(x=N, y=g, name=nm, marker_color=c)
        f.update_layout(barmode="group")
        f.update_yaxes(title_text="Width of the spectrum")
        R.fig(pl.finish(f, 380, True, False), "Width of the spectrum")
