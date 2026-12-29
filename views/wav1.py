"""Wavelet power of one series, coherence of two or more."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from engine import wave as W
from engine.base import ModelError
from ui import plots as pl
from ui.colors import CAT, resolve_colorscale
from ui.kit import Opt, header, panel, report, run
from ui.report import cell, pval
from . import wavkit as K
from .wavkit import ST


# ================================================================ power
def page_wpow():
    header("Wavelet power", "waves", "Which cycles a series has, how long they are and when they are strong: scalogram with cone of influence and significance, global spectrum, power of each band over time, synchrosqueezed transform and the path of the dominant cycle.",
           "Torrence and Compo (1998); Lilly and Olhede (2012); Daubechies, Lu and Wu (2011)")
    p = panel()
    o = Opt("wpow", p)
    with st.container(border=True, key="opt_wpow"):
        c = st.columns([3, 2.4, 1.2])
        vs = o.multi(c[0], "vars", "Series", p.vars, p.vars[:2], mx=6)
        K.howsel(o, c[1])
        o.int(c[2], "nr", "Dominant cycles to follow", 1, 1, 3)
        if not vs:
            st.warning("Choose at least one series.")
            st.stop()
        K.options(o, p)

    def go_(cb):
        x = o.val
        out, t, N = [], None, []
        for j, v in enumerate(x["vars"]):
            D, tt, n = K.ready(p, [v], x)
            B = K.bank(x, len(D))
            q = W.power(D[:, 0], B, K.bands(x, B), x["B"], x["seed"], x["level"])
            T, fr = W.squeeze(D[:, 0] - D[:, 0].mean(), x["wav"])
            q.update(K=B, bd=K.bands(x, B), T=T, fr=fr, rid=W.ridges(T, k=x["nr"]), t=tt, name=n[0])
            out.append(q)
            cb((j + 1) / len(x["vars"]))
        return dict(q=out)
    r = run(o, go_, "Compute the transform")
    if not r:
        return
    x, Q = r["val"], r["out"]["q"]
    R = report(o, r, "Wavelet power")
    u, un = K.unit(p, x)
    if len(Q) > 1:
        i = st.segmented_control("Series shown", list(range(len(Q))), default=0, format_func=lambda i: Q[i]["name"], key=o.k("i"), required=True, persist_state=ST)
        q = Q[min(i, len(Q) - 1)]
    else:
        q = Q[0]
    B, t, tm, nm = q["K"], q["t"], p.time(q["t"]), q["name"]
    lab = [p.tlab(a) for a in t]
    top = int(np.argmax(np.where(q["ok"].sum(1) > 0, q["glob"], 0)))
    sg = q["ok"] & (q["P"] > q["lim"][:, None])
    R.cards({"Series": nm, "Periods": str(len(t)), "Wavelet": W.WAV[x["wav"]], "Scales": str(len(B.s)), "Strongest cycle": f"{B.per[top] / u:.3g} {un}", "Significant part of the map": f"{100 * sg.sum() / max(q['ok'].sum(), 1):.1f}%", "First autocorrelation": cell(q["ar"], 3)})
    K.sample(R, len(t))
    T = ["Scalogram", "Global spectrum", "Bands over time", "Dominant cycle", "Rebuilt components", "Surface", "All series"]
    H = dict(zip(T, st.tabs(T)))
    lv = f"{100 * x['level']:g}%"
    cone = "White dashed line: cone of influence. Outside it, in the pale area, the ends of the sample affect the values."
    with H["Scalogram"]:
        lk = K.look(o)
        w = st.segmented_control("Show", ["Magnitude", "Power over its red-noise level", "Phase"], default="Magnitude", key=o.k("w"), required=True, persist_state=ST)
        a = dict(sig=q["P"] / q["lim"][:, None])
        if w == "Magnitude":
            R.fig(K.image(np.abs(q["W"]), tm, B.per, B.coi, u, un, "Magnitude", lk, 0, None, shade=True, **a), f"Magnitude scalogram: {nm}", cone + f" Black contour: more power than red noise at {lv}.", data=K.long(np.abs(q["W"]), B.per, u, un, lab))
        elif w == "Phase":
            R.fig(K.image(np.angle(q["W"]), tm, B.per, B.coi, u, un, "Phase, radians", lk, -np.pi, np.pi, shade=True, **a), f"Phase: {nm}", cone + " Phase zero is a peak of the cycle, ±π a trough.")
        else:
            R.fig(K.image(np.log2(np.maximum(q["P"] / q["bg"][:, None], 1e-3)), tm, B.per, B.coi, u, un, "Log₂ of the ratio", lk, -5, 5, shade=True, **a), f"Power over red noise: {nm}", cone + " Zero: the power that red noise with the same variance and autocorrelation has on average.")
    with H["Global spectrum"]:
        f = go.Figure()
        f.add_scatter(x=B.per / u, y=q["glob"], mode="lines", name=nm, line=dict(color="#0072bd", width=2.6))
        f.add_scatter(x=B.per / u, y=q["glim"], mode="lines", name=f"{lv} limit, red noise", line=dict(color="#d95319", width=2, dash="dash"))
        k = K._ticks(B.per.min() / u, B.per.max() / u)
        f.update_xaxes(type="log", tickvals=k, ticktext=[f"{a:.4g}" for a in k], title_text=f"Period ({un})")
        f.update_yaxes(title_text="Average power")
        R.fig(pl.finish(f, 400, True), f"Global wavelet spectrum: {nm}", "Average of the power over the dates inside the cone. Limits from simulated red noises.", data=pd.DataFrame({f"Period, {un}": B.per / u, "Power": q["glob"], "Limit": q["glim"], "p-value": q["p"]}))
        g = q["glob"]
        pk = [i for i in range(1, len(g) - 1) if g[i] > g[i - 1] and g[i] >= g[i + 1] and q["ok"][i].sum() > 2]
        d = pd.DataFrame([{f"Period, {un}": B.per[i] / u, "Average power": g[i], f"{lv} limit": q["glim"][i], "p-value": q["p"][i], "Dates inside the cone": int(q["ok"][i].sum())} for i in sorted(pk, key=lambda i: -g[i] / q["glim"][i])[:10]])
        if len(d):
            R.table(d, "Peaks of the spectrum", "Sorted by the ratio of the power to its limit.")
    with H["Bands over time"]:
        N = [K.bname(b, u, un) for b in q["bd"]]
        f = pl.panels(tm, q["band"], N, "Power", zero=False, nc=2, h=210)
        for j in range(len(N)):
            f.add_hline(y=q["blim"][j], line=dict(color="#d95319", width=1.6, dash="dash"), row=j // 2 + 1, col=j % min(2, len(N)) + 1)
        R.fig(f, f"Average power of each band: {nm}", f"Dashed line: {lv} limit for red noise.", data=pd.DataFrame(q["band"].T, columns=N).assign(Date=lab)[["Date"] + N])
        d = []
        for j, (l, h) in enumerate(q["bd"]):
            g = (B.per >= l) & (B.per < h)
            ii = np.flatnonzero(g)[np.argmax(q["glob"][g])]
            e = np.var(q["parts"][j])
            d.append({"Band": N[j], f"Strongest period, {un}": B.per[ii] / u, "Average power": q["glob"][g].mean(), "Variance of the component": e, "Share of the variance": e / np.var(q["x"]), "Significant part of the band": sg[g].sum() / max(q["ok"][g].sum(), 1), "Date of the highest power": lab[int(np.argmax(q["band"][j]))]})
        R.table(pd.DataFrame(d), "What each band holds", "The shares need not add up to one: cycles longer than the last band are left out and neighbouring bands overlap.")
    with H["Dominant cycle"]:
        rd = q["fr"][q["rid"]]
        z = st.toggle("Draw the path on the map", True, key=o.k("rd"), persist_state=ST)
        lk2 = dict(ax="freq" if st.toggle("Frequency on the vertical axis", False, key=o.k("sf"), persist_state=ST) else "short", coi=False, sig=False, num=False)
        ph = max(B.per.max(), 4)
        g = 1 / q["fr"] <= ph
        A = np.abs(q["T"][g])
        R.fig(K.image(A, tm, 1 / q["fr"][g], None, u, un, "Magnitude", lk2, 0, np.quantile(A, .998), extra=[(np.minimum(1 / a, ph), c) for a, c in zip(rd, ("#ff4d4d", "#ffffff", "#ffa64d"))] if z else ()), f"Wavelet synchrosqueezed transform: {nm}", "The energy of every point is moved to its instantaneous frequency, so cycles appear as thin lines." + (" Coloured lines: the strongest smooth paths." if z else ""))
        NN = [f"Cycle {i + 1}" for i in range(len(rd))]
        R.fig(pl.lines(tm, 1 / rd / u, NN, f"Period ({un})", colors=CAT), "Length of the dominant cycle over time", data=pd.DataFrame((1 / rd / u).T, columns=NN).assign(Date=lab)[["Date"] + NN])
        am = np.abs(np.take_along_axis(q["T"], q["rid"], 0))
        R.table(pd.DataFrame([{"Path": NN[i], f"Median period, {un}": np.median(1 / rd[i]) / u, "Shortest": np.min(1 / rd[i]) / u, "Longest": np.max(1 / rd[i]) / u, "Average magnitude": am[i].mean()} for i in range(len(rd))]), "Dominant cycles")
    with H["Rebuilt components"]:
        N = [K.bname(b, u, un) for b in q["bd"]]
        f = pl.grid(len(N) + 1, 1, [nm] + N)
        for j, y in enumerate([q["x"]] + list(q["parts"])):
            f.add_scatter(x=tm, y=y, mode="lines", line=dict(color="#0072bd" if j else "#333", width=1.8), row=j + 1, col=1, showlegend=False)
        R.fig(pl.finish(f, 110 + 115 * (len(N) + 1)), f"Components rebuilt from the transform: {nm}", "Each component keeps only the cycles of its band.", data=pd.DataFrame(q["parts"].T, columns=N).assign(Date=lab)[["Date"] + N])
    with H["Surface"]:
        R.fig(K.solid(o, np.abs(q["W"]), tm, B.per, B.coi, u, un, "Magnitude"), f"Magnitude in three dimensions: {nm}", "Drag to turn the surface.")
    with H["All series"]:
        d = pd.DataFrame([{"Series": a["name"], "Periods": len(a["t"]), f"Strongest cycle, {un}": a["K"].per[int(np.argmax(np.where(a["ok"].sum(1) > 0, a["glob"], 0)))] / u, "Smallest p-value of the spectrum": float(a["p"][a["ok"].sum(1) > 2].min()), "Significant part of the map": (a["ok"] & (a["P"] > a["lim"][:, None])).sum() / max(a["ok"].sum(), 1), "First autocorrelation": a["ar"]} for a in Q])
        R.table(d, "Summary of every series")
        f = go.Figure()
        for a, c in zip(Q, CAT):
            f.add_scatter(x=a["K"].per / u, y=a["glob"] / np.var(a["x"]), mode="lines", name=a["name"], line=dict(color=c, width=2.3))
        k = K._ticks(min(a["K"].per.min() for a in Q) / u, max(a["K"].per.max() for a in Q) / u)
        f.update_xaxes(type="log", tickvals=k, ticktext=[f"{a:.4g}" for a in k], title_text=f"Period ({un})")
        f.update_yaxes(title_text="Power over variance")
        R.fig(pl.finish(f, 380, True), "Global spectra compared")


# ================================================================ coherence
def page_wcoh():
    header("Wavelet coherence", "join_inner", "Where two series move together in time and in the length of the cycle, which one leads, and what remains after the effect of other series: coherence with phase arrows, cross spectrum, signed and causal versions, partial and multiple coherence.",
           "Grinsted, Moore and Jevrejeva (2004); Torrence and Webster (1999); Rua (2010); Olayeni (2016); Mihanović, Orlić and Pasarić (2009); Hu and Si (2016)")
    p = panel()
    o = Opt("wcoh", p)
    with st.container(border=True, key="opt_wcoh"):
        c = st.columns([1.4, 1.4, 2.6, 2])
        a = o.sel(c[0], "y", "First series", p.vars)
        b = o.sel(c[1], "x", "Second series", [v for v in p.vars if v != a])
        o.multi(c[2], "z", "Held constant (partial and multiple coherence)", [v for v in p.vars if v not in (a, b)], [v for v in p.vars if v not in (a, b)][:1], mx=4)
        K.howsel(o, c[3])
        K.options(o, p, True)
        c = st.columns([1.4, 1.4, 2])
        o.int(c[0], "ns", "Scales in the average", 0, 0, 64, help="0: as many as the voices per octave.")
        o.num(c[1], "mc", "Arrows where coherence is at least", .5, 0., 1., step=.05)
        o.tog(c[2], "pairs", "Coherence of all pairs", True)

    def go_(cb):
        x = o.val
        vs = [x["y"], x["x"]] + list(x["z"])
        D, t, N = K.ready(p, vs, x)
        X = (D - D.mean(0)).T
        X = X / X.std(1, keepdims=True)
        B = K.bank(x, len(D))
        S = W.Smooth(B, x["ns"] or None)
        M, w = W.spectra(X, B, S)
        L = W.limits(X, B, S, x["B"], x["seed"], x["level"], cb)
        bd = K.bands(x, B)
        k = len(vs)
        z = dict(t=t, N=N, K=B, X=X, M=M, C=W.coherence(M), L=L, bd=bd, cr=w[0] * w[1].conj(), rua=W.rua(M), ca=W.causal(w, S), bp=W.bandphase(M, W.coherence(M), B, bd))
        if k > 2:
            z["pc"], z["pp"] = W.partial(M)
            z["mu"] = W.multiple(M)
            e = np.r_[1, np.arange(2, k)]
            z["alone"] = W.coherence(M, 0, 2) if k == 3 else W.multiple(M[..., np.r_[0, np.arange(2, k)][:, None], np.r_[0, np.arange(2, k)]])
        if x["pairs"]:
            z["all"] = {(i, j): W.coherence(M, i, j) for i in range(k) for j in range(i + 1, k)}
            z["ph"] = {(i, j): np.angle(M[..., i, j]) for i, j in z["all"]}
        return z
    r = run(o, go_, "Compute the coherence")
    if not r:
        return
    z, x = r["out"], r["val"]
    R = report(o, r, "Wavelet coherence")
    u, un = K.unit(p, x)
    B, N, C, bd = z["K"], z["N"], z["C"], z["bd"]
    tm, lab = p.time(z["t"]), [p.tlab(a) for a in z["t"]]
    y1, y2, k = N[0], N[1], len(N)
    ok = B.inside()
    ph = np.angle(z["M"][..., 0, 1])
    sg = C / z["L"][0][:, None]
    hit = ok & (sg > 1)
    NB = [K.bname(b, u, un) for b in bd]
    R.cards({"Pair": f"{y1}, {y2}", "Periods": str(len(tm)), "Wavelet": W.WAV[x["wav"]], "Average coherence": cell(float(C[ok].mean()), 3), "Significant part of the map": f"{100 * hit.sum() / ok.sum():.1f}%", "Held constant": ", ".join(N[2:]) or "none"})
    K.sample(R, len(tm))
    T = ["Coherence", "Cross spectrum", "Lead and lag", "Signed and causal"] + (["Partial and multiple"] if k > 2 else []) + (["All pairs"] if x["pairs"] else []) + ["Surface", "How to read it"]
    H = dict(zip(T, st.tabs(T)))
    lv = f"{100 * x['level']:g}%"
    arrows = f"Arrows: right in phase, left opposite, up {y1} leads by a quarter of a cycle, down {y2} leads by a quarter."
    cone = "White dashed line: cone of influence."
    with H["Coherence"]:
        lk = K.look(o)
        R.fig(K.image(C, tm, B.per, B.coi, u, un, "Magnitude-squared coherence", lk, 0, 1, sig=sg, theta=ph, C=C, mc=x["mc"], height=520), f"Wavelet coherence: {y1} and {y2}", f"{cone} Black contour: significant at {lv} against independent red noises. {arrows}", data=K.long(C, B.per, u, un, lab))
        d = []
        for j, (l, h) in enumerate(bd):
            g = (B.per >= l) & (B.per < h)
            e = ok & g[:, None]
            if not e.any():
                continue
            c = z["bp"][j]
            a = np.angle(np.sum(C[e] * np.exp(1j * ph[e])))
            m = np.sqrt(B.per[g].min() * B.per[g].max())
            d.append({"Band": NB[j], "Average coherence": C[e].mean(), "Highest": C[e].max(), "Significant part": hit[e].mean(), "Average phase, radians": a, f"Lead of {y1}, {un}": a / 2 / np.pi * m / u, "Reading": _read(a, y1, y2)})
        R.table(pd.DataFrame(d), "Coherence by band of periods", "Dates inside the cone only. The phase is weighted by the coherence. A positive lead means that the first series moves first.")
        f = go.Figure()
        q = np.where(ok, C, np.nan)
        with np.errstate(all="ignore"):
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                av = np.nanmean(q, 1)
        f.add_scatter(x=B.per / u, y=av, mode="lines", name="Average coherence", line=dict(color="#0072bd", width=2.6))
        f.add_scatter(x=B.per / u, y=z["L"][0], mode="lines", name=f"{lv} limit at one date", line=dict(color="#d95319", width=2, dash="dash"))
        kk = K._ticks(B.per.min() / u, B.per.max() / u)
        f.update_xaxes(type="log", tickvals=kk, ticktext=[f"{a:.4g}" for a in kk], title_text=f"Period ({un})")
        f.update_yaxes(range=[0, 1], title_text="Coherence")
        R.fig(pl.finish(f, 360, True), "Average over the dates")
    with H["Cross spectrum"]:
        A = np.abs(z["cr"])
        R.fig(K.image(A, tm, B.per, B.coi, u, un, "Magnitude", lk, 0, np.quantile(A, .998), shade=True, theta=ph, C=C, mc=x["mc"]), f"Cross wavelet magnitude: {y1} and {y2}", "Strength that the two series share, standardized series. " + arrows)
        R.fig(K.image(ph, tm, B.per, B.coi, u, un, "Phase, radians", lk, -np.pi, np.pi, sig=sg), "Phase difference", f"Zero: in phase. Between 0 and π: {y1} leads. Between −π and 0: {y2} leads. Read it only where the coherence is high.")
    with H["Lead and lag"]:
        f = pl.panels(tm, z["bp"][:, 1], NB, "Phase", nc=2, h=230)
        for v, s in ((np.pi / 2, "π/2"), (-np.pi / 2, "−π/2")):
            f.add_hline(y=v, line=dict(color="#999", dash="dot", width=1))
        f.update_yaxes(range=[-np.pi, np.pi], tickvals=[-np.pi, -np.pi / 2, 0, np.pi / 2, np.pi], ticktext=["−π", "−π/2", "0", "π/2", "π"])
        R.fig(f, "Phase difference of each band", f"0 to π/2: same direction, {y1} leads. π/2 to π: opposite direction, {y2} leads. −π/2 to 0: same direction, {y2} leads. −π to −π/2: opposite direction, {y1} leads.", data=pd.DataFrame(z["bp"][:, 1].T, columns=NB).assign(Date=lab)[["Date"] + NB])
        R.fig(pl.panels(tm, z["bp"][:, 2] / u, NB, un.capitalize(), nc=2, h=220), f"Lead of {y1} over {y2}", "The phase turned into time at the middle of the band. Positive: the first series moves first.")
        R.fig(pl.lines(tm, z["bp"][:, 0], NB, "Coherence", colors=CAT), "Average coherence of each band over time")
        d = []
        for j in range(len(bd)):
            a, c = z["bp"][j, 1], z["bp"][j, 0]
            g = np.isfinite(a)
            if not g.any():
                continue
            s = lambda l, h: float(((a[g] > l) & (a[g] <= h)).mean())
            d.append({"Band": NB[j], "Dates": int(g.sum()), f"Same direction, {y1} leads": s(0, np.pi / 2), f"Same direction, {y2} leads": s(-np.pi / 2, 0), f"Opposite, {y1} leads": s(-np.pi, -np.pi / 2), f"Opposite, {y2} leads": s(np.pi / 2, np.pi)})
        R.table(pd.DataFrame(d), "Share of the dates in each position")
    with H["Signed and causal"]:
        br = pl.scale()
        R.fig(K.image(z["rua"], tm, B.per, B.coi, u, un, "Correlation", lk, -1, 1, sig=sg, cs=br), f"Signed wavelet correlation: {y1} and {y2}", f"Rua (2010): coherence with the sign of the link, between −1 and 1. {cone}", data=K.long(z["rua"], B.per, u, un, lab))
        c = st.columns(2)
        for a, (i, j), g in zip(c, ((y1, y2), (y2, y1)), z["ca"]):
            with a:
                R.fig(K.image(g, tm, B.per, B.coi, u, un, "Correlation", lk, -1, 1, cs=br, height=430), f"From {i} to {j}")
        R.note("Olayeni (2016): the correlation is counted only where the phase says that the first series leads the second. Values near zero mean no causal link in that direction at that date and period.")
        d = pd.DataFrame([{"Band": NB[j], "Signed correlation": z["rua"][e].mean(), f"{y1} → {y2}": z["ca"][0][e].mean(), f"{y2} → {y1}": z["ca"][1][e].mean(), f"{y1} → {y2}, absolute": np.abs(z["ca"][0][e]).mean(), f"{y2} → {y1}, absolute": np.abs(z["ca"][1][e]).mean()} for j, (l, h) in enumerate(bd) for e in [ok & ((B.per >= l) & (B.per < h))[:, None]] if e.any()])
        R.table(d, "Averages by band")
    if k > 2:
        with H["Partial and multiple"]:
            zs = ", ".join(N[2:])
            R.fig(K.image(z["pc"], tm, B.per, B.coi, u, un, "Partial coherence", lk, 0, 1, sig=z["pc"] / z["L"][1][:, None], theta=z["pp"], C=z["pc"], mc=x["mc"], height=500), f"Partial coherence of {y1} and {y2}, given {zs}", f"The link that remains after the effect of {zs} is removed from both. Black contour: {lv}. {arrows}", data=K.long(z["pc"], B.per, u, un, lab))
            R.fig(K.image(z["mu"], tm, B.per, B.coi, u, un, "Multiple coherence", lk, 0, 1, sig=z["mu"] / z["L"][2][:, None], height=480), f"Multiple coherence of {y1} with all the others", f"Share of {y1} explained at each date and period by {y2} and {zs} together. Black contour: {lv}.")
            R.fig(K.image(np.clip(z["mu"] - z["alone"], 0, 1), tm, B.per, B.coi, u, un, "Gain", lk, 0, 1, height=430), f"What {y2} adds to {zs}", "Multiple coherence with all the series less the one without the second series.")
            d = pd.DataFrame([{"Band": NB[j], "Simple": C[e].mean(), "Partial": z["pc"][e].mean(), "Partial, significant part": (z["pc"] > z["L"][1][:, None])[e].mean(), "Multiple": z["mu"][e].mean(), "Multiple, significant part": (z["mu"] > z["L"][2][:, None])[e].mean(), f"Without {y2}": z["alone"][e].mean()} for j, (l, h) in enumerate(bd) for e in [ok & ((B.per >= l) & (B.per < h))[:, None]] if e.any()])
            R.table(d, "Simple, partial and multiple coherence by band", "Coherence rises by itself with the number of series, so compare the parts that are significant.")
    if x["pairs"]:
        with H["All pairs"]:
            pr = list(z["all"])
            if len(pr) > 1:
                g = st.selectbox("Pair", pr, format_func=lambda a: f"{N[a[0]]} and {N[a[1]]}", key=o.k("pr"), persist_state=ST)
                g = g if g in pr else pr[0]
                R.fig(K.image(z["all"][g], tm, B.per, B.coi, u, un, "Magnitude-squared coherence", lk, 0, 1, sig=z["all"][g] / z["L"][0][:, None], theta=z["ph"][g], C=z["all"][g], mc=x["mc"], height=460), f"Wavelet coherence: {N[g[0]]} and {N[g[1]]}", "Significance limits of the first pair.")
            A = np.array([[z["all"][q][ok & ((B.per >= l) & (B.per < h))[:, None]].mean() if (ok & ((B.per >= l) & (B.per < h))[:, None]).any() else np.nan for l, h in bd] for q in pr])
            R.fig(pl.heat(A, NB, [f"{N[a]}, {N[b]}" for a, b in pr], "Coherence", 0, 1, xtitle="Band"), "Average coherence of every pair", data=pd.DataFrame(A, columns=NB).assign(Pair=[f"{N[a]}, {N[b]}" for a, b in pr])[["Pair"] + NB])
    with H["Surface"]:
        R.fig(K.solid(o, C, tm, B.per, B.coi, u, un, "Coherence"), f"Coherence in three dimensions: {y1} and {y2}", "Drag to turn the surface.")
    with H["How to read it"]:
        R.table(pd.DataFrame([("→", "0", "In phase", "Move together, no lead"), ("↗", "0 to π/2", f"In phase, {y1} leads", f"{y1} moves first, same direction"), ("↘", "−π/2 to 0", f"In phase, {y2} leads", f"{y2} moves first, same direction"), ("←", "±π", "Out of phase", "Move in opposite directions, no lead"),
                              ("↖", "π/2 to π", f"Out of phase, {y2} leads", f"{y2} moves first, opposite direction"), ("↙", "−π to −π/2", f"Out of phase, {y1} leads", f"{y1} moves first, opposite direction")], columns=["Arrow", "Phase", "Position", "Meaning"]), "Meaning of the arrows")
        R.note("Coherence is between 0 and 1, like a squared correlation at one date and one length of cycle. Yellow: strong. Blue: weak. Leave aside what lies outside the white dashed line, and read the arrows only inside the black contours.")


def _read(a, y1, y2):
    if abs(a) < np.pi / 12:
        return "Together, same direction"
    if abs(a) > np.pi * 11 / 12:
        return "Together, opposite directions"
    s = abs(a) < np.pi / 2
    return ("Same direction, " if s else "Opposite directions, ") + (y1 if (a > 0) == s else y2) + " leads"
