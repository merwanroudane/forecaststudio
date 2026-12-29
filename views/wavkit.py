"""Figures and options shared by the wavelet pages. The maps follow the layout of the MATLAB Wavelet Toolbox: Parula, white dashed cone, phase arrows."""
import math
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from engine import wave as W
from engine.base import ModelError
from ui import plots as pl
from ui.report import cell
from .qhelp import HOW, take

AX = {"short": "Period, short cycles at the top", "long": "Period, short cycles at the bottom", "freq": "Frequency"}
UN = {"M": "months", "Q": "quarters", "W": "weeks", "Y": "years"}
ST = "session"


def unit(p, x):
    """Length of one unit of the axis in periods of the data, and its name."""
    return (p.per, "years") if x.get("unit") == "y" else (1, UN.get(p.freq, "periods"))


def options(o, p, coh=False):
    """Wavelet, periods, bands, simulations."""
    n = len(p.df)
    c = st.columns([1.7, 1.2, 1.5, 1.3, 1.3])
    w = o.sel(c[0], "wav", "Wavelet", W.WAV, index=1 if coh else 0, help="Morlet is the usual choice in economics. The Morse wavelet with parameters 3 and 60 is the default of many programs for one series. Bump has the finest frequency resolution and the weakest time resolution.")
    o.int(c[1], "nv", "Voices per octave", 12 if coh else 10, 4, 32, help="Number of scales between a period and its double.")
    if p.per > 1:
        o.sel(c[2], "unit", "Cycles measured in", {"y": "Years", "p": UN.get(p.freq, "periods").capitalize()}, index=1)
    else:
        o.val["unit"] = "p"
    o.num(c[3], "lo", "Shortest period", 0., 0., float(n), step=1., help="In periods of the data. 0: the shortest one the wavelet can see.")
    o.num(c[4], "hi", "Longest period", 0., 0., float(n), step=1., help="In periods of the data. 0: the longest one the sample allows.")
    c = st.columns([2.2, 1.2, 1.2, 1, 1.4])
    top = 2 ** max(3, int(math.log2(n / (3 if coh else 4))))
    b = o.nums(c[0], "bd", "Limits of the bands of periods", " ".join(str(2 ** j) for j in range(1, int(math.log2(top)) + 1)), lo=0, help="In periods of the data. 2 4 8 gives two bands: 2 to 4 and 4 to 8.")
    if len(b) < 2 or np.any(np.diff(b) <= 0):
        st.error("Type at least two increasing limits for the bands, for example 2 4 8 16.")
        st.stop()
    o.int(c[1], "B", "Simulations", 200, 50, 2000, step=50, help="Red noises with the first autocorrelation of each series give the significance limits.")
    o.sel(c[2], "level", "Confidence", {.95: "95%", .9: "90%", .99: "99%"})
    o.int(c[3], "seed", "Random seed", 1, 0, 10 ** 6)
    if w == "morse":
        o.num(c[4], "tb", "Time-bandwidth product", 60., 4., 120., step=5., help="Larger values follow the period better and the date less well.")
    else:
        o.val["tb"] = 60.


def bank(x, n):
    return W.Bank(n, x["wav"], x["nv"], x["lo"] or None, x["hi"] or None, 3., x["tb"])


def bands(x, K):
    b = [float(a) for a in x["bd"].replace(",", " ").replace(";", " ").split()]
    r = [(l, h) for l, h in zip(b[:-1], b[1:]) if ((K.per >= l) & (K.per < h)).any()]
    if not r:
        raise ModelError(f"The bands hold no cycle that this sample can show. Use limits between {K.per.min():.1f} and {K.per.max():.1f} periods.")
    return r


def bname(b, u=1, un=""):
    return f"{b[0] / u:g} to {b[1] / u:g}" + (f" {un}" if un else "")


def look(o, key=""):
    """Drawing of the maps; no new run needed."""
    c = st.columns([1.8, 1.2, 1.2, 1.4])
    a = c[0].selectbox("Vertical axis", list(AX), format_func=AX.get, key=o.k("ax" + key), persist_state=ST)
    return dict(ax=a, coi=c[1].toggle("Cone of influence", True, key=o.k("coi" + key), persist_state=ST), sig=c[2].toggle("Significance contour", True, key=o.k("sig" + key), persist_state=ST),
                num=c[3].toggle("Smooth colours", False, key=o.k("sm" + key), persist_state=ST))


def _ticks(lo, hi):
    a = 2. ** np.arange(math.ceil(math.log2(lo) - .05), math.floor(math.log2(hi) + .05) + 1)
    return a if len(a) > 1 else np.array([lo, hi])


def image(Z, tm, per, coi, u, un, cbar, lk, zmin=None, zmax=None, sig=None, shade=False, theta=None, mc=.5, C=None, height=470, extra=(), cs=None, mid=None):
    """Map of the time (columns) and the period (rows)."""
    fr = lk["ax"] == "freq"
    v = np.log2(u / per) if fr else np.log2(per / u)
    f = go.Figure(go.Heatmap(z=Z, x=tm, y=v, colorscale=cs or pl.scale(), zmin=zmin, zmax=zmax, zmid=mid, zsmooth="best" if lk["num"] else False, customdata=np.repeat((per / u)[:, None], Z.shape[1], 1),
                             colorbar=dict(title=dict(text=cbar, side="right"), thickness=16, outlinewidth=1, outlinecolor="#333"), hovertemplate="%{x}<br>Period: %{customdata:.3g} " + un + "<br>%{z:.3f}<extra></extra>"))
    if sig is not None and lk["sig"]:
        f.add_contour(z=np.where(np.isfinite(sig), sig, 0), x=tm, y=v, contours=dict(start=1, end=1, size=1, coloring="none"), line=dict(color="#111", width=1.8), showscale=False, hoverinfo="skip")
    lo, hi = float(v.min()), float(v.max())
    if lk["coi"] and coi is not None:
        c = np.clip(np.log2(u / coi) if fr else np.log2(coi / u), lo, hi)
        if shade:
            e = lo if fr else hi
            f.add_scatter(x=np.r_[tm, tm[::-1]], y=np.r_[c, np.full(len(c), e)], fill="toself", fillcolor="rgba(204,204,204,.4)", line=dict(width=0), mode="lines", hoverinfo="skip")
        f.add_scatter(x=tm, y=c, mode="lines", line=dict(color="white", width=2.6, dash="dash"), hoverinfo="skip")
    for a, col in extra:
        f.add_scatter(x=tm, y=np.log2(u / a) if fr else np.log2(a / u), mode="lines", line=dict(color=col, width=2.4), hovertemplate="%{x}<br>%{customdata:.3g} " + un + "<extra></extra>", customdata=a / u)
    if theta is not None:
        n, m = Z.shape[1], len(per)
        st_, sp = max(1, math.ceil(n / 40)), max(1, round(m / 16))
        i, j = (a.ravel() for a in np.meshgrid(np.arange(sp // 2, m, sp), np.arange(st_ // 2, n, st_), indexing="ij"))
        g = (C[i, j] >= mc) & np.isfinite(theta[i, j])
        i, j = i[g], j[g]
        a = 90 - np.degrees(theta[i, j])
        q = dict(x=np.asarray(tm)[j], y=v[i], mode="markers", hoverinfo="skip")
        f.add_scatter(**q, marker=dict(symbol="line-ns", size=10, angle=a, standoff=7, line=dict(width=2, color="black")))
        f.add_scatter(**q, marker=dict(symbol="arrow", size=10, angle=a, color="black", line=dict(width=0)))
    k = _ticks(*((u / per.max(), u / per.min()) if fr else (per.min() / u, per.max() / u)))
    f.update_yaxes(tickvals=np.log2(k), ticktext=[f"{a:.4g}" for a in k], title_text=f"Frequency (cycles per {un[:-1]})" if fr else f"Period ({un})", range=[hi, lo] if lk["ax"] == "short" else [lo, hi], ticks="outside")
    pl.finish(f, height, unified=False)
    f.update_yaxes(showgrid=False, showline=True, mirror=True, linecolor="#333", linewidth=1)
    f.update_xaxes(showline=True, mirror=True, linecolor="#333", linewidth=1, range=[tm[0], tm[-1]])
    return f


def long(Z, per, u, un, lab):
    """The map as a table: dates in rows, periods in columns."""
    d = pd.DataFrame(np.round(Z.T, 5), columns=[f"{a / u:.4g} {un}" for a in per])
    d.insert(0, "Date", lab)
    return d


def solid(o, Z, tm, per, coi, u, un, title):
    """Surface over the time and the log of the period."""
    from .qhelp import look as l3, surface
    lk = l3(o)
    x = [pd.Timestamp(a).strftime("%Y-%m-%d") for a in tm] if np.asarray(tm).dtype.kind == "M" else [float(a) for a in tm]
    f = surface(Z, x, list(np.log2(per / u)), title, "", f"Period ({un})", lk)
    k = _ticks(per.min() / u, per.max() / u)
    f.update_layout(scene_yaxis=dict(tickvals=np.log2(k), ticktext=[f"{a:.4g}" for a in k]))
    return f


def errbars(v, names, title, ytitle, zero=False, height=380, xtitle="", rng=None):
    """Estimates by scale with their intervals: blue crosses, red dashed zero line. v: (scale, 3)."""
    f = go.Figure()
    f.add_scatter(x=names, y=v[:, 0], mode="markers", marker=dict(symbol="x-thin", size=13, line=dict(color="#0000ff", width=2)), error_y=dict(type="data", array=v[:, 2] - v[:, 0], arrayminus=v[:, 0] - v[:, 1], color="#0000ff", thickness=1.5, width=7),
                  hovertemplate="%{x}: %{y:.4g}<extra></extra>")
    if zero:
        f.add_hline(y=0, line=dict(color="red", width=3, dash="dash"))
    f.update_yaxes(title_text=ytitle, range=rng)
    f.update_xaxes(title_text=xtitle)
    return pl.finish(f, height, unified=False)


def scales(J, u, un, smooth=True):
    """Names of the levels by their periods."""
    r = [f"{2 ** j / u:.3g} to {2 ** (j + 1) / u:.3g} {un}" for j in range(1, J + 1)]
    return r + ([f"over {2 ** (J + 1) / u:.3g} {un}"] if smooth else [])


def ready(p, vs, x, mn=20):
    D, t, N = take(p, vs, x["how"], mn)
    return D, t, N


def sample(R, n):
    if n < 60:
        R.note(f"Only {n} periods. Long cycles cannot be seen in such a sample: read the part inside the cone of influence only.", "warning")


def howsel(o, c, i=0):
    return o.sel(c, "how", "Series enter as", HOW, index=i)
