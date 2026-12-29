"""Figures of causal analysis: event paths, forests, balance, overlap, placebo paths, discontinuities.

Developed by Dr Merwan Roudane (merwanroudane920@gmail.com, https://github.com/merwanroudane).
"""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from scipy.stats import gaussian_kde
from .colors import CAT
from .plots import INK, SOFT, band, finish, grid, main, rgba, scale

ZERO = "#8a7a5c"
PRE = "#7a8794"


def _err(d, lo="lo", hi="hi"):
    e = np.asarray(d.est, float)
    return dict(type="data", symmetric=False, array=np.nan_to_num(np.asarray(d[hi], float) - e), arrayminus=np.nan_to_num(e - np.asarray(d[lo], float)), thickness=2, width=4)


def event(d, ytitle="Effect", xtitle="Periods since the treatment", start=0, extra=None, height=420, line=True, labels=None):
    """Event path. d: at, est, lo, hi and, when known, ulo, uhi (band for the whole path). start=None: no line of the start. labels: names of the periods in d.at."""
    names = None if labels is None else dict(zip(d["at"], map(str, labels)))
    L, B, L2 = main()
    d = d.sort_values("at")
    f = go.Figure()
    if "ulo" in d and d.ulo.notna().any():
        z = d.assign(ulo=d.ulo.fillna(d.est), uhi=d.uhi.fillna(d.est))
        band(f, z["at"], z.ulo, z.uhi, B, "Band for the whole path", show=True)
    if line:
        f.add_scatter(x=d["at"], y=d.est, mode="lines", line=dict(color=rgba(ZERO, .5) if ZERO.startswith("#") else ZERO, width=1.4), hoverinfo="skip", showlegend=False)
    for m, n, c in ((d["at"] < start, "Before the treatment", PRE), (d["at"] >= start, "After the treatment", L)) if start is not None else ((d["at"].notna(), "After the treatment", L),):
        a = d[m]
        if len(a):
            f.add_scatter(x=a["at"], y=a.est, mode="markers", name=n, marker=dict(size=10, color=c, line=dict(color="white", width=1.4)), error_y=_err(a) | dict(color=c),
                          customdata=np.column_stack([a.lo.fillna(a.est), a.hi.fillna(a.est)]), hovertemplate="%{y:.4g} [%{customdata[0]:.4g}, %{customdata[1]:.4g}]<extra></extra>")
    if extra is not None:
        f.add_scatter(x=extra[0], y=extra[1], mode="lines", name=extra[2], line=dict(color=L2, width=2.2, dash="dash"), hovertemplate="%{y:.4g}")
    f.add_hline(y=0, line=dict(color=ZERO, width=1.2))
    if start is not None:
        f.add_vline(x=start - .5, line=dict(color=INK, width=1.2, dash="dash"))
    f.update_xaxes(title_text=xtitle, dtick=1 if len(d) <= 22 and np.ptp(d["at"]) <= 60 else None)
    if names:
        k = list(d["at"])[::max(1, -(-len(d) // 14))]
        f.update_xaxes(tickvals=k, ticktext=[names[i] for i in k])
    f.update_yaxes(title_text=ytitle)
    return finish(f, height, True, False)


def events(P, ytitle="Effect", xtitle="Periods since the treatment", start=0, height=480):
    """Several event paths side by side. P: name -> d."""
    f = go.Figure()
    k = len(P)
    sy = ["circle", "square", "diamond", "triangle-up", "cross", "x", "star", "hexagon", "triangle-down", "pentagon", "circle-open", "square-open"]
    for j, (n, d) in enumerate(P.items()):
        c = CAT[j % 8]
        x = np.asarray(d["at"], float) + (j - (k - 1) / 2) * min(.09, .7 / max(k, 1))
        f.add_scatter(x=x, y=d.est, mode="markers", name=n, marker=dict(size=8, color=c, symbol=sy[j % 12]), error_y=_err(d) | dict(color=rgba(c, .55), thickness=1.5, width=0), hovertemplate="%{y:.4g}<extra>" + n + "</extra>")
    f.add_hline(y=0, line=dict(color=ZERO, width=1.2))
    f.add_vline(x=start - .5, line=dict(color=INK, width=1.2, dash="dash"))
    f.update_xaxes(title_text=xtitle)
    f.update_yaxes(title_text=ytitle)
    f = finish(f, height + 14 * k, True, False)
    f.update_layout(margin_t=74 + 12 * k)
    return f


def forest(names, b, lo, hi, xtitle="Estimate", ref=0., true=None, colors=None, height=None, labels=True):
    """Estimates with intervals, one line each; the first at the top."""
    L, B, L2 = main()
    b, lo, hi = (np.asarray(a, float) for a in (b, lo, hi))
    n = [str(a) for a in names]
    f = go.Figure()
    c = colors or [L] * len(b)
    for col in dict.fromkeys(c):
        i = [j for j in range(len(b)) if c[j] == col and np.isfinite(b[j])]
        f.add_scatter(x=b[i], y=[n[j] for j in i], mode="markers", marker=dict(size=11, color=col, line=dict(color="white", width=1.3)), showlegend=False,
                      error_x=dict(type="data", symmetric=False, array=np.nan_to_num(hi[i] - b[i]), arrayminus=np.nan_to_num(b[i] - lo[i]), color=col, thickness=2.2, width=5),
                      customdata=np.column_stack([lo[i], hi[i]]), hovertemplate="%{y}: %{x:.4g} [%{customdata[0]:.4g}, %{customdata[1]:.4g}]<extra></extra>")
    if ref is not None:
        f.add_vline(x=ref, line=dict(color=ZERO, width=1.3, dash="dot"))
    if true is not None:
        f.add_vline(x=true, line=dict(color=L2, width=2, dash="dash"))
        f.add_annotation(x=true, y=1, yref="paper", yanchor="bottom", text="true", showarrow=False)
    f.update_yaxes(categoryorder="array", categoryarray=n[::-1], type="category")
    f.update_xaxes(title_text=xtitle)
    return finish(f, height or max(210, 100 + 34 * len(b)), unified=False)


def groups(x, Y, ytitle="", xtitle="", vline=None, height=400, colors=None, dash=None, shade=None, markers=True, vtext="policy", bands=None):
    """Lines of several groups over time with the date of the policy."""
    f = go.Figure()
    for j, (n, y) in enumerate(Y.items()):
        c = (colors or {}).get(n, CAT[j % 8])
        if bands and n in bands:
            band(f, x, bands[n][0], bands[n][1], rgba(c, .16), n + " interval", show=False)
        f.add_scatter(x=x, y=y, name=n, mode="lines+markers" if markers else "lines", line=dict(color=c, width=2.4, dash=(dash or {}).get(n)), marker=dict(size=6), hovertemplate="%{y:.4g}<extra>" + n + "</extra>")
    for v in np.atleast_1d(vline) if vline is not None else []:
        f.add_vline(x=v, line=dict(color=INK, width=1.3, dash="dash"))
    if vline is not None and np.ndim(vline) == 0 and vtext:
        f.add_annotation(x=vline, y=1, yref="paper", yanchor="bottom", text=vtext, showarrow=False)
    if shade:
        f.add_vrect(x0=shade[0], x1=shade[1], fillcolor="rgba(246,170,28,.12)", line_width=0)
    f.update_xaxes(title_text=xtitle)
    f.update_yaxes(title_text=ytitle)
    return finish(f, height, True)


def love(names, S, xtitle="Standardised difference (absolute)", limit=.1, ab=True):
    """Balance before and after. S: name -> differences."""
    f = go.Figure()
    f.add_vrect(x0=0 if ab else -limit, x1=limit, fillcolor="rgba(0,184,148,.10)", line_width=0)
    first = np.abs(np.asarray(next(iter(S.values())), float))
    o = np.argsort(np.nan_to_num(first))
    nm = [str(names[i]) for i in o]
    if len(S) > 1:
        A = np.array([np.abs(np.asarray(v, float))[o] if ab else np.asarray(v, float)[o] for v in S.values()])
        for i in range(len(nm)):
            f.add_scatter(x=[np.nanmin(A[:, i]), np.nanmax(A[:, i])], y=[nm[i]] * 2, mode="lines", line=dict(color="rgba(140,120,80,.35)", width=1.4), showlegend=False, hoverinfo="skip")
    for j, (n, v) in enumerate(S.items()):
        v = np.asarray(v, float)[o]
        f.add_scatter(x=np.abs(v) if ab else v, y=nm, mode="markers", name=n, marker=dict(size=11, color=("#ec4647", "#00a37f", "#257de0", "#f2a600", "#6a4ce2", "#ee7fac", "#008a17", "#f47230")[j % 8], symbol=("circle", "diamond", "square", "triangle-up", "cross", "x", "star", "pentagon")[j % 8], line=dict(color="white", width=1)), hovertemplate="%{y}: %{x:.3f}<extra>" + n + "</extra>")
    f.add_vline(x=limit, line=dict(color=ZERO, width=1, dash="dot"))
    f.update_xaxes(title_text=xtitle, rangemode="tozero" if ab else "normal")
    f.update_yaxes(categoryorder="array", categoryarray=nm)
    return finish(f, max(280, 120 + 27 * len(nm)), True, False)


def mirror(a, b, names=("Treated", "Untreated"), xtitle="Propensity score", bins=36, wa=None, wb=None, rng=None, vlines=()):
    """Histogram of one group above the axis and of the other below."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    r = rng or (min(a.min(), b.min()), max(a.max(), b.max()))
    e = np.linspace(*r, bins + 1)
    ha, hb = np.histogram(a, e, weights=wa)[0], np.histogram(b, e, weights=wb)[0]
    ha, hb = 100 * ha / max(ha.sum(), 1e-300), 100 * hb / max(hb.sum(), 1e-300)
    m = (e[1:] + e[:-1]) / 2
    f = go.Figure()
    f.add_bar(x=m, y=ha, width=(e[1] - e[0]) * .92, name=names[0], marker_color=CAT[1], hovertemplate="%{y:.1f}%")
    f.add_bar(x=m, y=-hb, width=(e[1] - e[0]) * .92, name=names[1], marker_color=CAT[0], customdata=hb, hovertemplate="%{customdata:.1f}%")
    f.update_layout(barmode="overlay", bargap=0)
    for v in vlines:
        f.add_vline(x=v, line=dict(color=INK, width=1.3, dash="dash"))
    f.add_hline(y=0, line=dict(color=INK, width=1))
    h = ha.max() + hb.max()
    d = next((d for d in (.5, 1, 2, 5, 10, 20) if h / d <= 7), 25)
    t = np.arange(-np.ceil(hb.max() / d), np.ceil(ha.max() / d) + 1) * d
    f.update_yaxes(title_text="Share of the group, %", tickvals=t, ticktext=[f"{abs(v):g}" for v in t])
    f.update_xaxes(title_text=xtitle)
    return finish(f, 380, True, False)


def dens(G, xtitle="", weights=None, height=360, fill=True, vline=None, ytitle="Density"):
    """Smooth densities of several groups. G: name -> values."""
    f = go.Figure()
    al = np.concatenate([np.asarray(v, float) for v in G.values()])
    lo, hi = np.quantile(al, [.002, .998])
    x = np.linspace(lo - .06 * (hi - lo), hi + .06 * (hi - lo), 220)
    for j, (n, v) in enumerate(G.items()):
        v = np.asarray(v, float)
        if np.ptp(v) == 0 or len(v) < 3:
            continue
        w = (weights or {}).get(n)
        y = gaussian_kde(v, weights=w)(x)
        c = CAT[(1, 0, 2, 3, 4, 5, 6, 7)[j % 8]]
        f.add_scatter(x=x, y=y, name=n, mode="lines", line=dict(color=c, width=2.4), fill="tozeroy" if fill else None, fillcolor=rgba(c, .14), hovertemplate="%{y:.3g}<extra>" + n + "</extra>")
    if vline is not None:
        f.add_vline(x=vline, line=dict(color=INK, width=1.4, dash="dash"))
    f.update_xaxes(title_text=xtitle)
    f.update_yaxes(title_text=ytitle, rangemode="tozero")
    return finish(f, height, True)


def dist(draws, obs, xtitle="Statistic under the null hypothesis", names=("Simulated under the null", "Observed"), two=True):
    """Distribution of a statistic under the null with the observed value."""
    L, B, L2 = main()
    x = np.asarray(draws, float)
    x = x[np.isfinite(x)]
    n, e = np.histogram(x, min(50, max(12, int(np.sqrt(len(x))))))
    m = (e[1:] + e[:-1]) / 2
    ext = (np.abs(m) >= abs(obs)) if two else (m >= obs)
    f = go.Figure(go.Bar(x=m, y=n, width=(e[1] - e[0]) * .94, marker_color=[L if a else "#cfc3a6" for a in ext], name=names[0], hovertemplate="%{y} draws<extra></extra>"))
    f.add_vline(x=obs, line=dict(color=L2, width=2.6))
    f.add_annotation(x=obs, y=1, yref="paper", yanchor="bottom", text=f"{names[1].lower()} {obs:.3g}", showarrow=False)
    f.update_xaxes(title_text=xtitle)
    f.update_yaxes(title_text="Number of draws")
    return finish(f, 350, unified=False)


def spaghetti(x, Y, main_y, name, others="Placebo units", vline=None, ytitle="Gap", xtitle="", zero=True, height=420):
    """One path in front of many."""
    L, _, _ = main()
    f = go.Figure()
    Y = np.asarray(Y, float)
    X = np.tile(np.append(np.asarray(x, object), None), len(Y))
    f.add_scatter(x=X, y=np.column_stack([Y, np.full(len(Y), np.nan)]).ravel(), mode="lines", line=dict(color="rgba(140,130,110,.38)", width=1.1), name=others, hoverinfo="skip")
    f.add_scatter(x=x, y=main_y, mode="lines", line=dict(color=L, width=3), name=name, hovertemplate="%{y:.4g}<extra>" + name + "</extra>")
    if zero:
        f.add_hline(y=0, line=dict(color=ZERO, width=1))
    if vline is not None:
        f.add_vline(x=vline, line=dict(color=INK, width=1.3, dash="dash"))
    f.update_yaxes(title_text=ytitle)
    f.update_xaxes(title_text=xtitle)
    return finish(f, height, True)


def hbars(names, v, xtitle="", colors=None, height=None, fmt=".3f", sort=False, ref=None):
    """Horizontal bars, the first at the top."""
    L, _, L2 = main()
    v = np.asarray(v, float)
    o = np.argsort(-v) if sort else np.arange(len(v))
    n = [str(names[i]) for i in o]
    c = [colors[i] for i in o] if colors is not None else [L if v[i] >= 0 else L2 for i in o]
    f = go.Figure(go.Bar(y=n, x=v[o], orientation="h", marker=dict(color=c), text=[format(a, fmt) for a in v[o]], textposition="auto", hovertemplate="%{y}: %{x:.4g}<extra></extra>"))
    f.update_yaxes(categoryorder="array", categoryarray=n[::-1], type="category")
    f.update_xaxes(title_text=xtitle)
    if ref is not None:
        f.add_vline(x=ref, line=dict(color=INK, width=1.3, dash="dash"))
    return finish(f, height or max(230, 100 + 25 * len(n)), unified=False)


def scatter(x, y, xtitle="", ytitle="", group=None, size=None, fit=True, names=None, height=400, w=None, text=None, zero=False):
    """Points, with straight lines through each group."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    f = go.Figure()
    g = np.zeros(len(x), int) if group is None else np.asarray(group)
    for j, a in enumerate(np.unique(g)):
        m = g == a
        c = main()[0] if group is None else CAT[(0, 1, 2, 3, 4, 5, 6, 7)[j % 8]]
        nm = (names or {}).get(a, str(a)) if group is not None else "Observations"
        s = 7 if size is None else np.asarray(size)[m]
        f.add_scatter(x=x[m], y=y[m], mode="markers", name=nm, marker=dict(size=s, color=c, opacity=.6 if len(x) < 800 else .35, line=dict(color="white", width=.6)), text=None if text is None else np.asarray(text)[m], hovertemplate=("%{text}: " if text is not None else "") + "%{x:.4g}, %{y:.4g}<extra></extra>")
        if fit and m.sum() > 2 and np.ptp(x[m]) > 0:
            b = np.polyfit(x[m], y[m], 1, w=None if w is None else np.sqrt(np.asarray(w)[m]))
            r = np.array([x[m].min(), x[m].max()])
            f.add_scatter(x=r, y=np.polyval(b, r), mode="lines", line=dict(color=c, width=2.6), showlegend=False, hoverinfo="skip")
    if zero:
        f.add_hline(y=0, line=dict(color=ZERO, width=1))
        f.add_vline(x=0, line=dict(color=ZERO, width=1))
    f.update_xaxes(title_text=xtitle)
    f.update_yaxes(title_text=ytitle)
    return finish(f, height, group is not None, False)


def rd(bx, by, lines=(), c=0., xtitle="Score", ytitle="Outcome", n=None, lo=None, hi=None, height=430, h=None):
    """Binned means and curves on both sides of a cutoff. lines: (x, y, lower, upper) for each side."""
    L, B, L2 = main()
    bx, by = np.asarray(bx, float), np.asarray(by, float)
    f = go.Figure()
    if h is not None:
        f.add_vrect(x0=c - h[0], x1=c + h[1], fillcolor="rgba(246,170,28,.10)", line_width=0)
    for k, (m, col, nm) in enumerate(((bx < c, L2, "Below the cutoff"), (bx >= c, L, "Above the cutoff"))):
        e = None if lo is None else dict(type="data", symmetric=False, array=np.nan_to_num((np.asarray(hi) - by)[m]), arrayminus=np.nan_to_num((by - np.asarray(lo))[m]), color=rgba(col, .5) if col.startswith("#") else col, thickness=1.3, width=0)
        f.add_scatter(x=bx[m], y=by[m], mode="markers", name=nm, marker=dict(size=8 if n is None else 5 + 9 * np.sqrt(np.asarray(n)[m] / np.max(n)), color=col, opacity=.8, line=dict(color="white", width=.8)), error_y=e, hovertemplate="%{x:.4g}: %{y:.4g}<extra></extra>")
    for q, col in zip(lines, (L2, L)):
        if len(q) > 2 and q[2] is not None:
            band(f, q[0], q[2], q[3], rgba(col, .2) if col.startswith("#") else col, "Interval")
        f.add_scatter(x=q[0], y=q[1], mode="lines", line=dict(color=col, width=3), showlegend=False, hoverinfo="skip")
    f.add_vline(x=c, line=dict(color=INK, width=1.5, dash="dash"))
    f.update_xaxes(title_text=xtitle)
    f.update_yaxes(title_text=ytitle)
    return finish(f, height, True, False)


def curve(x, y, lo=None, hi=None, xtitle="", ytitle="", zero=False, vline=None, hline=None, height=380, markers=False, name="Estimate", more=None, ulo=None, uhi=None, logx=False):
    """One curve with its interval; more: name -> (x, y)."""
    L, B, L2 = main()
    f = go.Figure()
    if ulo is not None:
        band(f, x, ulo, uhi, "rgba(150,140,120,.22)", "Band for the whole curve", show=True)
    if lo is not None:
        band(f, x, lo, hi, B, "Interval", show=True)
    f.add_scatter(x=x, y=y, name=name, mode="lines+markers" if markers else "lines", line=dict(color=L, width=2.6), marker=dict(size=7), hovertemplate="%{y:.4g}")
    for j, (n, q) in enumerate((more or {}).items()):
        f.add_scatter(x=q[0], y=q[1], name=n, mode="lines", line=dict(color=CAT[j % 8], width=2, dash="dash"), hovertemplate="%{y:.4g}<extra>" + n + "</extra>")
    if zero:
        f.add_hline(y=0, line=dict(color=ZERO, width=1.2))
    if hline is not None:
        f.add_hline(y=hline, line=dict(color=L2, width=1.6, dash="dash"))
    for v in np.atleast_1d(vline) if vline is not None else []:
        f.add_vline(x=v, line=dict(color=INK, width=1.3, dash="dash"))
    f.update_xaxes(title_text=xtitle, type="log" if logx else None)
    f.update_yaxes(title_text=ytitle)
    return finish(f, height, bool(more) or lo is not None)


def steps(x, Y, xtitle="", ytitle="Cumulative share", height=380):
    """Distribution functions. Y: name -> values on x."""
    f = go.Figure()
    for j, (n, y) in enumerate(Y.items()):
        f.add_scatter(x=x, y=y, name=n, mode="lines", line=dict(color=CAT[(1, 0, 2, 3)[j % 4]], width=2.4, shape="hv"), hovertemplate="%{y:.3f}<extra>" + n + "</extra>")
    f.update_xaxes(title_text=xtitle)
    f.update_yaxes(title_text=ytitle)
    return finish(f, height, True)


def small(items, xtitle="", ytitle="", nc=3, h=240, zero=True, vline=None, legend=True):
    """Small figures. items: list of (title, {name: (x, y)}, band or None)."""
    nc = min(nc, len(items))
    nr = int(np.ceil(len(items) / nc))
    f = grid(nr, nc, [i[0] for i in items])
    seen = set()
    for q, (t, S, b) in enumerate(items):
        ro, co = q // nc + 1, q % nc + 1
        if b is not None:
            band(f, *b, main()[1], "Interval", ro, co, "b" not in seen)
            seen.add("b")
        for j, (n, (x, y)) in enumerate(S.items()):
            c = main()[0] if len(S) == 1 else CAT[(1, 0, 2, 3, 4, 5, 6, 7)[j % 8]]
            f.add_scatter(x=x, y=y, mode="lines", line=dict(color=c, width=2.1), name=n, legendgroup=n, showlegend=n not in seen and len(S) > 1, hovertemplate="%{y:.4g}<extra>" + n + "</extra>", row=ro, col=co)
            seen.add(n)
        if zero:
            f.add_hline(y=0, line=dict(color="#b5a88c", width=1), row=ro, col=co)
        if vline is not None:
            f.add_vline(x=vline[q] if isinstance(vline, (list, tuple)) else vline, line=dict(color=INK, width=1, dash="dash"), row=ro, col=co)
    f.update_yaxes(title_text=ytitle, col=1)
    f.update_xaxes(title_text=xtitle, row=nr)
    return finish(f, 100 + (h if nr > 1 else h + 60) * nr, legend and len(seen) > 1)


def timing(S, labels, tl, title="Region"):
    """Map of units and periods: untreated, treated, missing."""
    D = np.full((S.N, S.T), np.nan)
    D[S.id, S.ti] = S.D
    o = np.lexsort((np.arange(S.N), S.G))
    f = go.Figure(go.Heatmap(z=D[o], x=tl, y=[labels[i] for i in o], colorscale=[[0, "#dfe8f3"], [1, "#e07a00"]], zmin=0, zmax=1, showscale=False, xgap=1, ygap=1 if S.N < 90 else 0, hovertemplate="%{y}, %{x}: %{z}<extra></extra>"))
    f.add_scatter(x=[None], y=[None], mode="markers", marker=dict(size=12, color="#dfe8f3", symbol="square"), name="Untreated")
    f.add_scatter(x=[None], y=[None], mode="markers", marker=dict(size=12, color="#e07a00", symbol="square"), name="Treated")
    f.update_yaxes(type="category", showticklabels=S.N <= 45, title_text=title if S.N > 45 else "", showgrid=False)
    return finish(f, min(760, max(320, 120 + 13 * S.N)), True, False)


# ==================================================================== design and delivery
def _wrap(t, n):
    import textwrap
    return "<br>".join(textwrap.wrap(str(t), n)) or " "


def flow(levels, items):
    """Chain of results. levels: names of the columns; items: list of (level, text, note, colour or None)."""
    f = go.Figure()
    K = len(levels)
    by = [[q for q in items if q[0] == l] for l in levels]
    H = max(1, max(len(b) for b in by))
    for i, (l, b) in enumerate(zip(levels, by)):
        c = CAT[i % 8]
        f.add_annotation(x=i, y=H + .05, text=f"<b>{l}</b>", showarrow=False, font=dict(color=INK, size=14))
        for j, (_, t, n, col) in enumerate(b):
            y = H - (j + .5) * H / len(b)
            f.add_shape(type="rect", x0=i - .41, x1=i + .41, y0=y - .4, y1=y + .4, fillcolor=rgba(col or c, .16), line=dict(color=col or c, width=1.6))
            f.add_annotation(x=i, y=y, text=_wrap(t, 19) + (f"<br><span style='font-size:10px;color:#6b5a3a'>{_wrap(n, 24)}</span>" if n else ""), showarrow=False, font=dict(size=12, color=INK))
        if i + 1 < K and b and by[i + 1]:
            f.add_annotation(x=i + .575, y=H / 2, ax=i + .425, ay=H / 2, xref="x", yref="y", axref="x", ayref="y", showarrow=True, arrowhead=2, arrowwidth=2.4, arrowcolor=ZERO, text="")
    f.add_scatter(x=[0, K - 1], y=[0, H], mode="markers", marker=dict(opacity=0), showlegend=False, hoverinfo="skip")
    f.update_xaxes(visible=False, range=[-.5, K - .5])
    f.update_yaxes(visible=False, range=[-.1, H + .35])
    return finish(f, 150 + 92 * H, unified=False)


def timeline(rows, xtitle="", vlines=()):
    """rows: list of (lane, start, end, label, kind). A row without an end is a point."""
    f = go.Figure()
    kinds = list(dict.fromkeys(r[4] for r in rows))
    lanes = list(dict.fromkeys(r[0] for r in rows))
    seen = set()
    for l, a, b, t, k in rows:
        c = CAT[kinds.index(k) % 8]
        if b is not None and b != a:
            f.add_scatter(x=[a, b], y=[l, l], mode="lines", line=dict(color=rgba(c, .75), width=14), name=k, legendgroup=k, showlegend=k not in seen, hovertemplate=f"{t}<br>%{{x}}<extra>{k}</extra>")
        else:
            f.add_scatter(x=[a], y=[l], mode="markers", marker=dict(size=15, color=c, symbol="diamond", line=dict(color="white", width=1.4)), name=k, legendgroup=k, showlegend=k not in seen, hovertemplate=f"{t}<br>%{{x}}<extra>{k}</extra>")
        seen.add(k)
    for v, t in vlines:
        f.add_shape(type="line", x0=v, x1=v, y0=0, y1=1, yref="paper", line=dict(color=INK, width=1.4, dash="dash"))
        f.add_annotation(x=v, y=1, yref="paper", yanchor="bottom", text=t, showarrow=False)
    f.update_yaxes(categoryorder="array", categoryarray=lanes[::-1], type="category")
    f.update_xaxes(title_text=xtitle)
    return finish(f, max(260, 130 + 36 * len(lanes)), True, False)


def dagfig(g, x=None, y=None, Z=()):
    """The graph with its treatment, outcome, conditioning set and unmeasured variables."""
    pos = g.place()
    f = go.Figure()
    k = lambda n: "Treatment" if n == x else "Outcome" if n == y else "Held fixed" if n in Z else "Not measured" if n in g.latent else "Measured"
    C = {"Treatment": "#e07a00", "Outcome": "#0077b6", "Held fixed": "#2a9d5b", "Measured": "#9c8b6a", "Not measured": "#ffffff"}
    causal = g.causal(x, y) if x and y else set()
    H = max(1, max(abs(p[1]) for p in pos.values()))
    W = max(1, max(p[0] for p in pos.values()))
    for b, P in g.par.items():
        for a in P:
            on = a in causal | {x} and b in causal
            (x0, y0), (x1, y1) = pos[a], pos[b]
            col = "#e07a00" if on else "#b9a988"
            mid = [n for n in pos if n not in (a, b) and abs((x1 - x0) * (pos[n][1] - y0) - (y1 - y0) * (pos[n][0] - x0)) < .12 and min(x0, x1) < pos[n][0] < max(x0, x1)]
            if mid:                                                                          # go round a node that lies on the line
                s = .42 if y0 + y1 <= 0 else -.42
                t = np.linspace(0, 1, 30)
                xm, ym = (x0 + x1) / 2, (y0 + y1) / 2 - s * 1.7
                X, Y = (1 - t) ** 2 * x0 + 2 * t * (1 - t) * xm + t ** 2 * x1, (1 - t) ** 2 * y0 + 2 * t * (1 - t) * ym + t ** 2 * y1
                f.add_scatter(x=X[:27], y=Y[:27], mode="lines", line=dict(color=col, width=2.6 if on else 1.7), showlegend=False, hoverinfo="skip")
                f.add_annotation(x=x1, y=y1, ax=X[25], ay=Y[25], xref="x", yref="y", axref="x", ayref="y", showarrow=True, arrowhead=2, arrowsize=1.1, arrowwidth=2.6 if on else 1.7, arrowcolor=col, standoff=17, text="")
            else:
                f.add_annotation(x=x1, y=y1, ax=x0, ay=y0, xref="x", yref="y", axref="x", ayref="y", showarrow=True, arrowhead=2, arrowsize=1.1, arrowwidth=2.6 if on else 1.7, arrowcolor=col, standoff=17, startstandoff=15, text="")
    for q, c in C.items():
        N = [n for n in g.nodes if k(n) == q]
        if N:
            f.add_scatter(x=[pos[n][0] for n in N], y=[pos[n][1] for n in N], mode="markers+text", text=N, textposition="bottom center", textfont=dict(size=13, color=INK), name=q,
                          marker=dict(size=27, color=c, line=dict(color="#8a7a5c" if q == "Not measured" else "white", width=2)), hovertemplate="%{text}<extra>" + q + "</extra>")
    f.update_xaxes(visible=False, range=[-.45, W + .45])
    f.update_yaxes(visible=False, range=[-H - .75, H + .6])
    return finish(f, min(640, 230 + 105 * int(2 * H + 1)), True, False)


def funnelfig(stages, G):
    """Shares that reach every stage. G: {group: counts}."""
    f = go.Figure()
    for j, (n, v) in enumerate(G.items()):
        v = np.asarray(v, float)
        if len(G) == 1:
            f.add_trace(go.Funnel(y=stages, x=v, name=n, textinfo="value+percent initial", marker=dict(color=[CAT[i % 8] for i in range(len(v))]), connector=dict(fillcolor="rgba(246,170,28,.12)", line=dict(width=0)), hovertemplate="%{y}: %{x:,.0f}<extra></extra>"))
        else:
            f.add_scatter(x=stages, y=100 * v / v[0], name=n, mode="lines+markers", line=dict(color=CAT[j % 8], width=2.3), marker=dict(size=8), hovertemplate="%{y:.1f}%<extra>" + n + "</extra>")
    if len(G) > 1:
        f.update_yaxes(title_text="Share of the first stage, %", rangemode="tozero")
    return finish(f, 400, len(G) > 1, len(G) > 1)


def control(names, v, n, p, xtitle="Cases", ytitle="Share", z=(1.96, 3.09)):
    """Funnel plot of institutions: share against size, with the limits that chance explains."""
    L, B, L2 = main()
    n, v = np.asarray(n, float), np.asarray(v, float)
    g = np.linspace(max(n.min() * .8, 1), n.max() * 1.05, 120)
    f = go.Figure()
    for q, t, c in zip(z[::-1], ("Limits of 99.8%", "Limits of 95%"), (rgba(CAT[0], .12), rgba(CAT[0], .22))):
        s = np.sqrt(p * (1 - p) / g)
        band(f, g, np.clip(p - q * s, 0, 1), np.clip(p + q * s, 0, 1), c, t, show=True)
    s = np.sqrt(p * (1 - p) / n)
    o = np.abs(v - p) > z[1] * s
    f.add_hline(y=p, line=dict(color=ZERO, width=1.3, dash="dot"))
    for m, t, c in ((~o, "Within the limits", CAT[0]), (o, "Outside", "#c1121f")):
        if m.any():
            f.add_scatter(x=n[m], y=v[m], mode="markers+text" if t == "Outside" else "markers", text=[str(names[i]) for i in np.flatnonzero(m)], textposition="top center", name=t, marker=dict(size=11, color=c, line=dict(color="white", width=1.2)), hovertemplate="%{text}: %{y:.3f} (%{x:.0f})<extra></extra>")
    f.update_xaxes(title_text=xtitle)
    f.update_yaxes(title_text=ytitle)
    return finish(f, 420, True, False)


def lorenz(P, xtitle="Share of the population, from the poorest", ytitle="Share of the programme"):
    """Concentration curves. P: {name: (x, y)}."""
    f = go.Figure()
    f.add_scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(color=ZERO, dash="dash", width=1.4), name="Equal shares", hoverinfo="skip")
    for j, (n, (a, b)) in enumerate(P.items()):
        f.add_scatter(x=a, y=b, mode="lines", name=n, line=dict(color=CAT[j % 8], width=2.6), hovertemplate="%{x:.0%}: %{y:.1%}<extra>" + n + "</extra>")
    f.update_xaxes(title_text=xtitle, range=[0, 1], tickformat=".0%")
    f.update_yaxes(title_text=ytitle, range=[0, 1], tickformat=".0%")
    return finish(f, 430, True, False)


def hist(x, xtitle="", bins=None, vline=None, height=340, ytitle="Rows", w=None):
    """Plain histogram; whole numbers get one bar each."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    u = np.unique(x)
    f = go.Figure()
    if len(u) <= 30:
        f.add_bar(x=u, y=[(x == v).sum() for v in u], marker_color=CAT[0], hovertemplate="%{x:.4g}: %{y}<extra></extra>", showlegend=False)
        if len(u) <= 15:
            f.update_xaxes(tickvals=u, ticktext=[f"{v:.3g}" for v in u])
    else:
        e = np.linspace(x.min(), x.max(), (bins or int(np.clip(np.sqrt(len(x)), 12, 50))) + 1)
        h = np.histogram(x, e)[0]
        f.add_bar(x=(e[1:] + e[:-1]) / 2, y=h, width=(e[1] - e[0]) * .94, marker_color=CAT[0], hovertemplate="%{x:.4g}: %{y}<extra></extra>", showlegend=False)
    if vline is not None:
        f.add_vline(x=vline, line=dict(color=INK, width=1.4, dash="dash"))
    f.update_xaxes(title_text=xtitle)
    f.update_yaxes(title_text=ytitle)
    return finish(f, height, False)


def contour(x, y, Z, xtitle="", ytitle="", crit=None, points=(), height=470, ncon=14, fmt=".3g", ctext="limit"):
    """Lines of equal value. crit: one value drawn as a thick line; points: (x, y, text)."""
    f = go.Figure()
    f.add_contour(x=x, y=y, z=Z, colorscale=scale(), ncontours=ncon, opacity=.8, contours=dict(showlabels=True, labelfont=dict(size=11, color="#3b362c")), line=dict(width=1), colorbar=dict(thickness=12, tickformat=fmt), hovertemplate="%{x:.3g}, %{y:.3g}: %{z:.4g}<extra></extra>")
    if crit is not None and np.nanmin(Z) < crit < np.nanmax(Z):
        f.add_contour(x=x, y=y, z=Z, contours=dict(start=crit, end=crit, size=1, coloring="lines", showlabels=False), colorscale=[[0, "#c2410c"], [1, "#c2410c"]], line=dict(width=3.2), showscale=False, name=ctext, hoverinfo="skip")
    for a, b, t in points:
        f.add_scatter(x=[a], y=[b], mode="markers+text", text=[t], textposition="top right", marker=dict(size=10, symbol="diamond", color="#c2410c", line=dict(color="white", width=1.2)), showlegend=False, cliponaxis=False, hovertemplate=t + "<extra></extra>")
    f.update_xaxes(title_text=xtitle)
    f.update_yaxes(title_text=ytitle)
    return finish(f, height, False, False)


def netplace(M, tiers=None):
    """Layers from left to right along the arrows; few crossings."""
    p = len(M)
    D = (M == 2) & (M.T != 2)
    lay = np.zeros(p, int)
    if tiers is not None:
        lay = np.array(tiers)
        lay = np.unique(lay, return_inverse=True)[1]
    else:
        for _ in range(p):
            new = np.array([max([lay[i] + 1 for i in np.flatnonzero(D[:, j])], default=0) for j in range(p)])
            if (new == lay).all():
                break
            lay = np.minimum(new, p - 1)
        for j in range(p):                                                                   # sources stand beside their first effect
            k = np.flatnonzero(D[j])
            if not D[:, j].any() and len(k):
                lay[j] = max(lay[k].min() - 1, 0)
        if lay.max() == 0:
            a = np.pi / 2 - 2 * np.pi * np.arange(p) / p
            return {j: (1.6 * np.cos(a[j]), 1.6 * np.sin(a[j])) for j in range(p)}, True
    y = np.zeros(p)
    G = [list(np.flatnonzero(lay == l)) for l in range(lay.max() + 1)]
    for g in G:
        y[g] = np.arange(len(g)) - (len(g) - 1) / 2
    A = (M > 0).astype(float)
    for _ in range(12):
        for g in G + G[::-1]:
            if len(g) > 1:
                b = [(A[j] @ y / A[j].sum()) if A[j].any() else y[j] for j in g]
                o = np.argsort(b, kind="stable")
                y[np.array(g)[o]] = np.arange(len(g)) - (len(g) - 1) / 2
    for l, g in enumerate(G):                                                                # single nodes leave the middle line a little
        if len(g) == 1:
            y[g[0]] = .38 * (-1) ** l
    return {j: (float(lay[j]) * 1.25, float(-y[j])) for j in range(p)}, False


def netfig(M, names, val=None, prob=None, x=None, y=None, tiers=None, pos=None, height=None, digits=2, dash=None, both="Hidden common cause", small=False):
    """Graph with marks: arrow, tail or circle at both ends. val: numbers on the edges; prob: how often the edge returns (width and strength of the line)."""
    p = len(M)
    P, circ = netplace(M, tiers) if pos is None else (pos, False)
    f = go.Figure()
    X, Y = np.array([P[j][0] for j in range(p)]), np.array([P[j][1] for j in range(p)])
    D = (M == 2) & (M.T == 3)
    on = np.zeros((p, p), bool)
    if x is not None and y is not None:
        R = D | np.eye(p, dtype=bool)
        for _ in range(p):
            R = R | (R.astype(int) @ R.astype(int) > 0)
        on = D & R[x][:, None] & R[:, y][None]
    seen = set()
    for i in range(p):
        for j in range(i + 1, p):
            if not M[i, j] and not M[j, i]:
                continue
            o = on[i, j] or on[j, i]
            bi = M[i, j] == 2 and M[j, i] == 2
            q = 1. if prob is None else float(prob[i, j])
            c = "#e07a00" if o else "#7a5195" if bi else "#4d7ea8" if D[i, j] or D[j, i] else "#8d99a6"
            w = 1.2 + 2.6 * q
            k = "On a path from cause to outcome" if o else both if bi else "Arrow" if D[i, j] or D[j, i] else "Direction open"
            a, b = np.array([X[i], Y[i]]), np.array([X[j], Y[j]])
            d = b - a
            L = np.linalg.norm(d)
            n = np.array([-d[1], d[0]]) / max(L, 1e-9)
            mid = [m for m in range(p) if m not in (i, j) and abs(n @ (np.array([X[m], Y[m]]) - a)) < .22 and 0 < d @ (np.array([X[m], Y[m]]) - a) < L * L]
            h = (.34 + .12 * L) * (1 if n[1] * (a[1] + b[1]) >= 0 else -1) if mid else 0.
            t = np.linspace(0, 1, 41)[:, None]
            C = (1 - t) ** 2 * a + 2 * t * (1 - t) * ((a + b) / 2 + 2 * h * n) + t ** 2 * b
            ds = np.linalg.norm(C - a, axis=1), np.linalg.norm(C - b, axis=1)
            r = .15 if not circ else .2
            C = C[(ds[0] > r) & (ds[1] > r)]
            if len(C) < 4:
                continue
            ln = dict(color=rgba(c, .45 + .55 * q), width=w, dash="dash" if q < .5 or (dash is not None and dash[i, j]) else None)
            ht = f"{names[i]} – {names[j]}" + (f"<br>returns in {100 * q:.0f}%" if prob is not None else "")
            f.add_scatter(x=C[:, 0], y=C[:, 1], mode="lines", line=ln, name=k, legendgroup=k, showlegend=k not in seen, hovertemplate=ht + "<extra></extra>")
            seen.add(k)
            for e, (u, v) in (((M[i, j]), (C[-1], C[-4])), ((M[j, i]), (C[0], C[3]))):
                if e == 2:
                    f.add_annotation(x=u[0], y=u[1], ax=v[0], ay=v[1], xref="x", yref="y", axref="x", ayref="y", showarrow=True, arrowhead=2, arrowsize=max(.8, 2.6 / w), arrowwidth=w, arrowcolor=rgba(c, .45 + .55 * q), text="")
                elif e == 1:
                    f.add_scatter(x=[u[0]], y=[u[1]], mode="markers", marker=dict(size=10, color="white", line=dict(color=c, width=2)), showlegend=False, hoverinfo="skip")
            if val is not None:
                v = val[i, j] if (D[i, j] or not D[j, i]) else val[j, i]
                if np.isfinite(v) and v != 0:
                    m = C[int(len(C) * .5)]
                    f.add_annotation(x=m[0], y=m[1], text=f"{v:.{digits}f}", showarrow=False, bgcolor="rgba(255,255,255,.9)", borderpad=1, font=dict(size=11))
    col = ["#e07a00" if j == x else "#0077b6" if j == y else "#fff3d1" for j in range(p)]
    f.add_scatter(x=X, y=Y, mode="markers", marker=dict(size=20 if small else 30, color=col, line=dict(color=["white" if j in (x, y) else "#c98a00" for j in range(p)], width=2)), text=list(names), hovertemplate="%{text}<extra></extra>", showlegend=False)
    for j in range(p):
        f.add_annotation(x=X[j], y=Y[j], yshift=-18 if small else -25, text=f"<b>{names[j]}</b>", showarrow=False, font=dict(size=11 if small else 12.5, color=INK), bgcolor="rgba(255,255,255,.75)", borderpad=1)
    dx, dy = max(np.ptp(X), 1), max(np.ptp(Y), 1)
    f.update_xaxes(visible=False, range=[X.min() - .35 - .04 * dx, X.max() + .35 + .04 * dx])
    f.update_yaxes(visible=False, range=[Y.min() - .6, Y.max() + .5])
    return finish(f, height or min(680, int(210 + 95 * dy + 30)), len(seen) > 1, False)
