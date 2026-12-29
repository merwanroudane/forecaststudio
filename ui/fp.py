"""Figures of forecasting: fans, forecast distributions, origins, horizons, calibration, seasons, regimes.

Developed by Dr Merwan Roudane (merwanroudane920@gmail.com, https://github.com/merwanroudane).
"""
import numpy as np
import plotly.graph_objects as go
from scipy import stats
from .colors import CAT, resolve_colorscale
from .plots import INK, SOFT, S, band, finish, grid, main, rgba, scale

NOW = "#8a7a5c"


def fan(x, y, xf, mean, Q, taus, ytitle="", fit=None, actual=None, median=None, other=None, tail=None, height=460):
    """History, forecast and nested intervals of 50, 80, 95 and 99%. Q: H x taus."""
    L, _, L2 = main()
    t = tail or max(3 * len(xf), min(len(y), 60 if len(y) < 200 else 10 * len(xf)))
    x, y = np.asarray(x)[-t:], np.asarray(y, float)[-t:]
    X = np.concatenate([x[-1:], np.asarray(xf)])
    f = go.Figure()
    for l, a in ((99, .10), (95, .16), (80, .24), (50, .36)):
        lo, hi = (np.array([np.interp(p, taus, q) for q in Q]) for p in ((1 - l / 100) / 2, (1 + l / 100) / 2))
        band(f, X, np.r_[y[-1], lo], np.r_[y[-1], hi], rgba(L, a), f"{l}%", show=True)
    f.add_scatter(x=x, y=y, name="Data", mode="lines", line=dict(color=INK, width=2), hovertemplate="%{y:.5g}")
    if fit is not None:
        f.add_scatter(x=x, y=np.asarray(fit, float)[-t:], name="Fitted, one step", mode="lines", line=dict(color=CAT[2], width=1.3, dash="dot"), hovertemplate="%{y:.5g}")
    f.add_scatter(x=X, y=np.r_[y[-1], mean], name="Forecast", mode="lines+markers" if len(xf) <= 36 else "lines", line=dict(color=L, width=2.8), marker=dict(size=6), hovertemplate="%{y:.5g}")
    if median is not None:
        f.add_scatter(x=X, y=np.r_[y[-1], median], name="Median", mode="lines", line=dict(color=L2, width=1.6, dash="dash"), hovertemplate="%{y:.5g}")
    for j, (n, v) in enumerate((other or {}).items()):
        f.add_scatter(x=X, y=np.r_[y[-1], v], name=n, mode="lines", line=dict(color=CAT[(1, 2, 3, 4, 6, 7)[j % 6]], width=1.7, dash=("dash", "dot", "dashdot")[j % 3]), hovertemplate="%{y:.5g}")
    if actual is not None:
        f.add_scatter(x=xf, y=actual, name="What happened", mode="markers", marker=dict(size=8, color=L2, line=dict(color="white", width=1)), hovertemplate="%{y:.5g}")
    f.add_vline(x=x[-1], line=dict(color=NOW, width=1.2, dash="dash"))
    f.update_yaxes(title_text=ytitle)
    return finish(f, height, True)


def _dens(q, taus, g):
    """Density from quantiles, smooth."""
    u = np.interp(np.linspace(taus[0], taus[-1], 400), taus, q)
    h = max(1.06 * min(u.std(), (np.quantile(u, .75) - np.quantile(u, .25)) / 1.34 or u.std()) * 400 ** -.2 * 1.5, 1e-12)
    return np.exp(-.5 * ((g[:, None] - u) / h) ** 2).mean(1) / h / np.sqrt(2 * np.pi)


def ridges(Q, taus, labels, xtitle="", last=None):
    """Forecast distribution at each horizon, one above the other."""
    H = len(Q)
    pick = np.unique(np.linspace(0, H - 1, min(H, 9)).astype(int))
    g = np.linspace(Q[pick].min(), Q[pick].max(), 260)
    C = [c for _, c in resolve_colorscale(S["scale"], max(len(pick) + 2, 3))]
    f = go.Figure()
    D = [_dens(Q[h], taus, g) for h in pick]
    for i, h in list(enumerate(pick))[::-1]:
        d = D[i] / D[i].max() * 1.5
        c = C[i + 1]
        f.add_scatter(x=np.r_[g, g[::-1]], y=np.r_[i + d, np.full(len(g), float(i))], fill="toself", fillcolor=rgba(c, .62) if c.startswith("#") else c, line=dict(color="white", width=1.2), mode="lines", name=labels[h], hoverinfo="skip")
    f.add_scatter(x=[np.interp(.5, taus, Q[h]) for h in pick], y=np.arange(len(pick)) + .06, mode="markers", marker=dict(color=INK, size=7, symbol="line-ns-open", line=dict(width=2)), hovertemplate="median %{x:.5g}<extra></extra>")
    if last is not None:
        f.add_vline(x=last, line=dict(color=NOW, width=1.3, dash="dash"), annotation_text="last value")
    f.update_yaxes(tickvals=list(range(len(pick))), ticktext=[labels[h] for h in pick], showgrid=False)
    f.update_xaxes(title_text=xtitle)
    return finish(f, 150 + 42 * len(pick), False, False)


def origins(x, y, F, ends, H, xt, ytitle=""):
    """The path that was forecast from each date, over what happened."""
    a = max(0, ends[0] - max(12, 2 * H))
    f = go.Figure()
    f.add_scatter(x=np.asarray(x)[a:], y=np.asarray(y)[a:], name="What happened", mode="lines", line=dict(color=INK, width=2.4), hovertemplate="%{y:.5g}")
    C = [c for _, c in resolve_colorscale(S["scale"], len(ends) + 2)]
    for i, e in enumerate(ends):
        f.add_scatter(x=np.asarray(xt)[e - 1:e + H], y=np.r_[y[e - 1], F[i]], mode="lines+markers" if H <= 12 else "lines", line=dict(color=C[i + 1], width=1.6), marker=dict(size=4), name="Forecasts from each date", legendgroup="f", showlegend=i == 0, hovertemplate="%{y:.5g}<extra></extra>")
    f.update_yaxes(title_text=ytitle)
    return finish(f, 420, True)


def horizons(M, names, ytitle="RMSE"):
    """A criterion by horizon, one line for each method; the first is the method of the page."""
    f = go.Figure()
    h = np.arange(1, len(M[0]) + 1)
    for j, (n, v) in enumerate(zip(names, M)):
        f.add_scatter(x=h, y=v, name=n, mode="lines+markers", line=dict(color=main()[0] if j == 0 else CAT[(1, 2, 3, 4, 6, 7, 5)[(j - 1) % 7]], width=3 if j == 0 else 1.7, dash=None if j == 0 else "dot"), marker=dict(size=7 if j == 0 else 5), hovertemplate="%{y:.4g}")
    f.update_xaxes(title_text="Horizon")
    f.update_yaxes(title_text=ytitle, rangemode="tozero")
    return finish(f, 380, True)


def calibration(levels, cov, z):
    """Coverage of the intervals, and where the outcomes fell in the forecast distribution."""
    L, B, L2 = main()
    f = grid(1, 2, ["Coverage: observed against promised, %", "Position of the outcomes in the distribution"])
    f.add_scatter(x=[45, 100], y=[45, 100], mode="lines", line=dict(color=L2, width=1.6, dash="dash"), showlegend=False, hoverinfo="skip", row=1, col=1)
    f.add_scatter(x=levels, y=cov, mode="lines+markers", line=dict(color=L, width=2.6), marker=dict(size=9), showlegend=False, hovertemplate="promised %{x}%: %{y:.1f}%<extra></extra>", row=1, col=1)
    z = z[np.isfinite(z)]
    k = 10 if len(z) >= 40 else 5
    c = np.histogram(z, np.linspace(0, 1, k + 1))[0]
    f.add_bar(x=(np.arange(k) + .5) / k, y=c, width=.94 / k, marker=dict(color=rgba(L, .65)), showlegend=False, hovertemplate="%{y} outcomes<extra></extra>", row=1, col=2)
    w = 1.96 * np.sqrt(len(z) / k * (1 - 1 / k))
    for v, d in ((len(z) / k, None), (len(z) / k - w, "dot"), (len(z) / k + w, "dot")):
        f.add_hline(y=max(v, 0), line=dict(color=L2, width=1.6, dash=d or "solid"), row=1, col=2)
    f.update_xaxes(title_text="Promised", row=1, col=1)
    f.update_xaxes(title_text="Quantile of the forecast", row=1, col=2)
    return finish(f, 360, False, False)


def errmap(E, tl):
    """Errors by origin and horizon."""
    m = np.nanmax(np.abs(E)) or 1
    f = go.Figure(go.Heatmap(z=E.T, x=tl, y=np.arange(1, E.shape[1] + 1), colorscale=resolve_colorscale("Blue-red"), zmin=-m, zmax=m, colorbar=dict(title="Error", thickness=13), hovertemplate="from %{x}, horizon %{y}: %{z:.4g}<extra></extra>"))
    f.update_yaxes(title_text="Horizon", showgrid=False)
    f.update_xaxes(title_text="Date of the forecast", type="category")
    return finish(f, 330, False, False)


def season(y, s, t0=0, names=None):
    """Every cycle over the season, and the mean of each season."""
    L, _, L2 = main()
    n = len(y)
    f = grid(1, 2, ["One line for each cycle", "Values of each season through time, with their mean"])
    k = n // s + 1
    C = [c for _, c in resolve_colorscale(S["scale"], k + 1)]
    for j in range(k):
        i = np.arange(j * s, min((j + 1) * s, n))
        if len(i) > 1:
            f.add_scatter(x=i % s + 1, y=y[i], mode="lines", line=dict(color=C[j], width=1.5), showlegend=False, hovertemplate=f"cycle {j + 1}: %{{y:.4g}}<extra></extra>", row=1, col=1)
    if s <= 31:
        for q in range(s):
            v = y[q::s]
            x = q + 1 + np.linspace(-.38, .38, len(v))
            f.add_scatter(x=x, y=v, mode="lines", line=dict(color=L, width=1.4), showlegend=False, hovertemplate="%{y:.4g}<extra></extra>", row=1, col=2)
            f.add_scatter(x=[q + .62, q + 1.38], y=[v.mean()] * 2, mode="lines", line=dict(color=L2, width=2.6), showlegend=False, hovertemplate="mean %{y:.4g}<extra></extra>", row=1, col=2)
    f.update_xaxes(title_text="Season")
    return finish(f, 360, False, False)


def view(x, y, outs=(), brk=None, slope=None, ytitle=""):
    """The series with its trend, unusual values, level shifts and break."""
    L, _, L2 = main()
    f = go.Figure()
    f.add_scatter(x=x, y=y, name="Series", mode="lines", line=dict(color=L, width=2), hovertemplate="%{y:.5g}")
    n = len(y)
    if n > 12:
        from statsmodels.nonparametric.smoothers_lowess import lowess
        f.add_scatter(x=x, y=lowess(y, np.arange(n), .4, return_sorted=False), name="Smooth trend", mode="lines", line=dict(color=CAT[2], width=2, dash="dash"), hovertemplate="%{y:.5g}")
    x = np.asarray(x)
    for k, nm, sy, c in (("LS", "Level shift", "triangle-up", CAT[1]), ("AO", "Outlier", "circle", CAT[7]), ("TC", "Temporary change", "diamond", CAT[4])):
        i = [q[0] for q in outs if q[1] == k and q[0] < n]
        if i:
            f.add_scatter(x=x[i], y=y[i], name=nm, mode="markers", marker=dict(size=11, symbol=sy, color=c, line=dict(color="white", width=1.2)), hovertemplate="%{y:.5g}")
    if brk is not None:
        f.add_vline(x=x[brk], line=dict(color=INK, width=1.4, dash="dash"))
        f.add_scatter(x=[None], y=[None], mode="lines", line=dict(color=INK, dash="dash", width=1.4), name="Break")
    f.update_yaxes(title_text=ytitle)
    return finish(f, 400, True)


def correl(r, p, n, s=1):
    L, _, L2 = main()
    f = grid(1, 2, ["Autocorrelation", "Partial autocorrelation"])
    k = np.arange(1, len(r) + 1)
    for c, v in ((1, r), (2, p)):
        f.add_bar(x=k, y=v, width=.6, marker=dict(color=[CAT[1] if s > 1 and j % s == 0 else L for j in k]), showlegend=False, hovertemplate="lag %{x}: %{y:.3f}<extra></extra>", row=1, col=c)
        for g in (-1, 1):
            f.add_hline(y=g * 1.96 / np.sqrt(n), line=dict(color=L2, width=1.4, dash="dash"), row=1, col=c)
    f.update_xaxes(title_text="Lag")
    return finish(f, 310, False, False)


def regime(x, y, r, names, ytitle=""):
    """The series, coloured by its regime."""
    f = go.Figure()
    y = np.asarray(y, float)
    f.add_scatter(x=x, y=y, mode="lines", line=dict(color="#b8ad97", width=1.4), showlegend=False, hoverinfo="skip")
    for j, n in enumerate(names):
        i = np.flatnonzero(np.asarray(r) == j)
        f.add_scatter(x=np.asarray(x)[i], y=y[i], name=n, mode="markers", marker=dict(size=6, color=CAT[j % 8]), hovertemplate="%{y:.5g}")
    f.update_yaxes(title_text=ytitle)
    return finish(f, 380, True)


def probs(x, P, names):
    f = go.Figure()
    for j, n in enumerate(names):
        f.add_scatter(x=x, y=P[:, j], name=n, mode="lines", stackgroup="p", line=dict(width=.6, color=CAT[j % 8]), fillcolor=rgba(CAT[j % 8], .55), hovertemplate="%{y:.2f}")
    f.update_yaxes(title_text="Probability", range=[0, 1])
    return finish(f, 330, True)


def stack(xf, M, names, ytitle=""):
    f = go.Figure()
    for j, n in enumerate(names):
        f.add_bar(x=xf, y=M[:, j], name=n, marker=dict(color=CAT[j % 8]), hovertemplate="%{y:.4g}")
    f.update_layout(barmode="relative")
    f.update_yaxes(title_text=ytitle)
    return finish(f, 380, True)


def others(x, past, xf, future, lo, hi, names, H):
    k = len(names)
    nc = min(3, k)
    nr = int(np.ceil(k / nc))
    L, B, L2 = main()
    f = grid(nr, nc, list(names))
    t = max(3 * H, 40)
    for j in range(k):
        ro, co = j // nc + 1, j % nc + 1
        X = np.concatenate([np.asarray(x)[-1:], np.asarray(xf)])
        a = past[-1, j]
        if lo is not None:
            band(f, X, np.r_[a, lo[:, j]], np.r_[a, hi[:, j]], B, "95%", ro, co, False)
        f.add_scatter(x=np.asarray(x)[-t:], y=past[-t:, j], mode="lines", line=dict(color=INK, width=1.7), showlegend=False, hovertemplate="%{y:.4g}<extra></extra>", row=ro, col=co)
        f.add_scatter(x=X, y=np.r_[a, future[:, j]], mode="lines", line=dict(color=L, width=2.4), showlegend=False, hovertemplate="%{y:.4g}<extra></extra>", row=ro, col=co)
    return finish(f, 90 + 230 * nr, False)


def fitted(x, y, fit, ytitle=""):
    """Actual against fitted: through time and as points."""
    L, _, L2 = main()
    f = grid(1, 2, ["Actual and one-step fitted values", "Fitted against actual"], column_widths=[.68, .32])
    f.add_scatter(x=x, y=y, mode="lines", line=dict(color=INK, width=1.8), name="Actual", hovertemplate="%{y:.5g}", row=1, col=1)
    f.add_scatter(x=x, y=fit, mode="lines", line=dict(color=L, width=1.6), name="Fitted", hovertemplate="%{y:.5g}", row=1, col=1)
    i = np.isfinite(fit)
    f.add_scatter(x=np.asarray(fit)[i], y=np.asarray(y)[i], mode="markers", marker=dict(size=5, color=rgba(L, .6)), showlegend=False, hovertemplate="fitted %{x:.4g}, actual %{y:.4g}<extra></extra>", row=1, col=2)
    a, b = np.nanmin(y), np.nanmax(y)
    f.add_scatter(x=[a, b], y=[a, b], mode="lines", line=dict(color=L2, width=1.6, dash="dash"), showlegend=False, hoverinfo="skip", row=1, col=2)
    f.update_xaxes(title_text="Fitted", row=1, col=2)
    f.update_yaxes(title_text=ytitle, row=1, col=1)
    return finish(f, 390, True, False)


def spread(x, y, xf, P, ytitle="", k=40):
    """A sample of simulated futures, each with its own path."""
    L, _, L2 = main()
    t = max(3 * len(xf), 40)
    f = go.Figure()
    X = np.concatenate([np.asarray(x)[-1:], np.asarray(xf)])
    C = [c for _, c in resolve_colorscale(S["scale"], 12)]
    lo, hi = np.quantile(P, [.005, .995])
    for j in range(min(k, len(P))):
        f.add_scatter(x=X, y=np.r_[y[-1], np.clip(P[j], lo, hi)], mode="lines", line=dict(color=C[j % 12], width=.9), opacity=.55, showlegend=False, hoverinfo="skip")
    f.add_scatter(x=np.asarray(x)[-t:], y=np.asarray(y)[-t:], mode="lines", line=dict(color=INK, width=2), name="Data", hovertemplate="%{y:.5g}")
    f.add_scatter(x=X, y=np.r_[y[-1], P.mean(0)], mode="lines", line=dict(color=L2, width=2.6), name="Mean of the paths", hovertemplate="%{y:.5g}")
    f.update_yaxes(title_text=ytitle)
    return finish(f, 390, True)


def options(x, y, xf, D, ytitle="", t=None):
    """Forecasts under several choices."""
    t = t or max(3 * len(xf), 36)
    f = go.Figure()
    X = np.concatenate([np.asarray(x)[-1:], np.asarray(xf)])
    f.add_scatter(x=np.asarray(x)[-t:], y=np.asarray(y)[-t:], mode="lines", line=dict(color=INK, width=2), name="Data", hovertemplate="%{y:.5g}")
    C = CAT if len(D) <= 8 else [c for _, c in resolve_colorscale(S["scale"], len(D) + 1)]
    for j, (n, v) in enumerate(D.items()):
        f.add_scatter(x=X, y=np.r_[y[-1], v], mode="lines", line=dict(color=C[j % len(C)], width=2), name=str(n), hovertemplate="%{y:.5g}")
    f.update_yaxes(title_text=ytitle)
    return finish(f, 410, True)
