"""Surfaces and heat maps shared by the pages that are not about quantiles: responses through time, news and variance, pairs of dates and of thresholds."""
import numpy as np
import pandas as pd
import streamlit as st
from engine import ardl as A, lsq
from ui import plots as pl
from .qhelp import heat, maps, surface

P_ = "session"


def shades():
    s = pl.scale()
    return dict(cs=s, mesh=True, eye="Front left", mid=False)


def dates(p, t):
    x = p.time(t)
    return [pd.Timestamp(a).strftime("%Y-%m-%d") for a in x] if np.asarray(x).dtype.kind == "M" else [float(a) for a in x]


def over(R, p, t, y, Z, title, yt, note="", cut=0., vname=None):
    """Surface and heat map of a result through time. Z: dates x second axis. cut: share of the most extreme values that the drawing leaves out at each end."""
    t, Z = np.asarray(t), np.asarray(Z, float)
    s = max(1, -(-len(t) // 160))
    t, Z = t[::-1][::s][::-1], Z[::-1][::s][::-1]                          # at most 160 dates keep the surface light; the last one always stays
    if not np.isfinite(Z).any():
        return
    C = np.clip(Z, *np.nanquantile(Z, [cut, 1 - cut])) if cut else Z
    x, lk = dates(p, t), shades()
    n = vname or "Estimate"
    if np.isfinite(C).mean() > .5 and min(C.shape) > 1:
        R.fig(surface(C.T, x, y, n, "Period", yt, lk, zero=True), title + ": surface", note + (" " if note else "") + "Drag to turn the surface." + (f" The most extreme {100 * cut:g}% of the values at each end are cut." if cut else ""))
    import plotly.graph_objects as go
    f = go.Figure(go.Heatmap(x=x, y=list(y), z=C.T, colorscale=lk["cs"], colorbar=dict(title=dict(text=n, side="right"), thickness=14, outlinewidth=0), hovertemplate="%{x}, " + yt + " %{y}: %{z:.4g}<extra></extra>"))
    f.update_yaxes(title_text=yt)
    R.fig(pl.finish(f, 380, unified=False), title + ": heat map", data=pd.DataFrame(Z, columns=[f"{yt} {a:g}" for a in y]).assign(Period=[p.tlab(a) for a in t]).set_index("Period").reset_index())


# ================================================================ ARDL
@st.cache_data(show_spinner=False, max_entries=20)
def _roll(_m, key, w):
    return lsq.rolling(_m, w)[0]


def ardl(R, z, p, H):
    """Responses, long run and adjustment estimated again in every moving window."""
    M = z["M"]
    if len(getattr(M.ls, "H", [])) or not M.m or M.n < M.ls.k + 25:
        return
    st.markdown("**Through time**")
    c = st.columns([2, 1.4, 3])
    what = c[0].selectbox("Result of each window", ["Responses at every horizon", "Long run, several window lengths", "Adjustment speed, several window lengths"], key=f"{R.key}_sfw")
    lo = M.ls.k + 12
    w = c[1].number_input("Window, periods  ", lo, M.n - 5, int(np.clip(M.n // 3, lo, M.n - 5)), key=f"{R.key}_sfn")
    t = np.asarray(z["t"])[M.start:]
    ok = lambda B: np.where((B[:, 0] < 0) & (B[:, 0] > -2), 1., np.nan)
    if what[0] == "R":
        B = _roll(M.ls, (R.key, M.n, M.ls.k, float(M.ls.ssr), M.ls.names), int(w))[int(w) - 1:]
        D = M.multipliers(H, b=np.nan_to_num(B).T)                          # regressors, horizons, windows
        D = np.where(np.isfinite(ok(B)) & (np.abs(D).max(1, keepdims=True) < 1e6), D, np.nan)
        for j in range(min(M.m, 6)):
            over(R, p, t[int(w) - 1:], np.arange(H + 1), D[j].T, f"Response to {M.names[j]} through time", "Periods after the change", f"Windows of {int(w)} periods, dated at the last one. {M.names[j]} rises by one unit for ever. Windows without a return to the long run are empty.", .03, "Response")
    else:
        L = np.unique(np.linspace(max(lo, M.n // 5), max(lo + 4, int(.7 * M.n)), 9).astype(int))
        B = {l: _roll(M.ls, (R.key, M.n, M.ls.k, float(M.ls.ssr), M.ls.names), int(l)) for l in L}
        g = slice(int(L[0]) - 1, None)
        for j in range(min(M.m, 6)) if what[0] == "L" else [None]:
            Z = np.column_stack([B[l][g, 0] if j is None else -B[l][g, 1 + j] / B[l][g, 0] * ok(B[l][g]) for l in L])
            over(R, p, t[g], L, Z, "Adjustment speed" if j is None else f"Long-run effect of {M.names[j]}", "Window length", "Does the result depend on the length of the window? Empty: the window is longer than the data before that date" + ("." if j is None else ", or there is no return to the long run."), .03, "Adjustment speed" if j is None else "Long run")


# ================================================================ volatility
def news(R, g, nm):
    """Variance of the next period for every shock and every variance of this period."""
    if g.model in ("csgarch", "figarch", "hygarch", "fiaparch"):
        return
    h = np.asarray(g.h)
    s = np.sqrt(np.mean(h))
    v = np.linspace(-4 * s, 4 * s, 41)
    H = np.linspace(*np.quantile(h, [.02, .98]), 25)
    Z = np.array([g.news(v, a) for a in H])
    maps(R, shades(), np.sqrt(np.maximum(Z, 0)), None, v, np.sqrt(H), "Standard deviation next period", f"Shock in {nm}", "Standard deviation this period", "The news impact for calm and for nervous periods.", tab=False, zero=False)


def pairs(R, p, t, Z, names, title, what="Correlation", note=""):
    """One line of colours for each pair or variable through time."""
    import plotly.graph_objects as go
    x, lk = dates(p, t), shades()
    f = go.Figure(go.Heatmap(x=x, y=names, z=np.asarray(Z).T, colorscale=lk["cs"], colorbar=dict(title=dict(text=what, side="right"), thickness=14, outlinewidth=0), hovertemplate="%{x}, %{y}: %{z:.3f}<extra></extra>"))
    f.update_yaxes(type="category")
    R.fig(pl.finish(f, max(260, 130 + 34 * len(names)), unified=False), title + ": heat map", note)


# ================================================================ two breaks or two thresholds
def two(R, ssr, x, y, base, q, df, title, xt, yt, note, tick=None):
    """F statistic of two changes for every pair. ssr: matrix with nan where a regime is too short."""
    F = (base - ssr) / (2 * q) / (ssr / df)
    if not np.isfinite(F).any():
        return
    lk = shades()
    R.fig(surface(F, x, y, "F", xt, yt, lk), title + ": surface", note)
    import plotly.graph_objects as go
    f = go.Figure(go.Heatmap(x=x, y=y, z=F, colorscale=lk["cs"], colorbar=dict(title=dict(text="F", side="right"), thickness=14, outlinewidth=0), hovertemplate=xt + " %{x}<br>" + yt + " %{y}<br>F %{z:.2f}<extra></extra>"))
    i, j = np.unravel_index(np.nanargmax(F), F.shape)
    f.add_scatter(x=[x[j]], y=[y[i]], mode="markers", marker=dict(size=13, symbol="x", color="white", line=dict(color="#33291a", width=1.5)), name="Largest", hoverinfo="skip")
    f.update_xaxes(title_text=xt)
    f.update_yaxes(title_text=yt)
    R.fig(pl.finish(f, 440, False, False), title + ": heat map", "White cross: the largest statistic of the grid.")


def two_dates(R, p, z, q):
    """Pairs of break dates, from the sums of squares of every segment."""
    s, n, h = q["ssr1"], q["n"], q["h"]
    g = np.unique(np.linspace(h, n - h, min(70, n - 2 * h + 1)).astype(int))
    S = np.full((len(g), len(g)), np.nan)
    for a, i in enumerate(g):
        for b, j in enumerate(g):
            if j - i >= h:
                S[b, a] = s[0, i - 1] + s[i, j - 1] + s[j, n - 1]
    if np.isfinite(S).sum() > 9:
        x = dates(p, z["tm"][g - 1])
        two(R, S, x, x, s[0, n - 1], q["q"], n - 3 * q["q"], "F statistic of two breaks for every pair of dates", "First break", "Second break", "Peaks far from the diagonal are two separate breaks.")


def two_thresholds(R, y, Z, a, b, q, trim, tn):
    """Pairs of thresholds with three regimes, least squares for every pair."""
    n, k = len(y), len(a)
    u = np.unique(np.quantile(q, np.linspace(trim, 1 - trim, 28)))
    G, X0 = Z[:, a], Z[:, b]
    S = np.full((len(u), len(u)), np.nan)

    def ssr(X):
        e = y - X @ np.linalg.lstsq(X, y, rcond=None)[0]
        return e @ e
    m = max(int(np.ceil(trim * n)), k + 2)
    for i, c in enumerate(u):
        for j in range(i + 1, len(u)):
            r = (q > c).astype(int) + (q > u[j])
            if np.bincount(r, minlength=3).min() >= m:
                S[j, i] = ssr(np.column_stack([G * (r == l)[:, None] for l in range(3)] + [X0]))
    if np.isfinite(S).sum() > 9:
        two(R, S, u, u, ssr(Z), k, n - 3 * k - len(b), "F statistic of two thresholds for every pair", f"First threshold of {tn}", f"Second threshold of {tn}", "Three regimes against one, by least squares on a grid of quantiles of the threshold variable.")


# ================================================================ critical values
def bounds(R, case, n, sr, l, m=10):
    """Bounds for every sample size and number of regressors."""
    N = np.unique(np.round(np.geomspace(max(30, m + sr + 12), 1000, 22)).astype(int))
    K = np.arange(0, m + 1)
    for a, t in (("F", "Joint F"), ("t", "t, absolute value")):
        C = np.array([[np.abs(A.ks(a, case, int(k), int(b), sr, None, (l,))[0][0]) for b in N] for k in K])
        for i, w in enumerate(("I(0)", "I(1)")):
            if i:
                R.fig(surface(C[:, :, i], np.log10(N), K, t, "Periods, log₁₀", "Regressors", shades()), f"{t}: {l:g}% {w} bound by sample size and number of regressors", "Drag to turn the surface.", data=pd.DataFrame(C[:, :, i], columns=[f"{b} periods" for b in N]).assign(Regressors=K).set_index("Regressors").reset_index())
        R.fig(heat(C[:, :, 1], N, K, t, "Periods", "Regressors", shades()), f"{t}: {l:g}% I(1) bound, heat map")
