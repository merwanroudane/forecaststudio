"""Pieces shared by the quantile pages: samples, maps with three-dimensional surfaces, tests made before the model."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from scipy import stats
from engine import desc, post as PE, wq
from engine.base import ModelError
from ui import kit, plots as pl
from ui.colors import CAT, SCALES, resolve_colorscale
from ui.report import cell, pval
from . import pre
from .common import star

HOW = {"auto": "Growth rates, or changes if there are zeros or negative values", "lev": "As they are", "ln": "Logarithms", "d": "First differences", "dln": "Growth rates (change in logs × 100)"}
SE = {"nid": "Sandwich, errors may differ (Hendricks-Koenker)", "iid": "Identical errors", "ker": "Kernel sandwich (Powell)", "hac": "Robust to autocorrelation (Newey-West)", "pairs": "Bootstrap of periods", "block": "Bootstrap of blocks of periods", "wild": "Wild bootstrap"}
BSE = {"block": "Bootstrap of blocks of periods", "pairs": "Bootstrap of periods", "asym": "Kernel sandwich"}
Q19 = ".05 .1 .15 .2 .25 .3 .35 .4 .45 .5 .55 .6 .65 .7 .75 .8 .85 .9 .95"
Q9 = ".1 .2 .3 .4 .5 .6 .7 .8 .9"
Q11 = ".05 .1 .2 .3 .4 .5 .6 .7 .8 .9 .95"
STARS = "***, **, *: significant at 1, 5 and 10%."


def take(p, vs, how="auto", mn=20):
    """Complete stretch of the series, transformed and aligned: values, time codes, names."""
    if len(set(vs)) < len(vs):
        raise ModelError("The same series was chosen twice.")
    D, t = p.get(vs)
    D, C, N = np.asarray(D, float), [], []
    for j, v in enumerate(vs):
        x, h = D[:, j], how
        if h == "auto":
            h = "dln" if (x > 0).all() else "d"
        if h in ("ln", "dln"):
            if (x <= 0).any():
                raise ModelError(f"{v} has zeros or negative values, so its logarithm does not exist. Choose another transformation.")
            x = np.log(x)
        C.append(np.diff(x) * (100 if h == "dln" else 1) if h in ("d", "dln") else x)
        N.append({"lev": v, "ln": f"ln({v})", "d": f"Δ{v}", "dln": f"Δln({v})"}[h])
    n = min(map(len, C))
    X = np.column_stack([c[len(c) - n:] for c in C])
    if n < mn:
        raise ModelError(f"Only {n} periods in a row are complete. This page needs at least {mn}.")
    for j, v in enumerate(vs):
        if np.ptp(X[:, j]) < 1e-12 * (1 + np.abs(X[:, j]).max()):
            raise ModelError(f"{v} does not vary over these periods.")
    return X, np.asarray(t)[len(t) - n:], N


def taus(o, c, v=Q9, n="taus", lab="Quantiles", most=19):
    q = sorted(set(o.nums(c, n, lab, v, lo=0, hi=1)))
    if len(q) > most:
        st.warning(f"Use at most {most} quantiles.")
        st.stop()
    return q


def quants(s):
    return np.array(sorted({float(a) for a in s.replace(",", " ").replace(";", " ").split()}))


def seopts(o, c, B=300, d="block", opts=None):
    """Standard errors, replications, seed in three columns."""
    opts = opts or SE
    s = o.sel(c[0], "se", "Standard errors", opts, index=list(opts).index(d))
    b = s in ("pairs", "block", "wild")
    o.int(c[1], "B", "Bootstrap replications", B, 50, 5000, step=50, off=not b)
    o.int(c[2], "seed", "Random seed", 1, 0, 10 ** 6, off=not b)


# ================================================================ maps
def look(o):
    """Colours and drawing of the maps; changing them does not need a new run."""
    c = st.columns([1.3, 1.6, 2.2])
    L = list(SCALES)
    cs = c[0].selectbox("Colours of the maps", L, L.index(pl.S["scale"]) if pl.S["scale"] in L else 0, key=o.k("cs"), persist_state="session")
    m = c[1].segmented_control("Surface", ["With grid lines", "Smooth"], default="With grid lines", key=o.k("mesh"), required=True, persist_state="session")
    z = c[2].segmented_control("Seen from", ["Front left", "Front right", "Back", "Above"], default="Front left", key=o.k("eye"), required=True, persist_state="session")
    return dict(cs=resolve_colorscale(cs), mesh=m == "With grid lines", eye=z, mid=cs == "Blue-red")


EYE = {"Front left": dict(x=-1.32, y=-1.38, z=.8), "Front right": dict(x=1.32, y=-1.38, z=.8), "Back": dict(x=1.32, y=1.38, z=.8), "Above": dict(x=0., y=-.3, z=2.)}


def surface(Z, x, y, title, xt, yt, lk=None, names=None, zero=False, height=560):
    """Three-dimensional surface in the manner of MATLAB: grid lines on the surface and its contour lines on the floor. names: labels when an axis has categories."""
    lk = lk or dict(cs=pl.scale(), mesh=True, eye="Front left", mid=False)
    Z = np.asarray(Z, float)
    nx, ny = (names or (None, None))
    X = np.arange(len(x)) if nx is not None else x
    Y = np.arange(len(y)) if ny is not None else y
    f = go.Figure()
    v = Z[np.isfinite(Z)]
    lo, hi = (v.min(), v.max()) if len(v) else (0, 1)
    d = (hi - lo) or 1
    fl = lo - .35 * d
    line = dict(show=True, color="rgba(35,25,10,.6)", width=1.4)
    num = lambda a: len(a) > 1 and isinstance(a[0], (int, float, np.floating, np.integer))
    step = lambda a: dict(start=float(a[0]), end=float(a[-1]), size=float((a[-1] - a[0]) / min(len(a) - 1, 24)))
    ct = dict(z=dict(show=True, usecolormap=True, project_z=True, start=lo, end=hi, size=d / 10, width=2))
    if lk["mesh"]:
        if num(X):
            ct["x"] = dict(line, **step(X))
        if num(Y):
            ct["y"] = dict(line, **step(Y))
    m = float(np.abs(v).max()) if len(v) else 1
    f.add_trace(go.Surface(z=Z, x=X, y=Y, colorscale=lk["cs"], cmin=-m if lk["mid"] else None, cmax=m if lk["mid"] else None, contours=ct, connectgaps=False,
                           lighting=dict(ambient=.72, diffuse=.55, specular=.12, roughness=.75, fresnel=.05), lightposition=dict(x=-200, y=-200, z=1500),
                           colorbar=dict(title=dict(text=title, side="right"), thickness=14, len=.72, outlinewidth=0),
                           customdata=np.array([[(str(nx[j]) if nx is not None else "", str(ny[i]) if ny is not None else "") for j in range(len(X))] for i in range(len(Y))]) if names else None,
                           hovertemplate=(xt + (": %{customdata[0]}" if nx is not None else ": %{x}") + "<br>" + yt + (": %{customdata[1]}" if ny is not None else ": %{y}") + "<br>%{z:.4g}<extra></extra>")))
    if zero and lo < 0 < hi:
        f.add_trace(go.Surface(z=np.zeros_like(Z), x=X, y=Y, showscale=False, opacity=.28, colorscale=[[0, "#7a7060"], [1, "#7a7060"]], hoverinfo="skip"))
    ax = dict(backgroundcolor="rgba(250,246,236,.65)", gridcolor="#cfc3a6", gridwidth=1, showgrid=True, showbackground=True, zeroline=False, linecolor="#6f624c", tickfont=dict(size=11))
    f.update_layout(scene=dict(xaxis=dict(ax, title=dict(text=xt), **(dict(tickvals=list(X)[::max(1, -(-len(X) // 9))], ticktext=[str(a) for a in nx][::max(1, -(-len(X) // 9))]) if nx is not None else {})),
                               yaxis=dict(ax, title=dict(text=yt), **(dict(tickvals=list(Y)[::max(1, -(-len(Y) // 9))], ticktext=[str(a) for a in ny][::max(1, -(-len(Y) // 9))]) if ny is not None else {})),
                               zaxis=dict(ax, title=dict(text=title), range=[fl, hi + .05 * d]), camera=dict(eye=EYE[lk["eye"]], center=dict(z=-.17)), aspectmode="manual", aspectratio=dict(x=1.15, y=1.15, z=.8)))
    pl.finish(f, height, unified=False)
    f.update_layout(margin=dict(l=0, r=0, t=6, b=6))
    return f


def contour(Z, x, y, title, xt, yt, lk, P=None):
    f = go.Figure(go.Contour(z=Z, x=x, y=y, colorscale=lk["cs"], ncontours=14, line=dict(width=1, color="rgba(255,255,255,.75)"), contours=dict(showlabels=True, labelfont=dict(size=10, color="#33291a")), colorbar=dict(title=dict(text=title, side="right"), thickness=14, outlinewidth=0), hovertemplate=xt + " %{x}<br>" + yt + " %{y}<br>%{z:.4g}<extra></extra>"))
    if P is not None:
        i, j = np.nonzero(np.asarray(P) < .05)
        f.add_scatter(x=[x[a] for a in j], y=[y[a] for a in i], mode="markers", marker=dict(size=7, color="rgba(0,0,0,0)", line=dict(color="#33291a", width=1.5)), name="Significant at 5%", hoverinfo="skip", showlegend=True)
    f.update_xaxes(title_text=xt)
    f.update_yaxes(title_text=yt)
    pl.finish(f, 450, P is not None, unified=False)
    return f


def limits(Z):
    """Range of the colours: a few extreme cells must not hide the differences between all the others."""
    v = Z[np.isfinite(Z)]
    if len(v) < 12:
        return None, None
    a, b = np.quantile(v, [.05, .95])
    w = 3 * (b - a)
    lo, hi = v.min(), v.max()
    if w <= 0 or (lo >= a - w and hi <= b + w):
        return None, None
    return max(lo, a - w / 6), min(hi, b + w / 6)


def heat(Z, x, y, title, xt, yt, lk, P=None, k=2):
    Z = np.asarray(Z, float)
    lo, hi = (None, None) if "p-value" in title else limits(Z)
    T = [[(cell(Z[i, j], k) + (star(P[i, j]) if P is not None else "")) if np.isfinite(Z[i, j]) else "" for j in range(Z.shape[1])] for i in range(Z.shape[0])]
    m = max(abs(lo), abs(hi)) if lo is not None else np.nanmax(np.abs(Z)) if np.isfinite(Z).any() else 1
    f = go.Figure(go.Heatmap(z=Z, x=[str(a) for a in x], y=[str(a) for a in y], colorscale=lk["cs"], zmin=-m if lk["mid"] else lo, zmax=m if lk["mid"] else hi, xgap=1, ygap=1, hoverongaps=False, text=T, texttemplate="%{text}" if Z.shape[1] <= 11 and Z.size <= 260 else None,
                             textfont=dict(size=11), colorbar=dict(title=dict(text=title, side="right"), thickness=14, outlinewidth=0), hovertemplate=yt + " %{y}<br>" + xt + " %{x}<br>%{text}<extra></extra>"))
    if P is not None and not (Z.shape[1] <= 11 and Z.size <= 260):
        i, j = np.nonzero(np.asarray(P) < .05)
        f.add_scatter(x=[str(x[a]) for a in j], y=[str(y[a]) for a in i], mode="markers", marker=dict(size=5, color="white", line=dict(color="#33291a", width=1)), name="Significant at 5%", hoverinfo="skip", showlegend=True)
    f.update_yaxes(title_text=yt, type="category")
    f.update_xaxes(title_text=xt, type="category")
    pl.finish(f, max(330, min(760, 150 + 30 * len(Z))), P is not None and not (Z.shape[1] <= 11 and Z.size <= 260), unified=False)
    f.update_yaxes(showgrid=False)
    return f


def lab(q):
    return [f"{a:g}" for a in q]


def matrix(R, Z, P, x, y, xt, yt, title, note="", k=3):
    k = min(k, 2) if len(x) > 12 else k
    d = pd.DataFrame([[f"{cell(Z[i, j], k)}{star(P[i, j]) if P is not None else ''}" if np.isfinite(Z[i, j]) else "" for j in range(len(x))] for i in range(len(y))], columns=[str(a) for a in x])
    w = len(x) > 12
    d.insert(0, "Rows" if w else f"{yt} \\ {xt}", [str(a) for a in y])
    note += (" " if note else "") + f"Rows: {yt[0].lower() + yt[1:]}. Columns: {xt[0].lower() + xt[1:]}." if w else ""
    n = pd.DataFrame([{yt: y[i], xt: x[j], "Estimate": Z[i, j], **({"p-value": P[i, j]} if P is not None else {})} for i in range(len(y)) for j in range(len(x))])
    R.table(d, title, ((STARS + " ") if P is not None else "") + note, numbers=n)


def maps(R, lk, Z, P, x, y, title, xt, yt, note="", k=3, cat=(False, False), tab=True, cont=True, zero=True, solid=True):
    """Three-dimensional surface, contour lines, heat map with stars and table of one matrix. Z: rows y, columns x. solid: False when an axis has names without an order."""
    Z = np.asarray(Z, float)
    def fl(a, c):
        if c or not len(a) or not isinstance(a[0], (float, np.floating)):
            return [str(b) for b in a]
        s = [f"{b:.3g}" for b in a]
        return s if len(set(s)) == len(s) else lab(a)
    lx, ly = fl(x, cat[0]), fl(y, cat[1])
    ax = title.split(": ")[-1]
    ax = ax if len(ax) <= 26 else "Estimate"                      # short name for axes and colour bars
    if solid and min(Z.shape) > 1 and np.isfinite(Z).mean() > .5:
        R.fig(surface(Z, x, y, ax, xt, yt, lk, (lx if cat[0] else None, ly if cat[1] else None) if any(cat) else None, zero), title + ": surface", (note + " " if note else "") + "Drag to turn the surface. The lines on the floor are its contours" + (", the grey plane is zero." if zero and np.nanmin(Z) < 0 < np.nanmax(Z) else "."))
        if cont and not any(cat):
            R.fig(contour(Z, x, y, ax, xt, yt, lk, P), title + ": contour lines")
    R.fig(heat(Z, lx, ly, ax, xt, yt, lk, P), title + ": heat map", ("" if P is None else STARS if Z.shape[1] <= 11 and Z.size <= 260 else "Dots: significant at 5%."))
    if tab:
        matrix(R, Z, P, lx, ly, xt, yt, title, k=k)


def timemap(R, lk, p, Z, codes, q, title, yt="Quantile", note="", P=None):
    """Quantiles against time. Z: periods x quantiles."""
    x = p.time(codes)
    x = [pd.Timestamp(a).strftime("%Y-%m-%d") for a in x] if np.asarray(x).dtype.kind == "M" else [float(a) for a in x]
    R.fig(surface(Z.T, x, list(q), title, "Period", yt, lk, zero=True), title + " over time: surface", note)
    f = go.Figure(go.Heatmap(z=Z.T, x=x, y=lab(q), colorscale=lk["cs"], colorbar=dict(title=dict(text=title, side="right"), thickness=14, outlinewidth=0), hovertemplate="%{x}<br>" + yt + " %{y}<br>%{z:.4g}<extra></extra>"))
    f.update_yaxes(title_text=yt, type="category")
    R.fig(pl.finish(f, max(300, 130 + 26 * len(q)), unified=False), title + " over time: heat map", data=pd.DataFrame(Z, columns=[f"{a:g}" for a in q]).assign(Period=[p.tlab(a) for a in codes])[["Period"] + [f"{a:g}" for a in q]])


def report(o, r, title):
    """The report of a page, with a warning when the sample is short for quantile methods."""
    R = kit.report(o, r, title)
    n = len(r["out"]["t"])
    if n < 60:
        R.note(f"Only {n} periods. At the lowest and highest quantiles very few values decide the result, so prefer quantiles from 0.2 to 0.8 and read the p-values with care.", "warning")
    return R


# ================================================================ before the model
def prior(N, D, bds=True):
    """Description, normality, order of integration and nonlinearity of the series used."""
    S = []
    for n, x in zip(N, np.asarray(D, float).T):
        jb = stats.jarque_bera(x)
        r = dict(Series=n, n=len(x), Mean=x.mean(), Median=np.median(x), SD=x.std(ddof=1), Minimum=x.min(), Maximum=x.max(), Skewness=float(stats.skew(x)), Kurtosis=float(stats.kurtosis(x, fisher=False)), JB=float(jb[0]), pJB=float(jb[1]))
        q = desc.depend(x, 4)
        r["LB"], r["pLB"], r["ARCH"], r["pARCH"] = q[0]["stat"], q[0]["p"], q[2]["stat"], q[2]["p"]
        if bds and 40 <= len(x) <= 3000:
            m = min(4, max(2, len(x) // 25))
            r["bds"] = desc.bds(x, m, (1.,))
        S.append(r)
    return dict(pre=PE.orders(N, D), x={}, stats=S, N=N, D=np.asarray(D, float))


def tab_before(R, p, z, t):
    S = z["stats"]
    R.table(pd.DataFrame([{"Series": r["Series"], "Mean": r["Mean"], "Median": r["Median"], "Standard deviation": r["SD"], "Minimum": r["Minimum"], "Maximum": r["Maximum"], "Skewness": r["Skewness"], "Kurtosis": r["Kurtosis"], "Jarque-Bera": cell(r["JB"], 2) + star(r["pJB"]), "Ljung-Box (4)": cell(r["LB"], 2) + star(r["pLB"]), "ARCH LM (4)": cell(r["ARCH"], 2) + star(r["pARCH"])} for r in S]),
            "Description of the series", "Jarque-Bera: normal distribution. Ljung-Box: no autocorrelation. ARCH: constant variance. " + STARS + " Quantile methods are most useful when normality is rejected.", 3)
    if any("bds" in r for r in S):
        ms = [b[1] for b in next(r["bds"] for r in S if "bds" in r)]
        R.table(pd.DataFrame([{"Series": r["Series"], **{f"Dimension {b[1]}": cell(b[2], 3) + star(b[3]) for b in r["bds"]}} for r in S if "bds" in r]), "BDS test of nonlinearity", "Null: independent and identically distributed values. The distance is one standard deviation. " + STARS,
                numbers=pd.DataFrame([{"Series": r["Series"], "Dimension": b[1], "Statistic": b[2], "p-value": b[3]} for r in S if "bds" in r for b in r["bds"]]))
    pre.tab(R, z, p, z["D"], t, bounds=False)


# ================================================================ wavelets
def wopts(o, p, vs, how="bands", d="la8"):
    """Filter, number of levels, grouping of the levels, ends of the sample."""
    n = len(p.span(vs))
    c = st.columns([1.4, 1, 1.6, 1.7, 1.2])
    w = o.sel(c[0], "wave", "Wavelet filter", {k: v[0] if isinstance(v, (tuple, list)) else str(v) for k, v in wq.WAVES.items()}, index=list(wq.WAVES).index(d))
    m = max(1, wq.maxlevel(n - 1, w))
    J = o.int(c[1], "J", "Levels", min(5, m), 1, m, help=f"With {n} periods this filter allows at most {m} levels.")
    o.sel(c[2], "group", "Results for", {"bands": "Short, medium and long run", "levels": "Every level"}, index=int(how != "bands"))
    o.sel(c[3], "edge", "Ends of the sample", {"periodic": "The sample repeats itself", "reflection": "The sample is mirrored"})
    o.tog(c[4], "trend", "Add the trend part", False, help="What is left after the last level: movements longer than all cycles.")
    return J


def wbands(v, X, p):
    D, M = wq.bands(X, v["wave"], v["J"], v["group"], v["trend"], v["edge"])
    u = {"M": "months", "Q": "quarters", "Y": "years"}.get(p.freq, "periods")
    return D, M, [f"{a} ({wq.span(b, u)})" for a, b, _ in D]


def parts_fig(p, t, D, M, names, bn):
    """The series at each scale, one column for each series."""
    f = pl.grid(len(D), len(names), [f"{names[j]}: {bn[i]}" for i in range(len(D)) for j in range(len(names))], shared_xaxes=True)
    x = p.time(t)
    for i, (_, _, X) in enumerate(D):
        for j in range(len(names)):
            f.add_scatter(x=x, y=X[:, j], mode="lines", line=dict(color=CAT[j % 8], width=1.4), showlegend=False, hovertemplate="%{y:.4g}<extra></extra>", row=i + 1, col=j + 1)
    return pl.finish(f, 90 + 165 * len(D))
