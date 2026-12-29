"""Pieces shared by the pages on single series: choosing the series, test tables, figures."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from engine import ur
from engine.base import ModelError
from ui import plots as pl
from ui.colors import CAT
from ui.report import cell, pval

DET = {"c": "Constant", "ct": "Constant and trend", "n": "None"}
TR = {"lev": "As they are", "ln": "Logarithms", "d": "First differences", "dln": "Growth rates (change in logs × 100)", "d2": "Second differences", "pct": "Changes in %", "ihs": "Inverse hyperbolic sine", "dihs": "Change of the inverse hyperbolic sine × 100", "sqrt": "Square roots"}
SHORT = {"lev": "{}", "ln": "ln({})", "d": "Δ{}", "dln": "Δln({})", "d2": "Δ²{}", "pct": "%Δ{}", "ihs": "asinh({})", "dihs": "Δasinh({})", "sqrt": "√{}"}


def transform(x, how):
    if how in ("ln", "dln"):
        if (x <= 0).any():
            raise ModelError("Logarithms need positive values. Choose another transformation or leave out the series that has zeros or negative values.")
        x = np.log(x)
    if how in ("ihs", "dihs"):
        x = np.arcsinh(x)
    if how == "sqrt":
        if (x < 0).any():
            raise ModelError("Square roots need values that are not negative.")
        return np.sqrt(x)
    if how == "pct":
        if (x[:-1] == 0).any():
            raise ModelError("Changes in % need values different from zero.")
        return 100 * np.diff(x) / np.abs(x[:-1])
    if how in ("ln", "lev", "ihs"):
        return x
    return np.diff(x) * (100 if how in ("dln", "dihs") else 1) if how != "d2" else np.diff(x, 2)


def series_opts(o, p, n=3, how=True, mx=12, dets=("c", "ct", "n"), lags=True, ic="tsig", pmax=None, det0=0):
    """Series, transformation, deterministic terms and lag choice in one row; returns the names."""
    c = st.columns([3, 1.5] + ([1.3] if dets else []))
    many = [q for q in p.vars if p.df[q].nunique() > 5] or p.vars              # an indicator with two values has no unit root to look for
    v = o.multi(c[0], "vars", "Series", p.vars, many[:n], mx=mx)
    o.sel(c[1], "how", "Transformation", TR) if how else o.val.setdefault("how", "lev")
    if dets:
        o.sel(c[2], "det", "Deterministic terms", {k: DET[k] for k in dets}, index=det0)
    if not v:
        st.warning("Choose at least one series.")
        st.stop()
    if lags:
        T = len(p.span([v[0]]))
        c = st.columns([1, 1.6, 1.9])
        o.int(c[0], "pmax", "Maximum lags", pmax or min(12, max(1, int(12 * (T / 100) ** .25))), 0, 36, help="The default is Schwert's rule, 12 (T/100)^(1/4), up to 12.")
        o.sel(c[1], "ic", "Choice of the lags", ur.ICN, index=list(ur.ICN).index(ic))
        o.tog(c[2], "common", "Compare lags on one common sample", True, help="Ng and Perron (2005). Without it, each lag length uses every period it can, as some programs do.")
    return v


def series_data(p, vs, how="lev", mn=20):
    """List of (label, values, time codes), each on its own longest complete stretch."""
    L = []
    for v in vs:
        x, t = p.get([v])
        y = transform(x[:, 0], how)
        if len(y) < mn:
            raise ModelError(f"{v} has {len(y)} periods in a row. This page needs at least {mn}.")
        if np.std(y) < 1e-12 * (1 + abs(np.mean(y))):
            raise ModelError(f"{v} does not vary.")
        if len(np.unique(y)) < 6:
            raise ModelError(f"{v} takes only {len(np.unique(y))} different values. These tests need a series that moves on a continuous scale.")
        L.append((SHORT[how].format(v), y, t[len(t) - len(y):]))
    return L


def star(p):
    return "" if p is None or not np.isfinite(p) else "***" if p < .01 else "**" if p < .05 else "*" if p < .1 else ""


def cvstar(r):
    """Stars from the critical values, or from the p-value when there are none."""
    if r["cv"] is None:
        return star(r["p"])
    hit = [r["stat"] < c if r["side"] == "left" else r["stat"] > c for c in r["cv"]]
    return "***" if hit[0] else "**" if hit[1] else "*" if hit[2] else ""


def reads(r):
    v = ur.verdict(r)
    return "" if v is None else ("Rejected: " if v else "Not rejected: ") + r["null"]


def test_table(rows, p=None, extra=None, src=True):
    """rows: list of (series, result, time codes). extra: columns, name -> function(result, time codes)."""
    q = [dict(Series=s, Test=r["name"], Statistic=cell(r["stat"], 4) + cvstar(r), Lags="" if r["lag"] is None else str(int(r["lag"])),
              **{k: f(r, t) for k, f in (extra or {}).items()},
              **{f"{a}%": cell(r["cv"][i], 3) if r["cv"] else "" for i, a in enumerate((1, 5, 10))}, **{"p-value": pval(r["p"]) if r["p"] is not None else r.get("extra", {}).get("ptext") or ""}, **{"At 5%": reads(r)}, **({"Critical values": r["src"]} if src else {})) for s, r, t in rows]
    d = pd.DataFrame(q)
    n = pd.DataFrame([dict(Series=s, Test=r["name"], Statistic=r["stat"], Lags=np.nan if r["lag"] is None else r["lag"], cv1=r["cv"][0] if r["cv"] else np.nan, cv5=r["cv"][1] if r["cv"] else np.nan, cv10=r["cv"][2] if r["cv"] else np.nan, p=np.nan if r["p"] is None else r["p"]) for s, r, t in rows])
    d = d.loc[:, [c for c in d.columns if c in ("Series", "Test", "Statistic") or (d[c] != "").any()]]
    return d, n


STAR = "***, **, *: the null hypothesis is rejected at 1, 5 and 10%."


def show_tests(R, rows, title, note="", extra=None, src=True):
    d, n = test_table(rows, extra=extra, src=src)
    R.table(d, title, (STAR + " " + note).strip(), numbers=n)


def ratio_fig(rows):
    """Every statistic divided by its 5% critical value: past one, the null is rejected."""
    G = {}
    for s, r, _ in rows:
        if r["cv"] is not None and r["cv"][1] != 0:
            a, c = r["stat"], r["cv"][1]
            x = a / c if (r["side"] == "left") == (c < 0) else 2 - a / c
            G.setdefault((r["name"], r["null"]), {})[s] = float(np.clip(x, -1, 4))
    if not G:
        return None
    names = list(dict.fromkeys(s for s, *_ in rows))
    y = [k[0] for k in G]
    f = go.Figure()
    f.add_vrect(x0=1, x1=4.2, fillcolor=pl.main()[1], line_width=0, opacity=.5)
    f.add_vline(x=1, line=dict(color="#8a7a5c", width=1.4, dash="dash"))
    for j, s in enumerate(names):
        q = [(k[0], v[s]) for k, v in G.items() if s in v]
        f.add_scatter(x=[a[1] for a in q], y=[a[0] for a in q], mode="markers", name=s, marker=dict(size=11, color=CAT[j % 8], symbol=["circle", "diamond", "square", "triangle-up"][j // 8 % 4], line=dict(color="white", width=1)), hovertemplate="%{y}: %{x:.2f}<extra>" + s + "</extra>")
    f.update_xaxes(title_text="Statistic ÷ 5% critical value (shaded: null rejected)", range=[min(-.2, min(min(v.values()) for v in G.values()) - .1), max(1.6, max(max(v.values()) for v in G.values()) + .15)])
    f.update_yaxes(autorange="reversed", categoryorder="array", categoryarray=y)
    return pl.finish(f, 130 + 27 * len(set(y)), True, False)


def ratio(R, rows, title="Statistics against their 5% critical values"):
    f = ratio_fig(rows)
    if f is not None:
        R.fig(f, title, "Read the null in the table: rejecting stationarity and rejecting a unit root point in opposite directions.")


def level_fig(p, items, height=None, ytitle=""):
    """items: (title, values, codes, fitted or None, list of break codes). One small figure each."""
    L, B, L2 = pl.main()
    nc = 1 if len(items) == 1 else 2 if len(items) in (2, 4) else 3
    nr = int(np.ceil(len(items) / nc))
    f = pl.grid(nr, nc, [i[0] for i in items])
    for j, (n, y, t, fit, br) in enumerate(items):
        ro, co = j // nc + 1, j % nc + 1
        x = p.time(t)
        f.add_scatter(x=x, y=y, mode="lines", line=dict(color=pl.INK, width=1.6), name="Series", showlegend=j == 0, hovertemplate="%{y:.4g}", row=ro, col=co)
        if fit is not None:
            f.add_scatter(x=x, y=fit, mode="lines", line=dict(color=L, width=2.4), name="Fitted deterministic part", showlegend=not any(i[3] is not None for i in items[:j]), hovertemplate="%{y:.4g}", row=ro, col=co)
        for b in br or []:
            f.add_vline(x=pd.Timestamp(p.time([b])[0]).timestamp() * 1000 if isinstance(p.time([b])[0], np.datetime64) else float(p.time([b])[0]), line=dict(color=L2, width=1.6, dash="dash"), row=ro, col=co)
    f.update_yaxes(title_text=ytitle, col=1)
    return pl.finish(f, height or 100 + (240 if nr > 1 else 320) * nr, True)


def dates(p, t, br):
    return ", ".join(p.tlab(t[min(max(int(b), 0), len(t) - 1)]) for b in br)


def path_fig(p, items, cv=None, ytitle="Statistic", xt="Break date"):
    """Statistic at every admissible date. items: (title, codes, path, critical value)."""
    L, B, L2 = pl.main()
    nc = min(3, len(items))
    nr = int(np.ceil(len(items) / nc))
    f = pl.grid(nr, nc, [i[0] for i in items])
    for j, (n, t, y, c) in enumerate(items):
        ro, co = j // nc + 1, j % nc + 1
        f.add_scatter(x=p.time(t), y=y, mode="lines", line=dict(color=L, width=2), name="Statistic", showlegend=j == 0, hovertemplate="%{y:.3f}", row=ro, col=co)
        if c is not None:
            f.add_scatter(x=p.time(np.asarray([t[0], t[-1]])), y=[c, c], mode="lines", line=dict(color=L2, width=1.6, dash="dash"), name="5% critical value", showlegend=j == 0, hoverinfo="skip", row=ro, col=co)
    f.update_yaxes(title_text=ytitle, col=1)
    f.update_xaxes(title_text=xt, row=nr)
    return pl.finish(f, 100 + (240 if nr > 1 else 300) * nr, True)


def draws_fig(items, title="Bootstrap distribution", lab="Bootstrap statistics"):
    """Histogram of the bootstrap statistics with the observed one. items: (title, draws, statistic, critical value)."""
    L, B, L2 = pl.main()
    nc = min(3, len(items))
    nr = int(np.ceil(len(items) / nc))
    f = pl.grid(nr, nc, [i[0] for i in items])
    for j, (n, g, s, c) in enumerate(items):
        ro, co = j // nc + 1, j % nc + 1
        lo, hi = np.quantile(g, [.002, .998])
        h, b = np.histogram(g, np.linspace(lo, hi, 36), density=True)
        f.add_bar(x=(b[1:] + b[:-1]) / 2, y=h, width=(b[1] - b[0]) * .94, marker_color=L, opacity=.6, name=lab, showlegend=j == 0, hovertemplate="%{y:.3g}<extra></extra>", row=ro, col=co)
        for v, col, dash, l_ in ((s, pl.INK, "solid", "Observed"), (c, L2, "dash", "5% critical value")):
            if not np.isfinite(v):
                continue
            f.add_scatter(x=[v, v], y=[0, h.max() * 1.05], mode="lines", line=dict(color=col, width=2, dash=dash), name=l_, showlegend=j == 0, hovertemplate="%{x:.3f}<extra>" + l_ + "</extra>", row=ro, col=co)
        ends = [lo, hi] + [u for u in (s, c) if np.isfinite(u)]
        pad = .04 * (max(ends) - min(ends))
        f.update_xaxes(range=[min(ends) - pad, max(ends) + pad], row=ro, col=co)                # both lines stay inside the frame
    f.update_yaxes(title_text="Density", col=1)
    f.update_xaxes(title_text="Statistic", row=nr)
    return pl.finish(f, 100 + (230 if nr > 1 else 290) * nr, True, False)


def tx(s):
    """A name inside a formula: the signs that LaTeX reads as commands are escaped."""
    for a in "\\{}":
        s = s.replace(a, "")
    for a in "_%&#$":
        s = s.replace(a, "\\" + a)
    return s.replace("^", "\\textasciicircum ")


def relation(left, terms, per=4):
    """The long-run relation as a formula; terms: (coefficient on the right-hand side, name). Long ones take several lines."""
    t = [f"{'+' if c >= 0 else '-'} {abs(c):.4g}\\,\\text{{{tx(n)}}}" for c, n in terms] + [r"+ \text{error}"]
    t[0] = t[0].removeprefix("+ ")
    rows = [" ".join(t[i:i + per]) for i in range(0, len(t), per)]
    if len(rows) > 1 and len(terms) % per == 0:                                       # the error term does not stand alone
        rows[-2:] = [rows[-2] + " " + rows[-1]]
    st.latex(rf"\begin{{aligned}}\text{{{tx(left)}}} = {{}}&" + r" \\ & {}".join(rows) + r"\end{aligned}")
