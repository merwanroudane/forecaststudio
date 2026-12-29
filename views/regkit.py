"""Pieces shared by the regression, breaks, threshold and VAR pages: choosing the variables, fixed terms, dummies, coefficient tables."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from scipy import stats
from engine import post as PE
from engine.base import ModelError
from ui import dummy, plots as pl
from ui.colors import CAT
from ui.kit import advanced
from ui.report import cell, pval
from . import pre
from .common import star

HOW = {"lev": "As they are", "ln": "Logarithms", "d": "First differences", "dln": "Growth rates (change in logs × 100)", "auto": "Growth rates, or changes if there are zeros or negative values"}
DET = {"c": "Constant", "ct": "Constant and trend", "ctt": "Constant, trend and its square", "n": "None"}
IC = {"aic": "AIC", "bic": "BIC", "hq": "Hannan-Quinn", "aicc": "AIC for short samples"}
VCE = {"ols": "Usual (constant variance)", "hc1": "Robust to changing variance (HC1)", "hc3": "Robust, small samples (HC3)", "hac": "Robust to autocorrelation too (Newey-West)"}
STARS = "***, **, *: significant at 1, 5 and 10%."


def one(v, x, how):
    """One transformed series and its label."""
    h = ("dln" if (x > 0).all() else "d") if how == "auto" else how
    if h in ("ln", "dln"):
        if (x <= 0).any():
            raise ModelError(f"{v} has zeros or negative values, so its logarithm does not exist. Choose another transformation.")
        x = np.log(x)
    return (np.diff(x) * (100 if h == "dln" else 1) if h in ("d", "dln") else x), {"lev": v, "ln": f"ln({v})", "d": f"Δ{v}", "dln": f"Δln({v})"}[h]


def yx(o, p, nx=2, how="lev", mx=8, need=1, label="Regressors", how2=False, ylab="Dependent variable", c=None):
    """Dependent variable, regressors and how they enter."""
    c = c or st.columns([1.3, 2.7, 1.7])
    y = o.sel(c[0], "y", ylab, p.vars)
    pool = [v for v in p.vars if v != y]
    xs = o.multi(c[1], "x", label, pool, pool[:nx], mx=mx)
    o.sel(c[2], "how", "Series enter as", HOW, index=list(HOW).index(how))
    if len(xs) < need:
        st.warning("Choose at least one regressor." if need == 1 else f"Choose at least {need} regressors.")
        st.stop()
    return y, xs


def fixed(o, p, used, det="c", dets=("c", "ct", "ctt", "n"), c=None, vce=False, label="Other regressors, dummies, seasons"):
    """Deterministic terms, and an expander with exogenous regressors, seasons and the dummy maker."""
    H, fk = dummy.have(), o.k("fix")
    with advanced(label + (", standard errors" if vce else "")):
        c = st.columns([2.4, 1.2, 1.2, 1.6])
        fx = o.multi(c[0], "fix", "Other regressors", [v for v in p.vars if v not in used] + list(H), [], help="Variables and dummies that enter the equation as they are.")
        o.text(c[1], "fixq", "Their lags", "0", help="One number for all of them, or one number for each in the order chosen: 0, 2, 1. A 2 adds the current value and two lags.")
        o.tog(c[2], "seas", "Seasonal dummies", False, off=p.per not in (4, 12))
        if dets:
            o.sel(c[3], "det", "Constant and trend", {k: DET[k] for k in dets}, index=list(dets).index(det))
        if vce:
            c = st.columns([2, 1.2, 2])
            if o.sel(c[0], "vce", "Standard errors", VCE) == "hac":
                o.int(c[1], "bw", "Lags of the kernel", 4, 0, 60)
        st.markdown("**Create dummy variables**")
        dummy.maker(p, o.page, fk)
    o.val["dums"] = {n: H[n] for n in fx if n in H}


def data(p, x, vs, mn=20, how=None, det=None):
    """Transformed series and fixed terms on the longest complete stretch: D, time codes, names, F, names of F."""
    from .ardl import exog
    how = how or x.get("how", "lev")
    vs = list(vs)
    if len(set(vs)) < len(vs):
        raise ModelError("The same series was chosen twice.")
    fx, E = exog(p, dict(x, ic="typed", lags="0", plags=True) if x.get("fix") else x)
    A, t = p.get(vs, E)
    C, N = [], []
    for j, v in enumerate(vs):
        a, n = one(v, A[:, j], how if isinstance(how, str) else how[j])
        C.append(a)
        N.append(n)
    n = min(map(len, C))
    if n < mn:
        raise ModelError(f"Only {n} periods in a row are complete for these variables. This page needs at least {mn}.")
    D, t = np.column_stack([c[len(c) - n:] for c in C]), np.asarray(t)[len(t) - n:]
    for j, v in enumerate(N):
        if np.ptp(D[:, j]) < 1e-12 * (1 + np.abs(D[:, j]).max()):
            raise ModelError(f"{v} does not vary over these periods.")
    d, r = det if det is not None else x.get("det", "c"), np.arange(1, n + 1.)
    F, Fn = [], []
    if d != "n":
        F, Fn = [np.ones(n)], ["Constant"]
    if d in ("ct", "ctt"):
        F.append(r)
        Fn.append("Trend")
    if d == "ctt":
        F.append(r ** 2 / n)
        Fn.append("Trend²/T")
    if x.get("seas") and p.per in (4, 12):
        for j in range(1, p.per):
            F.append((t % p.per == j).astype(float) - (1 / p.per if d != "n" else 0))
            Fn.append(f"Season {j + 1}")
    for j, f in enumerate(fx):
        v = A[len(A) - n:, len(vs) + j]
        if np.ptp(v) == 0:
            raise ModelError(f"{f} does not change in the periods used, {p.tlab(t[0])} to {p.tlab(t[-1])}. Leave it out or choose other dates.")
        F.append(v)
        Fn.append(f)
    return D, t, N, np.column_stack(F) if F else np.empty((n, 0)), Fn


def order(R, z, p, N, D, t):
    """Tab with the order of integration."""
    if "pre" not in z:
        z["pre"] = PE.orders(N, D)
    pre.tab(R, dict(z, x=dict(z.get("x") or {}, case=3)), p, D, t, bounds=False)


def ctab(N, b, se, df=None, level=.95, first="Term", p=None, extra=None, k=4):
    """Coefficient table: formatted and numeric. extra: more columns, name -> values."""
    b, se = np.asarray(b, float), np.asarray(se, float)
    with np.errstate(all="ignore"):
        t = b / se
    d = stats.t(df) if df else stats.norm
    p = 2 * d.sf(np.abs(t)) if p is None else np.asarray(p, float)
    c = d.ppf(.5 + level / 2)
    L = f"{100 * level:g}% interval"
    A = pd.DataFrame({first: list(N), "Estimate": [cell(v, k) + star(q) for v, q in zip(b, p)], "Standard error": [cell(v, k) for v in se], "t" if df else "z": [cell(v, 2) for v in t], "p-value": [pval(q) for q in p],
                      L: [f"[{cell(v - c * s, k)}, {cell(v + c * s, k)}]" if np.isfinite(s) else "" for v, s in zip(b, se)], **{a: [cell(v, k) if isinstance(v, (float, np.floating)) else v for v in w] for a, w in (extra or {}).items()}})
    B = pd.DataFrame({first: list(N), "Estimate": b, "Standard error": se, "t" if df else "z": t, "p-value": p, "Lower": b - c * se, "Upper": b + c * se, **(extra or {})})
    return A, B


def coeftab(R, N, b, se, title, note="", **k):
    A, B = ctab(N, b, se, **k)
    R.table(A, title, (STARS + " " + note).strip(), numbers=B)


def testtab(R, rows, title, note="", first="Test"):
    """rows: name, statistic, p-value, text after (null or reading)."""
    if not rows:
        return
    n = pd.DataFrame([{first: a[0], "Statistic": a[1], "p-value": a[2], "Null hypothesis": a[3] if len(a) > 3 else ""} for a in rows])
    d = n.astype(object)
    d["Statistic"] = [cell(a[1], 3) + star(a[2]) if a[1] is not None and np.isfinite(a[1]) else star(a[2]) for a in rows]
    d["p-value"] = [pval(a[2]) if a[2] is not None and np.isfinite(a[2]) else "" for a in rows]
    if not any(len(a) > 3 and a[3] for a in rows):
        d, n = d.drop(columns="Null hypothesis"), n.drop(columns="Null hypothesis")
    R.table(d, title, note, numbers=n)


def fitfig(p, t, y, fit, name, more=None, vlines=(), bands=None, h=380):
    """Observed and fitted values, with marked dates. more: other lines, name -> values."""
    L, B, L2 = pl.main()
    f = go.Figure()
    x = p.time(t)
    if bands:
        pl.band(f, x, bands[0], bands[1], B, "95% band", show=True)
    f.add_scatter(x=x, y=y, mode="lines", line=dict(color=pl.INK, width=1.5), name=name, hovertemplate="%{y:.4g}")
    if fit is not None:
        f.add_scatter(x=x, y=fit, mode="lines", line=dict(color=L, width=2.3), name="Fitted", hovertemplate="%{y:.4g}")
    for j, (n, v) in enumerate((more or {}).items()):
        f.add_scatter(x=x, y=v, mode="lines", line=dict(color=[L2, CAT[3], CAT[4], CAT[2], CAT[5]][j % 5], width=2, dash="dash"), name=n, hovertemplate="%{y:.4g}")
    marks(f, p, vlines, L2)
    f.update_yaxes(title_text=name)
    return pl.finish(f, h, True)


def marks(f, p, codes, color=None, **k):
    """Vertical lines at the given time codes."""
    for b in codes:
        a = p.time([b])[0]
        f.add_vline(x=pd.Timestamp(a).timestamp() * 1000 if isinstance(a, np.datetime64) else float(a), line=dict(color=color or pl.main()[2], width=1.6, dash="dash"), **k)


def irfgrid(R, items, title, note="", xtitle="Periods after the change", ytitle="Response", nc=3, zero=True, data=True, h=250):
    """Small figures of responses. items: (title, x, estimate, lower, upper, dict of other lines)."""
    L, B, L2 = pl.main()
    nc = min(nc, len(items))
    nr = int(np.ceil(len(items) / nc))
    f = pl.grid(nr, nc, [i[0] for i in items])
    seen = set()
    for j, (n, x, e, lo, hi, *m) in enumerate(items):
        ro, co = j // nc + 1, j % nc + 1
        if lo is not None:
            pl.band(f, x, lo, hi, B, "Band", ro, co, j == 0)
        f.add_scatter(x=x, y=e, mode="lines", line=dict(color=L, width=2.3), name="Estimate", showlegend=j == 0, hovertemplate="%{y:.4g}", row=ro, col=co)
        for i, (k, v) in enumerate((m[0] if m and m[0] else {}).items()):
            f.add_scatter(x=x, y=v, mode="lines", line=dict(color=[L2, CAT[3], CAT[4]][i % 3], width=1.7, dash="dash"), name=k, legendgroup=k, showlegend=k not in seen, hovertemplate="%{y:.4g}", row=ro, col=co)
            seen.add(k)
        if zero:
            f.add_hline(y=0, line=dict(color="#8a7a5c", width=1), row=ro, col=co)
    f.update_xaxes(title_text=xtitle, row=nr)
    f.update_yaxes(title_text=ytitle, col=1)
    d = pd.concat([pd.DataFrame({"Response": n, "Horizon": x, "Estimate": e, **({"Lower": lo, "Upper": hi} if lo is not None else {}), **(m[0] if m and m[0] else {})}) for n, x, e, lo, hi, *m in items]) if data else None
    R.fig(pl.finish(f, 90 + (h if nr > 1 else h + 60) * nr, True), title, note, data=d)
