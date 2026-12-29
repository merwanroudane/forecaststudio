"""The page that every forecasting method shares: what the series needs, the forecast, the model, the test period, the errors, the sensitivity.

Developed by Dr Merwan Roudane (merwanroudane920@gmail.com, https://github.com/merwanroudane).
"""
import numpy as np
import pandas as pd
import streamlit as st
from engine import fc, fceval as fe, pretest as pt, score as sc
from engine.base import ModelError
from engine.fc import BENCH, METHODS, TAUS, Data
from ui import cp, fp, plots as pl
from ui.colors import CAT
from ui.kit import P, advanced
from ui.report import cell, pval
from . import page as pg, residkit
from .page import EX, Out, T, peq, short

TRN = {"auto": "Logarithm, when the swings grow with the level", "none": "None", "log": "Logarithm", "bc": "Box-Cox, λ chosen", "sqrt": "Square root", "ihs": "Inverse hyperbolic sine"}
SEA = {"auto": "When a test finds a season", "none": "None", "mult": "Multiplicative indices", "add": "Additive indices", "stl": "STL"}
XH = {"known": "Known values of the file, else the last value", "fc": "Forecast by the theta method", "last": "Last value"}
IVM = {"auto": "Of the model; from past errors when it has none", "conf": "From the errors of the test period (conformal)", "norm": "Normal, with the size of past errors"}
PRE = {"quick": "Quick", "mid": "Balanced", "deep": "Thorough"}
FAMN = {"lin1": "Traditional linear", "nl1": "Traditional nonlinear", "comp": "Forecasting competitions", "adv1": "Advanced linear", "adv2": "Advanced nonlinear", "vol": "Volatility", "ml": "Machine learning", "dl": "Deep learning", "fm": "Foundation models", "hyb": "Hybrid", "fuz": "Fuzzy"}
LOW = ("RMSE", "MAE", "MAPE, %", "Symmetric MAPE, %", "MASE", "RMSSE", "Theil U1", "Theil U2", "CRPS")
# example, target, companions, options that suit the example
MAC = ["inflation", "interest", "spread"]
SPEC = {"har": ("market", "realized_variance", [], {}), "ewma": ("market", "price", [], {}), "svol": ("market", "price", [], {}), "msgarch": ("market", "price", [], {}), "lppls": ("market", "price", [], {}), "garch": ("market", "price", [], {}), "gas": ("market", "returns", [], {}), "croston": ("demand", "spare_part", [], {}), "ingarch": ("demand", "visits", [], {}), "growth": ("adoption", "users", [], {}), "bass": ("adoption", "users", [], {}), "grey": ("adoption", "users", [], {}),
        "msar": ("macro", "growth", [], {}), "sde": ("macro", "interest", [], {}), "qar": ("macro", "inflation", [], {}), "arfima": ("macro", "inflation", [], {}), "tvpar": ("macro", "inflation", ["growth"], {}), "dma": ("macro", "inflation", ["growth", "interest", "unemployment", "spread"], {}),
        "vecm": ("macro", "consumption", ["gdp"], {}), "ecm": ("macro", "consumption", ["gdp"], {}), "favar": ("macro", "growth", ["consumption", "inflation", "interest", "unemployment", "spread", "survey"], {}), "tvpvar": ("macro", "growth", ["inflation", "interest"], {}), "tvar": ("macro", "growth", ["spread"], {}), "adl": ("macro", "growth", ["spread", "interest"], {}), "dlag": ("macro", "growth", ["spread"], {}), "bsts": ("sales", "sales", ["promotion", "price", "web_index"], {})}


SPEC |= {"hygarch": SPEC["garch"], "hyhar": SPEC["har"], "hyecm": SPEC["ecm"], "hyvecm": SPEC["vecm"], "hyfactor": SPEC["favar"]}


def spec(m):
    if m.key in SPEC:
        return SPEC[m.key]
    if m.fam in ("ml", "dl", "fm") or m.fam == "fuz" and m.x:
        return ("sales", "sales", ["promotion", "price"], {})
    if m.fam == "vol":
        return ("market", "returns", [], {})
    if "sys" in m.tags:
        return ("macro", "growth", ["inflation", "interest", "spread"], {})
    if m.fam in ("nl1", "adv2"):
        return ("cycle", "population", [], {})
    return ("sales", "sales", ["promotion", "price"] if m.x == 2 else [], {})


# ==================================================================== choices
def data_opts(o, x, ex, xmode=0, sysx=False, H=None, target=None, preds=(), label=None):
    """Target, predictors, horizon and season."""
    e = EX.get(ex, {}) if getattr(x, "example", None) == ex else EX.get(getattr(x, "example", None), {})
    own = getattr(x, "example", None) == ex
    tg = target if own and target in x.vars else e.get("target")
    vs = list(x.vars)
    c = st.columns([2, 3, 1, 1] if xmode else [3, 1, 1])
    y = o.sel(c[0], "y", "Series to forecast", vs, index=vs.index(tg) if tg in vs else 0)
    X = []
    if xmode:
        r = [v for v in vs if v != y]
        d = [v for v in (preds if own else e.get("x", [])) if v in r]
        if xmode == 2 and not d:
            d = r[:2]
        X = o.multi(c[1], "x", label or ("Companion series" if sysx else "Predictors"), r, d if xmode == 2 or own and preds else [], help="These series are forecast together with the target." if sysx else "Their future values are needed: see “Predictors in the future” below.")
        if xmode == 2 and not X:
            st.warning("Choose at least one more series: this method works with several.")
            st.stop()
    H = o.int(c[-2], "H", "Periods ahead", H or e.get("h", max(6, min(12, len(x.df) // 10))), 1, 366)
    s = o.int(c[-1], "s", "Season length", max(1, x.per), 1, 366, help="12 for months, 4 for quarters, 1 for none.")
    return dict(y=y, X=X, H=H, s=s)


def method_opts(o, m, pre, over=None):
    """The options of a method, four in a row."""
    v = {}
    L = m.opts
    for i in range(0, len(L), 4):
        c = st.columns(4)
        for k, q in enumerate(L[i:i + 4]):
            d = (over or {}).get(q.n, q.value(pre))
            n = f"m_{m.key}_{pre}_{q.n}"
            if q.kind == "int":
                v[q.n] = o.int(c[k], n, q.label, int(d), q.a, q.b, q.help, q.step or 1)
            elif q.kind == "num":
                v[q.n] = o.num(c[k], n, q.label, d, q.a, q.b, q.help, q.step)
            elif q.kind == "sel":
                ks = list(q.a)
                v[q.n] = o.sel(c[k], n, q.label, q.a, q.help, ks.index(d) if d in ks else 0)
            elif q.kind == "tog":
                v[q.n] = o.tog(c[k], n, q.label, bool(d), q.help)
            else:
                v[q.n] = o.text(c[k], n, q.label, d, q.help)
    return v


def test_opts(o, H, slow=0, trans="auto", seas="auto", x=False, sens=True, own=True, k=0):
    """Everything around the model: transformation, future of the predictors, test period, intervals."""
    a = {}
    with advanced("Transformation, test period, intervals"):
        c = st.columns(4)
        a["trans"] = o.sel(c[0], "trans", "Transformation", TRN, index=list(TRN).index(trans), help="Forecasts come back to the original scale.")
        a["seas"] = o.sel(c[1], "seas", "Take the season out first", SEA, index=list(SEA).index(seas), help="Use it for methods without a season. With a seasonal model it would treat the season twice.")
        a["xhow"] = o.sel(c[2], "xhow", "Predictors in the future", XH, off=not x, help="Known values are rows of the file after the last value of the target. Scenarios have their own page.")
        a["iv"] = o.sel(c[3], "iv", "Intervals", IVM)
        c = st.columns(4)
        a["k"] = o.int(c[0], "k", "Forecast dates in the test", k or {0: 24, 1: 12, 2: 5}.get(slow, 5), 0, 300, help="The method is estimated again at each of these past dates, without seeing what came later. 0 leaves the test out.")
        a["step"] = o.int(c[1], "step", "Periods between dates", 1, 1, 60)
        a["moving"] = o.int(c[2], "moving", "Moving window, periods", 0, 0, 100000, help="0 uses all the past. A window forgets old data, which helps after a break.")
        a["level"] = o.sel(c[3], "level", "Interval level, %", [80, 90, 95, 99], index=2)
        c = st.columns([2, 1, 1])
        bn = ["naive", "snaive", "drift", "theta"]
        a["bench"] = o.multi(c[0], "bench", "Simple methods to beat", list(BENCH), bn, names=BENCH)
        a["thr"] = o.text(c[1], "thr", "A level of interest", "", help="The page gives the probability of passing it. Empty: the last value.")
        a["seed"] = o.int(c[2], "seed", "Random seed", 1, 0, 2 ** 31 - 1)
        a["sens"] = st.toggle("Repeat the forecast with other options and other samples", sens, key=o.k("sens"), persist_state=P) if sens is not None else False
        o.val["sens"] = a["sens"]
    try:
        a["thr"] = float(a["thr"].replace(",", ".")) if a["thr"].strip() else None
    except ValueError:
        st.error("The level of interest must be a number.")
        st.stop()
    return a


# ==================================================================== data
class Box:
    """Series, predictors, their future and the calendar."""

    def __init__(self, x, a, minn=8):
        D, t = x.get([a["y"]] + list(a["X"]))
        self.y, self.X, self.t, self.H = D[:, 0], D[:, 1:] if a["X"] else None, t, a["H"]
        self.name, self.xn, self.s, self.x = a["y"], list(a["X"]), a["s"], x
        self.tm, self.tl = x.time(t), [x.tlab(k) for k in t]
        k = t[-1] + np.arange(1, a["H"] + 1)
        self.xf, self.xl = x.time(k), [x.tlab(i) for i in k]
        self.given = None
        if a["X"]:
            g = x.df.set_index("_t")[list(a["X"])].reindex(k).to_numpy(float)
            j = 0
            while j < len(g) and np.isfinite(g[j]).all():
                j += 1
            self.given = g[:j] if j else None
        self.all = np.concatenate([np.asarray(self.tm), np.asarray(self.xf)])
        n = int(x.df[a["y"]].notna().sum())
        self.lost = n - len(D)

    def data(self, a, cb=None, show=True, X=None):
        F = fc.future(self.X, self.xn, self.H, a["xhow"], self.s, self.given) if self.X is not None else None
        return Data(self.s, self.X, F, self.xn, self.t, self.t[-1] + np.arange(1, self.H + 1), a["seed"], cb, None, show, self.x.freq)


# ==================================================================== parts of a page
def quantiles(r, tr, iv):
    """The distribution of the forecast and where it comes from."""
    q = r.quant()
    if iv == "auto" and q is not None:
        return q, "own", "The intervals are those of the model" + (": simulated futures." if r.paths is not None else ".")
    if tr is not None and np.isfinite(tr.E).sum() >= 8:
        if iv == "norm":
            from scipy import stats
            return r.mean[:, None] + fc.scales(tr.E)[:, None] * stats.norm.ppf(TAUS)[None], "past", "Normal intervals; their width is the size of the errors in the test period."
        return fc.conformal(r.mean, tr.E), "past", "The intervals come from the errors of the test period, horizon by horizon (conformal prediction)."
    if q is not None:
        return q, "own", "The intervals are those of the model."
    if r.fit is not None:
        return None, "none", ""
    return None, "none", ""


def simple_q(b, r):
    """When there is neither a test period nor a distribution: errors inside the sample, growing with the root of the horizon."""
    from scipy import stats
    e = b.y - r.fit if r.fit is not None else np.diff(b.y)
    sd = np.nanstd(e) * np.sqrt(np.arange(1, b.H + 1))
    return r.mean[:, None] + sd[:, None] * stats.norm.ppf(TAUS)[None]


def before(out, b, m=None, c=None):
    """What the series asks for, and what the model on this page contains."""
    out.tab("Before the model")
    c = c or pt.check(b.y, b.s)
    if c["flat"]:
        out.bad("The series does not vary.")
        return c
    n = len(b.y)
    out.cards({"Periods": n, "Smallest": b.y.min(), "Mean": b.y.mean(), "Largest": b.y.max(), "Std. deviation": b.y.std(ddof=1), "Strength of the trend, 0 to 1": float(c["strength"][0]), "Strength of the season, 0 to 1": float(c["strength"][1]), "Predictability of the changes, 0 to 100": c["omega"]})
    rows, bad = [], {}
    for q in c["Q"]:
        has = "–"
        if m is not None and q["need"] in pt.NEED:
            ok = bool(m.can.get(q["need"]))
            has = "" if not q["found"] else "In the model" if ok else "Not in the model"
            if q["found"] and not ok:
                bad.setdefault(q["need"], q["Question"])
        rows.append({"Question": q["Question"], "Test": q["Test"], "Null hypothesis": q["null"] or "–", "Statistic": q["stat"] if q["stat"] is not None else np.nan, "p-value": q["p"] if q["p"] is not None else np.nan, "Reading": q["text"]} | ({"This method": has or "–"} if m is not None else {}))
    out.table(pd.DataFrame(rows), "What the series asks for", "Tests of memory, variance, nonlinearity and breaks use the series after: " + (", ".join(c["done"]) or "no change") + ".")
    if m is not None:
        if bad:
            out.bad(f"{m.name} does not contain everything that was found: {', '.join(v.lower() for v in bad.values())}. Either treat the series (options “Transformation” and “Take the season out first”, or the pages on problems of the series), or use a method that contains the feature. The test period shows which one forecasts better.")
            ks = []
            for v in bad:
                ks += [k for k in pt.GOTO.get(v, "").split() if k != m.key and k not in ks][:2]
            out.links(ks[:6], "Methods that contain it")
        else:
            out.good(f"{m.name} contains the features that were found.")
    q = c["brk"]
    out.fig(lambda: fp.view(b.tm, b.y, c["outs"], q[0] if q and q[1] < .05 else None, None, b.name), "The series, its trend, unusual values and breaks", data=pd.DataFrame({"Time": b.tl, b.name: b.y}))
    from engine.desc import acf
    k = min(max(2 * b.s, 20), n // 3, 60)
    r1, p1 = acf(c["z"], min(k, len(c["z"]) // 2))
    out.fig(lambda: fp.correl(r1, p1, len(c["z"]), b.s), "Autocorrelations after the changes above", "Dashed: 95% limits of a series without memory." + (" Orange: seasonal lags." if b.s > 1 else ""))
    if b.s > 1 and n > 2 * b.s:
        out.fig(lambda: fp.season(b.y, b.s), "The season")
    if c["outs"]:
        out.table(pd.DataFrame([{"Period": b.tl[i], "Kind": {"AO": "Outlier in one period", "LS": "Level shift", "TC": "Temporary change"}[k_], "Value": b.y[i], "t": t} for i, k_, _, t in c["outs"] if i < n]), "Unusual periods")
    return c


def draw(out, parts, b):
    """Tables and figures of the model itself."""
    n = len(b.y)
    pad = lambda v: np.r_[np.full(max(n - len(v), 0), np.nan), np.asarray(v, float)][-n:]
    padm = lambda M: np.vstack([np.full((max(n - len(M), 0), M.shape[1]), np.nan), M])[-n:]
    from scipy import stats
    for q in parts:
        if q is None:
            continue
        k, r = q[0], q[1:]
        if k == "table":
            out.table(r[0], r[1], r[2] if len(r) > 2 else "")
        elif k == "coef":
            nm, v, se = r[0], np.asarray(r[1], float), None if r[2] is None else np.asarray(r[2], float)
            d = {"Coefficient": list(nm), "Estimate": v}
            if se is not None:
                with np.errstate(all="ignore"):
                    z = v / np.where(se > 0, se, np.nan)
                d |= {"Std. error": se, "t": z, "p-value": 2 * stats.norm.sf(np.abs(z))}
            out.table(pd.DataFrame(d), r[3], r[4] if len(r) > 4 else "")
        elif k == "line":
            out.fig(lambda: cp.curve(r[0], np.asarray(r[1], float), xtitle=r[3], ytitle=r[4], markers=len(r[0]) < 40), r[2])
        elif k == "lines":
            D = {a: pad(v) for a, v in r[0].items()}
            if len(D) <= 1:
                out.fig(lambda: pl.lines(b.tm, list(D.values()), list(D), next(iter(D), "")), r[1], r[2] if len(r) > 2 else "")
            else:
                out.fig(lambda: pl.panels(b.tm, list(D.values()), list(D), zero=False), r[1], r[2] if len(r) > 2 else "")
        elif k == "lines0":
            D = r[0]
            out.fig(lambda: pl.lines(np.arange(len(next(iter(D.values())))), [np.asarray(v, float) for v in D.values()], list(D), "", r[2] if len(r) > 2 else ""), r[1], r[3] if len(r) > 3 else "")
        elif k == "curves":
            out.fig(lambda: pl.lines(r[0], [np.asarray(v, float) for v in r[1].values()], list(r[1]), r[4] if len(r) > 4 else "", r[3] if len(r) > 3 else ""), r[2])
        elif k == "curve":
            out.fig(lambda: _curve(*r[:4]), r[4])
        elif k == "comp":
            D = {a: pad(v) for a, v in r[0].items()}
            out.fig(lambda: pl.panels(b.tm, list(D.values()), list(D), zero=False, nc=1, h=170), r[1], data=pd.DataFrame({"Time": b.tl} | D))
        elif k == "bar":
            out.fig(lambda: cp.hbars(r[0], r[1], r[3] if len(r) > 3 else "", fmt=".3g"), r[2])
        elif k == "fan":
            out.fig(lambda: fp.options(b.tm, b.y, b.xf, r[0], b.name) if len(next(iter(r[0].values()))) == b.H else pl.lines(np.arange(1, 1 + len(next(iter(r[0].values())))), list(r[0].values()), list(r[0])), r[1], r[2] if len(r) > 2 else "")
        elif k == "roots":
            Z = {nm: np.atleast_1d(np.asarray(v, complex)) for nm, v in (("AR", r[0]), ("MA", r[1]))}
            if any(len(z) for z in Z.values()):
                out.fig(lambda: _circle(Z), r[2], "Points inside the circle: stable and invertible. An AR root near 1 means shocks that last; AR and MA roots at the same place cancel out.")
        elif k == "spec":
            out.fig(lambda: cp.curve(1 / np.maximum(r[0], 1e-9), r[1], xtitle="Period length", ytitle="Density", logx=True), r[2])
        elif k == "stack":
            out.fig(lambda: fp.stack(b.xf, np.asarray(r[1]), list(r[0]), b.name), r[2], r[3] if len(r) > 3 else "")
        elif k == "others":
            lo, hi = (None, None) if r[3] is None else (np.asarray(r[3])[0], np.asarray(r[3])[1])
            out.fig(lambda: fp.others(b.tm, r[1], b.xf, np.asarray(r[2]), lo, hi, list(r[0]), b.H), r[4])
        elif k == "regime":
            g = np.r_[np.full(max(n - len(r[0]), 0), -1), np.asarray(r[0], int)][-n:]
            out.fig(lambda: fp.regime(b.tm, b.y, g, list(r[1]), b.name), r[2])
        elif k == "prob":
            M = padm(np.asarray(r[0], float))
            out.fig(lambda: fp.probs(b.tm, M, list(r[1])), r[2])
        elif k == "band":
            v, lo, hi = pad(r[0]), pad(r[1]), pad(r[2])
            out.fig(lambda: cp.curve(b.tm, v, lo, hi, name="Median"), r[3])
        elif k == "heat":
            out.fig(lambda: pl.heat(np.asarray(r[0], float), list(r[1]), list(r[2]), r[4] if len(r) > 4 else "", text=np.asarray(r[0]).size <= 200, xtitle=r[6] if len(r) > 6 else ""), r[3], r[5] if len(r) > 5 else "")
        elif k == "tests":
            out.tests([pg.T(*v) for v in r[0]], r[1], r[2] if len(r) > 2 else "")
        elif k == "ale":
            out.fig(lambda: cp.small([(nm, {nm: (g, v)}, None) for nm, (g, v) in r[0].items()], "Value of the predictor", "Effect", nc=2, legend=False), r[1], r[2] if len(r) > 2 else "")
        elif k == "note":
            out.note(r[0], r[1] if len(r) > 1 else "info")


def _curve(x, y, g, v):
    import plotly.graph_objects as go
    L, _, L2 = pl.main()
    f = go.Figure()
    f.add_scatter(x=x, y=y, mode="markers", marker=dict(size=5, color=pl.rgba(L, .45)), name="Data", hovertemplate="%{x:.4g}, %{y:.4g}")
    f.add_scatter(x=g, y=v, mode="lines", line=dict(color=L2, width=2.8), name="Estimated function", hovertemplate="%{y:.4g}")
    return pl.finish(f, 380, True, False)


def _circle(Z):
    import plotly.graph_objects as go
    f = go.Figure()
    w = np.linspace(0, 2 * np.pi, 200)
    f.add_scatter(x=np.cos(w), y=np.sin(w), mode="lines", line=dict(color="#8a7a5c", width=1.4), showlegend=False, hoverinfo="skip")
    for j, (n, z) in enumerate(Z.items()):
        if len(z):
            f.add_scatter(x=z.real, y=z.imag, mode="markers", name=f"{n}, inverse roots", marker=dict(size=11, color=CAT[j], symbol=("circle", "x")[j]), customdata=np.abs(z), hovertemplate="modulus %{customdata:.3f}")
    f.update_yaxes(scaleanchor="x")
    return pl.finish(f, 420, True, False)


def forecast(out, b, r, Q, src, name, a, tr=None, paths=None):
    """Numbers, fan, distribution, probabilities."""
    out.tab("Forecast")
    lv = a["level"]
    lo, hi = fc.interval(Q, lv)
    l8, h8 = fc.interval(Q, 80)
    y0 = b.y[-1]
    md = Q[:, len(TAUS) // 2]
    ch = 100 * (r.mean[-1] / y0 - 1) if y0 > 0 and (b.y > 0).all() else None
    out.cards({"Next period": r.mean[0], f"In {b.H} periods": r.mean[-1], "Last value": y0} | ({"Change from today to the end": f"{ch:+.1f}%"} if ch is not None else {}) | {f"{lv}% interval, next period": f"{cell(lo[0], 3)} to {cell(hi[0], 3)}", f"{lv}% interval, last period": f"{cell(lo[-1], 3)} to {cell(hi[-1], 3)}"})
    out.good(f"{name}{', ' + r.label if r.label else ''}: the forecast for {b.xl[0]} is {cell(float(r.mean[0]), 3)}, and for {b.xl[-1]} it is {cell(float(r.mean[-1]), 3)}, against {cell(float(y0), 3)} in {b.tl[-1]}." + f" With probability {lv}% the value of {b.xl[-1]} lies between {cell(float(lo[-1]), 3)} and {cell(float(hi[-1]), 3)}.")
    far = np.abs(r.mean - md) > .02 * (hi - lo)
    out.fig(lambda: fp.fan(b.tm, b.y, b.xf, r.mean, Q, TAUS, b.name, r.fit, median=md if far.any() else None), "Data, fitted values and forecast", src + " Shades: 50, 80, 95 and 99%.")
    d = pd.DataFrame({"Period": b.xl, "Forecast": r.mean, "Median": md, "80% low": l8, "80% high": h8} | ({f"{lv}% low": lo, f"{lv}% high": hi} if lv != 80 else {}))
    if (b.y > 0).all():
        pre = np.r_[y0, r.mean[:-1]]
        d["Change, %"] = 100 * (r.mean / pre - 1)
        if b.s > 1 and len(b.y) >= b.s:
            z = np.r_[b.y[-b.s:], r.mean]
            d["Change over a season, %"] = 100 * (r.mean / z[:b.H] - 1)
    out.table(d, "Forecasts", src)
    out.fig(lambda: fp.ridges(Q, TAUS, b.xl, b.name, y0), "Distribution of the forecast at each horizon")
    g = a.get("thr")
    g = y0 if g is None else g
    pr = np.array([1 - np.interp(g, np.maximum.accumulate(q) + np.arange(len(q)) * 1e-12, TAUS, 0, 1) for q in Q])
    e = {"Period": b.xl, f"Probability of more than {cell(float(g), 3)}, %": 100 * pr, "Probability of less, %": 100 * (1 - pr)}
    if r.paths is not None:
        M = np.maximum.accumulate(r.paths, 1)
        m_ = np.minimum.accumulate(r.paths, 1)
        e["Above it at least once so far, %"] = 100 * (M > g).mean(0)
        e["Below it at least once so far, %"] = 100 * (m_ < g).mean(0)
    out.table(pd.DataFrame(e), "Probabilities" + (" of passing the last value" if a.get("thr") is None else ""), "Type another level in “A level of interest”.", digits=1)
    if r.paths is not None and b.H > 1:
        w = []
        for nm, f in (("Sum over the horizon", lambda z: z.sum(1)), ("Mean over the horizon", lambda z: z.mean(1)), ("Largest value", lambda z: z.max(1)), ("Smallest value", lambda z: z.min(1))):
            v = f(r.paths)
            w.append({"Quantity": nm, "Mean": v.mean(), "Median": np.median(v)} | {f"{lv}% low": np.quantile(v, .5 - lv / 200), f"{lv}% high": np.quantile(v, .5 + lv / 200)})
        out.table(pd.DataFrame(w), "Quantities over the whole horizon", "From the simulated futures, which keep the link between periods.")
        out.fig(lambda: fp.spread(b.tm, b.y, b.xf, r.paths, b.name), "Forty simulated futures")
    if (b.y >= 0).all() and lo[-1] < 0:
        out.note("The interval contains negative values although the series has none. A logarithm keeps the forecasts positive.", "info")


def testing(out, b, tr, a, m, own):
    """Rolling evaluation against simple methods."""
    out.tab("Test period")
    H = b.H
    A, F = tr.A, tr.F
    sa, sb = sc.basis(b.y, b.s, tr.ends)
    R = fc.rivals(tr, b.y, b.s, a["bench"])
    N = [m.name] + [BENCH[k] for k in R]
    L = [F] + list(R.values())
    C = [sc.point(f, A, tr.last, sa, sb) for f in L]
    Q = tr.Q if own and tr.Q is not None else fc.pastq(tr)
    if a["iv"] == "conf" or a["iv"] == "norm":
        Q = fc.pastq(tr)
    D = sc.density(Q, A, sa, a["level"]) if np.isfinite(Q).any() else {}
    k = len(tr.ends)
    best = int(np.argmin([c["RMSE"] for c in C[1:]])) + 1 if len(C) > 1 else None
    out.cards({"Forecast dates": k, "Errors": int(np.isfinite(tr.E).sum()), "RMSE": C[0]["RMSE"], "MASE": C[0]["MASE"]} | ({f"Coverage of {a['level']}% intervals": f"{D['Coverage, %']:.0f}%"} if D and np.isfinite(D["Coverage, %"]) else {}) | ({"Gain over the best simple method": f"{100 * (1 - C[0]['RMSE'] / C[best]['RMSE']):+.0f}%"} if best else {}))
    if best:
        l1, l2 = sc.losses(F, A), sc.losses(L[best], A)
        s, p = sc.dm(l1, l2, max(1, H // a["step"]))
        w = C[0]["RMSE"] < C[best]["RMSE"]
        tx = f"{m.name} has {'smaller' if w else 'larger'} errors than the best simple method ({N[best].lower()}): RMSE {cell(C[0]['RMSE'], 3)} against {cell(C[best]['RMSE'], 3)}."
        if np.isfinite(p):
            tx += f" The difference is {'statistically clear' if p < .05 else 'not statistically clear'} (Diebold and Mariano, {peq(p)})."
        (out.good if w else out.bad)(tx)
    out.table(pd.DataFrame([{"Method": n} | c for n, c in zip(N, C)]), "Criteria, all horizons together", "Smaller is better, except for the correlation and the direction. MASE and RMSSE below 1: better than the naive forecast inside the sample.", digits=3)
    out.fig(lambda: fp.origins(b.tm, b.y, F, tr.ends, H, b.all, b.name), "The forecasts made from each past date", f"{k} dates, {'moving window of ' + str(a['moving']) + ' periods' if a['moving'] else 'all the past used at each date'}.")
    if H > 1:
        rm = lambda f: np.sqrt(np.nanmean((A - f) ** 2, 0))
        out.fig(lambda: fp.horizons([rm(f) for f in L], N), "Size of the errors by horizon")
        T_ = [{"Horizon": h + 1, "Errors": int(np.isfinite(A[:, h] - F[:, h]).sum())} | {q: v for q, v in sc.point(F, A, tr.last, sa, sb, h).items() if q in ("Mean error", "RMSE", "MAE", "Symmetric MAPE, %", "MASE", "Theil U2", "Right direction, %")} for h in range(H) if np.isfinite(A[:, h] - F[:, h]).any()]
        out.table(pd.DataFrame(T_), "Criteria by horizon", digits=3)
    out.fig(lambda: fp.errmap(tr.E, [b.tl[e - 1] for e in tr.ends]), "Errors by date and horizon", "Blue: forecast too high. Red: too low.")
    rows = []
    y1, f1, l1_ = A[:, 0], F[:, 0], tr.last
    ok = np.isfinite(y1)
    if ok.sum() >= 8:
        for n, s, p in fe.unbiased(y1[ok], f1[ok], 1):
            rows.append(T(n, "No systematic error", s, "t or F", p, "Biased", "No bias found"))
        _, s, p = fe.direction(y1[ok], f1[ok], l1_[ok])
        rows.append(T("Pesaran and Timmermann (1992)", "Direction no better than chance", s, "Normal", p, "Finds the direction", "Direction not shown"))
    for j in range(1, len(L)):
        h = max(1, H // a["step"])
        for w, how in (("squared", "sq"), ("absolute", "abs")):
            s, p = sc.dm(sc.losses(F, A, how), sc.losses(L[j], A, how), h)
            if np.isfinite(s):
                rows.append(T(f"Diebold and Mariano, {w} errors, against: {N[j].lower()}", "Equal accuracy", s, "t", p, f"{m.name} better" if s < 0 else f"{N[j]} better", "No clear difference"))
        e1, e2 = (A[:, 0] - F[:, 0])[ok], (A[:, 0] - L[j][:, 0])[ok]
        if len(e1) >= 8:
            s, p = fe.encompass(e1, e2)
            rows.append(T(f"Encompassing, against: {N[j].lower()}", "The rival adds nothing", s, "t", p, "The rival adds information: combine", "The rival adds nothing"))
            s, p = fe.giacomini(e1 ** 2 - e2 ** 2)
            rows.append(T(f"Giacomini and White, against: {N[j].lower()}", "Equal accuracy, whatever was known", s, "χ²(2)", p, "The better one can be told in advance", "No clear difference"))
    out.tests(rows, "Tests of the forecasts", "Bias, direction, encompassing and the conditional test use one step ahead; Diebold and Mariano uses all horizons, with the correction of Harvey, Leybourne and Newbold.")
    if len(L) > 2 and k >= 8:
        LL = np.column_stack([sc.losses(f, A) for f in L])
        p = fe.mcs(LL, 999, max(2, H // a["step"] + 1))
        out.table(pd.DataFrame({"Method": N, "Mean squared error": LL.mean(0), "p-value": p, "In the set": ["yes" if v >= .1 else "no" for v in p]}).sort_values("p-value", ascending=False), "Model confidence set", "Hansen, Lunde and Nason (2011), 90%: the methods that may be the best one.")
    if D:
        lev, cov = sc.coverages(Q, A)
        z = sc.pit(Q, A)
        out.fig(lambda: fp.calibration(lev, cov, z), "Are the intervals honest?", "Left: the line should follow the diagonal. Right: the bars should have the same height; dotted lines are 95% limits." + ("" if own else " Intervals from the errors that were known at each date."))
        out.table(pd.DataFrame({"Interval, %": lev, "Observed coverage, %": cov}).T.reset_index().rename(columns={"index": ""}).pipe(lambda q: q.set_axis([""] + [f"{v:.0f}" for v in lev], axis=1)).iloc[1:], "Coverage by level", digits=1)
        out.table(pd.DataFrame([D]), f"Criteria of the {a['level']}% interval and of the whole distribution", "CRPS: distance between the forecast distribution and the outcome, in the unit of the series.")
        rows = []
        z1 = z[:, 0][np.isfinite(z[:, 0])]
        if len(z1) >= 12:
            from scipy import stats
            s, p = fe.berkowitz(stats.norm.ppf(np.clip(z1, .002, .998)))
            rows.append(T("Berkowitz (2001), one step ahead", "The distribution is right", s, "χ²(3)", p, "The distribution is not right", "No fault found"))
            s, p = stats.kstest(z1, "uniform")
            rows.append(T("Kolmogorov and Smirnov, one step ahead", "The distribution is right", s, "KS", p, "The distribution is not right", "No fault found"))
        lo, hi = fc.interval(Q[:, 0], a["level"])
        o1 = np.isfinite(lo) & np.isfinite(A[:, 0])
        if o1.sum() >= 12:
            try:
                q = fe.coverage((A[o1, 0] < lo[o1]) | (A[o1, 0] > hi[o1]), 1 - a["level"] / 100)
                for nm, i, h0 in (("Kupiec (1995)", 0, "The share of misses is right"), ("Christoffersen (1998), independence", 2, "Misses do not come together"), ("Christoffersen (1998), both", 4, "Both")):
                    rows.append(T(nm, h0, q[i], "χ²", q[i + 1], "The interval is not right", "No fault found"))
            except (TypeError, IndexError, ValueError, ZeroDivisionError):
                pass
        out.tests(rows, "Tests of the intervals and of the distribution")
    return C[0], D


def versus(out, b, tr, a, m, items, x, cb=lambda v: None, tab="The hybrid and its parts", what="part"):
    """Other methods on the same past dates. items: (key, options, name)."""
    out.tab(tab)
    H, L, N, bad = b.H, [tr.F], [m.name], []
    for j, (k, o, nm) in enumerate(items):
        q = METHODS[k]
        try:
            t = fc.backtest(q, b.y, H, Data(b.s, b.X if q.x else None, b.given if q.x else None, b.xn if q.x else [], b.t, None, a["seed"], None, None, False, x.freq), o, a["trans"], "auto" if b.s > 1 and not q.can["season"] and q.fam != "vol" else "none", a["k"], a["step"], a["moving"], q.fam not in ("dl", "hyb") and o.get("tune", "no") == "no", a["xhow"], None, tr.ends)
            if len(t.ends) != len(tr.ends):
                raise ModelError("it could not be estimated at every date")
            L.append(t.F), N.append(nm)
        except (ModelError, np.linalg.LinAlgError, ValueError) as e:
            bad.append(f"{nm}: {e}")
        cb((j + 1) / len(items))
    if bad:
        out.note("Left out. " + " ".join(bad), "info")
    if len(L) < 2:
        return
    A = tr.A
    sa, sb = sc.basis(b.y, b.s, tr.ends)
    C = [sc.point(f, A, tr.last, sa, sb) for f in L]
    i = int(np.argmin([c["RMSE"] for c in C[1:]])) + 1
    h = max(1, H // a["step"])
    st, p = sc.dm(sc.losses(L[0], A), sc.losses(L[i], A), h)
    w = C[0]["RMSE"] < C[i]["RMSE"]
    g = 100 * (1 - C[0]["RMSE"] / C[i]["RMSE"])
    (out.good if w else out.bad)(f"On the same {len(tr.ends)} dates {m.name[:1].lower() + m.name[1:] if not m.name[:2].isupper() else m.name} has {abs(g):.1f}% {'smaller' if w else 'larger'} errors (RMSE) than its best {what}, {N[i]}." + (f" Diebold and Mariano: {peq(p)}." if np.isfinite(p) else "") + ("" if w else f" On these data {N[i]} alone is enough."))
    out.table(pd.DataFrame([{"Method": n} | c | {"Gain against the first line, RMSE %": 100 * (1 - c["RMSE"] / C[0]["RMSE"]) if j else np.nan} for j, (n, c) in enumerate(zip(N, C))]), "Criteria on the same dates", digits=3)
    if H > 1:
        out.fig(lambda: fp.horizons([np.sqrt(np.nanmean((A - f) ** 2, 0)) for f in L], N), "Size of the errors by horizon")
    out.fig(lambda: cumul([np.nanmean((A - f) ** 2, 1) for f in L], [b.tm[e - 1] for e in tr.ends], N), "Where the difference comes from", "Sum of the squared errors of the first method minus those of each other one. A falling line: the first method gains.")
    rows = []
    e0 = (A - L[0])[:, 0]
    ok = np.isfinite(e0)
    for j in range(1, len(L)):
        s_, p_ = sc.dm(sc.losses(L[0], A), sc.losses(L[j], A), h)
        if np.isfinite(s_):
            rows.append(T(f"Diebold and Mariano, against: {N[j]}", "Equal accuracy", s_, "t", p_, "First method better" if s_ < 0 else f"{N[j]} better", "No clear difference"))
        if ok.sum() >= 8:
            e1 = (A - L[j])[:, 0][ok]
            s_, p_ = fe.encompass(e0[ok], e1)
            rows.append(T(f"Encompassing: does {N[j]} add to the first method?", "It adds nothing", s_, "t", p_, "It adds: combine them", "It adds nothing"))
            s_, p_ = fe.encompass(e1, e0[ok])
            rows.append(T(f"Encompassing: does the first method add to {N[j]}?", "It adds nothing", s_, "t", p_, "It adds", "It adds nothing"))
    out.tests(rows, "Tests on the same dates", "Encompassing uses one step ahead.")
    if len(tr.ends) >= 8 and len(L) > 2:
        LL = np.column_stack([sc.losses(f, A) for f in L])
        p = fe.mcs(LL, 999, max(2, h + 1))
        out.table(pd.DataFrame({"Method": N, "Mean squared error": LL.mean(0), "p-value": p, "In the set": ["yes" if v >= .1 else "no" for v in p]}), "Model confidence set, 90%")
    return N, L


def cumul(E, t, N):
    return cp.groups(t, {n: np.cumsum(E[0] - e) for n, e in zip(N[1:], E[1:])}, "Sum of the differences", "Forecast date", shade=None)


def errors(out, b, r, m):
    """Residual tests on the scale on which the model was estimated."""
    if r.fit is None or np.isfinite(r.fit).sum() < 25:
        return
    with np.errstate(all="ignore"):
        e = r.T.go(b.y) - r.T.go(r.fit)
    i = np.flatnonzero(np.isfinite(e))
    i = i[i >= i[-1] - 2999]
    e = e[i]
    if len(e) < 25 or np.ptp(e) < 1e-13:
        return
    n = len(e)
    M = min(max(10, min(2 * b.s, 24)), n // 4)
    q = residkit.compute(dict(tm=M, tb=299, tk=1, tmc=0, tdc=0), e, min(max((r.k or 1) - 1, 0), 4, M - 2), None, r.T.go(r.fit)[i], b.s)
    q["model"] = True
    out.tab("Errors after the model")
    out.call(lambda R: residkit.show(R, q, np.asarray(b.tm)[i], lambda j: b.tl[i[int(j)]]))


def sensitivity(out, b, m, a, o, base, cb):
    """Other options, other samples, other transformations."""
    out.tab("Sensitivity")
    sets = {}
    if m.sens:
        k, vs = m.sens
        q = next((z for z in m.opts if z.n == k), None)
        lab = q.label if q else k
        sets[lab] = [(f"{(q.a or {}).get(v, v) if q and q.kind == 'sel' else v}", o | {k: v}, a["trans"], a["seas"], 0, 0) for v in vs]
    n = len(b.y)
    sets["Start of the sample"] = [(f"from {b.tl[c]}", o, a["trans"], a["seas"], c, 0) for c in (int(.15 * n), int(.3 * n), int(.5 * n)) if n - c >= max(m.minn, 3 * b.s, 12)]
    sets["End of the sample"] = [(f"known until {b.tl[-1 - c]}", o, a["trans"], a["seas"], 0, c) for c in (1, 2, 3) if n - c >= m.minn]
    if not m.pos and m.fam != "vol":
        sets["Transformation"] = [(TRN[t], o, t, a["seas"], 0, 0) for t in (("none", "log", "sqrt") if (b.y > 0).all() else ("none", "ihs"))]
    if b.s > 1 and not m.can["season"]:
        sets["Season"] = [(SEA[t], o, a["trans"], t, 0, 0) for t in ("none", "add", "stl")]
    todo = sum(len(v) for v in sets.values())
    j, rows = 0, []
    for t, L in sets.items():
        D = {}
        for nm, op, tr, se, c, e in L:
            j += 1
            cb(j / todo)
            try:
                y = b.y[c:n - e if e else n]
                X = None if b.X is None else b.X[c:n - e if e else n]
                gv = None if b.X is None else np.vstack([b.X[n - e:], b.given]) if b.given is not None else b.X[n - e:] if e else None
                d = Data(b.s, X, fc.future(X, b.xn, b.H + e, a["xhow"], b.s, gv), b.xn, b.t[c:n - e if e else n], b.t[-1] - e + np.arange(1, b.H + e + 1), a["seed"], None, None, False, b.x.freq)
                f = fc.once(m, y, b.H + e, d, op, tr, se).mean[e:]
            except (ModelError, np.linalg.LinAlgError, ValueError, IndexError, FloatingPointError, ZeroDivisionError):
                continue
            D[nm] = f
            rows.append({"Changed": t, "Choice": nm, "Next period": f[0], f"In {b.H} periods": f[-1], "Mean": f.mean(), "Mean distance from the forecast, %": 100 * np.mean(np.abs(f - base)) / max(np.mean(np.abs(base)), 1e-300)})
        if D:
            D = {"On this page": base} | D
            out.fig(lambda: fp.options(b.tm, b.y, b.xf, D, b.name), t)
    if rows:
        out.table(pd.DataFrame(rows), "Forecasts under other choices", digits=3)
        w = max(r["Mean distance from the forecast, %"] for r in rows)
        out.note(f"The largest change moves the forecast by {w:.1f}% on average. " + ("The forecast hardly depends on these choices." if w < 3 else "Report the range, not only one number." if w < 15 else "The forecast depends strongly on these choices: compare them in the test period before relying on one."), "success" if w < 3 else "info" if w < 15 else "warning")


def about(out, m, a, o, r):
    out.tab("Method")
    if m.eq:
        out.note(m.eq, "info")
    out.table(pd.DataFrame({"Step": range(1, len(m.steps) + 1), "What is done": m.steps}), "Steps")
    out.table(pd.DataFrame([{"Feature": v, "In this method": "yes" if m.can.get(k) else "no"} for k, v in pt.NEED.items() if k != "zero" or m.can.get("zero")]), "What the method contains")
    out.table(pd.DataFrame([("When to use it", m.when), ("Family", FAMN.get(m.fam, m.fam)), ("References", m.ref), ("The same method in", m.pk or "–"), ("Transformation used", r.T.say()), ("Season taken out", r.A.say()), ("Smallest sample", f"{m.minn} periods")], columns=["", " "]), "In short")


# ==================================================================== the page of a method
ICON = {"lin1": "show_chart", "nl1": "ssid_chart", "comp": "emoji_events", "adv1": "stacked_line_chart", "adv2": "airline_stops", "vol": "candlestick_chart", "ml": "account_tree", "dl": "hub", "fm": "public", "hyb": "merge", "fuz": "blur_on"}


def work(out, x, m, a, op, cb):
    b = Box(x, a, m.minn)
    if b.lost:
        out.note(f"{b.lost} values were left out: the longest stretch without gaps is used. The page on missing values can fill them.", "info")
    if len(b.y) < m.minn:
        raise ModelError(f"{m.name} needs at least {m.minn} periods; there are {len(b.y)}.")
    if m.fam == "fm":                                                          # one process answers all dates at once
        from engine import found
        with found.collect():
            fc.once(m, b.y, b.H, b.data(a), op, a["trans"], a["seas"])
            if a["k"] >= 2:
                fc.backtest(m, b.y, b.H, Data(b.s, b.X, b.given, b.xn, b.t, None, a["seed"], None, None, False, x.freq), op, a["trans"], a["seas"], a["k"], a["step"], a["moving"], True, a["xhow"])
    r = fc.once(m, b.y, b.H, b.data(a, lambda v: cb(.3 * v)), op, a["trans"], a["seas"])
    cb(.3)
    tr = None
    if a["k"] >= 2:
        try:
            tr = fc.backtest(m, b.y, b.H, Data(b.s, b.X, b.given, b.xn, b.t, None, a["seed"], None, None, False, x.freq), op, a["trans"], a["seas"], a["k"], a["step"], a["moving"], m.fam not in ("dl", "hyb") and op.get("tune", "no") == "no", a["xhow"], lambda v: cb(.3 + .45 * v))
        except ModelError as e:
            out.note(f"Test period: {e}", "warning")
    Q, own, src = quantiles(r, tr, a["iv"])
    if Q is None:
        Q, src = simple_q(b, r), "Approximate normal intervals from the errors inside the sample."
    Q = np.maximum.accumulate(Q, 1)
    forecast(out, b, r, Q, src, m.name, a, tr)
    before(out, b, m)
    out.tab("The model")
    if r.fit is not None and np.isfinite(r.fit).sum() > 3:
        i = np.isfinite(r.fit)
        e = b.y[i] - r.fit[i]
        n, k = len(e), r.k or 1
        s2 = e @ e / n
        out.cards({"Model": r.label or m.name, "Parameters": int(k), "Errors used": n, "Std. deviation of the errors": e.std(ddof=1)} | ({"Log likelihood": r.ll} if r.ll is not None else {}) | {"R² of the values": 1 - (e @ e) / max(((b.y[i] - b.y[i].mean()) ** 2).sum(), 1e-300)} | ({"AIC, per period": np.log(s2) + 2 * k / n, "BIC, per period": np.log(s2) + np.log(n) * k / n} if s2 > 0 else {}))
    draw(out, r.parts, b)
    if r.fit is not None and np.isfinite(r.fit).sum() > 3:
        out.fig(lambda: fp.fitted(b.tm, b.y, r.fit, b.name), "Actual and fitted", data=pd.DataFrame({"Time": b.tl, "Actual": b.y, "Fitted": r.fit}))
    if tr is not None:
        out.try_("Test period", testing, out, b, tr, a, m, own == "own")
        if m.fam == "hyb" or m.key == "esrnn":
            from engine import hybrid
            out.try_("The hybrid and its parts", versus, out, b, tr, a, m, hybrid.parts_of(op), x)
    out.try_("Errors", errors, out, b, r, m)
    cb(.8)
    if a["sens"]:
        out.try_("Sensitivity", sensitivity, out, b, m, a, op, r.mean, lambda v: cb(.8 + .2 * v))
    about(out, m, a, op, r)
    cb(1.)
    return b, r, tr, Q


def build(m, icon=None, note=""):
    """Registers the page of a method."""
    ex, tg, pr, ov = spec(m)
    plain = m.fam in ("comp", "vol", "fm") or m.key in ("hygarch", "hyhar", "croston", "ingarch", "growth", "bass", "grey", "sde") or "raw" in m.tags

    def opts(o, x):
        a = data_opts(o, x, ex, m.x, "sys" in m.tags, None, tg, pr)
        pre = "mid"
        if any(q.quick is not None or q.deep is not None for q in m.opts):
            pre = o.seg(st, "pre", "Effort", PRE, "More draws, more trees or longer training. Every option can still be changed.", "mid")
        op = method_opts(o, m, pre, ov if getattr(x, "example", None) == ex else None)
        a |= test_opts(o, a["H"], m.slow, "none" if plain else "auto", "none" if plain or m.can["season"] else "auto", bool(m.x) and "sys" not in m.tags, m.slow < 2 and m.fam != "fm", k={"dl": 8, "hyb": 8, "fm": 24}.get(m.fam, 0))
        return a, op

    def calc(out, x, q, cb):
        work(out, x, m, q[0], q[1], cb)
    return pg.page(m.key, m.name, icon or ICON.get(m.fam, "show_chart"), m.desc, f"{m.desc}. {m.when}", m.ref, "", ex, opts, calc, "Forecast", also=("sales", "macro", "demo_series", "uk_prices_rates", "uk_seatbelts") if m.x < 2 or "sys" in m.tags else ("sales", "macro"))
