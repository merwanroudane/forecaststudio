"""Nowcasting: calendar of the data, bridge equations, MIDAS, learners, dynamic factors, news, mixed-frequency VAR, all methods, disaggregation, revisions, reporting delays.

Developed by Dr Merwan Roudane (merwanroudane920@gmail.com, https://github.com/merwanroudane).
"""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from scipy import stats
from engine import now as N, score as sc
from engine.arima import ndiffs
from engine.base import ModelError
from ui import cp, fp, plots as pl
from ui.colors import CAT
from .page import EX, T, page

TR = {"auto": "Changes for series with a unit root", "asis": "As they are", "dif": "Changes", "pct": "Growth rates, %"}
HOW = {"inv": "One equation for each indicator, weights by precision", "bic": "One for each, weights by BIC", "mean": "One for each, plain mean", "best": "Only the best equation", "one": "All in one equation, small penalty"}
STEP = lambda v, m: "end of the period" if v == 0 else f"{abs(v)} {'before' if v < 0 else 'after'} the end"
Z95 = 1.959964


# ==================================================================== common part
def _data(o, x, ev=True):
    e = EX["nowcast"] if getattr(x, "example", None) == "nowcast" else {}
    vs = list(x.vars)
    c = st.columns([2, 4])
    # the series with the fewest values comes first
    cnt = {v: int(x.df[v].notna().sum()) for v in vs}
    d = e.get("target") if e.get("target") in vs else min(vs, key=cnt.get)
    y = o.sel(c[0], "y", "Target, of lower frequency", vs, index=vs.index(d), help="A column with values only at the end of each quarter (or year), empty in between.")
    r = [v for v in vs if v != y]
    X = o.multi(c[1], "x", "Indicators, of higher frequency", r, [v for v in e.get("x", r[:8]) if v in r] or r[:8])
    if not X:
        st.warning("Choose at least one indicator.")
        st.stop()
    c = st.columns(4)
    a = dict(y=y, X=list(X))
    a["agg"] = o.sel(c[0], "agg", "The target is, of its months", N.AGG, help="How a value of the target follows from the periods inside it. For growth of a quarter on the quarter before with monthly growth rates: Mariano and Murasawa.")
    a["tr"] = o.sel(c[1], "tr", "Indicators enter as", TR)
    a["ar"] = o.int(c[2], "ar", "Own lags of the target", 1, 0, 4)
    a["H"] = o.int(c[3], "H", "Later periods to forecast as well", 1, 0, 8)
    if ev:
        c = st.columns(4)
        a["k"] = o.int(c[0], "k", "Past periods for the check in real time", 16, 6, 80)
        a["yd"] = o.int(c[1], "yd", "Delay of the target", 0, 0, 24, "Rows between the end of a period and its publication. 0: read from the file.")
        a["dl"] = o.text(c[2], "dl", "Delays of the indicators", "", help="In the order of the list, for example 2 1 2 0. Empty: read from the empty cells at the end of the file.")
        a["level"] = o.int(c[3], "level", "Level of the bands, %", 80, 50, 99)
    a["seed"] = 1
    return a


class Now:
    """The data of a page."""

    def __init__(self, x, a):
        d = x.df.set_index("_t")
        t = np.arange(d.index.min(), d.index.max() + 1)
        d = d.reindex(t)
        X = d[a["X"]].to_numpy(float)
        self.tr = {}
        for j, v in enumerate(a["X"]):
            z = X[:, j]
            h = a["tr"]
            if h == "auto":
                q = z[np.isfinite(z)]
                h = "dif" if len(q) > 20 and ndiffs(q)[0] else "asis"
            if h == "pct" and (z[np.isfinite(z)] <= 0).any():
                h = "dif"
            if h != "asis":
                w = np.full(len(z), np.nan)
                w[1:] = np.diff(z) if h == "dif" else 100 * (z[1:] / z[:-1] - 1)
                X[:, j] = w
            self.tr[v] = {"asis": "as it is", "dif": "changes", "pct": "growth, %"}[h]
        dl = None
        if a.get("dl", "").strip():
            try:
                dl = [int(float(v)) for v in a["dl"].replace(",", " ").split()]
            except ValueError:
                raise ModelError("Delays must be whole numbers.") from None
            if len(dl) != len(a["X"]) or min(dl) < 0:
                raise ModelError(f"Give one delay for each of the {len(a['X'])} indicators.")
        self.M = M = N.Mixed(d[a["y"]].to_numpy(float), X, a["X"], dl, a.get("yd", 0))
        self.x, self.a, self.t = x, a, t
        self.tl = lambda i: x.tlab(t[0] + i)
        self.tm = lambda i: x.time(t[0] + np.asarray(i))
        self.q = M.target
        self.X0, self.y0 = M.vintage(M.now, self.q)
        self.y = M.y[M.P]
        self.step = int(np.clip(M.now - self.q, M.steps[0], M.steps[-1]))

    def cal(self, k=8):
        """1 known, 0 not yet published, for the last rows."""
        M = self.M
        r = np.arange(max(0, self.q - k + 1), self.q + 1)
        K = np.array([[float(i < M.T and np.isfinite(M.X[i, j])) for i in r] for j in range(M.n)] + [[(1. if i in M.P else .0) if (i - M.P[-1]) % M.m == 0 else np.nan for i in r]])
        return r, K


def _calendar(out, b, head=True):
    M, a = b.M, b.a
    r, K = b.cal(max(2 * M.m + 2, 7))
    out.fig(lambda: _calfig(K, [b.tl(i) for i in r], M.names + [a["y"]]), "What is known today", f"The last row of the file is {b.tl(M.now)}. The nowcast is for the period that ends in {b.tl(b.q)}.")
    in_ = K[:-1, -M.m:]
    D = pd.DataFrame([{"Series": v, "Enters as": b.tr[v], "First": b.tl(int(np.flatnonzero(np.isfinite(M.X[:, j]))[0])), "Last known": b.tl(int(np.flatnonzero(np.isfinite(M.X[:, j]))[-1])), "Delay": int(M.delay[j]), f"Known in the period of the nowcast, of {M.m}": int(in_[j].sum())} for j, v in enumerate(M.names)] + [{"Series": a["y"] + " (target)", "Enters as": "as it is", "First": b.tl(int(M.P[0])), "Last known": b.tl(int(M.P[-1])), "Delay": M.yd, f"Known in the period of the nowcast, of {M.m}": 0}])
    out.table(D, "Series and delays", "Delay: rows between a period and the publication of its value. The checks in real time hide the values in the same way at every past date.")
    return 100 * in_.mean()


def _calfig(K, xl, yl):
    f = go.Figure(go.Heatmap(z=K, x=xl, y=yl, colorscale=[[0, "#F1E3C8"], [1, pl.scale()[len(pl.scale()) // 3][1]]], zmin=0, zmax=1, xgap=3, ygap=3, showscale=False, hoverongaps=False, text=[["" if not np.isfinite(v) else "known" if v else "not yet" for v in q] for q in K], texttemplate="%{text}", hovertemplate="%{y}, %{x}: %{text}<extra></extra>"))
    f.update_yaxes(autorange="reversed")
    f.update_xaxes(type="category")
    return pl.finish(f, 110 + 34 * len(yl))


def _aggd(b, lead=0):
    """Indicators averaged as the target, for the periods with a value."""
    M = b.M
    w = N.aggw(b.a["agg"], M.m)
    return np.column_stack([N.lags(M.X[:, j], M.P, lead, len(w)) @ w for j in range(M.n)])


def _before(out, b):
    """Checks before a nowcasting model."""
    out.tab("Before the model")
    sh = _calendar(out, b)
    M, y = b.M, b.y
    rows = []
    Z = {d: _aggd(b, d) for d in (0, 1, M.m)}
    for j, v in enumerate(M.names):
        c = {}
        for d, W in Z.items():
            g = np.isfinite(W[:, j])
            c[d] = np.corrcoef(W[g, j], y[g])[0, 1] if g.sum() > 6 and np.std(W[g, j]) > 0 else np.nan
        g = np.isfinite(Z[0][:, j])
        n = g.sum()
        p = 2 * stats.t.sf(abs(c[0]) * np.sqrt((n - 2) / max(1 - c[0] ** 2, 1e-12)), n - 2)
        z = M.X[np.isfinite(M.X[:, j]), j]
        rows.append({"Indicator": v, "Correlation, same period": c[0], "p-value": p, "One row earlier": c[1], "One period earlier": c[M.m], "Differences still needed": int(ndiffs(z)[0]), "First autocorrelation": float(np.corrcoef(z[1:], z[:-1])[0, 1])})
    C = pd.DataFrame(rows).sort_values("Correlation, same period", key=lambda s: -s.abs())
    out.table(C, "Do the indicators move with the target?", "Indicators put together over the period of the target. High correlation one row earlier: the indicator helps before the period ends.")
    u = C.iloc[::-1]
    out.fig(lambda: cp.hbars(list(u["Indicator"]), u["Correlation, same period"].to_numpy(), "Correlation with the target"), "Correlation with the target")
    out.fig(lambda: _panel(b), "Indicators and target, standardised", "Dots: the target.")
    d = int(ndiffs(y)[0])
    if d:
        out.note("The target has a unit root. Nowcast its growth rate, not its level.", "warning")
    return sh


def _panel(b):
    M = b.M
    a, s = N.standard(M.X)
    r = np.arange(max(0, M.T - 20 * M.m), M.T)
    f = go.Figure()
    for j, v in enumerate(M.names):
        f.add_scatter(x=b.tm(r), y=((M.X - a) / s)[r, j], name=v, mode="lines", line=dict(width=1.3, color=CAT[j % len(CAT)]), opacity=.75)
    p = M.P[M.P >= r[0]]
    f.add_scatter(x=b.tm(p), y=(M.y[p] - b.y.mean()) / b.y.std(), name=b.a["y"], mode="markers", marker=dict(size=9, color="#1C2333", line=dict(color="white", width=1)))
    f.update_yaxes(title_text="Standard deviations")
    return pl.finish(f, 420, True)


# ==================================================================== results shared by the methods
def _real(out, b, kinds, main, cb, every=4):
    """Nowcasts of the past with the data of that day. Returns errors by step."""
    M, a = b.M, b.a
    Q, A, R, SD = N.evaluate(M, kinds | {n: (f, dict(ar=a["ar"])) for n, f in N.BASE.items()}, a["k"], cb, every)
    S = M.steps
    lab = [STEP(int(v), M.m) for v in S]
    rm = {n: np.sqrt(np.nanmean((F - A[:, None]) ** 2, 0)) for n, F in R.items()}
    out.tab("Check in real time")
    ok = [n for n in rm if np.isfinite(rm[n]).any()]
    out.fig(lambda: cp.groups(S.astype(float), {n: rm[n] for n in ok[:9]}, "RMSE", "Rows relative to the end of the period", vline=0, vtext="end of the period"), "Error as the data arrive", f"The last {len(Q)} known periods, nowcast at each date only with the values that were published then.")
    ref = "AR of the target"
    t = pd.DataFrame([{"Method": n} | {lab[j]: rm[n][j] for j in range(len(S))} | {"All dates": np.sqrt(np.nanmean((R[n] - A[:, None]) ** 2)), "Against the AR model, %": 100 * (np.sqrt(np.nanmean((R[n] - A[:, None]) ** 2)) / np.sqrt(np.nanmean((R[ref] - A[:, None]) ** 2)) - 1)} for n in ok]).sort_values("All dates")
    out.table(t, "RMSE at each date", "Negative in the last column: better than an autoregression of the target.")
    rows = []
    for n in ([main] if main else ok):
        if n in N.BASE:
            continue
        for j in sorted({0, int(np.flatnonzero(S == 0)[0]), len(S) - 1}):
            g = np.isfinite(R[n][:, j]) & np.isfinite(R[ref][:, j])
            if g.sum() > 5:
                s, p = sc.dm((A[g] - R[ref][g, j]) ** 2, (A[g] - R[n][g, j]) ** 2, 1)
                if np.isfinite(s):
                    rows.append(T(f"{n} against the AR model, {lab[j]}", "Equal accuracy", s, "t", p, "Method better" if s > 0 else "AR model better", "No clear difference"))
    out.tests(rows, "Diebold and Mariano tests with the small-sample correction")
    if main:
        F = R[main]
        j0 = int(np.flatnonzero(S == b.step)[0])
        ch = sorted({0, int(np.flatnonzero(S == 0)[0]), j0})
        out.fig(lambda: cp.groups(b.tm(Q), {"What happened": A} | {f"Nowcast, {lab[j]}": F[:, j] for j in ch}, a["y"], vline=None), "Nowcasts and outcomes")
        d = []
        prev = b.y[-len(Q) - 1:-1]
        for j in range(len(S)):
            e = A - F[:, j]
            g = np.isfinite(e)
            if not g.any():
                continue
            z = Z95 if a["level"] == 95 else stats.norm.ppf(.5 + a["level"] / 200)
            d.append({"Date": lab[j], "Mean error": e[g].mean(), "MAE": np.abs(e[g]).mean(), "RMSE": np.sqrt((e[g] ** 2).mean()), "Right direction, %": 100 * np.mean(np.sign(F[g, j] - prev[g]) == np.sign(A[g] - prev[g])), f"Inside the model's {a['level']}% band, %": 100 * np.mean(np.abs(e[g]) <= z * SD[main][g, j]), "Correlation": np.corrcoef(F[g, j], A[g])[0, 1] if g.sum() > 3 and np.std(F[g, j]) > 0 else np.nan})
        out.table(pd.DataFrame(d), "Quality at each date", "Direction: change from the value of the period before.")
    return Q, A, R, SD, rm


def _band(b, F, sd, A, R):
    """Half width: the larger of the model's sd and the size of past errors at the same date."""
    j = int(np.flatnonzero(b.M.steps == b.step)[0])
    e = A - R[:, j]
    e = e[np.isfinite(e)]
    s = np.sqrt((e ** 2).mean()) if len(e) >= 5 else sd
    d = max(len(e) - 1, 3)
    return s, stats.t.ppf(.5 + b.a["level"] / 200, d) * s * np.sqrt(1 + 1 / max(len(e), 1)), d


def _path(b, fn, o, state=None):
    """Nowcasts of the present period from the first date to today."""
    M = b.M
    S, F, D = [], [], []
    for v in np.arange(-M.m + 1, M.now - b.q + 1):
        X, y = M.vintage(b.q + v, b.q)
        try:
            r = fn(M, X, y, b.q, o, state) if state is not None else fn(M, X, y, b.q, o)
        except (ModelError, np.linalg.LinAlgError, ValueError):
            continue
        S.append(int(v)), F.append(r["f"]), D.append(r["sd"])
    return S, np.array(F), np.array(D)


def _after(out, b, e, A, F):
    """Residuals of the equation, and rationality of the nowcasts in real time."""
    out.tab("After the model")
    e = np.asarray(e, float)
    e = e[np.isfinite(e)]
    n = len(e)
    rows = []
    if n > 12:
        z = e - e.mean()
        h = min(4, n // 5)
        r = np.array([z[k:] @ z[:-k] for k in range(1, h + 1)]) / (z @ z)
        q = n * (n + 2) * (r ** 2 / (n - np.arange(1, h + 1))).sum()
        rows.append(T("No autocorrelation left (Ljung and Box)", f"First {h} autocorrelations are zero", q, f"χ²({h})", stats.chi2.sf(q, h), "Something is left: add own lags", "Clean"))
        j = stats.jarque_bera(z)
        rows.append(T("Normal errors (Jarque and Bera)", "Normal", j[0], "χ²(2)", j[1], "Not normal: large surprises happen", "No sign against it"))
        u = z ** 2 - (z ** 2).mean()
        q = n * (u[1:] @ u[:-1] / max(u @ u, 1e-300)) ** 2
        rows.append(T("Constant variance (ARCH, one lag)", "Constant", q, "χ²(1)", stats.chi2.sf(q, 1), "Changes: calm and stormy times", "No sign against it"))
        m = n // 2
        q = z[m:].var() / max(z[:m].var(), 1e-300)
        rows.append(T("Same variance in both halves", "Equal", q, f"F({n - m - 1}, {m - 1})", 2 * min(stats.f.sf(q, n - m - 1, m - 1), stats.f.cdf(q, n - m - 1, m - 1)), "Differs", "No sign against it"))
    j0 = int(np.flatnonzero(b.M.steps == b.step)[0])
    f, g = F[:, j0], np.isfinite(F[:, j0])
    if g.sum() > 7 and np.std(f[g]) > 0:
        u = A[g] - f[g]
        k = len(u)
        t = u.mean() / (u.std(ddof=1) / np.sqrt(k))
        rows.append(T("No bias in real time", "Mean error is zero", t, f"t({k - 1})", 2 * stats.t.sf(abs(t), k - 1), "Biased", "No bias shown"))
        X = np.column_stack([np.ones(k), f[g]])
        be = np.linalg.lstsq(X, A[g], rcond=None)[0]
        s1, s0 = ((A[g] - X @ be) ** 2).sum(), (u ** 2).sum()
        W = (s0 - s1) / 2 / max(s1 / (k - 2), 1e-300)
        rows.append(T("Rational nowcasts (Mincer and Zarnowitz)", "Outcome = 0 + 1 × nowcast", W, f"F(2, {k - 2})", stats.f.sf(W, 2, k - 2), f"Correct them: {be[0]:.3g} + {be[1]:.3g} × nowcast", "Nothing to correct"))
        r1 = np.corrcoef(u[1:], u[:-1])[0, 1]
        t = r1 * np.sqrt((k - 3) / max(1 - r1 ** 2, 1e-9))
        rows.append(T("Errors in real time do not repeat", "No first autocorrelation", t, f"t({k - 3})", 2 * stats.t.sf(abs(t), k - 3), "Last error helps to forecast the next", "No memory shown"))
    out.tests(rows, "Tests on the errors")
    if n > 12:
        out.fig(lambda: cp.groups(np.arange(1., n + 1), {"Error of the equation": e}, "Error", "Periods of the target"), "Errors of the equation in the sample")
        out.fig(lambda: cp.hist(e, "Error", vline=0), "Distribution of the errors")


def _present(out, b, f, sd, half, Rn, path, later, label):
    """Head of the page: the number, its band and what it means."""
    a, M = b.a, b.M
    last, mean = b.y[-1], b.y.mean()
    s, d = sd
    p0 = stats.t.cdf((0 - f) / s, d)
    out.head().cards({f"Nowcast for {b.tl(b.q)}": f, f"{a['level']}% band": f"{f - half:.3g} to {f + half:.3g}", f"Last value, {b.tl(int(M.P[-1]))}": last, "Mean of the past": mean, "Probability below zero, %": 100 * p0, "Probability below the last value, %": 100 * stats.t.cdf((last - f) / s, d)})
    out.good(f"{label}: {a['y']} for the period ending {b.tl(b.q)} is put at {f:.3g}, " + ("above" if f > last else "below") + f" its last value ({last:.3g}) and " + ("above" if f > mean else "below") + f" its mean ({mean:.3g}).")
    g = M.P[-24:]
    xq = [b.q] + [b.q + M.m * (h + 1) for h in range(len(later))]
    F = np.r_[f, [v[0] for v in later]]
    H = np.r_[half, [v[1] for v in later]]

    def fig():
        L = pl.main()[0]
        fg = go.Figure()
        fg.add_bar(x=b.tm(g), y=M.y[g], name=a["y"], marker_color="#C9D2E3")
        fg.add_scatter(x=b.tm(xq), y=F, mode="markers", name="Nowcast and later periods", marker=dict(size=11, color=L), error_y=dict(array=H, color=L, thickness=2, width=7))
        if Rn is not None:
            j = int(np.flatnonzero(M.steps == b.step)[0])
            fg.add_scatter(x=b.tm(Rn[0]), y=Rn[1][:, j], mode="markers", name="Nowcasts of the past, same date", marker=dict(size=7, symbol="diamond", color=CAT[1]))
        fg.update_yaxes(title_text=a["y"])
        return pl.finish(fg, 440, True)
    out.fig(fig, "Nowcast", f"Bars: published values. The band comes from the errors that this method made in the past at the same date of the calendar.")
    out.table(pd.DataFrame({"Period ending": [b.tl(q) for q in xq], "Value": F, "Low": F - H, "High": F + H}), "Nowcast and forecasts")
    if path and len(path[0]) > 1:
        S, V, D = path
        out.fig(lambda: cp.curve(np.array(S, float), V, V - D * stats.norm.ppf(.5 + a["level"] / 200), V + D * stats.norm.ppf(.5 + a["level"] / 200), "Rows relative to the end of the period", a["y"], markers=True, name="Nowcast"), "How the nowcast came about", "The same method at the earlier dates of this period, with the band of the model.")


def _adds(out, b, fn, o, f, title="What each indicator adds"):
    """Nowcast without each indicator."""
    M = b.M
    if M.n < 2:
        return
    import copy
    rows = []
    for j in range(M.n):
        k = [i for i in range(M.n) if i != j]
        M2 = copy.copy(M)
        M2.X, M2.n, M2.names, M2.delay = M.X[:, k], M.n - 1, [M.names[i] for i in k], M.delay[k]
        try:
            r = fn(M2, b.X0[:, k], b.y0, b.q, o)
            rows.append({"Without": M.names[j], "Nowcast": r["f"], "The indicator moves it by": f - r["f"], "Known until": b.tl(int(np.flatnonzero(np.isfinite(b.X0[:, j]))[-1]))})
        except (ModelError, np.linalg.LinAlgError, ValueError):
            continue
    if rows:
        t = pd.DataFrame(rows).sort_values("The indicator moves it by", key=lambda s: -s.abs())
        out.table(t, title, "The method is estimated again without the indicator.")
        u = t.iloc[::-1]
        out.fig(lambda: cp.hbars(list(u["Without"]), u["The indicator moves it by"].to_numpy(), "Effect on the nowcast", ref=0), title)


def _run(out, b, kind, o, label, own, cb, more=None, state=None, every=4):
    """The whole page of a method. own: function that shows what is special to it."""
    M, a = b.M, b.a
    fn = N.FN[kind]
    _before(out, b)
    r = fn(M, b.X0, b.y0, b.q, o)
    st_ = r.get("model")
    out.tab("The model")
    own(out, b, r, o)
    _adds(out, b, fn, o, r["f"])
    Q, A, R, SD, rm = _real(out, b, {label: (kind, o)} | (more or {}), label, lambda v: cb(.05 + .9 * v), every)
    s, half, d = _band(b, r["f"], r["sd"], A, R[label])
    later = []
    for h in range(1, a["H"] + 1):
        q = b.q + M.m * h
        X, y = M.vintage(M.now, q)
        try:
            v = fn(M, X, y, q, o, st_) if st_ is not None else fn(M, X, y, q, o)
            later.append((v["f"], max(half, stats.norm.ppf(.5 + a["level"] / 200) * v["sd"])))
        except (ModelError, np.linalg.LinAlgError, ValueError):
            break
    e = r.get("e")
    if e is None:
        Fh = st_.now(b.X0, b.y0, M.P)[0]
        e = b.y - Fh
    _after(out, b, e, A, R[label])
    _present(out, b, r["f"], (s, d), half, (Q, R[label]), _path(b, fn, o, st_), later, label)
    j = int(np.flatnonzero(M.steps == b.step)[0])
    g = 100 * (rm[label][j] / rm["AR of the target"][j] - 1)
    (out.good if g < 0 else out.note)(f"At this date of the calendar the method's error was {abs(g):.0f}% {'smaller' if g < 0 else 'larger'} than that of an autoregression, over {len(Q)} past periods.")
    cb(1.)
    return r


# ==================================================================== calendar
def _o0(o, x):
    return _data(o, x)


def _c0(out, x, a, cb):
    b = Now(x, a)
    M = b.M
    sh = _before(out, b)
    out.tab("Value of waiting")
    w = N.aggw(a["agg"], M.m)
    # R2 of a regression of the target on what is known at each step
    rows, cur = [], {}
    for v in M.steps:
        fit = []
        for j in range(M.n):
            x_ = np.array([np.nanmean(q) if np.isfinite(q := M.X[max(0, p - len(w) + 1):min(p, p + v - M.delay[j]) + 1, j]).any() else np.nan for p in M.P])
            g = np.isfinite(x_)
            fit.append(np.corrcoef(x_[g], b.y[g])[0, 1] ** 2 if g.sum() > 10 and np.std(x_[g]) > 0 else 0.)
        known = np.mean([np.clip(v - M.delay[j] + len(w), 0, len(w)) / len(w) for j in range(M.n)])
        rows.append({"Date": STEP(int(v), M.m), "Known part of the period, %": 100 * known} | {f"R², {n}": f for n, f in zip(M.names, fit)})
        cur[int(v)] = fit
        cb(.5)
    t = pd.DataFrame(rows)
    out.table(t, "What the known months tell at each date", "R² of the target on the mean of the months that are published at the date. 0: nothing published yet.")
    Z = np.array([cur[int(v)] for v in M.steps]).T
    out.fig(lambda: pl.heat(Z, [STEP(int(v), M.m) for v in M.steps], M.names, "R²", zmin=0, zmax=1, xtitle="Date of the nowcast"), "Information by indicator and date")
    out.fig(lambda: cp.curve(M.steps.astype(float), t["Known part of the period, %"].to_numpy(), None, None, "Rows relative to the end of the period", "%", markers=True, vline=0, name="Known"), "Known part of the period")
    fac = N.nfac(M.X[np.isfinite(M.X).any(1)])
    out.tab("Common movement")
    out.table(fac, "Number of common factors", "Criteria of Bai and Ng (2002): the smallest value. Few series: the criteria tend to choose many.")
    out.fig(lambda: cp.hbars([f"{k} factors" for k in fac["Factors"]][1:][::-1], fac["Share of the variance, %"].to_numpy()[1:][::-1], "%", fmt=".1f"), "Variance that the factors explain")
    g = np.isfinite(M.X).all(1)
    if g.sum() > 10 and M.n > 1:
        C = np.corrcoef(M.X[g].T)
        out.fig(lambda: pl.heat(C, M.names, M.names, "Correlation", zmin=-1, zmax=1), "Correlation between the indicators")
    k = int(fac["ICp2"].idxmin())
    out.head().cards({"Target": a["y"], "Rows in a period": M.m, "Known values": len(M.P), "Nowcast for": b.tl(b.q), "Known part of the period, %": f"{sh:.0f}", "Factors (ICp2)": k})
    out.good("The data are ready for all nowcasting methods." if (N.standard(M.X)[1] > 0).all() else "An indicator does not vary.")
    out.links(["nowrace", "bridge", "midasf", "dfm", "mfvar", "nowml"], "Methods")


page("nowcal", "Calendar and checks of the data", "calendar_month", "Ragged edge, delays, link with the target, value of waiting, factors", "Shows which values are known today, how late each series comes, how much each indicator tells at every date, and how many common factors there are.", "Giannone, Reichlin and Small (2008); Bańbura, Giannone, Modugno and Reichlin (2013); Bai and Ng (2002)", "nowcasting (R), nowcast_lstm, statsmodels", "nowcast", _o0, _c0, "Check the data")


# ==================================================================== bridge
def _o1(o, x):
    a = _data(o, x)
    c = st.columns(3)
    a["how"] = o.sel(c[0], "how", "Equations", HOW)
    a["fill"] = o.sel(c[1], "fill", "Missing months of the indicators", {6: "Forecast by an autoregression, order by BIC", 0: "Mean of the indicator", 1: "AR(1)", -1: "Last value"})
    a["lam"] = o.num(c[2], "lam", "Penalty when all are in one equation", 1., 0., 1000., "On standardised indicators.", .5)
    return a


def _single(out, r):
    if r.get("single") is not None:
        t = r["single"].sort_values("Weight, %", ascending=False)
        out.table(t, "Equations of the indicators", "The nowcast is the weighted mean.")
        u = t.iloc[::-1]
        out.fig(lambda: cp.forest(list(u["Indicator"]), u["Nowcast of its equation"].to_numpy(), (u["Nowcast of its equation"] - u["Standard error"]).to_numpy(), (u["Nowcast of its equation"] + u["Standard error"]).to_numpy(), "Nowcast, ± one standard error", ref=r["f"]), "Nowcast of each equation", "Vertical line: the joint nowcast.")
    if r.get("b") is not None:
        out.table(r["b"], "Coefficients")


def _own1(out, b, r, o):
    M = b.M
    _single(out, r)
    out.fig(lambda: cp.groups(b.tm(M.P[M.P < b.q][-len(r["fit"]):]), {"What happened": b.y[-len(r["fit"]):], "Equation": r["fit"]}, b.a["y"], markers=False), "Fit in the sample")
    rows = []
    D = {}
    for j, v in enumerate(M.names):
        k = int(np.flatnonzero(np.isfinite(b.X0[:, j]))[-1])
        f = N.arfill(b.X0[:, j], b.q + 1, o["fill"]) if o["fill"] >= 0 else N._hold(b.X0[:, j], b.q + 1)
        for i in range(k + 1, b.q + 1):
            rows.append({"Indicator": v, "Row": b.tl(i), "Forecast": f[i], "Last known value": b.X0[k, j]})
        D[v] = f[-12:]
    if rows:
        out.table(pd.DataFrame(rows), "Months that had to be forecast")
        out.fig(lambda: cp.small([(v, {v: (np.arange(len(q), dtype=float) - len(q) + 1, q)}, None) for v, q in list(D.items())[:9]], "Rows before the end of the period", "", nc=3, legend=False, zero=False), "Indicators to the end of the period", "The last points are forecasts where the table above says so.")


def _c1(out, x, a, cb):
    b = Now(x, a)
    o = {k: a[k] for k in ("ar", "agg", "how", "fill", "lam")}
    more = {f"Bridge: {HOW[h][0].lower() + HOW[h][1:]}": ("bridge", o | {"how": h}) for h in HOW if h != a["how"]}
    _run(out, b, "bridge", o, "Bridge equations", _own1, cb, more)


page("bridge", "Bridge equations", "linear_scale", "Indicators to the end of the quarter, then a regression", "Forecasts the missing months of each indicator, puts the months together and regresses the target on them.", "Baffigi, Golinelli and Parigi (2004); Foroni and Marcellino (2014)", "nowcasting (R), bridgr", "nowcast", _o1, _c1, "Compute the nowcast")


# ==================================================================== MIDAS
def _o2(o, x):
    a = _data(o, x)
    c = st.columns(4)
    a["kind"] = o.sel(c[0], "kind", "Weights of the lags", N.KIND)
    a["K"] = o.int(c[1], "K", "Lags of the indicators", 6, 1, 60)
    a["how"] = o.sel(c[2], "how", "Several indicators", {k: v for k, v in HOW.items() if k != "one"} | {"sgl": "All together: sparse-group LASSO", "ridge": "All together: ridge"})
    a["alpha"] = o.num(c[3], "alpha", "Share of the LASSO inside groups", .5, 0., 1., "0: only whole indicators are dropped. 1: plain LASSO.", .1)
    return a


def _wfig(b, r):
    K = max(len(w) for _, w in r["w"].values())
    f = go.Figure()
    for i, (n, (d, w)) in enumerate(r["w"].items()):
        f.add_scatter(x=np.arange(len(w)), y=w, name=n, mode="lines+markers", line=dict(color=CAT[i % len(CAT)], width=2))
    f.add_hline(y=0, line=dict(color="#9AA3B2", width=1))
    f.update_xaxes(title_text="Rows before the last known value")
    f.update_yaxes(title_text="Weight times slope")
    return pl.finish(f, 400, True)


def _own2(out, b, r, o):
    M = b.M
    _single(out, r)
    if r.get("w"):
        out.fig(lambda: _wfig(b, r), "Weights of the lags", "Lag 0 is the last value that is known today, so each indicator starts at its own date.")
    if r.get("cv"):
        out.fig(lambda: cp.curve(np.log10(r["cv"][0]), r["cv"][1], None, None, "log₁₀ of the penalty", "RMSE", markers=True, name="Validation"), "Choice of the penalty", "Blocks in time: always learned from the past.")
    ft = r["fit"]
    out.fig(lambda: cp.groups(b.tm(M.P[-len(ft):]), {"What happened": b.y[-len(ft):], "Equation": ft}, b.a["y"], markers=False), "Fit in the sample")
    if o["how"] not in ("sgl", "ridge"):
        rows = []
        for k, nm in N.KIND.items():
            try:
                q = N.midas(M, b.X0, b.y0, b.q, o | {"kind": k})
                rows.append({"Weights": nm, "Nowcast": q["f"], "Standard error": q["sd"]})
            except (ModelError, np.linalg.LinAlgError):
                pass
        out.table(pd.DataFrame(rows), "Other shapes of the weights", "If the nowcast changes much, the shape matters.")
        v = [N.midas(M, b.X0, b.y0, b.q, o | {"K": k}) for k in range(1, max(o["K"], M.m * 4) + 1) if len(b.y) > 2 * k]
        out.fig(lambda: cp.curve(np.arange(1., len(v) + 1), np.array([q["f"] for q in v]), np.array([q["f"] - q["sd"] for q in v]), np.array([q["f"] + q["sd"] for q in v]), "Lags of the indicators", "Nowcast", vline=o["K"], name="Nowcast ± one standard error"), "Nowcast by number of lags")


def _c2(out, x, a, cb):
    b = Now(x, a)
    o = {k: a[k] for k in ("ar", "agg", "how", "kind", "K", "alpha")}
    more = {f"MIDAS: {N.KIND[k].lower()}": ("midas", o | {"kind": k, "how": "inv"}) for k in ("beta", "expal", "almon", "free") if k != a["kind"] or a["how"] in ("sgl", "ridge")}
    more |= {"MIDAS: sparse-group LASSO": ("midas", o | {"how": "sgl", "kind": "legendre"})} if a["how"] != "sgl" else {}
    _run(out, b, "midas", o, "MIDAS", _own2, cb, more)


page("midasf", "MIDAS nowcasts", "stacked_bar_chart", "Beta, Almon, Legendre, steps, unrestricted; AR; sparse-group LASSO", "Regresses the target directly on the last known months of the indicators, with few parameters for many lags.", "Ghysels, Santa-Clara and Valkanov (2004); Ghysels, Sinko and Valkanov (2007); Foroni, Marcellino and Schumacher (2015); Babii, Ghysels and Striaukas (2022)", "midasr, midasml (R); MIDAS Matlab Toolbox", "nowcast", _o2, _c2, "Compute the nowcast")


# ==================================================================== learners
def _o3(o, x):
    a = _data(o, x)
    c = st.columns(4)
    a["learner"] = o.sel(c[0], "learner", "Learner", N.LRN)
    a["feat"] = o.sel(c[1], "feat", "What it sees of each indicator", {"block": "Last value and means of periods", "all": "All lags"})
    a["K"] = o.int(c[2], "K", "Lags of the indicators", 6, 1, 60)
    a["all"] = o.tog(c[3], "all", "Compare all learners in real time", False)
    c = st.columns(4)
    a["comp"] = o.int(c[0], "comp", "Components (principal, partial, three-pass)", 2, 1, 10)
    a["trees"] = o.int(c[1], "trees", "Trees", 100, 20, 1000, step=20)
    return a


def _own3(out, b, r, o):
    D, y, p = r["D"], r["y"], r["pred"]
    g = np.isfinite(D[:-1]).all(1)
    Z, v = D[:-1][g], y[g]
    rg = np.random.default_rng(1)
    b0 = ((v - p(Z)) ** 2).mean()
    imp, pull = [], []
    m = Z.mean(0)
    for j in range(D.shape[1]):
        w = 0.
        for _ in range(8):
            Q = Z.copy()
            Q[:, j] = Q[rg.permutation(len(Q)), j]
            w += ((v - p(Q)) ** 2).mean() / 8
        imp.append(w - b0)
        q = D[[-1]].copy()
        q[0, j] = m[j]
        pull.append(r["f"] - p(q)[0])
    t = pd.DataFrame({"Input": r["N"], "Value today": D[-1], "Mean of the past": m, "Importance (rise of the squared error)": imp, "Pull on this nowcast": pull}).sort_values("Importance (rise of the squared error)", ascending=False)
    out.table(t, "Inputs", "Pull: the nowcast minus the nowcast with this input at its mean.")
    u = t.head(15).iloc[::-1]
    out.fig(lambda: cp.hbars(list(u["Input"]), u["Importance (rise of the squared error)"].to_numpy(), "Rise of the squared error when shuffled"), "Importance of the inputs")
    u2 = t.reindex(t["Pull on this nowcast"].abs().sort_values(ascending=False).index).head(15).iloc[::-1]
    out.fig(lambda: cp.hbars(list(u2["Input"]), u2["Pull on this nowcast"].to_numpy(), "Effect on the nowcast", ref=0), "What pulls this nowcast")
    k = [r["N"].index(q) for q in t["Input"].head(4)]
    H = []
    for j in k:
        g_ = np.linspace(*np.quantile(Z[:, j], [.02, .98]), 30)
        c = []
        for a_ in g_:
            Q = Z.copy()
            Q[:, j] = a_
            c.append(p(Q).mean())
        H.append((r["N"][j], {"Effect": (g_, np.array(c))}, None))
    out.fig(lambda: cp.small(H, "Value of the input", b.a["y"], nc=2, legend=False, zero=False), "Effect of the main inputs", "Mean prediction when the input takes each value.")
    e = np.asarray(r["e"], float)
    out.table(pd.DataFrame({"Item": ["Rows used to learn", "Inputs", "R² in the sample"], "Value": [len(v), D.shape[1], 1 - np.nanvar(e) / v.var()]}), "Learning", "With few rows a high R² in the sample means little. Look at the check in real time.")


def _c3(out, x, a, cb):
    b = Now(x, a)
    o = {k: a[k] for k in ("ar", "agg", "learner", "feat", "K", "comp", "trees")}
    L = [k for k in N.LRN if k != a["learner"]] if a["all"] else [k for k in ("ridge", "pcr", "svr") if k != a["learner"]]
    _run(out, b, "learn", o, N.LRN[a["learner"]], _own3, cb, {N.LRN[k]: ("learn", o | {"learner": k, "trees": min(a["trees"], 60)}) for k in L})


page("nowml", "Machine learning nowcasts", "account_tree", "13 learners on the last known months: penalties, components, trees, networks", "Lines up the last known values of every indicator and lets a learner find the link with the target.", "Richardson, van Florenstein Mulder and Vehbi (2021); Kelly and Pruitt (2015); Soybilgen and Yazgan (2021)", "scikit-learn", "nowcast", _o3, _c3, "Compute the nowcast")


# ==================================================================== factor model
def _fopts(o, a):
    c = st.columns(4)
    a["r"] = o.int(c[0], "r", "Common factors", 1, 1, 6)
    a["p"] = o.int(c[1], "p", "Lags of the factors", 2, 1, 12)
    a["idio"] = o.sel(c[2], "idio", "Own part of each indicator", {"iid": "Without memory", "ar": "AR(1)"})
    a["it"] = o.int(c[3], "it", "Largest number of EM rounds", 60, 5, 500)
    return a


def _o4(o, x):
    return _fopts(o, _data(o, x))


def _own4(out, b, r, o):
    M, f = b.M, r["model"]
    F, V = r["F"], r["VF"]
    lam, ly, A, Qv, R, al = f.par
    s = np.sign(ly @ np.eye(len(ly))[0]) or 1.
    R_ = np.arange(len(F))
    for k in range(min(F.shape[1], 3)):
        sg = np.sign(ly[k]) or 1.
        sd = np.sqrt(np.maximum(V[:, k, k], 0))
        out.fig(lambda k=k, sg=sg, sd=sd: cp.curve(b.tm(R_), sg * F[:, k], sg * F[:, k] - Z95 * sd, sg * F[:, k] + Z95 * sd, "", "Standard units", zero=True, name=f"Factor {k + 1}"), f"Common factor {k + 1}", "With a 95% band. It widens at the end, where values are missing. Sign: up means a higher target.")
    N_ = M.names + [b.a["y"]]
    L = np.vstack([lam, ly])
    Y = f.std(b.X0, b.y0)
    com = 1 - np.r_[[np.nanvar(Y[:, j] - F @ lam[j]) / np.nanvar(Y[:, j]) for j in range(M.n)], np.nan]
    fit = f.now(b.X0, b.y0, M.P)[0]
    com[-1] = 1 - np.var(b.y - fit) / b.y.var()
    t = pd.DataFrame({"Series": N_} | {f"Loading, factor {k + 1}": L[:, k] for k in range(L.shape[1])} | {"Common part, %": 100 * com, "Memory of its own part": np.r_[al if o["idio"] == "ar" else np.zeros(M.n), 0]})
    out.table(t, "Loadings", "In standard deviations. Common part: share of the variance that the factors explain.")
    out.fig(lambda: pl.heat(L, [f"Factor {k + 1}" for k in range(L.shape[1])], N_, "Loading", mid=0), "Loadings")
    k = len(A)
    C = np.zeros((k * o["p"], k * o["p"]))
    C[:k] = A
    C[k:, :-k] = np.eye(k * (o["p"] - 1))
    ev = np.abs(np.linalg.eigvals(C)).max()
    out.table(pd.DataFrame({"Item": ["Largest root of the factors (below 1: stable)", "Log-likelihood", "EM rounds", "Rows"], "Value": [ev, f.ll, float(len(f.trace)), float(len(F))]}), "Estimation")
    out.fig(lambda: cp.curve(np.arange(1., len(f.trace) + 1), np.array(f.trace), None, None, "Round", "Log-likelihood", markers=True, name="Log-likelihood"), "Course of the EM algorithm", "It must rise in every round.")
    rows = []
    for rr in range(1, min(4, M.n) + 1):
        for p in (1, 2, 3):
            try:
                q = N.Dfm(b.X0, b.y0, N.aggw(b.a["agg"], M.m), rr, p, o["idio"], 30)
                m = q.now(b.X0, b.y0, [b.q])
                np_ = rr * (M.n + 1) + rr * rr * p + rr * (rr + 1) / 2 + M.n + 1
                rows.append({"Factors": rr, "Lags": p, "Nowcast": m[0][0], "Standard error": m[1][0], "Log-likelihood": q.ll, "BIC": -2 * q.ll + np_ * np.log(len(F))})
            except (np.linalg.LinAlgError, ValueError):
                continue
    t = pd.DataFrame(rows).sort_values("BIC")
    out.table(t, "Other numbers of factors and lags", "Smallest BIC first. Thirty EM rounds each.")
    X = r["fx"]
    out.table(pd.DataFrame([{"Indicator": v, "Row": b.tl(i), "Expected": X[i, j]} for j, v in enumerate(M.names) for i in range(int(np.flatnonzero(np.isfinite(b.X0[:, j]))[-1]) + 1, b.q + 1)]), "Expected values of the missing months")


def _c4(out, x, a, cb):
    b = Now(x, a)
    if a["r"] >= b.M.n + 1:
        raise ModelError("Use fewer factors than series.")
    o = {k: a[k] for k in ("ar", "agg", "r", "p", "idio", "it")}
    more = {f"Factor model with {k} factor{'s' * (k > 1)}": ("dfm", o | {"r": k, "it": 30}) for k in (1, 2) if k != a["r"] and k < b.M.n}
    _run(out, b, "dfm", o, "Dynamic factor model", _own4, cb, more)
    out.links(["news"], "What changed the nowcast since the last release")


page("dfm", "Dynamic factor model", "blur_linear", "Factors from monthly and quarterly series, EM algorithm, missing values", "A few common factors drive all series. The Kalman filter uses whatever is published and gives the nowcast, its band and the missing months.", "Giannone, Reichlin and Small (2008); Doz, Giannone and Reichlin (2012); Bańbura and Modugno (2014); Mariano and Murasawa (2003)", "statsmodels DynamicFactorMQ, nowcastDFM, dfms, nowcasting (R)", "nowcast", _o4, _c4, "Compute the nowcast")


# ==================================================================== news
def _o5(o, x):
    a = _fopts(o, _data(o, x, False))
    c = st.columns(2)
    a["back"] = o.int(c[0], "back", "Compare today with … rows ago", 1, 1, 24)
    a["seq"] = o.int(c[1], "seq", "Dates in the history of the nowcast", 6, 2, 24)
    a["level"] = 80
    return a


def _c5(out, x, a, cb):
    b = Now(x, a)
    M = b.M
    o = {k: a[k] for k in ("ar", "agg", "r", "p", "idio", "it")}
    _before(out, b)
    X0, y0 = M.vintage(M.now - a["back"], b.q)
    f = N.dfm(M, X0, y0, b.q, o)["model"]
    cb(.2)
    old, rev, end, D = N.news(f, X0, y0, b.X0, b.y0, b.q, M.names)
    nm = M.names + [a["y"]]
    out.tab("News")
    if not len(D):
        raise ModelError("Nothing was published between the two dates. Go further back.")
    D.insert(0, "Series", [nm[j] for j in D["col"]])
    D.insert(1, "Row", [b.tl(i) for i in D["row"]])
    D["Surprise, std. deviations"] = D["Surprise"] / np.r_[f.sx, f.sy][D["col"].to_numpy()]
    D = D.drop(columns=["row", "col"])
    d = D.reindex(D["Effect"].abs().sort_values(ascending=False).index)
    out.table(d, "Releases and their effect", "Surprise = released minus expected. Effect = weight × surprise. The effects add up to the change of the nowcast.")
    g = D.groupby("Series", sort=False)["Effect"].sum()
    g = g.reindex(g.abs().sort_values(ascending=False).index)
    lab = ["Nowcast before"] + list(g.index) + ["Nowcast today"]

    def wf():
        q = go.Figure(go.Waterfall(x=lab, y=[old] + list(g) + [0], measure=["absolute"] + ["relative"] * len(g) + ["total"], increasing=dict(marker_color=CAT[2]), decreasing=dict(marker_color=CAT[1]), totals=dict(marker_color=pl.main()[0]), text=[f"{old:.3g}"] + [f"{v:+.3f}" for v in g] + [f"{end:.3g}"], textposition="outside", connector=dict(line=dict(color="#B8C0CC"))))
        lo, hi = min(old, end, *(old + np.cumsum(g))), max(old, end, *(old + np.cumsum(g)))
        w = max(hi - lo, 1e-9)
        q.update_yaxes(range=[lo - .6 * w, hi + .6 * w], title_text=a["y"])
        return pl.finish(q, 430)
    out.fig(wf, "From the old to the new nowcast")
    out.fig(lambda: cp.scatter(D["Surprise, std. deviations"].to_numpy(), D["Weight"].to_numpy() * np.r_[f.sx, f.sy][[nm.index(s) for s in D["Series"]]], "Surprise, standard deviations", "Weight on a surprise of one standard deviation", fit=False, names=[f"{s}, {r_}" for s, r_ in zip(D["Series"], D["Row"])], zero=True), "Large surprise or large weight?")
    cb(.4)
    out.tab("History of this nowcast")
    H, prev = [], None
    G = []
    dates = [t for t in range(M.now - a["seq"], M.now + 1) if t > M.P[0] + 10 * M.m]
    for i, t in enumerate(dates):
        X1, y1 = M.vintage(t, b.q)
        if prev is not None:
            o_, r_, e_, d_ = N.news(f, prev[0], prev[1], X1, y1, b.q, M.names)
            G.append({"Date": b.tl(t)} | {v: float(d_.loc[d_["col"] == j, "Effect"].sum()) for j, v in enumerate(nm)})
            H.append((t, e_))
        else:
            H.append((t, f.now(X1, y1, [b.q])[0][0]))
        prev = X1, y1
        cb(.4 + .55 * (i + 1) / len(dates))
    sd = [f.now(*M.vintage(t, b.q), [b.q])[1][0] for t, _ in H]
    hv = np.array([v for _, v in H])
    G = pd.DataFrame(G)

    def hist():
        q = go.Figure()
        for j, v in enumerate(nm):
            if v in G and np.abs(G[v]).sum() > 0:
                q.add_bar(x=G["Date"], y=G[v], name=v, marker_color=CAT[j % len(CAT)])
        q.add_scatter(x=[b.tl(t) for t, _ in H], y=hv - hv[0], name="Nowcast, change since the first date", mode="lines+markers", line=dict(color="#1C2333", width=2.4))
        q.update_layout(barmode="relative")
        q.update_xaxes(type="category")
        q.update_yaxes(title_text="Effect on the nowcast")
        return pl.finish(q, 430, True)
    out.fig(hist, "What moved the nowcast, date by date", "One set of parameters for all dates, so that only the data change.")
    out.table(pd.DataFrame({"Date": [b.tl(t) for t, _ in H], "Nowcast": hv, "Standard error": sd}), "Nowcast at each date")
    out.table(G, "Effects by date")
    tot = pd.Series({v: np.abs(G[v]).sum() for v in nm if v in G}).sort_values()
    out.fig(lambda: cp.hbars(list(tot.index), tot.to_numpy(), "Sum of the absolute effects"), "Which series move the nowcast most")
    # check: does the size of news agree with the model?
    out.tab("After the model")
    fx = f.now(b.X0, b.y0, np.arange(len(b.X0)))
    E, rows = [], []
    for t in range(max(M.P[0] + 12 * M.m, M.T - 60), M.now + 1):
        pass
    z = D["Surprise, std. deviations"].to_numpy()
    e = b.y - f.now(b.X0, b.y0, M.P)[0]
    n = len(e)
    r1 = np.corrcoef(e[1:], e[:-1])[0, 1]
    rows = [T("Errors of the target do not repeat", "No first autocorrelation", r1 * np.sqrt(n), "N(0, 1)", 2 * stats.norm.sf(abs(r1) * np.sqrt(n)), "Memory left: more lags of the factor", "Clean"), T("Normal errors (Jarque and Bera)", "Normal", stats.jarque_bera(e)[0], "χ²(2)", stats.jarque_bera(e)[1], "Not normal", "No sign against it")]
    out.tests(rows, "Tests on the errors of the target")
    out.fig(lambda: cp.groups(b.tm(M.P), {"What happened": b.y, "Factor model": b.y - e}, a["y"], markers=False), "Fit in the sample")
    big = d.iloc[0]
    out.head().cards({f"Nowcast {a['back']} row{'s' * (a['back'] > 1)} ago": old, "Nowcast today": end, "Change": end - old, "New values": len(D), "Corrected old values": rev - old})
    out.good(f"The nowcast for {b.tl(b.q)} moved from {old:.3g} to {end:.3g}. The largest effect came from {big['Series']} ({big['Row']}): {big['Released']:.3g} instead of the expected {big['Expected']:.3g}, effect {big['Effect']:+.3g}.")


page("news", "News: why did the nowcast change?", "newspaper", "Splits every revision of the nowcast into the surprises of the releases", "Compares today's nowcast with an earlier one and shows which new values moved it, and by how much.", "Bańbura and Modugno (2014); Bańbura, Giannone, Modugno and Reichlin (2013); Bok, Caratelli, Giannone, Sbordone and Tambalotti (2018)", "statsmodels (news), nowcastDFM, New York Fed Staff Nowcast", "nowcast", _o5, _c5, "Explain the change")


# ==================================================================== mixed-frequency VAR
def _o6(o, x):
    a = _data(o, x)
    c = st.columns(4)
    a["p"] = o.int(c[0], "p", "Lags", 3, 1, 12)
    a["tight"] = o.num(c[1], "tight", "Overall tightness of the prior", .2, .01, 10., "Minnesota prior. Small: coefficients close to zero.", .05)
    a["draws"] = o.int(c[2], "draws", "Draws for the band", 400, 0, 10000, "0: only the mode of the posterior.", step=100)
    a["it"] = o.int(c[3], "it", "Largest number of EM rounds", 25, 5, 300)
    return a


def _c6(out, x, a, cb):
    b = Now(x, a)
    M = b.M
    if (M.n + 1) * max(a["p"], M.m if a["agg"] != "mm" else 2 * M.m - 1) > 90:
        raise ModelError("The system is too large. Use fewer indicators or lags.")
    o = {k: a[k] for k in ("ar", "agg", "p", "tight", "it")}

    def own(out, b, r, o):
        f = r["model"]
        nm = M.names + [a["y"] + " (latent)"]
        if a["draws"]:
            g = N.MfVar(b.X0, b.y0, N.aggw(a["agg"], M.m), a["p"], a["tight"], it=a["it"], draws=a["draws"], burn=max(50, a["draws"] // 4), seed=a["seed"], cb=lambda v: cb(.05 * v))
        else:
            g = f
        q = [b.q + M.m * h for h in range(a["H"] + 1)]
        X, y = M.vintage(M.now, q[-1])
        v, s, G, path, sd, fx = g.now(X, y, q, np.random.default_rng(1))
        r["later"] = (q, v, s, G)
        R = np.arange(len(path))
        k = slice(max(0, len(R) - 20 * M.m), None)
        w = N.aggw(a["agg"], M.m)

        def fig():
            c = cp.curve(b.tm(R[k]), path[k], (path - Z95 * sd)[k], (path + Z95 * sd)[k], "", a["y"], name="Latent, every row")
            p = M.P[M.P >= R[k][0]]
            c.add_scatter(x=b.tm(p), y=M.y[p], mode="markers", name="Published", marker=dict(size=8, color=CAT[1]))
            return c
        out.fig(fig, "The target in every month", "The path that fits the published values and the indicators. Dots: published values, which refer to the whole period.")
        if G is not None:
            out.fig(lambda: cp.dens({f"Period ending {b.tl(q[i])}": G[i] for i in range(min(len(q), 4))}, a["y"], vline=b.y[-1]), "Distribution of the nowcast", "Parameters and shocks are both uncertain. Vertical line: the last published value.")
            out.table(pd.DataFrame([{"Period ending": b.tl(t), "Mean": d.mean(), "Std. deviation": d.std(), "5%": np.quantile(d, .05), "25%": np.quantile(d, .25), "Median": np.median(d), "75%": np.quantile(d, .75), "95%": np.quantile(d, .95), "Below zero, %": 100 * (d < 0).mean()} for t, d in zip(q, G)]), "Distribution in numbers")
        n = f.n
        B = np.array([[g.B[1 + n * np.arange(f.p) + j, i].sum() for j in range(n)] for i in range(n)])
        out.fig(lambda: pl.heat(B, nm, nm, "Sum over the lags", mid=0, xtitle="Lagged variable"), "Coefficients of the VAR", "Standardised series; each row is an equation.")
        C, H, T_, Q = g.system()
        ev = np.abs(np.linalg.eigvals(T_[:-1, :-1])).max()
        S = g.S / np.sqrt(np.outer(np.diag(g.S), np.diag(g.S)))
        out.fig(lambda: pl.heat(S, nm, nm, "Correlation", zmin=-1, zmax=1), "Correlation of the shocks")
        L_ = np.linalg.cholesky(g.S)
        h = np.arange(0, 13)
        J, A = [], np.eye(len(T_))
        for _ in h:
            J.append((A[:n, :n] @ L_)[-1])
            A = T_ @ A
        J = np.array(J) * f.sy
        out.fig(lambda: cp.small([(nm[j], {"Response": (h.astype(float), J[:, j])}, None) for j in range(n)], "Rows after the shock", "", nc=3, legend=False), "Response of the target to a shock of one standard deviation", "Shocks ordered as in the list of indicators.")
        out.table(pd.DataFrame({"Item": ["Largest root (below 1: stable)", "EM rounds", "Draws"], "Value": [ev, float(len(f.trace)), float(len(g.draws))]}), "Estimation")
        rows = []
        for t_ in (.05, .1, .2, .5, 1., 3.):
            z = N.MfVar(b.X0, b.y0, w, a["p"], t_, it=15).now(b.X0, b.y0, [b.q])
            rows.append({"Tightness": t_, "Nowcast": z[0][0], "Standard error": z[1][0]})
        out.table(pd.DataFrame(rows), "Other priors", "If the nowcast moves much, the data say little and the prior much.")
    _run(out, b, "mfvar", o, "Mixed-frequency VAR", own, cb, {"Dynamic factor model": ("dfm", dict(ar=1, agg=a["agg"], r=1, p=2, idio="iid", it=30))}, every=6)


page("mfvar", "Mixed-frequency Bayesian VAR", "grid_view", "Latent monthly target, Minnesota prior, Gibbs sampling, whole distribution", "All series follow one monthly VAR; the monthly values of the target are latent and estimated together with it.", "Schorfheide and Song (2015); Mariano and Murasawa (2010); Durbin and Koopman (2002)", "mfbvar (R)", "nowcast", _o6, _c6, "Compute the nowcast")


# ==================================================================== all methods
RACE = {"Bridge equations": ("bridge", dict(how="inv", fill=6, lam=1.)), "Bridge, one equation": ("bridge", dict(how="one", fill=6, lam=5.)), "MIDAS, beta": ("midas", dict(how="inv", kind="beta", K=6, alpha=.5)), "MIDAS, Almon": ("midas", dict(how="inv", kind="almon", K=6, alpha=.5)), "Unrestricted MIDAS": ("midas", dict(how="inv", kind="free", K=4, alpha=.5)), "Sparse-group LASSO MIDAS": ("midas", dict(how="sgl", kind="legendre", K=6, alpha=.5)),
        "Ridge regression": ("learn", dict(learner="ridge")), "Principal components": ("learn", dict(learner="pcr")), "Three-pass filter": ("learn", dict(learner="tprf")), "Support vector regression": ("learn", dict(learner="svr")), "Random forest": ("learn", dict(learner="rf")), "Dynamic factor model": ("dfm", dict(r=1, p=2, idio="iid", it=40)), "Factor model, AR(1) own parts": ("dfm", dict(r=1, p=2, idio="ar", it=40)), "Mixed-frequency VAR": ("mfvar", dict(p=3, tight=.2, it=20))}


def _o7(o, x):
    a = _data(o, x)
    c = st.columns([4, 1])
    a["set"] = o.multi(c[0], "set", "Methods", list(RACE), [k for k in RACE if k != "Random forest"])
    a["w"] = o.int(c[1], "w", "Best methods in the combination", 4, 2, 14)
    if len(a["set"]) < 2:
        st.warning("Choose at least two methods.")
        st.stop()
    return a


def _c7(out, x, a, cb):
    b = Now(x, a)
    M = b.M
    _before(out, b)
    dflt = dict(ar=a["ar"], agg=a["agg"], feat="block", K=6, comp=2, trees=60)
    K = {n: (RACE[n][0], dflt | RACE[n][1]) for n in a["set"]}
    if (M.n + 1) * 5 > 90:
        K.pop("Mixed-frequency VAR", None)
    F, S, bad, P = {}, {}, [], {}
    for n, (k, o) in list(K.items()):
        try:
            r = N.FN[k](M, b.X0, b.y0, b.q, o)
            F[n], S[n] = r["f"], r["sd"]
            P[n] = _path(b, N.FN[k], o, r.get("model"))
        except (ModelError, np.linalg.LinAlgError, ValueError):
            bad.append(n)
            K.pop(n)
    if len(F) < 2:
        raise ModelError("Fewer than two methods can be estimated with these data.")
    cb(.1)
    Q, A, R, SD, rm = _real(out, b, K, None, lambda v: cb(.1 + .85 * v))
    j0 = int(np.flatnonzero(M.steps == b.step)[0])
    names = list(F)
    # combinations in real time: weights only from earlier periods
    C = {k: np.full((len(Q), len(M.steps)), np.nan) for k in ("Mean of all", "Median of all", "Weights by past errors", f"Mean of the best {a['w']}")}
    Z = np.array([R[n] for n in names])
    for i in range(len(Q)):
        for j in range(len(M.steps)):
            z = Z[:, i, j]
            g = np.isfinite(z)
            C["Mean of all"][i, j], C["Median of all"][i, j] = z[g].mean(), np.median(z[g])
            if i >= 4:
                e = np.nanmean((Z[:, :i, j] - A[:i]) ** 2, 1)
                w = np.where(g, 1 / e, 0)
                C["Weights by past errors"][i, j] = np.nansum(w * np.nan_to_num(z)) / w.sum()
                C[f"Mean of the best {a['w']}"][i, j] = z[np.argsort(np.where(g, e, np.inf))[:a["w"]]].mean()
    out.tab("Combination")
    sel = slice(4, None)
    t = pd.DataFrame([{"Nowcast": k, "RMSE, all dates": np.sqrt(np.nanmean((v[sel] - A[sel, None]) ** 2)), f"RMSE, {STEP(b.step, M.m)}": np.sqrt(np.nanmean((v[sel, j0] - A[sel]) ** 2))} for k, v in ({n: R[n] for n in names} | C | {n: R[n] for n in N.BASE}).items()]).sort_values("RMSE, all dates")
    out.table(t, "Single methods and combinations", "Weights at each date use only errors of earlier periods, so the first four periods are left out.")
    u = t.iloc[::-1]
    out.fig(lambda: cp.hbars(list(u["Nowcast"]), u["RMSE, all dates"].to_numpy(), "RMSE", colors=[CAT[1] if k in C else "#B8C0CC" if k in N.BASE else pl.main()[0] for k in u["Nowcast"]]), "Errors of methods and combinations")
    e = {n: np.nanmean((R[n][:, j0] - A) ** 2) for n in names}
    best = sorted(names, key=e.get)[:a["w"]]
    w = np.array([1 / e[n] for n in names])
    w /= w.sum()
    f = np.array([F[n] for n in names])
    now = {"Mean of all": f.mean(), "Median of all": np.median(f), "Weights by past errors": w @ f, f"Mean of the best {a['w']}": np.mean([F[n] for n in best])}
    out.fig(lambda: pl.heat(np.corrcoef([(R[n] - A[:, None]).ravel() for n in names if np.isfinite(R[n]).all()]), [n for n in names if np.isfinite(R[n]).all()], [n for n in names if np.isfinite(R[n]).all()], "Correlation of the errors", zmin=0, zmax=1), "Do the methods make the same errors?", "Close to 1: a combination of these methods brings little.")
    out.tab("Nowcasts of today")
    d = pd.DataFrame({"Method": names, "Nowcast": f, "RMSE at this date of the calendar": [np.sqrt(e[n]) for n in names], "Weight by past errors, %": 100 * w}).sort_values("RMSE at this date of the calendar")
    out.table(d, "Nowcast of every method")
    v = d.iloc[::-1]
    out.fig(lambda: cp.forest(list(v["Method"]), v["Nowcast"].to_numpy(), (v["Nowcast"] - v["RMSE at this date of the calendar"]).to_numpy(), (v["Nowcast"] + v["RMSE at this date of the calendar"]).to_numpy(), "Nowcast ± RMSE", ref=now["Weights by past errors"]), "Nowcast of every method", "Vertical line: weights by past errors.")
    out.table(pd.DataFrame({"Combination": list(now), "Nowcast": list(now.values())}), "Combinations")
    S0 = sorted({s for p in P.values() for s in p[0]})
    out.fig(lambda: cp.groups(np.array(S0, float), {n: np.array([dict(zip(P[n][0], P[n][1])).get(s, np.nan) for s in S0]) for n in best[:8]}, a["y"], "Rows relative to the end of the period"), "How the nowcasts of the best methods came about")
    if bad:
        out.note("Not possible with these data: " + ", ".join(bad) + ".")
    k = "Weights by past errors"
    er = A[4:] - C[k][4:, j0]
    s = np.sqrt((er ** 2).mean())
    h = stats.t.ppf(.5 + a["level"] / 200, max(len(er) - 1, 3)) * s
    out.head().cards({f"Nowcast for {b.tl(b.q)}": now[k], f"{a['level']}% band": f"{now[k] - h:.3g} to {now[k] + h:.3g}", "Lowest of the methods": f.min(), "Highest of the methods": f.max(), "Methods": len(names), f"Last value, {b.tl(int(M.P[-1]))}": b.y[-1]})
    out.good(f"Smallest error over all dates: {t.iloc[0]['Nowcast']}. The combined nowcast for {b.tl(b.q)} is {now[k]:.3g}; the methods lie between {f.min():.3g} and {f.max():.3g}.")
    key = {"bridge": "bridge", "midas": "midasf", "learn": "nowml", "dfm": "dfm", "mfvar": "mfvar"}
    out.links(list(dict.fromkeys(key[K[n][0]] for n in best)), "Pages of the best methods")


page("nowrace", "All nowcasting methods, one button", "bolt", "14 methods, 4 combinations and 2 benchmarks at every date of the calendar", "Runs all methods with standard settings, checks them in real time and joins them.", "Kuzin, Marcellino and Schumacher (2013); Aastveit, Gerdrup, Jore and Thorsrud (2014)", "", "nowcast", _o7, _c7, "Compare all methods")


# ==================================================================== temporal disaggregation
def _o8(o, x):
    e = EX["nowcast"] if getattr(x, "example", None) == "nowcast" else {}
    vs = list(x.vars)
    cnt = {v: int(x.df[v].notna().sum()) for v in vs}
    d = min(vs, key=cnt.get)
    c = st.columns([2, 3, 2])
    a = dict(y=o.sel(c[0], "y", "Series of lower frequency", vs, index=vs.index(d)))
    r = [v for v in vs if v != a["y"]]
    a["X"] = o.multi(c[1], "x", "Indicators", r, [v for v in e.get("x", r)[:2] if v in r])
    a["agg"] = o.sel(c[2], "agg", "A low-frequency value is", {"mean": "Mean of its periods", "sum": "Sum of its periods", "last": "Last period", "first": "First period"})
    c = st.columns(4)
    a["how"] = o.sel(c[0], "how", "Method", N.DIS)
    a["est"] = o.sel(c[1], "est", "Autoregressive parameter by", {"ml": "Maximum likelihood", "reml": "Restricted likelihood", "rss": "Smallest squares", "fix": "Typed"})
    a["rho"] = o.num(c[2], "rho", "Typed parameter", .9, -.99, .999, None, .05)
    a["d"] = o.int(c[3], "d", "Order of the changes (Denton)", 1, 0, 2)
    if not a["X"] and a["how"] in ("dentp",):
        st.warning("This method needs an indicator.")
        st.stop()
    return a


def _c8(out, x, a, cb):
    d = x.df.set_index("_t")
    t = np.arange(d.index.min(), d.index.max() + 1)
    d = d.reindex(t)
    y = d[a["y"]].to_numpy(float)
    P = np.flatnonzero(np.isfinite(y))
    if len(P) < 6:
        raise ModelError("The series needs at least six values.")
    m = int(np.bincount(np.diff(P)).argmax())
    if m < 2 or np.any(np.diff(P) != m):
        raise ModelError("The series must have values at regular distances with empty cells in between.")
    X = d[a["X"]].to_numpy(float) if a["X"] else None
    off, T_ = int(P[0]), len(y)
    s0 = 0
    if off - m + 1 < 0:
        P, off = P[1:], int(P[1])
    if X is not None:
        g = np.isfinite(X).all(1)
        k = np.flatnonzero(g)
        lo, hi = k[0], k[-1]
        if not g[lo:hi + 1].all():
            raise ModelError("The indicators have gaps.")
        P = P[(P - m + 1 >= lo) & (P <= hi)]
        if len(P) < 6 + X.shape[1]:
            raise ModelError("Too few periods in which the indicators are complete.")
        s0 = P[0] - m + 1
        T_, off = hi - s0 + 1, m - 1
        X = X[s0:hi + 1]
    else:
        s0 = P[0] - m + 1
        off, T_ = m - 1, P[-1] - s0 + 1
    yl = y[P]
    tl, tm = [x.tlab(t[0] + s0 + i) for i in range(T_)], x.time(t[0] + s0 + np.arange(T_))
    rho = a["rho"] if a["est"] == "fix" else None
    run_ = lambda h, X_=X, yl_=yl, T1=T_: N.disagg(yl_, X_, m, off, T1, a["agg"], h, "ml" if a["est"] == "fix" else a["est"], a["d"], rho)
    r = run_(a["how"])
    cb(.3)
    n = len(yl)
    C = N.conv(n, T_, m, off, a["agg"])
    z = r["z"]
    # before
    out.tab("Before the model")
    out.cards({"Values of the low-frequency series": n, "Periods in each": m, "Periods to fill": T_, "Periods after the last value": T_ - n * m})
    if X is not None:
        rows = []
        for j, v in enumerate(a["X"]):
            q = C @ X[:, j]
            c1, c2 = np.corrcoef(q, yl)[0, 1], np.corrcoef(np.diff(q), np.diff(yl))[0, 1]
            e = yl - np.polyval(np.polyfit(q, yl, 1), q)
            dw = (np.diff(e) ** 2).sum() / (e @ e)
            rows.append({"Indicator": v, "Correlation, levels": c1, "Correlation, changes": c2, "Durbin and Watson of the regression": dw})
        t0 = pd.DataFrame(rows)
        out.table(t0, "Do the indicators fit?", "Indicators put together to the low frequency. A Durbin and Watson value far below 2 speaks for Chow and Lin, Fernandez or Litterman instead of a plain regression.")
        out.fig(lambda: cp.small([(v, {"Series": (np.arange(n, dtype=float), (yl - yl.mean()) / yl.std()), v: (np.arange(n, dtype=float), (C @ X[:, j] - (C @ X[:, j]).mean()) / (C @ X[:, j]).std())}, None) for j, v in enumerate(a["X"][:6])], "Low-frequency period", "", nc=2), "Series and indicators at the low frequency, standardised")
    out.tab("Result")

    def fig(z=z, se=r["se"]):
        f = cp.curve(tm, z, None if se is None else z - Z95 * se, None if se is None else z + Z95 * se, "", a["y"], name="High frequency")
        yb = np.repeat(yl / (m if a["agg"] == "sum" else 1), m)
        f.add_scatter(x=tm[:n * m], y=yb, mode="lines", line=dict(color=CAT[1], width=1.6, shape="hv"), name="Low-frequency value" + (", divided evenly" if a["agg"] == "sum" else ""))
        return f
    out.fig(fig, "The series at the higher frequency")
    out.table(pd.DataFrame({"Period": tl, a["y"]: z} | ({} if r["se"] is None else {"Standard error": r["se"], "95% low": z - Z95 * r["se"], "95% high": z + Z95 * r["se"]})), "Values")
    dev = float(np.abs(C @ z - yl).max())
    if r.get("b") is not None:
        nm = ["Constant"] + a["X"]
        out.table(pd.DataFrame({"Term": nm, "Coefficient": r["b"], "Standard error": r["sb"], "t": r["b"] / r["sb"], "p-value": 2 * stats.t.sf(np.abs(r["b"] / r["sb"]), max(n - len(nm), 1))}), "Regression", f"Parameter of the errors: {r['rho']:.3f}.")
    if r.get("curve"):
        out.fig(lambda: cp.curve(r["curve"][0], r["curve"][1], None, None, "Autoregressive parameter", "Criterion", vline=r["rho"], name="Criterion"), "Choice of the autoregressive parameter", "A flat curve: the data say little about it.")
    # all methods
    out.tab("Other methods")
    Z, S = {}, []
    for h, nm in N.DIS.items():
        try:
            Z[nm] = run_(h)["z"]
        except (ModelError, np.linalg.LinAlgError, ValueError):
            continue
        S.append({"Method": nm, "Mean absolute change": np.abs(np.diff(Z[nm])).mean(), "Correlation of the changes with the chosen method": np.corrcoef(np.diff(Z[nm]), np.diff(z))[0, 1], "Largest difference in the sums": np.abs(C @ Z[nm] - yl).max()})
    out.table(pd.DataFrame(S), "All methods on these data", "All add up to the published values.")
    k = slice(max(0, T_ - 12 * m), None)
    out.fig(lambda: cp.groups(np.asarray(tm)[k], {q: v[k] for q, v in Z.items()}, a["y"], markers=False), "All methods, last periods")
    cb(.6)
    # check: leave out the end of the low-frequency series, extrapolate with the indicator
    if X is not None and n >= 14:
        E = {}
        reg = [h for h in ("chow", "fern", "litt", "ssc")]
        k0 = max(n - 10, n * 2 // 3)
        for h in reg:
            e = []
            for i in range(k0, n):
                try:
                    q = N.disagg(yl[:i], X[:(i + 1) * m], m, off, (i + 1) * m, a["agg"], h, "ml" if a["est"] == "fix" else a["est"], a["d"], rho)["z"]
                    c = N.conv(1, m, m, m - 1, a["agg"])[0]
                    e.append(yl[i] - c @ q[-m:])
                except (ModelError, np.linalg.LinAlgError, ValueError):
                    e.append(np.nan)
            E[N.DIS[h]] = np.array(e)
            cb(.6 + .35 * len(E) / 4)
        nv = yl[k0:] - yl[k0 - 1:-1]
        out.tab("Check")
        out.table(pd.DataFrame([{"Method": q, "RMSE": np.sqrt(np.nanmean(e ** 2)), "Mean error": np.nanmean(e)} for q, e in (E | {"Last low-frequency value": nv}).items()]).sort_values("RMSE"), "Period after the last known value, from the indicators", f"The last {n - k0} values were hidden one after the other and forecast with the indicator of the period.")
        out.fig(lambda: cp.groups(np.arange(k0 + 1., n + 1), {q: e for q, e in E.items()} | {"Last value": nv}, "Error", "Low-frequency period"), "Errors of the check")
    if r.get("u") is not None:
        u = r["u"]
        g = np.corrcoef(u[1:], u[:-1])[0, 1]
        jb = stats.jarque_bera(u)
        out.tests([T("Normal errors (Jarque and Bera)", "Normal", jb[0], "χ²(2)", jb[1], "Not normal: the band is only rough", "No sign against it")], "Low-frequency errors", f"First autocorrelation {g:.2f}. Memory is part of these models.")
    out.head().cards({"Method": N.DIS[a["how"]].split(":")[0], "Adds up to the published values": "yes" if dev < 1e-6 * max(np.abs(yl).max(), 1) else f"difference {dev:.2g}", "High-frequency values": T_, "Of these after the last published value": T_ - n * m})
    out.good(f"{T_} values of {a['y']} were computed. They agree with all {n} published values." + (f" The last {T_ - n * m} rest on the indicators alone: they are nowcasts." if T_ > n * m else ""))


page("disagg", "Temporal disaggregation", "call_split", "Chow-Lin, Fernandez, Litterman, Santos Silva-Cardoso, Denton, Boot-Feibes-Lisman", "Turns a yearly or quarterly series into a quarterly or monthly one that agrees with the published values, with or without indicators.", "Chow and Lin (1971); Denton (1971); Fernandez (1981); Litterman (1983); Santos Silva and Cardoso (2001); Boot, Feibes and Lisman (1967)", "tempdisagg (R), Stata denton, EViews, JDemetra+", "nowcast", _o8, _c8, "Compute the series")


# ==================================================================== revisions
def _o9(o, x):
    vs = list(x.vars)
    e = EX.get("releases", {}) if getattr(x, "example", None) == "releases" else {}
    c = st.columns([3, 2, 1])
    d = e.get("x", vs[:-1])
    R = o.multi(c[0], "x", "Releases, from the first to the last", vs, [v for v in d if v in vs])
    r = [v for v in vs if v not in R]
    if not R or not r:
        st.warning("Choose the early releases and keep one column for the final value.")
        st.stop()
    y = o.sel(c[1], "y", "Final value", r, index=r.index(e["target"]) if e.get("target") in r else 0)
    k = o.int(c[2], "k", "First periods only to learn", 24, 10, 400)
    return dict(X=list(R), y=y, k=k, Z=[v for v in r if v != y])


def _hac(X, y, L=None):
    n = len(y)
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    e = y - X @ b
    L = int(4 * (n / 100) ** (2 / 9)) if L is None else L
    u = X * e[:, None]
    S = u.T @ u
    for l in range(1, L + 1):
        g = u[l:].T @ u[:-l]
        S += (1 - l / (L + 1)) * (g + g.T)
    I = np.linalg.inv(X.T @ X)
    return b, I @ S @ I * n / (n - X.shape[1]), e


def _c9(out, x, a, cb):
    d = x.df[["_t"] + a["X"] + [a["y"]] + a["Z"]]
    g = d[a["X"] + [a["y"]]].notna().all(axis=1).to_numpy()
    D = d[g]
    n = len(D)
    if n < a["k"] + 10:
        raise ModelError("Too few periods with all releases. Learn from fewer first periods.")
    y = D[a["y"]].to_numpy(float)
    tm = x.time(D["_t"].to_numpy())
    rows, te = [], []
    for v in a["X"]:
        f = D[v].to_numpy(float)
        r = y - f
        o1 = np.ones(n)
        b, V, _ = _hac(np.column_stack([o1]), r)
        t = b[0] / np.sqrt(V[0, 0])
        rows.append({"Release": v, "Mean revision": r.mean(), "Mean absolute revision": np.abs(r).mean(), "Std. deviation of the revision": r.std(ddof=1), "Noise to signal": r.std() / y.std(), "Up, %": 100 * (r > 0).mean(), "Largest": r[np.argmax(np.abs(r))], "Sign of the value right, %": 100 * np.mean(np.sign(f) == np.sign(y)), "Direction right, %": 100 * np.mean(np.sign(np.diff(f)) == np.sign(np.diff(y)))})
        te.append(T(f"{v}: no bias", "Mean revision is zero", t, "t, HAC", 2 * stats.norm.sf(abs(t)), "Biased", "No bias shown"))
        for nm, X, z in (("news", f, y), ("noise", y, f)):
            A = np.column_stack([o1, X])
            b, V, e = _hac(A, z)
            w = b - [0, 1]
            W = w @ np.linalg.solve(V, w)
            te.append(T(f"{v}: revisions are {nm}", "Final = 0 + 1 × release" if nm == "news" else "Release = 0 + 1 × final", W, "χ²(2), HAC", stats.chi2.sf(W, 2), "Not only news: revisions can be forecast" if nm == "news" else "Not only noise: the revisions bring information", f"Compatible with {nm}"))
    R = pd.DataFrame(rows)
    out.tab("Size of the revisions")
    out.table(R, "Revisions from each release to the final value")
    f1 = D[a["X"][0]].to_numpy(float)
    r1 = y - f1
    out.fig(lambda: cp.groups(tm, {v: D[v].to_numpy(float) for v in a["X"]} | {a["y"]: y}, "Value", markers=False), "Releases and final values")
    out.fig(lambda: cp.groups(tm, {f"Revision of {v}": y - D[v].to_numpy(float) for v in a["X"]}, "Revision", markers=False), "Revisions over time")
    out.fig(lambda: cp.dens({v: y - D[v].to_numpy(float) for v in a["X"]}, "Revision", vline=0), "Distribution of the revisions")
    if len(a["X"]) > 1:
        st_ = a["X"] + [a["y"]]
        q = [np.abs(D[st_[i + 1]] - D[st_[i]]).mean() for i in range(len(st_) - 1)]
        out.table(pd.DataFrame({"From": st_[:-1], "To": st_[1:], "Mean absolute change": q}), "At which release do the numbers change?")
    out.tab("News or noise")
    out.tests(te, "Bias, news and noise", "News: the release was the best forecast of the final value, so the revision was not foreseeable. Noise: the release was the final value plus an error, so the revision could have been forecast (Mankiw and Shapiro).")
    out.fig(lambda: cp.scatter(f1, r1, f"First release: {a['X'][0]}", "Revision", zero=True), "First release and later revision", "A slope: large first releases are corrected in one direction.")
    ex = {"Release itself": f1, "Its change": np.r_[np.nan, np.diff(f1)], "Final value of the period before": np.r_[np.nan, y[:-1]], "Revision one period before": np.r_[np.nan, r1[:-1]]} | {v: D[v].to_numpy(float) for v in a["Z"][:4]}
    pr = []
    for k, v in ex.items():
        g = np.isfinite(v)
        if g.sum() < 15 or np.std(v[g]) == 0:
            continue
        b, V, e = _hac(np.column_stack([np.ones(g.sum()), v[g]]), r1[g])
        s = np.sqrt(V[1, 1])
        pr.append({"Known when the first release appears": k, "Coefficient": b[1], "Standard error, HAC": s, "p-value": 2 * stats.norm.sf(abs(b[1] / s)), "R²": 1 - e.var() / r1[g].var()})
    pr = pd.DataFrame(pr).sort_values("p-value")
    out.table(pr, "Can the revision be forecast?", "Final values of the period before may not yet be known in practice. Leave them aside if they come later.")
    cb(.5)
    out.tab("Corrected first release")
    A = {"First release as it is": [], "First release plus the mean revision": [], "Regression on the release": [], "Regression on the release and the revision before": []}
    E = np.arange(a["k"], n)
    r0 = np.r_[0, r1[:-1]]
    sdv = []
    for i in E:
        A["First release as it is"].append(f1[i])
        A["First release plus the mean revision"].append(f1[i] + r1[:i].mean())
        X = np.column_stack([np.ones(i), f1[:i]])
        b = np.linalg.lstsq(X, y[:i], rcond=None)[0]
        A["Regression on the release"].append(b @ [1, f1[i]])
        sdv.append((y[:i] - X @ b).std(ddof=2))
        X = np.column_stack([X, r0[:i]])
        b = np.linalg.lstsq(X, y[:i], rcond=None)[0]
        A["Regression on the release and the revision before"].append(b @ [1, f1[i], r0[i]])
    A = {k: np.array(v) for k, v in A.items()}
    base = (y[E] - f1[E]) ** 2
    t = []
    ts = []
    for k, v in A.items():
        e = y[E] - v
        t.append({"Forecast of the final value": k, "RMSE": np.sqrt((e ** 2).mean()), "MAE": np.abs(e).mean(), "Mean error": e.mean(), "Against the release, %": 100 * (np.sqrt((e ** 2).mean()) / np.sqrt(base.mean()) - 1)})
        if k != "First release as it is":
            s, p = sc.dm(base, e ** 2, 1)
            if np.isfinite(s):
                ts.append(T(k, "As good as the release", s, "t", p, "Correction better" if s > 0 else "Release better", "No clear difference"))
    t = pd.DataFrame(t).sort_values("RMSE")
    out.table(t, "Forecasts of the final value, learned only from the past", f"{len(E)} periods.")
    out.tests(ts, "Diebold and Mariano tests against the first release")
    out.fig(lambda: cp.groups(np.asarray(tm)[E], {"Final": y[E], "First release": f1[E], t.iloc[0]["Forecast of the final value"]: A[t.iloc[0]["Forecast of the final value"]]}, "Value", markers=False), "Final value, first release and best correction")
    # periods that have only the first release
    p = d[d[a["X"][0]].notna() & d[a["y"]].isna()]
    if len(p):
        X = np.column_stack([np.ones(n), f1])
        b = np.linalg.lstsq(X, y, rcond=None)[0]
        s = (y - X @ b).std(ddof=2)
        v = p[a["X"][0]].to_numpy(float)
        c = b[0] + b[1] * v
        out.table(pd.DataFrame({"Period": [x.tlab(k) for k in p["_t"]], "First release": v, "Expected final value": c, "80% low": c - 1.28 * s, "80% high": c + 1.28 * s}), "Periods without a final value yet")
        out.fig(lambda: cp.forest([x.tlab(k) for k in p["_t"]][::-1], c[::-1], (c - 1.28 * s)[::-1], (c + 1.28 * s)[::-1], "Expected final value, 80% band", ref=None), "What the final values may become")
    w = R.iloc[0]
    nw, no = te[1][4] >= .05, te[2][4] >= .05
    out.head().cards({"Periods": n, "Mean revision": w["Mean revision"], "Mean absolute revision": w["Mean absolute revision"], "Noise to signal": w["Noise to signal"], "First release is": "news" if nw and not no else "noise" if no and not nw else "not clear"})
    out.good(f"The first release is off by {w['Mean absolute revision']:.3g} on average. " + ("Its revisions look like news: take the release as it is." if nw and not no else "Its revisions can partly be forecast: a correction pays." if not nw else "The tests do not separate news from noise.") + f" Best forecast of the final value in real time: {t.iloc[0]['Forecast of the final value'].lower()}.")


page("revise", "Data revisions: news or noise", "history_edu", "Bias, news and noise tests, forecasts of the final value", "Compares first releases with final values, tests whether revisions can be foreseen, and corrects new releases.", "Mankiw and Shapiro (1986); Croushore and Stark (2001); Aruoba (2008); Jacobs and van Norden (2011)", "reviser (R)", "releases", _o9, _c9, "Analyse the revisions")


# ==================================================================== reporting delays
def _o10(o, x):
    vs = list(x.vars)
    c = st.columns([4, 1, 1])
    D = o.multi(c[0], "x", "Counts by delay, from delay 0 upwards", vs, [v for v in vs if v.startswith("delay")] or vs[:6])
    if len(D) < 2:
        st.warning("Choose at least two columns.")
        st.stop()
    a = dict(D=list(D))
    a["w"] = o.int(c[1], "w", "Days for the pattern", 60, 0, 5000, "Rows from which the pattern of the delays is learned. 0: all.")
    a["seas"] = o.int(c[2], "seas", "Season of the pattern", 7, 1, 60, "7: weekdays have patterns of their own. 1: one pattern.")
    c = st.columns(3)
    a["k"] = o.int(c[0], "k", "Past dates for the check", 40, 10, 400)
    a["sim"] = o.int(c[1], "sim", "Simulations", 1000, 200, 20000, step=200)
    a["level"] = o.int(c[2], "level", "Level of the bands, %", 90, 50, 99)
    return a


def _chain(R, w, seas, sim=0, r=None):
    """R: dates x delays with NaN for the future. Totals for all dates; pattern by chain ladder, shrunk towards the common pattern when it depends on the season."""
    T_, K = R.shape
    lo = max(0, T_ - w) if w else 0
    q = np.arange(T_) % seas

    def pat(rows):
        """Conditional shares p_k = N_k / N_{<=k}."""
        p = np.ones(K)
        n = np.ones(K)
        for k in range(1, K):
            g = rows[np.isfinite(R[rows, k])]
            a, b = R[g, k].sum(), R[g, :k + 1].sum()
            p[k], n[k] = a / b if b > 0 else 0., b
        return p, n
    al = np.arange(lo, T_)
    p0, n0 = pat(al)
    P = np.tile(p0, (T_, 1))
    if seas > 1:
        for s in range(seas):
            p, n = pat(al[q[al] == s])
            wgt = n / (n + 50.)
            P[q == s] = wgt * p + (1 - wgt) * p0
    P[:, 0] = 1
    known = np.isfinite(R)
    last = known.sum(1) - 1
    cum = np.nansum(R, 1)
    G = np.array([np.prod(1 - P[t, last[t] + 1:]) for t in range(T_)])         # share already reported
    tot = cum / np.maximum(G, 1e-9)
    if not sim:
        return tot, G, P, None
    # overdispersion from past conditional shares
    z = []
    for t in range(lo, T_):
        for k in range(1, last[t] + 1):
            m = R[t, :k + 1].sum()
            v = m * P[t, k] * (1 - P[t, k])
            if v > .5:
                z.append((R[t, k] - m * P[t, k]) ** 2 / v)
    phi = max(np.mean(z), 1.) if z else 1.
    S = np.empty((sim, T_))
    for t in range(T_):
        if last[t] == K - 1:
            S[:, t] = cum[t]
            continue
        c = np.full(sim, cum[t] + 0.)
        for k in range(last[t] + 1, K):
            p = P[t, k]
            mu = np.maximum(c + .5, .5) * p / max(1 - p, 1e-6)
            v = mu / max(1 - p, 1e-6) * phi                                      # negative binomial
            nb = mu ** 2 / np.maximum(v - mu, 1e-6)
            c = c + r.poisson(r.gamma(nb, mu / nb))
        S[:, t] = c
    return tot, G, P, (S, phi)


def _c10(out, x, a, cb):
    d = x.df[["_t"] + a["D"]]
    R = d[a["D"]].to_numpy(float)
    T_, K = R.shape
    if np.nanmin(R) < 0:
        raise ModelError("Counts cannot be negative.")
    tail = np.isfinite(R).sum(1)
    if not (np.diff(np.isfinite(R).astype(int), axis=1) <= 0).all():
        raise ModelError("In each row the known delays must come first.")
    full = np.flatnonzero(tail == K)
    if len(full) < 20:
        raise ModelError("At least 20 dates with all delays are needed.")
    tm, tl = x.time(d["_t"].to_numpy()), [x.tlab(k) for k in d["_t"]]
    rg = np.random.default_rng(1)
    tot, G, P, (S, phi) = _chain(R, a["w"], a["seas"], a["sim"], rg)
    cb(.15)
    al = 1 - a["level"] / 100
    lo, hi = np.quantile(S, al / 2, 0), np.quantile(S, 1 - al / 2, 0)
    cum = np.nansum(R, 1)
    op = np.flatnonzero(tail < K)
    out.tab("Before the model")
    sh = R[full] / np.maximum(R[full].sum(1, keepdims=True), 1)
    out.table(pd.DataFrame({"Delay": a["D"], "Share of all reports, %": 100 * R[full].sum(0) / R[full].sum(), "Reported up to here, %": 100 * np.cumsum(R[full].sum(0)) / R[full].sum(), "Std. deviation of the daily share": 100 * sh.std(0)}), "Pattern of the delays")
    out.fig(lambda: cp.steps(np.arange(K, dtype=float), {"Reported": np.cumsum(R[full].sum(0)) / R[full].sum()}, "Delay"), "How fast the reports arrive")
    k = slice(max(0, T_ - 30), None)
    out.fig(lambda: pl.heat(R[k], a["D"], tl[k], "Reports", text=False, height=560), "Reporting triangle", "Empty cells: reports that will still come.")
    first = R[full, 0] / np.maximum(R[full].sum(1), 1)
    rows = []
    if a["seas"] > 1:
        w = full % a["seas"]
        gr = [first[w == s] for s in range(a["seas"]) if (w == s).sum() > 2]
        q = stats.kruskal(*gr)
        rows.append(T("The first share does not depend on the season", "Same pattern on all days", q[0], f"χ²({len(gr) - 1})", q[1], "It does: use patterns by season", "One pattern is enough"))
    m = len(full) // 2
    q = stats.mannwhitneyu(first[:m], first[m:])
    rows.append(T("The delays did not change over time", "Same first share in both halves", q[0], "U", q[1], "They changed: use fewer days for the pattern", "No change shown"))
    out.tests(rows, "Is the pattern stable?")
    out.fig(lambda: cp.groups(np.asarray(tm)[full], {"Share reported at once": first, "Mean of 14 dates": pd.Series(first).rolling(14, min_periods=5).mean().to_numpy()}, "Share", markers=False), "Share of the first reports over time")
    out.tab("Nowcast")
    s = slice(max(0, T_ - 60), None)

    def fig():
        L = pl.main()[0]
        f = go.Figure()
        f.add_bar(x=np.asarray(tm)[s], y=cum[s], name="Reported so far", marker_color="#C9D2E3")
        f.add_bar(x=np.asarray(tm)[s], y=(tot - cum)[s], name="Still expected", marker_color=pl.rgba(L, .55))
        i = op
        f.add_scatter(x=np.asarray(tm)[i], y=tot[i], mode="markers", name=f"Nowcast, {a['level']}% band", marker=dict(size=6, color=L), error_y=dict(type="data", symmetric=False, array=(hi - tot)[i].clip(0), arrayminus=(tot - lo)[i].clip(0), color=L, thickness=1.6, width=4))
        f.update_layout(barmode="stack")
        return pl.finish(f, 440, True)
    out.fig(fig, "Reported and expected counts")
    out.table(pd.DataFrame({"Date": [tl[i] for i in op], "Reported": cum[op], "Share reported, %": 100 * G[op], "Nowcast": tot[op], "Low": lo[op], "High": hi[op]}).iloc[::-1], "Dates that are not complete")
    # check
    kt = K - 1
    E = [e for e in range(max(40, T_ - kt - a["k"]), T_ - kt)]
    F = {n: np.full((len(E), kt), np.nan) for n in ("This method", "One pattern for all days", "Pattern from all the past", "Reported so far", "Last complete total")}
    A, In = np.full((len(E), kt), np.nan), np.full((len(E), kt), np.nan)
    comp = np.where(tail == K, R.sum(1), np.nan)
    for i, e in enumerate(E):
        V = R[:e + 1].copy()
        for h in range(kt):
            V[e - h, h + 1:] = np.nan
        r1, _, _, (S1, _) = _chain(V, a["w"], a["seas"], 200, rg)
        r2, r3 = _chain(V, a["w"], 1)[0], _chain(V, 0, a["seas"])[0]
        for h in range(kt):
            t = e - h
            A[i, h] = comp[t]
            F["This method"][i, h], F["One pattern for all days"][i, h], F["Pattern from all the past"][i, h] = r1[t], r2[t], r3[t]
            F["Reported so far"][i, h], F["Last complete total"][i, h] = np.nansum(V[t]), comp[e - kt]
            q = np.quantile(S1[:, t], [al / 2, 1 - al / 2])
            In[i, h] = q[0] <= comp[t] <= q[1]
        cb(.15 + .8 * (i + 1) / len(E))
    out.tab("Check in real time")
    rm = {n: np.sqrt(np.nanmean((f - A) ** 2, 0)) for n, f in F.items()}
    out.table(pd.DataFrame([{"Method": n} | {f"{h} later": v[h] for h in range(min(kt, 6))} | {"All": np.sqrt(np.nanmean((F[n] - A) ** 2))} for n, v in rm.items()]).sort_values("All"), "RMSE by the time since the date", f"{len(E)} past dates, each with the reports that had arrived by then. Zero later: the same day.")
    out.fig(lambda: cp.groups(np.arange(kt, dtype=float), rm, "RMSE", "Time since the date"), "Error as the reports arrive")
    cv = 100 * np.nanmean(In, 0)
    out.table(pd.DataFrame({"Time since the date": range(kt), "Inside the band, %": cv, "Mean error of the nowcast": np.nanmean(F["This method"] - A, 0)}), f"Coverage of the {a['level']}% band", "Close to the level: the band is honest.")
    out.fig(lambda: cp.groups(np.asarray(tm)[E], {"Final total": A[:, 0], "Nowcast on the same day": F["This method"][:, 0], "Reported on the same day": F["Reported so far"][:, 0]}, "Count", markers=False), "Nowcasts of the same day and final totals")
    i = op[-1]
    out.head().cards({f"Nowcast for {tl[i]}": f"{tot[i]:,.0f}", f"{a['level']}% band": f"{lo[i]:,.0f} to {hi[i]:,.0f}", "Reported so far": f"{cum[i]:,.0f}", "Share reported, %": f"{100 * G[i]:.0f}", "Dates not complete": len(op), "Overdispersion": phi})
    best = min(rm, key=lambda n: np.nanmean(rm[n]))
    out.good(f"About {100 * G[i]:.0f}% of the reports for {tl[i]} have arrived. The total is put at {tot[i]:,.0f}. " + (f"In the check the smallest error came from: {best.lower()}." if best != "This method" else "In the check this method had the smallest error."))


page("triangle", "Reporting delays", "change_history", "Chain ladder for counts that arrive late, bands, check in real time", "Estimates today's totals when a part of the reports is still on its way, as with claims, cases, orders or visits.", "Mack (1993); Lawless (1994); McGough, Johansson, Lipsitch and Menzies (2020)", "NobBS, surveillance, ChainLadder (R)", "reports", _o10, _c10, "Compute the totals")
