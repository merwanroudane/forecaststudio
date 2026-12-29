"""Transformations of the series: create them, compare them, choose the parameter, read the coefficients."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from scipy import stats
from engine import desc, transf as T, ur
from engine.base import ModelError
from ui import plots as pl, transform
from ui.colors import CAT
from ui.kit import P, Opt, header, panel, report, run
from ui.report import cell, pval
from .common import DET, STAR, level_fig, show_tests, star

FORM = {"lev": "As it is"} | {k: T.OPS[k][1] for k in T.LEVEL + T.CHANGE if k != "lev"}
TAG = {"lev": "{}", "ln": "ln", "log1p": "ln(1 + x)", "slog": "signed ln", "asinh": "asinh", "asinhml": "asinh, θ estimated", "sqrt": "√", "cbrt": "∛", "bcml": "Box-Cox, ML", "bcg": "Box-Cox, Guerrero", "yjml": "Yeo-Johnson", "inv": "1/x", "nscore": "normal scores", "std": "z-score", "rs": "robust, IQR", "rz": "robust, MAD", "mm": "0 to 1", "mm1": "−1 to 1",
       "d": "Δ", "dln": "Δln × 100", "pct": "%Δ", "spc": "symmetric %Δ", "dasinh": "Δasinh × 100", "d2": "Δ²", "dl": "Δ over a year", "yoy": "%Δ over a year", "ann": "annual rate", "ddl": "ΔΔ season"}
TAG["lev"] = "level"
SHOW = {"bc": "Box-Cox λ", "yj": "Yeo-Johnson λ", "ihs": "Inverse hyperbolic sine θ"}


def _work(p, v, x, cb):
    F, w = p.full if hasattr(p, "full") else p.df, None
    w = np.isin(F._t, p.df._t)
    O, no = [], []
    for i, s in enumerate(v):
        raw = F[s].to_numpy(float)
        z0, _ = p.get([s])
        z0 = z0[:, 0]
        if len(z0) < 25 or np.std(z0) == 0:
            raise ModelError(f"{s} needs at least 25 periods in a row, and must vary.")
        for op in x["ops"]:
            k = dict(l=max(p.per, 1), m=x["m"])
            try:
                if op == "lev":
                    y, say = raw.copy(), ""
                else:
                    y, _, say = p.new(s, op, k)
            except Exception as e:
                no.append((s, op, str(e).split(": ", 1)[-1]))
                continue
            y = np.where(w, y, np.nan)
            a, b = T._run(y)
            q = y[a:b]
            if len(q) < 20 or np.std(q) < 1e-12 * (1 + abs(q.mean())):
                no.append((s, op, "too few periods are left, or the new series does not vary"))
                continue
            t = F._t.to_numpy()[a:b]
            d = x["det"] if op not in T.CHANGE else "c"
            pm = min(12, max(1, int(12 * (len(q) / 100) ** .25)))
            O.append(dict(s=s, op=op, say=say, y=q, t=t, sp=T.spread(raw[w], y[w], p.per, op in T.CHANGE), nor=desc.normality(q), adf=ur.t_adf(q, d, pm, "aic"), kp=ur.t_kpss(q, d),
                          sk=float(stats.skew(q)), ku=float(stats.kurtosis(q, fisher=False))))
        cb((i + .7) / len(v))
    if not O:
        raise ModelError("None of the transformations is possible for these series. " + "; ".join(f"{a}, {TAG[b]}: {c}" for a, b, c in no[:3]))
    par = []
    for s in v:
        z = p.get([s])[0][:, 0]
        e = dict(s=s, x=z, bc=T.fitpar(z, "bc", x["m"]) if (z > 0).all() else None, yj=T.fitpar(z, "yj", x["m"]), ihs=T.fitpar(z, "ihs", x["m"]), g=None)
        try:
            e["g"] = T.guerrero(z, p.per)
        except ModelError:
            pass
        par.append(e)
    cb(1)
    return dict(O=O, no=no, par=par)


def page():
    header("Transformations", "transform", "Logarithms, growth rates, normalization, ordinary and robust standardization, arcsine, inverse hyperbolic sine, Box-Cox and many more. Create a new series for the models, or compare several forms with figures and tests.",
           "Box and Cox (1964); Burbidge, Magee and Robb (1988); Yeo and Johnson (2000); Guerrero (1993); Bellemare and Wichman (2020); Chen and Roth (2024)", "generate, boxcox, asinh()")
    p = panel()
    with st.container(border=True, key="opt_trmake"):
        st.markdown("**Create a new series**")
        transform.maker(p, "trans")
    o = Opt("trans", p)
    with st.container(border=True, key="opt_trans"):
        st.markdown("**Compare transformations**")
        c = st.columns([2, 3])
        v = o.multi(c[0], "vars", "Series", p.vars, p.vars[:2], mx=6)
        q = [k for k in FORM if p.per > 1 or k not in ("dl", "yoy", "ddl", "ann")]
        o.multi(c[1], "ops", "Transformations", q, ["lev", "ln", "asinh", "sqrt", "bcml", "d", "dln"], names=FORM)
        c = st.columns(2)
        o.sel(c[0], "m", "Model for the choice of λ and θ", T.RT, help="The power and the scale make the errors of this model as normal and even as possible. A random walk suits trending series.", index=2)
        o.sel(c[1], "det", "Deterministic terms, forms of the level", {k: DET[k] for k in ("ct", "c")}, help="For the ADF and KPSS tests. Changes and growth rates have a constant only.")
    if not v or not o.val["ops"]:
        st.warning("Choose at least one series and one transformation.")
        st.stop()
    r = run(o, lambda cb: _work(p, v, o.val, cb), "Compare them")
    if not r:
        st.caption("The comparison shows each form over time, its distribution, whether its spread follows the level, unit-root tests, the best power, and how to read the coefficients.")
        return
    z, x = r["out"], r["val"]
    R = report(o, r, "Comparison of transformations")
    O = z["O"]
    lab = lambda a: f"{a['s']}, {TAG[a['op']]}"
    if z["no"]:
        R.note("Not possible: " + "; ".join(f"{a}, {TAG[b]} ({c.rstrip('.')})" for a, b, c in z["no"]) + ".")
    t = st.tabs(["Summary", "Before and after", "Distribution", "Spread and level", "Order of integration", "Box-Cox, Yeo-Johnson, θ", "Normalization and standardization", "What the data allow", "Shape of the curves", "Reading the coefficients", "All formulas"])
    with t[0]:
        R.table(pd.DataFrame([{"Series": a["s"], "Form": TAG[a["op"]], "Obs.": len(a["y"]), "Mean": cell(a["y"].mean(), 4), "S.D.": cell(a["y"].std(ddof=1), 4), "Skewness": cell(a["sk"], 2), "Kurtosis": cell(a["ku"], 2), "Jarque-Bera p": pval(a["nor"][0][2]),
                               "Spread and level, ρ": cell(a["sp"]["rho"], 2) + star(a["sp"]["p"]) if a["sp"] else "", "ADF p": pval(a["adf"]["p"]), "KPSS p": pval(a["kp"]["p"]), "Parameter": a["say"]} for a in O]), "Every form side by side",
                STAR + " Skewness near 0 and kurtosis near 3: normal shape. ρ near 0: the size of the changes does not follow the level. Small ADF p and large KPSS p: stationary.")
        for s in dict.fromkeys(a["s"] for a in O):
            A = [a for a in O if a["s"] == s]
            M = [[a["nor"][0][2] for a in A], [a["sp"]["p"] if a["sp"] else np.nan for a in A], [1 - a["adf"]["p"] for a in A], [a["kp"]["p"] for a in A]]
            R.fig(pl.heat(M, [TAG[a["op"]] for a in A], ["Normal (Jarque-Bera p)", "Spread free of the level (p)", "No unit root (1 − ADF p)", "Stationary (KPSS p)"], "Score", 0, 1), f"{s}: what each form achieves", "Yellow is favourable in every row. No single score decides: the question of the study comes first, and all the series of a model need forms that can be read together.")
    with t[1]:
        for s in dict.fromkeys(a["s"] for a in O):
            A = [a for a in O if a["s"] == s]
            R.fig(level_fig(p, [(TAG[a["op"]] + (f", {a['say']}" if a["say"] else ""), a["y"], a["t"], None, None) for a in A]), f"{s} in every form")
            B = [a for a in A if a["op"] not in T.CHANGE]
            if len(B) > 1:
                f = go.Figure()
                for j, a in enumerate(B):
                    f.add_scatter(x=p.time(a["t"]), y=(a["y"] - a["y"].mean()) / a["y"].std() * (-1 if a["op"] == "inv" else 1), mode="lines", name=TAG[a["op"]], line=dict(color=CAT[j % 8], width=1.8), hovertemplate="%{y:.2f}")
                f.update_yaxes(title_text="Standard deviations from the mean")
                R.fig(pl.finish(f, 400, True), f"{s}: forms of the level on one scale", "Where the lines part, the transformation changes the weight of these periods." + (" The reciprocal is drawn upside down." if any(a["op"] == "inv" for a in B) else ""))
    with t[2]:
        R.table(pd.DataFrame([{"Series": a["s"], "Form": TAG[a["op"]], "Skewness": cell(a["sk"], 3), "Kurtosis": cell(a["ku"], 3), **{n: cell(b, 3) + star(c) for n, b, c in a["nor"]}} for a in O]), "Normality tests of every form", STAR + " Null hypothesis: normal distribution. A model needs normal errors, not normal series; trending series are rarely normal in any form.")
        for s in dict.fromkeys(a["s"] for a in O):
            A = [a for a in O if a["s"] == s]
            R.fig(pl.hists([a["y"] for a in A], [TAG[a["op"]] for a in A], "Value"), f"{s}: histograms and the normal curve")
        nc = 3
        for s in dict.fromkeys(a["s"] for a in O):
            A = [a for a in O if a["s"] == s]
            nr = int(np.ceil(len(A) / nc))
            f = pl.grid(nr, min(nc, len(A)), [TAG[a["op"]] for a in A])
            for j, a in enumerate(A):
                u = np.sort((a["y"] - a["y"].mean()) / a["y"].std())
                n = stats.norm.ppf((np.arange(1, len(u) + 1) - .5) / len(u))
                g = dict(row=j // nc + 1, col=j % nc + 1)
                f.add_scatter(x=n, y=u, mode="markers", marker=dict(color=pl.main()[0], size=5), showlegend=False, hovertemplate="%{x:.2f}, %{y:.2f}<extra></extra>", **g)
                f.add_scatter(x=[n[0], n[-1]], y=[n[0], n[-1]], mode="lines", line=dict(color=pl.main()[2], width=1.6, dash="dash"), showlegend=False, hoverinfo="skip", **g)
            f.update_xaxes(title_text="Normal quantile", row=nr)
            f.update_yaxes(title_text="Sample quantile", col=1)
            R.fig(pl.finish(f, 90 + 240 * nr, False, False), f"{s}: quantiles against the normal distribution")
    with t[3]:
        A = [a for a in O if a["sp"]]
        if not A:
            st.info("The series are too short for blocks of periods.")
        else:
            R.table(pd.DataFrame([{"Series": a["s"], "Form": TAG[a["op"]], "Blocks": len(a["sp"]["sd"]), "Periods in a block": a["sp"]["s"], "Rank correlation ρ": cell(a["sp"]["rho"], 3) + star(a["sp"]["p"]), "p-value": pval(a["sp"]["p"]), "Largest ÷ smallest spread": cell(a["sp"]["ratio"], 2)} for a in A]),
                    "Does the size of the changes follow the level?", STAR + " Null hypothesis: no relation. Spread: standard deviation of the changes of each form within a block; level: mean of the original series. A positive ρ in the level that vanishes in logarithms speaks for logarithms.")
            for s in dict.fromkeys(a["s"] for a in A):
                B = [a for a in A if a["s"] == s]
                nr = int(np.ceil(len(B) / 3))
                f = pl.grid(nr, min(3, len(B)), [f"{TAG[a['op']]}: ρ = {a['sp']['rho']:.2f}" for a in B])
                for j, a in enumerate(B):
                    m, d = a["sp"]["level"], a["sp"]["sd"]
                    g = dict(row=j // 3 + 1, col=j % 3 + 1)
                    f.add_scatter(x=m, y=d, mode="markers", marker=dict(size=9, color=pl.main()[0], line=dict(color="white", width=1)), showlegend=False, hovertemplate="%{x:.4g}, %{y:.4g}<extra></extra>", **g)
                    b, e = np.polyfit(m, d, 1), np.array([m.min(), m.max()])
                    f.add_scatter(x=e, y=np.polyval(b, e), mode="lines", line=dict(color=pl.main()[2], width=2), showlegend=False, hoverinfo="skip", **g)
                f.update_xaxes(title_text="Mean of the original series", row=nr)
                f.update_yaxes(title_text="Spread", col=1)
                R.fig(pl.finish(f, 90 + 230 * nr, False, False), f"{s}: spread of each block against its level", "A flat line: the form has made the changes even.")
    with t[4]:
        show_tests(R, [(lab(a), b, a["t"]) for a in O for b in (a["adf"], a["kp"])], "Unit-root and stationarity tests of every form", "Null of ADF: unit root. Null of KPSS: stationary. Lags by the Akaike criterion. A series can have a unit root in levels and none in logarithms, or the reverse: the page Levels or logs has formal tests.")
        k = list(dict.fromkeys(a["op"] for a in O))
        S = list(dict.fromkeys(a["s"] for a in O))
        if len(O) > 1:
            Z = np.full((len(S), len(k)), np.nan)
            for a in O:
                Z[S.index(a["s"]), k.index(a["op"])] = a["adf"]["p"]
            R.fig(pl.heat(Z, [TAG[a] for a in k], S, "p-value", 0, 1), "ADF p-values by series and form", "Dark cells reject the unit root.")
        for s in S:
            A = [a for a in O if a["s"] == s]
            m = min(24, min(len(a["y"]) for a in A) // 3)
            f = pl.grid(int(np.ceil(len(A) / 3)), min(3, len(A)), [TAG[a["op"]] for a in A])
            for j, a in enumerate(A):
                g = dict(row=j // 3 + 1, col=j % 3 + 1)
                f.add_bar(x=np.arange(1, m + 1), y=desc.acf(a["y"], m)[0], marker_color=pl.main()[0], showlegend=False, hovertemplate="lag %{x}: %{y:.3f}<extra></extra>", **g)
                for e in (1.96, -1.96):
                    f.add_hline(y=e / np.sqrt(len(a["y"])), line=dict(color=pl.main()[2], width=1.2, dash="dash"), **g)
            f.update_xaxes(title_text="Lag", row=int(np.ceil(len(A) / 3)))
            f.update_yaxes(title_text="Autocorrelation", col=1)
            R.fig(pl.finish(f, 90 + 210 * int(np.ceil(len(A) / 3)), False, False), f"{s}: autocorrelations of every form")
    with t[5]:
        _param(R, z["par"], x["m"])
    with t[6]:
        _scale(o, R, p, z['par'])
    with t[7]:
        _allow(R, z["par"])
    with t[8]:
        _curves(o, R, z["par"])
    with t[9]:
        k = [a for a in x["ops"] if a != "lev"]
        R.table(pd.DataFrame([{"Form": FORM[a], "New series z": T.OPS[a][6], "Back to the original": T.OPS[a][7], "What a coefficient β says": T.OPS[a][8]} for a in k]), "How to read the results after each transformation")
        _elastic(o, R, z["par"])
    with t[10]:
        for i, g in ((i, T.G[i]) for i in T.ORDER):
            R.table(pd.DataFrame([{"Transformation": a[1], "Formula": a[6], "Back to the original": a[7] or "–", "The data": T.DOM[a[4]][1] if a[4] else "any value", "Reading": a[8]} for a in T.OPS.values() if a[0] == i]), g)


SCALE = ["std", "stdp", "std2", "rs", "rsn", "rz", "mm", "mm1", "mnn", "mabs"]


def _scale(o, R, p, par):
    """Every way to normalise or standardise, side by side."""
    rows, Z = [], {}
    for e in par:
        for op in SCALE:
            try:
                y, say = T.apply(op, e["x"])
            except ModelError as er:
                rows.append({"Series": e["s"], "Scaling": T.OPS[op][1], "Centre and scale": str(er)})
                continue
            Z[e["s"], op] = y
            rows.append({"Series": e["s"], "Scaling": T.OPS[op][1], "Centre and scale": say, "Mean": cell(y.mean(), 3), "S.D.": cell(y.std(ddof=1), 3), "Median": cell(np.median(y), 3), "IQR": cell(np.subtract(*np.percentile(y, [75, 25])), 3), "Smallest": cell(y.min(), 3), "Largest": cell(y.max(), 3)})
    R.table(pd.DataFrame(rows).fillna(""), "Normalization and standardization of every series", "These changes of centre and scale leave the shape, the autocorrelations, the unit-root tests with a constant and the t statistics of slopes as they are. They change the size of the coefficients.")
    q = []
    for e in par:
        a, b = Z.get((e["s"], "std")), Z.get((e["s"], "rz"))
        if a is not None and b is not None:
            q.append({"Series": e["s"], "Beyond ±3, z-score": int((np.abs(a) > 3).sum()), "Beyond ±3.5, median and MAD": int((np.abs(b) > 3.5).sum()), "Mean less median, in s.d.": cell((e["x"].mean() - np.median(e["x"])) / e["x"].std(ddof=1), 3), "1.4826·MAD ÷ s.d.": cell(1.4826 * np.median(np.abs(e["x"] - np.median(e["x"]))) / e["x"].std(ddof=1), 3)})
    if q:
        R.table(pd.DataFrame(q), "Ordinary or robust?", "When outliers appear only with the median and the MAD, they have hidden themselves by raising the ordinary s.d.: use a robust standardization. A trend also spreads the values; look at the changes as well.")
    op = st.selectbox("Scaling of the figures", SCALE, format_func=lambda a: T.OPS[a][1], key=o.k("w_sc"), persist_state=P)
    N = [e["s"] for e in par if (e["s"], op) in Z]
    if not N:
        return
    f, g = go.Figure(), go.Figure()
    for j, n in enumerate(N):
        t = p.get([n])[1]
        f.add_scatter(x=p.time(t), y=Z[n, op], mode="lines", name=n, line=dict(color=CAT[j % 8], width=2), hovertemplate="%{y:.3f}")
        g.add_box(y=Z[n, op], name=n, marker_color=CAT[j % 8], boxpoints="outliers", showlegend=False)
    f.update_yaxes(title_text="Scaled value")
    g.update_yaxes(title_text="Scaled value")
    R.fig(pl.finish(f, 420, True), f"All series on one scale. {T.OPS[op][1]}")
    R.fig(pl.finish(g, 380, False, False), f"Distribution of the scaled series. {T.OPS[op][1]}")


def _param(R, par, m):
    f3 = lambda a: cell(a, 3) if np.isfinite(a) else "∞"
    rows = []
    for e in par:
        for fam in ("bc", "yj", "ihs"):
            q = e[fam]
            if q is None:
                continue
            T_ = {a: (s, pv) for a, s, pv in q["tests"]}
            c = lambda a: f"{T_[a][0]:.2f}{star(T_[a][1])}" if a in T_ else ""
            near = "" if fam == "ihs" else next((n for a, n in ((1., "the level"), (0., "the logarithm" if fam == "bc" else "a logarithm"), (.5, "the square root"), (-1., "the reciprocal")) if q["lo"] <= a <= q["hi"]), "none of the usual powers")
            rows.append({"Series": e["s"], "Transformation": SHOW[fam], "Estimate": f"{q['par']:.4g}" if fam == "ihs" else cell(q["par"], 3), "95% interval": f"[{q['lo']:.3g}, {q['hi']:.3g}]".replace("inf", "∞") if fam == "ihs" else f"[{f3(q['lo'])}, {f3(q['hi'])}]", "LR, λ = 1": c(1.), "LR, λ = 0.5": c(.5), "LR, λ or θ = 0": c(0.), "LR, λ = −1": c(-1.), "Inside the interval": near or ("linear" if q["lo"] <= 0 else "not linear")})
        if e["g"]:
            rows.append({"Series": e["s"], "Transformation": "Box-Cox λ, Guerrero", "Estimate": cell(e["g"]["par"], 3), "95% interval": "", "LR, λ = 1": "", "LR, λ = 0.5": "", "LR, λ or θ = 0": "", "LR, λ = −1": "", "Inside the interval": ""})
    R.table(pd.DataFrame(rows), "Which power, which scale?", f"{STAR} Likelihood-ratio tests, χ²(1). Model: {T.RT[m].lower()}. λ = 1 is the level, 0.5 the square root, 0 the logarithm, −1 the reciprocal. θ = 0 is the level; a large θ is close to a logarithm. Use the usual form when it lies inside the interval: it is easier to read.")
    for fam in ("bc", "yj"):
        A = [e for e in par if e[fam]]
        if A:
            f = pl.grid(int(np.ceil(len(A) / 3)), min(3, len(A)), [e["s"] for e in A])
            for j, e in enumerate(A):
                q, g = e[fam], dict(row=j // 3 + 1, col=j % 3 + 1)
                ok = q["path"] > -40
                f.add_scatter(x=q["grid"][ok], y=q["path"][ok], mode="lines", line=dict(color=pl.main()[0], width=2.4), showlegend=False, hovertemplate="λ %{x:.2f}: %{y:.2f}<extra></extra>", **g)
                f.add_vrect(x0=q["lo"], x1=q["hi"], fillcolor=pl.main()[1], line_width=0, opacity=.6, **g)
                f.add_hline(y=-stats.chi2.ppf(.95, 1) / 2, line=dict(color=pl.main()[2], width=1.3, dash="dash"), **g)
                f.add_vline(x=q["par"], line=dict(color=pl.main()[2], width=1.6), **g)
            f.update_xaxes(title_text="λ")
            f.update_yaxes(title_text="Log-likelihood less its maximum", col=1)
            R.fig(pl.finish(f, 90 + 270 * int(np.ceil(len(A) / 3)), False, False), f"Profile of the likelihood: {SHOW[fam]}", "Shaded: 95% interval. Line: estimate.")
    f = pl.grid(int(np.ceil(len(par) / 3)), min(3, len(par)), [e["s"] for e in par])
    for j, e in enumerate(par):
        q, g = e["ihs"], dict(row=j // 3 + 1, col=j % 3 + 1)
        ok = q["path"] > -40
        f.add_scatter(x=q["grid"][ok], y=q["path"][ok], mode="lines", line=dict(color=pl.main()[0], width=2.4), showlegend=False, hovertemplate="θ %{x:.3g}: %{y:.2f}<extra></extra>", **g)
        f.add_hline(y=-stats.chi2.ppf(.95, 1) / 2, line=dict(color=pl.main()[2], width=1.3, dash="dash"), **g)
    f.update_xaxes(type="log", title_text="θ (log scale)")
    f.update_yaxes(title_text="Log-likelihood less its maximum", col=1)
    R.fig(pl.finish(f, 90 + 270 * int(np.ceil(len(par) / 3)), False, False), "Profile of the likelihood: scale θ of the inverse hyperbolic sine", "A profile that stays flat on the left cannot tell the curve from the level; flat on the right, not from a logarithm.")
    A = [e for e in par if e["g"]]
    if A:
        R.fig(pl.panels([e["g"]["grid"] for e in A], [e["g"]["path"] for e in A], [f"{e['s']}: λ = {e['g']['par']:.2f}" for e in A], "Coefficient of variation", "λ", zero=False), "Guerrero's criterion", "The best power has the lowest value.")


def _allow(R, par):
    R.table(pd.DataFrame([{"Series": e["s"], "Smallest": cell(e["x"].min(), 4), "Largest": cell(e["x"].max(), 4), "Zeros": int((e["x"] == 0).sum()), "Negative values": int((e["x"] < 0).sum()),
                           "Advice": "Logarithms are possible." if (e["x"] > 0).all() else "Zeros: ln(1 + x) or asinh depend on the unit; symmetric changes and square roots do not need a constant." if (e["x"] >= 0).all() else "Negative values: changes, asinh, cube root, signed logarithm or Yeo-Johnson."} for e in par]), "Range of the series",
            "With zeros, the size of an effect after ln(1 + x) or asinh depends on the unit of measurement (Chen and Roth 2024). Try several units and report them.")
    k = [a for a, b in T.OPS.items() if b[4] and b[4] not in ("posboth", "plusc")]
    Z = [[100 * (1 - T.allowed(e["x"], a, 100. if e["x"].max() > 1 else 1.) / len(e["x"])) for a in k] for e in par]
    R.fig(pl.heat(np.array(Z).T, [e["s"] for e in par], [T.OPS[a][1] for a in k], "% of the periods", 0, 100, fmt=".0f"), "Periods that each transformation accepts, %", "The other transformations accept every value. Shares: read as per cent when a value is above one.")


def _curves(o, R, par):
    s = st.selectbox("Series for the curves", [e["s"] for e in par], key=o.k("w_cv"), persist_state=P)
    x = next(e for e in par if e["s"] == s)["x"]
    g = np.linspace(x.min(), x.max(), 241)
    f = go.Figure()
    k = [a for a in ("lev", "sqrt", "ln", "asinh", "cbrt", "slog", "inv") if T.allowed(x, a) == 0]
    n = 0
    for a in k:
        y = g if a == "lev" else T.apply(a, g)[0]
        if np.ptp(y) > 0:
            y = (y - y[0]) / (y[-1] - y[0])
            f.add_scatter(x=g, y=y, mode="lines", name=TAG[a], line=dict(color=CAT[n % 8], width=2.2), hovertemplate="%{y:.3f}")
            n += 1
    f.update_xaxes(title_text=s)
    f.update_yaxes(title_text="From the smallest (0) to the largest value (1)")
    R.fig(pl.finish(f, 420, True), f"How each transformation bends {s}", "A curve above the diagonal squeezes large values together and spreads small ones.")
    m = max(np.abs(x).max(), 1e-12)
    g = np.linspace(-m, m, 401)
    f = go.Figure()
    for j, th in enumerate((.1 / m, 1 / m, 5 / m, 50 / m)):
        y = T.ihs(g, th)
        f.add_scatter(x=g, y=y / y[-1], mode="lines", name=f"θ = {th:.3g}", line=dict(color=CAT[j], width=2.2), hovertemplate="%{y:.3f}")
    f.update_xaxes(title_text=s)
    f.update_yaxes(title_text="asinh(θx)/θ, largest value = 1")
    R.fig(pl.finish(f, 380, True), "Inverse hyperbolic sine for several scales", "A small θ gives a straight line, a large one a logarithm on each side of zero.")


def _elastic(o, R, par):
    st.markdown("**Elasticities after the inverse hyperbolic sine**")
    s = st.selectbox("Series", [e["s"] for e in par], key=o.k("w_el"), persist_state=P)
    x = next(e for e in par if e["s"] == s)["x"]
    q = np.quantile(np.abs(x), [.05, .25, .5, .75, .95])
    a = np.where(q > 0, q / np.sqrt(q ** 2 + 1), 0)
    R.table(pd.DataFrame([{"Quantile of |x|": f"{int(100 * u)}%", "|x|": cell(b, 4), "Regressor: elasticity ÷ β": cell(c, 4), "Dependent: elasticity ÷ β": cell(1 / c, 4) if c > 0 else "∞"} for u, b, c in zip((.05, .25, .5, .75, .95), q, a)]), f"{s}: from the coefficient to the elasticity, θ = 1",
            "Regressor, with y in logarithms: elasticity = β·x/√(x² + 1). Dependent, with the regressor in logarithms: β·√(y² + 1)/y. Factors near one mean that β can be read as an elasticity (Bellemare and Wichman 2020).")
    g = np.geomspace(.05, 100, 200)
    f = pl.lines(g, [g / np.sqrt(g ** 2 + 1)], ["x/√(x² + 1)"], "Elasticity ÷ β", "|x|")
    f.update_xaxes(type="log")
    f.add_hline(y=1, line=dict(color=pl.main()[2], width=1.3, dash="dash"))
    R.fig(f, "When does asinh behave like a logarithm?", "Above about 10 the factor is 0.995 or more. Below one, β is not an elasticity.")
