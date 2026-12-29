"""Residuals of a system of equations: bootstrap tests of the whole system, and every test and figure for one equation."""
import numpy as np
import pandas as pd
import streamlit as st
from engine import diag as G, lsq, sysboot as SB
from engine.base import ModelError
from ui import plots as pl
from ui.colors import CAT
from ui.report import cell, pval
from . import diagtabs as dg
from .common import draws_fig, star


@st.cache_data(show_spinner="Making the samples and testing each one.", max_entries=12)
def _run(_M, sig, p, less, B, draw, seed, _X):
    return SB.run(_M, p, less, B, draw, seed, _X)


@st.cache_data(show_spinner="Making the samples and testing each one.", max_entries=12)
def _one(_E, sig, B, seed):
    return G.bootdiag(_E, B=B, seed=seed)


def system(R, M, p, N, less, X=None):
    """Bootstrap version of the tests of the system. M: an estimated system with simulate()."""
    c = st.columns([2.2, 1, 1.9, 1])
    on = c[0].toggle("Bootstrap the tests of the system", False, key=f"{R.key}_sysb", help="Samples made by the estimated system, estimated and tested again. The p-values keep their level in short samples and with many lags.")
    if not on:
        return
    B = c[1].number_input("Replications", 99, 1999, 199, 100, key=f"{R.key}_sysB")
    dr = c[2].selectbox("Errors of the samples", list(SB.DRAW), format_func=SB.DRAW.get, key=f"{R.key}_sysd", help="Suited to each test: wild for serial correlation, resampled for constant variance, normal for normality.")
    sd = c[3].number_input("Random seed", 0, 10 ** 6, 1, key=f"{R.key}_syss")
    try:
        Q = _run(M, (M.E.shape, float((M.E ** 2).sum()), float(M.E[0, 0])), p, less, int(B), dr, int(sd), X)
    except ModelError as e:
        st.info(str(e))
        return
    k = len(N)
    for q in Q:
        if "equation" in q["name"]:
            q["name"] = "Durbin-Watson, distance from 2: " + N[int(q["name"].split()[-1]) - 1]
    lab = {"wild": "wild", "iid": "resampled", "normal": "normal"}
    R.table(pd.DataFrame([{"Test": q["name"], "Statistic": cell(q["stat"], 3) + star(q["p"]), "Bootstrap p": pval(q["p"]), "10%": cell(q["cv"][0], 3), "5%": cell(q["cv"][1], 3), "1%": cell(q["cv"][2], 3), "Errors": lab[q["draw"]], "At 5%": "Problem" if q["p"] < .05 else "Passed", "Null hypothesis": q["null"]} for q in Q]), "Bootstrap tests of the residuals of the system", dg.RJ,
            numbers=pd.DataFrame([{a: b for a, b in q.items() if a not in ("cv", "draws")} for q in Q]))
    R.fig(dg.pfig([q["name"] for q in Q], [("Bootstrap", [q["p"] for q in Q], pl.main()[0])]), "Bootstrap p-values of the system", "Shaded: below 5%.")
    w = [next((q for q in Q if a in q["name"]), None) for a in ("LM", "Portmanteau", "ARCH", "Jarque")]
    R.fig(draws_fig([(q["name"].split(",")[0].replace(": LM", "") if len(q["name"]) > 34 else q["name"], q["draws"], q["stat"], q["cv"][1]) for q in w if q]), "Bootstrap distributions, system")


def equation(R, Y, X, names, N, p, tm, y0=None, own=None):
    """Every test and figure for the residuals of one equation. Y (n, k), X (n, q); own(j): column of X -> lag, for the lags of its own variable."""
    st.markdown("**One equation in detail**")
    c = st.columns([1.7, 2, 1, 1])
    j = N.index(c[0].selectbox("Equation", N, key=f"{R.key}_eqj"))
    m = lsq.LS(Y[:, j], X, list(names))
    B = None
    if c[1].toggle("Bootstrap the tests of this equation", False, key=f"{R.key}_eqb", help="45 tests. The other series and their lags are kept, the lags of the dependent variable follow each sample."):
        r = c[2].number_input("Replications ", 99, 4999, 199, 100, key=f"{R.key}_eqB")
        s = c[3].number_input("Random seed ", 0, 10 ** 6, 1, key=f"{R.key}_eqs")
        E = G.plain(m, () if y0 is None else y0[:, j], own(j) if own else None)
        B = _one(E, (*dg.sig(m), j), int(r), int(s))
    dg.tabs(R, m, p, tm, B, key="_eq", off="Switch on “Bootstrap the tests of this equation” above.")


def full(R, M, p, tm, N, less, X=None, Y=None, names=None):
    """Both parts for a vector autoregression in levels (engine.vsys.Var) or an error-correction system."""
    from engine import vsys as V
    from . import vt1
    system(R, M, M.p, N, less, X)
    vt1.block(R, M, p, N, X)
    k = len(N)
    if isinstance(M, V.Var):
        nm = [f"Fixed {i + 1}" if np.ptp(M.D[M.p:, i]) else "Constant" for i in range(M.nd)] + [f"{a}(-{l})" for l in range(1, M.p + 1) for a in N]
        equation(R, M.Y, M.X, nm, N, p, tm, M.Z[:M.p], lambda j: {M.nd + (l - 1) * k + j: l for l in range(1, M.p + 1)})
    elif X is not None:
        d = np.diff(M.Z, axis=0)[M.p - 1:]
        v = np.asarray(X, float)
        s = np.flatnonzero(np.ptp(v, 0) + np.abs(v).max(0) > 0)
        r = M.r
        nm = [f"Relation {i + 1}(-1)" for i in range(r)] + [f"Fixed {i + 1}" if np.ptp(M.U[:, i]) else "Constant" for i in range(M.nz)] + [f"Δ{a}(-{l})" for l in range(1, M.p) for a in N]
        equation(R, d, v[:, s], [nm[i] if i < len(nm) else f"x{i}" for i in s], N, p, tm)


@st.cache_data(show_spinner="Making the samples and testing each one.", max_entries=12)
def _boot(_f, sig):
    return _f()


def reg(R, m, p, tm, E=None, key="one", note="", extra=None):
    """Every test and figure for one regression, with a switch for the bootstrap inside the tab. E: what the bootstrap needs (engine.diag.eq or plain)."""
    c = st.columns([2.6, 1, 1, 1.6])
    B = None
    if c[0].toggle("Bootstrap these tests", False, key=f"{R.key}_{key}b", help="45 tests compared with samples made from the estimated equation."):
        r = c[1].number_input("Replications  ", 99, 4999, 199, 100, key=f"{R.key}_{key}B")
        s = c[2].number_input("Random seed  ", 0, 10 ** 6, 1, key=f"{R.key}_{key}s")
        try:
            B = _one(E or G.plain(m), (*dg.sig(m), key), int(r), int(s))
        except ModelError as e:
            st.info(str(e))
    if note:
        st.caption(note)
    dg.tabs(R, m, p, tm, B, extra, key="_" + key, off="Switch on “Bootstrap these tests” above.")


def deviations(R, e, p, t, name="the relation", key="dev"):
    """Deviations from a long-run relation: they may be autocorrelated, so what is tested are the errors of their autoregression."""
    e, t = np.asarray(e, float), np.asarray(t)
    ok = np.isfinite(e)
    e, t = e[ok], t[ok]
    n = len(e)
    if n < 20:
        return
    st.markdown("**Tests of the deviations**")
    top = min(12, n // 6)
    ic = []
    for l in range(1, top + 1):
        Z = np.column_stack([np.ones(n - top)] + [e[top - j:n - j] for j in range(1, l + 1)])
        u = e[top:] - Z @ np.linalg.lstsq(Z, e[top:], rcond=None)[0]
        ic.append(np.log(u @ u / len(u)) + np.log(len(u)) * (l + 1) / len(u))
    c = st.columns([1, 3])
    l = int(c[0].number_input("Lags of the deviations", 1, top, int(np.argmin(ic)) + 1, key=f"{R.key}_{key}l", help="The smallest Schwarz criterion is proposed."))
    Z = np.column_stack([np.ones(n - l)] + [e[l - j:n - j] for j in range(1, l + 1)])
    m = lsq.LS(e[l:], Z, ["Constant"] + [f"Deviation(-{j})" for j in range(1, l + 1)])
    r = m.b[1:]
    s = float(r.sum())
    h = 1.
    H, w = 0, np.r_[1., np.zeros(l - 1)]
    while abs(h) > .5 and H < 1000 and s < 1:
        w = np.r_[r @ w, w[:-1]]
        h, H = w[0], H + 1
    R.table(pd.DataFrame([{"Deviations from": name, "Lags": l, "Sum of the autoregressive coefficients": s, "Periods until half is gone": str(H) if s < 1 and H < 1000 else "never", "Standard deviation": float(e.std(ddof=1)), "Standard error of the autoregression": float(np.sqrt(m.s2)), "Times the mean is crossed": int((np.diff(np.sign(e - e.mean())) != 0).sum())}]), "Persistence of the deviations")
    reg(R, m, p, t[l:], G.plain(m, e[:l], {j: j for j in range(1, l + 1)}), key, "Deviations from a long-run relation are usually autocorrelated and the estimators allow for it. The tests below look at the errors of the autoregression of the deviations.")


def quantile(R, Z, taus, B, U, L=4, key="qw"):
    """Bootstrap of the tests at each quantile."""
    c = st.columns([2.6, 1, 1, 1.6])
    if not c[0].toggle("Bootstrap the tests at each quantile", False, key=f"{R.key}_{key}b", help="Wild bootstrap made for quantile regressions: the size of every residual is kept and its side is drawn again."):
        return
    n = int(c[1].number_input("Replications  ", 99, 1999, 199, 100, key=f"{R.key}_{key}B"))
    s = int(c[2].number_input("Random seed  ", 0, 10 ** 6, 1, key=f"{R.key}_{key}s"))
    Z, U, B = (np.asarray(a, float) for a in (Z, U, B))
    nm, S, P, D = _boot(lambda: SB.quantile(Z, np.asarray(taus, float), B, U, L, n, s), (Z.shape, float(np.abs(U).sum()), float(np.abs(B).sum()), tuple(taus), L, n, s))
    q = [f"τ = {a:g}" for a in taus]
    g = max(1, int(np.ceil(len(q) / 5)))
    for k, ix in enumerate(np.array_split(np.arange(len(q)), g)):
        R.table(pd.DataFrame([{"Test": a, **{q[i]: f"{cell(S[i, j], 3)}{star(P[i, j])} ({pval(P[i, j])})" for i in ix}} for j, a in enumerate(nm)]), "Bootstrap tests at each quantile" + (f", part {k + 1}" if g > 1 else ""), "Wild bootstrap of Feng, He and Hu (2011), regressors kept. Bootstrap p-values in parentheses. " + dg.RJ if k == g - 1 else "",
                numbers=pd.DataFrame([{"Test": a, **{f"{q[i]}{w}": V[i, j] for i in ix for w, V in ((" statistic", S), (" p", P))}} for j, a in enumerate(nm)]))
    R.fig(pl.heat(P.T, [f"{a:g}" for a in taus], nm, "p-value", 0, .2, xtitle="Quantile", height=130 + 34 * len(nm)), "Bootstrap p-values at each quantile", "The colour scale stops at 0.20.")
    i = len(q) // 2
    R.fig(draws_fig([(a.split(",")[0].split(" (")[0], D[:, i, j], S[i, j], np.nanquantile(D[:, i, j], .95)) for j, a in enumerate(nm)]), f"Bootstrap distributions, quantile {taus[i]:g}")


def _btab(R, Q, title, note, k=3):
    R.table(pd.DataFrame([{"Test": q["name"], "Statistic": cell(q["stat"], k) + star(q["p"]), "Bootstrap p": pval(q["p"]), "10%": cell(q["cv"][0], k), "5%": cell(q["cv"][1], k), "1%": cell(q["cv"][2], k), "At 5%": "Problem" if q["p"] < .05 else "Passed"} for q in Q]), title, note, numbers=pd.DataFrame([{a: b for a, b in q.items() if a not in ("cv", "draws")} for q in Q]))
    R.fig(dg.pfig([q["name"] for q in Q], [("Bootstrap", [q["p"] for q in Q], pl.main()[0])]), title.split(",")[0] + ": p-values", "Shaded: below 5%.")


def garch(R, g, lags):
    c = st.columns([2.4, 1, 2, 1])
    if not c[0].toggle("Bootstrap the residual tests", False, key=f"{R.key}_gb", help="Samples made by the estimated model; each one is estimated and tested again. The p-values then include the effect of the estimation."):
        return
    n = int(c[1].number_input("Replications", 99, 999, 199, 100, key=f"{R.key}_gB"))
    d = c[2].selectbox("Errors of the samples", ["both", "res", "par"], format_func={"both": "Suited to each test", "res": "Standardized residuals, at random", "par": "Drawn from the distribution of the model"}.get, key=f"{R.key}_gd")
    s = int(c[3].number_input("Random seed", 0, 10 ** 6, 1, key=f"{R.key}_gs"))
    try:
        Q, bad = _boot(lambda: SB.garch(g, n, s, d, tuple(lags)), (g.model, g.dist, g.n, float(g.ll), g.p, g.q, g.ar, g.ma, tuple(lags), n, d, s))
    except ModelError as e:
        st.info(str(e))
        return
    _btab(R, Q, "Bootstrap tests of the volatility model", dg.RJ + (f" {bad} samples could not be estimated." if bad else ""))
    w = [next((q for q in Q if a in q["name"]), None) for a in ("Serial", "ARCH left", "joint", "Nyblom", "Kolmogorov")]
    R.fig(draws_fig([(q["name"].split(",")[0].split(" (")[0], q["draws"], q["stat"], q["cv"][1]) for q in w if q]), "Bootstrap distributions, volatility model")


def portfolio(R, u, lags):
    c = st.columns([2.6, 1, 1, 1.6])
    if not c[0].toggle("Bootstrap the tests of all the series together", False, key=f"{R.key}_mb", help="The residuals are put in random order, so nothing depends on the past. The model is not estimated again."):
        return
    n = int(c[1].number_input("Replications", 99, 4999, 499, 100, key=f"{R.key}_mB"))
    s = int(c[2].number_input("Random seed", 0, 10 ** 6, 1, key=f"{R.key}_ms"))
    Q = _boot(lambda: SB.portfolio(u, lags, n, s), (u.shape, float(np.abs(u).sum()), tuple(lags), n, s))
    _btab(R, Q, "Bootstrap portmanteau tests, all the series together", "Residuals in random order: valid for errors that are not normal. The effect of the estimation is not included. " + dg.RJ)
    R.fig(draws_fig([(q["name"], q["draws"], q["stat"], q["cv"][1]) for q in Q][:6]), "Bootstrap distributions, all the series together")
