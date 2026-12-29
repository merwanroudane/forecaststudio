"""Tests under changing variances: rank of the system, autocorrelation and ARCH of all the equations together, with bootstrap p-values."""
import numpy as np
import pandas as pd
import streamlit as st
from engine import post as PE, varx as X, vsys as V, vtests as T
from engine.base import CHI2, ModelError
from ui import plots as pl
from ui.colors import CAT
from ui.kit import Opt, header, panel, report, run
from ui.report import cell, pval
from . import diagtabs as dg
from .common import draws_fig, star
from .regkit import HOW, STARS, data, fixed, order
from .var1 import LG, lagtable, picklag

S_ = "session"
DES = {"rec": "Built period by period", "fix": "Regressors kept"}


@st.cache_data(show_spinner="Making the samples and testing each one.", max_entries=16)
def _auto(_M, sig, h, dist, des, B, seed, _X):
    return T.autoboot(_M, h, dist, des, B, seed, _X)


@st.cache_data(show_spinner="Making the samples and testing each one.", max_entries=16)
def _arch(_E, _X, sig, h, B, dist, nu, skew, seed):
    return T.arch(_E, _X, h, B, dist, nu, skew, seed)


def _sig(E):
    return E.shape, float((E ** 2).sum()), float(E[0, 0]), float(E[-1, -1])


def auto(R, N, h, z):
    """Tables and figures of the autocorrelation tests."""
    nm = list(T.HC.values())
    pc = CHI2.sf(z["stat"], z["df"])
    s = f"Lags 1 to {h}" if h > 1 else "Lag 1"
    R.table(pd.DataFrame([{"Covariance of the errors": a, "Statistic": cell(z["stat"][i], 3) + star(z["p"][i]), f"χ²({z['df']}) p": pval(pc[i]), "Bootstrap p": pval(z["p"][i]), "Bootstrap 5% value": cell(z["cv"][1, i], 3), "At 5%": "Problem" if z["p"][i] < .05 else "Passed"} for i, a in enumerate(nm)]),
            f"No autocorrelation in the system, {s.lower()}", STARS + " Stars follow the bootstrap. The first line assumes a constant variance and rejects too often when the variance changes. HC0 to HC3 allow for any change of the variance; HC2 and HC3 weigh periods with unusual regressors.",
            numbers=pd.DataFrame({"Covariance": nm, "Statistic": z["stat"], "p-value": pc, "Bootstrap p-value": z["p"]}))
    U, pu = z["uni"], z["pu"]
    R.table(pd.DataFrame([{"Equation": N[j], **{a.replace("Robust, ", ""): f"{cell(U[j, i], 2)}{star(pu[j, i])} ({pval(pu[j, i])})" for i, a in enumerate(nm)}} for j in range(len(N))]), "The same, equation by equation", f"χ²({h}) in long samples. Bootstrap p-values in parentheses.",
            numbers=pd.DataFrame([{"Equation": N[j], **{f"{a} {w}": Q[j, i] for i, a in enumerate(nm) for w, Q in (("statistic", U), ("bootstrap p", pu))}} for j in range(len(N))]))
    R.fig(dg.pfig(nm + N, [("χ²", list(pc) + list(CHI2.sf(U[:, 4], h)), pl.main()[2]), ("Bootstrap", list(z["p"]) + list(pu[:, 4]), pl.main()[0])]), "p-values of the autocorrelation tests", "The system with each covariance, then each equation with HC3. Shaded: below 5%.")
    R.fig(draws_fig([(a, z["draws"][:, i], z["stat"][i], z["cv"][1, i]) for i, a in enumerate(nm)]), "Bootstrap distributions of the autocorrelation tests")


def arch(R, N, h, z):
    d = z["rows"]
    k = len(N)
    s = f"lags 1 to {h}" if h > 1 else "lag 1"
    R.table(pd.DataFrame([{"Test": q["name"], "Statistic": (cell(q["stat"], 3) if np.isfinite(q["stat"]) else "too short a sample") + star(q["pb"]), "Distribution": f"χ²({q['df']})" if q["df"] else "simulated", "p-value": pval(q["p"]) if np.isfinite(q["p"]) else "", "Simulated p": pval(q["pb"]) if np.isfinite(q["pb"]) else "", "Simulated 5% value": cell(q["cv"][1], 3), "At 5%": "" if not np.isfinite(q["pb"]) else "Problem" if q["pb"] < .05 else "Passed"} for q in d]), f"No ARCH in the system, {s}",
            STARS + " Stars follow the simulated p-values. The first statistic is one minus the smallest p-value of the single tests, so it lies between 0 and 1. The second looks at the variances only. The third looks at all variances and covariances and needs a long sample.",
            numbers=pd.DataFrame([{a: b for a, b in q.items() if a not in ("cv", "draws")} for q in d]))
    R.table(pd.DataFrame([{"Error": f"{i + 1}: {N[i]}" + (f", less what {', '.join(N[:i])} explain{'s' if i == 1 else ''}" if i else ""), "LM statistic": cell(q["stat"], 3) + star(q["pb"]), f"χ²({h}) p": pval(q["p"]), "Simulated p": pval(q["pb"])} for i, q in enumerate(z["one"])]), "Uncorrelated errors, one by one", "The errors are first made uncorrelated in the order of the series (Cholesky).", numbers=pd.DataFrame(z["one"]).assign(Error=N))
    R.fig(draws_fig([(q["name"].split(":")[0] if ":" in q["name"] else "All variances and covariances", q["draws"], q["stat"], q["cv"][1]) for q in d if np.isfinite(q["stat"])], lab="Simulated statistics"), "Simulated distributions of the ARCH tests")
    W = z["W"]
    n = len(W)
    H = min(20, n // 4)
    A = np.array([[np.corrcoef(W[j:, i] ** 2, W[:n - j, i] ** 2)[0, 1] for j in range(1, H + 1)] for i in range(k)])
    R.fig(pl.heat(A, list(range(1, H + 1)), N, "Autocorrelation", mid=0, text=H <= 12, xtitle="Lag"), "Autocorrelations of the squared uncorrelated errors", f"Values above {1.96 / np.sqrt(n):.2f} are unusual.")


def block(R, M, p, N, X_=None, key="vt"):
    """Both families of tests under the results of any system."""
    X_ = M.X if X_ is None else X_
    E = M.E
    n, k = E.shape
    top = max(1, min(24, int((n - X_.shape[1]) / k / 2)))
    st.markdown("**Tests that allow for changing variances, and tests for ARCH in the whole system**")
    c = st.columns([2.4, .9, 1.5, 1.6, 1])
    if c[0].toggle("Autocorrelation, robust to changing variances", False, key=f"{R.key}_{key}a", help="Lagrange multiplier tests with four robust covariances and a wild bootstrap (Ahlgren and Catani 2017)."):
        h = c[1].number_input("Lags ", 1, top, min(4, top), key=f"{R.key}_{key}h")
        di = c[2].selectbox("Random weights", list(T.WILD), format_func=T.WILD.get, key=f"{R.key}_{key}w")
        de = c[3].selectbox("Samples", list(DES), format_func=DES.get, key=f"{R.key}_{key}d")
        B = c[4].number_input("Replications ", 99, 9999, 399, 100, key=f"{R.key}_{key}B")
        try:
            auto(R, N, int(h), _auto(M, (_sig(E), X_.shape), int(h), di, de, int(B), 1, X_))
        except ModelError as e:
            st.info(str(e))
    c = st.columns([2.4, .9, 1.5, .8, .8, 1])
    if c[0].toggle("ARCH in all the equations together", False, key=f"{R.key}_{key}r", help="Catani and Ahlgren (2017), Eklund and Teräsvirta (2007), and ARCH in all variances and covariances, with simulated p-values."):
        h = c[1].number_input("Lags  ", 1, 24, 2, key=f"{R.key}_{key}g")
        di = c[2].selectbox("Errors of the samples", list(T.ERR), format_func=T.ERR.get, key=f"{R.key}_{key}e")
        nu = c[3].number_input("Degrees of freedom", 3., 100., 5., key=f"{R.key}_{key}n", disabled=di != "t")
        sk = c[4].number_input("Skewness", -10., 10., 0., key=f"{R.key}_{key}s", disabled=di != "t", help="Parameter of the skewed Student distribution. Zero: symmetric.")
        B = c[5].number_input("Replications  ", 99, 9999, 499, 100, key=f"{R.key}_{key}C")
        arch(R, N, int(h), _arch(E, X_, (_sig(E), X_.shape), int(h), int(B), di, float(nu), float(sk), 1))


# ================================================================ the page
def page_vtests():
    header("Systems whose variance changes", "electric_bolt", "Calm and turbulent periods mislead the usual tests of a system. This page repeats the three questions that matter with methods that stay valid: how many long-run relations, are the errors autocorrelated, is there ARCH?",
           "Cavaliere, Rahbek and Taylor (2012, 2014); Ahlgren and Catani (2017); Catani and Ahlgren (2017); Eklund and Teräsvirta (2007); Hafner and Herwartz (2009)", "VARtests: cointBootTest, ACtest, wildBoot, archBootTest")
    p = panel()
    o = Opt("vtst", p)
    with st.container(border=True, key="opt_vtst"):
        c = st.columns([3, 1.7, 1.5, 1])
        vs = o.multi(c[0], "vars", "Series of the system, in order", p.vars, p.vars[:3], mx=8)
        o.sel(c[1], "how", "Series enter as", HOW)
        a = o.sel(c[2], "ic", "Lags by", LG)
        o.int(c[3], "k", "Lags" if a == "typed" else "Largest lag", 2 if a == "typed" else min(8, max(2, len(p.df) // 30)), 1, 24)
        if len(vs) < 2:
            st.warning("Choose at least two series.")
            st.stop()
        st.markdown("**Number of long-run relations**")
        c = st.columns([2.6, 2.4, 1, 1])
        o.sel(c[0], "case", "Deterministic terms", X.CASES, index=2)
        o.multi(c[1], "kinds", "Bootstrap of the errors", list(X.BOOT), ["iid", "rade"], names=X.BOOT, help="The wild versions keep the periods of high and low variance where they were.")
        o.int(c[2], "B", "Samples", 399, 99, 9999, step=100)
        o.int(c[3], "seed", "Random seed", 1, 0, 10 ** 6)
        st.markdown("**Autocorrelation and ARCH**")
        c = st.columns([1.1, 1.6, 1.6, 1.1, 1.7, .9, .9])
        o.int(c[0], "h", "Lags of autocorrelation", 4, 1, 24)
        o.sel(c[1], "w", "Random weights", T.WILD)
        o.sel(c[2], "des", "Samples of the test", DES)
        o.int(c[3], "ha", "Lags of ARCH", 2, 1, 24)
        d = o.sel(c[4], "err", "Errors of the ARCH samples", T.ERR)
        o.num(c[5], "nu", "Degrees of freedom", 5., 3., 100., off=d != "t")
        o.num(c[6], "sk", "Skewness", 0., -10., 10., off=d != "t")
        fixed(o, p, vs, dets=("c", "ct", "n"), label="Constant and trend of the VAR, dummies, seasons")

    def go_(cb):
        x = o.val
        D, t, N, F, Fn = data(p, x, vs, mn=25)
        L = V.order_table(D, x["k"], F)
        kk = picklag(L, x["ic"], x["k"])
        M = V.Var(D, kk, F)
        i = [j for j, a in enumerate(Fn) if a not in ("Constant", "Trend", "Trend²/T")]
        G = F[:, i] if i else None
        c = X.Cond(D, np.zeros((len(D), 0)), kk, kk, x["case"], G, names=N)
        cb(.05)
        J = X.null(len(vs), 0, x["case"], c.nn, 4000)
        z = dict(D=D, t=t, N=N, L=L, kk=kk, M=M, c=c, tab=X.ranktab(c, X.null(len(vs), 0, x["case"], 500, 4000), J), tm=t[kk:], pre=PE.orders(N, D), boot={})
        q = x["kinds"] or ["iid"]
        for g, a in enumerate(q):
            z["boot"][a] = X.bootrank(c, 1, kind=a, B=x["B"], seed=x["seed"], hold=True, cb=lambda v: cb(.1 + .4 * (g + v) / len(q)))
        z["auto"] = T.autoboot(M, x["h"], x["w"], x["des"], x["B"], x["seed"], cb=lambda v: cb(.5 + .35 * v))
        z["arch"] = T.arch(M.E, M.X, x["ha"], x["B"], x["err"], x["nu"], x["sk"], x["seed"], cb=lambda v: cb(.85 + .15 * v))
        z["V"] = moving_var(M.E)
        return z
    r = run(o, go_, "Run the tests")
    if not r:
        return
    z, x = r["out"], r["val"]
    M, N, c = z["M"], z["N"], z["c"]
    k = len(N)
    R = report(o, r, "Systems whose variance changes")
    rk = {a: next((q["r"] for q in b if q["ptrace"] > .05), k) for a, b in z["boot"].items()}
    R.cards({"Periods": str(M.n), "Series": str(k), "Lags": str(z["kk"]), **{f"Relations, {X.BOOT[a].lower()}": str(b) for a, b in rk.items()}, "Autocorrelation, HC3, p": pval(z["auto"]["p"][4]), "ARCH, Catani-Ahlgren, p": pval(z["arch"]["rows"][0]["pb"])})
    W = dict(zip(T_ := ["Number of relations", "Autocorrelation", "ARCH", "Variances over time", "Lags", "Order of integration"], st.tabs(T_)))
    with W["Number of relations"]:
        rows, num = [], []
        for q in z["tab"]:
            j = q["r"]
            rows.append({"Relations at most": j, "Eigenvalue": q["lam"], "Trace": cell(q["trace"], 3), "5% value": q["t5trace"], "p, long sample": pval(q["ptrace"]), "p, this sample size": pval(q["strace"]), **{f"p, {X.BOOT[a].lower()}": pval(b[j]["ptrace"]) + star(b[j]["ptrace"]) for a, b in z["boot"].items()}})
            num.append({"Relations at most": j, "Eigenvalue": q["lam"], "Trace": q["trace"], "Largest eigenvalue": q["max"], "p long": q["ptrace"], "p sample": q["strace"], **{f"p {a}": b[j]["ptrace"] for a, b in z["boot"].items()}})
        R.table(pd.DataFrame(rows), "Trace test", STARS + " Read from the top: the first line that is not rejected gives the number of relations. Under each null the samples are made by the system with that number of relations (Cavaliere, Rahbek and Taylor 2012).", numbers=pd.DataFrame(num))
        R.table(pd.DataFrame([{"Relations at most": q["r"], "Largest eigenvalue": cell(q["max"], 3), "5% value": q["t5max"], "p, long sample": pval(q["pmax"]), "p, this sample size": pval(q["smax"]), **{f"p, {X.BOOT[a].lower()}": pval(b[q["r"]]["pmax"]) + star(b[q["r"]]["pmax"]) for a, b in z["boot"].items()}} for q in z["tab"]]), "Largest-eigenvalue test", STARS)
        if len(set(rk.values())) > 1:
            R.note("The bootstraps do not agree. When the variance changes over time, trust the wild versions.", "warning")
        big = [q["root"] for b in z["boot"].values() for q in b if q["root"] > 1 + 1e-6]
        if big:
            R.note(f"The system estimated under one of the nulls has a root outside the unit circle ({max(big):.3f}), so its samples explode slowly. Read that line with care.", "warning")
        for a, b in z["boot"].items():
            R.fig(draws_fig([(f"At most {q['r']}", q["draws"], c.trace[q["r"]], q["cvtrace"][1]) for q in b if len(q["draws"])]), f"Bootstrap distributions of the trace: {X.BOOT[a].lower()}")
        R.fig(dg.pfig([f"At most {j}" for j in range(k)], [("This sample size", [q["strace"] for q in z["tab"]], pl.INK)] + [(X.BOOT[a], [q["ptrace"] for q in b], CAT[g % len(CAT)]) for g, (a, b) in enumerate(z["boot"].items())]), "p-values of the trace test", "Shaded: below 5%.")
    with W["Autocorrelation"]:
        auto(R, N, x["h"], z["auto"])
    with W["ARCH"]:
        arch(R, N, x["ha"], z["arch"])
    with W["Variances over time"]:
        xt = p.time(z["tm"])
        s, cp = z["V"]
        R.fig(pl.panels(xt, [s[:, i] for i in range(k)], N, "Standard deviation"), "Local standard deviation of the errors", "Gaussian weights over about a tenth of the sample.", data=pd.DataFrame({"Period": [p.tlab(a) for a in z["tm"]], **{N[i]: s[:, i] for i in range(k)}}))
        f = pl.lines(xt, [cp[:, i] for i in range(k)], N, "Share of the total")
        f.add_scatter(x=xt, y=np.linspace(0, 1, len(cp)), mode="lines", line=dict(color="#8a7a5c", dash="dash", width=1.5), name="Constant variance")
        R.fig(f, "Variance profile", "Cumulated squared errors. Far from the dashed line: the variance changed for a long time, and the wild bootstrap is needed.")
        R.fig(pl.panels(xt, [M.E[:, i] for i in range(k)], N), "Errors")
    with W["Lags"]:
        lagtable(R, z["L"], range(1, len(z["L"]) + 1), z["kk"])
    with W["Order of integration"]:
        order(R, z, p, N, z["D"], z["t"])
    R.export()


def moving_var(E):
    n = len(E)
    u = np.arange(n)
    w = np.exp(-.5 * ((u[:, None] - u) / max(3., n / 20)) ** 2)
    v = w @ E ** 2 / w.sum(1)[:, None]
    c = np.cumsum(E ** 2, 0)
    return np.sqrt(v), c / c[-1]
