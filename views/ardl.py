"""ARDL models: linear, Fourier, asymmetric, denoised. Shared options and result tabs for the whole family."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from scipy import stats
from engine import ardl as A, ardlx as X, aug as AU, diag as G, lsq, mtn as MT, nk as NK, post as PE
from engine.base import ModelError
from ui import dummy, plots as pl
from ui.colors import CAT
from ui.kit import Opt, advanced, header, panel, report, run
from ui.report import cell, pval
from . import ardlpost as post, diagtabs as dg, nardlx as nx, pre, surf
from .common import star, draws_fig

IC = {"aic": "Akaike (AIC)", "bic": "Schwarz (BIC)", "hq": "Hannan-Quinn (HQ)", "aicc": "Corrected AIC", "r2": "Adjusted R²", "gets": "General to specific"}
VCE = {"ols": "Ordinary", "hc1": "Robust (HC1)", "hc3": "Robust (HC3)", "hac": "Newey-West (HAC)"}
BOOT = {"no": "No bootstrap", "mcn": "McNown, Sam and Goh (2018): one null for the three tests", "bvz": "Bertelli, Vacca and Zoia (2022): each test under its own null", "fixed": "Regressors kept as observed"}
XDGP = {"rw": "Changes only, integrated regressors", "vecm": "Changes and lagged levels"}
FT = {"no": "None", "both": "One frequency, whole or fractional, the best", "int": "One frequency, whole number", "frac": "One frequency, fractional", "cum": "Several whole frequencies (1, 2, ... n)", "cumic": "Several whole frequencies, number chosen", "typed": "Typed frequencies"}
KBY = {"ssr": "Smallest sum of squares, largest lags", "ic": "Best criterion, together with the lags"}
SPLIT = {"zero": "Rises and falls", "mean": "Above and below the average change", "s1": "One estimated threshold", "typed": "Typed thresholds"}
BANDS = {"4": "Quartiles (4 regimes)", "5": "Quintiles (5 regimes)", "3": "Terciles (3 regimes)", "10": "Deciles (10 regimes)", "20": "Percentiles, 5% each (20 regimes)", "n": "Any number of equal bands", "q": "Typed quantiles", "typed": "Typed thresholds", "s1": "One estimated threshold", "s2": "Two estimated thresholds", "s3": "Three estimated thresholds", "s4": "Four estimated thresholds", "zero": "Rises and falls"}
REST = {"no": "None", "lr": "Same long run for all parts", "add": "Same sum of the short run", "pair": "Same short run, lag by lag", "lradd": "Same long run and same short-run sum", "lrpair": "Same long run and short run, lag by lag"}
NAME = {"F": "Joint F test on all lagged levels", "t": "t test on the lagged dependent variable", "Fx": "F test on the lagged levels of the regressors"}
CASES = {k: v for k, v in A.CASES.items()}
RULE = {"ic": "Best criterion", "sc": "Best criterion without serial correlation", "mis": "Fewest failed residual tests, then the criterion"}
CVS = {"auto": "Bootstrap, simulated, then published", "Kripfganz and Schneider (2020), this": "Kripfganz and Schneider (2020), this sample size", "Kripfganz and Schneider (2020), large": "Kripfganz and Schneider (2020), large samples", "Pesaran": "Pesaran, Shin and Smith (2001)", "Narayan": "Narayan (2005)", "Simulated": "Simulated for this sample"}
ST = "***, **, *: significant at 1, 5 and 10%."


# ================================================================ options
def spec(o, p, nx=2, cases=(3, 2, 4, 5, 1), ic="aic", pm=4, qm=4, fixed=True, mx=8, vce=True, typed="1, 1, 1"):
    pm, qm = (min(a, 1 + len(p.df) // 25) for a in (pm, qm))      # short samples: fewer lags
    c = st.columns([1.2, 2.4, 1.7])
    y = o.sel(c[0], "y", "Dependent variable", p.vars)
    pool = [v for v in p.vars if v != y]
    xs = o.multi(c[1], "x", "Regressors with a long-run effect", pool, pool[:nx], mx=mx)
    if not xs:
        st.warning("Choose at least one regressor.")
        st.stop()
    o.multi(c[2], "ln", "Take logarithms of", [y] + xs, [])
    c = st.columns([2.3, 1.5, 1.6, 1, 1])
    o.sel(c[0], "case", "Constant and trend", {k: CASES[k] for k in cases})
    h = lagmode(o, c[1:], [y] + xs, ic, pm, qm, typed)
    if h != "typed":
        with advanced("Limits and rules for the lags"):
            c = st.columns([1.7, 1.7, 1.7])
            w = o.tog(c[0], "lim", "Limits for each variable", False, help="The same number as smallest and largest fixes the lags of that variable.")
            ex = ", ".join(["4"] * (1 + len(xs)))
            o.nums(c[1], "most", "Largest lags: y, then x's", ex, lo=-1) if w else None
            o.nums(c[2], "least", "Smallest lags: y, then x's", ", ".join(["1"] + ["0"] * len(xs)), lo=-1) if w else None
            c = st.columns([2.6, 1, 1, .5])
            u = o.sel(c[0], "rule", "Rule for the choice", RULE, help="The residual tests are Breusch-Godfrey, RESET, Jarque-Bera, Koenker, ARCH and the CUSUM of the residuals. They are computed for the 60 best models.", off=h == "gets")
            o.num(c[1], "ral", "Level of the tests", .05, .001, .5, step=.01, fmt="%.3f", off=u == "ic" and h != "gets")
            o.int(c[2], "rsl", "Lags in the tests", 4, 1, 24, off=u == "ic" or h == "gets")
    if fixed:
        H, fk = dummy.have(), o.k("fix")
        with advanced("Exogenous regressors, dummies, seasons, standard errors"):
            c = st.columns([2.6, 1.4, 1.2])
            fx = o.multi(c[0], "fix", "Regressors without a long-run effect", [v for v in pool if v not in xs] + list(H), [], help="Exogenous variables and dummies. They enter the equation as they are, outside the long-run relation.")
            o.text(c[1], "fixq", "Their lags", "0", help="One number for all of them, or one number for each in the order chosen: 0, 2, 1. A 2 adds the current value and two lags.")
            o.tog(c[2], "seas", "Seasonal dummies", False, off=p.per not in (4, 12))
            if vce:
                c = st.columns([2, 1.2, 2])
                if o.sel(c[0], "vce", "Standard errors", VCE) == "hac":
                    o.int(c[1], "bw", "Lags of the kernel (0: automatic)", 0, 0, 60)
            st.markdown("**Create dummy variables**")
            dummy.maker(p, o.page, fk)
        o.val["dums"] = {n: H[n] for n in fx if n in H}
    return y, xs


def lagmode(o, c, names, ic="bic", pm=4, qm=4, typed="1"):
    """Lags chosen by a criterion or fixed by the user, one number for each variable. c: four columns."""
    if o.seg(c[0], "lagm", "Lags", {"auto": "Automatic", "fixed": "Fixed"}) == "auto":
        h = o.sel(c[1], "ic", "Choice of the lags", IC, index=list(IC).index(ic))
        o.int(c[2], "pmax", "Max lags, y", pm, 1, 24)
        o.int(c[3], "qmax", "Max lags, x", qm, 0, 24)
        return h
    v = [int(a) for a in typed.split(",")]
    c, L = st.columns(max(5, min(len(names), 6))), []
    for i, n in enumerate(names):
        L.append(o.int(c[i % len(c)], f"lg{i}", f"Lags of {n}", v[min(i, len(v) - 1)], int(i == 0), 24, help="Lags of the dependent variable, one or more." if i == 0 else "Zero keeps only the current value."))
    o.val["ic"], o.val["lags"] = "typed", ", ".join(map(str, L))
    return "typed"


def norm(x):
    """Options with the lag limits as numbers."""
    x, f = dict(x), lambda v: [float(a) for a in v.replace(",", " ").replace(";", " ").split()]
    x["lagv"] = f(x["lags"]) if x["ic"] == "typed" else None
    if x["ic"] != "typed" and x.get("lim"):
        a, b = ([int(v) for v in f(x[k])] for k in ("most", "least"))
        if len(a) != 1 + len(x["x"]) or len(b) != len(a):
            raise ModelError(f"Type {1 + len(x['x'])} numbers in each box: one for the dependent variable, then one for each regressor.")
        x["pmax"], x["qmax"], x["pmin"], x["qmin"] = a[0], a[1:], b[0], b[1:]
    return x


def choice(x, regs, share=True):
    """Arguments of the lag selection; limits are repeated when the parts of a variable have their own lags."""
    e = lambda v: [v[r["src"]] for r in regs] if isinstance(v, list) and not share else v
    return dict(qmax=e(x.get("qmax", 1)), qmin=e(x.get("qmin", 0)), pmax=x.get("pmax", 1), pmin=x.get("pmin", 1), rule="ic" if x["ic"] == "gets" else x.get("rule", "ic"), alpha=x.get("ral", .05), sl=x.get("rsl", 4))


def exog(p, x):
    """Regressors without a long-run effect and their lags, on the calendar of the data."""
    fx, D = list(x.get("fix") or []), x.get("dums") or {}
    if not fx:
        return [], np.zeros((len(p.df), 0))
    try:
        L = [int(float(a)) for a in str(x.get("fixq") or "0").replace(",", " ").replace(";", " ").split()]
    except ValueError:
        raise ModelError("Lags of the exogenous regressors: type whole numbers, for example 0, 2.") from None
    L = L * len(fx) if len(L) == 1 else L
    if len(L) != len(fx) or min(L) < 0 or max(L) > 24:
        raise ModelError(f"Lags of the exogenous regressors: type one number for all, or {len(fx)} numbers between 0 and 24 in this order: {', '.join(fx)}.")
    t, N, V = p.df._t.to_numpy(), [], []
    own = 1                                                 # periods that the lags of the model lose in any case
    if x.get("ic") == "typed" and not x.get("plags"):
        own = max([1] + [int(float(a)) for a in str(x.get("lags", "1")).replace(",", " ").replace(";", " ").split()])
    for v, l in zip(fx, L):
        for j in range(l + 1):
            N.append(v + (f"(-{j})" if j else ""))
            if v in D:
                V.append(dummy.values(p, D[v], t - j))
                continue
            a = p.df[v].to_numpy(float)
            if j:
                a, ok = np.array(p.lagged(v, j), float), np.isfinite(a)
                i = int(ok.argmax())
                h = np.arange(i, min(i + own, len(a)))
                h = h[np.isnan(a[h]) & ok[h]]
                if len(h) and h[-1] + 1 < len(a):           # these rows are never used in the regression, so they must not shorten the sample
                    a[h] = a[h[-1] + 1] if np.isfinite(a[h[-1] + 1]) else np.nanmean(a)
            V.append(a)
    return N, np.column_stack(V)


def sample(p, x, extra=()):
    """y, regressors, fixed terms and time codes on the longest complete stretch."""
    vs = [x["y"]] + list(x["x"])
    fx, E = exog(p, x)
    ex = [v for v in dict.fromkeys(extra) if v not in vs]
    D, t = p.get(vs + ex, E)
    if len(D) < 20:
        raise ModelError(f"Only {len(D)} periods in a row are complete for these variables. At least 20 are needed.")
    nm = []
    for j, v in enumerate(vs):
        if v in x["ln"]:
            if (D[:, j] <= 0).any():
                raise ModelError(f"{v} has zeros or negative values, so its logarithm does not exist.")
            D[:, j] = np.log(D[:, j])
        nm.append(f"ln({v})" if v in x["ln"] else v)
        if np.ptp(D[:, j]) == 0:
            raise ModelError(f"{v} does not vary over these periods.")
    k = len(vs)
    F, Fn = [D[:, k + len(ex):]], fx
    if x.get("seas"):
        s = p.per
        F.append(np.column_stack([(t % s == j).astype(float) - 1 / s for j in range(1, s)]))
        Fn = Fn + [f"Season {j + 1}" for j in range(1, s)]
    F = np.column_stack(F)
    if F.shape[1]:                                          # after the first periods, which are lost to the lags
        L = x.get("lagv") or [x.get("pmax", 1), np.max(x.get("qmax", 1))]
        m = max(1, int(max(L)))
        c = x.get("case", 3)
        Z, zn = [np.ones(len(t) - m)] * (c > 1) + [np.arange(len(t) - m) + 1.] * (c > 3), ["constant"] * (c > 1) + ["trend"] * (c > 3)
        for j, n in enumerate(Fn):
            v = F[m:, j]
            if np.ptp(v) == 0:
                raise ModelError(f"{n} does not change in the periods used, {p.tlab(t[m])} to {p.tlab(t[-1])}. Leave it out or choose other dates.")
            Z.append(v)
            A_ = np.column_stack(Z) / np.sqrt((np.column_stack(Z) ** 2).sum(0))
            if np.linalg.matrix_rank(A_, 1e-9) < A_.shape[1]:
                raise ModelError(f"{n} repeats what the other terms already say (constant, trend, seasons or other dummies). Leave one of them out.")
    return D[:, 0], D[:, 1:k], nm[0], nm[1:], F, Fn, t


def infer(o, boot="no", B=999, sim=False, k=False, only=None, four=False, need=False):
    """boot: default choice; only: the allowed ones; need: the type of the model asks for a bootstrap or excludes it."""
    c = st.columns([2.6, 1, 1, 1.7])
    L = {a: v for a, v in BOOT.items() if a in (only or BOOT)}
    if need == "none":
        o.val["boot"] = b = "no"
    else:
        b = o.sel(c[0], "boot", "Bootstrap bounds tests", L, index=list(L).index(boot) if boot in L else 0, help="The statistics are compared with samples in which the levels have no effect. No bounds are then needed. The first scheme uses one set of samples without any level; the second makes samples for each test. When there is no relation at all, the first rejects in 5% of samples at the 5% level, the second in about 8% for the t test and the F test on the regressors.")
    o.int(c[1], "B", "Replications", B, 99, 9999, step=100, off=b == "no")
    o.int(c[2], "seed", "Random seed", 1, 0, 10 ** 6)
    o.sel(c[3], "draw", "Residuals drawn", A.DRAWS, help="Used by all bootstrap samples of this page. Wild draws keep a variance that changes over time, blocks keep serial correlation.")
    if b != "no":
        with advanced("Settings of the bootstrap"):
            c = st.columns([1.7, 1.7, 1.2, 1.7])
            o.sel(c[0], "xdgp", "Equations of the regressors", XDGP, off=b == "fixed", help="How the regressors are made in each sample. With integrated regressors the first choice keeps the size of the t test closest to its level.")
            o.sel(c[1], "bst", "First periods of the samples", {"block": "A random stretch of the data", "obs": "As observed"}, off=b == "fixed")
            o.int(c[2], "bblk", "Block length (0: automatic)", 0, 0, 200, off=o.val["draw"] not in ("block", "stationary"))
            if four:
                o.tog(c[3], "kboot", "Search the frequency again in every sample", True, help="Without it the samples ignore that the frequency was chosen by the data, and the tests reject too often.")
    c = st.columns([2.2, 3.6])
    o.tog(c[0], "sim", "Bounds simulated for this sample", sim, help="20,000 random walks of the same length, with the same constant, trend and fixed regressors.")
    if k:
        o.sel(c[1], "kc", "Regressors counted for the bounds", {"parts": "Every part of a split variable", "vars": "Original variables only"}, help="Published bounds depend on the number of regressors. Counting the original variables gives the larger critical values, so it is the cautious choice.")
    dg.options(o, 200)
    with advanced("Critical values, confidence level, form of the equation, multipliers"):
        c = st.columns([1.4, 1, 2.4, 1])
        lv = o.nums(c[0], "lev", "Significance levels, %", "10, 5, 1", lo=0, hi=50, help="Kripfganz and Schneider, simulated and bootstrap values exist at any level; the older tables only at 10, 5, 1% (and 2.5%).")
        o.sel(c[1], "dl", "Level of the decision, %", sorted(set(lv), reverse=True), index=sorted(set(lv), reverse=True).index(5) if 5 in lv else 0)
        o.sel(c[2], "src", "Critical values of the decision", CVS)
        o.sel(c[3], "cl", "Confidence level, %", [90, 95, 99], index=1)
        c = st.columns([1.6, 1.7, 1.9])
        u = o.tog(c[0], "uncond", "Unconditional equation", False, help="Leaves out the current changes of the regressors, the form of McNown, Sam and Goh (2018).")
        o.sel(c[1], "ecat", "Long-run terms of the equation", {"lag": "One period earlier, t − 1", "now": "Same period, t"}, off=u, help="Only the presentation of the short run changes: the coefficient of the current change of a regressor differs, the model is the same.")
        o.sel(c[2], "inf", "Long-run errors and multiplier bands", {"norm": "Delta method, normal draws", "boot": "Bootstrap of the estimated model"})
        c = st.columns([1.3, 1.3, 1.3, 1.3])
        o.int(c[0], "H", "Horizon of the multipliers", 30, 5, 200)
        o.int(c[1], "md", "Draws for the bands", 1000, 200, 20000, step=200)
        o.int(c[2], "pw", "Power, samples", 199, 0, 4999, step=100, help="Samples made from the estimated model, to see how often the three tests would find the relation. Zero: not computed.")


def fouropts(o, must=False):
    """Fourier terms: which frequencies, the grid and how one is chosen."""
    c = st.columns([2.4, 1, 1, 2])
    L = {k: v for k, v in FT.items() if k != "no" or not must}
    h = o.sel(c[0], "ft", "Smooth breaks (Fourier terms)", L, help="Whole frequencies suit changes that return, fractional ones changes that last (Christopoulos and Leon-Ledesma 2011, Omay 2015).")
    if h == "typed":
        o.nums(c[1], "kfix", "Frequencies", "1", lo=0, hi=20, help="One or more numbers, whole or not: 1, 2.5")
    elif h != "no":
        o.int(c[1], "kmax", "Largest frequency", 5 if h not in ("cum", "cumic") else 3 if h == "cumic" else 2, 1, 10)
        if h in ("both", "frac"):
            o.sel(c[2], "kstep", "Step", [.1, .05, .01, .2, .25, .5])
        if h != "cum":
            o.sel(c[3], "kby", "Choice of the frequency", KBY)
    return h


# ================================================================ estimation
def smooth(y, W, regs, x, F, Fn):
    """Fourier terms and the choice of their frequency. Returns the fixed terms, their names, what was tried, and the blocks of all candidates."""
    how, T = x.get("ft", "no"), len(y)
    if how == "no":
        return F, Fn, None, None
    lab = lambda K: sum(([f"sin({k:g})", f"cos({k:g})"] for k in K), [])
    wave = lambda K: np.column_stack([A.fourier(T, k) for k in K])
    n = int(x.get("kmax", 1))
    whole = [float(k) for k in range(1, n + 1)]
    st_ = float(x.get("kstep", .1))
    grid = [float(k) for k in np.round(np.arange(1, int(round(n / st_)) + 1) * st_, 4)]
    if how == "typed":
        C = [[float(a) for a in str(x["kfix"]).replace(",", " ").replace(";", " ").split()]]
    elif how in ("cum", "cumic"):
        C = [whole[:i] for i in (range(1, n + 1) if how == "cumic" else (n,))]
    else:
        C = [[k] for k in {"int": whole, "frac": [k for k in grid if k % 1], "both": sorted(set(grid + whole))}[how]]
    pm, qm = (int(x["pmax"]), int(np.max(x["qmax"]))) if x["ic"] != "typed" else (int(x["lagv"][0]), int(max(x["lagv"][1:])))
    un = bool(x.get("uncond"))
    if x["ic"] != "typed":                                  # short samples: fewer lags in the search
        nk = lambda: T - max(pm, qm) - (len(regs) * (1 + qm) + pm + 2 + F.shape[1] + 2 * max(map(len, C + [[1, 2]])))
        while nk() < 8 and max(pm, qm) > 1:
            pm, qm = (pm - 1, qm) if pm > qm else (pm, qm - 1)
        if nk() < 3:
            raise ModelError("Too few periods for smooth terms together with these regressors. Use fewer regressors or bands.")

    def one(K):
        G = np.column_stack([F, wave(K)]) if K else F
        m = A.Model(y, W, regs, x["case"], G, Fn + lab(K), pm, [max(qm, int(un))] * len(regs), uncond=un).ls
        return G, m
    R = [one(K) for K in C]
    by = x.get("kby", "ssr") if x["ic"] not in ("typed", "gets") and len(C) > 1 else "ssr"
    v = [m.ssr for _, m in R]
    if by == "ic":
        a = {**choice(x, regs, x.get("share", True)), "rule": "ic"}
        v = [A.build(y, W, regs, x["case"], G, Fn + lab(K), ic=x["ic"], share=x.get("share", True), uncond=un, **a).top[0][1] for K, (G, _) in zip(C, R)]
    elif how == "cumic":
        v = [m.ic()["BIC"] for _, m in R]
    i = int(np.argmin(v))
    q = dict(k=C[i], ks=[K[-1] for K in C], crit=list(map(float, v)), ssr=[float(m.ssr) for _, m in R], by=by if how != "cumic" or by == "ic" else "bic", how=how, wave=wave(C[i]))
    row = lambda n_, K, m: dict(name=n_, k=K, ssr=float(m.ssr), ar2=float(m.ar2), **m.ic())
    q["rows"] = [row("No Fourier terms", [], one([])[1])]
    if len(C) > 1:
        for n_, f in (("Best whole frequency", lambda K: len(K) == 1 and K[0] % 1 == 0), ("Best fractional frequency", lambda K: len(K) == 1 and K[0] % 1)):
            J = [j for j, K in enumerate(C) if f(K)]
            if J and how != "cumic":
                j = min(J, key=lambda j: v[j])
                q["rows"].append(row(n_, C[j], R[j][1]))
    if how == "cumic":
        q["rows"] += [row(f"Frequencies 1 to {len(K)}" if len(K) > 1 else "Frequency 1", K, m) for K, (_, m) in zip(C, R)]
    elif how == "cum" or len(C) == 1:
        q["rows"].append(row("Chosen terms", C[i], R[i][1]))
    if how in ("int", "frac", "both", "typed") and T // 4 > 4:
        q["rows"].append(row("Frequencies 1 and 2 together", [1., 2.], one([1., 2.])[1]))
    return R[i][0], Fn + lab(C[i]), q, [G for G, _ in R] if len(C) > 1 and how != "cumic" else None


def cutlist(x, names):
    """Typed thresholds or quantiles: one list for all split variables, or one for each, separated by semicolons."""
    L = [[float(b) for b in a.replace(",", " ").split()] for a in str(x["cuts"]).split(";") if a.strip()]
    L = L * len(names) if len(L) == 1 else L
    if len(L) != len(names):
        raise ModelError(f"Type one list for all split variables, or {len(names)} lists separated by semicolons.")
    return dict(zip(names, map(sorted, L)))


def splits(x, xn, y, W, F, Fn, un):
    """How each regressor is split: rules, thresholds, and the search when they were estimated."""
    V = [v for v in x.get("asym") or [] if v in x["x"]]
    J = {xn[list(x["x"]).index(v)]: list(x["x"]).index(v) for v in V}
    s, how, cuts, srch = x.get("split", "zero"), {}, {}, {}
    if not J:
        return how, cuts, srch
    T = cutlist(x, list(J)) if s in ("typed", "q") else {}
    for n, j in J.items():
        how[n] = "asym" if s == "zero" else "cuts"
        d = np.diff(W[:, j])
        if s == "mean":
            cuts[n] = [float(d.mean())]
        elif s == "typed":
            cuts[n] = T[n]
        elif s == "q":
            q = np.array(T[n])
            q = q / 100 if q.max() > 1 else q
            if not (0 < q.min() and q.max() < 1):
                raise ModelError("Quantiles lie between 0 and 1.")
            cuts[n] = MT.quantcuts(W[:, j], q)
        elif s.isdigit() or s == "n":
            b = int(x["nb"]) if s == "n" else int(s)
            cuts[n] = MT.quantcuts(W[:, j], np.arange(1, b) / b)
    if s[0] == "s":                                         # thresholds that minimise the sum of squares of the whole equation, lags of the linear model
        lin = A.regressors(xn, W, {}, {})
        F1, F1n, *_ = smooth(y, W, lin, x, F, Fn)
        L = x["lagv"][:1 + len(xn)] if x["lagv"] else None
        M = A.build(y, W, lin, x["case"], F1, F1n, ic=x["ic"], lags=L, uncond=un, **choice(x, lin))
        for _ in range(2 if len(J) > 1 else 1):
            for n, j in J.items():
                R = A.regressors(xn, W, {k: "cuts" for k in cuts if k != n}, {k: v for k, v in cuts.items() if k != n})
                m = M.like(regs=R, q=[M.q[r["src"]] for r in R])
                cuts[n], srch[n] = MT.Finder(m, j, x.get("trim", .15)).search(int(s[1]))
    for n, c in cuts.items():
        if len(set(c)) < len(c):
            raise ModelError(f"Two thresholds of {n} are equal.")
        MT.check(W[:, J[n]], c)
    return how, cuts, srch


def fit(p, x, cb):
    x = norm(x)
    y, W, yn, xn, F, Fn, t = sample(p, x)
    raw, den = np.column_stack([y, W]), None
    if x.get("den", "no") != "no":
        Q = np.column_stack([y, W])
        den = []
        for j in range(Q.shape[1]):
            if x["den"] == "all" or (x["den"] == "y") == (j == 0):
                Q[:, j], d = X.denoise(Q[:, j], "haar" if x["wav"] == "haar" else "dwt", x["J"], x["soft"] == "soft", x["wav"])
                den.append(dict(Series=([yn] + xn)[j], j=j, **d))
        y, W = Q[:, 0], Q[:, 1:]
    un, share, seed = bool(x.get("uncond")), x.get("share", True), x.get("seed", 1)
    if un and x["lagv"] and min(x["lagv"][1:]) < 1:
        raise ModelError("The unconditional equation has no current changes, so every regressor needs at least one lag.")
    how, cuts, srch = splits(x, xn, y, W, F, Fn, un)
    regs = A.regressors(xn, W, how, cuts)
    if any(np.ptp(w) == 0 for w in A.psum(W, np.array([r["src"] for r in regs], np.int64), np.array([r["lo"] for r in regs], float), np.array([r["hi"] for r in regs], float)).T):
        raise ModelError("One band contains no changes at all. Use fewer bands or other thresholds.")
    F, Fn, four, cand = smooth(y, W, regs, x, F, Fn)
    r = x.get("rest", "no")
    rest = None if r == "no" else dict(lr=r[:2] == "lr", sr="add" if "add" in r else "pair" if "pair" in r else None)
    M = A.build(y, W, regs, x["case"], F, Fn, ic=x["ic"], share=share, lags=x["lagv"], vce=x.get("vce", "ols"), bw=x.get("bw") or None, yname=yn, uncond=un, rest=rest, **choice(x, regs, share))
    if M.ls.df < 5:
        raise ModelError(f"The model has {M.ls.k} coefficients for {M.n} periods. Use fewer lags, regressors or bands.")
    path = None
    if x.get("drop"):
        m, path = NK.prune(M, x["dal"])
        m.top, m.ntry, m.how, m.ic, m.scr = M.top, M.ntry, M.how, M.ic, M.scr
        M = m
    out = dict(M=M, t=t, raw=raw, den=den, four=four, cuts=cuts, srch=srch, path=path, names=[yn] + xn, k=len(xn) if x.get("kc") == "vars" else M.m, x=x, pre=pre.compute([yn] + xn, raw, x))
    if x.get("step", "one") != "one":
        out["two"] = X.twostep(y, W, regs, F, Fn, M.p, M.q, x["step"] == "fm", yname=yn, case=x["case"], bw=x.get("fbw") or None, pib=bool(x.get("pib")))
    bt = x.get("boot", "no")
    if x.get("sim") or ((x["case"] in (2, 4) or out["k"] > 7 or any(dummy.lasting(p, d, t) for d in (x.get("dums") or {}).values())) and bt == "no"):
        out["sim"] = A.simbounds(M.n, out["k"], x["case"], F[M.start:] if F.shape[1] else None, 20000, seed)
    dr, bl = x.get("draw", "iid"), x.get("bblk", 0)
    if bt != "no":
        mode = "fixed" if bt == "fixed" else "own" if x.get("xdgp", "rw") == "rw" else "full" if bt == "mcn" else "vecm"
        out["boot"] = A.bootstrap(M, x["B"], seed, mode, dr, cand if x.get("kboot", True) else None, cb=cb and (lambda f: cb(.4 * f)), null="joint" if bt == "mcn" else "each", start=x.get("bst", "obs") if bt != "fixed" else "obs", blk=bl)
    out["lrm"] = out["sim"] if "sim" in out and out["k"] == M.m else A.simbounds(M.n, M.m, x["case"], F[M.start:] if F.shape[1] else None, 10000, seed) if M.m <= 20 else None
    out["bd"] = dg.compute(G.eq(M), x, cb and (lambda f: cb(.4 + .2 * f)))
    if four:
        m = M.like(rest=None) if M.rest else M
        out["ftest"] = A.fouriertest(m, 2 * len(four["k"]), cand if x.get("kboot", True) else None, x["B"] if bt != "no" else 499, seed, dr, bl)
    if x.get("inf") == "boot":
        out["mb"] = NK.modelboot(M, x["md"], seed, dr, bl)
        if out["mb"][0].shape[1] < 50:
            raise ModelError("Too few bootstrap samples adjust to the long run. Use the delta method instead.")
    if x.get("pw"):
        s, S = sources(M, out["k"], out.get("sim"), None, (5,), out["lrm"] if out["k"] == M.m else None)
        cv = bound(S, 5, "auto", (5,))
        if len(cv) == 3:
            out["pw"] = PE.power(M, {a: v[1] for a, v in cv.items()}, x["pw"], seed)
    if x.get("arch"):
        out["arch"] = AU.three_arch(M, x["arch"])
    if x.get("pws"):
        try:
            z = lambda k, f: [f(float(a)) for a in str(x.get(k, "")).replace(",", " ").replace(";", " ").split()] or None
            out["pws"] = AU.power(M, z("pwT", int), z("pwv", float), x["pwB"], 5000, seed, x["pwn"], cb and (lambda f: cb(.6 + .1 * f)))
        except ModelError as e:
            out["pwe"] = str(e)
    nx.compute(out, x, cb and (lambda f: cb(.65 + .35 * f)))
    return out


# ================================================================ tables and figures
def ctab(names, b, se, df=None, level=.95, first="Variable", p=None):
    b, se = np.asarray(b, float), np.asarray(se, float)
    with np.errstate(all="ignore"):
        t = b / se
        pv = 2 * (stats.norm.sf(abs(t)) if df is None else stats.t.sf(abs(t), df)) if p is None else np.asarray(p, float)
    c = stats.norm.ppf(.5 + level / 2) if df is None else stats.t.ppf(.5 + level / 2, df)
    n = pd.DataFrame({first: names, "Estimate": b, "Std. error": se, "t" if df else "z": t, "p-value": pv, f"Lower {100 * level:g}%": b - c * se, f"Upper {100 * level:g}%": b + c * se})
    d = n.copy().astype(object)
    d["Estimate"] = [cell(a) + star(q) for a, q in zip(b, pv)]
    d["p-value"] = [pval(q) for q in pv]
    return d, n


def levels(z):
    """Significance levels and the level of the decision."""
    x = z.get("x", {})
    v = [float(a) for a in str(x.get("lev", "10 5 1")).replace(",", " ").replace(";", " ").split()]
    return tuple(sorted(set(v) | {float(x.get("dl", 5))}, reverse=True)), float(x.get("dl", 5)), x.get("src", "auto")


def sources(M, k, sim=None, boot=None, lev=A.LEV, aux=None):
    """aux: simulated bounds used only for the test on the regressors when no table covers this case.
    Critical values by source: name -> statistic -> (one row for each level, p-values at I(0) and I(1) or None)."""
    s, S = M.tests(), {}
    if k <= 10:
        S["Kripfganz and Schneider (2020), this sample size"] = {a: A.ks(a, M.case, k, M.n, M.sr, s[a], lev) for a in ("F", "t")}
        S["Kripfganz and Schneider (2020), large samples"] = {a: A.ks(a, M.case, k, None, 0, s[a], lev) for a in ("F", "t")}
        S["Pesaran, Shin and Smith (2001), large samples"] = {a: (A.pss(a, M.case, k, lev), None) for a in ("F", "t")}
    n, g = A.narayan(M.case, k, M.n, lev)
    if n is not None:
        S[f"Narayan (2005), {g} periods"] = {"F": (n, None)}
    n, g = A.sam(M.case, k, M.n, lev)
    if n is not None:
        S["Sam, McNown and Goh (2019), " + ("large samples" if g == "asymptotic" else f"{g} periods")] = {"Fx": (n, None)}
    w = AU.stewart(M.case, k, M.n)
    if w is not None and 5 in [round(float(l), 6) for l in lev]:
        S["Stewart (2025)"] = {"Fx": (np.array([w if round(float(l), 6) == 5 else [np.nan, np.nan] for l in lev]), None)}
    if sim is not None:
        S["Simulated for this sample"] = {a: (A.simcv(sim, j, lev), A.simp(sim, j, s[a])) for j, a in enumerate(("F", "t", "Fx"))}
    elif aux is not None and not any("Fx" in v for n, v in S.items() if n[:4] != "Stew"):
        S["Simulated for this sample"] = {"Fx": (A.simcv(aux, 2, lev), A.simp(aux, 2, s["Fx"]))}
    if boot is not None:
        S["Bootstrap"] = {a: (np.column_stack([A.simcv([boot["draws"]], j, lev)] * 2), [boot["p"][j]] * 2) for j, a in enumerate(("F", "t", "Fx"))}
    return s, S


def bound(S, dl=5, src="auto", lev=A.LEV):
    """The pair of bounds that decides for each test; the wanted source first, then the usual order."""
    cv, i = {}, int(np.argmin(np.abs(np.asarray(lev) - dl)))
    for a in ("F", "t", "Fx"):
        for n in ([] if src == "auto" else [src]) + ["Bootstrap", "Simulated", "Kripf", "Sam", "Stewart", "Pesaran"]:
            h = [v for q, v in S.items() if q.startswith(n) and a in v and v[a][0] is not None and np.isfinite(v[a][0][i]).all()]
            if h:
                cv[a] = h[0][a][0][i]
                break
    return cv


def verdict(s, S, dl=5, src="auto", lev=A.LEV):
    cv = bound(S, dl, src, lev)
    return A.decide(s, cv) if len(cv) == 3 else ("No bounds for this number of regressors", "open", {})


def bounds_table(R, s, S, title="Bounds tests for a relation in levels", lev=A.LEV, dl=5):
    q, n, d = [], [], int(np.argmin(np.abs(np.asarray(lev) - dl)))
    for a in ("F", "t", "Fx"):
        for src, v in S.items():
            if a not in v or v[a][0] is None or np.isnan(v[a][0]).all():
                continue
            cv, pv = v[a]
            bt = src == "Bootstrap"
            x, C = (-s[a], -cv) if a == "t" else (s[a], cv)
            hit = min([l for i, l in enumerate(lev) if x > C[i, 1]], default=100)
            r = {"Test": NAME[a], "Statistic": cell(s[a], 3) + ("***" if hit <= 1 else "**" if hit <= 5 else "*" if hit <= 10 else ""), "Critical values": src}
            m = {"Test": NAME[a], "Statistic": s[a], "Critical values": src}
            for i, l in enumerate(lev):
                a0, a1 = ("" if bt or np.isnan(cv[i, 0]) else cell(cv[i, 0], 3)), "" if np.isnan(cv[i, 1]) else cell(cv[i, 1], 3)
                if len(lev) > 3:            # one column for each level, so the table keeps its width
                    r[f"{l:g}%"] = ", ".join(v for v in (a0, a1) if v)
                else:
                    r[f"{l:g}%: I(0)"], r[f"{l:g}%: I(1)"] = a0, a1
                m[f"{l:g}%: I(0)"], m[f"{l:g}%: I(1)"] = cv[i]
            r["p: I(0)"], r["p: I(1)"] = ("", "") if pv is None else ("" if bt else pval(pv[0]), pval(pv[1]))
            r[f"At {dl:g}%"] = "" if np.isnan(C[d, 1]) else "Above I(1)" if x > C[d, 1] else "Below I(0)" if x < C[d, 0] else "Between"
            q.append(r)
            n.append(m)
    R.table(pd.DataFrame(q), title, "The null is no effect of the lagged levels. Past the I(1) bound it is rejected whatever the order of integration, below the I(0) bound it is not, and between them the answer depends on that order. ***, **, *: past the I(1) bound at 1, 5 and 10%." + (" In each level: the I(0) bound, then the I(1) bound." if len(lev) > 3 else ""), numbers=pd.DataFrame(n))


def bounds_fig(s, S, lev=A.LEV):
    has = lambda v, a: a in v and v[a][0] is not None and np.isfinite(v[a][0]).any()
    K = [a for a in ("F", "t", "Fx") if any(has(v, a) for v in S.values())]
    f = pl.grid(1, len(K), [{"F": "Joint F", "t": "t (absolute value)", "Fx": "F on the regressors"}[a] for a in K])

    def sh(n):
        return "Kripfganz-Schneider" + (", large samples" if "large" in n else "") if n[:3] == "Kri" else {"Pesar": "Pesaran-Shin-Smith", "Naray": "Narayan", "Sam, ": "Sam-McNown-Goh", "Simul": "Simulated", "Boots": "Bootstrap", "Stewa": "Stewart"}[n[:5]]
    ys, nl = [sh(n) for n in S], len(lev)
    col = [CAT[i] for i in ([2, 0, 1] if nl == 3 else range(nl))]
    w = .72 / nl
    for j, a in enumerate(K):
        mx = abs(s[a])
        for i, l in enumerate(lev):
            z = [(sh(n), *np.abs(v[a][0][i])) for n, v in S.items() if has(v, a) and np.isfinite(v[a][0][i]).all()]
            if not z:
                continue
            mx = max(mx, max(q[2] for q in z))
            f.add_bar(y=[q[0] for q in z], x=[max(q[2] - q[1], .012 * mx) for q in z], base=[q[1] for q in z], orientation="h", name=f"{l:g}% bounds", legendgroup=str(l), showlegend=j == 0, marker=dict(color=col[i], opacity=.85), width=w, offset=-.36 + i * w,
                      customdata=[q[2] for q in z], hovertemplate=f"{l:g}%: " + "%{base:.2f} to %{customdata:.2f}<extra>%{y}</extra>", row=1, col=j + 1)
        f.add_vline(x=abs(s[a]), line=dict(color=pl.INK, width=2.4), row=1, col=j + 1)
        f.add_scatter(x=[abs(s[a])], y=[ys[0]], mode="markers", marker=dict(color=pl.INK, size=1), name="Statistic", showlegend=False, hovertemplate="Statistic %{x:.3f}<extra></extra>", row=1, col=j + 1)
        f.update_xaxes(range=[0, 1.08 * mx], row=1, col=j + 1)
        f.update_yaxes(categoryorder="array", categoryarray=ys[::-1], range=[-.6, len(ys) - .4], showticklabels=j == 0, row=1, col=j + 1)
    f.update_layout(barmode="overlay")
    return pl.finish(f, 170 + 52 * len(ys), True, False)


def tab_bounds(R, z):
    M = z["M"]
    pre.warn(R, z)
    lev, dl, src = levels(z)
    s, S = sources(M, z["k"], z.get("sim"), z.get("boot"), lev, z.get("lrm") if z["k"] == M.m else None)
    v = verdict(s, S, dl, src, lev)
    ph = M.ls.b[0]
    hl = np.log(.5) / np.log(1 + ph) if -1 < ph < 0 else np.nan
    R.cards({f"Result at {dl:g}%": {"coint": "Cointegration", "none": "No cointegration", "open": "Undecided", "deg1": "Degenerate, regressors", "deg2": "Degenerate, dependent"}[v[1]], "Model": "ARDL" + M.order(), "Periods used": str(M.n), "Adjustment speed": ph, "Half-life, periods": hl if np.isfinite(hl) else "none", "R², adjusted": M.ls.ar2})
    R.note(f"All three tests reject at {dl:g}%: the series share a long-run relation." if v[1] == "coint" else v[0] + ".", "success" if v[1] == "coint" else "info")
    bounds_table(R, s, S, lev=lev, dl=dl)
    R.fig(bounds_fig(s, S, lev), "Statistics (black line) against the critical values")
    if z.get("boot"):
        D = z["boot"]["draws"]
        ok = lambda a: a[np.isfinite(a)]
        R.fig(draws_fig([(NAME[a], ok(D[:, j]), s[a], z["boot"]["cv"][j][1]) for j, a in enumerate(("F", "t", "Fx"))]), "Bootstrap distributions, " + ("one null: no levels at all" if z.get("x", {}).get("boot") == "mcn" else "each under its own null"))
    if z.get("more"):
        z["more"](R, z)
    if M.F.shape[1]:
        st.caption("Published bounds do not know about smooth terms or fixed regressors that last. Prefer the simulated or bootstrap values here.")
    R.table(pd.DataFrame([dict(zip(("All tests past I(1): joint F", "t on the dependent variable", "F on the regressors", "Meaning"), a)) for a in (("yes", "yes", "yes", "Long-run relation. The dependent variable may be I(1), or I(0): check its unit root"), ("yes", "yes", "no", "No relation: the dependent variable is stationary on its own"), ("yes", "no", "yes", "No relation: the dependent variable does not adjust"), ("no", "", "", "No relation in levels"))]),
            "How to read the three tests", "McNown, Sam and Goh (2018), Stewart (2025).")


def tab_long(R, z, p):
    M = z["M"]
    cl = z.get("x", {}).get("cl", 95)
    L = M.longrun(cl / 100)
    d, n = ctab([r["name"] for r in L], [r["b"] for r in L], [r["se"] for r in L], M.ls.df, cl / 100)
    n["Fieller lower"], n["Fieller upper"] = [r["flo"] for r in L], [r["fhi"] for r in L]
    d[f"Fieller {cl}%"] = [f"[{r['flo']:.3f}, {r['fhi']:.3f}]" if np.isfinite(r["flo"]) else "unbounded" for r in L]
    R.table(d, "Long-run coefficients", ST + " Standard errors by the delta method. Fieller intervals stay valid when adjustment is slow, and can be unbounded.", numbers=n)
    nx.longboot(R, z)
    K = [r for r in L if r["name"] in M.names]
    if len(K) > 1:
        R.fig(coef_fig([r["name"] for r in K], [r["b"] for r in K], [r["lo"] for r in K], [r["hi"] for r in K]), f"Long-run coefficients, {cl}% intervals")
    if z.get("lrm") is not None:
        post.lrm(R, z, levels(z))
    e = M.ect()
    if M.case in (1, 3, 5):
        e = e - e.mean()
    x = p.time(z["t"])
    f = pl.grid(2, 1, ["Dependent variable and long-run relation", "Deviation from the long-run relation"], shared_xaxes=True)
    f.add_scatter(x=x, y=M.y, mode="lines", name=M.yname, line=dict(color=pl.INK, width=1.8), hovertemplate="%{y:.4g}", row=1, col=1)
    f.add_scatter(x=x, y=M.y - e, mode="lines", name="Long-run relation", line=dict(color=pl.main()[0], width=2.2), hovertemplate="%{y:.4g}", row=1, col=1)
    f.add_scatter(x=x, y=e, mode="lines", name="Deviation", line=dict(color=pl.main()[2], width=1.8), hovertemplate="%{y:.4g}", showlegend=False, row=2, col=1)
    f.add_hline(y=0, line=dict(color="#8a7a5c", width=1), row=2, col=1)
    R.fig(pl.finish(f, 520, True), "The long-run relation over time", "Lasting shifts of the level, such as smooth breaks, are part of the relation." if np.ptp(M.shift()) > 0 else "", data=pd.DataFrame({"Period": [p.tlab(a) for a in z["t"]], M.yname: M.y, "Long-run relation": M.y - e, "Deviation": e}))
    post.contrib(R, z, p)


def coef_fig(names, b, lo, hi, xt="Estimate"):
    L, B, L2 = pl.main()
    b, lo, hi = (np.asarray(a, float) for a in (b, lo, hi))
    f = go.Figure()
    f.add_vline(x=0, line=dict(color="#8a7a5c", width=1, dash="dot"))
    f.add_scatter(x=b, y=names, mode="markers", marker=dict(size=11, color=L, line=dict(color="white", width=1)), error_x=dict(type="data", array=hi - b, arrayminus=b - lo, color=L2, thickness=2, width=0), customdata=np.column_stack([lo, hi]), hovertemplate="%{y}: %{x:.4g} [%{customdata[0]:.4g}, %{customdata[1]:.4g}]<extra></extra>")
    f.update_xaxes(title_text=xt)
    f.update_yaxes(autorange="reversed", type="category")
    return pl.finish(f, 130 + 34 * len(names), unified=False)


def tab_short(R, z):
    M, g = z["M"], z["M"].ls
    x = z.get("x", {})
    cl, now = x.get("cl", 95) / 100, x.get("ecat") == "now" and not M.uncond
    ix = [0] + [i for i in range(g.k) if i not in M.ix and i != 0]
    nm = ["Deviation(-1), adjustment speed"] + [g.names[i] for i in ix[1:]]
    C = np.eye(g.k)[ix]
    if now:                                                 # θ w(t-1) = θ w(t) - θ Δw(t)
        for j in range(M.m):
            if M.ldw[j]:
                C[ix.index(M.ldw[j][0]), 1 + j] = -1
    b, se = C @ g.b, np.sqrt(np.maximum(np.diag(C @ g.V @ C.T), 0))
    p = 2 * stats.t.sf(abs(b / se), g.df)
    p[0] = np.nan
    k0 = np.isfinite(se) & (se > 0)
    d, n = ctab(nm, b, np.where(k0, se, np.nan), g.df, cl, p=p)
    if not k0.all():
        d.loc[~k0, "Estimate"] = "0, left out"
    R.table(d, f"Short run: error correction form of ARDL{M.order()}", ST + " The adjustment speed has no ordinary p-value; its test is the t bounds test." + (" The regressors of the long-run relation are dated t, so the coefficients of their current changes measure the effect beyond the long run." if now else ""), numbers=n)
    c = g.ic()
    R.table(pd.DataFrame([{"Periods": g.n, "Coefficients": g.k, "R²": g.r2, "R², adjusted": g.ar2, "Residual std. dev.": np.sqrt(g.s2), "Log likelihood": g.ll, "AIC": c["AIC"], "BIC": c["BIC"], "HQ": c["HQ"]}]), "Fit")
    N, b, se, _ = M.levels()
    d, n = ctab(N, b, se, g.df, cl)
    R.table(d, "The same model in levels", ST, numbers=n)
    if "t" in z and hasattr(R, "p"):
        post.fitted(R, z, R.p)


def resid_fig(p, e, t):
    """Residuals over time, histogram, correlogram and normal plot."""
    L, B, L2 = pl.main()
    n = len(e)
    f = pl.grid(2, 2, ["Residuals", "Distribution", "Autocorrelation", "Normal quantiles"])
    f.add_scatter(x=p.time(t), y=e, mode="lines", line=dict(color=L, width=1.4), hovertemplate="%{y:.4g}<extra></extra>", row=1, col=1)
    s = e.std(ddof=1)
    for v in (-2 * s, 2 * s):
        f.add_hline(y=v, line=dict(color=L2, width=1, dash="dash"), row=1, col=1)
    h, b = np.histogram(e, "auto", density=True)
    f.add_bar(x=(b[1:] + b[:-1]) / 2, y=h, width=(b[1] - b[0]) * .94, marker_color=L, opacity=.6, hovertemplate="%{x:.3g}<extra></extra>", row=1, col=2)
    g = np.linspace(e.min(), e.max(), 120)
    f.add_scatter(x=g, y=stats.norm.pdf(g, e.mean(), s), mode="lines", line=dict(color=L2, width=2), hoverinfo="skip", row=1, col=2)
    H = min(24, n // 4)
    u = e - e.mean()
    r = [u[j:] @ u[:n - j] / (u @ u) for j in range(1, H + 1)]
    f.add_bar(x=list(range(1, H + 1)), y=r, marker_color=L, hovertemplate="lag %{x}: %{y:.3f}<extra></extra>", row=2, col=1)
    for v in (-1.96 / np.sqrt(n), 1.96 / np.sqrt(n)):
        f.add_hline(y=v, line=dict(color=L2, width=1.2, dash="dash"), row=2, col=1)
    q = stats.norm.ppf((np.arange(1, n + 1) - .375) / (n + .25))
    f.add_scatter(x=q, y=np.sort(u) / s, mode="markers", marker=dict(size=5, color=L), hovertemplate="%{x:.2f}, %{y:.2f}<extra></extra>", row=2, col=2)
    f.add_scatter(x=[q[0], q[-1]], y=[q[0], q[-1]], mode="lines", line=dict(color=L2, width=1.6), hoverinfo="skip", row=2, col=2)
    f.update_xaxes(title_text="Lag", row=2, col=1)
    f.update_xaxes(title_text="Normal", row=2, col=2)
    f.update_yaxes(title_text="Residual", row=2, col=2)
    f.update_layout(bargap=.3)
    return pl.finish(f, 560, unified=False)


def diag_table(R, m, lags, per, title="Tests of the residuals"):
    D = lsq.diagnostics(m, lags, per)
    n = pd.DataFrame(D).rename(columns={"p": "p-value", "Null": "Null hypothesis"})
    d = n.astype(object)
    d["Statistic"] = [cell(a["Statistic"], 3) + star(a["p"]) for a in D]
    d["p-value"] = [pval(a["p"]) if np.isfinite(a["p"]) else "" for a in D]
    d["At 5%"] = ["" if not np.isfinite(a["p"]) else "Problem" if a["p"] < .05 else "Passed" for a in D]
    R.table(d, title, "***, **, *: the null hypothesis is rejected at 1, 5 and 10%.", numbers=n)
    return D


def tab_diag(R, z, p):
    M = z["M"]

    def roots():
        r = M.roots()
        R.fig(pl.unitcircle(r), "Inverse roots of the lags of the dependent variable", "Inside the circle: the model is stable." if (abs(r) < 1).all() else "At least one root is on or outside the circle: the model is not stable.")
    dg.tabs(R, M.ls, p, z["t"][M.start:], z.get("bd"), roots)


def stab(R, m, p, t, names=None, sup=True, key=""):
    """Stability of a least-squares regression; t: time codes of its sample."""
    x = p.time(t)
    c = lsq.cusum(m)
    a = c["start"]
    L, B, L2 = pl.main()
    f = pl.grid(1, 3, ["CUSUM", "CUSUM of squares", "CUSUM of least-squares residuals"])
    for j, (xx, y, lo, hi) in enumerate([(x[a:], c["W"], -c["lim"], c["lim"]), (x[a:], c["Q"], c["mid"] - c["cq"], c["mid"] + c["cq"]), (x, c["O"], -c["limO"] * np.ones(m.n), c["limO"] * np.ones(m.n))]):
        pl.band(f, xx, lo, hi, B, "5% band", 1, j + 1, j == 0)
        f.add_scatter(x=xx, y=y, mode="lines", line=dict(color=L, width=2), name="Statistic", showlegend=j == 0, hovertemplate="%{y:.3f}", row=1, col=j + 1)
    R.fig(pl.finish(f, 370, True), "Cumulative sums, 5% bands", "A path that leaves the band points to coefficients that change over time.")
    q = [("CUSUM (Brown, Durbin and Evans 1975)", c["stat"], pval(c["p"]), c["p"]), ("CUSUM of squares", c["statq"], pval(c["pq"]), c["pq"]), ("CUSUM of least-squares residuals (Ploberger and Krämer 1992)", c["statO"], pval(c["pO"]), c["pO"])]
    s = lsq.supf(m) if sup else None
    if s is not None:
        for n, v, i in (("Largest Chow F at an unknown date", s["sup"], 0), ("Average Chow F", s["ave"], 1), ("Exponential Chow statistic (Andrews and Ploberger 1994)", s["exp"], 2)):
            q.append((n, v, pval(s["p"][i]), s["p"][i]))
    ind, J, cj, c1 = lsq.hansen(m)
    if cj:
        q.append(("All coefficients together (Hansen 1992)", J, "below 0.01" if J > cj[2] else "below 0.05" if J > cj[1] else "below 0.10" if J > cj[0] else "above 0.10", .005 if J > cj[2] else .03 if J > cj[1] else .07 if J > cj[0] else .5))
    R.table(pd.DataFrame([{"Test": n, "Statistic": cell(v, 3) + star(k), "p-value": w, "At 5%": "Changes" if k < .05 else "Stable"} for n, v, w, k in q]), "Tests of constant coefficients", "The null hypothesis is that the coefficients do not change. Chow tests: p-values from the fixed-regressor bootstrap of Hansen (2000), 1,000 draws.")
    if s is not None:
        f = pl.lines(p.time(t[s["at"]]), [s["F"]], ["Chow F"], "F statistic", "Date of the change", height=320)
        f.add_hline(y=s["cv"], line=dict(color=L2, width=1.6, dash="dash"))
        R.fig(f, f"Chow test at every date (largest: {p.tlab(t[s['date']])})", "Dashed: 5% critical value of the largest statistic.")
    nm = names or m.names
    d, n = pd.DataFrame({"Coefficient": nm + ["Error variance"], "Statistic": ind}), None
    d["At 5%"] = np.where(ind > c1[1], "Changes", "Stable")
    R.table(d, "Hansen (1992) test for each coefficient", f"5% critical value {c1[1]:.3f}, 1% {c1[2]:.3f}.")
    k = min(m.k, 9)
    g = slice(min(a + 2 * m.k, m.n - 5), None)
    R.fig(pl.panels(x[g], [c["B"][g, j] for j in range(k)], nm[:k], bands=[(c["B"][g, j] - 1.96 * c["SE"][g, j], c["B"][g, j] + 1.96 * c["SE"][g, j]) for j in range(k)]), "Recursive coefficients, 95% bands")
    post.chow(R, m, p, t, nm)


def tab_mult(R, z, H=None, draws=None, p=None):
    M, x = z["M"], z.get("x", {})
    H, cl = H or x.get("H", 30), x.get("cl", 95)
    D = M.multipliers(H, b=np.column_stack([M.ls.b, z["mb"][0]])) if z.get("mb") else M.multipliers(H, draws or x.get("md", 1000))
    a = .5 - cl / 200
    q = lambda D: (D[:, :, 0], np.quantile(D[:, :, 1:], a, axis=2), np.quantile(D[:, :, 1:], 1 - a, axis=2))
    b, lo, hi = q(D)
    lr = [r["b"] for r in M.longrun()][:M.m]
    h = np.arange(H + 1)
    num = lambda b, lo, hi: pd.DataFrame({"Period": h, **{f"{n} {k}": v[j] for j, n in enumerate(M.names) for k, v in (("estimate", b), ("lower", lo), ("upper", hi))}})
    f = pl.panels(h, list(b), M.names, "Response", "Periods after the change", list(zip(lo, hi)))
    nc = min(3, M.m)
    for j in range(M.m):
        f.add_hline(y=lr[j], line=dict(color=pl.main()[2], width=1.6, dash="dash"), row=j // nc + 1, col=j % nc + 1)
    R.fig(f, f"Cumulative dynamic multipliers, {cl}% bands", "Response of the dependent variable to a lasting one-unit rise of each regressor. Dashed: long-run coefficient.", data=num(b, lo, hi))
    b1, l1, h1 = q(np.diff(D, axis=1, prepend=0))
    R.fig(pl.panels(h, list(b1), M.names, "Response", "Periods after the change", list(zip(l1, h1))), f"Response to a change that lasts one period, {cl}% bands", "The regressor rises by one unit and returns to its old value in the next period.", data=num(b1, l1, h1))
    post.speed(R, M)
    for s in dict.fromkeys(M.src.tolist()):
        J = [j for j in range(M.m) if M.src[j] == s]
        if len(J) == 2:
            f = go.Figure()
            dd = D[J[0]] - D[J[1]]
            pl.band(f, h, np.quantile(dd[:, 1:], a, axis=1), np.quantile(dd[:, 1:], 1 - a, axis=1), pl.main()[1], f"{cl}% band of the difference", show=True)
            for y, n, c, w in ((b[J[0]], "Rise by one unit", CAT[2], "solid"), (-b[J[1]], "Fall by one unit", CAT[1], "solid"), (dd[:, 0], "Difference of the coefficients", pl.INK, "dash")):
                f.add_scatter(x=h, y=y, mode="lines", name=n, line=dict(color=c, width=2.4, dash=w), hovertemplate="%{y:.4g}")
            f.add_hline(y=0, line=dict(color="#8a7a5c", width=1))
            f.update_xaxes(title_text="Periods after the change")
            f.update_yaxes(title_text="Response")
            R.fig(pl.finish(f, 400, True), f"Asymmetric adjustment to {M.regs[J[0]]['var']}", "The band away from zero: the two directions have different effects.")
        elif len(J) > 2:
            nx.multi(R, z, J, D, cl)
    if "two" in z:
        nx.steps(R, z, H, b)
    f = pl.lines(h, [100 * M.adjust(H)], ["Deviation left"], "% of the deviation", "Periods", height=310, zero=True)
    R.fig(f, "How a deviation from the long run disappears")
    if p is not None:
        surf.ardl(R, z, p, H)


def tab_lags(R, z):
    M = z["M"]
    if not M.top:
        st.caption("The lags are fixed by the user, so no other model was compared.")
        return
    nm = ["ARDL(" + ", ".join(map(str, k)) + ")" for k, _ in M.top[:20]]
    if M.ic == "gets":
        R.table(pd.DataFrame({"Model": nm, "Largest p-value of a last lag": [v for _, v in M.top[:20]]}), "From the largest model to the chosen one", "First line: the chosen model. At each step the last lag with the largest p-value was dropped, until all of them were significant.")
        return
    sg = -1 if M.ic == "r2" else 1
    v = np.array([a[1] for a in M.top[:20]])
    d = pd.DataFrame({"Model": nm, IC[M.ic]: sg * v, "Distance from the best": v - min(a[1] for a in M.top)})
    note = f"{M.ntry:,} models compared on one common sample ({M.how})." + (" Parts of one variable share the same lag order." if len({r['group'] for r in M.regs}) < M.m and M.m else "")
    if M.scr:
        P, bad = M.scr["p"][:20], M.scr["bad"][:20]
        for i, n in enumerate(A.SCREEN):
            d["p: " + n.lower()] = P[:, i]
        d["Failed tests"] = [("" if b == 99 else str(int(b))) if M.scr["rule"] == "mis" else str(int((q <= .05).sum())) for b, q in zip(bad, P)]
        note += " Ranked first by the residual tests, then by the criterion." + ("" if bad[0] == 0 else " No model passes the tests; the first line fails the fewest." if M.scr["rule"] == "mis" else " Every model has serial correlation; the first line has the best criterion.")
    R.table(d, "Best lag orders", note)
    f = pl.bars(d["Model"], [d["Distance from the best"]], "Distance from the best", height=340)
    f.update_xaxes(tickangle=-45)
    R.fig(f, "Information criterion of the best models")


def tab_four(R, z, p):
    M, q, x = z["M"], z["four"], z.get("x", {})
    ks = q.get("ks", [])
    kind = lambda K: "" if not K else "Changes that return" if all(k % 1 == 0 for k in K) else "Changes that last"
    say = ", ".join(f"{k:g}" for k in q["k"])
    if q.get("rows"):
        T = z.get("ftest")
        R.cards({"Frequency": say, "Reading": kind(q["k"]), **({"Test of the terms, bootstrap p": pval(T["pb"])} if T else {})})
        d = pd.DataFrame([{"Terms": r["name"], "Frequency": ", ".join(f"{k:g}" for k in r["k"]), "Sum of squares": r["ssr"], "R², adjusted": r["ar2"], "AIC": r["AIC"], "BIC": r["BIC"], "HQ": r["HQ"], "Kind of change": kind(r["k"])} for r in q["rows"]])
        R.table(d, "Whole and fractional frequencies side by side", "All with the largest lags allowed and the same periods. Whole frequencies describe changes that return to where they started, fractional ones changes that last (Christopoulos and Leon-Ledesma 2011, Omay 2015).")
    if len(ks) > 1:
        w = {"ssr": "Sum of squared residuals", "bic": "Schwarz criterion", "ic": IC.get(x.get("ic"), "Criterion")}[q.get("by", "ssr")]
        f = pl.lines(ks, [q["crit"]], [w], w, "Frequency" if q["how"] != "cumic" else "Number of whole frequencies", height=330, markers=len(ks) < 12)
        f.add_vline(x=q["k"][-1], line=dict(color=pl.main()[2], width=1.8, dash="dash"))
        h = [(k, v) for k, v in zip(ks, q["crit"]) if k % 1 == 0]
        if len(h) < len(ks):
            f.add_scatter(x=[a for a, _ in h], y=[b for _, b in h], mode="markers", marker=dict(size=10, color=pl.main()[2]), name="Whole numbers", hovertemplate="%{x}: %{y:.5g}<extra></extra>")
        R.fig(f, f"Choice of the frequency: {say}", ("Smallest sum of squared residuals, with the largest lags allowed." if q.get("by") == "ssr" else "Smallest value of the criterion" + (", with the lags chosen again for every frequency." if q.get("by") == "ic" else ".")) + (" Points: whole numbers." if len(h) < len(ks) else ""))
        o = np.argsort(q["crit"])[:10]
        R.table(pd.DataFrame({"Frequency": [f"{ks[i]:g}" for i in o], w: [q["crit"][i] for i in o], **({} if q.get("by") == "ssr" else {"Sum of squares": [q["ssr"][i] for i in o]}), "Distance from the best": [q["crit"][i] - q["crit"][o[0]] for i in o]}), "The ten best frequencies")
    g = M.ls
    n = 2 * len(q["k"])
    ix = M.lf[-n:]
    w = q["wave"] @ g.b[ix]
    R.fig(pl.lines(p.time(z["t"]), [w / -g.b[0] if g.b[0] < 0 else w], ["Smooth shift"], "Shift of the long-run level" if g.b[0] < 0 else "Shift", zero=True, height=320), "Smooth change of the long-run level", "The Fourier terms divided by the adjustment speed.")
    d, m = ctab([g.names[i] for i in ix], g.b[ix], g.se[ix], g.df)
    v = g.wald(g.pick(ix))
    R.table(d, "Fourier terms", ST + f" Joint test: F({v['df']}, {g.df}) = {v['F']:.3f}, p {pval(v['p'])}" + (". The frequency was chosen by the data, so this p-value is too small." if len(ks) > 1 else "."), numbers=m)
    T = z.get("ftest")
    if T:
        R.table(pd.DataFrame([{"Test": "Chosen frequency", "F": cell(T["F"], 3) + star(T["p"]), "p-value": pval(T["p"]), "10%": "", "5%": "", "1%": ""}, {"Test": "Largest over all frequencies, bootstrap" if T["search"] else "Bootstrap", "F": cell(T["sup"], 3) + star(T["pb"]), "p-value": pval(T["pb"]), **{f"{l}%": cell(c, 3) for l, c in zip((10, 5, 1), T["cv"])}}]),
                "Are the Fourier terms needed?", "The null hypothesis is a model without them. " + ("The bootstrap repeats the search in every sample, so its p-value takes the choice of the frequency into account." if T["search"] else ""))
        R.fig(draws_fig([("F of the Fourier terms", T["draws"], T["sup"], T["cv"][1])]), "Bootstrap distribution without Fourier terms")
        m0, s1, s0 = T["M0"], M.tests(), T["M0"].tests()
        i1, i0 = g.ic(), m0.ls.ic()
        r = [("Joint F", s1["F"], s0["F"]), ("t on the dependent variable", s1["t"], s0["t"]), ("F on the regressors", s1["Fx"], s0["Fx"]), ("Adjustment speed", g.b[0], m0.ls.b[0])] + [(f"Long run, {a['name']}", a["b"], b["b"]) for a, b in zip(M.longrun()[:M.m], m0.longrun()[:M.m])]
        r += [("R², adjusted", g.ar2, m0.ls.ar2)] + [(k, i1[k], i0[k]) for k in ("AIC", "BIC", "HQ")]
        R.table(pd.DataFrame(r, columns=["", "With Fourier terms", "Without"]), "The same model with and without Fourier terms", "Same lags, same periods. The critical values differ between the two columns.")


def tab_den(R, z, p):
    x, f = p.time(z["t"]), None
    D = z["den"]
    now = np.column_stack([z["M"].y, z["M"].X])
    nc = min(2, len(D))
    f = pl.grid(int(np.ceil(len(D) / nc)), nc, [d["Series"] for d in D])
    for i, d in enumerate(D):
        for y, n, c, w in ((z["raw"][:, d["j"]], "Observed", "#b5a88c", 1.4), (now[:, d["j"]], "Denoised", pl.main()[0], 2.2)):
            f.add_scatter(x=x, y=y, mode="lines", line=dict(color=c, width=w), name=n, legendgroup=n, showlegend=i == 0, hovertemplate="%{y:.4g}", row=i // nc + 1, col=i % nc + 1)
    R.fig(pl.finish(f, 120 + 270 * int(np.ceil(len(D) / nc)), True), "Series before and after denoising")
    R.table(pd.DataFrame([{"Series": d["Series"], "Levels": d["levels"], "Noise, std. dev.": d["sigma"], "Threshold": d["threshold"], "Details kept, %": 100 * d["kept"]} for d in D]), "Denoising", "Universal threshold of Donoho and Johnstone (1994): noise × √(2 ln T). The tests treat the denoised series as data.")


def tab_asym(R, z):
    M = z["M"]
    if z["cuts"]:
        W = [{"Variable": v, "Thresholds of its change": ", ".join(f"{a:.5g}" for a in c), "Bands": len(c) + 1} for v, c in z["cuts"].items()]
        for a in W:
            a["Rule"] = {**BANDS, **SPLIT}[z["x"]["split"]]
        R.table(pd.DataFrame(W), "Thresholds", "Part [1] holds the smallest changes, the last part the largest." + (" The thresholds were estimated; the tests take them as known." if z["srch"] else ""))
    nx.regimes(R, z)
    S = M.symmetry()
    post.pairs(R, M)
    if S:
        n = pd.DataFrame(S)
        d = pd.DataFrame([{"Variable": a["Variable"], "Null hypothesis": a["Null"], "F": cell(a["F"], 3) + star(a["p"]), "Degrees of freedom": f"{a['df']}, {M.ls.df}", "p-value": pval(a["p"]), "At 5%": "Asymmetric" if a["p"] < .05 else "Symmetric"} for a in S])
        R.table(d, "Tests of symmetry", ST, numbers=n)
    nx.symmetry(R, z)
    nx.searched(R, z)
    J = {}
    for j, r in enumerate(M.regs):
        J.setdefault(r["src"], []).append(j)
    for s, js in J.items():
        if len(js) > 1:
            pl_ = [M.names[j] for j in js]
            R.fig(pl.lines(R.x, [M.W[:, j] for j in js], pl_, "Running sum", height=360, zero=True), f"Parts of {M.regs[js[0]]['var']}")
    post.driftcheck(R, M)


def tab_two(R, z):
    q = z["two"]
    n = pd.DataFrame([{k: r[k] for k in ("name", "b", "se", "t", "p", "lo", "hi")} for r in q["lr"]])
    d, n = ctab(n["name"], n["b"], n["se"])
    R.table(d, "First step: long-run coefficients", ST + " Normal inference is valid for the fully modified estimator.", numbers=n)
    m = q["sr"]
    d, n = ctab(m.names, m.b, m.se, m.df)
    c = m.ic()
    R.table(d, "Second step: short run", ST + f" Periods {m.n}, adjusted R² {m.ar2:.4f}, standard error {np.sqrt(m.s2):.4g}, AIC {c['AIC']:.4g}, BIC {c['BIC']:.4g}.", numbers=n)
    R.table(pd.DataFrame([{"Variable": a["Variable"], "Null hypothesis": a["Null"], "χ²": cell(a["chi2"], 3) + star(a["p"]), "Degrees of freedom": a["df"], "p-value": pval(a["p"])} for a in q["wald"]]), "Tests of symmetry, two steps", ST)
    M = z["M"]
    a = {r["name"]: r for r in M.longrun()}
    L = [r for r in q["lr"] if r["name"] in a]
    R.fig(coef_fig([r["name"] + e for r in L for e in (", one step", ", two steps")], [v for r in L for v in (a[r["name"]]["b"], r["b"])], [v for r in L for v in (a[r["name"]]["lo"], r["lo"])], [v for r in L for v in (a[r["name"]]["hi"], r["hi"])]), "Long run: one step and two steps")
    dg.tests(R, m, R.p.per, max(1, min(4, m.n // 10)))


# ================================================================ pages
TYPES = {"aardl": "Augmented ARDL", "baardl": "Bootstrap augmented ARDL", "faardl": "Fourier augmented ARDL", "fbaardl": "Fourier bootstrap augmented ARDL", "nardl": "Augmented nonlinear ARDL", "fanardl": "Fourier augmented nonlinear ARDL", "banardl": "Bootstrap augmented nonlinear ARDL", "fbanardl": "Fourier bootstrap augmented nonlinear ARDL"}


def nparts(o, k):
    """Number of parts of each split variable, for typed lags."""
    s, n = o.val.get("split", "zero"), o.val.get("nb")
    if s in ("typed", "q"):
        L = [len(a.replace(",", " ").split()) + 1 for a in str(o.val.get("cuts", "")).split(";") if a.strip()]
        return L * k if len(L) == 1 else L
    return [2 if s in ("zero", "mean") else int(n) if s == "n" else int(s[1]) + 1 if s[0] == "s" else int(s)] * k


def splitopts(o, xs, kind):
    """Which regressors are split, where, and the restrictions on their coefficients."""
    c = st.columns([1.8, 2, 1.3, 1.5])
    v = o.multi(c[0], "asym", "Split these regressors", xs, xs[:1])
    s = o.sel(c[1], "split", "Split by", BANDS if kind == "mt" else {**SPLIT, **{k: a for k, a in BANDS.items() if k not in SPLIT}} if kind == "fasym" else SPLIT)
    if s == "typed":
        o.text(c[2], "cuts", "Thresholds", "0", "Thresholds of the change of the regressor, separated by commas. Different ones for each variable: separate the lists with semicolons.")
    elif s == "q":
        o.text(c[2], "cuts", "Quantiles", ".25, .5, .75", "Between 0 and 1, separated by commas. Different ones for each variable: separate the lists with semicolons.")
    elif s == "n":
        o.int(c[2], "nb", "Number of bands", 6, 2, 30)
    elif s[0] == "s":
        o.num(c[2], "trim", "Smallest share of a band", .15, .02, .3, step=.01)
    o.tog(c[3], "share", "Same lags for all parts of a variable", True)
    if not v:
        st.warning("Choose at least one regressor to split.")
        st.stop()
    c = st.columns([1.9, 1.6, 1, 1.9])
    o.sel(c[0], "rest", "Restrictions", REST, help="The model is estimated again under these restrictions, and every table and test uses them.")
    d = o.tog(c[1], "drop", "Drop weak short-run terms", False, help="General to specific, one term at a time, until every short-run term is significant.")
    o.num(c[2], "dal", "Their level", .05, .001, .5, step=.01, fmt="%.3f", off=not d)
    if s == "zero":
        w = o.sel(c[3], "step", "Estimator", {"one": "One step", "fm": "One and two steps, fully modified", "ls": "One and two steps, least squares"}, help="Cho, Greenwood-Nimmo and Shin (2023) estimate the long run first, then the short run. Cases III and V.")
        if w == "fm":
            c = st.columns([1.9, 1.6, 2.9])
            o.int(c[0], "fbw", "Lags of the kernel, first step (0: automatic)", 0, 0, 60)
            o.tog(c[1], "pib", "Kernel weights in the one-sided part", False)
    if o.val["ic"] == "typed" and not o.val["share"]:
        k = nparts(o, len(v))
        if len(k) == len(v):
            n = sum(k)
            q = o.nums(st.columns([3, 3])[0], "plags", "Lags of the parts: " + ", ".join(v), ", ".join(["1"] * n), n, lo=-1, help=f"{', '.join(map(str, k))} numbers, the rises or largest changes first.")
            L, w, a0 = [int(a) for a in o.val["lags"].split(",")], [], np.r_[0, np.cumsum(k)]
            for i, a in enumerate(xs):
                w += [int(b) for b in q[a0[v.index(a)]:a0[v.index(a) + 1]]] if a in v else [L[1 + i]]
            o.val["lags"] = ", ".join(map(str, L[:1] + w))
    return v


def page(key, title, icon, text, ref, cmd, kind="lin", boot="no", B=499):
    header(title, icon, text, ref, cmd)
    p = panel()
    o = Opt(key, p)
    ty = ""
    with st.container(border=True, key="opt_" + key):
        if kind == "aug":
            ty = o.sel(st.columns([2.6, 3.4])[0], "type", "Model", TYPES, help="Eight models that share the three tests: linear or nonlinear, with or without smooth breaks, with tables or with a bootstrap.")
        asym, four = kind in ("asym", "mt", "fasym") or "nardl" in ty, kind in ("four", "fasym") or ty[:1] == "f"
        y, xs = spec(o, p, ic="bic" if asym else "aic", typed="1, 1, 1", nx=2)
        if asym:
            splitopts(o, xs, kind)
        else:
            c = st.columns([1.9, 1.6, 1, 1.9])
            d = o.tog(c[0], "drop", "Drop weak short-run terms", False, help="General to specific, one term at a time, until every short-run term is significant.")
            o.num(c[2], "dal", "Their level", .05, .001, .5, step=.01, fmt="%.3f", off=not d)
        h = fouropts(o, four) if four or kind != "aug" else "no"
        if kind != "aug":
            w = o.sel(st.columns([2.4, 4])[0], "den", "Wavelet denoising", {**({} if kind == "wave" else {"no": "None"}), "all": "All variables", "y": "Dependent variable", "x": "Regressors"})
            if w != "no":
                c = st.columns([2.2, 1.2, 1.2, 1.2])
                o.sel(c[0], "wav", "Filter", {"db4": "Daubechies 4", "sym8": "Symlet 8", "coif2": "Coiflet 2", "haar": "Haar, past values only"}, help="The last choice never uses later periods, but it follows a trending series with a delay.")
                o.int(c[1], "J", "Levels (0: all)", 0, 0, 12)
                o.sel(c[2], "soft", "Threshold", {"soft": "Soft", "hard": "Hard"})
        b = "b" in ty.replace("nardl", "")[:2] if ty else None
        infer(o, "mcn" if b else boot, B, k=asym, only=("mcn", "bvz", "fixed") if b else None, four=h not in ("no", "typed", "cum", "cumic"), need="none" if b is False else False)
        if kind == "aug":
            c = st.columns([1.2, 1.6, 1, 1.5, 1.5, 1.3])
            o.int(c[0], "arch", "ARCH errors, lags", 0, 0, 8, help="Zero: constant variance. Otherwise the three tests are also computed by maximum likelihood with ARCH errors.")
            w = o.tog(c[1], "pws", "Power by sample size", False, off=asym, help="Samples made from the estimated model with other lengths and other adjustment speeds.")
            o.int(c[2], "pwB", "Samples ", 1000, 100, 10000, step=100, off=not w)
            o.text(c[3], "pwT", "Periods (empty: T, 2T, 4T)", "")
            o.text(c[4], "pwv", "Adjustment speeds (empty: estimate)", "")
            o.tog(c[5], "pwn", "Without a relation", False, off=not w, help="The dependent variable is stationary and unrelated to the regressors: the first two tests should reject, the third should not.")
        if asym:
            nx.options(o, kind, len(p.df))
    r = run(o, lambda cb: fit(p, o.val, cb), "Estimate the model", "Bootstrap results depend on the random seed.")
    if not r:
        return
    z = r["out"]
    R = report(o, r, TYPES[z["x"]["type"]] if kind == "aug" else title)
    R.x, R.p = p.time(z["t"]), p
    asym = bool(z["M"].pairs())
    if kind == "aug":
        from . import aug
        z = {**z, "more": aug.theta}
    X_ = nx.tabs(z)
    T = ["Bounds tests", "Long run"] + ["Decision and cases"] * (kind == "aug") + ["Regimes"] * (kind == "mt") + ["Asymmetry"] * asym + ["Two steps"] * ("two" in z) + ["Smooth breaks"] * bool(z["four"]) + ["Denoising"] * bool(z["den"]) + list(X_)
    T += ["Short run", "Tests on coefficients", "Diagnostics", "Stability", "Multipliers", "Forecast", "Sensitivity"] + ["ARCH errors"] * ("arch" in z) + ["Power"] * ("pws" in z or "pwe" in z) + ["Order of integration", "Lags"]
    W = dict(zip(T, st.tabs(T)))
    L = [("Bounds tests", lambda: tab_bounds(R, z)), ("Long run", lambda: tab_long(R, z, p)), ("Asymmetry", lambda: tab_asym(R, z)), ("Two steps", lambda: tab_two(R, z)), ("Smooth breaks", lambda: tab_four(R, z, p)), ("Denoising", lambda: tab_den(R, z, p)), ("Short run", lambda: tab_short(R, z)), ("Diagnostics", lambda: tab_diag(R, z, p)),
         ("Stability", lambda: stab(R, z["M"].res, p, z["t"][z["M"].start:])), ("Multipliers", lambda: tab_mult(R, z, p=p)), ("Tests on coefficients", lambda: post.tab_tests(R, z)), ("Forecast", lambda: post.tab_fore(R, z, p)), ("Sensitivity", lambda: post.tab_sens(R, z)), ("Order of integration", lambda: pre.tab(R, z, p, z["raw"], z["t"])), ("Lags", lambda: tab_lags(R, z))]
    if kind == "aug":
        L += [("Decision and cases", lambda: aug.tab_cases(R, z, p)), ("ARCH errors", lambda: aug.tab_arch(R, z, p)), ("Power", lambda: aug.tab_power(R, z))]
    if kind == "mt":
        L.append(("Regimes", lambda: nx.tab_regimes(R, z)))
    for n, fn in L + [(n, lambda f=f: f(R, z, p)) for n, f in X_.items()]:
        if n in W:
            with W[n]:
                fn()
    R.export()


def page_linear():
    page("ardl", "ARDL and bounds tests", "conversion_path", "Long-run relations between series that may be stationary or integrated of order one. Three tests, six sources of critical values, and a bootstrap that needs no bounds.",
         "Pesaran, Shin and Smith (2001), Kripfganz and Schneider (2020, 2023), McNown, Sam and Goh (2018), Bertelli, Vacca and Zoia (2022)", "ardl, ardlbounds, lrmbounds, bootdiag, jointdiag")


def page_aug():
    page("aardl", "Augmented ARDL", "join_full", "Three tests together separate a true long-run relation from the two degenerate cases. Eight models: linear or nonlinear, with smooth breaks, with tables or a bootstrap.",
         "Sam, McNown and Goh (2019), McNown, Sam and Goh (2018), Bertelli, Vacca and Zoia (2022), Stewart (2025)", "aardl, ardl3", kind="aug")


def page_fourier():
    page("ardlf", "Fourier and bootstrap ARDL", "waves", "Structural change of unknown form and date, captured by sine and cosine terms with whole or fractional frequencies. The bootstrap chooses the frequency again in every sample.",
         "Yilanci, Bozoklu and Gorus (2020), Solarin (2019), McNown, Sam and Goh (2018), Bertelli, Vacca and Zoia (2022)", "fbardl, faardl, fbaardl", kind="four", boot="mcn")


def page_asym():
    page("nardl", "Nonlinear ARDL (NARDL)", "call_split", "Rises and falls of a regressor may have different effects in the long run and in the short run. Bootstrap tests of symmetry, two-step estimation, and checks that the asymmetry is not a drift.",
         "Shin, Yu and Greenwood-Nimmo (2014), Cho, Greenwood-Nimmo and Shin (2023), Golitsis and Szamosi (2026)", "nardlkit, nardl, twostep_nardl", kind="asym")


def page_mt():
    page("mtnardl", "Multiple-threshold NARDL", "stacked_bar_chart", "Small, medium and large changes of a regressor may have different effects. Quartiles, quintiles, deciles, any quantiles, typed or estimated thresholds.",
         "Pal and Mitra (2015, 2016), Shin, Yu and Greenwood-Nimmo (2014)", "mtnardl, tnardl", kind="mt")


def page_fasym():
    page("fnardl", "Fourier NARDL", "airwave", "Asymmetric effects together with smooth structural change. The frequency may be whole or fractional, and the bootstrap searches it again.",
         "Shin, Yu and Greenwood-Nimmo (2014), McNown, Sam and Goh (2018), Bertelli, Vacca and Zoia (2022)", "fbnardl, fanardl, fbanardl", kind="fasym", boot="mcn")


def page_wave():
    page("ardlw", "Wavelet-denoised ARDL", "graphic_eq", "Noise is removed from the series with wavelets before the model is estimated, so short bursts do not hide the long run.",
         "Jammazi, Lahiani and Nguyen (2015), Donoho and Johnstone (1994)", "wavenardl", kind="wave")
