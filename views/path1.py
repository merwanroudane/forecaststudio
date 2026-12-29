"""Paths of the parameters in unstable environments: regressions, local projections, instruments, weak instruments. Also the settings shared with the vector autoregression."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from engine import diag as G, lsq, post as PE, tvpath as P
from engine.base import CHI2, ModelError
from ui import plots as pl
from ui.colors import CAT
from ui.kit import Opt, advanced, header, panel, report, run
from ui.report import cell, pval
from . import surf, sysdiag
from .brkkit import build, changing, equation, split
from .common import star
from .regkit import STARS, coeftab, fixed, irfgrid, order, testtab

S_ = "session"
KIND = {"ols": "Least squares", "2sls": "Instruments, two-stage least squares", "gmm": "Instruments, GMM", "weak": "Weak instruments"}
HELP_C = "c is the size of the movement: about c standard errors of the constant estimate over the whole sample. Every value from 0 to the largest is tried and the data give each a weight."


def settings(o, sep, L0="auto"):
    """How much the parameters may move, lags of the long-run variance, separate movements."""
    c = st.columns([1.1, 1.1, 2, 1.6, 1.1])
    o.num(c[0], "cmax", "Largest c", 50., 1., 400., step=5., help=HELP_C)
    o.num(c[1], "cst", "Step of c", 5., .5, 50., step=1.)
    o.sel(c[2], "sep", "Movement", sep, help="With separate movements every group has its own c, so one can stay constant while another moves.")
    a = o.sel(c[3], "Lm", "Lags of the long-run variance", {"auto": "Automatic", "typed": "Typed by me"}, index=0 if L0 == "auto" else 1, help="Of the scores. Automatic: none for one period ahead by least squares; otherwise the cube root of the number of periods, and at least the horizon.")
    o.int(c[4], "L", "Lags ", 0, 0, 60, off=a == "auto")
    o.sel(st.columns([2.6, 4])[0], "wt", "Weights of the values of c", {"each": "Marginal likelihood, every parameter counted", "one": "Formula as printed, one term"}, help="The weight of c holds a term that charges for movement. Counted for every parameter it is the marginal likelihood of their random walks. The printed formula and the command tvpreg count it once: the same with one parameter, but with many it goes to the largest c even when nothing moves. Choose it to repeat the results of tvpreg.")


def grid(x):
    g = np.arange(0, x["cmax"] + 1e-9, x["cst"])
    return g if len(g) > 1 else np.array([0., x["cmax"]])


def qtable(R, rows, n, title="Do the parameters move? qLL test"):
    """rows: name, statistic, number of parameters."""
    N, d = [], []
    for nm, v, k in rows:
        cv, pv = P.qllp(v, n, k)
        N.append({"Parameters": nm, "Number": k, "qLL": v, "10% critical value": cv[0], "5% critical value": cv[1], "1% critical value": cv[2], "p-value": pv})
        d.append(N[-1] | {"Number": str(k), "qLL": cell(v, 3) + ("***" if v < cv[2] else "**" if v < cv[1] else "*" if v < cv[0] else ""), "p-value": pval(pv)})
    R.table(pd.DataFrame(d), title, STARS + " Elliott and Müller (2006). Null hypothesis: the parameters are constant. Reject when the statistic is below, more negative than, the critical value. Published values up to ten parameters, simulated ones beyond.", numbers=pd.DataFrame(N))


def weights(R, T, names, title="How much do they move? Weights of the values of c"):
    """T: Path objects by name."""
    f = go.Figure()
    d = []
    for j, (nm, q) in enumerate(T.items()):
        for b in np.unique(q.pos):
            w = q.W[np.flatnonzero(q.pos == b)[0]]
            lab = nm if len(np.unique(q.pos)) == 1 else f"{nm}{', ' if nm else ''}{names[b]}"
            f.add_bar(x=[f"{c:g}" for c in q.gr], y=100 * w, name=lab or "Weight", marker_color=CAT[len(d) % len(CAT)], hovertemplate="c = %{x}: %{y:.1f}%")
            d.append({"Group": lab or "All parameters", "Average c": float(w @ q.gr), "Most likely c": f"{q.gr[int(w.argmax())]:g}", "Weight of no movement, %": 100 * w[0], "Weight of the largest c, %": 100 * w[-1]})
    f.update_xaxes(title_text="c", type="category")
    f.update_yaxes(title_text="Weight, %")
    R.fig(pl.finish(f, 330, len(d) > 1), title)
    R.table(pd.DataFrame(d), "Estimated size of the movement", HELP_C)
    if max(a["Weight of the largest c, %"] for a in d) > 40:
        R.note("Much of the weight is on the largest c. Try a larger one: the parameters may move more than allowed.", "warning")


def moving(R, q, j, name, xx, extra=""):
    """The path of one parameter for every c."""
    g = q.gr
    k = np.unique(np.linspace(0, len(g) - 1, min(6, len(g))).round().astype(int))
    f = go.Figure()
    for a, i in enumerate(k):
        f.add_scatter(x=xx, y=q.const[j] + q.x[:, j] - q.R[g[i]][:, j], mode="lines", line=dict(color=CAT[a % len(CAT)], width=1.7), name=f"c = {g[i]:g}", hovertemplate="%{y:.4g}")
    f.add_scatter(x=xx, y=q.b[:, j], mode="lines", line=dict(color=pl.INK, width=3), name="Weighted path", hovertemplate="%{y:.4g}")
    R.fig(pl.finish(f, 400, True), f"{name}: the path for each size of movement", "The estimate is the average of these paths with the weights of the data. " + extra)


# ================================================================ the page
def page():
    header("Parameter paths in unstable environments", "moving", "The whole path of each parameter when the economy is unstable: regressions, local projections at any horizon, equations with instruments and with weak instruments. No model of the change has to be chosen.",
           "Müller and Petalas (2010); Inoue, Rossi and Wang (2024); Inoue, Rossi, Wang and Zhou (2025); Elliott and Müller (2006)", "tvpreg, tvpplot")
    p = panel()
    o = Opt("tvpath", p)
    with st.container(border=True, key="opt_tvpath"):
        k = o.sel(st.columns([2, 4])[0], "kind", "Estimate by", KIND)
        y, xs, c = equation(o, p, 1, need=0)
        changing(o, c, None, xs, "Coefficients that may move")
        used = [y] + xs
        pool = [v for v in p.vars if v not in used]
        if k == "ols":
            c = st.columns([2.6, 1.6, 1.6])
            o.multi(c[0], "ys", "More dependent variables, same regressors", pool, [], mx=3, help="A system of equations: the covariances of the errors get a path too.")
            used += list(o.val["ys"])
        else:
            if len(pool) < 2:
                st.warning("Instruments need at least one endogenous regressor and one instrument outside the equation.")
                st.stop()
            c = st.columns([1.8, 2, 1.8])
            en = o.multi(c[0], "en", "Endogenous regressors", pool, pool[:1], mx=3)
            iv = o.multi(c[1], "iv", "Instruments", [v for v in pool if v not in en], [v for v in pool if v not in en][:1], mx=6)
            o.tog(c[2], "fst", "First stage may move too", True, off=k == "weak")
            if not en or len(iv) < len(en):
                st.warning("Choose the endogenous regressors and at least as many instruments.")
                st.stop()
            used += en + iv
        c = st.columns([1.6, 1.6, 2, 1.4])
        o.text(c[0], "hs", "Horizons", "0", help="0: an ordinary regression. 0:12 or 0 4 8: local projections, the dependent variable that many periods ahead.")
        o.tog(c[1], "cum", "Add up over the horizon", False, help="The sum from the current period to the horizon, for multipliers and changes in the level.")
        o.tog(c[2], "lagged", "Endogenous regressor of the current period", True, off=k == "ols", help="Off: the endogenous regressor is also taken at the horizon, and added up when the sum is asked for, as for a multiplier.")
        o.tog(c[3], "var", "Variances may move too", True)
        with advanced("Movement, covariance, bands, figures"):
            settings(o, {"one": "The same c for all", "two": "One c for coefficients, one for variances"} | ({} if k in ("ols", "weak") else {"three": "First stage, equation, variances"}))
            c = st.columns([2, 1.1, 1, 1.8, 1.2])
            o.sel(c[0], "tri", "Variances as", {"tri": "Links and log standard deviations", "cov": "Variances and covariances"})
            o.int(c[1], "B", "Draws", 1000, 200, 10000, step=200)
            o.int(c[2], "seed", "Seed", 1, 0, 10 ** 6)
            o.sel(c[3], "shd", "Shade the periods where this is above zero", ["no"] + list(p.vars), help="A dummy variable, for example recessions.")
            o.int(c[4], "ma", "Smooth the figures over", 1, 1, 61, help="Periods of a centred moving average of the drawn path. The tables keep the estimates.")
            o.band(st.columns([1.2, 5])[0])
        fixed(o, p, used)
    r = run(o, lambda cb: est(o.val, p, cb), "Estimate the paths")
    if not r:
        return
    z, x = r["out"], r["val"]
    R = report(o, r, "Parameter paths")
    F = z["F"]
    f0 = F[0]
    qv, qp = f0["P"].qll, P.qllp(f0["P"].qll, f0["n"], f0["P"].q)[1]
    C = {"Periods": str(len(z["y"])), "Parameters that may move": str(f0["P"].q), "Horizons": ", ".join(str(f["h"]) for f in F[:6]) + (" …" if len(F) > 6 else ""), "qLL": cell(qv, 3), "p-value": pval(qp), "Average c": cell(float(f0["P"].W[0] @ f0["P"].gr), 3)}
    if x["kind"] != "ols":
        C["Robust F of the first stage"] = cell(min(a[1] for a in f0["F"]), 2)
    R.cards(C)
    L = {"Do they move?": t_test, "Paths": t_path}
    if len(F) > 1:
        L["Across horizons"] = t_hor
    if x["kind"] != "ols":
        L["Instruments"] = t_iv
    L |= {"Two dates": t_dates, "Variances": t_var, "Constant parameters": t_const, "Sensitivity": t_sens, "Residual checks": t_res, "Order of integration": lambda R, z, x, p: order(R, z, p, z["N"], z["D"], z["t"])}
    for f, c in zip(L.values(), st.tabs(list(L))):
        with c:
            f(R, z, x, p)
    R.export()


def horizons(s):
    out = []
    try:
        for a in s.replace(",", " ").replace("/", ":").split():
            if ":" in a:
                u = [int(b) for b in a.split(":")]
                out += range(u[0], u[-1] + 1, u[1] if len(u) == 3 else 1)
            else:
                out.append(int(a))
    except ValueError:
        raise ModelError("Write the horizons as numbers: 0, or 0 4 8, or 0:12.") from None
    out = sorted(set(out))
    if not out or out[0] < 0 or len(out) > 61:
        raise ModelError("Choose between 1 and 61 horizons, zero or more.")
    return out


def est(x, p, cb):
    k = x["kind"]
    ys, en, iv = (x["ys"], [], []) if k == "ols" else ([], x["en"], x["iv"])
    sh = [] if x["shd"] == "no" else [x["shd"]]
    z = build(p, x, extra=[*ys, *en, *iv])
    Hs = horizons(x["hs"])
    n = len(z["y"])
    if n - Hs[-1] < 25:
        raise ModelError("The last horizon leaves fewer than 25 periods.")
    if np.any(np.diff(z["at"]) != 1) and Hs[-1]:
        raise ModelError("Horizons need periods without gaps. Remove the lags or terms that leave holes in the sample.")
    a, _ = split(z, x["chg"])
    z["a"], z["en"], z["iv"], z["ys"] = a, [z["SN"][v] for v in en], [z["SN"][v] for v in iv], [z["N"][0]] + [z["SN"][v] for v in ys]
    g = lambda vs: np.column_stack([z["S"][v][z["at"]] for v in vs]) if vs else np.empty((n, 0))
    z["Yd"], z["En"], z["Iv"] = np.column_stack([z["y"], g(ys)]), g(en), g(iv)
    if sh:
        s = p.df.set_index("_t")[sh[0]].reindex(z["tm"]).to_numpy(float)
        z["shade"] = (np.nan_to_num(s) > 0).astype(int)
    F = []
    for i, h in enumerate(Hs):
        F.append(fit(z, x, h))
        cb(.95 * (i + 1) / len(Hs))
    z["F"] = F
    z["pre"] = PE.orders(z["N"], z["D"])
    return z


def lag(x, n, h):
    return x["L"] if x["Lm"] == "typed" else 0 if x["kind"] == "ols" and h == 0 else max(h, int(n ** (1 / 3)))


def fit(z, x, h, L=None, cs=None):
    """One horizon: the Path, names, roles and the structural coefficients."""
    kd, tri, cum = x["kind"], x["tri"] == "tri", x["cum"]
    n = len(z["y"]) - h
    Y, W, I = P.ahead(z["Yd"], h, cum), z["Z"][:n], z["Iv"][:n]
    L = lag(x, n, h) if L is None else L
    nm, m1 = z["nm"], W.shape[1]
    r = dict(h=h, n=n, L=L, tm=z["tm"][:n])
    if kd == "ols":
        k = Y.shape[1]
        M = P.linear(Y, W, tri)
        nb = k * m1
        names = [(f"{e}: " if k > 1 else "") + a for e in z["ys"] for a in nm]
        role = ["coef"] * nb
        mv = [i * m1 + j for i in range(k) for j in z["a"]]
        eq = z["ys"]
        r["X"] = W
    else:
        E = z["En"][:n] if x["lagged"] else P.ahead(z["En"], h, cum)
        a = E.shape[1]
        eq = z["en"] + [z["ys"][0]]
        zn = z["iv"] + nm
        m = len(zn)
        r |= dict(E=E, I=I, W=W, a=a, m=m, m1=m1, F=P.firstF(E, W, I, L), Fy=P.firstF(Y[:, :1], W, I, L)[0])
        b0, u0, s0, J = P.twostage(Y[:, 0], E, W, I, kd == "gmm", L)
        r |= dict(b0=b0, s0=s0, J=J, u0=u0, X=np.column_stack([E, W]))
        first = [f"{e} ← {q}" for e in z["en"] for q in zn]
        if kd == "weak":
            Q = np.column_stack([I, W])
            M = P.linear(np.column_stack([E, Y[:, 0]]), Q, tri)
            nb = (a + 1) * m
            names = first + [f"{z['ys'][0]} ← {q}, reduced form" for q in zn]
            role = ["first"] * (a * m) + ["red"] * m
            mv = list(range(nb))
            R_ = I - W @ np.linalg.lstsq(W, I, rcond=None)[0] if m1 else I
            r["Mw"] = R_.T @ R_ / n
        else:
            M = P.instrument(Y[:, 0], E, W, I, kd == "gmm", L, tri)
            nb = M["nb"]
            names = first + z["en"] + nm
            role = ["first"] * (a * m) + ["coef"] * (a + m1)
            mv = (list(range(a * m)) if x["fst"] else []) + [a * m + i for i in range(a)] + [a * m + a + j for j in z["a"]]
    k = len(eq)
    if tri:
        names += [f"Link of {eq[i]} with {eq[j]}" for i, j in P.pairs(k)] + [f"Log standard deviation, {e}" for e in eq]
        role += ["link"] * (k * (k - 1) // 2) + ["sd"] * k
    else:
        names += [f"Variance, {eq[i]}" if i == j else f"Covariance, {eq[i]} and {eq[j]}" for j in range(k) for i in range(j, k)]
        role += ["v" if i == j else "c" for j in range(k) for i in range(j, k)]
    q = len(names)
    mv = mv + (list(range(nb, q)) if x["var"] else [])
    if not mv:
        raise ModelError("Choose at least one parameter that may move.")
    bl = None
    if x["sep"] != "one":
        bl = [0 if i < nb else 1 for i in range(q)]
        if x["sep"] == "three" and kd in ("2sls", "gmm"):
            bl = [2 if role[i] == "first" else v for i, v in enumerate(bl)]
    T = P.Path(M["th"], M["s"], M["H"], L, mv, grid(x) if cs is None else cs, x["level"] / 100, bl, x["wt"] == "each")
    r |= dict(P=T, names=names, role=role, nb=nb, k=k, eq=eq, tri=tri, Y=Y, mv=mv)
    ix = list(T.ix)
    # what is shown: coefficients of the equation, with their paths
    if kd == "weak":
        D = P.structural(T.draws(x["B"], x["seed"])[:, :, :nb], r["a"], r["m"], r["m1"], r["Mw"])
        e = (1 - x["level"] / 100) / 2
        lo, md, hi = np.quantile(D, [e, .5, 1 - e], axis=0)
        r["S"] = dict(names=z["en"] + nm, b=md, lo=lo, hi=hi, const=r["b0"], se=r["s0"], sd=(hi - lo) / 3.92)
    else:
        w = [i for i in range(nb) if role[i] == "coef"]
        full = lambda A, c: np.column_stack([A[:, ix.index(i)] if i in ix else np.full(n, c[i]) for i in w])
        V = np.sqrt(np.maximum(np.diag(np.linalg.pinv(M["H"]) @ P._nw(M["s"], L) @ np.linalg.pinv(M["H"])), 0) / n)
        zero = np.zeros(q)
        r["S"] = dict(names=[names[i] for i in w], b=full(T.b, T.th), lo=full(T.lo, T.th), hi=full(T.hi, T.th), const=T.th[w], se=r["s0"] if kd != "ols" else V[w], sd=full(T.se, zero))
        r["w"] = w
    r["mov"] = [i for i in range(len(r["S"]["names"])) if np.ptp(r["S"]["b"][:, i]) > 0]
    # covariances of the errors at every date
    Th = T.fulltheta()[:, nb:]
    r["Sig"] = sigma(Th, k, tri)
    return r


def sigma(T, k, tri):
    n = len(T)
    if tri:
        A = np.repeat(np.eye(k)[None], n, 0)
        for a, (i, j) in enumerate(P.pairs(k)):
            A[:, i, j] = T[:, a]
        Q = np.linalg.inv(A) * np.exp(T[:, None, -k:])
        return Q @ Q.swapaxes(1, 2)
    S = np.empty((n, k, k))
    q = 0
    for j in range(k):
        for i in range(j, k):
            S[:, i, j] = S[:, j, i] = T[:, q]
            q += 1
    e, U = np.linalg.eigh(S)
    e = np.maximum(e, 1e-8 * np.abs(e).max())
    return (U * e[:, None]) @ U.swapaxes(1, 2)


def pickh(R, z, key):
    F = z["F"]
    if len(F) == 1:
        return F[0]
    h = st.selectbox("Horizon", [f["h"] for f in F], key=f"{R.key}_{key}", persist_state=S_)
    return next(f for f in F if f["h"] == h)


def smooth(v, m):
    return v if m < 2 else pd.DataFrame(v).rolling(m, center=True, min_periods=1).mean().to_numpy()


def shaded(f, z, xx, n):
    if "shade" in z:
        s = z["shade"][:n]
        g = np.r_[0, np.flatnonzero(np.diff(s)) + 1, n]
        for a, b in zip(g[:-1], g[1:]):
            if s[a]:
                f.add_vrect(x0=xx[a], x1=xx[min(b, n - 1)], fillcolor="rgba(120,110,90,.16)", line_width=0, row="all", col="all")
    return f


def t_test(R, z, x, p):
    f = pickh(R, z, "hq")
    T = f["P"]
    ix = list(T.ix)
    n_ = [f["names"][i] for i in ix]
    ro = [f["role"][i] for i in ix]
    G_ = [("All of them together", list(range(T.q)))]
    for lab, w in (("Coefficients of the equation", ("coef",)), ("First stage", ("first",)), ("Reduced form of the equation", ("red",)), ("Variances and covariances", ("link", "sd", "v", "c"))):
        j = [i for i, a in enumerate(ro) if a in w]
        if 0 < len(j) < T.q:
            G_.append((lab, j))
    rows = [(a, T.qll_of(j), len(j)) for a, j in G_]
    pv = P.qllp(rows[0][1], f["n"], T.q)[1]
    R.note("At 5% the parameters are not constant." if pv < .05 else "The test does not find movement at 5%. Small movements are hard to detect: read the bands of the paths as well.", "success" if pv < .05 else "info")
    qtable(R, rows, f["n"], "Do the parameters move? qLL test" + ("" if len(z["F"]) == 1 else f", horizon {f['h']}"))
    if T.q > 1:
        one = [(n_[i], T.qll_of([i]), 1) for i in range(T.q)]
        qtable(R, one, f["n"], "One parameter at a time")
        R.fig(pl.bars([a[0] for a in one], [[a[1] for a in one]], "qLL", height=380).add_hline(y=P.QLL[1, 0], line=dict(color=pl.main()[2], width=1.8, dash="dash")), "qLL of each parameter", "Dashed: 5% critical value. Bars that go below it reject a constant parameter.")
    nb = {0: "coefficients", 1: "variances", 2: "first stage"}
    u = {i: nb[b] for i, b in enumerate(np.unique(T.block))}
    weights(R, {"": T}, u)
    if len(z["F"]) > 1:
        d = [(f"Horizon {q['h']}", q["P"].qll, q["P"].q) for q in z["F"]]
        qtable(R, d, f["n"], "All the parameters, horizon by horizon")


def t_path(R, z, x, p):
    f = pickh(R, z, "hp")
    S, n, xx = f["S"], f["n"], p.time(f["tm"])
    m = f["mov"]
    if not m:
        st.info("No coefficient of the equation moves.")
        return
    s = lambda a: smooth(S[a], x["ma"])
    b, lo, hi = s("b"), s("lo"), s("hi")
    q = pl.panels(xx, [b[:, i] for i in m], [S["names"][i] for i in m], "Coefficient", bands=[(lo[:, i], hi[:, i]) for i in m])
    nc = min(3, len(m))
    for j, i in enumerate(m):
        q.add_hline(y=float(S["const"][i]), line=dict(color=pl.main()[2], width=1.6, dash="dash"), row=j // nc + 1, col=j % nc + 1)
    lab = [p.tlab(a) for a in f["tm"]]
    D = pd.concat([pd.DataFrame({"Period": lab, "Coefficient": S["names"][i], "Estimate": S["b"][:, i], "Lower": S["lo"][:, i], "Upper": S["hi"][:, i]}) for i in m])
    R.fig(shaded(q, z, xx, n), "Coefficients over time" + ("" if len(z["F"]) == 1 else f", horizon {f['h']}"), f"{x['level']}% bands. Dashed: the constant estimate." + (" Shaded: " + x["shd"] + " above zero." if "shade" in z else "") + (f" Moving average of {x['ma']} periods." if x["ma"] > 1 else "") + (" Median of the draws: with weak instruments the mean does not exist." if x["kind"] == "weak" else ""), data=D)
    if len(m) > 1:
        j = st.selectbox("Coefficient drawn alone", m, format_func=lambda i: S["names"][i], key=f"{R.key}_one", persist_state=S_)
        g = pl.lines(xx, [b[:, j]], [S["names"][j]], "Coefficient", bands=[(lo[:, j], hi[:, j])])
        g.add_hline(y=float(S["const"][j]), line=dict(color=pl.main()[2], width=1.8, dash="dash"), annotation_text="constant")
        R.fig(shaded(g, z, xx, n), S["names"][j])
        surf.pairs(R, p, f["tm"], np.column_stack([(S["b"][:, i] - S["const"][i]) / np.maximum(S["sd"][:, i], 1e-300) for i in m]), [S["names"][i] for i in m], "Distance from the constant coefficients", "Standard errors", "Beyond 2 in either direction the coefficient of that period differs from the constant one.")
    rows = []
    for i in m:
        v, l, h = S["b"][:, i], S["lo"][:, i], S["hi"][:, i]
        rows.append({"Coefficient": S["names"][i], "Constant": S["const"][i], "Average of the path": v.mean(), "Smallest": v.min(), "When": lab[int(v.argmin())], "Largest": v.max(), "When ": lab[int(v.argmax())], "At the end": v[-1], "Band at the end": f"[{cell(l[-1], 4)}, {cell(h[-1], 4)}]", "Zero outside the band, % of periods": 100 * np.mean((l > 0) | (h < 0)), "Constant outside, %": 100 * np.mean((l > S["const"][i]) | (h < S["const"][i]))})
    R.table(pd.DataFrame(rows), "Summary of the paths")
    if x["kind"] == "weak" or "fst" in x and x["fst"] and x["kind"] != "ols":
        T = f["P"]
        w = [j for j, i in enumerate(T.ix) if f["role"][i] == "first"]
        if w:
            R.fig(pl.panels(xx, [T.b[:, j] for j in w], [f["names"][T.ix[j]] for j in w], "Coefficient", bands=[(T.lo[:, j], T.hi[:, j]) for j in w]), "First stage over time")


def t_hor(R, z, x, p):
    F = z["F"]
    nm = F[0]["S"]["names"]
    c = st.columns([1.6, 3])
    j = c[0].selectbox("Response to", list(range(len(nm))), index=min(len(nm) - 1, 1 if x["kind"] == "ols" and z["con"] else 0), format_func=lambda i: nm[i], key=f"{R.key}_hj", persist_state=S_)
    hs = np.array([f["h"] for f in F])
    n = F[-1]["n"]
    tm = F[-1]["tm"]
    d = c[1].multiselect("Dates", list(range(n)), [int(a) for a in np.linspace(0, n - 1, 5).round()[1:4]], format_func=lambda i: p.tlab(tm[i]), key=f"{R.key}_hd", max_selections=5, persist_state=S_) or [n - 1]
    A = {a: np.column_stack([f["S"][a][:n, j] for f in F]) for a in ("b", "lo", "hi")}
    co, se = np.array([f["S"]["const"][j] for f in F]), np.array([f["S"]["se"][j] for f in F])
    irfgrid(R, [(p.tlab(tm[i]), hs, A["b"][i], A["lo"][i], A["hi"][i], {"Constant parameters": co}) for i in d], f"Response to {nm[j]} at each date", f"{x['level']}% bands. The date is that of the regressor.", xtitle="Horizon")
    f = go.Figure()
    for a, i in enumerate(d):
        f.add_scatter(x=hs, y=A["b"][i], mode="lines+markers", name=p.tlab(tm[i]), line=dict(color=CAT[a % len(CAT)], width=2.4), hovertemplate="%{y:.4g}")
    f.add_scatter(x=hs, y=co, mode="lines", name="Constant parameters", line=dict(color=pl.INK, width=2, dash="dash"), hovertemplate="%{y:.4g}")
    f.add_hline(y=0, line=dict(color="#8a7a5c", width=1))
    f.update_xaxes(title_text="Horizon")
    f.update_yaxes(title_text="Response")
    R.fig(pl.finish(f, 380, True), "The dates together")
    surf.over(R, p, tm, hs, A["b"], f"Response to {nm[j]}", "Horizon", vname="Response")
    k = np.unique(np.linspace(0, len(F) - 1, min(6, len(F))).round().astype(int))
    q = pl.panels(p.time(tm), [A["b"][:, i] for i in k], [f"Horizon {hs[i]}" for i in k], "Response", bands=[(A["lo"][:, i], A["hi"][:, i]) for i in k])
    R.fig(shaded(q, z, p.time(tm), n), "Each horizon through time")
    R.table(pd.DataFrame([{"Horizon": int(h), "Constant": f"{cell(co[i], 4)} ({cell(se[i], 4)})", **{p.tlab(tm[a]): f"{cell(A['b'][a, i], 4)} [{cell(A['lo'][a, i], 4)}, {cell(A['hi'][a, i], 4)}]" for a in d}, "qLL of all the parameters": cell(F[i]["P"].qll, 2) + star(P.qllp(F[i]["P"].qll, F[i]["n"], F[i]["P"].q)[1])} for i, h in enumerate(hs)]), f"Response to {nm[j]}", "Standard errors of the constant estimate in parentheses, bands in brackets. " + STARS)


def t_iv(R, z, x, p):
    f = pickh(R, z, "hi")
    a, m, m1, n, L = f["a"], f["m"], f["m1"], f["n"], f["L"]
    m2 = m - m1
    d = [{"Endogenous regressor": e, "F, usual": F, "F, robust": Fr, "Partial R²": r2, "Strong?": "yes" if Fr > 10 else "doubtful" if Fr > 5 else "weak"} for e, (F, Fr, r2) in zip(z["en"], f["F"])]
    R.table(pd.DataFrame(d), "Strength of the instruments", f"Robust: {L} lags. A common rule asks for more than 10." + (" With several endogenous regressors each F looks at one of them alone." if a > 1 else ""))
    if min(q["F, robust"] for q in d) < 10 and x["kind"] != "weak":
        R.note("The instruments look weak. Choose “Weak instruments” above and compare: the bands below come from both.", "warning")
    Y, E, W, I = f["Y"][:, 0], f["E"], f["W"], f["I"]
    V = E - np.column_stack([I, W]) @ np.linalg.lstsq(np.column_stack([I, W]), E, rcond=None)[0]
    Q = np.column_stack([V, E, W])
    b = np.linalg.lstsq(Q, Y, rcond=None)[0]
    H = np.linalg.pinv(Q.T @ Q)
    C = (H @ (P._nw(Q * (Y - Q @ b)[:, None], L) * n) @ H)[:a, :a]
    w = float(b[:a] @ np.linalg.pinv(C) @ b[:a])
    rows = [("Endogeneity, robust Wald", w, float(CHI2.sf(w, a)), "least squares would be enough"), ("Instruments in the reduced form, Anderson and Rubin", f["Fy"][1] * m2, float(CHI2.sf(f["Fy"][1] * m2, m2)), "the endogenous regressors have no effect; valid with weak instruments")]
    if f["J"][1]:
        rows.append((f"Overidentification, J with {f['J'][1]} restriction{'s' if f['J'][1] > 1 else ''}", f["J"][0], float(CHI2.sf(f["J"][0], f["J"][1])), "all the instruments are valid"))
    testtab(R, rows, "Tests of the instruments with constant parameters", STARS + ("" if f["J"][1] else " As many instruments as endogenous regressors: their validity cannot be tested."))
    # strength at each date
    zz = z | {}
    g = fit(zz, x | {"kind": "weak"}, f["h"]) if x["kind"] != "weak" else f
    T = g["P"]
    X_ = T.draws(400, 1)
    xx = p.time(f["tm"])
    Fs = []
    for i in range(a):
        A = X_[:, :, i * m:i * m + m2]
        c = A - A.mean(0)
        C = np.einsum("bti,btj->tij", c, c) / 399
        v = T.b[:, i * m:i * m + m2]
        Fs.append(np.einsum("ti,ti->t", v, np.linalg.solve(C, v[..., None])[..., 0]) / m2)
    q = pl.panels(xx, Fs, z["en"], "F")
    for i in range(a):
        q.add_hline(y=10, line=dict(color=pl.main()[2], width=1.6, dash="dash"), row=i // 3 + 1, col=i % 3 + 1)
    R.fig(shaded(q, z, xx, n), "Strength of the instruments at each date", "From the path of the first stage and its covariance. Dashed: 10. The instruments may be strong in some periods only.", data=pd.DataFrame(np.array(Fs).T, columns=z["en"]).assign(Period=[p.tlab(v) for v in f["tm"]]))
    s = f if x["kind"] != "weak" else fit(zz, x | {"kind": "2sls", "fst": True}, f["h"])
    it = []
    for i in range(a):
        u, v = s["S"], g["S"]
        it.append((z["en"][i], xx, v["b"][:, i], v["lo"][:, i], v["hi"][:, i], {"Strong instruments": u["b"][:, i], "Its lower limit": u["lo"][:, i], "Its upper limit": u["hi"][:, i]}))
    irfgrid(R, it, "Weak and strong instruments compared", "Line and band: weak instruments, from the reduced form. Dashed: the usual path. When the instruments are strong the two agree.", xtitle="", ytitle="Coefficient")
    o = lsq.LS(Y, np.column_stack([E, W]), z["en"] + z["nm"], "nw", max(L, 1))
    rows = []
    e1, e2 = P.twostage(Y, E, W, I, False, L), P.twostage(Y, E, W, I, True, L)
    for i, nme in enumerate(z["en"] + z["nm"]):
        rows.append({"Coefficient": nme} | {k: f"{cell(v, 4)}{star(2 * G.stats.norm.sf(abs(v / u))) if u > 0 else ''} ({cell(u, 4)})" for k, v, u in (("Least squares", o.b[i], o.se[i]), ("Two-stage least squares", e1[0][i], e1[2][i]), ("GMM", e2[0][i], e2[2][i]))})
    R.table(pd.DataFrame(rows), "Constant parameters by each estimator", STARS + f" Robust standard errors in parentheses, {L} lags.")


def t_dates(R, z, x, p):
    f = pickh(R, z, "hd2")
    n, tm, S = f["n"], f["tm"], f["S"]
    if not f["mov"]:
        st.info("No coefficient of the equation moves.")
        return
    c = st.columns(2)
    k = [c[i].selectbox(["First date", "Second date"][i], list(range(n)), index=[n // 5, n - 1][i], format_func=lambda i: p.tlab(tm[i]), key=f"{R.key}_d{i}", persist_state=S_) for i in (0, 1)]
    D = f["P"].draws(max(x["B"], 1000), x["seed"], k)
    if x["kind"] == "weak":
        D = P.structural(D[:, :, :f["nb"]], f["a"], f["m"], f["m1"], f["Mw"])
        cols = {i: i for i in f["mov"]}
    else:
        ix = list(f["P"].ix)
        cols = {i: ix.index(f["w"][i]) for i in f["mov"]}
    e = (1 - x["level"] / 100) / 2
    rows, gs = [], []
    for i, j in cols.items():
        d = D[:, 1, j] - D[:, 0, j]
        lo, hi = np.quantile(d, [e, 1 - e])
        s = (d > 0).mean()
        rows.append({"Coefficient": S["names"][i], p.tlab(tm[k[0]]): S["b"][k[0], i], p.tlab(tm[k[1]]) + (" " if k[0] == k[1] else ""): S["b"][k[1], i], "Difference": S["b"][k[1], i] - S["b"][k[0], i], f"{x['level']}% band": f"[{cell(lo, 4)}, {cell(hi, 4)}]", "Zero outside?": "yes" if lo > 0 or hi < 0 else "no", "Share of the draws where it rose, %": 100 * s})
        a, b = np.quantile(d, [.005, .995])
        gs.append(d[(d >= a) & (d <= b)])
    R.table(pd.DataFrame(rows), "Did the coefficients change between the two dates?", "Draws from the approximate posterior of the whole path, so the uncertainty shared by the two dates cancels.")
    if k[0] != k[1]:
        R.fig(pl.hists(gs, [S["names"][i] for i in cols], "Second date less first"), "Distribution of the differences")


def t_var(R, z, x, p):
    f = pickh(R, z, "hv")
    n, xx, k, S, T = f["n"], p.time(f["tm"]), f["k"], f["Sig"], f["P"]
    dg = np.arange(k)
    s = np.sqrt(S[:, dg, dg])
    bd = None
    if x["var"]:
        D = T.draws(400, x["seed"])
        F = np.repeat(T.th[None, None], len(D), 0).repeat(n, 1)
        F[:, :, T.ix] = D
        Q = sigma(F[:, :, f["nb"]:].reshape(-1, F.shape[2] - f["nb"]), k, f["tri"]).reshape(len(D), n, k, k)
        e = (1 - x["level"] / 100) / 2
        bd = np.quantile(np.sqrt(Q[:, :, dg, dg]), [e, 1 - e], axis=0)
    R.fig(shaded(pl.panels(xx, [s[:, i] for i in range(k)], f["eq"], "Standard deviation", bands=None if bd is None else [(bd[0][:, i], bd[1][:, i]) for i in range(k)], zero=False), z, xx, n), "Standard deviation of the errors", (f"{x['level']}% bands." if bd is not None else "The variances are held constant.") + (" Errors of the first stage and of the reduced form of the equation." if x["kind"] != "ols" else ""), data=pd.DataFrame(s, columns=f["eq"]).assign(Period=[p.tlab(a) for a in f["tm"]]))
    if k > 1:
        it = P.pairs(k)
        co = lambda A: np.stack([A[..., i, j] / np.sqrt(A[..., i, i] * A[..., j, j]) for i, j in it], -1)
        C = co(S)
        cb = None if bd is None else np.quantile(co(Q), [e, 1 - e], axis=0)
        R.fig(pl.panels(xx, [C[:, a] for a in range(len(it))], [f"{f['eq'][j]} and {f['eq'][i]}" for i, j in it], "Correlation", bands=None if cb is None else [(cb[0][:, a], cb[1][:, a]) for a in range(len(it))]), "Correlations of the errors")
    R.table(pd.DataFrame([{"Equation": f["eq"][i], "Smallest": s[:, i].min(), "When": p.tlab(f["tm"][int(s[:, i].argmin())]), "Largest": s[:, i].max(), "When ": p.tlab(f["tm"][int(s[:, i].argmax())]), "At the end": s[-1, i], "Largest over smallest": s[:, i].max() / s[:, i].min()} for i in range(k)]), "Standard deviations")


def t_const(R, z, x, p):
    f = pickh(R, z, "hc")
    S = f["S"]
    coeftab(R, S["names"], S["const"], S["se"], f"Constant parameters by {KIND[x['kind']].lower() if x['kind'] != 'weak' else 'two-stage least squares'}", f"Robust standard errors, {f['L']} lag{'s' if f['L'] != 1 else ''}. The paths move around these values.", df=None)
    if len(z["F"]) > 1:
        R.table(pd.DataFrame([{"Horizon": q["h"], **{a: f"{cell(b, 4)}{star(2 * G.stats.norm.sf(abs(b / s))) if s > 0 else ''} ({cell(s, 4)})" for a, b, s in zip(S["names"], q["S"]["const"], q["S"]["se"])}} for q in z["F"]]), "Constant parameters at every horizon", STARS)


def t_sens(R, z, x, p):
    f = pickh(R, z, "hs")
    T = f["P"]
    ix = list(T.ix)
    ch = [j for j, i in enumerate(ix) if f["role"][i] in ("coef", "red", "first")] or list(range(T.q))
    df = next((a for a, j in enumerate(ch) if f["role"][ix[j]] == "coef" and f["names"][ix[j]] != "Constant"), 0)
    j = st.selectbox("Parameter", ch, index=df, format_func=lambda j: f["names"][ix[j]], key=f"{R.key}_sj", persist_state=S_)
    xx = p.time(f["tm"])
    moving(R, T, j, f["names"][ix[j]], xx)
    Ls = sorted({0, 1, 2, 4, 8, f["L"], int(f["n"] ** (1 / 3)), int(4 * (f["n"] / 100) ** (2 / 9))})
    rows, P_ = [], []
    for L in Ls:
        try:
            q = fit(z, x, f["h"], L)["P"]
        except ModelError:
            continue
        cv, pv = P.qllp(q.qll, f["n"], q.q)
        rows.append({"Lags": str(L) + (" ◄" if L == f["L"] else ""), "qLL": cell(q.qll, 3) + star(pv), "p-value": pval(pv), "Average c": float(q.W[j] @ q.gr), "Smallest value of the path": q.b[:, j].min(), "Largest value": q.b[:, j].max(), "At the end": q.b[-1, j], "Average standard error": q.se[:, j].mean()})
        P_.append((L, q.b[:, j]))
    R.table(pd.DataFrame(rows), "Do the lags of the long-run variance matter?", STARS + " ◄ used above.")
    R.fig(pl.lines(xx, [a[1] for a in P_], [f"{a[0]} lags" for a in P_], f["names"][ix[j]], colors=CAT), "The path for different lags")
    m = x["cmax"]
    G2 = {f"Largest c {a:g}": np.linspace(0, a, 11) for a in (m / 2, m, 2 * m) if a <= .8 * f["n"]}
    Q = {k: fit(z, x, f["h"], cs=v)["P"] for k, v in G2.items()} if x["sep"] == "one" else {}
    if len(Q) > 1:
        R.fig(pl.lines(xx, [q.b[:, j] for q in Q.values()], list(Q), f["names"][ix[j]], colors=CAT), "The path when more or less movement is allowed")


def t_res(R, z, x, p):
    f = pickh(R, z, "hr")
    i = 0
    if x["kind"] == "ols" and f["k"] > 1:
        i = st.selectbox("Equation", list(range(f["k"])), format_func=lambda i: f["eq"][i], key=f"{R.key}_re", persist_state=S_)
    X, n = f["X"], f["n"]
    m = X.shape[1]
    b = f["S"]["b"][:, i * m:(i + 1) * m]
    y = f["Y"][:, i]
    e = y - (X * b).sum(1)
    if x["kind"] == "ols":
        s = np.sqrt(f["Sig"][:, i, i])
    else:
        w = np.column_stack([-b[:, :f["a"]], np.ones(n)])
        s = np.sqrt(np.einsum("ti,tij,tj->t", w, f["Sig"], w))
    c = y - X @ f["S"]["const"][i * m:(i + 1) * m]
    xx = p.time(f["tm"])
    R.table(pd.DataFrame([{"Parameters": a, "Sum of squared residuals": v @ v, "R²": 1 - v @ v / ((y - y.mean()) @ (y - y.mean())), "Log likelihood": -.5 * float(np.sum(np.log(2 * np.pi * u ** 2) + (v / u) ** 2))} for a, v, u in (("Constant", c, np.full(n, c.std())), ("Paths", e, s))]), "Fit", "A description, not a test: the paths follow from an approximation around the constant estimates, so their fit can also be worse in some periods.")
    u = c - c.mean()
    if not f["h"] and u[1:] @ u[:-1] / (u @ u) > .8:
        R.note("The residuals of the equation with constant parameters are very persistent. The method is made for stationary series: look at the tab “Order of integration” and consider changes, or lags of the dependent variable.", "warning")
    R.fig(pl.lines(xx, [y, y - e, y - c], [f["eq"][i if x["kind"] == "ols" else -1], "Fitted with the paths", "Fitted with constant parameters"], "", colors=[pl.INK, *CAT]), "Observed and fitted values")
    if f["h"]:
        R.note(f"At horizon {f['h']} the errors overlap, so autocorrelation up to {f['h']} lags is expected. The long-run variance allows for it.", "info")
    M = lsq.LS(e / s, X, (z["nm"] if x["kind"] == "ols" else z["en"] + z["nm"]))
    st.markdown("**Residuals over the standard deviation of their date**")
    sysdiag.reg(R, M, p, f["tm"], G.plain(M), "tp", "The standardised residuals are regressed on the regressors of the equation: a good set of paths leaves no autocorrelation, no changing variance and nothing for the regressors to explain.")
