"""Rolling and recursive regression: paths of the coefficients, tests that they are constant, residual tests in every window, forecasts."""
import math
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from scipy import stats
from engine import arpost as Q, fceval as FC, lsq, post as PE, reg as RG, rollreg as E, tse
from engine.base import ModelError
from ui import plots as pl
from ui.colors import CAT
from ui.kit import Opt, advanced, header, panel, report, run
from ui.report import cell, pval, peq
from . import diagtabs as dg
from .common import star
from .qhelp import look as maplook, maps
from .regkit import STARS, VCE, coeftab, data, fitfig, fixed, irfgrid, marks, order, testtab, yx

REJ = STARS.replace("significant", "rejected")
GR = "#8a7a5c"
MODE = {"both": "Rolling and recursive together", "roll": "Rolling: a window of fixed length moves", "rec": "Recursive: the start is fixed, the sample grows", "back": "Backward recursive: the end is fixed, the start moves", "dls": "Discounted: older periods count less"}
SHORT = {"roll": "Rolling", "rec": "Recursive", "back": "Backward recursive", "dls": "Discounted"}
ST = {"r2": "R²", "ar2": "Adjusted R²", "s": "Residual standard error", "dw": "Durbin-Watson", "F": "F of all regressors", "aic": "AIC per period", "bic": "BIC per period"}


def nlist(s, k, what, hi=24):
    try:
        q = [int(float(a)) for a in s.replace(",", " ").replace(";", " ").split()]
    except ValueError:
        raise ModelError(f"{what}: type whole numbers.") from None
    q = q * k if len(q) == 1 else q
    if len(q) != k or q and (min(q) < 0 or max(q) > hi):
        raise ModelError(f"{what}: type one number, or {k} numbers between 0 and {hi}.")
    return q


def page_roll():
    header("Rolling and recursive regression", "slow_motion_video", "Does the relation change over time? The regression is estimated again in moving or growing windows: paths of the coefficients, tests of constant coefficients, residual tests in every window, choice of the window, and forecasts compared.",
           "Brown, Durbin and Evans (1975); Kuan and Hornik (1995); Chu, Hornik and Kuan (1995); Zeileis (2005); Pesaran and Timmermann (2007); Giacomini and Rossi (2010)", "rolling, estat sbcusum, estat sbsingle")
    p = panel()
    o = Opt("roll", p)
    n = len(p.df)
    w0 = int(np.clip(round(.3 * n), min(20, n // 2), 120))
    with st.container(border=True, key="opt_roll"):
        y, xs = yx(o, p, need=0, mx=10)
        c = st.columns([2.4, 1.1, 1.1, 1.1, 1.2])
        md = o.sel(c[0], "mode", "Windows", MODE)
        o.int(c[1], "w", "Length of the window", w0, 8, max(9, n - 2), off=md in ("rec", "back"), help="In periods. The tab “Choice of the window” compares many lengths.")
        o.int(c[2], "first", "First sample, recursive", max(12, w0 // 2), 6, max(7, n - 2), off=md in ("roll",))
        o.int(c[3], "step", "Moves by", 1, 1, 24, help="Periods between one window and the next.")
        o.num(c[4], "lam", "Discount factor", .97, .7, .9999, step=.005, fmt="%.4f", help="Weight of one period relative to the next one. 0.97: a period 33 periods ago counts about a third.")
        c = st.columns([1.2, 1.3, 2.2, 1, 1.2])
        o.int(c[0], "py", "Lags of the dependent variable", 0, 0, 12)
        o.text(c[1], "qx", "Lags of the regressors", "0", help="One number for all, or one for each regressor in order: 0, 2, 1.")
        v = o.sel(c[2], "vce", "Standard errors", VCE, index=2)
        o.int(c[3], "bw", "Kernel lags", 4, 0, 40, off=v != "hac")
        o.sel(c[4], "lev", "Bands", {.95: "95%", .9: "90%", .68: "68%", .99: "99%"})
        with advanced("Tests and forecasts"):
            c = st.columns([1.8, 1, 1.1, 1.3, 1.2, 1])
            a = o.sel(c[0], "bh", "Samples under constant coefficients", {"wild": "Wild: allows changing variance", "block": "Moving blocks: allows autocorrelation"})
            o.int(c[1], "B", "Bootstrap", 499, 99, 4999, step=100)
            o.int(c[2], "bl", "Block length, 0 automatic", 0, 0, 60, off=a != "block")
            o.int(c[3], "dl", "Lags of the residual tests", 1, 1, 12)
            o.int(c[4], "h", "Forecast horizon", 1, 1, 24, help="The coefficients come from the data known so many periods before.")
            o.int(c[5], "seed", "Random seed", 1, 0, 10 ** 6)
        fixed(o, p, [y] + xs)
        dg.options(o, n)
    r = run(o, lambda cb: estimate(p, dict(o.val), cb), "Estimate in every window")
    if r:
        show(o, p, r)


def estimate(p, x, cb):
    k = len(x["x"])
    D, t, N, F, Fn = data(p, x, [x["y"]] + list(x["x"]))
    q = nlist(x["qx"], k, "Lags of the regressors")
    if not k and not F.shape[1] and not x["py"]:
        raise ModelError("The equation is empty. Choose a regressor, a constant or a lag.")
    Z, nm, g = tse.design(D[:, 0], D[:, 1:], N[0], N[1:], x["py"], q, F, Fn)
    ok = np.isfinite(Z).all(1)
    y, Z, tm = D[ok, 0], Z[ok], t[ok]
    m = lsq.LS(y, Z, nm, x["vce"], x["bw"] if x["vce"] == "hac" else None)
    n, K = m.n, m.k
    M = ["roll", "rec"] if x["mode"] == "both" else [x["mode"]]
    w = min(x["w"], n - 1)
    if w < K + 3:
        raise ModelError(f"The equation has {K} coefficients, so a window needs at least {K + 3} periods. The window is {w}.")
    first = min(max(x["first"], K + 3), n - 3)
    al = list(g["y"])
    lr = {v: list(ix) for v, ix in g.items() if v not in ("fix", "y") and len(ix)}
    z = dict(D=D, N=N, t=t, tm=tm, m=m, g=g, w=w, first=first, al=al, lrg=lr, P={}, x=x)
    bw = x["bw"] if x["vce"] == "hac" else None
    for h in M:
        W = E.bounds(n, K, "roll" if h == "roll" else "back" if h == "back" else "rec", w, x["step"], first)
        z["P"][h] = E.paths(y, Z, W, x["vce"], bw, x["lam"] if h == "dls" else None, lr if al else None, al)
    cb(.15)
    z["fl"] = E.fluct(y, Z, max(min(w, n // 2), K + 2), x["B"], x["seed"], x["bh"], x["bl"], lambda v: cb(.15 + .35 * v))
    z["half"] = E.halves(y, Z, w, x["vce"], bw, nm)
    try:
        z["chow"] = E.chows(m)
    except (ValueError, IndexError, np.linalg.LinAlgError):
        z["chow"] = None
    z["supf"] = lsq.supf(m, seed=x["seed"]) if n > 3 * K + 10 else None
    # residual tests by window
    h = M[0]
    W = z["P"][h]["W"]
    s = max(1, len(W) // 200)
    W = W[::-1][::s][::-1]
    z["dg"] = W, E.diagwin(y, Z, W, x["dl"])
    cb(.65)
    ws = z["ws"] = np.unique(np.linspace(max(K + 4, int(.12 * n)), int(.7 * n), 22).astype(int))
    z["sz"] = E.sizes(y, Z, ws)
    f1 = max(int(.5 * n), K + 4)
    b = [a for a in ws if a <= f1]
    z["bw"] = (b, E.bestwindow(y, Z, b, f1), n - f1) if len(b) > 1 and n - f1 >= 8 else None
    st1 = max(w, first)
    if n - st1 - x["h"] >= 8:
        T, Fc = E.forecasts(y, Z, st1, w, x["lam"], ws, x["h"])
        z["fc"] = T, Fc
    z["pre"] = PE.orders(N, D)
    z["bd"] = dg.compute(PEplain(m, D, ok, al), x, lambda v: cb(.7 + .28 * v))
    return z


def PEplain(m, D, ok, al):
    from engine import diag as G
    a = int(np.argmax(ok))
    return G.plain(m, D[:a, 0], {j: i for i, j in enumerate(al, 1)})


def cur(P):
    """Dates of the windows: their last period, or the first one when the start moves."""
    return P["W"][:, 1] - 1


def dates(h, P):
    return P["W"][:, 0] if h == "back" else P["W"][:, 1] - 1


def show(o, p, r):
    z, x = r["out"], r["out"]["x"]
    m, tm, y = z["m"], z["tm"], z["m"].y
    n, K, nm = m.n, m.k, m.names
    R = report(o, r, "Rolling and recursive regression")
    c = stats.norm.ppf(.5 + x["lev"] / 2)
    H = list(z["P"])
    fl = z["fl"]
    rej = [E.TESTS[a] for a, _, q, _ in fl["tests"] if q < .05]
    R.cards({"Periods": str(n), **({"Window": str(z["w"])} if "roll" in H else {}), **({"First sample": str(z["first"])} if H != ["roll"] else {}), "Windows": " and ".join(str(len(P["W"])) for P in z["P"].values()), "R², whole sample": cell(m.r2, 4), "Tests against constancy": f"{len(rej)} of {len(fl['tests'])} at 5%"})
    R.note("The fluctuation tests do not reject constant coefficients at 5%." if not rej else f"Constant coefficients are rejected at 5% by: {', '.join(a[0].lower() + a[1:] for a in rej)}.")
    if len(tm) and z["w"] < 3 * K and "roll" in H:
        R.note(f"The window has {z['w']} periods for {K} coefficients. The paths will be noisy; take a longer window.", "warning")
    lk = maplook(o)
    vn = [j for j in range(K) if nm[j] != "Constant"] or [0]
    xt = p.time(tm)
    T = ["The data", "Paths", "Significance and sign", "Fit over time", "Are they constant?", "Break dates", "Residual tests by window", "Choice of the window"] + (["Long run"] if z["al"] and z["lrg"] else []) + (["Forecasts"] if "fc" in z else []) + ["Whole sample"]
    W = dict(zip(T, st.tabs(T)))
    with W["The data"]:
        f = pl.grid(len(z["N"]), 1, z["N"])
        for j, v in enumerate(z["N"], 1):
            f.add_scatter(x=p.time(z["t"]), y=z["D"][:, j - 1], mode="lines", line=dict(color=CAT[1] if j == 1 else pl.main()[0], width=1.8), showlegend=False, hovertemplate="%{y:.4g}", row=j, col=1)
        R.fig(pl.finish(f, 80 + 170 * len(z["N"]), True), "The series")
        if len(z["N"]) > 1:
            w = z["w"]
            a = pd.DataFrame(z["D"])
            L = [a[0].rolling(w).corr(a[j]).to_numpy() for j in range(1, a.shape[1])]
            G = [np.array([np.nan if i + 1 < w else np.corrcoef(z["D"][:i + 1, 0], z["D"][:i + 1, j])[0, 1] for i in range(len(a))]) for j in range(1, a.shape[1])]
            irfgrid(R, [(v, p.time(z["t"])[w - 1:], b[w - 1:], None, None, {"Growing sample": g[w - 1:]}) for v, b, g in zip(z["N"][1:], L, G)], f"Correlation with {z['N'][0]} in moving windows", f"Line: windows of {w} periods. Dashed: from the first period on. Before any regression.", "End of the window", "Correlation")
        order(R, z, p, z["N"], z["D"], z["t"])
    with W["Paths"]:
        for h in H:
            P = z["P"][h]
            d = dates(h, P)
            it = [(nm[j], p.time(tm[d]), P["B"][:, j], P["B"][:, j] - c * P["SE"][:, j], P["B"][:, j] + c * P["SE"][:, j], {"Whole sample": np.full(len(d), m.b[j])}) for j in vn[:12]]
            if nm[0] == "Constant" and vn != [0]:
                it.append((nm[0], p.time(tm[d]), P["B"][:, 0], P["B"][:, 0] - c * P["SE"][:, 0], P["B"][:, 0] + c * P["SE"][:, 0], {"Whole sample": np.full(len(d), m.b[0])}))
            irfgrid(R, it, f"{SHORT[h]} coefficients", {"roll": f"Windows of {z['w']} periods, dated at their end.", "rec": "Each point uses all the data up to its date.", "back": "Each point uses all the data from its date to the end.", "dls": f"All the data up to the date, weights {x['lam']:g} to the power of the age."}[h] + f" Bands: {100 * x['lev']:g}%, {VCE[x['vce']].lower()}. Dashed: whole sample.", "Start of the sample" if h == "back" else "End of the window", "Coefficient")
        if len(H) > 1:
            a, b = z["P"]["roll"], z["P"]["rec"]
            irfgrid(R, [(nm[j], p.time(tm[cur(a)]), a["B"][:, j], None, None, {"Recursive": np.interp(cur(a), cur(b), b["B"][:, j], left=np.nan)}) for j in vn[:9]], "Rolling against recursive", "The recursive path reacts slowly, because old periods stay in the sample.", "End of the window", "Coefficient", data=False)
        for h in H:
            P = z["P"][h]
            rows = []
            for j in range(K):
                b, s = P["B"][:, j], P["SE"][:, j]
                k = np.isfinite(b) & np.isfinite(s)
                if not k.any():
                    continue
                i1, i2 = np.nanargmin(b), np.nanargmax(b)
                d = dates(h, P)
                rows.append({"Coefficient": nm[j], "Whole sample": m.b[j], "Mean": np.nanmean(b), "Median": np.nanmedian(b), "Standard deviation": np.nanstd(b), "Smallest": b[i1], "Its date": p.tlab(tm[d[i1]]), "Largest": b[i2], "Its date ": p.tlab(tm[d[i2]]), "First": b[k][0], "Last": b[k][-1]})
            R.table(pd.DataFrame(rows), f"Summary of the {SHORT[h].lower()} coefficients")
            d = dates(h, P)
            R.table(pd.DataFrame({"Window": [f"{p.tlab(tm[a])} to {p.tlab(tm[b - 1])}" for a, b in P["W"]], **{u: v for j in range(K) for u, v in ((nm[j], [cell(b, 4) + star(2 * stats.t.sf(abs(b / s), q)) if np.isfinite(s) else "" for b, s, q in zip(P["B"][:, j], P["SE"][:, j], P["df"])]), (f"s.e. {nm[j]}", P["SE"][:, j]))}, "R²": P["r2"]}), f"{SHORT[h]} estimates of every window", STARS)
    with W["Significance and sign"]:
        rows = []
        for h in H:
            P = z["P"][h]
            with np.errstate(all="ignore"):
                tt = P["B"] / P["SE"]
                pv = 2 * stats.t.sf(np.abs(tt), P["df"][:, None])
            d = dates(h, P)
            for j in vn:
                k = np.isfinite(pv[:, j])
                s = pv[k, j] < .05
                b = P["B"][k, j]
                rows.append({"Windows": SHORT[h], "Coefficient": nm[j], "Positive, %": 100 * np.mean(b > 0), "Significant at 5%, %": 100 * s.mean(), "Significant and positive, %": 100 * np.mean(s & (b > 0)), "Significant and negative, %": 100 * np.mean(s & (b < 0)), "Changes of sign": int(np.sum(np.diff(np.sign(b)) != 0)), "Whole sample": cell(m.b[j], 4) + star(m.p[j])})
            irfgrid(R, [(nm[j], p.time(tm[d]), tt[:, j], None, None, {"Upper limit, 5%": np.full(len(d), 1.96), "Lower limit, 5%": np.full(len(d), -1.96)}) for j in vn[:9]], f"t statistics, {SHORT[h].lower()}", "Outside the dashed lines the coefficient differs from zero in that window.", "End of the window" if h != "back" else "Start of the sample", "t statistic", data=False)
            if len(vn) > 1 or len(d) > 1:
                a = max(1, len(d) // 60)
                S = np.sign(P["B"][:, vn]) * (1 - np.minimum(pv[:, vn], 1))
                R.fig(pl.heat(S[::a].T, [p.tlab(v) for v in tm[d[::a]]], [nm[j] for j in vn], "Sign × (1 − p)", zmin=-1, zmax=1, mid=0, text=False, height=130 + 34 * len(vn)), f"Sign and significance at a glance, {SHORT[h].lower()}", "Near 1: positive and significant. Near −1: negative and significant. Around zero: no clear effect.")
            ep = []
            for j in vn:
                for sg, na in ((1, "positive"), (-1, "negative")):
                    for a, b in E.episodes((pv[:, j] < .05) & (np.sign(P["B"][:, j]) == sg)):
                        if b - a >= 1:
                            ep.append({"Coefficient": nm[j], "Effect": na, "From": p.tlab(tm[d[a]]), "To": p.tlab(tm[d[b]]), "Windows": b - a + 1, "Mean coefficient": float(P["B"][a:b + 1, j].mean()), "Largest |t|": float(np.abs(tt[a:b + 1, j]).max())})
            if ep:
                R.table(pd.DataFrame(ep), f"Episodes of significant effects, {SHORT[h].lower()}", "Runs of at least two windows with the same sign, significant at 5%. Neighbouring windows share most of their data, so these are not independent tests.")
        R.table(pd.DataFrame(rows), "How often is the effect significant?", digits=1)
    with W["Fit over time"]:
        k = ["r2", "s", "dw", "F", "aic", "bic"] if K > 1 else ["s", "dw", "aic", "bic"]
        P0 = z["P"][H[0]]
        d = dates(H[0], P0)
        ot = lambda a: {SHORT[H[1]]: np.interp(d, dates(H[1], z["P"][H[1]]), z["P"][H[1]][a], left=np.nan)} if len(H) > 1 else {}
        irfgrid(R, [(ST[a], p.time(tm[d]), P0[a], None, None, ot(a)) for a in k], "Fit in every window", f"Line: {SHORT[H[0]].lower()}." + (f" Dashed: {SHORT[H[1]].lower()}." if len(H) > 1 else ""), "Window", "", zero=False)
        S = z["m"].Z.std(0) / y.std()
        if len(vn) > 1 and H[0] == "roll":
            C = np.array([[P0["B"][i, j] * m.Z[a:b, j].std() / max(y[a:b].std(), 1e-300) for i, (a, b) in enumerate(P0["W"])] for j in vn])
            R.fig(pl.lines(p.time(tm[d]), list(np.abs(C)), [nm[j] for j in vn], "Absolute standardised coefficient", "End of the window"), "Which regressor matters more, and when?", "Standard deviations of the dependent variable for one standard deviation of the regressor, inside each window.")
        e = E.recursive(m)[2]
        a = int(np.argmax(np.isfinite(e)))
        s = np.sqrt(np.cumsum(np.r_[np.zeros(a), e[a:] ** 2]) / np.maximum(np.arange(n) - K + 1, 1))
        f = go.Figure()
        q = slice(min(a + 3, n - 2), n)
        pl.band(f, xt[q], -2 * s[q], 2 * s[q], pl.main()[1], "Two standard errors", show=True)
        f.add_scatter(x=xt[q], y=e[q], mode="lines", line=dict(color=pl.main()[0], width=1.8), name="Recursive residual", hovertemplate="%{y:.4g}")
        f.update_yaxes(title_text="Residual")
        R.fig(pl.finish(f, 340, True), "Recursive residuals", "Forecast error one period ahead, with the coefficients known before it. Points outside the band: a change in the coefficients, or an unusual period.")
    with W["Are they constant?"]:
        constancy(R, z, p, nm, vn)
    with W["Break dates"]:
        breakdates(R, z, p)
    with W["Residual tests by window"]:
        WW, D = z["dg"]
        d = WW[:, 0] if H[0] == "back" else WW[:, 1] - 1
        R.table(pd.DataFrame([{"Test": a, "Windows tested": int(np.isfinite(D[:, i]).sum()), "Reject at 5%, %": 100 * np.nanmean(D[:, i] < .05) if np.isfinite(D[:, i]).any() else np.nan, "Median p-value": np.nanmedian(D[:, i]) if np.isfinite(D[:, i]).any() else np.nan, "Smallest p-value": np.nanmin(D[:, i]) if np.isfinite(D[:, i]).any() else np.nan} for i, a in enumerate(E.DG)]), f"Residual tests in every window, {SHORT[H[0]].lower()}", f"Breusch-Godfrey and ARCH with {x['dl']} lag{'s' * (x['dl'] > 1)}, Koenker, Jarque-Bera, RESET. With healthy residuals about 5% of the windows reject.", digits=3)
        irfgrid(R, [(a, p.time(tm[d]), D[:, i], None, None, {"5%": np.full(len(d), .05)}) for i, a in enumerate(E.DG)], "p-values of the residual tests", "Below the dashed line: a problem in that window.", "Window", "p-value")
        a = max(1, len(d) // 60)
        R.fig(pl.heat(D[::a].T, [p.tlab(v) for v in tm[d[::a]]], list(E.DG), "p-value", zmin=0, zmax=1, text=False, height=320), "Where are the problems?")
        st.caption("The complete residual tests of the whole sample, with bootstrap versions, are in the last tab.")
    with W["Choice of the window"]:
        ws = list(z["ws"])
        if z["bw"]:
            b, ms, k = z["bw"]
            i = int(np.argmin(ms[:-1]))
            R.note(f"Smallest forecast error: windows of {b[i]} periods." if ms[i] < ms[-1] else "The growing sample forecasts better than every moving window. That speaks for stable coefficients.")
            f = pl.lines(b, [np.sqrt(ms[:-1]), np.full(len(b), math.sqrt(ms[-1]))], ["Moving window", "Growing sample"], "Root mean squared error", "Length of the window", markers=True, height=350)
            R.fig(f, "Forecast error by length of the window", f"One period ahead, on the same last {k} periods (Pesaran and Timmermann 2007). Short windows adapt faster but estimate less precisely.")
            R.table(pd.DataFrame({"Length of the window": [str(a) for a in b] + ["Growing"], "Root mean squared error": np.sqrt(ms), "Ratio to the growing sample": np.sqrt(np.array(ms) / ms[-1])}), "Forecast error by length of the window")
        j = nm.index(st.selectbox("Coefficient to draw", [nm[j] for j in vn], key=o.k("szc")))
        k0 = ws[0] - 1
        a = max(1, (n - k0) // 80)
        ix = np.arange(k0, n)[::-1][::a][::-1]
        Zm = np.array([b[ix, j] for b in z["sz"]])
        maps(R, lk, Zm, None, [p.tlab(tm[i]) for i in ix], [str(a) for a in ws], f"Coefficient of {nm[j]}", "End of the window", "Length of the window", "One estimate for each date and each length. A result that holds only for one length is fragile.", tab=False, cat=(True, True))
        rows = []
        for a, b in zip(ws, z["sz"]):
            rows.append({"Length": a, **{u: v for q in vn[:4] for u, v in ((f"{nm[q]}, mean", np.nanmean(b[:, q])), (f"{nm[q]}, s.d.", np.nanstd(b[:, q])))}})
        R.table(pd.DataFrame(rows), "Paths by length of the window", "Mean and standard deviation of the path of each coefficient.")
    if "Long run" in W:
        with W["Long run"]:
            for h in H:
                P = z["P"][h]
                d = dates(h, P)
                al = P["B"][:, z["al"]].sum(1)
                it = []
                for v, q in P["LR"].items():
                    a, s = np.where(al < .98, q[:, 0], np.nan), q[:, 1]
                    it.append((v, p.time(tm[d]), a, a - c * s, a + c * s))
                irfgrid(R, it, f"Long-run effect, {SHORT[h].lower()}", "Sum of the coefficients of the regressor over one less the sum of the coefficients of the lagged dependent variable. Windows without a stable long run are left empty. Delta-method bands.", "Window", "Long run")
                irfgrid(R, [("Sum of the coefficients of the lags", p.time(tm[d]), al, None, None, {"One": np.ones(len(d))})], f"Persistence, {SHORT[h].lower()}", "At one there is no long run.", "Window", "Sum", zero=False)
    if "fc" in z:
        with W["Forecasts"]:
            fctab(R, z, p)
    with W["Whole sample"]:
        coeftab(R, nm, m.b, m.se, "Whole sample", f"Standard errors: {VCE[x['vce']].lower()}. {n} periods.", df=m.df)
        R.table(pd.DataFrame([{"R²": m.r2, "Adjusted R²": m.ar2, "Residual standard error": math.sqrt(m.s2), "Log likelihood": m.ll, **m.ic(), "Durbin-Watson": float(np.sum(np.diff(m.e) ** 2) / m.ssr)}]), "Fit")
        R.fig(fitfig(p, tm, y, m.fit, z["N"][0]), "Observed and fitted values")
        dg.tabs(R, m, p, tm, z["bd"])
    R.export()


def constancy(R, z, p, nm, vn):
    fl, x, tm = z["fl"], z["x"], z["tm"]
    n, i = len(tm), fl["info"]
    NL = {"reccus": "Brown, Durbin and Evans (1975)", "olscus": "Ploberger and Krämer (1992)", "recmos": "Bauer and Hackl (1978)", "olsmos": "Chu, Hornik and Kuan (1995)", "re": "Ploberger, Krämer and Kontrus (1989)", "me": "Chu, Hornik and Kuan (1995)", "score": "Hjort and Koning (2002)"}
    how = "wild bootstrap" if x["bh"] == "wild" else "moving-block bootstrap"
    R.table(pd.DataFrame([{"Test": E.TESTS[a], "Source": NL[a], "Statistic": cell(s, 3) + star(q), "5% critical value": cell(cv, 3), "p-value": pval(q), "At 5%": "Changes" if q < .05 else "Constant"} for a, s, q, cv in fl["tests"]]), "Fluctuation tests of constant coefficients",
            f"{REJ} Null hypothesis: no coefficient changes. Critical values and p-values: {how}, {x['B']} samples with the regressors of this equation. Moving windows of {i['q']} periods.")
    f = pl.grid(3, 2, [E.TESTS[a] for a in ("reccus", "olscus", "recmos", "olsmos", "re", "me")])
    q = {a: (s, cv) for a, s, _, cv in fl["tests"]}
    at = {"reccus": np.arange(n - i["m"], n), "olscus": np.arange(n), "recmos": np.arange(n - i["m"] + i["qr"] - 1, n), "olsmos": np.arange(i["q"] - 1, n), "re": np.arange(i["a"] - 1, n), "me": np.arange(i["q"] - 1, n)}
    for j, a in enumerate(at):
        v, l = fl["proc"][a]
        b = l * q[a][1]
        two = v.ndim == 1
        if not two:
            v = np.abs(v).max(1)
        xx, ro, co = p.time(tm[at[a]]), j // 2 + 1, j % 2 + 1
        f.add_scatter(x=xx, y=v, mode="lines", line=dict(color=pl.main()[0], width=2), showlegend=False, hovertemplate="%{y:.3f}", row=ro, col=co)
        for s in (1, -1) if two else (1,):
            f.add_scatter(x=xx, y=s * b, mode="lines", line=dict(color=pl.main()[2], width=1.6, dash="dash"), showlegend=False, hoverinfo="skip", row=ro, col=co)
    R.fig(pl.finish(f, 760, True), "Fluctuation processes and their 5% limits", "A path that crosses a dashed line rejects constant coefficients, and shows about when they changed. The last two show the largest of the coefficients.")
    if fl["proc"]["me"][0].ndim == 2:
        v = np.abs(fl["proc"]["me"][0])
    s, ind = lsq.hansen(z["m"]), None
    ind, c1 = s[0], s[3]
    rows = []
    for j, a in enumerate(nm):
        e = fl["each"][j]
        rows.append({"Coefficient": a, "Largest deviation of a window": cell(e["sup"], 2) + star(e["psup"]), "p-value": pval(e["psup"]), "Spread of the path": cell(e["sd"], 2) + star(e["psd"]), "p-value ": pval(e["psd"]), "Largest recursive deviation": cell(e["rec"], 2) + star(e["prec"]), "p-value  ": pval(e["prec"]), "Hansen (1992)": cell(ind[j], 3) + ("***" if ind[j] > c1[2] else "**" if ind[j] > c1[1] else "*" if ind[j] > c1[0] else "")})
    R.table(pd.DataFrame(rows), "Which coefficient changes?", f"{REJ} First two tests: the rolling path against the estimate of the whole sample, in units of its error, windows of {i['q']} periods. The recursive one is cautious: it rejects less often than its level says.")
    B = E.paths(z["m"].y, z["m"].Z, [(a - i["q"], a) for a in range(i["q"], n + 1)])["B"]
    P = np.sqrt(np.maximum(np.diag(z["m"].P), 0) * z["m"].s2 * n / i["q"])
    t = p.time(tm[i["q"] - 1:])
    irfgrid(R, [(nm[j], t, B[:, j], np.full(len(t), z["m"].b[j] - fl["each"][j]["cv"] * P[j]), np.full(len(t), z["m"].b[j] + fl["each"][j]["cv"] * P[j])) for j in vn[:9]], "Rolling coefficients inside the band of constant coefficients", "The band covers the whole path with 95% probability when the coefficient never changes. A path that leaves it: the coefficient changed.", "End of the window", "Coefficient", zero=False, data=False)
    if z["half"]:
        R.table(pd.DataFrame([{"Coefficient": a, "First window": cell(b, 4), "Standard error": s, "Last window": cell(b2, 4), "Standard error ": s2, "Difference": cell(b2 - b, 4) + star(q_), "z": t_, "p-value": pval(q_)} for a, b, s, b2, s2, t_, q_ in z["half"]]), "First window against last window", f"{REJ} The two windows of {z['w']} periods do not overlap.")


def breakdates(R, z, p):
    tm, m = z["tm"], z["m"]
    c = z["chow"]
    s = z["supf"]
    if s is not None:
        f = pl.lines(p.time(tm[s["at"]]), [s["F"]], ["Chow F"], "F statistic", "Date of the change", height=330)
        f.add_hline(y=s["cv"], line=dict(color=pl.main()[2], width=1.6, dash="dash"))
        R.fig(f, f"Chow test at every date. Largest: {p.tlab(tm[s['date']])}", "Dashed: 5% critical value of the largest statistic, with the date unknown (Hansen 2000).")
        testtab(R, [("Largest Chow F (Quandt; Andrews 1993)", s["sup"], s["p"][0], "no change"), ("Average Chow F", s["ave"], s["p"][1], "no change"), ("Exponential (Andrews and Ploberger 1994)", s["exp"], s["p"][2], "no change")], "Change at an unknown date", REJ)
    if c:
        x = p.time(tm[c["at"]])
        f = pl.grid(1, 3, ["One step ahead", "Against the end of the sample", "Against the first sample"])
        for j, k in enumerate(("r1", "rd", "ru"), 1):
            f.add_scatter(x=x, y=c[k], mode="lines", line=dict(color=pl.main()[0], width=1.9), showlegend=False, hovertemplate="%{y:.3f}", row=1, col=j)
            f.add_hline(y=1, line=dict(color=pl.main()[2], width=1.5, dash="dash"), row=1, col=j)
        R.fig(pl.finish(f, 340, True), "Recursive Chow tests, divided by their 5% critical value", "Above one: rejected at 5% for that date by itself. Around 5% of the dates pass the line by chance.")
        i = np.argsort(np.minimum(np.minimum(c["p1"], c["pd"]), c["pu"]))[:12]
        i = i[np.argsort(i)]
        R.table(pd.DataFrame([{"Date": p.tlab(tm[c["at"][k]]), "One step, F": cell(c["one"][k], 3) + star(c["p1"][k]), "p-value": pval(c["p1"][k]), "Break point, F": cell(c["down"][k], 3) + star(c["pd"][k]), "p-value ": pval(c["pd"][k]), "Forecast, F": cell(c["up"][k], 3) + star(c["pu"][k]), "p-value  ": pval(c["pu"][k])} for k in i]), "Dates with the strongest evidence", REJ)
        R.table(pd.DataFrame([{"Test": a, "Dates tested": len(c["at"]), "Reject at 5%": int((c[k] < .05).sum()), "Reject at 1%": int((c[k] < .01).sum()), "Smallest p, times the number of dates": pval(min(1., float(np.nanmin(c[k])) * len(c["at"])))} for a, k in (("One step ahead", "p1"), ("Against the end", "pd"), ("Against the first sample", "pu"))]), "Summary", "The last column allows for the many dates (Bonferroni).")
    st.caption("To estimate the number and the dates of several breaks, use the page Bai-Perron in the group of breaks.")


def fctab(R, z, p):
    T, F = z["fc"]
    m, tm, x = z["m"], z["tm"], z["x"]
    y = m.y[T]
    e = {k: y - v for k, v in F.items()}
    ms = {k: float(np.mean(v ** 2)) for k, v in e.items()}
    P = dict(zip(e, FC.mcs(np.column_stack([v ** 2 for v in e.values()]), 999))) if len(y) >= 10 else {}
    rows = []
    for k, v in e.items():
        r = {"Coefficients": k, "RMSE": math.sqrt(ms[k]), "Mean absolute error": float(np.mean(np.abs(v))), "Mean error": float(v.mean()), "Theil's U": math.sqrt(ms[k] / ms["Last value"]), "Ratio to recursive": math.sqrt(ms[k] / ms["Recursive"])}
        if k != "Recursive":
            r["Equal accuracy with recursive, p"] = Q.dm(v ** 2 - e["Recursive"] ** 2, x["h"])[1]
        if P:
            r["In the set of the best, p"] = P[k]
        rows.append(r)
    R.table(pd.DataFrame(rows).sort_values("RMSE"), f"Forecasts {x['h']} period{'s' * (x['h'] > 1)} ahead", f"{len(y)} forecasts from {p.tlab(tm[T[0]])} on, with the observed values of the regressors. The coefficients use only the data known when the forecast is made. Rolling: {z['w']} periods; discount factor {x['lam']:g}. Diebold and Mariano (1995); set of the best: Hansen, Lunde and Nason (2011).")
    t = p.time(tm[T])
    L = ["Rolling", "Recursive", "Discounted"]
    R.fig(pl.lines(t, [y] + [F[k] for k in L], [z["N"][0]] + L, z["N"][0], colors=[pl.INK] + CAT, height=390), "Forecasts and what happened")
    R.fig(pl.lines(t, [np.cumsum(e["Fixed coefficients"] ** 2 - e[k] ** 2) for k in L], L, "Cumulated gain", zero=True, height=340), "Gain over fixed coefficients", "Squared errors with the coefficients of the first sample less those of each method, added up. A rising line: updating helps.")
    if len(y) >= 25:
        g = E.gr(e["Recursive"] ** 2 - e["Rolling"] ** 2, seed=x["seed"])
        a = t[g["m"] - 1:]
        f = pl.lines(a, [g["F"]], ["Statistic"], "Statistic", "End of the window", zero=True, height=340)
        for s in (1, -1):
            f.add_hline(y=s * g["cv"], line=dict(color=pl.main()[2], width=1.5, dash="dash"))
        R.fig(f, "Which one forecasts better, and when?", f"Giacomini and Rossi (2010), moving means of {g['m']} forecasts. Above the upper line rolling is better, below the lower line recursive is better. Largest value {g['stat']:.2f}, p {peq(g['p'])}.")
    s = pd.DataFrame({k: v ** 2 for k, v in e.items()}).rolling(max(6, len(y) // 8)).mean().pow(.5)
    k = max(6, len(y) // 8) - 1
    R.fig(pl.lines(t[k:], [s[a].to_numpy()[k:] for a in L + ["Fixed coefficients"]], L + ["Fixed coefficients"], "Root mean squared error", height=340), "Forecast error over time", f"Moving means of {k + 1} forecasts.")
