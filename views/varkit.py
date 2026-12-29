"""Shared by the VAR and the error-correction pages: how the shocks are identified, bands, responses, variance shares, historical decomposition, forecasts, tests of the system."""
import re
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from scipy import stats
from engine import vsys as V
from engine.base import ModelError
from engine.nbx import ca
from ui import plots as pl
from ui.colors import CAT
from ui.kit import irf_view
from ui.report import cell, pval, peq
from . import surf, sysdiag
from .common import star
from .regkit import STARS, fitfig, irfgrid, marks, testtab

IDV = {k: v for k, v in V.IDS.items() if k != "long"} | {"perm": "Permanent and transitory shocks"}
P_ = "session"


def identify(o, p, vs, ids, H=None):
    """Widgets of the shocks and of the bands."""
    c = st.columns([2.4, 1, 1.5, 1, 1.2, 1.4])
    h = o.sel(c[0], "id", "Shocks", ids, help="Recursive: a series reacts within the period only to the series before it, in the order chosen above.")
    o.int(c[1], "H", "Periods", H or (24 if p.per == 12 else 12 if p.per == 4 else 10), 1, 120)
    o.sel(c[2], "bk", "Bands from", V.BOOT | {"no": "No bands"}, help="Wild keeps a changing variance, moving blocks keep any remaining dependence.")
    o.int(c[3], "B", "Samples", 300, 50, 5000, step=50)
    o.band(c[4], 90)
    o.tog(c[5], "bias", "Bias correction", False, help="Kilian (1998): corrects the bias of the autoregressive coefficients in small samples.")
    c = st.columns([2, 1.3, 1.3, 2])
    o.multi(c[0], "cum", "Accumulate the responses of", vs, [], help="For series that enter in changes or growth rates: the response of their level.")
    o.sel(c[1], "bt", "Bands", {"pct": "Percentiles", "hall": "Hall"})
    o.sel(c[2], "unit", "Size of the shock", {"sd": "One standard deviation", "one": "One unit"})
    if h == "short":
        pr = {f"{a}|{b}": f"{a} does not react at once to {b}" for a in vs for b in vs if a != b}
        o.multi(st, "zero", "Zero restrictions on the first period", list(pr), [f"{a}|{b}" for i, a in enumerate(vs) for b in vs[i + 1:]], names=pr, help=f"{len(vs) * (len(vs) - 1) // 2} restrictions identify the shocks exactly; more can be tested.")
    if h == "sign":
        c = st.columns([5, 1])
        ex = f"Demand: {vs[0]} +, {vs[1]} +; Supply: {vs[0]} -, {vs[1]} +" if len(vs) > 1 else ""
        o.text(c[0], "signs", "Signs of the responses", ex, help="Name of the shock, colon, series with + or −, separated by commas; a semicolon separates the shocks. Series that are not named are free.")
        o.int(c[1], "hs", "Signs hold for, periods", 0, 0, 24, help="0: only the first period.")
    if h == "vol":
        lab = [p.tlab(a) for a in sorted(p.df._t)]
        o.sel(c[3], "date", "The volatility changed after", lab, index=len(lab) // 2)
    if h == "iv":
        rest = [v for v in p.vars if v not in vs]
        if not rest:
            st.warning("The instrument must be a series outside the system. Remove one series from the system.")
            st.stop()
        c = st.columns([2, 2, 3])
        o.sel(c[0], "inst", "Instrument", rest, help="Related to the shock of interest and unrelated to the other shocks. It enters as it is.")
        o.sel(c[1], "pol", "Series whose shock is instrumented", vs)
    return h


def parse(s, vs, N):
    """Signs typed by the user: matrix response x shock and the names of the shocks."""
    R, nm = [], []
    for part in [a for a in s.split(";") if a.strip()]:
        n, _, b = part.partition(":")
        r = np.zeros(len(vs))
        for q in b.split(","):
            m = re.match(r"^\s*(.+?)\s*([+\-−])\s*$", q)
            if not m or m[1] not in vs:
                raise ModelError(f"“{q.strip()}” was not understood. Write a series of the system followed by + or -, for example: {vs[0]} +.")
            r[vs.index(m[1])] = 1 if m[2] == "+" else -1
        if not r.any():
            raise ModelError(f"The shock “{n.strip()}” has no sign.")
        R.append(r)
        nm.append(n.strip() or f"Shock {len(nm) + 1}")
    if not R or len(R) > len(vs):
        raise ModelError(f"Describe between one and {len(vs)} shocks.")
    return np.array(R).T, nm


def responses(M, x, p, vs, N, tm, cb, inst=None, ident=None, snames=None):
    """Everything about the shocks: impact matrix, responses with bands, variance shares, historical decomposition."""
    how, H, k = "fn" if ident is not None else x["id"], x["H"], M.k
    cum = np.array([v in x["cum"] for v in vs])
    opt, z = {}, dict(how=how)
    nm = [f"{n} shock" for n in N]
    if how == "short":
        Z0 = np.zeros((k, k), bool)
        for q in x["zero"]:
            a, b = q.split("|")
            if a in vs and b in vs:
                Z0[vs.index(a), vs.index(b)] = True
        nz = int(Z0.sum())
        if nz < k * (k - 1) // 2:
            raise ModelError(f"{k * (k - 1) // 2} restrictions are needed to identify the shocks and {nz} were chosen.")
        opt["zero"] = Z0
        B, f = V._short(M.S, Z0)
        lr = (f - np.linalg.slogdet(M.S / np.sqrt(np.outer(np.diag(M.S), np.diag(M.S))))[1] - k) * M.n
        z["over"] = (max(lr, 0.), nz - k * (k - 1) // 2)
        opt["ref"] = B
    if how == "vol":
        d = [p.tlab(a) for a in tm]
        j = d.index(x["date"]) + 1 if x["date"] in d else 0
        if min(j, M.n - j) < 2 * k + 5:
            raise ModelError("The date of the change of volatility leaves too few periods on one side.")
        opt["date"] = j
        z["vol"] = V.volinfo(M.E, j)
        opt["ref"] = V.impact(M.A, M.S, M.E, "vol", date=j)
    if how == "iv":
        opt["pol"] = vs.index(x["pol"])
        ok = np.isfinite(inst)
        if ok.sum() < 15 or np.nanstd(inst) == 0:
            raise ModelError("The instrument has too few values in the periods of the system.")
        r = stats.linregress(inst[ok], M.E[ok, opt["pol"]])
        z["F"] = (r.slope / r.stderr) ** 2, r.rvalue ** 2, int(ok.sum())
        opt["ref"] = V.impact(M.A, M.S, M.E, "iv", z=inst, pol=opt["pol"])
        opt["z"] = inst
        nm = [f"{N[opt['pol']]} shock (instrument)"]
    if how == "perm":
        opt["ref"], z["np"] = V.permanent(M)
        nm = [f"Permanent shock {i + 1}" for i in range(z["np"])] + [f"Transitory shock {i + 1}" for i in range(k - z["np"])]
    if how == "mix":
        opt["ref"], nm = M.B, M.snames
    if how == "fn":
        opt["ref"], opt["fn"] = ident.P, ident
        nm = snames or nm
    if x.get("design") == "fix":
        opt["fixed"] = True
    D, A1 = V.draws(M, how, x["B"], x["bk"], bias=x["bias"], cb=lambda v: cb(.1 + .6 * v), opt=opt) if x["bk"] != "no" else ([], M.A)
    A0 = M.A
    M.A = A1                                                 # bias-corrected coefficients when asked for
    try:
        if how == "sign":
            R0, nm = parse(x["signs"], vs, N)
            nm += [f"Other shock {i + 1}" for i in range(k - len(nm))]
            if not D:
                D = [(M.A, M.S)] * 200
            (Q, r1), (X, r2) = V.signset(M, D, R0, H, x["hs"], 3000, 200, cb=lambda v: cb(.7 + .2 * v))
            md = np.median(Q, 0)
            j = int(np.argmin((((Q - md) / (Q.std(0) + 1e-12)) ** 2).sum((1, 2, 3))))
            P = Q[j][0]
            z["acc"] = (len(Q), r1, len(X), r2)
            est, W = md, Q[j]
            z["closest"] = W
        else:
            P = V.impact(M.A, M.S, M.E, how, z=opt.get("z"), **{a: b for a, b in opt.items() if a not in ("z", "fn", "fixed")})
            est = M.irf(P, H)
            X = np.array([np.einsum("hij,jl->hil", V.ma(ca(a), H), q) for a, _, q in D]) if D else np.zeros((0,) + est.shape)
        s = 1 / P[np.arange(P.shape[1]), np.arange(P.shape[1])] if x["unit"] == "one" and how not in ("sign", "perm") else None
        if x["unit"] == "one" and how == "iv":
            s = np.full(k, 1 / P[opt["pol"], 0])
        z["fe"], z["feb"] = shares(M, D, est if how != "sign" else z["closest"], X, how, H, [d[1] for d in D])
        if s is not None:
            est = est * s
            X = np.array([x_ / x_[0][opt.get("pol", None) if how == "iv" else np.arange(k), 0 if how == "iv" else np.arange(k)] for x_ in X]) if len(X) else X
        for a in (est, *X):
            a[:, cum] = np.cumsum(a[:, cum], 0)
        n1 = 1 if how == "iv" else k
        lv = x["level"] / 100
        if len(X):
            with np.errstate(all="ignore"):
                b = V.bands(est[:, :, :n1], X[:, :, :, :n1], lv, x["bt"])
        else:
            b = [np.full(est[:, :, :n1].shape, np.nan)] * 4
        G = np.indices((k, n1, H + 1))
        T = lambda a: a[:, :, :n1].transpose(1, 2, 0).ravel()
        z["d"] = pd.DataFrame(dict(response=G[0].ravel(), shock=G[1].ravel(), step=G[2].ravel(), est=T(est), lo=T(b[0]), hi=T(b[1]), slo=T(b[2]), shi=T(b[3])))
        z["sn"], z["rn"], z["P"], z["est"] = dict(enumerate(nm[:n1])), dict(enumerate(N)), P, est
        if how == "iv":
            u = M.E @ np.linalg.solve(M.S, P[:, 0])
            R = np.einsum("hij,j->hi", V.ma(ca(M.A), M.n - 1), P[:, 0])
            C = np.stack([np.convolve(R[:, i], u)[:M.n] for i in range(k)], 1)[:, :, None]
            z["hd"] = C, M.Z[M.p:] - C.sum(2), u[:, None]
            z["hn"] = nm[:1]
        else:
            Pq = np.linalg.cholesky(M.S) if how == "gen" else P
            z["hd"] = V.histdec(M, Pq)
            z["hn"] = nm
        z["D"] = [d for d in D] if how != "sign" else []
    finally:
        M.A = A0
    return z


def shares(M, D, est, X, how, H, S):
    m = V.ma(ca(M.A), H)
    if how == "raw":                                          # correlated shocks: the generalised shares
        how, g = "gen", lambda S0: S0 / np.sqrt(np.diag(S0))
        est, X = np.einsum("hij,jl->hil", m, g(M.S)), np.array([np.einsum("hij,jl->hil", V.ma(ca(d[0]), H), g(d[1])) for d in D])
    f = lambda R, S0, m0: V.fevd(R, S0, m0, how == "gen")
    if how in ("gen", "iv"):
        a = f(np.nan_to_num(est), M.S, m)
        b = np.array([f(np.nan_to_num(x), s, V.ma(ca(d[0]), H)) for x, s, d in zip(X, S, D)]) if len(X) else None
    else:
        a = V.fevd(est)
        b = np.array([V.fevd(x) for x in X]) if len(X) else None
    return a, b


# ================================================================ tabs
def tab_irf(o, R, z, x, p, note=""):
    d = z["d"]
    how = z["how"]
    if how == "short":
        a, q = z["over"]
        if q:
            st.caption(f"Test of the {q} extra restriction{'s' if q > 1 else ''}: χ²({q}) = {a:.3f}, p {peq(stats.chi2.sf(a, q))}.")
    if how == "iv":
        F, r2, n = z["F"]
        (R.note(f"First-stage F = {F:.2f} in {n} periods: the instrument is weak, below 10, and the responses are not reliable.", "warning") if F < 10 else st.caption(f"First-stage F = {F:.2f}, R² = {r2:.3f}, {n} periods."))
    if how == "sign":
        a = z["acc"]
        st.caption(f"{a[0]} accepted rotations of the estimated system ({100 * a[1]:.1f}% of those tried). Lines: median; bands also count the uncertainty of the estimates ({a[2]} systems).")
    if how == "vol":
        w, t = z["vol"]
        st.caption(f"Ratios of the variances of the shocks after and before the date: {', '.join(f'{v:.3f}' for v in w)}. They must differ from one another. Same covariance in both parts: χ²({t[1]}) = {t[0]:.2f}, p {peq(t[2])}.")
    sb = x["bk"] != "no" and st.toggle("Show bands that hold for all horizons together", False, key=o.k("supt"), persist_state=P_)
    outer = ("slo", "shi", f"{x['level']}% band, all horizons") if sb else None
    if x["bk"] == "no" and how != "sign":
        st.caption("Bands are switched off.")
    irf_view(o, R, d, z["sn"], z["rn"], "Impulse responses", f"{x['level']}% band", outer=outer)
    if x["cum"]:
        st.caption("Accumulated: " + ", ".join(x["cum"]) + ".")
    if len(z["sn"]) > 1:
        i = st.selectbox("Draw all the responses to", list(z["sn"]), format_func=z["sn"].get, key=o.k("one"), persist_state=P_)
        E = z["est"][:, :, i]
        s = np.abs(E).max(0)
        R.fig(pl.heat((E / np.where(s > 0, s, 1)).T, list(range(len(E))), list(z["rn"].values()), "Relative to the largest", -1, 1, xtitle="Horizon"), f"Pattern of the responses: {z['sn'][i]}", "Each response is divided by its largest absolute value.")
        lab = [f"{a} → {b}" for a in z["sn"].values() for b in z["rn"].values()]
        E = np.array([z["est"][:, r, j] for j in range(len(z["sn"])) for r in range(len(z["rn"]))])
        E = E / np.maximum(np.abs(E).max(1, keepdims=True), 1e-300)
        relief(R, E, list(range(E.shape[1])), lab, "All the responses", "Relative to the largest", "Horizon", "Shock → series", "Each response is divided by its largest absolute value. ")


def tab_fevd(o, R, z, x):
    a, b = z["fe"]if isinstance(z["fe"], tuple) else z["fe"], z["feb"]
    rn, sn = z["rn"], z["sn"]
    H = len(a)
    rs = st.multiselect("Series", list(rn), list(rn)[:6], format_func=rn.get, key=o.k("fr"), persist_state=P_)
    if not rs:
        return
    seg = [(n, CAT[j % len(CAT)], "", (lambda r, j=j: (np.arange(1, H + 1), a[:, r, j]))) for j, n in sn.items()]
    if z["how"] == "iv":
        seg.append(("All other shocks", "#c9c0ae", "", lambda r: (np.arange(1, H + 1), 1 - a[:, r, 0])))
    R.fig(pl.shares({}, rs, seg, rn), "Shares of the forecast error variance", "Generalised shares, rescaled to 100%." if z["how"] in ("gen", "raw") else "", data=pd.concat([pd.DataFrame({"Series": rn[r], "Horizon": np.arange(1, H + 1), **{sn[j]: 100 * a[:, r, j] for j in sn}}) for r in rs]))
    hs = [h for h in (1, 2, 4, 8, 12, 24, H) if h <= H]
    hs = sorted(set(hs))
    lo, hi = np.quantile(b, [.05, .95], axis=0) if b is not None and len(b) else (None, None)
    rows = [{"Series": rn[r], "Horizon": h, **{sn[j]: f"{100 * a[h - 1, r, j]:.1f}" + (f" [{100 * lo[h - 1, r, j]:.1f}, {100 * hi[h - 1, r, j]:.1f}]" if lo is not None else "") for j in sn}} for r in rs for h in hs]
    R.table(pd.DataFrame(rows), "Shares, %", "90% intervals in brackets." if lo is not None else "")
    if H > 2 and len(sn) > 1:
        r = st.selectbox("Series for the surface", list(rn), format_func=rn.get, key=o.k("fsf"), persist_state=P_)
        relief(R, 100 * a[:, r].T, list(range(1, H + 1)), list(sn.values()), f"Variance of {rn[r]}", "Share, %", "Horizon", "Shock")


def relief(R, Z, x, names, title, unit, xt, yt, note=""):
    """Surface and heat map of the same numbers. Z: names x x."""
    from .qhelp import surface
    from .surf import shades
    y = list(range(len(names)))
    f = surface(Z, x, y, unit, xt, "", shades(), zero=True)
    few = len(names) < 5 and max(map(len, names)) < 27
    f.update_layout(scene=dict(yaxis=dict(tickvals=y, ticktext=names if few else [str(i + 1) for i in y], title=dict(text="" if few else yt))))
    R.fig(f, f"{title}: surface", note + ("" if few else f"{yt}: the numbers count the rows of the heat map below, from the top. ") + "Drag to turn the surface.")
    R.fig(pl.heat(Z, x, names, unit, mid=0 if np.min(Z) < 0 else None, text=len(x) <= 13, xtitle=xt, ytitle=yt), f"{title}: heat map")


def tab_hd(o, R, z, p, tm, N):
    C, base, U = z["hd"]
    hn = z["hn"]
    i = st.selectbox("Series", list(range(len(N))), format_func=lambda i: N[i], key=o.k("hd"), persist_state=P_)
    x = p.time(tm)
    parts = [C[:, i, j] for j in range(C.shape[2])]
    act = C[:, i].sum(1) if len(hn) > 1 else None
    if len(hn) == 1:
        full = parts[0]
    R.fig(pl.histdec(x, parts, hn, act if act is not None else full), f"Historical decomposition of {N[i]}", ("Recursive shocks in the order of the series, as generalised shocks are not independent. " if z["how"] == "gen" else "") + ("Errors of the equations, which are correlated. " if z["how"] == "raw" else "") + "What each shock added to the series, less the part explained by the starting values and the deterministic terms.", data=pd.DataFrame({"Period": [p.tlab(a) for a in tm], **dict(zip(hn, parts)), "Baseline": base[:, i]}))
    y = base[:, i] + C[:, i].sum(1)
    f = pl.lines(x, [y, base[:, i]], [N[i], "Baseline" if len(hn) > 1 else "Without the shock"], N[i], colors=[pl.INK, pl.main()[2]])
    R.fig(f, "Series and baseline", "The baseline is the path without any shock after the start." if len(hn) > 1 else "The path the series would have had without this shock.")
    j = st.selectbox("Remove one shock from history", list(range(len(hn))), format_func=lambda j: hn[j], key=o.k("cf"), persist_state=P_) if len(hn) > 1 else 0
    R.fig(pl.lines(x, [y, y - C[:, i, j]], [N[i], f"without {hn[j]}"], N[i]), "Counterfactual path")
    R.fig(pl.panels(x, [U[:, j] for j in range(U.shape[1])], hn), "The shocks, in standard deviations")
    r = pd.DataFrame({"Shock": hn, "Largest": [p.tlab(tm[int(U[:, j].argmax())]) for j in range(U.shape[1])], "Value": U.max(0), "Smallest": [p.tlab(tm[int(U[:, j].argmin())]) for j in range(U.shape[1])], "Value ": U.min(0)})
    R.table(r, "Largest shocks")


def tab_forecast(o, R, M, F, p, t, N, H0, hold=None, note="Dummies and other regressors keep their last value."):
    """F: function H -> deterministic part of the next H periods."""
    c = st.columns([1, 2, 2, 1.6])
    H = c[0].number_input("Periods ahead", 1, 60, min(12, H0), key=o.k("fh"), persist_state=P_)
    fx = c[1].selectbox("Scenario: fix the path of", ["No scenario"] + N, key=o.k("sv"), persist_state=P_)
    v = c[2].text_input("Its values, period by period", "", key=o.k("sp"), help="For example 5 5 4: the first three periods. The other series follow the most likely shocks that give this path.", disabled=fx == "No scenario", persist_state=P_)
    f = F(H)
    m, W = V.forecast(M, H, f)
    s = np.sqrt(np.einsum("hii->hi", W))
    sc = None
    if fx != "No scenario" and v.strip():
        try:
            w = [float(a) for a in v.replace(",", " ").replace(";", " ").split()][:H]
            sc = V.scenario(M, H, f, {(h, N.index(fx)): a for h, a in enumerate(w)})
        except (ValueError, np.linalg.LinAlgError):
            st.error("Type numbers separated by spaces.")
    fut = np.arange(t[-1] + 1, t[-1] + 1 + H)
    xf = p.time(fut)
    k0 = min(len(M.Z), max(40, 3 * H))
    i = st.selectbox("Series to draw", list(range(len(N))), format_func=lambda i: N[i], key=o.k("fs"), persist_state=P_)
    q = [stats.norm.ppf(.5 + a / 2) for a in (.95, .8, .5)]
    g = pl.fan(p.time(t[-k0:]), M.Z[-k0:, i], xf, [(m[:, i] - a * s[:, i], m[:, i] + a * s[:, i], b) for a, b in zip(q, ("95%", "80%", "50%"))], m[:, i], ytitle=N[i], centername="Forecast")
    if sc:
        g.add_scatter(x=xf, y=sc[0][:, i], mode="lines+markers", line=dict(color=pl.main()[2], width=2.4, dash="dash"), name="Scenario", hovertemplate="%{y:.4g}")
    R.fig(g, f"Forecast of {N[i]}", "Intervals for normal errors with known coefficients. " + note)
    lab = [p.tlab(a) for a in fut]
    R.table(pd.DataFrame({"Period": lab, **{n: [f"{cell(m[h, j], 4)} [{cell(m[h, j] - q[0] * s[h, j], 4)}, {cell(m[h, j] + q[0] * s[h, j], 4)}]" for h in range(H)] for j, n in enumerate(N)}}), "Forecasts with 95% intervals", numbers=pd.DataFrame({"Period": lab, **{f"{n}{a}": z_ for j, n in enumerate(N) for a, z_ in (("", m[:, j]), (", standard error", s[:, j]))}}))
    if sc:
        R.table(pd.DataFrame({"Period": lab, **{n: sc[0][:, j] for j, n in enumerate(N)}}), f"Scenario: path of {fx} fixed", "Waggoner and Zha (1999).")
        irfgrid(R, [(n, np.arange(1, H + 1), sc[0][:, j] - m[:, j], None, None) for j, n in enumerate(N)], "Scenario less forecast", xtitle="Periods ahead", ytitle="Difference")
    if hold:
        rows = []
        for h, (a, b) in hold.items():
            for j, n in enumerate(N):
                e, u = np.sqrt((a[:, j] ** 2).mean()), np.sqrt((b[:, j] ** 2).mean())
                rows.append({"Series": n, "Periods ahead": h, "Forecasts": len(a), "Root mean squared error": e, "Mean absolute error": np.abs(a[:, j]).mean(), "Random walk": u, "Theil's U": e / u if u else np.nan})
        R.table(pd.DataFrame(rows).sort_values(["Series", "Periods ahead"]), "Accuracy at the end of the sample", "The system is estimated again before every forecast. Theil's U below one: better than repeating the last value.")


def tab_system(R, M, p, tm, N, per, less, X=None, deep=True):
    """Tests of the residuals of the whole system."""
    n, k = M.E.shape
    hmx = max(1, min(4 if per < 12 else 12, int((n - (X if X is not None else M.X).shape[1]) / k / 3)))
    rows = []
    for h in sorted({1, 2, hmx, min(hmx, 4)}):
        s = V.serial(M, h, X)
        rows.append({"Test": f"Serial correlation, lags 1 to {h}: LM" if h > 1 else "Serial correlation, lag 1: LM", "Statistic": s["lm"], "Degrees of freedom": str(s["df"]), "p": s["p"], "Null hypothesis": "no serial correlation"})
        if np.isfinite(s["F"]):
            rows.append({"Test": f"The same, F form of Rao, lag{'s 1 to' if h > 1 else ''} {h}", "Statistic": s["F"], "Degrees of freedom": f"{s['df']}, {s['d2']:.0f}", "p": s["pF"], "Null hypothesis": "no serial correlation"})
    hs = [h for h in (M.p + 2, max(8, 2 * M.p + 2), max(12, 3 * M.p)) if h < n / 3]
    for h, q, a, df, p1, p2 in V.portmanteau(M, hs, less) if hs else []:
        if df > 0:
            rows += [{"Test": f"Portmanteau, {h} lags, adjusted", "Statistic": a, "Degrees of freedom": str(df), "p": p2, "Null hypothesis": "no serial correlation"}]
    for q in (1, 4):
        a = V.march(M.E, q)
        if a and n > q * (k * (k + 1) // 2) + 15:
            rows.append({"Test": f"Multivariate ARCH, lag{'s 1 to 4' if q > 1 else ' 1'}", "Statistic": a[0], "Degrees of freedom": str(a[1]), "p": a[2], "Null hypothesis": "constant variances and covariances"})
    a = V.white(M, X)
    if a:
        rows.append({"Test": "White, without cross products", "Statistic": a[0], "Degrees of freedom": str(a[1]), "p": a[2], "Null hypothesis": "constant variances and covariances"})
    rows += [{"Test": f"Normality: {a.lower() if a[0] != 'J' else a}", "Statistic": b, "Degrees of freedom": str(c), "p": d, "Null hypothesis": "normal errors"} for a, b, c, d in V.normal(M.E)]
    d = pd.DataFrame(rows)
    s = d.astype(object)
    s["Statistic"] = [cell(v, 3) + star(q) for v, q in zip(d["Statistic"], d["p"])]
    s["p"] = [pval(v) for v in d["p"]]
    s["At 5%"] = ["Problem" if v < .05 else "Passed" for v in d["p"]]
    R.table(s.rename(columns={"p": "p-value"}), "Tests of the residuals of the system", STARS + " Serial correlation calls for more lags; changing variance for the wild bootstrap; non-normal errors matter little for the responses.", numbers=d.rename(columns={"p": "p-value"}))
    one = []
    for j in range(k):
        e = M.E[:, j]
        r = np.corrcoef(e[1:], e[:-1])[0, 1]
        a = V.march(e[:, None], 1)
        jb = stats.jarque_bera(e)
        one.append({"Equation": N[j], "Durbin-Watson": np.sum(np.diff(e) ** 2) / (e @ e), "First autocorrelation": r, "ARCH, p-value": pval(a[2]), "Jarque-Bera, p-value": pval(jb[1]), "Skewness": stats.skew(e), "Kurtosis": stats.kurtosis(e, fisher=False), "Largest residual, standard deviations": np.abs(e).max() / e.std(), "In": p.tlab(tm[int(np.abs(e).argmax())])})
    R.table(pd.DataFrame(one), "Equation by equation")
    x = p.time(tm)
    R.fig(pl.panels(x, [M.E[:, j] / M.E[:, j].std() for j in range(k)], N), "Standardised residuals")
    c = st.columns(2)
    with c[0]:
        R.fig(pl.heat(np.corrcoef(M.E.T), N, N, "Correlation", -1, 1), "Correlation of the residuals")
    with c[1]:
        H = min(12, n // 4)
        E = (M.E - M.E.mean(0)) / M.E.std(0)
        A = np.array([[abs(E[h:, i] @ E[:n - h, j]) / n for h in range(1, H + 1)] for i in range(k) for j in range(k)])
        R.fig(pl.heat(A, list(range(1, H + 1)), [f"{N[i]} on {N[j]}" for i in range(k) for j in range(k)], "Absolute value", 0, max(.3, A.max()), text=False, xtitle="Lag"), "Autocorrelations and cross-correlations of the residuals", f"Values above {1.96 / np.sqrt(n):.2f} are unusual.")
    if deep:
        sysdiag.full(R, M, p, tm, N, less, X)


def tab_stability(R, M, p, tm, X=None):
    rt = np.sort_complex(M.roots())
    a = np.abs(rt)
    o = np.argsort(-a)
    unit, free = isinstance(M, V.Vecm), getattr(M, "free", False)
    c = st.columns([1, 1.2])
    with c[0]:
        R.fig(pl.unitcircle(rt), "Roots of the system", "Roots close to one stand for the unit roots; their number need not be known." if free else f"{M.k - M.r} root{'s' if M.k - M.r != 1 else ''} equal one by construction." if unit else "All inside the circle: the system is stable.")
    with c[1]:
        R.table(pd.DataFrame([{"Root": f"{rt[i].real:.4f}" + (f" ± {abs(rt[i].imag):.4f}i" if rt[i].imag else ""), "Modulus": a[i], "Length of the cycle, periods": 2 * np.pi / abs(np.angle(rt[i])) if abs(rt[i].imag) > 1e-9 else np.nan, "Half-life, periods": np.log(.5) / np.log(a[i]) if 1e-6 < a[i] < 1 - 1e-9 else np.nan} for i in o if rt[i].imag >= 0][:12]), "Roots")
    if free:
        n1 = int((a > .95).sum())
        st.info(f"{n1} root{'s are' if n1 != 1 else ' is'} above 0.95 in modulus, the largest is {a.max():.4f}. Two roots near one that belong to the same series point to an I(2) component.")
    elif not unit:
        (st.success if a.max() < 1 else st.error)("The system is stable: every root is inside the unit circle." if a.max() < 1 else "The system is not stable: a root is on or outside the unit circle. The responses do not die out; use changes, or an error-correction model.")
    s = V.stability(M, X=X)
    if s:
        g, v, df = s
        f = pl.lines(p.time(tm[g - 1]), [v], ["LR"], "Chow likelihood ratio")
        f.add_hline(y=stats.chi2.ppf(.95, df), line=dict(color=pl.main()[2], width=1.6, dash="dash"))
        j = int(v.argmax())
        R.fig(f, "Change of all the coefficients at each date", f"Dashed: 5% value for a date known in advance, χ²({df}). The largest value, {v[j]:.1f} after {p.tlab(tm[g[j] - 1])}, needs a higher limit because the date was searched for.")
    E = M.E
    n, k = E.shape
    w = np.cumsum(E / E.std(0), 0) / np.sqrt(n)
    f = pl.lines(p.time(tm), [w[:, j] for j in range(k)], [f"Equation {j + 1}" for j in range(k)], "Cumulated residuals")
    for b in (1.36, -1.36):
        f.add_hline(y=b, line=dict(color="#8a7a5c", width=1.4, dash="dash"))
    R.fig(f, "Cumulated residuals of each equation (OLS CUSUM)", "Dashed: 5% limits. Crossing them is a sign of an unstable equation.")


def tab_moving(o, R, z, p, N):
    """Responses estimated in moving windows. z: dict(t, W (windows, H + 1, k, k), names)."""
    if z is None:
        st.info("Switch on “Responses in moving windows” in the options.")
        return
    k = len(N)
    c = st.columns(2)
    j = c[0].selectbox("Shock", list(range(k)), format_func=lambda i: N[i] + " shock", key=o.k("ms"), persist_state=P_)
    i = c[1].selectbox("Response of", list(range(k)), index=min(1, k - 1), format_func=lambda i: N[i], key=o.k("mr"), persist_state=P_)
    A = z["W"][:, :, i, j]
    x = p.time(z["t"])
    surf.over(R, p, z["t"], np.arange(A.shape[1]), A, f"{N[j]} shock → {N[i]}, by last period of the window", "Horizon", f"Windows of {z['w']} periods.", .01, "Response")
    hs = [h for h in (0, 1, 2, 4, 8) if h < A.shape[1]]
    R.fig(pl.lines(x, [A[:, h] for h in hs], [f"after {h} periods" if h else "same period" for h in hs], "Response", zero=True), "Selected horizons over time")


def moving(Z, D, pp, w, how, H, cum, order=None, most=120):
    T = len(Z)
    ends = np.unique(np.linspace(w, T, min(most, T - w + 1)).round().astype(int))
    W, ok = [], []
    for e in ends:
        d = D[e - w:e]
        d = d[:, (np.ptp(d, 0) > 0) | (np.abs(d).min(0) > 0) & (np.arange(d.shape[1]) == 0)]
        try:
            M = V.Var(Z[e - w:e], pp, d)
        except (ModelError, np.linalg.LinAlgError):
            continue
        a = M.irf(M.impact("gen" if how == "gen" else "chol"), H)
        a[:, cum] = np.cumsum(a[:, cum], 0)
        W.append(a)
        ok.append(e - 1)
    if len(ok) < 5:
        raise ModelError("The moving windows are too short for this system. Use longer windows or fewer lags.")
    return np.array(W), np.array(ok)
