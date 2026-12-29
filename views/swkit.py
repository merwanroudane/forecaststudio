"""Shared by the systems with regimes: threshold VAR, smooth transition VAR, threshold error correction. Choosing the variable that switches, and every table and figure of the results."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from scipy import stats
from engine import tsw as S, vsys as V
from engine.base import ModelError
from ui import plots as pl
from ui.colors import CAT
from ui.report import cell, pval, peq
from . import surf, sysdiag, varkit as K
from .common import draws_fig, star
from .qhelp import surface
from .regkit import HOW, IC, STARS, fitfig, irfgrid, one, testtab
from .thr1 import lrfig, names, shade, tvfig

P_ = "session"
FORM = {"lev": "Its value", "ma": "Its mean over", "ch": "Its change over"}
WHAT = {"all": "All the coefficients", "det": "Fixed terms only", "lag": "Lags only"}
CH = {"all": ("det", "ec", "lag"), "det": ("det",), "lag": ("lag",), "ec": ("ec",), "decl": ("det", "ec")}
SIM = {"wild": "Wild", "iid": "Resampled"}
col = lambda m: CAT[(m + 1) % len(CAT)]


# ================================================================ choosing what switches
def switch(o, p, vs, ect=False):
    """Widgets of the variable that decides the regime."""
    c = st.columns([2.2, 1.4, .9, 1.7, 1.2])
    out = [v for v in p.vars if v not in vs]
    d = ({"_ect": "Distance from the long-run relation"} if ect else {"_any": "Best series of the system"}) | {v: v for v in vs} | {v: f"{v} (outside the system)" for v in out}
    q = o.sel(c[0], "q", "Regimes follow", d, index=0 if ect else 1, help="A series of the system enters as it does in the system. A series outside the system stays where it is in forecasts and responses.")
    f = o.sel(c[1], "form", "Through", FORM, off=q in ("_any",))
    o.int(c[2], "span", "Periods", 2 if f == "ma" else 1, 1, 24, off=f == "lev")
    a = o.sel(c[3], "dhow", "Periods before", {"typed": "Typed by me", "best": "Best of 1 up to"}, index=1 if q == "_any" else 0)
    o.int(c[4], "d", "Delay" if a == "typed" else "Largest delay", 1 if a == "typed" else 4, 1, 24)
    if q in out:
        o.sel(st.columns([2, 4])[0], "qhow", "The outside series enters as", {k: v for k, v in HOW.items() if k != "auto"})


def candidates(x, p, vs, N, t, beta=None, bname="Distance from the relation"):
    """List of (label, delay, sel, outside series) for the choices of switch()."""
    k = len(vs)
    ds = [x["d"]] if x["dhow"] == "typed" else range(1, x["d"] + 1)
    qs = list(vs) if x["q"] == "_any" else [x["q"]]
    f, m = ("lev", 1) if x["q"] == "_any" else (x["form"], x["span"])
    out = []
    for q in qs:
        e = None
        if q == "_ect":
            w, nm = np.asarray(beta, float), bname
        elif q in vs:
            w, nm = np.eye(k)[vs.index(q)], N[vs.index(q)]
        else:
            a, ta = p.get([q])
            y, nm = one(q, a[:, 0], x.get("qhow", "lev"))
            ta = np.asarray(ta)[len(ta) - len(y):]
            e = pd.Series(y, index=ta)
        for d in ds:
            lab = nm + (f", {d} before" if d > 0 else "")
            if f == "ma" and m > 1:
                lab = f"Mean of {nm} over {m}, {d} before"
            elif f == "ch":
                lab = f"Change of {nm} over {m}, {d} before"
            if e is None:
                s = np.zeros((d + (m if f == "ch" else m - 1 if f == "ma" else 0), k))
                if f == "ma":
                    s[d - 1:d - 1 + m] = w / m
                else:
                    s[d - 1] = w
                    if f == "ch":
                        s[d - 1 + m] = -w
                out.append((lab, d, s, None))
            else:
                g = lambda h: e.reindex(np.asarray(t) - h).to_numpy(float)
                v = np.mean([g(d + i) for i in range(m)], 0) if f == "ma" else g(d) - g(d + m) if f == "ch" else g(d)
                j = np.flatnonzero(np.isfinite(v))
                if len(j) < 20 or not np.isfinite(v[j[0]:]).all():
                    raise ModelError(f"{q} is not complete over the periods of the system with this delay.")
                out.append((lab, d, None, v))
    return out


def names_of(N, Fn, p, vec=False):
    return list(Fn) + (["ECT(-1)"] if vec else []) + [f"{'Δ' if vec else ''}{n}(-{l})" for l in range(1, p + 1) for n in N]


def rnames(F):
    return ["Low side", "High side"] if F.kind == 1 else ["Near the location", "Far from it"] if F.kind == 2 else ["Between the locations", "Outside them"] if F.kind == 3 else [n + " regime" for n in names(F.M)] if F.M > 1 else ["One regime"]


def sig(F):
    return F.E.shape, float((F.E ** 2).sum()), float(F.E[0, 0]), tuple(np.round(np.atleast_1d(F.th), 10)), float(F.gam), F.kind


# ================================================================ regimes
def tab_regimes(o, R, F, z, p):
    s, N, tm, rn = F.sys, z["N"], z["tm"], rnames(F)
    x = p.time(tm)
    w = F.g
    r = F.r if F.kind == 0 else (w[:, 1] > .5).astype(int)
    if F.kind:
        c = st.columns(2)
        i = np.argsort(s.q)
        with c[0]:
            f = pl.lines(s.q[i], [w[i, 1]], ["Weight"], f"Weight of “{rn[1].lower()}”", z["qn"], markers=True)
            for v in F.th:
                f.add_vline(x=float(v), line=dict(color=pl.main()[2], dash="dash", width=1.6))
            R.fig(f, "Shape of the transition", "Every point is a period. Dashed: location.")
        with c[1]:
            f = pl.lines(x, [w[:, 1]], ["Weight"], f"Weight of “{rn[1].lower()}”")
            f.add_hline(y=.5, line=dict(color="#8a7a5c", dash="dash", width=1.2))
            R.fig(f, "Weight through time")
    f = tvfig(p, tm, s.q, F.th, z["qn"], r, F.M) if F.kind == 0 else pl.lines(x, [s.q], [z["qn"]], z["qn"])
    if F.kind:
        for v in F.th:
            f.add_hline(y=float(v), line=dict(color=pl.main()[2], width=2, dash="dash"))
    R.fig(f, "The variable that switches", "Dashed: thresholds. Background: regime." if F.kind == 0 else "Dashed: locations.")
    i = st.selectbox("Series drawn over the regimes", list(range(len(N))), format_func=lambda i: N[i], key=o.k("rgs"), persist_state=P_)
    Y = F.Z[s.s0:]
    f = pl.lines(x, [Y[:, i]], [N[i]], N[i], colors=[pl.INK])
    R.fig(pl.finish(shade(f, p, tm, r, F.M), 360, True) if F.kind == 0 else f, f"{N[i]} and the regimes")
    rows = []
    for m in range(F.M):
        k = r == m
        run = np.diff(np.flatnonzero(np.diff(np.r_[0, k.astype(int), 0])))[::2]
        q = s.q[k]
        rows.append({"Regime": rn[m], "Periods": int(k.sum()), "Share, %": 100 * k.mean(), "Visits": len(run), "Mean length of a visit": run.mean() if len(run) else np.nan, "Longest visit": int(run.max()) if len(run) else 0, "Switching variable from": q.min() if len(q) else np.nan, "to": q.max() if len(q) else np.nan})
    R.table(pd.DataFrame(rows), "The regimes", "" if F.kind == 0 else "A period counts for the regime with the larger weight.")
    if F.M > 1 and len(np.unique(r)) > 1:
        T = np.zeros((F.M, F.M))
        np.add.at(T, (r[:-1], r[1:]), 1)
        with np.errstate(all="ignore"):
            P = 100 * T / T.sum(1, keepdims=True)
        with st.columns([1.3, 1])[0]:
            R.fig(pl.heat(np.nan_to_num(P), [f"to {a.lower()}" for a in rn], [f"from {a.lower()}" for a in rn], "%", 0, 100, fmt=".1f"), "Moves between the regimes, % of periods")
        d = [dict(Series=N[j], **{f"{a}: {rn[m].split(' regime')[0].lower()}": (g(Y[r == m, j]) if (r == m).sum() > 1 else np.nan) for a, g in (("Mean", np.mean), ("Std. dev.", lambda v: np.std(v, ddof=1))) for m in range(F.M)}) for j in range(len(N))]
        R.table(pd.DataFrame(d), "The series inside each regime")


def tab_threshold(o, R, F, z, p):
    """Point estimates, likelihood ratio, bootstrap distribution, criterion for pairs."""
    s = F.sys
    bs = z.get("re") or []
    rows = []
    P = None
    if F.kind == 0 and len(F.th) == 1 and not z.get("restrict"):
        a, v = s.profile()
        P = S.lrci(a, v, F.n)
    T = np.array([b.th for b in bs if len(b.th) == len(F.th)])
    al = z.get("level", 90)
    for i, v in enumerate(F.th):
        d = {"": ("Threshold" if F.kind == 0 else "Location") + (f" {i + 1}" if len(F.th) > 1 else ""), "Estimate": v, "Periods at or below it": int((s.q <= v).sum()), "% of the sample": 100 * (s.q <= v).mean()}
        if P:
            d["95% set, likelihood ratio"] = f"[{cell(P['lo'], 4)}, {cell(P['hi'], 4)}]" + ("" if P["joined"] else " with gaps")
        if len(T) > 10:
            a, b = np.quantile(T[:, i], [.5 - al / 200, .5 + al / 200])
            d[f"{al}% interval, bootstrap"] = f"[{cell(a, 4)}, {cell(b, 4)}]"
        rows.append(d)
    if F.kind:
        V_ = S.transse(F)
        se = np.sqrt(np.maximum(np.diag(V_)[F.q * F.k:], 0))
        if not F.fixed:
            rows.insert(0, {"": "Speed of the transition", "Estimate": F.gam})
        for d, e in zip(rows, se):
            d["Standard error"] = e
            d["Periods at or below it"] = d.get("Periods at or below it", "")
        if not F.fixed and len(T) > 10:
            a, b = np.quantile([q.gam for q in bs], [.5 - al / 200, .5 + al / 200])
            rows[0][f"{al}% interval, bootstrap"] = f"[{cell(a, 4)}, {cell(b, 4)}]"
    d = pd.DataFrame(rows)
    R.table(d, "Thresholds" if F.kind == 0 else "Speed and location", (f"Likelihood ratio set: Hansen (2000), read as a guide in a system. Its critical value assumes errors with the same variance on both sides of the threshold." if P else "") + ("The speed is divided by the standard deviation of the switching variable. A large standard error of the speed is usual: many large values draw the same curve, and the t ratio is not a test of linearity." if F.kind else ""))
    if F.kind and not F.fixed and F.gam > .95 * F.gmax:
        R.note("The speed reached its largest allowed value: the transition is practically a jump. A threshold system says the same with one parameter less.", "warning")
    lo, hi = np.quantile(s.q, [z["trim"], 1 - z["trim"]])
    if F.kind and any(abs(v - e) < 1e-3 * (hi - lo) for v in F.th for e in (lo, hi)):
        R.note("A location stopped at the edge of the values that were searched. A smaller share of periods in each regime lets it go further.", "warning")
    if P:
        R.fig(lrfig(P, z["qn"]), "Confidence set of the threshold", "Values whose likelihood ratio lies below the dashed line cannot be told apart from the estimate.")
    if len(T) > 10:
        R.fig(pl.hists([T[:, i] for i in range(T.shape[1])], [("Threshold" if F.kind == 0 else "Location") + f" {i + 1}" for i in range(T.shape[1])], z["qn"]), "Bootstrap distribution of the thresholds", f"{len(T)} samples rebuilt from the estimated system, thresholds searched again in each.")
    if F.kind == 0 and len(F.th) == 2:
        g, W = S.pairs(s, z.get("restrict"))
        W = F.n * (z["ld0"] - W)
        R.fig(surface(W.T, g, g, "Likelihood ratio", "First threshold", "Second threshold", surf.shades()), "Gain over one regime for every pair of thresholds", "Drag to turn the surface. The highest point is the estimate.")
        R.fig(pl.heat(W.T, [float(a) for a in g], [float(a) for a in g], "Likelihood ratio", text=False, xtitle="First threshold", ytitle="Second threshold"), "The same as a heat map")
    if F.kind in (1, 2) and not F.fixed:
        a, b, L = F.surface
        L = np.where(np.isfinite(L), F.n * (z["ld0"] - L), np.nan)
        f = surface(L, b, np.log(a), "Likelihood ratio", "Location", "Speed (log)", surf.shades())
        R.fig(f, "Gain over one regime for every speed and location", "Drag to turn the surface. A long flat ridge along the speed means that the data say little about how fast the change is.")


# ================================================================ coefficients
def tab_coef(o, R, F, z, p):
    N, nm, rn = z["N"], z["names"], rnames(F)
    vec = F.sys.vec
    j = st.selectbox("Equation", list(range(F.k)), format_func=lambda j: ("Δ" if vec else "") + N[j], key=o.k("eq"), persist_state=P_)
    se = F.se(z["rob"])
    A, B = [], []
    for v in range(F.sys.K):
        a, b = {"Term": nm[v]}, {"Term": nm[v]}
        ix = [F.at(m, v) for m in range(F.M)]
        for m, i in enumerate(ix):
            n = rn[m]
            if i is None:
                a[n], b[n] = "held at 0", 0.
                continue
            e, s = F.C[i, j], se[i, j]
            q = 2 * stats.t.sf(abs(e / s), F.df) if s > 0 else np.nan
            a[n], b[n], b[n + ", s.e."], b[n + ", p"] = f"{cell(e, 4)}{star(q)} ({cell(s, 4)})", e, s, q
        if F.M > 1:
            q = [{(ix[0], j): 1., (i, j): -1.} for i in ix[1:] if i is not None and ix[0] is not None and i != ix[0]]
            w = F.wald(q, z["rob"]) if q else (np.nan, 0, np.nan)
            a["Same in all, p"], b["Same in all, p"] = pval(w[2]) if q else "one value", w[2]
        A.append(a)
        B.append(b)
    y, f = F.Y[:, j], F.Y[:, j] - F.E[:, j]
    r2 = 1 - F.E[:, j] @ F.E[:, j] / ((y - y.mean()) @ (y - y.mean()))
    R.table(pd.DataFrame(A), f"Equation of {'Δ' if vec else ''}{N[j]}", STARS + f" Standard errors in brackets{', robust to changing variance' if z['rob'] else ''}, with the {'transition' if F.kind else 'thresholds'} taken as known. R² = {r2:.4f}.", numbers=pd.DataFrame(B))
    if F.kind == 0:
        rs = []
        for m in range(F.M):
            k = F.r == m
            e = F.E[k, j]
            rs.append({"Regime": rn[m], "Periods": int(k.sum()), "Standard deviation of the errors": np.sqrt(e @ e / max(len(e), 1)), "R² inside the regime": 1 - e @ e / ((y[k] - y[k].mean()) @ (y[k] - y[k].mean()))})
        R.table(pd.DataFrame(rs), "Fit inside each regime")
    R.fig(fitfig(p, z["tm"], y, f, ("Δ" if vec else "") + N[j]), "Observed and fitted")
    T = np.array([[F.C[F.at(m, v), i] / se[F.at(m, v), i] if F.at(m, v) is not None and se[F.at(m, v), i] > 0 else 0. for v in range(F.sys.K)] for i in range(F.k) for m in range(F.M)])
    R.fig(pl.heat(T, nm, [f"{N[i]}, {rn[m].lower()}" for i in range(F.k) for m in range(F.M)], "t ratio", -5, 5, fmt=".1f", mid=0), "All the t ratios", "Beyond 2 in absolute value: different from zero at 5%.")
    if F.M > 1:
        tab_equal(R, F, z)


def tab_equal(R, F, z):
    """Do the coefficients and the covariances differ between the regimes?"""
    s, N, rn = F.sys, z["N"], rnames(F)
    rob = z["rob"]

    def eq(vs, js, pr):
        q = []
        for v in vs:
            for a, b in pr:
                i, k = F.at(a, v), F.at(b, v)
                if i is not None and k is not None and i != k:
                    q += [{(i, j): 1., (k, j): -1.} for j in js]
        return F.wald(q, rob) if q else None
    al = [(0, m) for m in range(1, F.M)]
    J = range(F.k)
    bl = {"det": "Fixed terms", "ec": "Speeds of adjustment", "lag": "Lags"}
    rows = [("All the coefficients", eq(s.a, J, al))] + [(bl[b], eq([v for v in s.a if s.block[v] == b], J, al)) for b in bl if b in [s.block[v] for v in s.a]]
    if F.M > 2:
        rows += [(f"All, {rn[a].lower()} and {rn[b].lower()}", eq(s.a, J, [(a, b)])) for a in range(F.M) for b in range(a + 1, F.M)]
    rows += [(f"Equation of {N[j]}", eq(s.a, [j], al)) for j in J] if F.k > 1 else []
    testtab(R, [(a, b[0], b[2], "the same in every regime") for a, b in rows if b], "Are the coefficients the same in every regime?", f"{STARS} F tests{' robust to changing variance' if rob else ''}. They take the {'transition' if F.kind else 'threshold'} as known, so they reject too easily; the tests of the tab “How many regimes” do not have this weakness.")
    if F.kind == 0:
        q = S.covariances(F)
        if q:
            testtab(R, [("Covariance of the errors", q[0], q[2], "the same in every regime")], "Do the errors have the same covariance?", f"Likelihood ratio with the correction of Box, χ²({q[1]}). It is sensitive to errors that are not normal. If it rejects, let the shocks have the size of their regime.")
    if F.k <= 8:
        C = [np.corrcoef(F.E[F.r == m].T) if F.kind == 0 else (lambda d: F.Sj[m] / np.outer(d, d))(np.sqrt(np.diag(F.Sj[m]))) for m in range(F.M)]
        f = pl.grid(1, F.M, rn)
        for m in range(F.M):
            f.add_trace(go.Heatmap(z=C[m][::-1], x=N, y=N[::-1], zmin=-1, zmax=1, colorscale=pl.scale(), showscale=m == F.M - 1, text=np.round(C[m][::-1], 2), texttemplate="%{text}", colorbar=dict(title="Correlation", thickness=14)), row=1, col=m + 1)
        R.fig(pl.finish(f, 330, False, False), "Correlation of the errors in each regime")
        R.table(pd.DataFrame([{"Equation": N[j], **{rn[m]: np.sqrt(F.Sj[m][j, j]) for m in range(F.M)}} for j in range(F.k)]), "Standard deviation of the errors in each regime")


# ================================================================ how many regimes
def tab_number(o, R, F, z, p):
    s = F.sys
    q = z.get("lr")
    if q:
        L, sup = q
        nm = lambda m: "One regime" if m == 0 else f"{m + 1} regimes"
        d = pd.DataFrame([{"Null hypothesis": nm(a["a"]), "Alternative": nm(a["b"]), "Likelihood ratio": cell(a["LR"], 3) + star(a["p"]), "Bootstrap p": pval(a["p"]), "10%": a["cv"][0], "5%": a["cv"][1], "1%": a["cv"][2]} for a in L])
        R.table(d, "How many regimes?", STARS + f" Hansen (1999), Lo and Zivot (2001). {z['Bt']} samples made under the null hypothesis, {z['bnote']}; the thresholds are searched in every sample.", numbers=pd.DataFrame([{k: v for k, v in a.items() if k not in ("draws", "cv", "grid")} for a in L]))
        R.fig(draws_fig([(f"{nm(a['a'])} against {a['b'] + 1}", a["draws"], a["grid"], a["cv"][1]) for a in L if len(a["draws"])]), "Bootstrap distributions of the likelihood ratios", "The observed value is the one on the grid that the samples also use.")
        testtab(R, [(a, b, c, "one regime") for a, b, c, _ in sup], "One regime against two: three ways to use all the thresholds", STARS + " Andrews and Ploberger (1994), Hansen (1996). The mean and the exponential mean have more power against moderate changes.")
    else:
        st.caption("The tests with samples are switched off in the options.")
    if z.get("tsay"):
        T = z["tsay"]
        n = pd.DataFrame([{"Switching variable": a, "C(d)": b[0], "Degrees of freedom": b[1], "p-value": b[2]} for a, b in T])
        d = n.astype(object)
        d["C(d)"] = [cell(b[0], 3) + star(b[2]) for _, b in T]
        d["p-value"] = [pval(b[2]) for _, b in T]
        R.table(d, "Tsay's test for each candidate", STARS + " Tsay (1998): the periods are ordered by the switching variable and the system is estimated recursively; under one regime the errors are not explained by the regressors. The threshold is not needed.", numbers=n)
        if len(T) > 1:
            R.fig(pl.bars([a for a, _ in T], [[-np.log10(max(b[2], 1e-16)) for _, b in T]], "−log10 of the p-value", ""), "Evidence of a threshold for each candidate", "Above 1.3: rejection at 5%. The largest is the best choice of the variable and of the delay by this test.")
    if z.get("fits"):
        d = pd.DataFrame(z["fits"])
        s_ = d.astype(object)
        for c in ("AIC", "BIC", "Hannan-Quinn"):
            s_[c] = [cell(v, 2) + (" ◄" if v == d[c].min() else "") for v in d[c]]
        R.table(s_, "Criteria by number of regimes", "◄ smallest value. Every threshold counts as one parameter.", numbers=d)


def lintab(R, L, note=""):
    d = pd.DataFrame([{"Test": a, "F": b["F"], "Degrees of freedom": f"{b['d1']}, {b['d2']:.0f}" if np.isfinite(b["d2"]) else "", "p-value": b["p"], "LM": b["LM"], "p, χ²": b["pLM"], "Likelihood ratio": b["LR"], "p, χ² ": b["pLR"]} for a, b in L])
    s = d.astype(object)
    s["F"] = [cell(a, 3) + star(b) for a, b in zip(d["F"], d["p-value"])]
    for c in ("p-value", "p, χ²", "p, χ² "):
        s[c] = [pval(v) if np.isfinite(v) else "" for v in d[c]]
    return s, d, (STARS + " " + note).strip()


# ================================================================ responses
def rgrid(items, names_, xt="Periods", yt="Response", nc=3, cols=None):
    """Small figures with one line per regime. items: (title, x, [(values, lower, upper) or None for each name])."""
    nc = min(nc, len(items))
    nr = int(np.ceil(len(items) / nc))
    f = pl.grid(nr, nc, [i[0] for i in items])
    for j, (n, x, L) in enumerate(items):
        ro, co = j // nc + 1, j % nc + 1
        for m, q in enumerate(L):
            if q is None:
                continue
            c = (cols or [col(a) for a in range(len(L))])[m]
            if q[1] is not None:
                f.add_scatter(x=np.r_[x, x[::-1]], y=np.r_[q[2], q[1][::-1]], fill="toself", fillcolor=pl.rgba(c, .15), line=dict(width=0), hoverinfo="skip", showlegend=False, legendgroup=str(m), row=ro, col=co)
            f.add_scatter(x=x, y=q[0], mode="lines", line=dict(color=c, width=2.4), name=names_[m], legendgroup=str(m), showlegend=j == 0, hovertemplate="%{y:.4g}", row=ro, col=co)
        f.add_hline(y=0, line=dict(color="#8a7a5c", width=1), row=ro, col=co)
    f.update_xaxes(title_text=xt, row=nr)
    f.update_yaxes(title_text=yt, col=1)
    return pl.finish(f, 90 + (250 if nr > 1 else 320) * nr, True)


def frame(items, names_):
    return pd.concat([pd.DataFrame({"Response": n, "Horizon": x, **{f"{names_[m]}{s}": q[i] for m, q in enumerate(L) if q is not None for i, s in enumerate(("", ", lower", ", upper")) if q[i] is not None}}) for n, x, L in items])


def tab_irf(o, R, F, z, p):
    """Responses inside each regime."""
    est, D = z["irf"]
    N, rn = z["N"], rnames(F)
    H = est.shape[1] - 1
    x = np.arange(H + 1)
    st.caption("Recursive shocks in the order of the series. The system is taken as if it stayed in the regime for good; the tab “Responses that may change regime” lets it move.")
    c = st.columns([2, 1.2])
    j = c[0].selectbox("Shock", list(range(F.k)), format_func=lambda j: N[j], key=o.k("ish"), persist_state=P_)
    cum = c[1].toggle("Accumulate", False, key=o.k("icu"), persist_state=P_)
    g = (lambda A: np.cumsum(A, -1)) if cum else (lambda A: A)
    lo, hi = .5 - z["level"] / 200, .5 + z["level"] / 200
    it = []
    for i in range(F.k):
        L = []
        for m in range(F.M):
            q = np.quantile(g(D[:, m, :, i, j]), [lo, hi], axis=0) if D is not None and len(D) > 10 else (None, None)
            L.append((g(est[m, :, i, j]), *q))
        it.append((N[i], x, L))
    R.fig(rgrid(it, rn), f"Responses to a shock of {N[j]} in each regime", (f"Bands: {z['level']}%, {len(D)} samples with the regimes held. " if D is not None and len(D) > 10 else "") + "A shock of one standard deviation of the errors" + (" of the regime." if z["own"] else ", the same in every regime."), data=frame(it, rn))
    hs = [h for h in (0, 1, 2, 4, 8, 12, 24) if h <= H]
    rows = []
    for i, (n, _, L) in enumerate(it):
        for h in hs:
            d = {"Response": n, "Horizon": h}
            for m in range(F.M):
                e, a, b = L[m]
                d[rn[m]] = cell(e[h], 4) + (f" [{cell(a[h], 4)}, {cell(b[h], 4)}]" if a is not None else "")
            if D is not None and F.M > 1 and len(D) > 10:
                q = np.quantile(g(D[:, -1, :, i, j])[:, h] - g(D[:, 0, :, i, j])[:, h], [lo, hi])
                d["Last less first"] = cell(L[-1][0][h] - L[0][0][h], 4) + ("*" if q[0] > 0 or q[1] < 0 else "")
            rows.append(d)
    R.table(pd.DataFrame(rows), "Responses at selected horizons", "* the interval of the difference leaves out zero." if D is not None else "")
    m = st.segmented_control("Regime of the surface", list(range(F.M)), default=0, format_func=lambda m: rn[m], key=o.k("ism"), required=True, persist_state=P_)
    lab = [f"{a} → {b}" for a in N for b in N]
    E = np.array([est[m, :, i, a] for a in range(F.k) for i in range(F.k)])
    E = E / np.maximum(np.abs(E).max(1, keepdims=True), 1e-300)
    K.relief(R, E, list(range(H + 1)), lab, f"All the responses, {rn[m].lower()}", "Relative to the largest", "Horizon", "Shock → series", "Each response is divided by its largest absolute value. ")


def tab_fevd(o, R, F, z, p):
    est, D = z["irf"]
    N, rn = z["N"], rnames(F)
    H = est.shape[1] - 1
    a = np.array([V.fevd(est[m]) for m in range(F.M)])
    i = st.selectbox("Series", list(range(F.k)), format_func=lambda i: N[i], key=o.k("fv"), persist_state=P_)
    seg = [(N[j] + " shock", CAT[j % len(CAT)], "", (lambda m, j=j: (np.arange(1, H + 2), a[m, :, i, j]))) for j in range(F.k)]
    R.fig(pl.shares({}, list(range(F.M)), seg, rn), f"Variance shares of {N[i]} in each regime", "Recursive shocks, the system stays in the regime.")
    hs = [h for h in (1, 2, 4, 8, 12, 24) if h <= H + 1]
    b = np.array([[V.fevd(d[m]) for m in range(F.M)] for d in D[:200]]) if D is not None and len(D) > 10 else None
    q = np.quantile(b, [.5 - z["level"] / 200, .5 + z["level"] / 200], axis=0) if b is not None else None
    R.table(pd.DataFrame([{"Series": N[r], "Regime": rn[m], "Horizon": h, **{N[j] + " shock": f"{100 * a[m, h - 1, r, j]:.1f}" + (f" [{100 * q[0][m, h - 1, r, j]:.1f}, {100 * q[1][m, h - 1, r, j]:.1f}]" if q is not None else "") for j in range(F.k)}} for r in range(F.k) for m in range(F.M) for h in hs]), "Shares, %", f"{z['level']}% intervals in brackets." if q is not None else "")


@st.cache_data(show_spinner="Simulating the paths with and without the shock.", max_entries=30)
def _girf(_F, sg, sizes, H, R, nh, own, seed=1):
    """Mean and spread over histories: {(regime, size): (nh, H + 1, k, shocks)} and the weights of the regimes."""
    F = _F
    r = F.r if F.kind == 0 else (F.g[:, 1] > .5).astype(int)
    rg = np.random.default_rng(seed)
    G, W = {}, {}
    for m in range(F.M):
        i = np.flatnonzero(r == m)
        if len(i) == 0:
            continue
        i = np.sort(rg.choice(i, nh, False)) if len(i) > nh else i
        for s in sizes:
            a = [F.girf(i, j, s, H, R, own, seed) for j in range(F.k)]
            G[m, s] = np.stack([b[0] for b in a], -1)
            W[m, s] = np.stack([b[1] for b in a], -1)                       # nh, (without, with), H + 1, regimes, shocks
    return G, W


@st.cache_data(show_spinner="Repeating the responses for every estimated sample.", max_entries=12)
def _gboot(_Fs, sg, size, H, own):
    out = []
    for f in _Fs:
        try:
            G, _ = _girf.__wrapped__(f, None, (size, -size), H, 30, 25, own)
        except np.linalg.LinAlgError:
            continue
        A = np.full((f.M, 2, H + 1, f.k, f.k), np.nan)
        for (m, s), g in G.items():
            A[m, int(s < 0)] = g.mean(0)
        out.append(A)
    return np.array(out)


def tab_girf(o, R, F, z, p):
    N, rn = z["N"], rnames(F)
    c = st.columns([1.8, 1.5, 1.2, 1.2])
    j = c[0].selectbox("Shock", list(range(F.k)), format_func=lambda j: N[j], key=o.k("gsh"), persist_state=P_)
    sz = c[1].slider("Size, standard deviations", .5, 4., 1., .5, key=o.k("gsz"), persist_state=P_)
    H = c[2].number_input("Periods", 2, 60, z["H"], key=o.k("gH"), persist_state=P_)
    cum = c[3].toggle("Accumulate", False, key=o.k("gcu"), persist_state=P_)
    al = z["level"]
    sizes = tuple(sorted({sz, -sz, 2 * sz}))
    G, W = _girf(F, (sig(F), z["own"]), sizes, int(H), 100, 60, z["own"])
    x = np.arange(H + 1)
    g = (lambda A: np.cumsum(A, 1)) if cum else (lambda A: A)
    has = [m for m in range(F.M) if (m, sz) in G]
    B = None
    if z.get("re"):
        if st.toggle(f"Bands from {len(z['re'])} estimated samples", False, key=o.k("gbt"), persist_state=P_, help="Off: the bands show how the response differs between the periods of a regime. On: they show how uncertain the mean response is, thresholds included."):
            B = _gboot(z["re"], (sig(F), len(z["re"]), sig(z["re"][0])), sz, int(H), z["own"])
            B = None if len(B) < 11 else B
    lo, hi = (.5 - al / 200, .5 + al / 200)
    it = []
    for i in range(F.k):
        L = []
        for m in range(F.M):
            if m not in has:
                L.append(None)
                continue
            a = g(G[m, sz][:, :, i, j])
            q = np.nanquantile(g(B[:, m, 0, :, i, j]), [lo, hi], axis=0) if B is not None else np.quantile(a, [.1, .9], axis=0)
            L.append((a.mean(0), *q))
        it.append((N[i], x, L))
    band = f"{al}% bands over the estimated samples." if B is not None else "Bands: 80% of the periods of the regime."
    R.fig(rgrid(it, rn), f"Responses to a rise of {N[j]}, by starting regime", f"Koop, Pesaran and Potter (1996): mean difference between simulated paths with and without the shock; the system may change regime on the way. {band}", data=frame(it, rn))
    m = st.segmented_control("Starting regime", has, default=has[0], format_func=lambda m: rn[m], key=o.k("gm"), required=True, persist_state=P_) if len(has) > 1 else has[0]
    it = [(N[i], x, [(g(G[m, sz][:, :, i, j]).mean(0), None, None), (-g(G[m, -sz][:, :, i, j]).mean(0), None, None), (g(G[m, 2 * sz][:, :, i, j]).mean(0) / 2, None, None)]) for i in range(F.k)]
    nn = ["A rise", "A fall, sign reversed", "Twice the rise, halved"]
    R.fig(rgrid(it, nn, cols=[CAT[0], CAT[1], CAT[3]]), f"Sign and size of the shock, {rn[m].lower()}", "In a system with one regime the three lines are the same.", data=frame(it, nn))
    hs = [h for h in (0, 1, 2, 4, 8, 12, 24) if h <= H]
    rows = []
    for i in range(F.k):
        for a in has:
            u, d_, t = (g(G[a, s][:, :, i, j]).mean(0) for s in (sz, -sz, 2 * sz))
            for h in hs:
                rows.append({"Response": N[i], "Starting regime": rn[a], "Horizon": h, "A rise": u[h], "A fall": d_[h], "Sum of both: asymmetry": u[h] + d_[h], "Twice the rise": t[h], "Less two rises: size effect": t[h] - 2 * u[h]})
    R.table(pd.DataFrame(rows), "Responses, sign and size", "Asymmetry and size effect are zero in a linear system.")
    i = st.selectbox("Response drawn for every starting period", list(range(F.k)), format_func=lambda i: N[i], key=o.k("gsf"), persist_state=P_)
    A = np.concatenate([g(G[a, sz][:, :, i, j]) for a in has])
    if len(A) > 4:
        A = A[np.argsort(A[:, :max(2, int(H) // 3)].sum(1))]
        R.fig(surface(A, x, np.arange(1, len(A) + 1), "Response", "Horizon", "Starting period, ordered", surf.shades(), zero=True), f"Response of {N[i]} from every starting period", "Ordered by the size of the response. A flat ridge from front to back would mean that the starting point does not matter. Drag to turn the surface.")
    if F.M > 1:
        its = []
        for a in has:
            w = W[a, sz].mean(0)[..., j]                                      # (without, with), H + 1, regimes
            for b in range(F.M if F.M > 2 else 1):
                e = b if F.M > 2 else 1
                its.append((f"From {rn[a].lower()}: {rn[e].lower()}", x, [(100 * w[0][:, e], None, None), (100 * w[1][:, e], None, None)]))
        R.fig(rgrid(its, ["Without the shock", "With the shock"], yt="Probability, %" if F.kind == 0 else "Mean weight, %", cols=["#8a7a5c", CAT[0]], nc=F.M if F.M > 2 else 2), "Does the shock move the system to another regime?", "Share of the simulated paths in the regime.")
    # generalised variance shares (Lanne and Nyberg 2016)
    T = {a: np.cumsum(G[a, sz] ** 2, 1) for a in has}
    s = {a: (v / np.maximum(v.sum(-1, keepdims=True), 1e-300)).mean(0) for a, v in T.items()}
    seg = [(N[b] + " shock", CAT[b % len(CAT)], "", (lambda q, b=b: (np.arange(1, H + 2), s[has[q[1]]][:, q[0], b]))) for b in range(F.k)]
    i = st.selectbox("Variance shares of", list(range(F.k)), format_func=lambda i: N[i], key=o.k("gfv"), persist_state=P_)
    q = [(i, a) for a in range(len(has))]
    R.fig(pl.shares({}, q, seg, {b: rn[has[b[1]]] for b in q}), f"Generalised variance shares of {N[i]}, by starting regime", "Lanne and Nyberg (2016), from the responses that may change regime.")
    R.table(pd.DataFrame([{"Series": N[r], "Starting regime": rn[a], "Horizon": h + 1, **{N[b] + " shock, %": 100 * s[a][h, r, b] for b in range(F.k)}} for r in range(F.k) for a in has for h in hs]), "Generalised variance shares")


# ================================================================ causality
def tab_cause(o, R, F, z, p):
    s, N, rn, k = F.sys, z["N"], rnames(F), F.k
    lag = lambda a: [s.d + s.vec + l * k + a for l in range(s.p)]
    rows, P = [], np.ones((F.M, k, k))
    for a in range(k):
        for b in range(k):
            if a == b:
                continue
            d, n = {"Link": f"{N[a]} → {N[b]}"}, None
            q0 = []
            for m in range(F.M):
                q = [{(F.at(m, v), b): 1.} for v in lag(a) if F.at(m, v) is not None]
                q0 += [r for r in q if r not in q0]
                w = F.wald(q, z["rob"])
                P[m, b, a] = w[2]
                d[rn[m]], d["p" + " " * m] = cell(w[0], 3) + star(w[2]), pval(w[2])
            if F.M > 1:
                w = F.wald(q0, z["rob"])
                d["In any regime"], d["p" + " " * F.M] = cell(w[0], 3) + star(w[2]), pval(w[2])
            rows.append(d)
    R.table(pd.DataFrame(rows), "Does one series help to forecast another?" + (" Short run" if s.vec else ""), STARS + " F tests that the lags of the first series are zero in the equation of the second, regime by regime. The threshold is taken as known.")
    f = pl.grid(1, F.M, rn)
    for m in range(F.M):
        Q = np.where(np.eye(k, dtype=bool), np.nan, P[m])
        f.add_trace(go.Heatmap(z=Q[::-1], x=[f"{n} causes" for n in N], y=N[::-1], zmin=0, zmax=.2, colorscale=[[0, CAT[0]], [.25, pl.rgba(CAT[0], .55)], [.5, pl.rgba(CAT[0], .2)], [1, "#f7f2e6"]], showscale=m == F.M - 1, text=[["" if np.isnan(v) else pval(v) for v in r] for r in Q[::-1]], texttemplate="%{text}", colorbar=dict(title="p-value", thickness=14)), row=1, col=m + 1)
    R.fig(pl.finish(f, 130 + 60 * k, False, False), "p-values of the links, by regime", "Dark: a link at 5%.")
    if F.kind == 0:
        rows = []
        for a in range(k):
            for b in range(a + 1, k):
                d = {"Pair": f"{N[a]} and {N[b]}"}
                for m in range(F.M):
                    e = F.E[F.r == m]
                    r = np.corrcoef(e[:, a], e[:, b])[0, 1]
                    n = len(e)
                    q = 2 * stats.norm.sf(abs(np.arctanh(np.clip(r, -.999999, .999999))) * np.sqrt(max(n - 3, 1)))
                    d[rn[m]] = cell(r, 3) + star(q)
                rows.append(d)
        R.table(pd.DataFrame(rows), "Links inside the same period", STARS + " Correlation of the errors of the two equations in each regime.")


# ================================================================ stability and forecasts
def tab_dynamics(o, R, F, z, p):
    N, rn = z["N"], rnames(F)
    f = go.Figure()
    a = np.linspace(0, 2 * np.pi, 200)
    f.add_scatter(x=np.cos(a), y=np.sin(a), mode="lines", line=dict(color="#8a7a5c", width=1.5), hoverinfo="skip", showlegend=False)
    rows = []
    L = 1.1
    for m in range(F.M):
        rt = F.roots(m)
        rt = rt[np.abs(rt) > 1e-8]
        L = max(L, 1.08 * np.abs(rt).max()) if len(rt) else L
        f.add_scatter(x=rt.real, y=rt.imag, mode="markers", marker=dict(size=11, color=col(m), line=dict(color="white", width=1.3)), name=rn[m], customdata=np.abs(rt), hovertemplate="modulus %{customdata:.3f}")
        for v in sorted(rt, key=lambda v: -abs(v)):
            if v.imag >= 0:
                rows.append({"Regime": rn[m], "Root": f"{v.real:.4f}" + (f" ± {v.imag:.4f}i" if v.imag > 1e-10 else ""), "Modulus": abs(v), "Cycle, periods": 2 * np.pi / abs(np.angle(v)) if v.imag > 1e-9 else np.nan, "Half-life, periods": np.log(.5) / np.log(abs(v)) if abs(v) < 1 - 1e-9 else np.nan})
    f.update_xaxes(range=[-L, L], title_text="Real part", constrain="domain")
    f.update_yaxes(range=[-L, L], title_text="Imaginary part", scaleanchor="x", scaleratio=1)
    with st.columns([1.5, 1])[0]:
        R.fig(pl.finish(f, 460, True, False), "Roots of each regime")
    R.table(pd.DataFrame(rows), "Roots of each regime", "A root outside the circle inside one regime does not make the whole system explode: it only pushes the system towards another regime. The paths below give the answer for the whole." + (" The unit roots of the levels are part of an error-correction system." if F.sys.vec else ""))
    Y = F.Z[F.sys.s0:]
    H = 120
    Q = np.quantile(np.arange(len(Y)), [.02, .25, .5, .75, .98]).astype(int)
    idx = [np.argsort(F.sys.q)[i] for i in Q]
    T = [F.settle(Y[i], H) for i in idx]
    ok = [np.isfinite(t[0]).all() for t in T]
    lab = [f"from {p.tlab(z['tm'][i])}" for i in idx]
    it = [(N[j], np.arange(H + 1), [(np.r_[Y[i, j], t[0][:, j]], None, None) if a else None for i, t, a in zip(idx, T, ok)]) for j in range(F.k)]
    R.fig(rgrid(it, lab, yt="Value", cols=CAT), "Where the system goes without shocks", "Started from five observed points, from a low to a high value of the switching variable, fixed terms at their last values. Paths that end at different levels show several resting points; paths that keep turning show a cycle.", data=frame(it, lab))
    if not all(ok):
        R.note("Some of these paths grow without limit.", "warning")
    R.table(pd.DataFrame([{"Start": lab[a], **{N[j]: t[0][-1, j] for j in range(F.k)}, "Regime at the end": rn[int(t[1][-1].argmax())], "Settled": "yes" if np.abs(t[0][-1] - t[0][-13]).max() < 1e-3 * (1 + np.abs(t[0][-1]).max()) else "no"} for a, t in enumerate(T) if ok[a]]), f"Values after {H} periods")
    if F.k > 1:
        c = st.columns(2)
        a = c[0].selectbox("Horizontal axis", N, 0, key=o.k("ph1"), persist_state=P_)
        b = c[1].selectbox("Vertical axis", N, 1, key=o.k("ph2"), persist_state=P_)
        a, b = N.index(a), N.index(b)
        f = go.Figure()
        r = F.r if F.kind == 0 else (F.g[:, 1] > .5).astype(int)
        for m in range(F.M):
            f.add_scatter(x=Y[r == m, a], y=Y[r == m, b], mode="markers", marker=dict(size=6, color=col(m), opacity=.45), name=rn[m], hovertemplate="%{x:.4g}, %{y:.4g}")
        for q, (i, t, g) in enumerate(zip(idx, T, ok)):
            if g:
                f.add_scatter(x=np.r_[Y[i, a], t[0][:, a]], y=np.r_[Y[i, b], t[0][:, b]], mode="lines", line=dict(color=CAT[q % len(CAT)], width=2.4), name=lab[q], hoverinfo="skip")
        f.update_xaxes(title_text=N[a])
        f.update_yaxes(title_text=N[b])
        R.fig(pl.finish(f, 460, True, False), "Paths without shocks and the data")


@st.cache_data(show_spinner="Simulating the forecasts.", max_entries=20)
def _fan(_F, sg, H, n, own, D, ex):
    return _F.forecast(H, n, own, D, ex)


def tab_forecast(o, R, F, z, p):
    N, rn, s = z["N"], rnames(F), F.sys
    c = st.columns([1, 1.6, 2.2])
    H = int(c[0].number_input("Periods ahead", 1, 60, min(12, z["H"]), key=o.k("fh"), persist_state=P_))
    i = c[1].selectbox("Series to draw", list(range(F.k)), format_func=lambda i: N[i], key=o.k("fs"), persist_state=P_)
    ex = None
    if s.exq is not None:
        v = c[2].text_input("Path of the switching variable", "", key=o.k("fq"), persist_state=P_, help="Values for the periods ahead, separated by spaces; the last one is repeated. Empty: its last value.")
        try:
            w = [float(a) for a in v.replace(",", " ").split()][:H]
            ex = np.r_[w, np.full(H - len(w), w[-1])] if w else None
        except ValueError:
            st.error("Type numbers separated by spaces.")
    D = z["future"](H)
    Y, W = _fan(F, (sig(F), z["own"], F.Z.shape, float(F.Z[-1].sum())), H, 4000, z["own"], D, ex)
    ok = np.isfinite(Y).all((1, 2))
    Y, W = Y[ok], W[ok]
    if len(Y) < 100:
        st.info("The simulated paths of this system grow without limit. No forecast can be shown.")
        return
    q = np.quantile(Y, [.025, .1, .25, .5, .75, .9, .975], axis=0)
    fut = np.arange(z["t"][-1] + 1, z["t"][-1] + 1 + H)
    k0 = min(len(F.Z), max(40, 3 * H))
    lab = [p.tlab(a) for a in fut]
    R.fig(pl.fan(p.time(z["t"][-k0:]), F.Z[-k0:, i], p.time(fut), [(q[0][:, i], q[6][:, i], "95%"), (q[1][:, i], q[5][:, i], "80%"), (q[2][:, i], q[4][:, i], "50%")], q[3][:, i], ytitle=N[i]), f"Forecast of {N[i]}", "4,000 simulated paths of the estimated system. Dummies and other regressors keep their last value.")
    R.table(pd.DataFrame({"Period": lab, **{n: [f"{cell(q[3][h, j], 4)} [{cell(q[0][h, j], 4)}, {cell(q[6][h, j], 4)}]" for h in range(H)] for j, n in enumerate(N)}}), "Forecasts: median and 95% interval", numbers=pd.DataFrame({"Period": lab, **{f"{n}{a}": b[:, j] for j, n in enumerate(N) for a, b in ((", mean", Y.mean(0)), (", median", q[3]), (", 2.5%", q[0]), (", 97.5%", q[6]))}}))
    if F.M > 1:
        w = 100 * W.mean(0)
        f = go.Figure([go.Bar(x=lab, y=w[:, m], name=rn[m], marker_color=col(m), hovertemplate="%{y:.1f}%") for m in range(F.M)])
        f.update_layout(barmode="stack")
        f.update_yaxes(title_text="Probability, %" if F.kind == 0 else "Mean weight, %", range=[0, 100.01])
        R.fig(pl.finish(f, 320, True), "Regime of the periods ahead", data=pd.DataFrame({"Period": lab, **{rn[m]: w[:, m] for m in range(F.M)}}))
    if H > 1:
        g = np.linspace(*np.quantile(Y[:, :, i], [.003, .997]), 80)
        Z = np.array([stats.gaussian_kde(Y[:1500, h, i])(g) if Y[:, h, i].std() > 0 else np.zeros(80) for h in range(H)])
        R.fig(surface(Z, g, np.arange(1, H + 1), "Density", N[i], "Periods ahead", surf.shades()), f"Density of the forecasts of {N[i]}", "Two hills mean that the system may end in either regime. Drag to turn the surface.")
    st.markdown("**Accuracy at the end of the sample**")
    n = st.slider("Periods left out at the end", 4, max(5, min(F.n // 4, 60)), max(4, min(12, F.n // 6)), key=o.k("oos"), persist_state=P_)
    try:
        y, a, b = S.outsample(s, F, n, z["make"])
    except (ModelError, np.linalg.LinAlgError):
        st.info("Without these periods the system cannot be estimated. Choose fewer periods.")
        return
    rows = []
    for j in range(F.k):
        e, u = y[:, j] - a[:, j], y[:, j] - b[:, j]
        w = u ** 2 - e ** 2
        t = w.mean() / (w.std(ddof=1) / np.sqrt(n)) if w.std() > 0 else np.nan
        rows.append({"Equation": N[j], "Root mean squared error, regimes": np.sqrt((e ** 2).mean()), "One regime": np.sqrt((u ** 2).mean()), "Ratio": np.sqrt((e ** 2).mean() / (u ** 2).mean()), "Mean absolute error, regimes": np.abs(e).mean(), "One regime ": np.abs(u).mean(), "Diebold-Mariano": t, "p-value": 2 * stats.t.sf(abs(t), n - 1)})
    R.table(pd.DataFrame(rows), "One step ahead, coefficients of the earlier part", "Ratio below one: the regimes help. Positive Diebold-Mariano values favour the regimes.")
    x = p.time(z["tm"])
    k = max(0, F.n - 4 * n)
    f = pl.lines(x[k:], [F.Y[k:, i]], [N[i]], ("Δ" if s.vec else "") + N[i], colors=[pl.INK])
    f.add_scatter(x=x[F.n - n:], y=a[:, i], mode="lines+markers", line=dict(color=pl.main()[0], width=2.4), name="With regimes", hovertemplate="%{y:.4g}")
    f.add_scatter(x=x[F.n - n:], y=b[:, i], mode="lines+markers", line=dict(color=pl.main()[2], width=2, dash="dash"), name="One regime", hovertemplate="%{y:.4g}")
    R.fig(pl.finish(f, 360, True), f"One-step forecasts of {('Δ' if s.vec else '') + N[i]}")


def tab_hd(o, R, F, z, p):
    C, b, U = F.history(z["own"])
    K.tab_hd(o, R, dict(hd=(C, b, U), hn=[n + " shock" for n in z["N"]], how="chol"), p, z["tm"], z["N"])
    st.caption("The regimes are kept as they were: the decomposition says what each shock did, given the regimes that took place.")


# ================================================================ residuals
class _M:
    pass


@st.cache_data(show_spinner="Making the samples and testing each one.", max_entries=12)
def _bs(_F, sg, B, q):
    return S.bootsys(_F, B, q)


def tab_resid(o, R, F, z, p):
    N, rn, k = z["N"], rnames(F), F.k
    m = _M()
    m.E, m.X, m.p, m.k, m.n, m.S, m.Sml = F.E, F.X, max(F.p, 1), k, F.n, F.S, F.Sml
    K.tab_system(R, m, p, z["tm"], N, p.per, k * k * F.p + k * F.sys.vec, F.X, deep=False)
    c = st.columns([2.4, 1, 1, 2])
    if c[0].toggle("Bootstrap the tests of the system", False, key=o.k("rb"), persist_state=P_, help="Samples that hold the regimes and the regressors. Wild for serial correlation, resampled for ARCH, normal for normality."):
        B = c[1].number_input("Replications", 99, 1999, 299, 100, key=o.k("rB"), persist_state=P_)
        q = c[2].number_input("Lags", 1, 12, 4, key=o.k("rq"), persist_state=P_)
        Q = _bs(F, sig(F), int(B), int(q))
        testtab(R, [(a, b, c_, "") for a, b, c_, _ in Q], "Tests of the system with bootstrap p-values", STARS)
        R.fig(draws_fig([(a.split(":")[0], d, b, float(np.quantile(d, .95))) for a, b, _, d in Q]), "Bootstrap distributions, system")
    if F.kind == 0 and F.M > 1:
        rows = []
        for j in range(k):
            for a in range(F.M):
                e = F.E[F.r == a, j]
                b = stats.jarque_bera(e)
                rows.append({"Equation": N[j], "Regime": rn[a], "Mean": e.mean(), "Standard deviation": e.std(ddof=1), "Skewness": stats.skew(e), "Kurtosis": stats.kurtosis(e, fisher=False), "Jarque-Bera": cell(b[0], 3) + star(b[1]), "p-value": pval(b[1])})
        R.table(pd.DataFrame(rows), "Residuals inside each regime")
        f = go.Figure()
        for a in range(F.M):
            f.add_box(x=np.repeat(N, (F.r == a).sum()), y=(F.E[F.r == a] / F.E.std(0)).T.ravel(), name=rn[a], marker_color=col(a), boxmean=True)
        f.update_layout(boxmode="group")
        f.update_yaxes(title_text="Standard deviations")
        R.fig(pl.finish(f, 360, True, False), "Standardised residuals by regime")
    w = np.cumsum(F.E / F.E.std(0), 0) / np.sqrt(F.n)
    f = pl.lines(p.time(z["tm"]), [w[:, j] for j in range(k)], N, "Cumulated residuals")
    for b in (1.36, -1.36):
        f.add_hline(y=b, line=dict(color="#8a7a5c", width=1.4, dash="dash"))
    R.fig(f, "Cumulated residuals of each equation (OLS CUSUM)", "Dashed: 5% limits.")
    if F.kind == 0 and F.n > F.X.shape[1] + 15:
        nm = [("" if a < 0 else rn[a].split(" regime")[0] + ": ") + z["names"][v] for a, v in F.tags]
        sysdiag.equation(R, F.Y, F.X, nm, N, p, z["tm"])


def tab_eval(o, R, F, z, p):
    """Tests of what the model leaves out."""
    q = st.number_input("Lags of the serial correlation", 1, 12, 4, key=o.k("evq"), persist_state=P_)
    L = S.evaluate(F, int(q))
    s, d, n = lintab(R, L, "Teräsvirta and Yang (2014): Lagrange multiplier tests built on the gradient of the estimated system. Read the F form; the others reject too often in short samples." if F.kind else "Lagrange multiplier tests, the thresholds taken as known.")
    R.table(s, "What does the model leave out?", n, numbers=d)
    E = pd.DataFrame([{"Test": a, **{z["N"][j]: cell(e[0], 3) + star(e[3]) for j, e in enumerate(b["eq"])}} for a, b in L])
    R.table(E, "The same tests, equation by equation", STARS + " F tests.")
    R.fig(pl.heat(np.array([[-np.log10(max(e[3], 1e-6)) if np.isfinite(e[3]) else 0 for e in b["eq"]] for _, b in L]), z["N"], [a for a, _ in L], "−log10 p", 0, 4, fmt=".1f"), "Where the problems are", "Above 1.3: rejection at 5%.")


# ================================================================ common run
def finish(F, x, z, cb=lambda a: None):
    """Bands and re-estimated samples that every page needs."""
    B = x["B"] if x["bk"] != "no" else 0
    z["irf"] = S.irf(F, x["H"], B, x["bk"] == "wild", z["own"])
    cb(.8)
    z["re"] = S.refits(F, x["Br"], x["bk"] != "iid", z.get("restrict"), cb=lambda a: cb(.8 + .18 * a)) if x["Br"] else []
    return z


def inference(o, p, tests=True, own=True, off=False):
    """Widgets of the tests and of the bands."""
    c = st.columns([1.2, 1.4, 1, 1.2, 1.3, 1.8])
    o.int(c[0], "H", "Periods of the responses", 24 if p.per == 12 else 12 if p.per == 4 else 10, 2, 120)
    o.sel(c[1], "bk", "Bands from", {"wild": "Wild bootstrap", "iid": "Resampled errors", "no": "No bands"})
    o.int(c[2], "B", "Samples", 300, 50, 5000, step=50, help="For the bands of the responses inside a regime.")
    o.band(c[3], 90)
    o.int(c[4], "Br", "Samples estimated again", 60, 0, 1000, step=20, help="Each sample is rebuilt from the system and estimated again, thresholds included: intervals of the thresholds, and bands of the responses that may change regime. Zero: skip it.")
    if own:
        o.tog(c[5], "own", "Shocks have the size of their regime", False, help="On: the covariance of the errors of each regime. Off: one covariance for all.")
    c = st.columns([1.8, 1, 1.5, 1.9, 1.8])
    o.tog(c[4], "rob", "Robust standard errors", True)
    if tests:
        t = o.tog(c[0], "tst", "Test the number of regimes", True, help="Samples made under the null hypothesis, thresholds searched in each.")
        o.int(c[1], "Bt", "Samples ", 199, 49, 4999, step=50, off=not t)
        o.sel(c[2], "simk", "Errors", SIM, off=not t, help="Wild keeps a variance that changes through time.")
        o.sel(c[3], "des", "Samples keep", {"re": "Nothing: the series are rebuilt", "fx": "The regressors (Hansen 1996)"}, off=not t)
