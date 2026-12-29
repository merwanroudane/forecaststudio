"""Types of forecast, third part: hierarchies, frequencies, scenarios, conditions, judgment, backcasts."""
import numpy as np
import pandas as pd
import streamlit as st
from scipy import stats
from engine import fc, fceval as fe, kinds as kd, recon as rc, score as sc
from engine.base import ModelError
from engine.fc import METHODS, TAUS, Data, Fc
from ui import cp, fp, plots as pl
from ui.colors import CAT
from ui.report import cell
from .frame import Box, before, data_opts, forecast
from .page import EX, T, page
from .types_ import ALL, LV, crit, picks


def ffun(k):
    """(series, horizon, season) -> mean and fitted values, with a quick method that never fails."""
    memo = {}

    def f(z, h, s):
        key = (np.asarray(z).tobytes(), h, s)
        if key not in memo:
            memo[key] = g(z, h, s)
        return memo[key]

    def g(z, h, s):
        for q in (k, "ses", "naive"):
            try:
                m = METHODS[q]
                if len(z) < max(m.minn, 3 * s if s > 1 else 0):
                    s = 1 if len(z) < 2 * s + 2 else s
                r = kd.do(q, z, h, s)
                if np.isfinite(r.mean).all():
                    return r.mean, r.fit
            except (ModelError, np.linalg.LinAlgError, ValueError, IndexError):
                continue
        return np.repeat(z[-1], h), None
    return f


# ==================================================================== hierarchy
def _o1(o, x):
    c = st.columns([3, 1, 1, 1])
    vs = list(x.vars)
    dv = vs if getattr(x, "example", None) == "regions" else vs[:min(len(vs), 6)]
    a = {"V": o.multi(c[0], "V", "Series of the hierarchy, totals and parts", vs, dv)}
    a["H"] = o.int(c[1], "H", "Periods ahead", 12 if x.per == 12 else 8, 1, 120)
    a["s"] = o.int(c[2], "s", "Season length", max(1, x.per), 1, 366)
    a["m"] = o.sel(c[3], "m", "Forecast of each series", picks(a["s"], "theta"))
    if len(a["V"]) < 2:
        st.warning("Choose at least two series.")
        st.stop()
    D = x.df[a["V"]].dropna().to_numpy(float)
    ch = rc.structure(D, a["V"]) if len(D) > 10 else {}
    txt = "\n".join(f"{a['V'][i]} = " + " + ".join(a["V"][j] for j in sorted(q)) for i, q in ch.items())
    a["str"] = st.text_area("Which series is the sum of which?", txt, key=o.k("str_" + str(abs(hash(tuple(a["V"]))) % 10 ** 6)), help="Found from the data when the sums hold. Write one line for each total: Total = North + South. A total that is not in the file is computed.", height=120)
    o._r("str", "Structure", a["str"])
    c = st.columns(4)
    a["fin"] = o.sel(c[0], "fin", "Final reconciliation", {"auto": "The one that did best"} | rc.RC, index=0)
    a["k"] = o.int(c[1], "k", "Past forecast dates", 12, 4, 100)
    a["ct"] = o.sel(c[2], "ct", "Frequencies as well (cross-temporal)", {"no": "No", "yes": "Yes: months, quarters, years agree too"}, off=a["s"] < 2)
    a["neg"] = o.tog(c[3], "neg", "No negative forecasts", bool((D >= 0).all()) if len(D) else False)
    a["level"] = o._r("level", "Interval level, %", st.select_slider("Interval level, %", LV, 90, key=o.k("lv")))
    a["step"] = 1
    return a


def _parse(t, D):
    D = D.copy()
    L = [l for l in t.replace(";", "\n").split("\n") if l.strip()]
    if not L:
        raise ModelError("No sums were found. Write at least one line such as: Total = North + South.")
    ch = {}
    for l in L:
        if "=" not in l:
            raise ModelError(f"This line has no equals sign: {l}")
        p, q = l.split("=", 1)
        p, q = p.strip(), [w.strip() for w in q.split("+")]
        ch[p] = q
    for _ in range(5):
        for p, q in ch.items():
            if p not in D and all(w in D for w in q):
                D[p] = D[q].sum(axis=1)
    miss = {w for p, q in ch.items() for w in [p] + q if w not in D}
    if miss:
        raise ModelError("These names are not series of the file: " + ", ".join(sorted(miss)) + ".")
    N = list(dict.fromkeys(w for p, q in ch.items() for w in [p] + q))
    return D[N], {N.index(p): [N.index(w) for w in q] for p, q in ch.items()}, N


def _c1(out, x, a, cb):
    X = x.df.set_index("_t")[a["V"]].dropna()
    D, ch, N = _parse(a["str"], X)
    Y = D.to_numpy(float)
    t = D.index.to_numpy()
    n, m = Y.shape
    H, s = a["H"], a["s"]
    S, bot = rc.summing(ch, m)
    gap = np.abs(Y - Y[:, bot] @ S.T)
    rel = gap.max(0) / np.maximum(np.abs(Y).mean(0), 1e-12)
    if rel.max() > .02:
        out.bad("The sums do not hold in the data: " + ", ".join(f"{N[i]} (up to {100 * rel[i]:.1f}%)" for i in np.flatnonzero(rel > .02)) + ". Totals were replaced by the sums of their parts.")
    Y = Y[:, bot] @ S.T
    kids = {j for q in ch.values() for j in q}
    tops = [i for i in ch if i not in kids]
    if len(tops) != 1:
        raise ModelError("There must be one grand total from which all other series descend. Found: " + (", ".join(N[i] for i in tops) or "none") + ".")
    top = tops[0]
    lev = {top: 0}
    st_ = [top]
    while st_:
        i = st_.pop(0)
        for j in ch.get(i, []):
            lev[j] = lev[i] + 1
            st_.append(j)
    order = sorted(range(m), key=lambda i: (lev[i], i))
    L = sorted(set(lev.values()))
    mids = [j for j in ch[top]]
    f_ = ffun(a["m"])

    def one(Z):
        F, E = np.empty((H, m)), np.empty_like(Z)
        for i in range(m):
            if a["ct"] == "yes" and s > 1 and len(Z) >= 3 * s:
                _, r, _ = rc.thief(Z[:, i], H, s, f_)
                F[:, i], fit = r[1][:H], f_(Z[:, i], 1, s)[1]
            else:
                F[:, i], fit = f_(Z[:, i], H, s)
            E[:, i] = Z[:, i] - fit if fit is not None else np.r_[0, np.diff(Z[:, i])]
        return F, E[np.isfinite(E).all(1)]
    dates = fc.origins(n, H, a["k"], 1, max(3 * s, 20), True)
    BF, BE = [], []
    for j, e in enumerate(dates):
        F, E = one(Y[:e])
        BF.append(F), BE.append(E)
        cb(.8 * (j + 1) / len(dates))
    A = np.array([Y[e:e + H] for e in dates])
    F0, E0 = one(Y)
    ways = [w for w in rc.RC if not (w == "mints" and len(E0) < m + 5) and not (w == "mo" and len(L) < 3) and not (w == "erm" and len(dates) < 6)]
    R, now = {}, {}
    BF = np.array(BF)
    pos = lambda Z: Z if not a["neg"] else np.maximum(Z[..., bot], 0) @ S.T
    for w in ways:
        o = []
        for j, e in enumerate(dates):
            G0 = None
            if w == "erm":
                ok = [(q, h) for q in range(j) for h in range(H) if dates[q] + h + 1 <= e]
                G0 = rc.erm(np.array([BF[q][h] for q, h in ok]), np.array([Y[dates[q] + h] for q, h in ok]), S) if len(ok) >= 8 else rc.gmat("bu", S, None)
            o.append(rc.reconcile(w, BF[j], S, BE[j], Y[:e], ch, bot, top, G0, mids))
        R[w] = pos(np.array(o)) if w != "base" else np.array(o)
        G0 = None
        if w == "erm":
            ok = [(q, h) for q in range(len(dates)) for h in range(H)]
            G0 = rc.erm(np.array([BF[q][h] for q, h in ok]), np.array([A[q][h] for q, h in ok]), S)
        now[w] = rc.reconcile(w, F0, S, E0, Y, ch, bot, top, G0, mids)
        now[w] = pos(now[w]) if w != "base" else now[w]
    cb(.9)
    k0 = s if s > 1 and n > 3 * s else 1
    sc_ = np.sqrt(np.mean((Y[k0:dates[0]] - Y[:dates[0] - k0]) ** 2, 0)) if dates[0] > k0 + 4 else Y.std(0)
    z = {w: np.sqrt(np.mean((A - R[w]) ** 2, (0, 1))) / sc_ for w in ways}
    al = {w: float(np.mean([z[w][[i for i in range(m) if lev[i] == l]].mean() for l in L])) for w in ways}
    coh = [w for w in ways if w != "base"]
    fin = min(coh, key=al.get) if a["fin"] == "auto" or a["fin"] not in ways else a["fin"]
    P = now[fin]
    Er = (A - R[fin]).reshape(len(dates), H, m)
    lo, hi = np.empty((H, m)), np.empty((H, m))
    for i in range(m):
        q = fc.conformal(P[:, i], Er[:, :, i])
        lo[:, i], hi[:, i] = fc.interval(np.maximum.accumulate(q, 1), a["level"])
    xt = x.time(t)
    kf = t[-1] + np.arange(1, H + 1)
    xf, xl = x.time(kf), [x.tlab(v) for v in kf]
    out.head()
    out.cards({"Series": m, "Levels": len(L), "Lowest level": len(bot), "Reconciliation": rc.RC[fin], "Error (RMSSE), base forecasts": al["base"], "Error, reconciled": al[fin], "Largest incoherence of the base": f"{100 * np.max(np.abs(F0 - F0[:, bot] @ S.T) / np.maximum(np.abs(F0), 1e-9)):.2f}%"})
    (out.good if al[fin] <= al["base"] else out.bad)(f"{rc.RC[fin]}: the forecasts now add up at every level" + (f", and the mean error falls by {100 * (1 - al[fin] / al['base']):.1f}%." if al[fin] <= al["base"] else f"; the mean error is {100 * (al[fin] / al['base'] - 1):.1f}% larger than that of the separate forecasts."))
    out.tab("Coherent forecasts")
    T_ = pd.DataFrame(P[:, order], columns=[N[i] for i in order])
    T_.insert(0, "Period", xl)
    out.table(T_, "Forecasts that add up", digits=2)
    tail = min(n, max(4 * H, 3 * s))
    for i in order[:12]:
        q = np.full((H, 1), 0.)
        out.fig(lambda i=i: cp.groups(np.concatenate([np.asarray(xt[-tail:]), np.asarray(xf)]), {"Data": np.r_[Y[-tail:, i], np.full(H, np.nan)], "Base forecast": np.r_[np.full(tail - 1, np.nan), Y[-1, i], F0[:, i]], "Reconciled": np.r_[np.full(tail - 1, np.nan), Y[-1, i], P[:, i]]}, N[i], "", shade=None, markers=False, colors={"Data": "#3b2f1e", "Base forecast": CAT[1], "Reconciled": CAT[0]}, dash={"Base forecast": "dash"}, bands={"Reconciled": (np.r_[np.full(tail - 1, np.nan), Y[-1, i], lo[:, i]], np.r_[np.full(tail - 1, np.nan), Y[-1, i], hi[:, i]])}), f"{N[i]}, level {lev[i]}", f"Band: {a['level']}%, from past errors of the reconciled forecasts.")
    if m > 12:
        out.note(f"Figures are shown for the first 12 of {m} series; the table has all of them.", "info")
    d = pd.DataFrame([{"Series": N[i], "Level": lev[i], "Sum over the horizon": P[:, i].sum(), "Base forecasts": F0[:, i].sum(), "Change by reconciliation, %": 100 * (P[:, i].sum() / F0[:, i].sum() - 1) if F0[:, i].sum() else np.nan, "Share of the total, %": 100 * P[:, i].sum() / P[:, top].sum(), "Share in the last season, %": 100 * Y[-max(s, 1):, i].sum() / Y[-max(s, 1):, top].sum()} for i in order])
    out.table(d, "What the reconciliation changed", digits=2)
    out.fig(lambda: fp.stack(xf, P[:, bot], [N[i] for i in bot], N[top]) if (P[:, bot] >= 0).all() else cp.groups(xf, {N[i]: P[:, i] for i in bot}, "", "", shade=None), "The lowest level adds up to the total")
    out.tab("Which reconciliation?")
    rows = [{"Reconciliation": rc.RC[w]} | {f"Level {l}": z[w][[i for i in range(m) if lev[i] == l]].mean() for l in L} | {"Mean of the levels": al[w], "Gain over the base, %": 100 * (1 - al[w] / al["base"])} for w in sorted(ways, key=al.get)]
    out.table(pd.DataFrame(rows), "RMSSE by level, past dates", "Error relative to that of the naive forecast inside the sample. The covariances use only errors known at each date.", digits=3)
    out.fig(lambda: pl.heat(np.array([z[w][order] for w in ways]), [N[i] for i in order], [rc.RC[w] for w in ways], "RMSSE", height=150 + 26 * len(ways)), "RMSSE by series")
    tt = []
    u = {w: np.mean((A - R[w]) ** 2 / sc_ ** 2, (1, 2)) for w in ways}
    for w in coh:
        s_, p = sc.dm(u[w], u["base"], H)
        if np.isfinite(s_):
            tt.append(T(f"{rc.RC[w]}, against the base", "Equal accuracy", s_, "t", p, "Better" if s_ < 0 else "Worse", "No clear difference"))
    out.tests(tt, "Diebold and Mariano tests over all series")
    if len(dates) >= 8:
        LL = np.column_stack([u[w] for w in ways])
        p = np.asarray(fe.mcs(LL, 999, max(2, H + 1)))
        i = np.argsort(-p)
        out.table(pd.DataFrame({"Reconciliation": [rc.RC[ways[j]] for j in i], "Mean loss": LL.mean(0)[i], "p-value": p[i], "In the 90% set": ["yes" if p[j] >= .1 else "no" for j in i]}), "Model confidence set")
    if H > 1:
        q = sorted(coh, key=al.get)[:4]
        out.fig(lambda: cp.groups(np.arange(1, H + 1), {rc.RC[w]: np.sqrt(np.mean((A - R[w]) ** 2 / sc_ ** 2, (0, 2))) for w in q + ["base"]}, "RMSSE", "Horizon", shade=None), "Errors by horizon")
    out.tab("Structure and errors")
    out.table(pd.DataFrame([{"Total": N[i], "Parts": " + ".join(N[j] for j in q), "Level": lev[i]} for i, q in sorted(ch.items(), key=lambda q: lev[q[0]])]), "The hierarchy")
    out.fig(lambda: _tree(ch, top, N, Y[-max(s, 1):].mean(0)), "The hierarchy", "Area: mean of the last season.")
    V, lam = rc.shrink(E0)
    C = V / np.sqrt(np.outer(np.diag(V), np.diag(V)))
    out.fig(lambda: pl.heat(C[np.ix_(order, order)], [N[i] for i in order], [N[i] for i in order], "Correlation", -1, 1, height=160 + 30 * m), f"Correlation of the one-step errors, shrunk (λ = {lam:.2f})", "MinT uses it: series with small errors correct those with large ones.")
    if fin not in ("tdp", "tdh", "tdf", "mo", "avg", "erm", "base"):
        G = rc.gmat(fin, S, E0)
        out.fig(lambda: pl.heat(G[:, order], [N[i] for i in order], [N[i] for i in bot], "Weight", mid=0, height=140 + 34 * len(bot)), "How the forecasts of all series enter each series of the lowest level: " + rc.RC[fin])


def _tree(ch, top, N, v):
    import plotly.graph_objects as go
    L, P, V = [], [], []

    def go_(i, p):
        L.append(N[i]), P.append(p), V.append(max(float(v[i]), 0))
        for j in ch.get(i, []):
            go_(j, N[i])
    go_(top, "")
    f = go.Figure(go.Treemap(labels=L, parents=P, values=V, marker=dict(colors=[CAT[i % 8] for i in range(len(L))]), textinfo="label+value"))
    return pl.finish(f, 420, False, False)


page("hier", "Hierarchies: forecasts that add up", "account_tree", "Bottom-up, top-down, middle-out, OLS, WLS, MinT, learned; also across frequencies", "Totals and their parts are forecast separately, then made coherent. Every reconciliation is tested on past dates, level by level.", "Hyndman et al. (2011); Wickramasuriya, Athanasopoulos and Hyndman (2019); Ben Taieb and Koo (2019); Di Fonzo and Girolimetto (2023); Schäfer and Strimmer (2005)", "R: hts, fabletools, FoReco; Python: hierarchicalforecast", "regions", _o1, _c1, "Forecast and reconcile", also=ALL)


# ==================================================================== frequencies
TW = {"direct": "The series alone", "bu": "Structure only, bottom-up", "ols": "THieF, OLS", "wlss": "THieF, by length", "wlsv": "THieF, by error variance", "mapa": "MAPA, mean", "mapam": "MAPA, median", "adida": "ADIDA"}


def _o2(o, x):
    a = data_opts(o, x, "sales", 0, False, None, "sales")
    c = st.columns(4)
    a["m"] = o.sel(c[0], "m", "Method at each frequency", picks(a["s"], "theta"))
    d = [k for k in rc.ladder(a["s"])] if a["s"] > 1 else [12, 6, 4, 3, 2, 1]
    a["cyc"] = o.int(c[1], "cyc", "Longest aggregation, periods", a["s"] if a["s"] > 1 else 12, 2, 366, help="12 for months: months, two months, quarters, four months, half-years, years.")
    a["k"] = o.int(c[2], "k", "Past forecast dates", 16, 4, 200)
    a["ad"] = o.int(c[3], "ad", "Periods added up in ADIDA", min(a["cyc"], max(a["H"], 2)), 2, 366)
    a["level"], a["thr"], a["step"], a["seed"] = 95, None, 1, 1
    return a


def _c2(out, x, a, cb):
    b = Box(x, a)
    y, H, m, s, n = b.y, b.H, a["cyc"], b.s, len(b.y)
    if n < 4 * m:
        raise ModelError(f"Four full cycles of {m} periods are needed.")
    f = ffun(a["m"])
    g = lambda z, h, q: f(z, h, q if s > 1 else 1)

    def allw(y):
        o = {"direct": f(y, H, s)[0]}
        for w in ("bu", "ols", "wlss", "wlsv"):
            o[w] = rc.thief(y, H, m, g, w)[1][1][:H]
        del o["bu"]
        o["mapa"], o["mapam"] = rc.mapa(y, H, m, g)[0], rc.mapa(y, H, m, g, "median")[0]
        o["adida"] = rc.adida(y, H, a["ad"], g)
        return o
    E = fc.origins(n, H, a["k"], 1, max(3 * m, 20))
    A = np.array([np.r_[y[e:e + H], np.full(max(0, e + H - n), np.nan)] for e in E])
    R = {}
    for j, e in enumerate(E):
        for w, v in allw(y[:e]).items():
            R.setdefault(w, []).append(v)
        cb(.85 * (j + 1) / len(E))
    D = {TW[w]: np.array(v) for w, v in R.items()}
    D["Mean of the series alone and THieF"] = (D[TW["direct"]] + D[TW["wlss"]]) / 2
    now = {TW[w]: v for w, v in allw(y).items()}
    now["Mean of the series alone and THieF"] = (now[TW["direct"]] + now[TW["wlss"]]) / 2
    rm = {k: float(np.sqrt(np.nanmean((A - v) ** 2))) for k, v in D.items()}
    fin = min(rm, key=rm.get)
    tr = fc.Track(E, D[fin], A, None, y[E - 1])
    out.head()
    out.cards({"Frequencies": len(rc.ladder(m)), "Best": fin, "Its RMSE": rm[fin], "RMSE of the series alone": rm[TW["direct"]]})
    forecast(out, b, Fc(now[fin], label=kd.QUICK[a["m"]] + " at each frequency"), np.maximum.accumulate(fc.conformal(now[fin], tr.E), 1), "The intervals come from the errors of the test period (conformal prediction).", fin, a, tr)
    out.tab("Comparison")
    crit(out, b, E, A, D, a, ref=None)
    out.fig(lambda: fp.options(b.tm, b.y, b.xf, now, b.name), "All forecasts")
    out.tab("Frequencies")
    B, C, Er = rc.thief(y, H, m, g, "wlss")
    rows = []
    for k in rc.ladder(m):
        z = rc.aggregate(y, k)
        q = min(len(B[k]), -(-H // k))
        rows.append({"Periods added up": k, "Observations": len(z), "Coefficient of variation, %": 100 * z.std() / abs(z.mean()) if z.mean() else np.nan, "Strength of the season": fc.strength(z, m // k)[1] if m // k > 1 and len(z) > 3 * (m // k) and isinstance(fc.strength(z, m // k), tuple) else np.nan, "One-step error, % of the mean": 100 * np.sqrt(np.mean(Er[k] ** 2)) / abs(z.mean()) if len(Er[k]) and z.mean() else np.nan, "Base forecast, next": B[k][0], "After reconciliation": C[k][0], "Change, %": 100 * (C[k][0] / B[k][0] - 1) if B[k][0] else np.nan})
    out.table(pd.DataFrame(rows), "The series at each frequency", "Adding up smooths noise and shows the trend; single periods show the season.", digits=3)
    Cc = {}
    for k in rc.ladder(m):
        z = rc.aggregate(y, k) / k
        t = np.arange(len(y) - len(z) * k, len(y), k)
        kk = min(len(z), max(6, 60 // k))
        j = [int(v) for v in t[-kk:]]
        out.fig(lambda k=k, z=z, kk=kk: cp.groups(np.arange(-kk + 1, len(B[k]) + 1), {"Data": np.r_[z[-kk:], np.full(len(B[k]), np.nan)], "Base": np.r_[np.full(kk, np.nan), B[k] / k], "Reconciled": np.r_[np.full(kk, np.nan), C[k] / k]}, "Mean per period", f"Blocks of {k} period{'s' if k > 1 else ''}, 0 is the last", shade=None, colors={"Data": "#3b2f1e", "Base": CAT[1], "Reconciled": CAT[0]}, dash={"Base": "dash"}), f"Blocks of {k}")
    F = rc.mapa(y, H, m, g)[1]
    if H > 1:
        out.fig(lambda: pl.heat(F, b.xl, [f"{i + 1}" for i in range(len(F))], b.name, height=360, ytitle="Aggregation"), "MAPA: forecast from each aggregation level")
    before(out, b)


page("temporal", "Several frequencies: THieF, MAPA, ADIDA", "calendar_view_month", "Months, quarters and years are forecast together and made to agree", "The same series is added up over two, three, six, twelve periods; each version is forecast, and the forecasts are made coherent or averaged.", "Athanasopoulos, Hyndman, Kourentzes and Petropoulos (2017); Kourentzes, Petropoulos and Trapero (2014); Nikolopoulos et al. (2011)", "R: thief, MAPA, tsintermittent", "sales", _o2, _c2, "Join the frequencies", also=ALL)
