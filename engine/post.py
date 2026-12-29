"""What can be asked of an ARDL model once it is estimated: speeds, tests of restrictions, feedback, forecasts, contributions, power."""
import numpy as np
from scipy import stats
from . import ardl as A
from .base import ModelError
from .lsq import LS


# ================================================================ speeds
def speeds(M, H=400):
    """For each regressor: first-period effect, long run, mean lag and the periods after which the response stays within 50, 10 and 1% of it."""
    D = M.multipliers(H, b=M.ls.b[:, None])[:, :, 0]
    out = []
    for j, r in enumerate(M.longrun()[:M.m]):
        L, m = r["b"], D[j]
        gap = np.abs(m / L - 1) if L else np.full(H + 1, np.inf)
        ok = gap[-1] < .01

        def last(c):
            w = np.flatnonzero(gap > c)
            return np.nan if not ok else 0 if not len(w) else int(w[-1]) + 1
        out.append(dict(name=r["name"], first=float(m[0]), long=L, share=float(m[0] / L) if L else np.nan, mean=float(np.sum(1 - m / L)) if ok else np.nan, h50=last(.5), h90=last(.1), h99=last(.01), over=float(max(np.max(m / L) - 1, 0)) if ok else np.nan))
    a = np.abs(M.adjust(H))
    ok = a[-1] < .01
    f = lambda c: (0 if not (a > c).any() else int(np.flatnonzero(a > c)[-1]) + 1) if ok else np.nan
    return out, dict(phi=float(M.ls.b[0]), mean=float(M.adjust(H).sum() - 1) if ok else np.nan, h50=f(.5), h90=f(.1), h99=f(.01))


# ================================================================ tests
def longtest(M, val):
    """Tests that long-run coefficients have given values, as linear restrictions θ + r φ = 0 of the error correction form. val: name -> value."""
    g, R = M.ls, []
    pos = {r["name"]: i for r, i in zip(M.longrun(), M.ix + ([1 + M.m] if M.case == 4 else []) + ([1 + M.m] if M.case == 2 else []))}
    for n, v in val.items():
        a = np.zeros(g.k)
        a[pos[n]], a[0] = 1, v
        R.append(a)
    rows = [dict(Null=f"{n} = {v:g}", **g.wald(a)) for (n, v), a in zip(val.items(), R)]
    if len(R) > 1:
        rows.append(dict(Null="All of these together", **g.wald(np.array(R))))
        w = np.array([a - b for a, b in zip(R[:-1], R[1:])])
        if len({round(v, 12) for v in val.values()}) == 1:
            rows.append(dict(Null="All of these coefficients are equal", **g.wald(np.array([(M.ls.pick([pos[a]]) - M.ls.pick([pos[b]]))[0] for a, b in zip(list(val)[:-1], list(val)[1:])]))))
    return rows


def causality(M):
    """Short run: all current and lagged changes of a regressor; past only: without the current change. The level is tested by the bounds tests."""
    g, R = M.ls, []
    J = {}
    for j, r in enumerate(M.regs):
        J.setdefault(r["src"], []).append(j)
    for js in J.values():
        sets = [(M.regs[js[0]]["var"], js)] + ([(M.names[j], [j]) for j in js] if len(js) > 1 else [])
        for n, q in sets:
            a = [i for j in q for i in M.ldw[j]]
            b = [i for j in q for i in M.ldw[j][1 - M.l0:]]
            lv = [1 + j for j in q]
            R.append(dict(name=n, now=g.wald(g.pick(a)) if a else None, past=g.wald(g.pick(b)) if b else None, lev=g.wald(g.pick(lv)), all=g.wald(g.pick(lv + a)) if a else None))
    return R


def feedback(M, lags=1):
    """Does each regressor react to last period's deviation from the long run? One equation for each change, with lagged changes of all the variables."""
    e = M.ect()
    t = np.arange(max(lags + 1, 2), M.T)
    D = np.diff(np.column_stack([M.y, M.X]), axis=0, prepend=np.nan)
    Z = np.column_stack([e[t - 1], np.ones(len(t))] + [D[t - l, c] for l in range(1, lags + 1) for c in range(D.shape[1])])
    Z = np.column_stack([Z, t + 1.] if M.case >= 4 else [Z]) if not M.F.shape[1] else np.column_stack([Z] + [t + 1.] * (M.case >= 4) + [M.F[t]])
    dup = [j for j in range(2, Z.shape[1]) if np.ptp(Z[:, j]) == 0]
    Z = np.delete(Z, dup, 1)
    R = []
    vs = list(dict.fromkeys(r["var"] for r in M.regs))
    for j, n in enumerate(vs):
        m = LS(D[t, 1 + j], Z)
        ly = [2 + (l - 1) * D.shape[1] for l in range(1, lags + 1)] if not dup else []
        w = m.wald(m.pick(ly)) if ly else None
        R.append(dict(name=n, b=float(m.b[0]), se=float(m.se[0]), t=float(m.t[0]), p=float(m.p[0]), F=w["F"] if w else np.nan, pF=w["p"] if w else np.nan))
    return R


def splitspeed(M, momentum=False, B=499, seed=1):
    """Adjustment speed above and below the long run (or while the deviation rises and falls); bootstrap p-value of equal speeds."""
    e = M.ect()
    e = e - e.mean() if M.case in (1, 3, 5) else e
    t = np.arange(max(M.start, 2), M.T)
    s = (np.diff(e, prepend=np.nan)[t - 1] if momentum else e[t - 1]) >= 0
    if min(s.sum(), (~s).sum()) < 5:
        raise ModelError("One of the two regimes has fewer than five periods.")
    c = t - M.start
    oth = [i for i in range(M.ls.k) if i != 0 and i not in M.ix and i not in M.ir and not (M.case == 1 and i >= 1 + M.m and i < 1 + M.m)]
    Z = np.column_stack([e[t - 1] * s, e[t - 1] * ~s, M.Z[c][:, oth]])
    m = LS(M.d[c], Z)
    d = np.zeros(m.k)
    d[:2] = 1, -1
    w = m.wald(d)
    Zr = np.column_stack([e[t - 1], Z[:, 2:]])
    r = LS(M.d[c], Zr)
    rng = np.random.default_rng(seed)
    U = r.e / np.sqrt(np.maximum(1 - r.h, 1e-6))
    Y = r.fit[:, None] + U[:, None] * rng.choice([-1., 1.], (m.n, B))
    H = m.P @ Z.T
    b = H @ Y
    s2 = ((Y - Z @ b) ** 2).sum(0) / m.df
    F = (d @ b) ** 2 / (s2 * (d @ m.P @ d))
    f0 = float((d @ m.b) ** 2 / (m.s2 * (d @ m.P @ d)))
    return dict(b=m.b[:2], se=m.se[:2], n=(int(s.sum()), int((~s).sum())), F=w["F"], p=w["p"], pb=float((1 + (F >= f0).sum()) / (B + 1)), df=m.df)


# ================================================================ contributions and drift
def parts(M):
    """Contributions of each long-run term to the level since the first period; the rest is the deviation."""
    L = {r["name"]: r["b"] for r in M.longrun()}
    C = {n: L[n] * (M.W[:, j] - M.W[0, j]) for j, n in enumerate(M.names)}
    if M.case == 4:
        C["Trend"] = L["Trend"] * np.arange(M.T)
    s = M.shift()
    if np.ptp(s) > 0:
        C["Smooth shift" if M.Fn else "Trend"] = s - s[0]
    e = M.ect()
    C["Deviation"] = e - e[0]
    return C


def drift(M):
    """Golitsis and Szamosi (2026): the asymmetry that a drift of y alone produces when x is stationary, against the estimate."""
    R = []
    J = {}
    for j, r in enumerate(M.regs):
        J.setdefault(r["src"], []).append(j)
    L = {r["name"]: r for r in M.longrun()}
    lin = [js[0] for js in J.values() if len(js) == 1]
    a, n = M.start - 1, M.n                                 # the periods of the regression
    up = lambda j: L[M.names[j]]["b"] * (M.W[-1, j] - M.W[a, j]) / n
    g0 = (M.y[-1] - M.y[a]) / n - sum(up(j) for j in lin)
    for s, js in J.items():
        if len(js) == 2:
            h = np.mean(np.abs(np.diff(M.X[a:, s]))) / 2
            g = g0 - sum(up(j) for q, k in J.items() if q != s and len(k) > 1 for j in k)
            d = L[M.names[js[0]]]["b"] - L[M.names[js[1]]]["b"]
            R.append(dict(name=M.regs[js[0]]["var"], est=d, bench=g / h, ratio=d * h / g if g else np.nan))
    return R


def symgrid(M, pmax=4, qmax=4):
    """p-values of long-run symmetry with HAC errors for every lag order, without and with a trend."""
    J = {}
    for j, r in enumerate(M.regs):
        J.setdefault(r["src"], []).append(j)
    pr = [(M.regs[js[0]]["var"], js) for js in J.values() if len(js) == 2]
    out = {}
    for n, js in pr:
        for case in (3, 5):
            P = np.full((pmax, qmax + 1), np.nan)
            for p in range(1, pmax + 1):
                for q in range(M.l0, qmax + 1):
                    try:
                        g = A.Model(M.y, M.X, M.regs, case, M.F, M.Fn, p, [q] * M.m, max(pmax, qmax), "hac", uncond=M.uncond).ls
                        P[p - 1, q] = g.wald(g.pick([1 + js[0]]) - g.pick([1 + js[1]]))["p"]
                    except (ModelError, np.linalg.LinAlgError):
                        pass
            out[n, case] = P
    return out


# ================================================================ cases side by side, power
def cases(M, k, lev=5):
    """The same lags under each treatment of the constant and the trend."""
    R = []
    for c in (1, 2, 3, 4, 5):
        try:
            m = A.Model(M.y, M.X, M.regs, c, M.F, M.Fn, M.p, M.q, M.start, M.ls.vce, M.ls.bw, M.yname, None, M.uncond)
        except (ModelError, np.linalg.LinAlgError):
            continue
        s = m.tests()
        F, t = (A.ks(a, c, k, m.n, m.sr, s[a], (lev,)) for a in ("F", "t")) if k <= 10 else ((None, None),) * 2
        x = A.sam(c, k, m.n, (lev,))[0]
        R.append(dict(case=c, s=s, F=F, t=t, Fx=x, lr=m.longrun(), ic=m.ls.ic(), M=m))
    return R


def power(M, cv, reps=499, seed=1, cb=None):
    """How often the three tests pass the given bounds in samples made from the estimated model itself."""
    D = A.bootstrap(M, reps, seed, "fixed", cb=cb, null=False)["draws"]
    ok = np.isfinite(D).all(1)
    D = D[ok]
    h = np.column_stack([D[:, 0] > cv["F"], D[:, 1] < cv["t"], D[:, 2] > cv["Fx"]])
    return dict(each=h.mean(0), all=float(h.all(1).mean()), pss=float((h[:, 0] & h[:, 1]).mean()), n=len(D))


# ================================================================ forecasts
def _run(M, b, y, W, F, t0, u):
    """Path of y from period t0 on: b is (K, draws), u the errors (H, draws)."""
    H, D = u.shape
    Y = np.empty((t0 + H, D))
    Y[:t0] = y[:t0, None]
    for h in range(H):
        t = t0 + h
        v = b[0] * Y[t - 1] + u[h]
        for j in range(M.m):
            v = v + b[1 + j] * (W[t - 1, j] if M.q[j] else W[t, j])
        c = 1 + M.m
        if M.case >= 4:
            v = v + b[c] * (t + 1)
            c += 1
        if M.case >= 2:
            v = v + b[c]
            c += 1
        for l in range(1, M.p):
            v = v + b[c] * (Y[t - l] - Y[t - l - 1])
            c += 1
        for j in range(M.m):
            for l in range(M.l0, M.q[j]):
                v = v + b[c] * (W[t - l, j] - W[t - l - 1, j])
                c += 1
        for j in range(F.shape[1]):
            v = v + b[c] * F[t, j]
            c += 1
        Y[t] = Y[t - 1] + v
    return Y[t0:]


def forecast(M, H, how="last", shock=0., Ff=None, draws=2000, seed=1):
    """Future of y. The regressors stay at their last value, keep their average change, or repeat their last H changes; shock moves them all by that share of a standard deviation of their change."""
    rng = np.random.default_rng(seed)
    dX = np.diff(M.X, axis=0)
    step = {"last": np.zeros((H, dX.shape[1])), "mean": np.tile(dX.mean(0), (H, 1)), "repeat": np.resize(dX[-min(H, len(dX)):], (H, dX.shape[1]))}[how].copy()
    if np.any(shock):
        step[0] += np.asarray(shock) * dX.std(0, ddof=1)
    X = np.vstack([M.X, M.X[-1] + np.cumsum(step, 0)])
    W = A.psum(np.ascontiguousarray(X), M.src, M.lo, M.hi)
    F = np.vstack([M.F, np.tile(M.F[-1:], (H, 1)) if Ff is None else Ff])
    w, U = np.linalg.eigh(M.ls.V)
    b = np.column_stack([M.ls.b, M.ls.b[:, None] + U * np.sqrt(np.maximum(w, 0)) @ rng.standard_normal((M.ls.k, draws))])
    e = M.ls.e * np.sqrt(M.n / M.ls.df)
    u = np.column_stack([np.zeros(H), rng.choice(e, (H, draws))])
    Y = _run(M, b, M.y, W, F, M.T, u)
    return Y[:, 0], Y[:, 1:], X[M.T:]


def holdout(M, H):
    """Estimates without the last H periods, then predicts them with the observed regressors: one step ahead and dynamic, against a random walk."""
    T0 = M.T - H
    if T0 - M.start - M.ls.k < 10:
        raise ModelError("Too few periods would be left for the estimation. Hold out fewer periods.")
    m = A.Model(M.y[:T0], M.X[:T0], M.regs, M.case, M.F[:T0], M.Fn, M.p, M.q, M.start, "ols", None, M.yname, None, M.uncond)
    dyn = _run(m, m.ls.b[:, None], M.y, M.W, M.F, T0, np.zeros((H, 1)))[:, 0]
    one = np.array([_run(m, m.ls.b[:, None], M.y, M.W, M.F, t, np.zeros((1, 1)))[0, 0] for t in range(T0, M.T)])
    y, rw1, rwd = M.y[T0:], M.y[T0 - 1:-1], np.full(H, M.y[T0 - 1])

    def acc(f, base):
        e = y - f
        r = np.sqrt(np.mean(e ** 2))
        return dict(rmse=r, mae=np.mean(np.abs(e)), mape=100 * np.mean(np.abs(e / y)) if (y != 0).all() else np.nan, bias=np.mean(-e), theil=r / (np.sqrt(np.mean(y ** 2)) + np.sqrt(np.mean(f ** 2))), rel=r / np.sqrt(np.mean((y - base) ** 2)))
    return dict(dyn=dyn, one=one, T0=T0, acc=[("Dynamic, model", acc(dyn, rwd)), ("Dynamic, last value", acc(rwd, rwd)), ("One step ahead, model", acc(one, rw1)), ("One step ahead, last value", acc(rw1, rw1))], s=np.sqrt(m.ls.s2))


# ================================================================ before the model
def orders(names, D, trend=False, pmax=None):
    """Order of integration of each series by majority of the ADF, Phillips-Perron and KPSS tests at 5%, in levels and in changes.
    In levels the tests have a constant, or a constant and a trend; in changes a constant."""
    from . import ur
    from .base import ModelError
    R = []
    for n, x in zip(names, np.asarray(D, float).T):
        T = len(x)
        k = pmax or min(12, int(12 * (T / 100) ** .25), max(1, T // 10))
        r = dict(name=n)
        try:
            g = [ur.t_dfgls(z.copy(), d, k, "maic") for z, d in ((x, "ct" if trend else "c"), (np.diff(x), "c"))]
            r["gls"] = [(q["stat"], q["p"]) for q in g]
        except (ModelError, np.linalg.LinAlgError, ValueError, ZeroDivisionError, KeyError):
            r["gls"] = [(np.nan, np.nan)] * 2
        for tag, z, d in (("lev", x, "ct" if trend else "c"), ("dif", np.diff(x), "c")):
            try:
                a, b, c = ur.t_adf(z.copy(), d, k, "aic"), ur.t_pp(z.copy(), d)[0], ur.t_kpss(z.copy(), d)
                r[tag] = [(q["stat"], q["p"]) for q in (a, b, c)]
                r[tag + "n"] = (a["p"] < .05) + (b["p"] < .05) + (c["stat"] <= c["cv"][1])
            except (ModelError, np.linalg.LinAlgError, ValueError, ZeroDivisionError):
                r[tag], r[tag + "n"] = [(np.nan, np.nan)] * 3, 0
        try:
            z = ur.t_za(x.copy(), "C" if trend else "A", k, "tsig")
            r["za"] = (z["stat"], z["cv"][1], (z["extra"].get("breaks") or [None])[0])
        except (ModelError, np.linalg.LinAlgError, ValueError, ZeroDivisionError, KeyError, TypeError):
            r["za"] = (np.nan, np.nan, None)
        r["order"] = 0 if r["levn"] >= 2 else 1 if r["difn"] >= 2 else 2
        r["sure"] = r["levn"] in (0, 3) and (r["order"] == 0 or r["difn"] == 3)
        R.append(r)
    return R
