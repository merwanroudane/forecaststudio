"""Nonlinear models: thresholds, smooth transition, exponential AR, bilinear, kernel, additive, regimes, score-driven, quantile, counts, diffusions, volatility.

The forecast of a nonlinear model is the mean of simulated futures, as the path without shocks is biased.
Developed by Dr Merwan Roudane (merwanroudane920@gmail.com, https://github.com/merwanroudane).
"""
import numpy as np
import pandas as pd
from numba import njit
from scipy import optimize, special, stats
from .arima import ndiffs
from .base import ModelError
from .fc import TAUS, B, F, Fc, I, L, S, method
from .linear import IC, dets
from .smooth import _sd, _tab

SIM = [I("sim", "Simulated futures", 2000, 200, 20000, quick=500, deep=5000, step=500), S("shock", "Shocks", {"boot": "Drawn from the residuals", "norm": "Normal"})]
DF = S("d", "Differences", {"auto": "By a unit root test", "0": "None", "1": "First"})
_NS = ["Difference if a unit root is found.", "Estimate the model on past values.", "Simulate many futures with drawn shocks.", "The mean is the forecast; the quantiles give the band."]


def lagm(y, p):
    n = len(y)
    return np.column_stack([y[p - i:n - i] for i in range(1, p + 1)]) if p else np.zeros((n, 0))


def prep(y, o):
    k = ndiffs(y, "kpss", False, .05, 1)[0] if o["d"] == "auto" else int(o["d"])
    return (np.diff(y) if k else y), k


def simulate(z, step, H, o, d, e, m):
    """step(L, h): conditional mean, or (mean, scale), given the last m values, newest first (N x m)."""
    r, N = d.rng(), int(o["sim"])
    Lg = np.repeat(z[::-1][:m][None], N, 0)
    out = np.empty((N, H))
    s = e.std()
    cap = np.abs(z - z.mean()).max() * 20 + 1e-12
    for h in range(H):
        u = r.choice(e, N) if o["shock"] == "boot" else r.normal(0, s, N)
        q = step(Lg, h)
        v = q[0] + q[1] * u / s if isinstance(q, tuple) else q + u
        v = np.clip(v, z.mean() - cap, z.mean() + cap)
        out[:, h] = v
        Lg = np.column_stack([v, Lg[:, :-1]]) if m > 1 else v[:, None]
    return out


def finish(y, dk, P, fit, **kw):
    """Back to the level when the model is in changes."""
    n = len(y)
    fit = np.r_[np.full(n - dk - len(fit), np.nan), fit]
    if dk:
        P, fit = y[-1] + np.cumsum(P, 1), np.r_[np.nan, y[:-1] + fit]
    return Fc(P.mean(0), paths=P, fit=fit, **kw)


def crit(e, k, ic):
    n = len(e)
    a = n * np.log(max(e @ e / n, 1e-300)) + 2 * k
    return {"aic": a, "aicc": a + 2 * k * (k + 1) / max(n - k - 1, 1), "bic": a + k * (np.log(n) - 2)}[ic]


def arlag(z, ic="aicc", mx=None):
    mx = mx or max(1, min(8, len(z) // 8))
    n = len(z)
    b = []
    for p in range(1, mx + 1):
        Q = np.column_stack([np.ones(n - mx), lagm(z, p)[mx - p:]])
        e = z[mx:] - Q @ np.linalg.lstsq(Q, z[mx:], rcond=None)[0]
        b.append(crit(e, p + 2, ic))
    return int(np.argmin(b)) + 1


PL = [I("p", "Lags", 0, 0, 24, "0 chooses the number by the criterion of a linear model"), S("ic", "Criterion", IC), DF]


# ==================================================================== thresholds
@njit(cache=True)
def _part(Q, y, od, h, k):
    """Sums of squares of the first i and of the last n - i sorted rows."""
    n = len(y)
    A, B = np.full(n + 1, np.inf), np.full(n + 1, np.inf)
    for side in range(2):
        P, b = np.eye(k) * 1e8, np.zeros(k)
        s = 0.
        for j in range(n):
            i = od[j] if side == 0 else od[n - 1 - j]
            x = Q[i]
            Px = P @ x
            f = 1 + x @ Px
            e = y[i] - x @ b
            b = b + Px * (e / f)
            P = P - np.outer(Px, Px) / f
            s += e * e / f
            if j + 1 >= h:
                if side == 0:
                    A[j + 1] = s
                else:
                    B[n - 1 - j] = s
    return A, B


@method("setar", "Threshold autoregression (SETAR)", "nl1", PL + [I("m", "Regimes", 2, 2, 3), I("dl", "Delay", 0, 0, 12, "0 chooses the delay with the best fit"), S("q", "Threshold variable", {"lev": "Past value", "chg": "Past change"}), F("trim", "Smallest share of a regime", .15, .05, .3, step=.05)] + SIM, ref="Tong and Lim (1980); Tong (1990); Hansen (1997)", pk="tsDyn::setar, TAR; Stata threshold", desc="Different autoregressions below and above a threshold",
        when="Cycles that rise and fall at different speeds: unemployment, prices with costs of adjustment.", steps=["For each delay, search the threshold that minimises the squared errors.", "Estimate one autoregression per regime."] + _NS[2:], eq="y_t = φ^{(j)}(L) y_t + ε_t  if γ_{j−1} < y_{t−d} ≤ γ_j", can=dict(nonlin=1, breaks=0), sens=("m", [2, 3]), minn=30)
def f_setar(y, H, d, o):
    z, k = prep(y, o)
    p = o["p"] or arlag(z, o["ic"])
    D = [o["dl"]] if o["dl"] else range(1, min(p, 6) + 1)
    m = max([p] + [q + (o["q"] == "chg") for q in D])
    n = len(z)
    Q = np.column_stack([np.ones(n - m), lagm(z, p)[m - p:]])
    Y = z[m:]
    kx = p + 1
    hm = max(int(o["trim"] * len(Y)), kx + 2)
    if len(Y) < o["m"] * hm + 2:
        raise ModelError("The sample is too short for this number of regimes and lags.")
    qv = lambda a: z[m - a:n - a] - (z[m - a - 1:n - a - 1] if o["q"] == "chg" else 0)
    best, prof = None, None
    for a in D:
        q = qv(a)
        od = np.argsort(q, kind="stable")
        A, B_ = _part(Q, Y, od, kx, kx)
        qs = q[od]
        i = np.arange(hm, len(Y) - hm + 1)
        i = i[qs[i - 1] < qs[np.minimum(i, len(Y) - 1)]]
        if not len(i):
            continue
        s = A[i] + B_[i]
        j = int(np.argmin(s))
        if best is None or s[j] < best[0]:
            best, prof = (s[j], a, [qs[i[j] - 1]]), (qs[i - 1], s)
    if best is None:
        raise ModelError("No threshold leaves enough observations on both sides.")
    ss, a, g = best
    q = qv(a)
    if o["m"] == 3:                                          # second threshold given the first, then the first again
        def ssr(c):
            c = np.sort(c)
            r = np.searchsorted(c, q)
            t = 0.
            for j in range(3):
                w = r == j
                if w.sum() < hm:
                    return np.inf
                e = Y[w] - Q[w] @ np.linalg.lstsq(Q[w], Y[w], rcond=None)[0]
                t += e @ e
            return t
        G = np.unique(np.quantile(q, np.linspace(o["trim"], 1 - o["trim"], min(300, len(Y)))))
        for _ in range(3):
            c = [ssr([g[0], x]) for x in G]
            if not np.isfinite(min(c)):
                raise ModelError("The sample is too short for three regimes.")
            g2 = G[int(np.argmin(c))]
            c = [ssr([x, g2]) for x in G]
            g = [G[int(np.argmin(c))], g2]
        g = sorted(g)
    g = np.array(g)
    r = np.searchsorted(g, q)
    R = len(g) + 1
    b = np.zeros((R, kx))
    e = np.empty(len(Y))
    sg, T = np.empty(R), []
    for j in range(R):
        w = r == j
        b[j] = np.linalg.lstsq(Q[w], Y[w], rcond=None)[0]
        e[w] = Y[w] - Q[w] @ b[j]
        sg[j] = np.sqrt(e[w] @ e[w] / max(w.sum() - kx, 1))
        T.append({"Regime": f"{'up to' if j == 0 else 'above'} {g[min(j, R - 2)] if j == 0 else g[j - 1]:.4g}" + (f", up to {g[j]:.4g}" if 0 < j < R - 1 else ""), "Observations": int(w.sum()), "Standard error": sg[j], "Constant": b[j, 0]} | {f"Lag {i}": b[j, i] for i in range(1, kx)})
    st = e / sg[r]

    def step(Lg, h):
        v = Lg[:, a - 1] - (Lg[:, a] if o["q"] == "chg" else 0)
        w = np.searchsorted(g, v)
        return (b[w] * np.column_stack([np.ones(len(Lg)), Lg[:, :p]])).sum(1), sg[w]
    P = simulate(z, step, H, o, d, (st - st.mean()) / st.std(), m)
    e0 = Y - Q @ np.linalg.lstsq(Q, Y, rcond=None)[0]
    pt = [("table", pd.DataFrame(T), "Regimes", f"Delay {a}. Squared errors {e @ e:.4g}, against {e0 @ e0:.4g} for one regime."), ("regime", r, [f"Regime {j + 1}" for j in range(R)], "Regime in each period"), ("line", prof[0], prof[1], "Squared errors by threshold", "Threshold", "Sum of squared errors")]
    return finish(y, k, P, Y - e, k=R * kx + R, label=f"{R} regimes, {p} lags, delay {a}", parts=pt)


@method("star", "Smooth transition autoregression (STAR)", "nl1", PL + [S("form", "Transition", {"auto": "Best of three", "lstr1": "Logistic", "estr": "Exponential", "lstr2": "Logistic with two thresholds"}), I("dl", "Delay", 0, 0, 12, "0 chooses the delay with the best fit")] + SIM, ref="Teräsvirta (1994); van Dijk, Teräsvirta and Franses (2002)", pk="tsDyn::star, RSTAR; Stata", desc="Two autoregressions joined by a smooth weight", when="As SETAR, when the change between regimes is gradual.",
        steps=["For each transition and delay, search the speed and the threshold on a grid, then refine.", "Choose by the criterion."] + _NS[2:], eq="y_t = φ₁'x_t (1 − G) + φ₂'x_t G + ε_t,  G = 1/(1+e^{−γ(q−c)})", can=dict(nonlin=1), sens=("form", ["lstr1", "estr"]), minn=35, slow=1)
def f_star(y, H, d, o):
    z, k = prep(y, o)
    p = o["p"] or arlag(z, o["ic"])
    DL = [o["dl"]] if o["dl"] else range(1, min(p, 4) + 1)
    m = max([p] + list(DL))
    n = len(z)
    Q = np.column_stack([np.ones(n - m), lagm(z, p)[m - p:]])
    Y = z[m:]
    if len(Y) < 3 * Q.shape[1] + 6:
        raise ModelError("The sample is too short for this number of lags.")
    G_ = {"lstr1": lambda q, g, c: special.expit(g * (q - c[0])), "estr": lambda q, g, c: 1 - np.exp(-np.minimum(g * (q - c[0]) ** 2, 700)), "lstr2": lambda q, g, c: special.expit(g * (q - c[0]) * (q - c[1]))}
    R = []
    for fo in (list(G_) if o["form"] == "auto" else [o["form"]]):
        for a in DL:
            q = z[m - a:n - a]
            s = q.std() if fo == "lstr1" else q.var()

            def ssr(v, full=False):
                g = np.exp(np.clip(v[0], -7, 5.5)) / s
                w = G_[fo](q, g, v[1:])
                X = np.column_stack([Q * (1 - w)[:, None], Q * w[:, None]])
                if w.sum() < Q.shape[1] or (1 - w).sum() < Q.shape[1]:
                    return 1e300
                b = np.linalg.lstsq(X, Y, rcond=None)[0]
                e = Y - X @ b
                return (e, b, w, g) if full else e @ e
            C = np.quantile(q, np.linspace(.15, .85, 12))
            St = [np.r_[lg, c] for lg in np.log([.5, 2, 6, 20]) for c in ([(x,) for x in C] if fo != "lstr2" else [(C[i], C[j]) for i in range(0, 12, 3) for j in range(i + 3, 12, 3)])]
            St.sort(key=ssr)
            r = min((optimize.minimize(ssr, v, method="Nelder-Mead", options=dict(maxiter=250, xatol=1e-3, fatol=1e-6 * Y.var())) for v in St[:2]), key=lambda r: r.fun)
            if r.fun < 1e299:
                e, b, w, g = ssr(r.x, True)
                R.append((crit(e, 2 * Q.shape[1] + len(r.x) + 1, o["ic"]), fo, a, g, r.x[1:], b, e, w, q, s))
    if not R:
        raise ModelError("No smooth transition model could be estimated.")
    R.sort(key=lambda r: r[0])
    _, fo, a, g, c, b, e, w, q, s = R[0]
    kx = Q.shape[1]

    def step(Lg, h):
        X = np.column_stack([np.ones(len(Lg)), Lg[:, :p]])
        v = G_[fo](Lg[:, a - 1], g, c)
        return X @ b[:kx] * (1 - v) + X @ b[kx:] * v
    P = simulate(z, step, H, o, d, e - e.mean(), m)
    nm = {"lstr1": "Logistic", "estr": "Exponential", "lstr2": "Logistic, two thresholds"}
    x = np.linspace(q.min(), q.max(), 120)
    pt = [("table", pd.DataFrame([{"Regime": "First", "Constant": b[0]} | {f"Lag {i}": b[i] for i in range(1, kx)}, {"Regime": "Second", "Constant": b[kx]} | {f"Lag {i}": b[kx + i] for i in range(1, kx)}]), "Two extreme regimes", f"{nm[fo]} transition, delay {a}, speed {g * s:.2f} (scaled), threshold {', '.join(f'{v:.4g}' for v in np.sort(c))}."),
          ("line", x, G_[fo](x, g, c), "Transition function", "Threshold variable", "Weight of the second regime"), ("lines", {"Weight of the second regime": np.r_[np.full(m + k, np.nan), w]}, "Weight through time", ""),
          ("table", pd.DataFrame([{"Transition": nm[r[1]], "Delay": r[2], IC[o["ic"]]: r[0]} for r in R[:9]]), "Models compared", "The first row is used.")]
    return finish(y, k, P, Y - e, k=2 * kx + len(c) + 2, label=f"{nm[fo].lower()}, {p} lags, delay {a}", parts=pt)


@method("expar", "Exponential autoregression (EXPAR)", "nl1", PL + SIM, ref="Haggan and Ozaki (1981)", pk="EXPAR", desc="Coefficients that depend on the size of the last value; amplitude-dependent cycles", when="Cycles whose frequency changes with their size.", steps=_NS, eq="y_t = Σ [φ_i + π_i e^{−γ y²_{t−1}}] y_{t−i} + ε_t", can=dict(nonlin=1), minn=30)
def f_expar(y, H, d, o):
    z, k = prep(y, o)
    p = o["p"] or arlag(z, o["ic"])
    mu = z.mean()
    x = z - mu
    X, Y = lagm(x, p), x[p:]
    s2 = x.var()

    def fit(lg, full=False):
        w = np.exp(-np.exp(lg) * X[:, :1] ** 2 / s2)
        A = np.column_stack([X, X * w])
        b = np.linalg.lstsq(A, Y, rcond=None)[0]
        e = Y - A @ b
        return (b, e) if full else e @ e
    g = min(np.linspace(-3, 3, 41), key=fit)
    g = optimize.minimize_scalar(fit, bounds=(g - .2, g + .2), method="bounded").x
    b, e = fit(g, True)

    def step(Lg, h):
        q = Lg[:, :p] - mu
        return mu + q @ b[:p] + (q * np.exp(-np.exp(g) * q[:, :1] ** 2 / s2)) @ b[p:]
    P = simulate(z, step, H, o, d, e - e.mean(), p)
    pt = [("table", pd.DataFrame({"Lag": np.arange(1, p + 1), "Near zero (φ + π)": b[:p] + b[p:], "Far from zero (φ)": b[:p]}), "Coefficients", f"γ, scaled by the variance = {np.exp(g):.3f}.")]
    return finish(y, k, P, z[p:] - e, k=2 * p + 3, label=f"{p} lags", parts=pt)


@njit(cache=True)
def _bil(x, a, c, B, p, P, Q, e):
    n = len(x)
    m = max(p, P, Q)
    for t in range(m, n):
        v = c
        for i in range(p):
            v += a[i] * x[t - 1 - i]
        for i in range(P):
            for j in range(Q):
                v += B[i, j] * x[t - 1 - i] * e[t - 1 - j]
        e[t] = x[t] - v
        if abs(e[t]) > 1e8:
            return False
    return True


@method("bilinear", "Bilinear model", "nl1", PL + [I("P", "Lags of the series in the products", 1, 1, 3), I("Q", "Lags of the error in the products", 1, 1, 3)] + SIM, ref="Granger and Andersen (1978); Subba Rao (1981)", pk="–", desc="Products of past values and past errors; sudden bursts", when="Series with occasional bursts that a linear model leaves in the squares.", steps=["Difference if a unit root is found.", "Conditional least squares from the linear model."] + _NS[2:], eq="y_t = c + Σφ_i y_{t−i} + ΣΣ b_{ij} y_{t−i} ε_{t−j} + ε_t", can=dict(nonlin=1), minn=40)
def f_bilinear(y, H, d, o):
    z, k = prep(y, o)
    p, P_, Q_ = o["p"] or arlag(z, o["ic"]), o["P"], o["Q"]
    mu, s = z.mean(), z.std()
    x = (z - mu) / s
    m = max(p, P_, Q_)

    def res(v):
        e = np.zeros(len(x))
        ok = _bil(x, v[1:1 + p], v[0], v[1 + p:].reshape(P_, Q_), p, P_, Q_, e)
        return e if ok else np.full(len(x), 1e4)
    X = np.column_stack([np.ones(len(x) - p), lagm(x, p)])
    v0 = np.r_[np.linalg.lstsq(X, x[p:], rcond=None)[0], np.zeros(P_ * Q_)]
    r = optimize.least_squares(lambda v: res(v)[m:], v0, max_nfev=200)
    v = r.x
    e = res(v)
    N, rg = int(o["sim"]), d.rng()
    u = e[m:] - e[m:].mean()
    Lx, Le = np.repeat(x[::-1][:m][None], N, 0), np.repeat(e[::-1][:m][None], N, 0)
    out = np.empty((N, H))
    B_ = v[1 + p:].reshape(P_, Q_)
    for h in range(H):
        w = rg.choice(u, N) if o["shock"] == "boot" else rg.normal(0, u.std(), N)
        q = np.clip(v[0] + Lx[:, :p] @ v[1:1 + p] + np.einsum("ni,ij,nj->n", Lx[:, :P_], B_, Le[:, :Q_]) + w, -30, 30)
        out[:, h] = q
        Lx, Le = np.column_stack([q, Lx[:, :-1]]), np.column_stack([w, Le[:, :-1]])
    V = np.linalg.pinv(r.jac.T @ r.jac) * (u @ u) / max(len(u) - len(v), 1)
    pt = [("coef", ["Constant"] + [f"Lag {i}" for i in range(1, p + 1)] + [f"Lag {i} × error lag {j}" for i in range(1, P_ + 1) for j in range(1, Q_ + 1)], v, np.sqrt(np.maximum(np.diag(V), 0)), "Coefficients", "For the standardised series.")]
    return finish(y, k, mu + s * out, z[m:] - s * e[m:], k=len(v) + 1, label=f"BL({p},0,{P_},{Q_})", parts=pt)


# ==================================================================== kernel, additive, functional coefficients
@method("kernel", "Kernel autoregression", "nl1", PL + [S("form", "Regression", {"ll": "Local linear", "nw": "Local constant (Nadaraya-Watson)"}), F("bw", "Bandwidth factor", 0., 0., 5., "0 chooses it by leaving out one observation", step=.1)] + SIM, ref="Nadaraya (1964); Fan and Yao (2003)", pk="np, tsDyn, NTS", desc="The next value is the average of what followed similar pasts", when="Enough data and one to three relevant lags.", steps=["Choose lags and bandwidth.", "For each simulated past, average what followed near values."] + _NS[2:], eq="m̂(x) = Σ K_h(x_t − x) y_t / Σ K_h(x_t − x)", can=dict(nonlin=1), sens=("form", ["ll", "nw"]), minn=40)
def f_kernel(y, H, d, o):
    z, k = prep(y, o)
    p = o["p"] or min(arlag(z, o["ic"]), 3)
    X, Y = lagm(z, p), z[p:]
    s = z.std()
    n = len(Y)

    def reg(q, h, loo=False):
        D2 = (((q[:, None] - X[None]) / (h * s)) ** 2).sum(2)
        W = np.exp(-.5 * (D2 - D2.min(1, keepdims=True)))
        if loo:
            D3 = D2 + np.diag(np.full(n, np.inf))
            W = np.exp(-.5 * (D3 - D3.min(1, keepdims=True)))
        W /= W.sum(1, keepdims=True)
        m = W @ Y
        if o["form"] == "nw":
            return m
        xm = W @ X
        C = np.einsum("qi,ij,ik->qjk", W, X, X) - np.einsum("qj,qk->qjk", xm, xm) + (.02 * s) ** 2 * np.eye(p)
        c = np.einsum("qi,ij,i->qj", W, X, Y) - xm * m[:, None]
        return m + (np.linalg.solve(C, c[:, :, None])[:, :, 0] * (q - xm)).sum(1)
    hh = o["bw"]
    G = np.linspace(.15, 2.2, 22)
    E = None
    if not hh:
        E = [np.mean((Y - reg(X, g, True)) ** 2) for g in G]
        hh = G[int(np.argmin(E))]
    fit = reg(X, hh)
    e = Y - reg(X, hh, True)
    P = simulate(z, lambda Lg, h: reg(np.clip(Lg[:, :p], X.min() - s, X.max() + s), hh), H, dict(o, sim=min(o["sim"], 1000)), d, e - e.mean(), p)
    pt = []
    if E is not None:
        pt.append(("line", G, np.sqrt(E), "Error when one observation is left out", "Bandwidth, in standard deviations", "RMSE"))
    if p == 1:
        x = np.linspace(X.min(), X.max(), 100)
        pt.append(("curve", X[:, 0], Y, x, reg(x[:, None], hh), "Next value given the last one"))
    return finish(y, k, P, Y - e, k=p + 1, label=f"{p} lags, bandwidth {hh:.2f}", parts=pt)


def spline(x, kn, lo, hi):
    """Natural cubic spline basis without constant, linear outside."""
    u = (np.asarray(x, float) - lo) / (hi - lo)
    K = (np.asarray(kn) - lo) / (hi - lo)
    g = lambda j: (np.maximum(u - K[j], 0) ** 3 - np.maximum(u - K[-1], 0) ** 3) / (K[-1] - K[j])
    c = g(len(K) - 2)
    return np.column_stack([u] + [g(j) - c for j in range(len(K) - 2)])


def ridgegcv(X, y, pen, lams=np.exp(np.linspace(-9, 9, 37))):
    """Penalised least squares; the penalty is chosen by generalised cross-validation."""
    n = len(y)
    A, c = X.T @ X, X.T @ y
    sc = np.trace(A) / len(A)
    best = None
    for l in lams:
        M = np.linalg.pinv(A + np.diag(l * sc * pen + 1e-10 * sc))
        b = M @ c
        df = np.trace(M @ A)
        g = n * ((y - X @ b) ** 2).sum() / max(n - df, 1e-6) ** 2
        if best is None or g < best[0]:
            best = (g, b, df, l)
    return best


@method("aar", "Additive autoregression", "adv2", PL + [I("kn", "Knots", 5, 3, 12)] + SIM, ref="Hastie and Tibshirani (1990); Chen and Tsay (1993)", pk="tsDyn::aar, mgcv", desc="A smooth curve for the effect of each lag", when="The effect of the past is curved, without sudden regimes.", steps=["Spline basis for each lag.", "Penalised least squares; the penalty is chosen by cross-validation."] + _NS[2:], eq="y_t = c + Σ_i s_i(y_{t−i}) + ε_t", can=dict(nonlin=1), minn=40)
def f_aar(y, H, d, o):
    z, k = prep(y, o)
    p = o["p"] or arlag(z, o["ic"])
    X, Y = lagm(z, p), z[p:]
    kn = np.quantile(z, np.linspace(.03, .97, o["kn"]))
    lo, hi = z.min(), z.max()
    q = o["kn"] - 1
    BS = lambda Lg: np.column_stack([np.ones(len(Lg))] + [spline(Lg[:, i], kn, lo, hi) for i in range(p)])
    A = BS(X)
    pen = np.r_[0, np.tile(np.r_[0, np.ones(q - 1)], p)]
    sc = A.std(0) + 1e-12
    sc[0] = 1
    g, b, df, l = ridgegcv(A / sc, Y, pen)
    b = b / sc
    e = Y - A @ b
    P = simulate(z, lambda Lg, h: BS(Lg[:, :p]) @ b, H, o, d, e - e.mean(), p)
    x = np.linspace(lo, hi, 80)
    C = {}
    for i in range(p):
        f = spline(x, kn, lo, hi) @ b[1 + i * q:1 + (i + 1) * q]
        C[f"Lag {i + 1}"] = f - f.mean()
    return finish(y, k, P, Y - e, k=df + 1, label=f"{p} smooth lags, {df:.1f} degrees of freedom", parts=[("curves", x, C, "Effect of each lag", "Past value", "Effect")])


@method("fcar", "Functional coefficient autoregression", "adv2", PL + [I("dl", "Delay of the state variable", 1, 1, 12), F("bw", "Bandwidth factor", 0., 0., 5., "0 chooses it by cross-validation", step=.1)] + SIM, ref="Chen and Tsay (1993); Cai, Fan and Yao (2000)", pk="NTS", desc="Coefficients that are smooth functions of a past value", when="The persistence depends on the level of the series.", steps=["For each value of the state variable, a local regression.", "Cross-validation for the bandwidth."] + _NS[2:], eq="y_t = a₀(y_{t−d}) + Σ a_i(y_{t−d}) y_{t−i} + ε_t", can=dict(nonlin=1), minn=50)
def f_fcar(y, H, d, o):
    z, k = prep(y, o)
    p, a = o["p"] or min(arlag(z, o["ic"]), 4), o["dl"]
    m = max(p, a)
    n = len(z)
    X, Y, q = np.column_stack([np.ones(n - m), lagm(z, p)[m - p:]]), z[m:], z[m - a:n - a]
    s = q.std()
    G = np.linspace(*np.quantile(q, [.02, .98]), 41)

    def coef(h, w0=None):
        out = np.empty((len(G), p + 1))
        for i, g in enumerate(G):
            w = np.exp(-.5 * ((q - g) / (h * s)) ** 2) * (1 if w0 is None else w0)
            out[i] = np.linalg.solve((X * w[:, None]).T @ X + 1e-6 * np.trace(X.T @ X) / len(X) * w.sum() / len(X) * np.eye(p + 1), (X * w[:, None]).T @ Y)
        return out

    def val(C, q, X):
        return (np.column_stack([np.interp(q, G, C[:, j]) for j in range(p + 1)]) * X).sum(1)
    h, E, gr = o["bw"], None, np.linspace(.2, 2.5, 12)
    if not h:
        cut = np.array_split(np.arange(len(Y)), 5)
        E = []
        for g in gr:
            t = 0.
            for c in cut:
                w = np.ones(len(Y))
                w[c] = 0
                t += ((Y[c] - val(coef(g, w), q[c], X[c])) ** 2).sum()
            E.append(np.sqrt(t / len(Y)))
        h = gr[int(np.argmin(E))]
    C = coef(h)
    e = Y - val(C, q, X)
    P = simulate(z, lambda Lg, _: val(C, Lg[:, a - 1], np.column_stack([np.ones(len(Lg)), Lg[:, :p]])), H, o, d, e - e.mean(), m)
    pt = [("curves", G, {("Constant" if j == 0 else f"Lag {j}"): C[:, j] for j in range(1, p + 1)}, "Coefficients by level of the state variable", f"Value {a} period(s) ago", "Coefficient")]
    if E:
        pt.append(("line", gr, E, "Cross-validation", "Bandwidth, in standard deviations", "RMSE"))
    return finish(y, k, P, Y - e, k=3 * (p + 1), label=f"{p} lags, delay {a}", parts=pt)


# ==================================================================== Markov switching
@njit(cache=True)
def _ham(lf, P, p0):
    """Filter and smoother of Hamilton and Kim in logs of densities."""
    n, K = lf.shape
    f, pr, sm = np.empty((n, K)), np.empty((n, K)), np.empty((n, K))
    ll = 0.
    q = p0
    for t in range(n):
        pr[t] = q
        m = lf[t].max()
        v = q * np.exp(lf[t] - m)
        s = v.sum()
        ll += np.log(s) + m
        f[t] = v / s
        q = P.T @ f[t]
    sm[-1] = f[-1]
    J = np.zeros((K, K))
    for t in range(n - 2, -1, -1):
        r = sm[t + 1] / np.maximum(pr[t + 1], 1e-300)
        sm[t] = f[t] * (P @ r)
        for i in range(K):
            for j in range(K):
                J[i, j] += f[t, i] * P[i, j] * r[j]
    return ll, f, sm, J


@method("msar", "Markov switching autoregression", "adv2", PL + [I("K", "Regimes", 2, 2, 4), S("sw", "What changes", {"cv": "Constant and variance", "c": "Constant", "v": "Variance", "all": "Constant, lags and variance"}), I("st", "Starting points", 6, 1, 50, quick=3, deep=20)] + SIM, ref="Hamilton (1989); Kim (1994)", pk="MSwM, tsDyn; statsmodels MarkovAutoregression; Stata mswitch", desc="Hidden regimes with their own mean, persistence or variance", when="Business cycles, crises, periods of high and low volatility.",
        steps=["Difference if a unit root is found.", "Estimate by the EM algorithm from several starting points.", "Filter the probability of each regime.", "Simulate regimes and shocks into the future."], eq="y_t = c_{S_t} + Σφ_{i,S_t} y_{t−i} + σ_{S_t} ε_t,  S_t Markov chain", can=dict(nonlin=1, vol=1, breaks=1), sens=("K", [2, 3]), minn=40, slow=1)
def f_msar(y, H, d, o):
    z, k = prep(y, o)
    p, K = o["p"] or min(arlag(z, o["ic"]), 4), o["K"]
    X, Y = np.column_stack([np.ones(len(z) - p), lagm(z, p)]), z[p:]
    n, kx = X.shape
    if n < K * (kx + 2) + 5:
        raise ModelError("The sample is too short for this number of regimes and lags.")
    swc, sww, swv = o["sw"] in ("c", "cv", "all"), o["sw"] == "all", o["sw"] in ("v", "cv", "all")
    rg = d.rng()
    v0 = (Y - X @ np.linalg.lstsq(X, Y, rcond=None)[0]).var()

    def em(W):
        P, p0, ll0 = np.full((K, K), .1 / (K - 1)), np.full(K, 1 / K), -np.inf
        np.fill_diagonal(P, .9)
        s2 = np.full(K, v0)
        b = np.zeros((K, kx))
        for it in range(300):
            if sww:
                for j in range(K):
                    A = X * W[:, j:j + 1]
                    b[j] = np.linalg.solve(A.T @ X + 1e-9 * np.eye(kx) * np.trace(X.T @ X), A.T @ Y)
            else:                                            # common lags, own constants if asked
                Z = [np.column_stack([np.ones((n, 1)) * (np.eye(K)[j] if swc else np.ones(1)), X[:, 1:]]) for j in range(K)]
                A = sum((Z[j] * (W[:, j] / s2[j])[:, None]).T @ Z[j] for j in range(K))
                c = sum((Z[j] * (W[:, j] / s2[j])[:, None]).T @ Y for j in range(K))
                g = np.linalg.solve(A + 1e-10 * np.trace(A) * np.eye(len(A)), c)
                for j in range(K):
                    b[j] = np.r_[g[j] if swc else g[0], g[K if swc else 1:]]
            E = Y[:, None] - X @ b.T
            s2 = (W * E ** 2).sum(0) / np.maximum(W.sum(0), 1e-9) if swv else np.full(K, (W * E ** 2).sum() / n)
            s2 = np.maximum(s2, .005 * v0)
            lf = -.5 * (np.log(2 * np.pi * s2) + E ** 2 / s2)
            ll, f, W, J = _ham(lf, P, p0)
            J = J + 1e-6
            P = J / J.sum(1, keepdims=True)
            p0 = W[0]
            if abs(ll - ll0) < 1e-7 * abs(ll) and it > 5:
                break
            ll0 = ll
        return ll, b.copy(), s2, P, f, W, E
    best = None
    e0 = Y - X @ np.linalg.lstsq(X, Y, rcond=None)[0]
    for i in range(o["st"]):
        g = [e0, np.abs(e0), Y, np.convolve(np.abs(e0), np.ones(5) / 5, "same"), np.convolve(e0, np.ones(5) / 5, "same")][i] if i < 5 else None
        if g is not None:
            c = np.searchsorted(np.quantile(g, np.arange(1, K) / K), g)
        else:
            c = np.repeat(rg.integers(0, K, n // 8 + 1), 8)[:n]
        W = np.eye(K)[c] * .8 + .2 / K
        try:
            r = em(W)
        except np.linalg.LinAlgError:
            continue
        if np.isfinite(r[0]) and (best is None or r[0] > best[0]):
            best = r
        d.cb((i + 1) / o["st"])
    if best is None:
        raise ModelError("The switching model did not converge.")
    ll, b, s2, P, f, W, E = best
    od = np.argsort(b[:, 0] / np.maximum(1 - b[:, 1:].sum(1), .02) if swc else s2)
    b, s2, P, f, W, E = b[od], s2[od], P[np.ix_(od, od)], f[:, od], W[:, od], E[:, od]
    pred = np.r_[np.full((1, K), 1 / K), f[:-1] @ P]
    fit = (pred * (X @ b.T)).sum(1)
    st = (W * E / np.sqrt(s2)).sum(1)
    N = int(o["sim"])
    s = rg.choice(K, N, p=f[-1] / f[-1].sum())
    cp = P.cumsum(1)
    Lg = np.repeat(z[::-1][:max(p, 1)][None], N, 0)
    out, occ = np.empty((N, H)), np.empty((H, K))
    for h in range(H):
        s = np.minimum((rg.random(N)[:, None] > cp[s]).sum(1), K - 1)
        occ[h] = np.bincount(s, minlength=K) / N
        u = rg.choice(st - st.mean(), N) / st.std() if o["shock"] == "boot" else rg.standard_normal(N)
        v = b[s, 0] + (b[s, 1:] * Lg[:, :p]).sum(1) + np.sqrt(s2[s]) * u
        out[:, h] = v
        Lg = np.column_stack([v, Lg[:, :-1]])
    np_ = K * (K - 1) + (kx * K if sww else (K if swc else 1) + p) + (K if swv else 1)
    nm = [f"Regime {j + 1}" for j in range(K)]
    pt = [("table", pd.DataFrame([{"Regime": nm[j], "Constant": b[j, 0]} | {f"Lag {i}": b[j, i] for i in range(1, kx)} | {"Standard deviation": np.sqrt(s2[j]), "Share of periods": W[:, j].mean(), "Expected duration": 1 / max(1 - P[j, j], 1e-9)} for j in range(K)]), "Regimes", f"Log likelihood {ll:.2f}; AIC {-2 * ll + 2 * np_:.2f}; BIC {-2 * ll + np.log(n) * np_:.2f}."),
          ("table", pd.DataFrame(P, columns=["To " + q.lower() for q in nm]).assign(**{"From": nm})[["From"] + ["To " + q.lower() for q in nm]], "Probabilities of change", ""),
          ("prob", np.vstack([np.full((p + k, K), np.nan), W]), nm, "Probability of each regime"), ("fan", {q: occ[:, j] for j, q in enumerate(nm)}, "Probability of each regime in the coming periods", "")]
    return finish(y, k, out, fit, k=np_, label=f"{K} regimes, {p} lags", parts=pt, ll=ll)


# ==================================================================== quantiles, score-driven, random coefficients
@method("qar", "Quantile autoregression", "adv2", PL + [S("mean", "Point forecast", {"med": "Median", "mean": "Mean of the quantiles"})], ref="Koenker and Xiao (2006); Gaglianone and Lima (2012)", pk="quantreg, qrcm; statsmodels QuantReg", desc="Each quantile of each horizon has its own equation: no assumption about the shape of the distribution", x=1, when="Asymmetric risks: inflation, growth at risk, returns.",
        steps=["For each horizon, regress the future value on what is known today, at 25 quantiles.", "Sort the quantiles so that they do not cross.", "The median is the forecast."], eq="Q_τ(y_{t+h} | x_t) = x_t'β_h(τ)", can=dict(nonlin=1, vol=1), minn=40, slow=1)
def f_qar(y, H, d, o):
    from .qreg import rq
    def qr(Y, A, g):
        sc, m = A.std(0), A.mean(0)
        sc[0], m[0] = 1, 0
        sc[sc == 0] = 1
        c, u = np.median(Y), Y.std() + 1e-12
        Z = (A - m) / sc
        B_ = np.array([rq(Z, (Y - c) / u, t) for t in g]) * u / sc
        B_[:, 0] += c - B_[:, 1:] @ m[1:]
        return B_
    z, k = prep(y, o)
    p = o["p"] or min(arlag(z, o["ic"]), 4)
    n = len(y)
    X = np.column_stack([np.ones(len(z) - p + 1), np.column_stack([z[p - i:len(z) - i + 1] for i in range(1, p + 1)])])
    if d.X is not None and d.X.shape[1]:
        X = np.column_stack([X, d.X[n - len(X):]])
    t0 = n - len(X)
    Q = np.empty((H, len(TAUS)))
    co, fit = None, np.full(n, np.nan)
    for h in range(1, H + 1):
        Y = y[t0 + h:] - y[t0:n - h] * k
        A = X[:len(Y)]
        if len(Y) < 2 * X.shape[1] + 8:
            Q[h - 1] = np.nan
            continue
        g = TAUS if d.show or h == 1 else TAUS
        bb = qr(Y, A, g)
        Q[h - 1] = np.sort(X[-1] @ bb.T) + y[-1] * k
        if h == 1:
            co = bb
            fit[t0 + 1:] = A @ bb[12] + (y[t0:n - 1] if k else 0)
        d.cb(h / H)
    if not np.isfinite(Q).all():
        raise ModelError("The horizon is too long for direct quantile regressions on this sample.")
    nm = ["Constant"] + [f"Lag {i}" for i in range(1, p + 1)] + (d.xn if d.X is not None else [])
    pt = [("curves", TAUS, {nm[j]: co[:, j] for j in range(1, len(nm))}, "Coefficients by quantile, one step ahead", "Quantile", "Coefficient"), ("table", pd.DataFrame([{"Quantile": f"{TAUS[i]:g}"} | dict(zip(nm, co[i])) for i in (3, 5, 9, 12, 15, 19, 21)]), "Quantile regressions, one step ahead", "Series in changes." if k else "")]
    return Fc(Q[:, 12] if o["mean"] == "med" else Q[:, 1:-1].mean(1), q=Q, fit=fit, k=X.shape[1], label=f"{p} lags{', changes' if k else ''}", parts=pt)


@njit(cache=True)
def _gas(y, w, a, b, ka, w2, a2, b2, nu, m0, l0, slope, ks, s, g, S0, H):
    n = len(y)
    f, lam = np.empty(n), np.empty(n)
    m, l, sl, ll = m0, l0, 0., 0.
    S = S0.copy()
    for t in range(n):
        q = m + sl + S[t % s]
        f[t], lam[t] = q, l
        v = np.exp(2 * l)
        e = y[t] - q
        r = e * e / (nu * v)
        u = e / (1 + r)                                      # score of the location: large errors count less
        z = (nu + 1) * r / (1 + r) - 1                       # score of the log scale
        ll += -.5 * (nu + 1) * np.log(1 + r) - l
        if slope:
            m = m + sl + ka * u
            sl = b * sl + ks * u
        else:
            m = w + b * (m - w) + ka * u
        S[t % s] += g * u
        l = w2 + b2 * (l - w2) + a2 * z
        if not np.isfinite(l) or l > 60:
            return -1e300, f, lam, m, l, sl, S
    return ll, f, lam, m, l, sl, S


@method("gas", "Score-driven t model (GAS)", "adv2", [S("lv", "Level", {"rw": "Random walk", "ar": "Returns to a mean", "tr": "Local trend"}), B("vol", "Changing volatility", True), B("sea", "Changing season", True), I("sim", "Simulated futures", 2000, 200, 20000, quick=500, deep=5000, step=500)], ref="Creal, Koopman and Lucas (2013); Harvey (2013); Harvey and Luati (2014)", pk="GAS, gasmodel; Beta-t-EGARCH; PyFlux", desc="Level and volatility follow the score of a t density: outliers have a limited effect", when="Outliers and changing volatility in the same series.",
        steps=["Start from the median and the robust scale.", "Each error moves level and scale by its score.", "All coefficients and the degrees of freedom by maximum likelihood.", "Simulate the recursion."], eq="μ_{t+1} = μ_t + κ u_t,  u_t = ε_t/(1 + ε²_t/(νσ²_t))", can=dict(season=1, nonlin=1, vol=1), minn=30, sens=("lv", ["rw", "ar", "tr"]), slow=1)
def f_gas(y, H, d, o):
    sc = np.median(np.abs(np.diff(y) - np.median(np.diff(y)))) * 1.4826 + 1e-9 * (1 + np.abs(y).max())
    c = np.median(y)
    x = (y - c) / sc
    s = d.s if o["sea"] and d.s > 1 and len(y) > 3 * d.s and d.s <= 24 else 1
    from .fc import classical
    S0 = classical(x, s, False) if s > 1 else np.zeros(1)
    lv = o["lv"]

    def par(v):
        g = lambda a, lo, hi: lo + (hi - lo) * special.expit(a)
        return dict(ka=g(v[0], 0, 2), nu=2.1 + np.exp(np.clip(v[1], -6, 6)), l=v[2], m=v[3], b=g(v[4], 0, .999) if lv == "ar" else 1. if lv == "rw" else 1., w=v[5] if lv == "ar" else 0., ks=g(v[4], 0, .5) if lv == "tr" else 0., a2=g(v[6], 0, .3) if o["vol"] else 0., b2=g(v[7], .5, .999) if o["vol"] else 0., g=g(v[8], 0, 1) if s > 1 else 0.)

    def go(v, x=x):
        q = par(v)
        return _gas(x, q["w"] if lv == "ar" else q["m"], 0., q["b"] if lv != "tr" else 1., q["ka"], q["l"], q["a2"], q["b2"], q["nu"], q["m"], q["l"], lv == "tr", q["ks"], s, q["g"], S0, 0)

    def obj(v):
        q = par(v)
        if lv == "rw":
            pass
        r = go(v)[0]
        if not np.isfinite(r) or r < -1e299:
            return 1e10
        nu = q["nu"]
        return -(r + len(x) * (special.gammaln((nu + 1) / 2) - special.gammaln(nu / 2) - .5 * np.log(np.pi * nu))) / len(x)
    use = [0, 1, 2, 3] + ([4, 5] if lv == "ar" else [4] if lv == "tr" else []) + ([6, 7] if o["vol"] else []) + ([8] if s > 1 else [])
    v0 = np.array([0., 1.5, 0., x[:max(5, s)].mean(), {"ar": 3., "tr": -4.}.get(lv, 0.), x.mean(), -1., 2., -3.])

    def full(u):
        v = v0.copy()
        v[use] = u
        return v
    best = None
    for k0 in (0., -2.):
        w = v0.copy()
        w[0] = k0
        r = optimize.minimize(lambda u: obj(full(u)), w[use], method="Nelder-Mead", options=dict(maxiter=400 * len(use), maxfev=350 * len(use), xatol=1e-4, fatol=1e-7))
        if best is None or r.fun < best.fun:
            best = r
    v = full(best.x)
    q = par(v)
    ll, f, lam, m, l, sl, S_ = go(v)
    N, rg, n = int(o["sim"]), d.rng(), len(x)
    M, Lm, Sl, SS = np.full(N, m), np.full(N, l), np.full(N, sl), np.repeat(S_[None], N, 0)
    nu, w0 = q["nu"], q["w"] if lv == "ar" else 0.
    P = np.empty((N, H))
    for h in range(H):
        j = (n + h) % s
        e = np.exp(Lm) * rg.standard_t(nu, N)
        P[:, h] = M + Sl + SS[:, j] + e
        r = e * e / (nu * np.exp(2 * Lm))
        u, z = e / (1 + r), (nu + 1) * r / (1 + r) - 1
        if lv == "tr":
            M, Sl = M + Sl + q["ka"] * u, Sl + q["ks"] * u
        else:
            M = w0 + q["b"] * (M - w0) + q["ka"] * u if lv == "ar" else M + q["ka"] * u
        SS[:, j] += q["g"] * u
        Lm = q["l"] + q["b2"] * (Lm - q["l"]) + q["a2"] * z if o["vol"] else Lm
    P = c + sc * P
    e = (x - f) / np.exp(lam)
    r = e * e / nu
    nm = ["κ, response of the level", "ν, degrees of freedom", "Scale at the start"] + (["Persistence of the level", "Mean of the level"] if lv == "ar" else ["Response of the slope"] if lv == "tr" else []) + (["Response of the log scale", "Persistence of the log scale"] if o["vol"] else []) + (["Response of the season"] if s > 1 else [])
    vv = [q["ka"], nu, np.exp(q["l"]) * sc] + ([q["b"], c + sc * q["w"]] if lv == "ar" else [q["ks"]] if lv == "tr" else []) + ([q["a2"], q["b2"]] if o["vol"] else []) + ([q["g"]] if s > 1 else [])
    pt = [_tab(nm, vv), ("lines", {"Scale": np.exp(lam) * sc}, "Scale through time", ""), ("lines", {"Weight of the observation": 1 / (1 + r)}, "Weight given to each observation", "Values near zero mark outliers whose effect was reduced.")]
    return Fc(np.median(P, 0) if nu < 3 else np.clip(P, *np.quantile(P, [.001, .999])).mean(0), paths=P, fit=c + sc * f, k=len(use), label=f"{ {'rw': 'random walk', 'ar': 'mean reverting', 'tr': 'local trend'}[lv]}, ν = {nu:.1f}", parts=pt)


# ==================================================================== counts
@method("ingarch", "Count series: INGARCH, INAR", "adv2", [S("mod", "Model", {"ing": "INGARCH(1,1)", "inar": "INAR(p), thinning"}), S("dist", "Distribution", {"nb": "Negative binomial", "po": "Poisson"}), S("link", "Link of INGARCH", {"id": "Identity", "log": "Logarithm"}), I("p", "Lags of INAR", 1, 1, 4), I("sim", "Simulated futures", 2000, 200, 20000, quick=500, deep=5000, step=500)], ref="Ferland, Latour and Oraichi (2006); Fokianos, Rahbek and Tjøstheim (2009); Al-Osh and Alzaid (1987)", pk="tscount, spINAR; Stata", desc="Whole numbers: accidents, patents, failures, cases", when="Small counts, where the normal distribution is wrong.",
        steps=["The mean follows its past and the past counts, or past counts survive with a probability.", "Maximum likelihood.", "Simulate counts."], eq="λ_t = ω + α y_{t−1} + β λ_{t−1};  y_t = α∘y_{t−1} + ε_t", can=dict(trend=0, vol=1, zero=1), minn=30)
def f_ingarch(y, H, d, o):
    if (y < 0).any() or np.abs(y - np.round(y)).max() > 1e-9:
        raise ModelError("These models need counts: whole numbers from zero. Choose no transformation and no seasonal adjustment.")
    n, N, rg = len(y), int(o["sim"]), d.rng()
    if o["mod"] == "inar":
        p = o["p"]
        x = y - y.mean()
        r = np.array([x[j:] @ x[:n - j] for j in range(p + 1)]) / (x @ x)
        from scipy.linalg import toeplitz
        a = np.clip(np.linalg.solve(toeplitz(r[:p]), r[1:]), 0, .98)
        a = a * min(1, .98 / max(a.sum(), 1e-9))
        X = lagm(y, p)
        me = max((1 - a.sum()) * y.mean(), 1e-6)
        ve = max(y.var() * (1 - (a * r[1:]).sum()) - (a * (1 - a)).sum() * y.mean(), me * 1.0001)
        sz = me ** 2 / (ve - me) if o["dist"] == "nb" and ve > me * 1.01 else np.inf
        Lg = np.repeat(y[::-1][:p][None], N, 0).astype(int)
        P = np.empty((N, H))
        for h in range(H):
            v = sum(rg.binomial(Lg[:, i], a[i]) for i in range(p)) + (rg.poisson(me, N) if np.isinf(sz) else rg.negative_binomial(sz, sz / (sz + me), N))
            P[:, h] = v
            Lg = np.column_stack([v, Lg[:, :-1]])
        fit = np.r_[np.full(p, np.nan), X @ a + me]
        pt = [_tab([f"Survival, lag {i + 1}" for i in range(p)] + ["Mean of the new arrivals", "Variance of the new arrivals"], np.r_[a, me, ve])]
        return Fc(P.mean(0), paths=P, fit=fit, k=p + 2, label=f"INAR({p})", parts=pt)
    lg = o["link"] == "log"

    def lam(v):
        w, a, b = v[:3]
        l = np.empty(n + 1)
        l[0] = np.log(y.mean() + .1) if lg else y.mean() + .1
        z = np.log(y + 1) if lg else y
        for t in range(n):
            l[t + 1] = w + a * z[t] + b * l[t]
        return np.exp(np.clip(l, -20, 20)) if lg else l

    def nll(u):
        a, b = special.expit(u[1]), special.expit(u[2])
        v = (u[0] if lg else np.exp(u[0]), a * .995, b * (1 - a * .995))
        l = np.maximum(lam(v)[:-1], 1e-9)
        if o["dist"] == "po":
            return -(y * np.log(l) - l - special.gammaln(y + 1)).sum(), v
        s = np.exp(np.clip(u[3], -5, 12))
        return -(special.gammaln(y + s) - special.gammaln(s) - special.gammaln(y + 1) + s * np.log(s / (s + l)) + y * np.log(l / (s + l))).sum(), v
    r = optimize.minimize(lambda u: nll(u)[0], [np.log(max(y.mean(), .1) * .3) if not lg else .1, -1., 0.] + ([1.5] if o["dist"] == "nb" else []), method="Nelder-Mead", options=dict(maxiter=1500))
    v = nll(r.x)[1]
    sz = np.exp(np.clip(r.x[3], -5, 12)) if o["dist"] == "nb" else np.inf
    l = lam(v)
    L_ = np.full(N, l[-1])
    P = np.empty((N, H))
    for h in range(H):
        L_ = np.clip(L_, 1e-9, 1e7)
        q = rg.poisson(L_) if np.isinf(sz) else rg.negative_binomial(sz, sz / (sz + L_))
        P[:, h] = q
        L_ = np.exp(np.clip(v[0] + v[1] * np.log(q + 1) + v[2] * np.log(L_), -20, 16)) if lg else v[0] + v[1] * q + v[2] * L_
    pt = [_tab(["ω", "α, past count", "β, past mean"] + (["Size of the negative binomial"] if np.isfinite(sz) else []), list(v) + ([sz] if np.isfinite(sz) else []), note=f"Log likelihood {-r.fun:.2f}; variance over mean of the series {y.var() / max(y.mean(), 1e-9):.2f}."), ("lines", {"Series": y, "Conditional mean": l[:-1]}, "Conditional mean", "")]
    return Fc(P.mean(0), paths=P, fit=l[:-1], k=len(r.x), label=f"INGARCH, {'negative binomial' if o['dist'] == 'nb' else 'Poisson'}", parts=pt, ll=-r.fun)


# ==================================================================== diffusions
@method("sde", "Diffusion models: Brownian, Ornstein-Uhlenbeck, CIR, jumps", "adv2", [S("mod", "Process", {"gbm": "Geometric Brownian motion", "ou": "Ornstein-Uhlenbeck (Vasicek)", "cir": "Cox-Ingersoll-Ross", "ckls": "CKLS, free elasticity", "jump": "Merton jump diffusion"}), I("sim", "Simulated futures", 4000, 500, 50000, quick=1000, deep=20000, step=500)], ref="Vasicek (1977); Cox, Ingersoll and Ross (1985); Merton (1976); Chan et al. (1992)", pk="yuima, sde, Sim.DiffProc", desc="Continuous-time processes for prices, interest rates and commodities", when="Prices (GBM, jumps); interest rates, spreads, commodity prices that return to a mean (OU, CIR).",
        steps=["Maximum likelihood for the chosen process at the frequency of the data.", "Simulate the process.", "Mean and quantiles of the paths."], eq="dX = κ(θ − X)dt + σX^γ dW", can=dict(vol=1), sens=("mod", ["gbm", "ou"]), minn=20)
def f_sde(y, H, d, o):
    n, N, rg, k = len(y), int(o["sim"]), d.rng(), o["mod"]
    if k in ("gbm", "jump", "cir", "ckls") and (y <= 0).any():
        raise ModelError("This process needs positive values. Choose Ornstein-Uhlenbeck.")
    if k in ("gbm", "jump"):
        r = np.diff(np.log(y))
        mu, s = r.mean(), r.std(ddof=1)
        if k == "gbm":
            P = np.exp(np.log(y[-1]) + np.cumsum(rg.normal(mu, s, (N, H)), 1))
            pt = [_tab(["Drift per period", "Volatility per period"], [mu + s * s / 2, s])]
            return Fc(P.mean(0), paths=P, fit=np.r_[np.nan, y[:-1] * np.exp(mu + s * s / 2)], k=2, label="geometric Brownian motion", parts=pt)

        def nll(v):
            m, s1, l, mj, sj = v[0], np.exp(v[1]), np.exp(np.clip(v[2], -9, 1.5)), v[3], np.exp(v[4])
            f = sum(stats.poisson.pmf(j, l) * stats.norm.pdf(r, m + j * mj, np.sqrt(s1 ** 2 + j * sj ** 2)) for j in range(8))
            return -np.log(np.maximum(f, 1e-300)).sum()
        q = min((optimize.minimize(nll, [np.median(r), np.log(s * .7), g, 0, np.log(2 * s)], method="Nelder-Mead", options=dict(maxiter=2500)) for g in (-3., -1.)), key=lambda q: q.fun)
        m, s1, l, mj, sj = q.x[0], np.exp(q.x[1]), np.exp(np.clip(q.x[2], -9, 1.5)), q.x[3], np.exp(q.x[4])
        J = rg.poisson(l, (N, H))
        P = np.exp(np.log(y[-1]) + np.cumsum(rg.normal(m + J * mj, np.sqrt(s1 ** 2 + J * sj ** 2)), 1))
        g = stats.norm.logpdf(r, m, s1)
        pj = 1 - np.exp(-l) * np.exp(g) / np.exp(-np.array([0])) / np.maximum(sum(stats.poisson.pmf(j, l) * stats.norm.pdf(r, m + j * mj, np.sqrt(s1 ** 2 + j * sj ** 2)) for j in range(8)), 1e-300)
        pt = [_tab(["Drift", "Volatility without jumps", "Jumps per period", "Mean size of a jump", "Spread of the jumps"], [m, s1, l, mj, sj]), ("lines", {"Probability of a jump": np.r_[np.nan, pj]}, "Probability of a jump in each period", "")]
        return Fc(P.mean(0), paths=P, fit=np.r_[np.nan, y[:-1] * np.exp(r.mean() + s * s / 2)], k=5, label="jump diffusion", parts=pt, ll=-q.fun)
    x, z = y[:-1], y[1:]
    g = 0. if k == "ou" else .5
    if k in ("ou",):
        b, a = np.polyfit(x, z, 1)
        b = float(np.clip(b, 1e-6, .9999))
        th, ka = a / (1 - b), -np.log(b)
        a = (z - b * x).mean()
        th = a / (1 - b)
        e = z - a - b * x
        s = e.std(ddof=2)
        P = np.empty((N, H))
        v = np.full(N, y[-1])
        for h in range(H):
            v = a + b * v + rg.normal(0, s, N)
            P[:, h] = v
        vals = [ka, th, s * np.sqrt(2 * ka / (1 - b * b)), np.log(2) / ka]
        fit = np.r_[np.nan, a + b * x]
    else:
        m0 = y.mean()

        def nll(v):
            ka, th, s, ga = np.exp(np.clip(v[0], -9, 1)), m0 * np.exp(np.clip(v[1], -4, 4)), np.exp(v[2]), .5 if k == "cir" else np.clip(v[3], 0, 2)
            sd = s * (x / m0) ** ga
            return (np.log(sd) + .5 * ((z - x - ka * (th - x)) / sd) ** 2).sum()
        q = optimize.minimize(nll, [-3., 0., np.log(np.diff(y).std())] + ([.5] if k == "ckls" else []), method="Nelder-Mead", options=dict(maxiter=3000))
        ka, th, s, g = np.exp(np.clip(q.x[0], -9, 1)), m0 * np.exp(np.clip(q.x[1], -4, 4)), np.exp(q.x[2]), .5 if k == "cir" else np.clip(q.x[3], 0, 2)
        P = np.empty((N, H))
        v = np.full(N, y[-1])
        for h in range(H):
            v = np.maximum(v + ka * (th - v) + s * (np.maximum(v, 1e-12) / m0) ** g * rg.standard_normal(N), 1e-9 * m0)
            P[:, h] = v
        vals = [ka, th, s * m0 ** -g, np.log(2) / ka]
        fit = np.r_[np.nan, x + ka * (th - x)]
    pt = [_tab(["κ, speed of return", "θ, long-run mean", "σ", "Half life, periods"] + (["γ, elasticity"] if k == "ckls" else []), vals + ([g] if k == "ckls" else []))]
    return Fc(P.mean(0), paths=P, fit=fit, k=3 + (k == "ckls"), label={"ou": "Ornstein-Uhlenbeck", "cir": "CIR", "ckls": "CKLS"}[k], parts=pt)


# ==================================================================== volatility: mean and variance
GM = {"garch": "GARCH", "arch": "ARCH", "igarch": "IGARCH", "egarch": "EGARCH", "gjr": "GJR-GARCH", "tgarch": "TGARCH", "aparch": "APARCH", "ngarch": "NGARCH", "avgarch": "Absolute value GARCH", "nagarch": "NAGARCH", "csgarch": "Component GARCH", "figarch": "FIGARCH", "hygarch": "HYGARCH", "fiaparch": "FIAPARCH"}
from .garch import DIST as DI


@method("garch", "ARMA with GARCH errors", "vol", [S("model", "Variance model", GM), S("dist", "Distribution", DI, "std"), I("p", "ARCH order", 1, 1, 3), I("q", "GARCH order", 1, 0, 3), I("ar", "AR lags in the mean", 1, 0, 6), I("ma", "MA lags in the mean", 0, 0, 3), S("ret", "The series enters as", {"log": "Growth rates (changes of logs)", "dif": "Changes", "lev": "It is"}), I("sim", "Simulated futures", 2000, 500, 20000, quick=1000, deep=10000, step=500)], ref="Engle (1982); Bollerslev (1986); Nelson (1991); Glosten, Jagannathan and Runkle (1993)", pk="rugarch, fGarch; arch; Stata arch", desc="Forecast of the series with bands that widen and shrink with volatility; fourteen variance models", when="Daily, weekly or monthly prices and returns, where calm and turbulent periods alternate.",
        steps=["Turn prices into growth rates.", "Estimate mean and variance together by maximum likelihood.", "Simulate both; bring the growth rates back to the level."], eq="σ²_t = ω + α ε²_{t−1} + β σ²_{t−1}", can=dict(vol=1, nonlin=1), minn=80, sens=("model", ["garch", "egarch", "gjr"]), slow=1)
def f_garch(y, H, d, o):
    from .garch import Garch
    k = o["ret"]
    if k == "log" and (y <= 0).any():
        raise ModelError("Growth rates need positive values. Choose changes, or the series as it is.")
    r = 100 * np.diff(np.log(y)) if k == "log" else np.diff(y) if k == "dif" else y
    sc = r.std() if k != "log" else 1.
    m = Garch(r / sc, "garch" if o["model"] == "arch" else o["model"], o["dist"], o["p"], 0 if o["model"] == "arch" else o["q"], o["ar"], o["ma"]).fit()
    Y, V = m.forecast(H, int(o["sim"]), d.seed)
    Y, V = Y * sc, V * sc ** 2
    fr = (r / sc - m.e) * sc
    if k == "log":
        P, fit = y[-1] * np.exp(np.cumsum(Y, 1) / 100), np.r_[np.nan, y[:-1] * np.exp(fr / 100)]
    elif k == "dif":
        P, fit = y[-1] + np.cumsum(Y, 1), np.r_[np.nan, y[:-1] + fr]
    else:
        P, fit = Y, fr
    vol = np.sqrt(m.h) * sc
    pt = []
    if d.show:
        nm = list(getattr(m, "names", [])) or [f"Coefficient {i + 1}" for i in range(len(m.b))]
        se = np.asarray(getattr(m, "se", np.full(len(m.b), np.nan)), float)
        pt = [("coef", nm, np.asarray(m.b, float), se if len(se) == len(m.b) else np.full(len(m.b), np.nan), "Coefficients", ""), ("lines", {"Volatility": np.r_[np.full(len(y) - len(vol), np.nan), vol]}, "Volatility through time", "Percent per period." if k == "log" else ""),
              ("fan", {"Volatility": np.sqrt(V.mean(0)), "Long-run volatility": np.full(H, np.sqrt(np.mean(m.h)) * sc)}, "Volatility in the coming periods", "")]
    return Fc(P.mean(0), paths=P, fit=fit, k=len(m.b), label=f"{GM[o['model']]}({o['p']},{o['q']}), {DI[o['dist']]}", parts=pt)
