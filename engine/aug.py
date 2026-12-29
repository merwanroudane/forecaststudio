"""Augmented ARDL: the test on long-run coefficients, published values of Stewart (2025), ARCH errors, power by sample size."""
import os
import numpy as np
from numba import njit, prange
from scipy import optimize, stats
from . import ardl as A
from .base import ModelError
from .lsq import LS

TAB = None
GRID = (30, 40, 50, 60, 70, 80, 90, 100, 200, 500, 1000, 10000)


def stewart(case, k, n):
    """5% bounds of the F test on the lagged regressors in cases II and IV, interpolated in 1/T. None when not published."""
    global TAB
    if case not in (2, 4) or not 1 <= k <= 12 or n < 30:
        return None
    if TAB is None:
        z = np.load(os.path.join(os.path.dirname(__file__), "tables", "stewart.npz"))
        TAB = {a: z[a] for a in z.files}
    x = 1 / np.array(GRID, float)
    return np.array([np.interp(1 / n, x[::-1], TAB[f"st{case}{u}"][k - 1][::-1]) for u in (0, 1)])


def ftheta(M):
    """Stewart (2025), equation 8: the restriction of the F test on the regressors written on the long-run coefficients, with F critical values."""
    g, ix = M.ls, M.ix + M.ir
    th = -g.b[ix] / g.b[0]
    J = np.zeros((len(ix), g.k))
    for a, i in enumerate(ix):
        J[a, i], J[a, 0] = -1 / g.b[0], g.b[i] / g.b[0] ** 2

    def f(rows):
        v = J[rows] @ g.V @ J[rows].T
        w = float(th[rows] @ np.linalg.solve(v, th[rows]))
        return dict(F=w / len(rows), df=len(rows), p=float(stats.f.sf(w / len(rows), len(rows), g.df)))
    a = f(list(range(len(ix))))
    b = f(list(range(M.m))) if M.ir else None               # cases II and IV: is it only the constant or the trend?
    return a, b


def three_arch(M, q=1):
    """The three tests with ARCH(q) errors: maximum likelihood, covariance of Bollerslev and Wooldridge (1992). Before the sample the squared errors take their mean."""
    g = M.res
    H = getattr(M.ls, "H", None)
    n, k = M.n, g.k
    s = np.maximum(np.abs(g.Z).max(0), 1e-300)
    Z, d = g.Z / s, M.d
    s0 = g.ssr / n

    def lagz(v, j, fill):
        o = np.empty_like(v)
        o[:j], o[j:] = fill, v[:-j]
        return o

    def parts(th):
        e = d - Z @ th[:k]
        a = np.exp(np.clip(th[k:], -30, 30))
        E = np.column_stack([lagz(e ** 2, j, s0) for j in range(1, q + 1)])
        return e, a, E, a[0] + E @ a[1:]

    def nll(th):
        e, a, E, h = parts(th)
        if not np.isfinite(h).all() or a[1:].sum() > 5:
            return 1e10
        return .5 * float(np.sum(np.log(h) + e ** 2 / h))

    def scores(th):
        e, a, E, h = parts(th)
        u = e ** 2 / h - 1
        dh = -2 * sum(a[j] * lagz(e[:, None] * Z, j, 0.) for j in range(1, q + 1))
        G1 = Z * (e / h)[:, None] + .5 * dh * (u / h)[:, None]
        da = np.column_stack([np.ones(n), E]) * a
        return np.column_stack([G1, .5 * da * (u / h)[:, None]]), dh, h, da
    best = None
    for w in (.3, .05):
        x0 = np.r_[g.b * s, np.log(s0 * (1 - w)), np.log(np.full(q, w / q))]
        r = optimize.minimize(nll, x0, jac=lambda t: -scores(t)[0].sum(0), method="BFGS", options=dict(maxiter=500))
        if best is None or r.fun < best.fun:
            best = r
    r = best
    if not np.isfinite(r.fun) or r.fun >= 1e10:
        raise ModelError("The likelihood with ARCH errors did not converge.")
    S, dh, h, da = scores(r.x)
    w = 1e-5 * np.maximum(np.abs(r.x), 1e-2)
    I = -np.stack([(scores(r.x + v)[0].sum(0) - scores(r.x - v)[0].sum(0)) / (2 * v.max()) for v in np.diag(w)])  # observed second derivatives
    Ii = np.linalg.pinv((I + I.T) / 2)
    V = Ii @ (S.T @ S) @ Ii
    b, V = r.x[:k] / s, V[:k, :k] / np.outer(s, s)
    if H is not None:
        b, V = H @ b, H @ V @ H.T

    def W(ix):
        v = b[ix]
        return float(v @ np.linalg.pinv(V[np.ix_(ix, ix)], rcond=1e-10) @ v) / len(ix)
    al = [0] + M.ix + M.ir
    return dict(F=W(al), t=float(b[0] / np.sqrt(V[0, 0])), Fx=W(al[1:]) if len(al) > 1 else np.nan, b=b, V=V, se=np.sqrt(np.maximum(np.diag(V), 0)), arch=np.exp(r.x[k:]), h=h, e=parts(r.x)[0], ll=float(-r.fun - n / 2 * np.log(2 * np.pi)))


# ================================================================ power
def _xfit(x0, trend):
    """An autoregression for one regressor, in levels when an ADF test rejects at 5%, in changes otherwise."""
    from .nk import _adf, _adfsel
    L = _adfsel(x0, 4, 1 + trend)
    dif = not _adf(x0, L, 1 + trend, L + 1)[0] < -2.86 - .55 * trend
    x = np.diff(x0) if dif else x0
    best = (np.inf,)
    n = len(x) - 4
    for r in range(5):
        W = np.column_stack([np.ones(n)] + [np.arange(5, len(x) + 1.)] * (trend and not dif) + [x[4 - j:len(x) - j] for j in range(1, r + 1)])
        b = np.linalg.lstsq(W, x[4:], rcond=None)[0]
        e = x[4:] - W @ b
        ic = n * np.log(e @ e / n) + np.log(n) * W.shape[1]
        if ic < best[0]:
            best = ic, r, b, e * np.sqrt(n / (n - W.shape[1]))
    return dict(dif=dif, r=best[1], b=best[2], e=best[3], tr=bool(trend and not dif), mean=float(x0.mean()), first=float(x0[0]))


@njit(parallel=True, cache=True)
def _powloop(T, burn, case, p, q, start, b, u, XE, xc, xt, xph, xr, xdif, xm, x1, reps, seed):
    k, n = len(q), T + burn
    out = np.full((reps, 4), np.nan)
    F = np.zeros((T, 0))
    e = 1 if case in (2, 4) else 0
    for g in prange(reps):
        np.random.seed(seed + g)
        X = np.empty((n, k))
        ix = np.random.randint(0, XE.shape[0], n)
        for j in range(k):
            for t in range(n):
                v = xc[j] + xt[j] * (t + 1 - burn) + XE[ix[t], j]
                for l in range(1, xr[j] + 1):
                    v += xph[j, l - 1] * (X[t - l, j] if t >= l else (0. if xdif[j] else xm[j]))
                X[t, j] = v
            if xdif[j]:
                X[:, j] = np.cumsum(X[:, j])
                X[:, j] += x1[j] - X[burn, j]
        y = np.zeros(n)
        for t in range(n):
            c = 1 + k
            v = u[np.random.randint(0, len(u))]
            d = 0.
            if case >= 4:
                d += b[c] * (t + 1 - burn)
                c += 1
            if case >= 2:
                d += b[c]
                c += 1
            if t == 0:
                s = d
                for j in range(k):
                    s += b[1 + j] * X[0, j]
                y[0] = -s / b[0]
                continue
            v += d + b[0] * y[t - 1]
            for j in range(k):
                v += b[1 + j] * (X[t - 1, j] if q[j] else X[t, j])
            for l in range(1, p):
                if t - l - 1 >= 0:
                    v += b[c] * (y[t - l] - y[t - l - 1])
                c += 1
            for j in range(k):
                for l in range(q[j]):
                    if t - l - 1 >= 0:
                        v += b[c] * (X[t - l, j] - X[t - l - 1, j])
                    c += 1
            y[t] = y[t - 1] + v
        ys, W = y[burn:].copy(), X[burn:].copy()
        Z, d_ = A.design(ys, W, F, case, p, q, start, 0)
        P, ok = A._inv(Z.T @ Z)
        if not ok:
            continue
        a = P @ (Z.T @ d_)
        r = d_ - Z @ a
        s2 = r @ r / (len(d_) - len(a))
        al = np.arange(1 + k + e)
        out[g, 0], out[g, 1], out[g, 2] = A._fstat(P, a, s2, al), a[0] / np.sqrt(s2 * P[0, 0]), A._fstat(P, a, s2, al[1:])
        m = k + e
        J = np.zeros((m, len(a)))
        th = np.empty(m)
        for i in range(m):
            J[i, 1 + i], J[i, 0] = -1 / a[0], a[1 + i] / a[0] ** 2
            th[i] = -a[1 + i] / a[0]
        out[g, 3] = th @ np.linalg.solve(J @ P @ J.T * s2, th) / m
    return out


def power(M, obs=None, speeds=None, reps=1000, cvreps=5000, seed=1, noeq=False, cb=None):
    """How often the tests reject at 5% in samples made from the estimated model, by sample size and adjustment speed. noeq: y is stationary and
    not related to the regressors, so the first two tests should reject and the third should not."""
    if any(r["lo"] > -1e299 or r["hi"] < 1e299 for r in M.regs):
        raise ModelError("The power is simulated for models without split variables.")
    g, k, tr = M.ls, M.m, M.case >= 4
    b = g.b[[i for i in range(g.k) if i not in M.lf]].copy()
    if M.lf and M.case >= 2:                                # fixed regressors at their mean, inside the constant
        b[1 + k + (M.case >= 4)] += float(M.F[M.start:].mean(0) @ g.b[M.lf])
    u = (g.e - g.e.mean()) * np.sqrt(g.n / g.df)
    S = [_xfit(M.W[:, j], tr) for j in range(k)]
    n = min(len(s["e"]) for s in S)
    XE = np.column_stack([s["e"][-n:] for s in S])
    xc = np.array([s["b"][0] for s in S])
    xt = np.array([s["b"][1] if s["tr"] else 0. for s in S])
    ph = np.zeros((k, 4))
    for j, s in enumerate(S):
        ph[j, :s["r"]] = s["b"][1 + s["tr"]:]
    R = []
    obs = obs or [M.n, 2 * M.n, 4 * M.n]
    speeds = speeds or [float(b[0])]
    for i, T in enumerate(obs):
        cv = A.simbounds(T, k, M.case, None, cvreps, seed)
        F, t, Fx = (A.simcv(cv, c, (5,))[0] for c in range(3))
        for ph0 in speeds:
            if not -2 < ph0 < 0:
                raise ModelError("The adjustment speeds must lie between -2 and 0.")
            c = b.copy()
            w = [0] + M.ix + ([1 + k] if M.case >= 4 else []) + ([1 + k + (M.case >= 4)] if M.case >= 2 else [])
            c[w] = b[w] * ph0 / b[0]
            if noeq:
                c[M.ix] = 0
                c[1 + k + (M.case >= 4) + (M.case >= 2) + M.p - 1:] = 0
                if M.case >= 2:
                    c[1 + k + (M.case >= 4)] = 0. if M.case == 2 else -ph0 * M.y.mean()
                if M.case >= 4:
                    c[1 + k] = 0
            D = _powloop(T + M.start, 100, M.case, M.p, M.q, M.start, c, u, XE, xc, xt, ph, np.array([s["r"] for s in S]), np.array([s["dif"] for s in S]), np.array([s["mean"] for s in S]), np.array([s["first"] for s in S]), reps, seed * 7919)
            D = D[np.isfinite(D).all(1)]
            a, d, e = D[:, 0] > F[1], D[:, 1] < t[1], D[:, 2] > Fx[1]
            th = stats.f.sf(D[:, 3], k + len(M.ir), T - M.res.k) < .05
            R.append(dict(T=T, phi=ph0, F=a.mean(), t=d.mean(), Fxl=(D[:, 2] > Fx[0]).mean(), Fx=e.mean(), all=(a & d & e).mean(), th=th.mean(), thall=(a & d & th).mean(), n=len(D)))
        if cb:
            cb((i + 1) / len(obs))
    return R
