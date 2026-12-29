"""Relatives of the ARDL model: two-step asymmetric, quantile, quantile-on-quantile, wavelet, modal, trimmed, many controls,
moving windows, simulated paths."""
import numpy as np
from numba import njit, prange
from scipy import stats
from . import ardl as A
from .base import ModelError
from .lsq import LS, auxr2, diagnostics
from .qreg import rq


def lsqr(Z, y):
    s = np.maximum(np.abs(Z).max(0), 1e-300)
    return np.linalg.lstsq(Z / s, y, rcond=None)[0] / s


# ================================================================ two-step asymmetric ARDL
def twostep(y, X, regs, F, Fn, p, q, fm=True, bw=None, yname="y", case=3, pib=False):
    """Cho, Greenwood-Nimmo and Shin (2023): the long run by (fully modified) least squares, then the short run. One split variable without a
    trend: on the positive part and the variable itself; several, or with a trend: on the positive parts without their trend."""
    W = A.psum(np.ascontiguousarray(X), np.array([r["src"] for r in regs], np.int64), np.array([r["lo"] for r in regs], float), np.array([r["hi"] for r in regs], float))
    asym = [j for j, r in enumerate(regs) if r["lo"] == 0]
    neg = {j: next(i for i, r in enumerate(regs) if r["src"] == regs[j]["src"] and r["hi"] == 0) for j in asym}
    lin = [j for j, r in enumerate(regs) if r["lo"] < -1e299 and r["hi"] > 1e299]
    if not asym or len(asym) * 2 + len(lin) != len(regs):
        raise ModelError("The two-step estimator splits variables at zero only. Choose at least one variable with positive and negative parts, and no other thresholds.")
    if case not in (3, 5):
        raise ModelError("The two-step estimator exists for case III (constant) and case V (constant and trend).")
    P, N, Z = W[1:, asym], W[1:, [neg[j] for j in asym]], W[1:, lin]
    F = np.zeros((len(y), 0)) if F is None else F
    x, yy = P + N, np.asarray(y, float)[1:]
    T, k, l, f = len(yy), len(asym), len(lin), F.shape[1]
    t = np.arange(1, T + 1.)
    mu = t @ P / (t @ t)
    tr = case == 5
    one = k == 1 and not tr
    Q0 = np.column_stack([np.ones(T), P if one else t, F[1:]])
    D = np.column_stack([x, Z] if one else [P - np.outer(t, mu), x, Z])
    R = np.column_stack([Q0, D])
    c0 = Q0.shape[1]
    s = np.abs(R).max(0)
    if (s == 0).any() or np.linalg.matrix_rank(R / s, 1e-10) < R.shape[1]:
        raise ModelError("The long-run regression of the first step has terms that repeat each other. Leave out one of the fixed regressors.")
    Ri = np.linalg.inv((R / s).T @ (R / s)) / np.outer(s, s)
    r = Ri @ (R.T @ yy)
    u = yy - R @ r
    if fm:
        dW = np.diff(W, axis=0)
        d = [dW[:, asym] + dW[:, [neg[j] for j in asym]], dW[:, lin]]
        d = np.column_stack(d if one else [dW[:, asym] - mu] + d)
        G = np.column_stack([d, u])
        L = int(np.floor(T ** .25)) if bw is None else int(bw)
        S = G.T @ G / T
        Pi = S.copy()
        for j in range(1, L + 1):
            g, w = G[:-j].T @ G[j:] / T, 1 - j / (L + 1)
            S = S + w * (g + g.T)
            Pi = Pi + (w if pib else 1) * g
        n = d.shape[1]
        a = np.linalg.solve(S[:n, :n], S[:n, n])
        nu = Pi[:n, n] - Pi[:n, :n] @ a
        r = Ri @ (R.T @ (yy - d @ a) - T * np.r_[np.zeros(c0), nu])
        u = yy - R @ r
        tau2 = float(S[n, n] - S[n, :n] @ a)
    else:
        tau2 = float(u @ u / T)
    J = np.zeros((2 * k + l + tr, len(r)))
    for i in range(k):
        if one:
            J[0, 1] = J[0, c0] = J[1, c0] = 1
        else:
            J[2 * i, c0 + i] = J[2 * i, c0 + k + i] = J[2 * i + 1, c0 + k + i] = 1
            if tr:
                J[-1, c0 + i] = -mu[i]
    J[range(2 * k, 2 * k + l), range(len(r) - l, len(r))] = 1
    if tr:
        J[-1, 1] = 1
    b, V = J @ r, tau2 * J @ Ri @ J.T
    order = [j for i in asym for j in (i, neg[i])] + lin
    sl = 0. if one else r[1] - mu @ r[c0:c0 + k]
    e = np.asarray(y, float) - r[0] - W[:, order] @ b[:len(order)] - sl * np.arange(len(y)) - (F @ r[2:c0] if f else 0)
    lr = []
    for i, nm in enumerate([regs[j]["name"] for j in order] + ["Trend"] * tr):
        se = np.sqrt(V[i, i])
        lr.append(dict(name=nm, b=b[i], se=se, t=b[i] / se, p=2 * stats.norm.sf(abs(b[i] / se)), lo=b[i] - 1.96 * se, hi=b[i] + 1.96 * se))
    # second step: error correction with the estimated equilibrium error
    y = np.asarray(y, float)
    st = max(p, int(np.max(q, initial=1)), 1)
    n = np.arange(st, len(y))
    C, nm = [e[n - 1]], ["ECT(-1)"]
    for i in range(1, p):
        C.append(y[n - i] - y[n - i - 1])
        nm.append(f"Δ{yname}(-{i})")
    ix = []
    for j, rg in enumerate(regs):
        ix.append(range(len(C), len(C) + max(int(q[j]), 1)))
        for i in range(max(int(q[j]), 1)):
            C.append(W[n - i, j] - W[n - i - 1, j])
            nm.append(f"Δ{rg['name']}" + (f"(-{i})" if i else ""))
    C.append(np.ones(len(n)))
    nm.append("Constant")
    for j in range(0 if F is None else F.shape[1]):
        C.append(F[n, j])
        nm.append(Fn[j])
    m2 = LS(y[n] - y[n - 1], np.column_stack(C), nm)
    wt = []
    for i, j in enumerate(asym):
        v = np.zeros(len(b))
        v[2 * i], v[2 * i + 1] = 1, -1
        w = (v @ b) ** 2 / (v @ V @ v)
        wt.append(dict(Variable=regs[j]["var"], Null="Long run: same coefficients", chi2=float(w), df=1, p=float(stats.chi2.sf(w, 1))))
        for lab, take in (("Short run: same sum of the coefficients", None), ("Short run: same effect in the first period", 1)):
            v = np.zeros(m2.k)
            v[list(ix[j])[:take]] = 1
            v[list(ix[neg[j]])[:take]] = -1
            w = m2.wald(v)
            wt.append(dict(Variable=regs[j]["var"], Null=lab, chi2=w["chi2"], df=1, p=w["pchi"]))
    return dict(lr=lr, sr=m2, ect=e, wald=wt, const=float(r[0]), tau2=tau2, V=V)


# ================================================================ quantile ARDL
def hs(n, tau, level=.95):
    z = stats.norm.ppf(tau)
    f = stats.norm.pdf(z)
    return n ** (-1 / 3) * stats.norm.ppf(.5 + level / 2) ** (2 / 3) * (1.5 * f * f / (2 * z * z + 1)) ** (1 / 3)


def bof(n, tau):
    z = stats.norm.ppf(tau)
    return (4.5 * stats.norm.pdf(z) ** 4 / (n * (2 * z * z + 1) ** 2)) ** .2


def qrs(y, Z, taus):
    s = np.maximum(np.abs(Z).max(0), 1e-300)
    Q = np.ascontiguousarray(Z / s)
    return np.array([rq(Q, y, float(t)) / s for t in taus])


class QFit:
    """Quantile regressions of one ARDL design at several quantiles, with the covariance across quantiles.
    vce: 'iid', 'robust', 'hac' (kernel density at zero) or a matrix of bootstrap draws."""

    def __init__(self, M, taus, vce="iid", bw=None):
        self.M, self.taus = M, np.asarray(taus, float)
        y, Z = M.d, M.Z
        n, K = Z.shape
        self.B = qrs(y, Z, taus)
        U = y[:, None] - Z @ self.B.T
        S = len(taus)
        s = np.abs(Z).max(0)
        Q = Z / s
        Di = np.linalg.inv(Q.T @ Q / n)
        h = np.array([bof(M.T, t) for t in taus])
        sd = np.minimum(U.std(0, ddof=1), np.subtract(*np.quantile(U, (.75, .25), axis=0)) / 1.349)
        self.f = np.array([np.mean(stats.norm.pdf(U[:, i] / (h[i] * sd[i]))) / (h[i] * sd[i]) for i in range(S)])
        psi = self.taus - (U < 0)
        V = np.zeros((S * K, S * K))
        L = 0 if vce != "hac" else max(1, int(4 * (n / 100) ** (2 / 9))) if bw is None else bw
        for i in range(S):
            for j in range(i, S):
                if vce == "iid":
                    C = (min(taus[i], taus[j]) - taus[i] * taus[j]) * Di
                else:
                    a, b = Q * psi[:, [i]], Q * psi[:, [j]]
                    G = a.T @ b / n
                    for l in range(1, L + 1):
                        G = G + (1 - l / (L + 1)) * (a[l:].T @ b[:-l] + a[:-l].T @ b[l:]) / n
                    C = Di @ G @ Di
                C = C / (self.f[i] * self.f[j] * n) / np.outer(s, s)
                V[i * K:i * K + K, j * K:j * K + K] = C
                V[j * K:j * K + K, i * K:i * K + K] = C.T
        self.V, self.K, self.S, self.n = V, K, S, n
        self.U = U
        rho = lambda e, t: np.sum(e * (t - (e < 0)))
        self.R1 = np.array([1 - rho(U[:, i], t) / rho(y - np.quantile(y, t), t) for i, t in enumerate(taus)])

    def lr(self):
        """Long-run coefficients at each quantile (S, m), and their joint covariance."""
        K, S, m = self.K, self.S, self.M.m
        b = np.array([-self.B[i, 1:1 + m] / self.B[i, 0] for i in range(S)])
        G = np.zeros((S * m, S * K))
        for i in range(S):
            for j in range(m):
                G[i * m + j, i * K + 1 + j] = -1 / self.B[i, 0]
                G[i * m + j, i * K] = self.B[i, 1 + j] / self.B[i, 0] ** 2
        return b, G @ self.V @ G.T

    def take(self, w):
        """Linear combination w'b at every quantile and its covariance."""
        w = np.asarray(w, float)
        G = np.kron(np.eye(self.S), w)
        return self.B @ w, G @ self.V @ G.T


def equal(b, V, idx=None):
    """Wald test that a quantity is the same at all (or the chosen) quantiles."""
    idx = list(range(len(b))) if idx is None else list(idx)
    b, V = np.asarray(b)[idx], V[np.ix_(idx, idx)]
    R = np.eye(len(b) - 1, len(b)) - np.eye(len(b) - 1, len(b), 1)
    d = R @ b
    W = float(d @ np.linalg.pinv(R @ V @ R.T) @ d)
    return W, len(d), float(stats.chi2.sf(W, len(d)))


def zero(b, V):
    b = np.asarray(b)
    W = float(b @ np.linalg.pinv(V) @ b)
    return W, len(b), float(stats.chi2.sf(W, len(b)))


@njit(cache=True)
def _path(y, X, src, lo, hi, case, p, q, start, F, b, u, ix, mode, C, E, L):
    """One artificial sample under a restricted equation b."""
    T, r = X.shape
    m = len(src)
    ys, Xs = y.copy(), X.copy()
    if mode:
        for t in range(start, T):
            for a in range(r):
                v = C[a, 0] + E[ix[t - start], a]
                for l in range(1, L + 1):
                    for c in range(r):
                        v += C[a, 1 + (l - 1) * r + c] * (Xs[t - l, c] - Xs[t - l - 1, c])
                Xs[t, a] = Xs[t - 1, a] + v
    W = A.psum(Xs, src, lo, hi)
    for t in range(start, T):
        v = b[0] * ys[t - 1] + u[ix[t - start]]
        for j in range(m):
            v += b[1 + j] * (W[t - 1, j] if q[j] else W[t, j])
        c = 1 + m
        if case >= 4:
            v += b[c] * (t + 1)
            c += 1
        if case >= 2:
            v += b[c]
            c += 1
        for l in range(1, p):
            v += b[c] * (ys[t - l] - ys[t - l - 1])
            c += 1
        for j in range(m):
            for l in range(q[j]):
                v += b[c] * (W[t - l, j] - W[t - l - 1, j])
                c += 1
        for j in range(F.shape[1]):
            v += b[c] * F[t, j]
            c += 1
        ys[t] = ys[t - 1] + v
    return ys, W


@njit(cache=True)
def _wq(Z, d, b, tau, h, ix):
    """Wald statistic (divided by its number of restrictions) and t statistic of the first coefficient, homoskedastic sandwich."""
    n = len(d)
    u = d - Z @ b
    sd = np.std(u)
    s = np.sort(u)
    i = (s[int(.75 * n)] - s[int(.25 * n)]) / 1.349
    sd = min(sd, i) if i > 0 else sd
    f = np.mean(np.exp(-.5 * (u / (h * sd)) ** 2)) / (np.sqrt(2 * np.pi) * h * sd)
    P, ok = A._inv(Z.T @ Z)
    if not ok:
        return np.nan, np.nan, np.nan
    s2 = tau * (1 - tau) / (f * f)
    return A._fstat(P, b, s2, ix), b[0] / np.sqrt(s2 * P[0, 0]), A._fstat(P, b, s2, ix[1:])


@njit(parallel=True, cache=True)
def _qboot(y, X, src, lo, hi, case, p, q, start, F, b, u, IX, mode, C, E, L, taus, h, ix):
    R = np.full((len(IX), len(taus), 3), np.nan)
    for g in prange(len(IX)):
        ys, W = _path(y, X, src, lo, hi, case, p, q, start, F, b, u, IX[g], mode, C, E, L)
        Z, d = A.design(ys, W, F, case, p, q, start)
        s = np.empty(Z.shape[1])
        for j in range(Z.shape[1]):
            s[j] = max(np.abs(Z[:, j]).max(), 1e-300)
        Z = Z / s
        for i in range(len(taus)):
            R[g, i] = np.array(_wq(Z, d, rq(Z, d, taus[i]), taus[i], h[i], ix))
    return R


def qbounds(M, taus, reps=299, seed=1, cb=None):
    """Bounds tests at each quantile: Wald test on the levels, t test on y(-1), Wald test on the regressors; bootstrap under no relation in levels."""
    ix = np.array([0] + M.ix + M.ir, np.int64)
    s = np.abs(M.Z).max(0)
    Z = np.ascontiguousarray(M.Z / s)
    h = np.array([bof(M.T, t) for t in taus])
    O = np.array([_wq(Z, M.d, rq(Z, M.d, float(t)), float(t), h[i], ix) for i, t in enumerate(taus)])
    ke = [i for i in range(M.ls.k) if i not in ix]
    b = np.zeros(M.ls.k)
    if ke:
        b[ke] = lsqr(M.Z[:, ke], M.d)
    u = M.d - M.Z @ b
    u = (u - u.mean()) * np.sqrt(M.n / (M.n - len(ke)))
    r, L, t = M.X.shape[1], min(max(M.p - 1, 1), M.start - 1), np.arange(M.start, M.T)
    dX = np.vstack([np.zeros(r), np.diff(M.X, axis=0)])
    Q = np.column_stack([np.ones(len(t))] + [dX[t - l] for l in range(1, L + 1)])
    C = np.array([lsqr(Q, dX[t, a]) for a in range(r)]).reshape(r, -1)
    E = dX[t] - Q @ C.T
    rng, D = np.random.default_rng(seed), []
    IX = rng.integers(0, M.n, (reps, M.n))
    step = 60
    for a in range(0, reps, step):
        D.append(_qboot(M.y, M.X, M.src, M.lo, M.hi, M.case, M.p, M.q, M.start, M.F, b, u, IX[a:a + step], 1, np.ascontiguousarray(C), np.ascontiguousarray(E - E.mean(0)), L, np.asarray(taus, float), h, ix))
        if cb:
            cb(min(1., (a + step) / reps))
    D = np.concatenate(D)
    cv = np.array([[np.nanquantile(D[:, i, j], (.1, .05, .01) if j == 1 else (.9, .95, .99)) for j in range(3)] for i in range(len(taus))])
    pv = np.array([[(1 + np.nansum(D[:, i, j] <= O[i, j] if j == 1 else D[:, i, j] >= O[i, j])) / (1 + np.isfinite(D[:, i, j]).sum()) for j in range(3)] for i in range(len(taus))])
    return dict(stat=O, cv=cv, p=pv, draws=D)


BLOCKS = {"moving": "Moving blocks", "circular": "Circular blocks", "stationary": "Random blocks (stationary)"}


def blockix(n, reps, L, kind, rng):
    """Row numbers of bootstrap samples made of blocks."""
    if kind == "stationary":
        new = rng.random((reps, n)) < 1 / L
        new[:, 0] = True
        st, IX = rng.integers(0, n, (reps, n)), np.empty((reps, n), np.int64)
        IX[:, 0] = st[:, 0]
        for t in range(1, n):
            IX[:, t] = np.where(new[:, t], st[:, t], (IX[:, t - 1] + 1) % n)
        return IX
    m = int(np.ceil(n / L))
    st = rng.integers(0, n if kind == "circular" else n - L + 1, (reps, m))
    return ((st[:, :, None] + np.arange(L)) % n).reshape(reps, -1)[:, :n].astype(np.int64)


@njit(parallel=True, cache=True)
def _qblock(Z, d, IX, taus):
    R = np.full((len(IX), len(taus), Z.shape[1]), np.nan)
    for g in prange(len(IX)):
        Q, y = Z[IX[g]], d[IX[g]]
        if A._inv(Q.T @ Q)[1]:
            for i in range(len(taus)):
                R[g, i] = rq(Q, y, taus[i])
    return R


def qblock(M, taus, reps=399, L=0, kind="moving", seed=1, cb=None):
    """Block bootstrap of the periods of the equation: draws of the coefficients (reps, quantiles, K)."""
    s = np.abs(M.Z).max(0)
    L = int(L or max(2, round(M.n ** (1 / 3))))
    IX, D = blockix(M.n, reps, L, kind, np.random.default_rng(seed)), []
    for a in range(0, reps, 100):
        D.append(_qblock(np.ascontiguousarray(M.Z / s), M.d, IX[a:a + 100], np.asarray(taus, float)))
        if cb:
            cb(min(1., (a + 100) / reps))
    return np.concatenate(D) / s, L


def qdiag(M, Q, L=4):
    """Tests of the errors at each quantile. Score tests use ψ = τ - 1(u < 0), whose mean given the regressors is zero when the model is right."""
    n, R = M.n, []
    Z = M.Z / np.abs(M.Z).max(0)
    X = Z[:, np.ptp(Z, 0) > 0]
    g = np.linalg.qr(Z)[0]
    lag = lambda v, j: np.r_[np.zeros(j), v[:n - j]]

    def nr2(v, W):
        """LM form: the added columns W, cleaned of the regressors, against the scores v."""
        W = W - g @ (g.T @ W)
        s = np.sqrt((W ** 2).sum(0))
        W = W[:, s > 1e-9 * max(s.max(), 1e-300)]
        return float(v @ W @ np.linalg.pinv(W.T @ W) @ W.T @ v), W.shape[1]
    chi = lambda s, k: (float(s), float(stats.chi2.sf(s, k)))
    for i, t in enumerate(Q.taus):
        u = Q.U[:, i]
        psi = t - (u < 0)
        sc = t * (1 - t)
        a = {}
        s, k = nr2(psi, np.column_stack([lag(psi, j) for j in range(1, L + 1)]))
        a["Serial correlation of the hits, score"] = chi(s / sc, k)
        s, k = nr2(psi, np.column_stack([lag(np.abs(u) / np.std(u), j) for j in range(1, L + 1)]))
        a["Past absolute errors, score"] = chi(s / sc, k)
        f = M.Z @ Q.B[i]
        f = (f - f.mean()) / f.std()
        s, k = nr2(psi, np.column_stack([f ** 2, f ** 3]))
        a["Functional form, score (RESET)"] = chi(s / sc, k)
        S = np.cumsum(g * psi[:, None], 0)
        S = S - np.arange(1, n + 1)[:, None] / n * S[-1]
        q = float(np.abs(S).max() / np.sqrt(sc))
        a["Constant coefficients, subgradient (Qu 2008)"] = (q, float(1 - (1 - stats.kstwobign.sf(q)) ** g.shape[1]))
        c = u - u.mean()
        r = np.array([c[j:] @ c[:n - j] for j in range(1, L + 1)]) / (c @ c)
        a["Ljung-Box of the residuals"] = chi(n * (n + 2) * np.sum(r ** 2 / (n - np.arange(1, L + 1))), L)
        r2, k = auxr2(u ** 2, X)
        a["Breusch-Pagan, Koenker form"] = chi(n * r2, k)
        r2, k = auxr2(u[L:] ** 2, np.column_stack([u[L - j:n - j] ** 2 for j in range(1, L + 1)]))
        a["ARCH"] = chi((n - L) * r2, k)
        jb = stats.jarque_bera(u)
        a["Jarque-Bera"] = (float(jb.statistic), float(jb.pvalue))
        a["Share below the quantile"] = (float(np.mean(u < 0)), np.nan)
        R.append(a)
    return R


def qforecast(M, QL, H, Xf, Ff, reps=2000, seed=1, fixed=False):
    """Density forecast: in every period a quantile is drawn and the equation of that quantile makes the next value.
    fixed: one path for each quantile, which stays there in every period."""
    reps = len(QL.taus) if fixed else reps
    rng = np.random.default_rng(seed)
    X = np.vstack([M.X, Xf])
    W, F = A.psum(np.ascontiguousarray(X), M.src, M.lo, M.hi), np.vstack([M.F, Ff])
    Y = np.empty((M.T + H, reps))
    Y[:M.T] = M.y[:, None]
    for h in range(H):
        t = M.T + h
        b = QL.B[np.arange(reps) if fixed else rng.integers(0, len(QL.taus), reps)].T
        v = b[0] * Y[t - 1]
        for j in range(M.m):
            v = v + b[1 + j] * (W[t - 1, j] if M.q[j] else W[t, j])
        c = 1 + M.m
        if M.case >= 4:
            v, c = v + b[c] * (t + 1), c + 1
        if M.case >= 2:
            v, c = v + b[c], c + 1
        for l in range(1, M.p):
            v, c = v + b[c] * (Y[t - l] - Y[t - l - 1]), c + 1
        for j in range(M.m):
            for l in range(M.q[j]):
                v, c = v + b[c] * (W[t - l, j] - W[t - l - 1, j]), c + 1
        for j in range(F.shape[1]):
            v, c = v + b[c] * F[t, j], c + 1
        Y[t] = Y[t - 1] + v
    return Y[M.T:]


@njit(parallel=True, cache=True)
def _qroll(Z, d, taus, w):
    n, K = Z.shape
    R = np.full((n, len(taus), K), np.nan)
    for t in prange(w, n + 1):
        A_ = Z[t - w:t].copy()
        s = np.empty(K)
        for j in range(K):
            s[j] = max(np.abs(A_[:, j]).max(), 1e-300)
        A_ /= s
        for i in range(len(taus)):
            R[t - 1, i] = rq(A_, d[t - w:t], taus[i]) / s
    return R


def qrolling(M, taus, w):
    """Long-run coefficients and adjustment speed in moving windows: (period, quantile, 1 + m)."""
    R = _qroll(np.ascontiguousarray(M.Z), M.d, np.asarray(taus, float), int(w))
    O = np.empty(R.shape[:2] + (1 + M.m,))
    O[..., 0] = R[..., 0]
    with np.errstate(all="ignore"):
        O[..., 1:] = -R[..., 1:1 + M.m] / R[..., :1]
    return O


# ================================================================ quantile-on-quantile ARDL
@njit(parallel=True, cache=True)
def _qser(y, taus):
    n, S = len(y), len(taus)
    half = n // 2
    C = np.zeros((half + 1, S, 2))
    t = np.arange(1, n + 1.)
    for k in prange(1, half + 1):
        w = 2 * np.pi * k / n
        if 2 * k == n:
            X = np.ones((n, 2))
            X[:, 1] = np.cos(np.pi * t)
        else:
            X = np.ones((n, 3))
            X[:, 1], X[:, 2] = np.cos(w * t), np.sin(w * t)
        for j in range(S):
            b = rq(X, y, taus[j])
            C[k, j, 0] = b[1]
            if 2 * k != n:
                C[k, j, 1] = b[2]
    return C


def qser(y, taus):
    """Quantile series of Li (2026): the series rebuilt from trigonometric quantile regressions at every frequency."""
    n = len(y)
    s = y.std() or 1.
    C = _qser((y - np.median(y)) / s, np.asarray(taus, float)) * s
    h = np.arange(n)
    O = np.tile(np.quantile(y, taus), (n, 1))
    for k in range(1, n // 2 + 1):
        w = 2 * np.pi * k / n
        O += np.outer(np.cos(w * h), C[k, :, 0]) + np.outer(np.sin(w * h), C[k, :, 1])
    return O


def qqardl(y, x, taus, thetas, p=1, q=1, a=1, b=1, robust=False, eq="eq1", S=None, H=0, B=0, seed=1, diag=True, cb=None):
    """An ARDL model for every pair: quantile series of y at tau on quantile series of x at theta (Destek et al. 2025).
    S: the quantile series when they are known; H: periods of the cumulative multipliers; B: samples of the bootstrap bounds tests of each pair."""
    Y, X = S or (qser(y, taus), qser(x, thetas))
    sh = (len(thetas), len(taus))
    N = ("F", "t", "pF", "pt", "ect", "ectse", "lr", "lrse", "b1", "b1se", "sr", "srse", "r2", "bF", "bt")
    O, G_ = {k: np.full(sh, np.nan) for k in N}, {}
    O["mult"] = np.full(sh + (H + 1,), np.nan)
    for j in range(len(taus)):
        for i in range(len(thetas)):
            u, v = Y[:, j], X[:, i]
            mod = lambda p_, q_, c="ols": A.Model(u, v[:, None], [dict(name="x", src=0, lo=-A.BIG, hi=A.BIG, group=0)], 3, None, (), p_, [q_], None, c)
            M = mod(p, q, "hc1" if robust else "ols")
            l = M.longrun()[0]
            if eq == "eq1":
                t0 = max(a, b) + 1
                n = np.arange(t0, len(u))
                Z = np.column_stack([u[n - 1], v[n - 1], np.ones(len(n))] + [u[n - i_] - u[n - i_ - 1] for i_ in range(1, a + 1)] + [v[n - i_] - v[n - i_ - 1] for i_ in range(1, b + 1)])
                m = LS(u[n] - u[n - 1], Z)
                F, t, nb, sr = m.wald(m.pick([0, 1]))["F"], m.t[0], len(n), a + b
            else:
                s = mod(p, q).tests()
                F, t, nb, sr = s["F"], s["t"], M.n, M.sr
            g = M.ls
            val = dict(F=F, t=t, pF=A.ks("F", 3, 1, nb, sr, F)[1][1], pt=A.ks("t", 3, 1, nb, sr, t)[1][1], ect=g.b[0], ectse=g.se[0], lr=l["b"], lrse=l["se"], b1=g.b[M.ix[0]], b1se=g.se[M.ix[0]], r2=g.r2)
            if M.ldw[0]:
                val |= dict(sr=g.b[M.ldw[0][0]], srse=g.se[M.ldw[0][0]])
            for k in val:
                O[k][i, j] = val[k]
            if H and -2 < g.b[0] < 0:
                c = np.asarray(M.multipliers(H, b=g.b[:, None]))[0, :, 0]
                O["mult"][i, j] = c if np.isfinite(c).all() and np.abs(c).max() < 1e6 else np.nan
            if B:
                Mb = mod(p, q)
                s = Mb.tests()
                D = np.asarray(A.bootstrap(Mb, B, seed, "own", null="joint")["draws"], float)
                O["bF"][i, j] = (1 + (D[:, 0] >= s["F"]).sum()) / (1 + np.isfinite(D[:, 0]).sum())
                O["bt"][i, j] = (1 + (D[:, 1] <= s["t"]).sum()) / (1 + np.isfinite(D[:, 1]).sum())
            for w in diagnostics(g, 4) if diag else []:
                if np.isfinite(w["p"]):
                    G_.setdefault(w["Test"], np.full(sh, np.nan))[i, j] = w["p"]
            if cb:
                cb((j * sh[0] + i + 1) / (sh[0] * sh[1]))
    O["df"], O["n"], O["nb"], O["Y"], O["X"], O["diag"] = M.ls.df, M.n, nb, Y, X, G_
    return O


# ================================================================ wavelet denoising
def denoise(x, how="haar", J=0, soft=True, wavelet="db4"):
    """how 'haar': redundant one-sided Haar transform; 'dwt': decimated transform with another filter. Universal threshold of Donoho."""
    n = len(x)
    if how == "haar":
        Jm = int(np.floor(np.log2(n)))
        J = min(J or Jm, Jm)
        s, D = x.astype(float), []
        for j in range(J):
            i = np.maximum(np.arange(n) - 2 ** j, 0)
            c = .5 * (s[i] + s)
            D.append(s - c)
            s = c
    else:
        import pywt
        J = min(J or pywt.dwt_max_level(n, wavelet), pywt.dwt_max_level(n, wavelet)) or 1
        c = pywt.wavedec(x, wavelet, mode="symmetric", level=J)
        D = c[:0:-1]
    med = np.median(D[0])
    sig = np.median(np.abs(D[0] - med)) / .6745
    lam = sig * np.sqrt(2 * np.log(n))
    th = [np.sign(d) * np.maximum(np.abs(d) - lam, 0) if soft else d * (np.abs(d) >= lam) for d in D]
    if how == "haar":
        z = s + np.sum(th, 0)
    else:
        z = pywt.waverec([c[0]] + th[::-1], wavelet, mode="symmetric")[:n]
    keep = float(sum((d != 0).sum() for d in th) / sum(len(d) for d in th))
    return z, dict(sigma=float(sig), threshold=float(lam), levels=int(J), kept=keep, removed=float(np.var(x - z) / np.var(np.diff(x)) if np.var(np.diff(x)) else 0))


# ================================================================ modal ARDL
def modal(M, h=0., hc=1.6, starts=5, seed=1):
    """Coefficients at the conditional mode (Kemp and Santos Silva 2012; Jing and Cho 2026), by the modal EM algorithm with Newton steps."""
    y, Z = M.d, M.Z
    n, K = Z.shape
    m, s = Z.mean(0), Z.std(0, ddof=1)
    c = s < 1e-12 * (1 + np.abs(m))
    m, s = np.where(c, 0, m), np.where(c, 1, s)
    Q = (Z - m) / s if c.any() else Z / s
    m = m if c.any() else m * 0
    P = np.linalg.inv(Q.T @ Q)
    b0 = P @ (Q.T @ y)
    e = y - Q @ b0
    mad = np.median(np.abs(e - np.median(e)))
    h = h or hc * n ** (-1 / 7) * mad
    obj = lambda b: np.mean(stats.norm.pdf((y - Q @ b) / h)) / h

    def climb(b):
        for it in range(5000):
            w = np.exp(-.5 * ((y - Q @ b) / h) ** 2)
            bn = np.linalg.solve(Q.T * w @ Q, Q.T @ (w * y))
            d = np.abs(Q @ (bn - b)).max() / h
            b = bn
            if d < 1e-9:
                break
        q0 = obj(b)
        for _ in range(10):
            e = y - Q @ b
            w = np.exp(-.5 * (e / h) ** 2)
            H = -(Q.T * (w * ((e / h) ** 2 - 1)) @ Q) / h ** 2
            try:
                bn = b + np.linalg.solve(H, Q.T @ (w * e) / h ** 2)
            except np.linalg.LinAlgError:
                break
            q1 = obj(bn)
            if q1 < q0:
                break
            done, b, q0 = np.abs(Q @ (bn - b)).max() / h < 1e-12, bn, q1
            if done:
                break
        return b, q0
    b, q = climb(b0)
    rng, L = np.random.default_rng(seed), np.linalg.cholesky(P * (e @ e) / (n - K))
    for _ in range(starts):
        z = climb(b0 + 3 * L @ rng.standard_normal(K))
        if z[1] > q * (1 + 1e-10):
            b, q = z
    u = y - Q @ b
    ht = 1.06 * n ** (-1 / 9) * min(u.std(ddof=1), np.subtract(*np.quantile(u, (.75, .25), method="averaged_inverted_cdf")) / 1.349)
    t = u / ht
    f0, f2 = np.mean(stats.norm.pdf(t)) / ht, np.mean((t * t - 1) * stats.norm.pdf(t)) / ht ** 3
    om = f0 / (4 * np.sqrt(np.pi)) / f2 ** 2
    R = np.eye(K)
    if c.any():
        i0 = int(np.argmax(c))
        R[i0] -= m
        R[i0, i0] = 1
    G = R / s if not c.any() else R @ np.diag(1 / s)
    return dict(b=G @ b, V=om / h ** 3 * G @ P @ G.T, h=h, mad=mad, u=u, f0=f0, f2=f2, omega=om, Q=q, ls=G @ b0)


# ================================================================ least trimmed squares
@njit(cache=True)
def _csteps(Z, y, b, h, it):
    n = len(y)
    old = np.zeros(h, np.int64)
    r = np.inf
    ix = old
    for _ in range(it):
        u = (y - Z @ b) ** 2
        ix = np.sort(np.argsort(u)[:h])
        A_ = Z[ix]
        b = np.linalg.lstsq(A_, y[ix])[0]
        r = ((y[ix] - A_ @ b) ** 2).sum()
        if (ix == old).all():
            break
        old = ix
    return b, r, ix


@njit(parallel=True, cache=True)
def _fastlts(Z, y, h, ns, seed):
    n, K = Z.shape
    B, R = np.empty((ns, K)), np.empty(ns)
    for s in prange(ns):
        np.random.seed(seed + s)
        i = np.random.permutation(n)[:K + 1]
        b = np.linalg.lstsq(Z[i], y[i])[0]
        b, r, _ = _csteps(Z, y, b, h, 2)
        B[s], R[s] = b, r
    return B, R


def lts(y, Z, h, ns=1000, seed=1):
    """Least trimmed squares by FAST-LTS (Rousseeuw and Van Driessen 2006): coefficients and the periods left out."""
    s = np.abs(Z).max(0)
    Q = np.ascontiguousarray(Z / s)
    B, R = _fastlts(Q, y, h, ns, seed * 7919)
    C = [np.linalg.lstsq(Q, y, rcond=None)[0]] + [B[i] for i in np.argsort(R)[:10]]
    best = min((_csteps(Q, y, c, h, 200) for c in C), key=lambda a: a[1])
    return best[0] / s, np.setdiff1d(np.arange(len(y)), best[2]), best[1]


# ================================================================ many controls: orthogonalised bounds test
@njit(cache=True)
def _lasso(X, y, lam, tol):
    n, p = X.shape
    w, R = np.zeros(p), y.copy()
    xn = np.empty(p)
    for j in range(p):
        xn[j] = (X[:, j] ** 2).sum()
    nl = n * lam
    gt = tol * (y ** 2).sum()
    for it in range(20000):
        dm = wm = 0.
        for j in range(p):
            if xn[j] > 0:
                o = w[j]
                g = 0.
                for i in range(n):
                    g += X[i, j] * R[i]
                g += o * xn[j]
                w[j] = (g - nl) / xn[j] if g > nl else (g + nl) / xn[j] if g < -nl else 0.
                d = o - w[j]
                if d != 0:
                    for i in range(n):
                        R[i] += X[i, j] * d
                dm, wm = max(dm, abs(d)), max(wm, abs(w[j]))
        if wm == 0 or dm / wm < tol:
            dn = np.abs(X.T @ R).max()
            r2 = (R ** 2).sum()
            k, gap = 1., r2
            if dn > nl:
                k = nl / dn
                gap = .5 * (r2 + r2 * k * k)
            if gap + nl * np.abs(w).sum() - k * (R * y).sum() < gt:
                break
    return w


@njit(cache=True)
def _apl(X, y, lam, adapt, c, mask, tol):
    """Post-lasso with the plug-in penalty; adaptive weights only on the columns in mask."""
    n, p = X.shape
    mu, sd = np.empty(p), np.empty(p)
    Q = np.empty((n, p))
    for j in range(p):
        mu[j] = X[:, j].mean()
        sd[j] = X[:, j].std()
        if sd[j] < 1e-12:
            sd[j] = 1.
        Q[:, j] = (X[:, j] - mu[j]) / sd[j]
    yb = y.mean()
    yc = y - yb
    w = np.ones(p)
    for j in range(p):
        if adapt and mask[j]:
            w[j] = max(abs((Q[:, j] * yc).sum()) / max((Q[:, j] ** 2).sum(), 1e-12), 1e-8)
    Xw = np.ascontiguousarray(Q * w)
    if lam < 0:
        f = np.sqrt(np.log(max(p, 2)) / n) * c
        s = np.sqrt((yc ** 2).sum() / (n - 1))
        b = _lasso(Xw, yc, f * (s if s > 0 else 1.), tol)
        r = yc - Xw @ b
        r = r - r.mean()
        s1 = np.sqrt((r ** 2).sum() / (n - 1))
        lam = f * (s1 if s1 > 0 else s)
    b = _lasso(Xw, yc, lam, tol)
    ix = np.flatnonzero(np.abs(b) > 1e-10)
    co = np.zeros(p)
    ok = 1
    if len(ix):
        if n - len(ix) - 1 < 1:
            ok = 0
            co[ix] = b[ix] * w[ix] / sd[ix]
        else:
            co[ix] = np.linalg.lstsq(Q[:, ix], yc)[0] / sd[ix]
    return co, yb - (mu * co).sum(), np.abs(b) > 1e-10, lam, ok


@njit(cache=True)
def _cross(X, y, K, h, lam, adapt, c, mask, tol):
    n, p = X.shape
    fit, sup, ok, l = np.empty(n), np.zeros(p, np.bool_), 1, 0.
    for b in range(K):
        lo, hi = int(n / K * b), n if b == K - 1 else int(n / K * (b + 1))
        keep = np.ones(n, np.bool_)
        keep[max(lo - h, 0):min(hi + h, n)] = False
        tr = np.flatnonzero(keep)
        co, a, s, l, k = _apl(X[tr], y[tr], lam, adapt, c, mask, tol)
        sup |= s
        ok &= k
        fit[lo:hi] = np.ascontiguousarray(X[lo:hi]) @ co + a
    return y - fit, sup, l, ok


@njit(cache=True)
def _dmldes(y, d, W, I, S, p, dl):
    """Balanced design: stationary controls, differences of the integrated ones, lags of Δy (and Δd), Δd."""
    N = len(y)
    t0 = p + 1
    n = N - t0
    a, b = len(S), len(I)
    X = np.empty((n, a + b + p + (p if dl else 0) + 1))
    dY, Z = np.empty(n), np.empty((n, 2))
    for i in range(n):
        t = t0 + i
        for j in range(a):
            X[i, j] = W[t, S[j]]
        for j in range(b):
            X[i, a + j] = W[t, I[j]] - W[t - 1, I[j]]
        for l in range(1, p + 1):
            X[i, a + b + l - 1] = y[t - l] - y[t - l - 1]
            if dl:
                X[i, a + b + p + l - 1] = d[t - l] - d[t - l - 1]
        X[i, X.shape[1] - 1] = d[t] - d[t - 1]
        dY[i], Z[i, 0], Z[i, 1] = y[t] - y[t - 1], y[t - 1], d[t - 1]
    return dY, X, Z


@njit(cache=True)
def _dmlstat(y, d, W, I, S, p, dl, K, h, c, frz, tol, adapt):
    dY, X, Z = _dmldes(y, d, W, I, S, p, dl)
    n = len(dY)
    fx = np.flatnonzero(frz)
    Xu = X[:, fx] if len(fx) else X
    no = np.zeros(Xu.shape[1], np.bool_)
    r, s0, lam, ok = _cross(np.ascontiguousarray(Xu), dY, K, h, -1., False, c, no, tol)
    s1 = np.zeros(X.shape[1], np.bool_)
    if len(fx):
        s1[fx] = s0
    else:
        s1[:] = s0
    mk = np.zeros(W.shape[1], np.bool_)
    mk[I] = True
    Wl = np.ascontiguousarray(W[len(y) - n:])
    R = np.empty((n, 2))
    sz = np.zeros(W.shape[1], np.bool_)
    for j in range(2):
        e, s, _, k = _cross(Wl, Z[:, j].copy(), K, h, -1., adapt, c, mk, tol)
        R[:, j] = e
        sz |= s
        ok &= k
    P = np.linalg.inv(R.T @ R)
    b = P @ (R.T @ r)
    u = r - R @ b
    V = P * (u @ u) / (n - 2)
    return b @ np.linalg.solve(V, b) / 2, b, V, s1, sz, lam, ok, r, R


@njit(parallel=True, cache=True)
def _dmlboot(y, d, W, I, S, p, dl, K, h, c, tol, adapt, frz, case, sysm, ETA):
    dY, X, Z = _dmldes(y, d, W, I, S, p, dl)
    n, nw, k = len(dY), len(S) + len(I), X.shape[1]
    q0 = 1 if case != 1 else 0
    nd = k - nw - p
    Xr = np.empty((n, q0 + k))                              # constant, lags of Δy, terms in Δd, controls
    Xr[:, :q0] = 1.
    Xr[:, q0:q0 + p] = X[:, nw:nw + p]
    Xr[:, q0 + p:q0 + p + nd] = X[:, nw + p:]
    Xr[:, q0 + p + nd:] = X[:, :nw]
    bc = np.linalg.lstsq(Xr, dY)[0]
    eps = dY - Xr @ bc
    wc = np.ascontiguousarray(X[:, :nw]) @ np.ascontiguousarray(bc[q0 + p + nd:])
    dD = X[:, k - 1].copy()
    t0 = len(y) - n
    DL = np.empty((n, p))
    for l in range(1, p + 1):
        for i in range(n):
            DL[i, l - 1] = d[t0 + i - l] - d[t0 + i - l - 1]
    ws = np.flatnonzero(frz[:nw])
    if len(ws) == 0:
        ws = np.arange(nw)
    Xm = np.empty((n, 1 + p + len(ws)))
    Xm[:, 0] = 1.
    Xm[:, 1:1 + p] = DL
    Xm[:, 1 + p:] = X[:, ws]
    bm = np.linalg.lstsq(Xm, dD)[0]
    v = dD - Xm @ bm
    wm = Xm[:, 1 + p:].copy() @ bm[1 + p:].copy()
    Wl = np.ascontiguousarray(W[t0:])
    out = np.empty(len(ETA))
    for g in prange(len(ETA)):
        dd, dy = np.zeros(n), np.zeros(n)
        for t in range(n):
            if sysm:
                a = bm[0] + wm[t] + v[t] * ETA[g, t]
                for l in range(1, p + 1):
                    a += bm[l] * (dd[t - l] if t >= l else DL[t, l - 1])
                dd[t] = a
            else:
                dd[t] = dD[t]
        for t in range(n):
            a = (bc[0] if q0 else 0.) + wc[t] + eps[t] * ETA[g, t]
            for l in range(1, p + 1):
                a += bc[q0 + l - 1] * (dy[t - l] if t >= l else X[t, nw + l - 1])
            for i in range(nd):
                l = 0 if i == nd - 1 else i + 1
                a += bc[q0 + p + i] * (dd[t - l] if t >= l else X[t, nw + p + i])
            dy[t] = a
        ys, ds = y[t0 - 1] + np.cumsum(dy), d[t0 - 1] + np.cumsum(dd)
        out[g] = _dmlstat(ys, ds, Wl, I, S, p, dl, K, h, c, frz, tol, adapt)[0]
    return out, np.corrcoef(eps, v)[0, 1]


def dml(y, d, W, integ, p=4, dl=False, K=5, h=0, c=1.1, case=3, reps=499, seed=1, system=True, adapt=True, freeze=True, tol=1e-8, eta=None, cb=None):
    """Bounds test for y on one regressor d after many controls W are partialled out by cross-fitted post-lasso (Villena 2026)."""
    y, d, W = (np.ascontiguousarray(v, float) for v in (y, d, W))
    I, S = np.flatnonzero(integ), np.flatnonzero(~np.asarray(integ, bool))
    F, b, V, s1, sz, lam, ok, r, R = _dmlstat(y, d, W, I, S, p, dl, K, h, c, np.zeros(1, bool)[:0], tol, adapt)
    if not ok or not np.isfinite(F):
        raise ModelError("The first stage keeps more controls than a block allows. Use fewer blocks, fewer controls or a larger penalty.")
    th = -b[1] / b[0]
    g = np.array([b[1] / b[0] ** 2, -1 / b[0]])
    n = len(r)
    ETA = np.random.default_rng(seed).choice([-1., 1.], (reps, n)) if eta is None else eta
    D, cor = [], np.nan
    for a in range(0, len(ETA), 50):
        x, cor = _dmlboot(y, d, W, I, S, p, dl, K, h, c, tol, adapt, s1 if freeze else np.zeros(len(s1), bool), case, system, np.ascontiguousarray(ETA[a:a + 50]))
        D.append(x)
        if cb:
            cb(min(1., (a + 50) / len(ETA)))
    D = np.concatenate(D) if D else np.zeros(0)
    return dict(F=float(F), b=b, V=V, phi=float(b[0]), theta=float(th), se=float(np.sqrt(g @ V @ g)), n=n, sy=s1, sz=sz, lam=float(lam), draws=D, corr=float(cor), cv=np.nanquantile(D, (.9, .95, .99)) if len(D) else None,
                p=float((1 + (D >= F).sum()) / (1 + len(D))) if len(D) else np.nan, res=r, Z=R, I=I, S=S)


# ================================================================ bounds tests in moving and growing windows


# ================================================================ dynamic simulations
def dynsim(M, shock, size, time=10, H=40, sims=5000, seed=1, at=None, expected=True):
    """Jordan and Philips (2018): simulated path of y when one regressor moves by `size` at `time`, the others at their means."""
    rng, g = np.random.default_rng(seed), M.ls
    s2 = g.ssr / rng.chisquare(g.df, sims)
    L = np.linalg.cholesky(g.P + 1e-14 * np.diag(np.diag(g.P)))
    B = g.b[:, None] + L @ rng.standard_normal((g.k, sims)) * np.sqrt(s2)
    W0 = M.W[M.start - 1:].mean(0) if at is None else np.asarray(at, float)
    F0 = M.F[M.start:].mean(0) if M.F.shape[1] else np.zeros(0)
    tr = (M.start + M.T + 1) / 2
    det = np.zeros(sims)
    c = 1 + M.m
    if M.case >= 4:
        det += B[c] * tr
        c += 1
    if M.case >= 2:
        det += B[c]
    for i, f in zip(M.lf, F0):
        det += B[i] * f
    y0 = -(det + sum(B[1 + j] * W0[j] for j in range(M.m))) / B[0]
    Y, dY, dW = np.zeros((H + 1, sims)), np.zeros((H + 1, sims)), np.zeros((H + 1, M.m))
    W = np.tile(W0, (H + 1, 1))
    dW[time, shock] = size
    W[time:, shock] += size
    Y[0] = y0
    for t in range(1, H + 1):
        v = det + B[0] * Y[t - 1]
        for j in range(M.m):
            v = v + B[1 + j] * (W[t - 1, j] if M.q[j] else W[t, j])
            for l, i in enumerate(M.ldw[j]):
                if t - l >= 0:
                    v = v + B[i] * dW[t - l, j]
        for l, i in enumerate(M.ldy, 1):
            if t - l >= 0:
                v = v + B[i] * dY[t - l]
        dY[t], Y[t] = v, Y[t - 1] + v
    N = Y if expected else Y + rng.standard_normal(Y.shape) * np.sqrt(s2)
    ok = np.isfinite(N[-1]) & (B[0] < 0)
    return N[:, ok], float(ok.mean())


def krls(y, X, lam=None, sig=None):
    """Kernel regularised least squares (Hainmueller and Hazlett 2014): fit, pointwise marginal effects, their averages and errors."""
    n, k = X.shape
    mx, sx, my, sy = X.mean(0), X.std(0, ddof=1), y.mean(), y.std(ddof=1)
    Q, v = (X - mx) / sx, (y - my) / sy
    sig = sig or k
    D = ((Q[:, None] - Q[None]) ** 2).sum(-1)
    Kn = np.exp(-D / sig)
    w, U = np.linalg.eigh(Kn)
    w = np.maximum(w, 0)
    uy = U.T @ v

    def loo(l):
        a = U @ (uy / (w + l))
        return np.sum((a / ((U ** 2) @ (1 / (w + l)))) ** 2)
    if lam is None:                                         # golden section between the limits used by the authors
        E = w[::-1]
        up = float(n)
        while (E / (E + up)).sum() < 1:
            up -= 1
        q = int(np.argmin(np.abs(E - E.max() / 1000))) + 1
        lo = np.finfo(float).eps
        while (E / (E + lo)).sum() > q:
            lo += .05
        g = .381966
        x1, x2 = lo + g * (up - lo), up - g * (up - lo)
        s1, s2 = loo(x1), loo(x2)
        while abs(s1 - s2) > 1e-3 * n:
            if s1 < s2:
                up, x2, s2 = x2, x1, s1
                x1 = lo + g * (up - lo)
                s1 = loo(x1)
            else:
                lo, x1, s1 = x1, x2, s2
                x2 = up - g * (up - lo)
                s2 = loo(x2)
        lam = float(x1 if s1 < s2 else x2)
    a = U @ (uy / (w + lam))
    f = Kn @ a
    s2 = np.sum((v - f) ** 2) / n
    Vc = (U * (s2 / (w + lam) ** 2)) @ U.T
    ME, se, avg = np.empty((n, k)), np.empty(k), np.empty(k)
    for j in range(k):
        L = (Q[:, [j]] - Q[:, j]) * Kn * (-2 / sig)
        ME[:, j] = L @ a
        c = L.sum(0) / n
        avg[j], se[j] = ME[:, j].mean(), np.sqrt(c @ Vc @ c)
    return dict(fit=f * sy + my, me=ME * sy / sx, avg=avg * sy / sx, se=se * sy / sx, r2=1 - np.var(v - f) / np.var(v), lam=lam, sigma=sig, df=n - k)


# ================================================================ estimated thresholds
def thresholds(y, X, j, n=2, trim=.15, case=3, step=None):
    """Thresholds for the changes of variable j: least sum of squares of Δy on the levels, over percentiles between trim and 1 - trim."""
    y, X = np.asarray(y, float), np.asarray(X, float)
    dx, d = np.diff(X[:, j]), np.diff(y)
    T = len(d)
    g = np.unique(np.quantile(dx, np.linspace(trim, 1 - trim, step or (71 if n == 1 else 36))))
    o = [i for i in range(X.shape[1]) if i != j]
    Z = np.column_stack([y[:-1], X[:-1, o]] + ([np.ones(T)] if case >= 2 else []) + ([np.arange(T) / T] if case >= 4 else []))
    Q = np.linalg.qr(Z / np.maximum(np.abs(Z).max(0), 1e-300))[0]
    out = lambda A: A - Q @ (Q.T @ A)
    e = out(d)
    S = lambda c: np.r_[0, np.cumsum(np.where(dx <= c, dx, 0))[:-1]]
    C = out(np.column_stack([S(c) for c in g] + [np.r_[0, np.cumsum(dx)[:-1]]]))
    G, h = C.T @ C, C.T @ e
    k, R = len(g), []
    mn = max(5, int(.05 * T))
    for a in range(k):
        for b in ([None] if n == 1 else range(a + 1, k)):
            ix = [a, k] if b is None else [a, b, k]
            if b is not None and ((dx > g[a]) & (dx <= g[b])).sum() < mn:
                continue
            A = G[np.ix_(ix, ix)]
            s = np.sqrt(np.diag(A))
            if (s < 1e-10).any():
                continue
            try:
                v = np.linalg.solve(A / np.outer(s, s), h[ix] / s)
            except np.linalg.LinAlgError:
                continue
            R.append((float(e @ e - v @ (h[ix] / s)), a, b))
    if not R:
        raise ModelError("No admissible thresholds were found for this variable.")
    R0 = min(R, key=lambda r: r[0])
    return [float(g[R0[1]])] + ([float(g[R0[2]])] if n == 2 else []), g, R
