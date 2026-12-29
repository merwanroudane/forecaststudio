"""VAR whose coefficients, volatilities and correlations change over time: local kernel regressions, and the Bayesian model of Primiceri."""
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from scipy import optimize
from .base import ModelError
from numba import njit
from .nbx import ca, chol, jit

KERNELS = {"tri": "Triweight", "epa": "Epanechnikov", "gau": "Gaussian"}


# ================================================================ kernel version
@jit
def _k(u, kind):
    if kind == 2:
        return np.exp(-u * u / 2) / np.sqrt(2 * np.pi)
    if abs(u) > 1:
        return 0.
    return .75 * (1 - u * u) if kind == 1 else 1.09375 * (1 - u * u) ** 3


@jit
def _solve(A, b):
    """Solution of a small symmetric system; NaN when it is singular."""
    n = len(b)
    d = np.sqrt(np.maximum(np.diag(A), 1e-300))
    S = np.empty((n, n))
    for i in range(n):
        for j in range(n):
            S[i, j] = A[i, j] / d[i] / d[j]
    L = chol(S)
    if np.isnan(L[0, 0]) or np.diag(L).min() < 1e-7:
        return np.full(b.shape, np.nan)
    x = b.copy()
    for c in range(b.shape[1]):
        for i in range(n):
            s = x[i, c] / d[i]
            for m in range(i):
                s -= L[i, m] * x[m, c]
            x[i, c] = s / L[i, i]
        for i in range(n - 1, -1, -1):
            s = x[i, c]
            for m in range(i + 1, n):
                s -= L[m, i] * x[m, c]
            x[i, c] = s / L[i, i]
        for i in range(n):
            x[i, c] /= d[i]
    return x


@jit
def _local(X, Y, z, at, bw, kind, ll, cut):
    """Local regressions of the columns of Y on X at the points at. cut >= 0 leaves out the observations within cut of each point."""
    n, q = X.shape
    m = 2 * q if ll else q
    B = np.empty((len(at), q, Y.shape[1]))
    x = np.empty(m)
    for t in range(len(at)):
        A, b = np.zeros((m, m)), np.zeros((m, Y.shape[1]))
        for i in range(n):
            if cut >= 0 and abs(i - t) <= cut:
                continue
            u = z[i] - at[t]
            w = _k(u / bw, kind)
            if w == 0:
                continue
            for a in range(q):
                x[a] = X[i, a]
                if ll:
                    x[q + a] = X[i, a] * u / bw
            for a in range(m):
                for c in range(a + 1):
                    A[a, c] += w * x[a] * x[c]
                for c in range(Y.shape[1]):
                    b[a, c] += w * x[a] * Y[i, c]
        for a in range(m):
            for c in range(a):
                A[c, a] = A[a, c]
        s = _solve(A, b)
        B[t] = s[:q]
    return B


@jit
def _cv(X, y, z, bw, kind, ll, cut):
    B = _local(X, y, z, z, bw, kind, ll, cut)
    s = 0.
    for t in range(len(z)):
        s += (y[t, 0] - (X[t] * B[t, :, 0]).sum()) ** 2
    return s / len(z)


def bandwidth(X, y, z, kind, ll, cut=0, prof=False):
    """Bandwidth with the smallest leave-one-out error, between 5 periods and 20 samples (almost constant coefficients)."""
    y = ca(y.reshape(len(y), 1))
    sp = np.ptp(z)
    lo, hi = np.log(max(5 / len(z), (X.shape[1] + 2) / len(z)) * sp), np.log(20 * sp)
    f = lambda a: (lambda v: v if np.isfinite(v) else 1e300)(_cv(X, y, z, np.exp(a), kind, ll, cut))
    g = np.unique(np.concatenate([np.linspace(lo, np.log(2 * sp), 18), np.linspace(np.log(2 * sp), hi, 4)]))
    v = np.array([f(a) for a in g])
    if not (v < 1e299).any():
        raise ModelError("Too few periods for local estimates. Use fewer lags or fewer series.")
    i = int(v.argmin())
    r = optimize.minimize_scalar(f, bounds=(g[max(i - 1, 0)], g[min(i + 1, len(g) - 1)]), method="bounded", options=dict(xatol=2e-3))
    b = float(np.exp(r.x if r.fun < v[i] else g[i]))
    return (b, np.exp(g), np.where(v < 1e299, v, np.nan)) if prof else b


@jit
def _smoothcov(E, z, bw, kind, ll, cut, U):
    """Local averages of the products of the columns of E; leave-one-out error when cut >= 0."""
    n, k = E.shape
    S = np.zeros((n, k, k))
    s = 0.
    for t in range(n):
        w0 = w1 = w2 = 0.
        A, B = np.zeros((k, k)), np.zeros((k, k))
        for i in range(n):
            if cut >= 0 and abs(i - t) <= cut:
                continue
            u = z[i] - z[t]
            w = _k(u / bw, kind)
            if w == 0:
                continue
            w0 += w
            w1 += w * u
            w2 += w * u * u
            for a in range(k):
                for b in range(a + 1):
                    A[a, b] += w * U[i, a, b]
                    B[a, b] += w * u * U[i, a, b]
        if w0 == 0:
            return S * np.nan, np.inf
        d = w0 * w2 - w1 * w1
        for a in range(k):
            for b in range(a + 1):
                S[t, a, b] = S[t, b, a] = (w2 * A[a, b] - w1 * B[a, b]) / d if ll and d > 1e-12 * w0 * w0 else A[a, b] / w0
        for a in range(k):
            for b in range(k):
                s += (U[t, a, b] - S[t, a, b]) ** 2 if b <= a else 0
    return S, s / n


def covband(E, z, kind, cut=0):
    U = np.einsum("ti,tj->tij", E, E)
    sp = np.ptp(z)
    g = np.linspace(np.log(5 / len(z) * sp), np.log(20 * sp), 26)
    f = lambda a: _smoothcov(E, z, np.exp(a), kind, False, cut, U)[1]
    v = [f(a) for a in g]
    i = int(np.argmin(v))
    r = optimize.minimize_scalar(f, bounds=(g[max(i - 1, 0)], g[min(i + 1, len(g) - 1)]), method="bounded", options=dict(xatol=2e-3))
    return float(np.exp(r.x))


def tvcov(E, z, bw, kind):
    return _smoothcov(E, z, bw, kind, False, -1, np.einsum("ti,tj->tij", E, E))[0]


def kernel(X, Y, z, bw, kind, ll):
    """Coefficients at every period (T, q, k) and residuals."""
    X, Y = ca(X), ca(Y)
    k = Y.shape[1]
    if np.ptp(bw) == 0:
        B = _local(X, Y, z, z, bw[0], kind, ll, -1)
    else:
        B = np.concatenate([_local(X, ca(Y[:, [j]]), z, z, bw[j], kind, ll, -1) for j in range(k)], 2)
    if not np.isfinite(B).all():
        raise ModelError("A bandwidth is too small: some local samples have too few periods.")
    return B, Y - np.einsum("tq,tqk->tk", X, B)


@jit
def _build(Y0, D, B, E, p):
    """Series built again with coefficients that change over time. D: fixed terms."""
    n, k = E.shape
    d = D.shape[1]
    Y = np.empty((p + n, k))
    Y[:p] = Y0
    X = np.empty((n, d + k * p))
    for t in range(n):
        X[t, :d] = D[t]
        for l in range(p):
            X[t, d + l * k:d + (l + 1) * k] = Y[p + t - 1 - l]
        for i in range(k):
            Y[p + t, i] = E[t, i] + (X[t] * B[t, :, i]).sum()
    return X, Y[p:]


def kernboot(M, z, B, E, bw, bwc, kind, ll, reps, rec=True, seed=1, cb=None):
    """Wild bootstrap of the coefficients and of the covariances, centred on the estimates."""
    n, k = E.shape
    X, Y0, D = ca(M.X), ca(M.Z[:M.p]), ca(M.X[:, :M.nd])
    E0 = E - E.mean(0)
    S = tvcov(E, z, bwc, kind)
    jobs = np.random.SeedSequence(seed).spawn(reps)

    def one(s):
        e = E0 * np.random.default_rng(s).standard_normal((n, 1))
        x, y = _build(Y0, D, B, e, M.p) if rec else (X, np.einsum("tq,tqk->tk", X, B) + e)
        if not np.isfinite(y).all() or np.abs(y).max() > 1e6 * (1 + np.abs(M.Z).max()):
            return None
        try:
            b, u = kernel(x, y, z, bw, kind, ll)
        except ModelError:
            return None
        return b.astype(np.float32), tvcov(u, z, bwc, kind).astype(np.float32)
    out = []
    with ThreadPoolExecutor(4) as ex:
        for i, r in enumerate(ex.map(one, jobs)):
            if r is not None:
                out.append(r)
            if cb and i % 10 == 0:
                cb(i / reps)
    if len(out) < max(20, reps // 3):
        raise ModelError("Too many bootstrap samples explode. Keep the regressors as observed, or let the series enter in changes.")
    b, s = np.array([a[0] for a in out]), np.array([a[1] for a in out])
    b += (B - b.mean(0)).astype(np.float32)
    # covariances are recentred in ratios, so that they stay positive definite
    L = np.linalg.cholesky(S) @ np.linalg.inv(np.linalg.cholesky(s.mean(0).astype(float)))
    s = np.einsum("tij,btjl,tml->btim", L, s, L).astype(np.float32)
    return b, s


def consttest(X, Y, z, bw, kind, ll, reps=499, seed=1):
    """Are the coefficients constant? Compares the sums of squares of the constant and of the changing equations (Cai, Fan and Yao 2000), wild bootstrap."""
    n, q = X.shape
    X, Y = ca(X), ca(Y)
    rng = np.random.default_rng(seed)
    Q = np.linalg.qr(X)[0]
    out = []
    I = np.eye(n)
    for j in range(Y.shape[1]):
        H = np.einsum("tq,tqn->tn", X, _local(X, I, z, z, bw[j], kind, ll, -1))
        u = Y[:, j] - Q @ (Q.T @ Y[:, j])
        v = Y[:, j] - H @ Y[:, j]
        f = lambda r0, r1: n / 2 * ((r0 ** 2).sum(0) / (r1 ** 2).sum(0) - 1)
        w = v - v.mean()                                             # errors of the alternative keep the power
        U = w[:, None] * rng.choice([-1., 1.], (n, reps))
        s, b = f(u, v), f(U - Q @ (Q.T @ U), U - H @ U)
        out.append((float(s), float((1 + (b >= s).sum()) / (reps + 1)), float(np.quantile(b, .95)), float(np.trace(H)), b))
    return out


def holdout(M, bw, kind, ll, H, hs=(1, 4, 8)):
    """Forecast errors at the end of the sample: coefficients of the last period against constant coefficients."""
    n, k = M.Y.shape
    X, Y = ca(M.X), ca(M.Y)
    out = {h: ([], []) for h in hs}
    for s in range(n - H, n):
        z = np.arange(1, s + 1.) / s
        b1 = np.concatenate([_local(X[:s], ca(Y[:s, [j]]), z, z[-1:], bw[j], kind, ll, -1)[0] for j in range(k)], 1)
        b0 = np.linalg.lstsq(X[:s], Y[:s], rcond=None)[0]
        if not np.isfinite(b1).all():
            continue
        for a, b in enumerate((b1, b0)):
            L = [M.Z[M.p + s - 1 - l] for l in range(M.p)]
            for h in range(1, max(hs) + 1):
                if s + h > n:
                    break
                y = np.concatenate([X[s + h - 1, :M.nd]] + L) @ b
                L = [y] + L[:-1]
                if h in hs:
                    out[h][a].append(y - Y[s + h - 1])
    return {h: (np.array(a), np.array(b)) for h, (a, b) in out.items() if len(a) >= 3}


# ================================================================ Bayesian version
fast = njit(cache=True, nogil=True, fastmath=True)


@fast
def _down(P, G, W):
    """P less the outer products of the rows of G and W."""
    M, K = W.shape
    for j in range(M):
        for r in range(K):
            g = G[j, r]
            for c in range(K):
                P[r, c] -= g * W[j, c]


@fast
def _cross(P, x, W, M, q):
    """W[i] = P[:, block i] x."""
    K = len(P)
    for i in range(M):
        for r in range(K):
            s = 0.
            for c in range(q):
                s += P[r, i * q + c] * x[c]
            W[i, r] = s


@jit
def _inv(S):
    """Inverse of a small positive definite matrix."""
    n = len(S)
    if n == 1:
        return 1 / S
    L = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1):
            s = S[i, j]
            for m in range(j):
                s -= L[i, m] * L[j, m]
            L[i, j] = np.sqrt(s) if i == j else s / L[j, j]
    R = np.zeros((n, n))
    for j in range(n):
        R[j, j] = 1 / L[j, j]
        for i in range(j + 1, n):
            s = 0.
            for m in range(j, i):
                s -= L[i, m] * R[m, j]
            R[i, j] = s / L[i, i]
    O = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1):
            s = 0.
            for m in range(i, n):
                s += R[m, i] * R[m, j]
            O[i, j] = O[j, i] = s
    return O


@jit
def _rw(Y, X, H, Q, a0, P0):
    """One draw of the random-walk states of y_t = (I x x_t') b_t + e_t, e_t ~ N(0, H_t), b_1 ~ N(a0, P0) (Durbin and Koopman 2002)."""
    T, M = Y.shape
    q = X.shape[1]
    K = M * q
    LQ = chol(Q) if Q[0, 0] > 0 else np.zeros((K, K))
    b = np.empty((T, K))
    V = np.empty((T, M))
    a = chol(P0) @ np.random.standard_normal(K)
    m, P = a0.copy(), P0.copy()
    G, Fi = np.empty((T, M, K)), np.empty((T, M, M))
    W = np.empty((M, K))
    F, v, u = np.empty((M, M)), np.empty(M), np.empty(K)
    for t in range(T):
        if t:
            for r in range(K):
                u[r] = np.random.standard_normal()
            for r in range(K):
                s = 0.
                for c in range(r + 1):
                    s += LQ[r, c] * u[c]
                a[r] += s
            P += Q
        b[t] = a
        LH = chol(H[t]) if M > 1 else np.sqrt(H[t])
        for i in range(M):
            u[i] = np.random.standard_normal()
        for i in range(M):
            s = 0.
            for c in range(i + 1):
                s += LH[i, c] * u[c]
            for c in range(q):
                s += X[t, c] * (a[i * q + c] + m[i * q + c])
            v[i] = Y[t, i] - s
        _cross(P, X[t], W, M, q)
        for i in range(M):
            for j in range(M):
                s = H[t, i, j]
                for c in range(q):
                    s += X[t, c] * W[j, i * q + c]
                F[i, j] = s
        Fi[t] = _inv(F)
        for i in range(M):
            for r in range(K):
                s = 0.
                for j in range(M):
                    s += Fi[t, i, j] * W[j, r]
                G[t, i, r] = s
                m[r] += s * v[i]
        V[t] = v
        _down(P, G[t], W)
    R = np.zeros((T, K))
    r = np.zeros(K)
    for t in range(T - 1, -1, -1):
        for i in range(M):
            s = 0.
            for j in range(M):
                s += Fi[t, i, j] * V[t, j]
            for c in range(K):
                s -= G[t, i, c] * r[c]
            v[i] = s
        for i in range(M):
            for c in range(q):
                r[i * q + c] += X[t, c] * v[i]
        R[t] = r
    s1 = a0 + P0 @ R[0]
    b[0] += s1
    if Q[0, 0] > 0:
        J = R @ Q
        for t in range(1, T):
            s1 += J[t]
            b[t] += s1
    else:
        for t in range(1, T):
            b[t] += s1
    return b


@jit
def _iw(S, v):
    """Inverse Wishart draw with scale S and v degrees of freedom."""
    n = len(S)
    L = np.linalg.inv(chol(S)).T
    A = np.zeros((n, n))
    for i in range(n):
        A[i, i] = np.sqrt(np.random.chisquare(v - i))
        for j in range(i):
            A[i, j] = np.random.standard_normal()
    C = np.linalg.inv(ca(L) @ A)
    return ca(C.T) @ C


@jit
def _chain(Y, X, b0, VB, a0, VA, h0, Vh, SQ, vQ, SW, vW, SS, vS, tv, burn, keep, thin, H, F, drift, p, seed, st):
    """Gibbs sampler with the order of Del Negro and Primiceri (2015). tv: coefficients, links, volatilities change?"""
    np.random.seed(seed)
    T, k = Y.shape
    q = X.shape[1]
    K, na, d = k * q, k * (k - 1) // 2, q - k * p
    pr = np.array([.0073, .10556, .00002, .04395, .34001, .24566, .2575])
    mu = np.array([-10.12999, -3.97281, -8.56686, 2.77786, .61942, 1.79518, -1.08819]) - 1.2704
    s2 = np.array([5.79596, 2.61369, 5.1795, .16735, .64009, .34023, 1.26261])
    h = np.empty((T, k))
    for t in range(T):
        h[t] = h0
    a = np.empty((T, max(na, 1)))
    for t in range(T):
        a[t, :na] = a0
    Q, W, S = SQ / vQ, SW / vW, SS.copy()
    if not tv[0]:
        Q = np.zeros((K, K))
    if not tv[2]:
        W = np.zeros((k, k))
    Bd, Ad, hd = np.empty((keep, T, K), np.float32), np.empty((keep, T, max(na, 1)), np.float32), np.empty((keep, T, k), np.float32)
    Qd, Wd, yd = np.empty((keep, K)), np.empty((keep, k)), np.empty((keep, H, k))
    HH = np.empty((T, k, k))
    one = np.ones((T, 1))
    for it in range(burn + keep * thin):
        for t in range(T):
            A = np.eye(k)
            c = 0
            for i in range(1, k):
                for j in range(i):
                    A[i, j] = a[t, c]
                    c += 1
            Ai = np.eye(k)
            for i in range(1, k):
                for j in range(i):
                    s = 0.
                    for m in range(j, i):
                        s -= A[i, m] * Ai[m, j]
                    Ai[i, j] = s
            for i in range(k):
                for j in range(i + 1):
                    s = 0.
                    for m in range(j + 1):
                        s += Ai[i, m] * Ai[j, m] * np.exp(h[t, m])
                    HH[t, i, j] = HH[t, j, i] = s
        b = _rw(Y, X, HH, Q, b0, VB)
        if np.isnan(b[0, 0]):
            return False, Bd, Ad, hd, Qd, Wd, yd
        if tv[0]:
            D = b[1:] - b[:-1]
            Q = _iw(ca(D.T) @ D + SQ, T - 1 + vQ)
        E = np.empty((T, k))
        for t in range(T):
            for i in range(k):
                s = Y[t, i]
                for c in range(q):
                    s -= X[t, c] * b[t, i * q + c]
                E[t, i] = s
        U = E.copy()
        c = 0
        for i in range(1, k):
            Hi = np.exp(h[:, i]).reshape(T, 1, 1)
            w = _rw(ca(E[:, i:i + 1]), ca(-E[:, :i]), Hi, S[c:c + i, c:c + i] if tv[1] else np.zeros((i, i)), a0[c:c + i], ca(VA[c:c + i, c:c + i]))
            a[:, c:c + i] = w
            if tv[1]:
                D = w[1:] - w[:-1]
                S[c:c + i, c:c + i] = _iw(ca(D.T) @ D + ca(SS[c:c + i, c:c + i]) * vS[i - 1], T - 1 + vS[i - 1])
            for t in range(T):
                for j in range(i):
                    U[t, i] += w[t, j] * E[t, j]
            c += i
        ys, Hs = np.empty((T, k)), np.zeros((T, k, k))
        for t in range(T):
            for i in range(k):
                y = np.log(U[t, i] ** 2 + 1e-3 * np.exp(h0[i]))
                g = np.empty(7)
                for m in range(7):
                    g[m] = np.log(pr[m]) - .5 * np.log(s2[m]) - .5 * (y - h[t, i] - mu[m]) ** 2 / s2[m]
                g = np.cumsum(np.exp(g - g.max()))
                m = min(int((np.random.random() * g[6] > g).sum()), 6)
                ys[t, i] = y - mu[m]
                Hs[t, i, i] = s2[m]
        h = _rw(ys, one, Hs, W, h0, Vh)
        if tv[2]:
            D = h[1:] - h[:-1]
            W = _iw(ca(D.T) @ D + SW, T - 1 + vW)
        st[0] = it + 1
        r = it - burn + 1
        if r > 0 and r % thin == 0:
            r = r // thin - 1
            Bd[r], hd[r] = b, h
            Ad[r] = a
            for i in range(K):
                Qd[r, i] = Q[i, i]
            for i in range(k):
                Wd[r, i] = W[i, i]
            bb, aa, hh = b[T - 1].copy(), a[T - 1].copy(), h[T - 1].copy()
            LQ, LW = (chol(Q) if tv[0] else Q), (chol(W) if tv[2] else W)
            Lg = np.empty((p, k))
            for l in range(p):
                Lg[l] = Y[T - 1 - l]
            for f in range(H):
                if drift:
                    bb = bb + LQ @ np.random.standard_normal(K)
                    hh = hh + LW @ np.random.standard_normal(k)
                    if tv[1]:
                        c = 0
                        for i in range(1, k):
                            aa[c:c + i] += chol(S[c:c + i, c:c + i]) @ np.random.standard_normal(i)
                            c += i
                u = np.empty(k)
                c = 0
                y = np.empty(k)
                for i in range(k):
                    u[i] = np.exp(hh[i] / 2) * np.random.standard_normal()
                    for j in range(i):
                        u[i] -= aa[c] * u[j]
                        c += 1
                    s = u[i]
                    for j in range(d):
                        s += F[f, j] * bb[i * q + j]
                    for l in range(p):
                        for j in range(k):
                            s += Lg[l, j] * bb[i * q + d + l * k + j]
                    y[i] = s
                for l in range(p - 1, 0, -1):
                    Lg[l] = Lg[l - 1]
                Lg[0] = y
                yd[r, f] = y
    return True, Bd, Ad, hd, Qd, Wd, yd


def _links(S):
    """Free elements of A and log variances, A S A' diagonal, for a stack of covariances."""
    L = np.linalg.cholesky(S)
    s = np.diagonal(L, axis1=-2, axis2=-1)
    A = np.linalg.inv(L / s[..., None, :])
    k = S.shape[-1]
    i, j = np.tril_indices(k, -1)
    return A[..., i, j], 2 * np.log(s)


def prior(X, Y, kB, kA, kS, seed=1, scale=1.):
    """Prior from least squares on a first part of the sample, or from the whole sample with variances as if it had fewer periods."""
    n, q = X.shape
    k = Y.shape[1]
    if n < q + k + 2:
        raise ModelError(f"The training sample of {n} periods is too short for {q} coefficients in each equation.")
    B = np.linalg.lstsq(X, Y, rcond=None)[0]
    E = Y - X @ B
    S = E.T @ E / n
    VB = np.kron(S, np.linalg.inv(X.T @ X)) * scale
    a, h = _links(S)
    rng = np.random.default_rng(seed)
    v = max(n / scale, k + 6)
    G = rng.standard_normal((4000, int(v), k)) @ np.linalg.cholesky(np.linalg.inv(v * S)).T
    ad = _links(np.linalg.inv(np.einsum("bni,bnj->bij", G, G)))[0]
    VA = np.atleast_2d(np.cov(ad.T)) if len(a) else np.zeros((0, 0))
    return dict(b0=B.T.ravel(), VB=kB * VB, V=VB, a0=a, VA=kA * VA, A=VA, h0=h, Vh=kS * np.eye(k))


def bayes(X, Y, p, pri, kQ=.01, kS=.1, kW=.01, dfQ=40, tv=(True, True, True), burn=2000, keep=1000, thin=2, chains=2, H=12, F=None, drift=True, seed=1, cb=None):
    """Time-varying parameters with stochastic volatility (Primiceri 2005; Del Negro and Primiceri 2015)."""
    import time
    k, q = Y.shape[1], X.shape[1]
    K = k * q
    vQ = float(max(dfQ, K + 2))
    SS = np.zeros((k * (k - 1) // 2,) * 2)
    c = 0
    for i in range(1, k):
        SS[c:c + i, c:c + i] = kS ** 2 * pri["A"][c:c + i, c:c + i]
        c += i
    vS = np.arange(1, k) + 1.
    m = -(-keep // chains)
    st = [np.zeros(1) for _ in range(chains)]
    F = np.repeat(X[-1:, :q - k * p], H, 0) if F is None else F
    arg = (ca(Y), ca(X), pri["b0"], ca(pri["VB"]), pri["a0"], ca(pri["VA"]), pri["h0"], pri["Vh"], ca(kQ ** 2 * vQ * pri["V"]), vQ, kW ** 2 * (k + 1.) * np.eye(k), k + 1., SS, vS, np.array(tv), burn, m, thin, H, ca(F), drift, p)
    with ThreadPoolExecutor(chains) as ex:
        J = [ex.submit(_chain, *arg, seed + 1000 * c, st[c]) for c in range(chains)]
        while not all(j.done() for j in J):
            if cb:
                cb(min(s[0] for s in st) / (burn + m * thin))
            time.sleep(.2)
        R = [j.result() for j in J]
    if not all(r[0] for r in R) or not all(np.isfinite(r[1]).all() and np.isfinite(r[3]).all() for r in R):
        raise ModelError("The sampler failed. Use fewer lags or series, or a smaller prior variance.")
    B, A, h, Qd, Wd, y = (np.concatenate([r[i] for r in R]) for i in range(1, 7))
    n, T = B.shape[:2]
    P = np.zeros((n, T, k, k), np.float32)
    P[:, :, np.arange(k), np.arange(k)] = 1
    if k > 1:
        i, j = np.tril_indices(k, -1)
        P[:, :, i, j] = A
    Ai = np.linalg.inv(P)
    L = Ai * np.exp(h / 2)[:, :, None, :]
    return dict(B=B.reshape(n, T, k, q).swapaxes(2, 3), S=np.einsum("ntij,ntlj->ntil", L, L), A=A, h=h, Q=Qd, W=Wd, y=y, chains=chains, vQ=vQ)


# ================================================================ what follows from the paths
@jit
def _irf(B, P, d, p, H):
    """Responses for stacks of coefficients (n, q, k) and impacts (n, k, k)."""
    n, q, k = B.shape
    R = np.zeros((n, H + 1, k, k), np.float32)
    for m in range(n):
        C = np.zeros((H + 1, k, k))
        C[0] = P[m]
        for h in range(1, H + 1):
            for l in range(min(h, p)):
                for i in range(k):
                    for j in range(k):
                        s = 0.
                        for c in range(k):
                            s += B[m, d + l * k + c, i] * C[h - 1 - l, c, j]
                        C[h, i, j] += s
        R[m] = C
    return R


def impacts(S, how, avg=None):
    """First-period effects for a stack of covariances. avg: standard deviations of the shocks held fixed over time."""
    s = np.sqrt(np.diagonal(S, axis1=-2, axis2=-1))
    if how == "gen":
        return S / s[..., None, :]
    if how == "raw":
        return s[..., None, :] * np.eye(S.shape[-1], dtype=S.dtype)
    L = np.linalg.cholesky(S)
    if how == "avg":
        return L / np.diagonal(L, axis1=-2, axis2=-1)[..., None, :] * avg
    return L


def irfs(B, S, d, p, H, how, cum=None):
    """Responses (draws, dates, horizons, responses, shocks) for the draws B (n, dates, q, k), S."""
    n, T, q, k = B.shape
    avg = np.sqrt(np.exp(_links(S)[1])).mean((0, 1)) if how == "avg" else None
    R = _irf(ca(B.reshape(-1, q, k)), ca(impacts(S, how, avg).reshape(-1, k, k).astype(np.float32)), d, p, H).reshape(n, T, H + 1, k, k)
    if cum is not None and any(cum):
        R[..., cum, :] = np.cumsum(R[..., cum, :], 2)
    return R


def shares(R, S=None, how="chol"):
    """Variance shares from responses that are not accumulated, in percent."""
    C = np.cumsum(R.astype(float) ** 2, -3)
    return 100 * C / C.sum(-1, keepdims=True)


def roots(B, d, p):
    """Largest root of the companion matrix for a stack of coefficients (..., q, k)."""
    k = B.shape[-1]
    C = np.zeros(B.shape[:-2] + (k * p, k * p))
    C[..., :k, :] = np.swapaxes(B[..., d:, :], -1, -2)
    if p > 1:
        C[..., np.arange(k, k * p), np.arange(k * (p - 1))] = 1
    return np.abs(np.linalg.eigvals(C)).max(-1)


def longmean(B, d, p, f):
    """Level to which the series would return with the coefficients of each date. f: fixed terms."""
    k = B.shape[-1]
    A = np.swapaxes(B[..., d:, :].reshape(B.shape[:-2] + (p, k, k)).sum(-3), -1, -2)
    return np.linalg.solve(np.eye(k) - A, np.einsum("...qk,...q->...k", B[..., :d, :], np.broadcast_to(f, B.shape[:-2] + (d,)))[..., None])[..., 0]


def causality(B, d, p):
    """Wald statistic over p of the lags of j in the equation of i at each date, from the draws: (T, i, j)."""
    n, T, _, k = B.shape
    out = np.empty((T, k, k))
    for i in range(k):
        for j in range(k):
            x = B[:, :, [d + l * k + j for l in range(p)], i].astype(float)
            m = x.mean(0)
            e = x - m
            V = np.einsum("nta,ntb->tab", e, e) / (n - 1)
            out[:, i, j] = np.einsum("ta,ta->t", m, np.linalg.solve(V + 1e-14 * np.eye(p), m[..., None])[..., 0]) / p
    return out


def history(M, B, S, E):
    """Historical decomposition with changing coefficients: base and contributions (T, k, 1 + k), recursive shocks."""
    T, k = E.shape
    P = np.linalg.cholesky(S)
    e = np.linalg.solve(P, E[..., None])[..., 0]
    p, d = M.p, M.nd
    C = np.zeros((p + T, k, k + 1))
    C[:p, :, 0] = M.Z[:p]
    for t in range(T):
        A = B[t, d:].reshape(p, k, k)
        for l in range(p):
            C[p + t] += A[l].T @ C[p + t - 1 - l]
        C[p + t, :, 0] += M.X[t, :d] @ B[t, :d]
        C[p + t, :, 1:] += P[t] * e[t]
    return C[p:], e


def rhat(x, chains):
    """Convergence of the chains (split R-hat) and effective number of draws, for columns of x."""
    n = len(x) // (2 * chains)
    c = np.array([x[i * n:(i + 1) * n] for i in range(2 * chains)], float)
    W, B = c.var(1, ddof=1).mean(0), n * c.mean(1).var(0, ddof=1)
    v = (n - 1) / n * W + B / n
    e = c - c.mean(1, keepdims=True)
    r = np.ones(x.shape[1:])
    on = np.ones(x.shape[1:], bool)
    s = np.zeros(x.shape[1:])
    for l in range(1, n - 1):
        g = 1 - (W - (e[:, l:] * e[:, :-l]).sum(1).mean(0) / n) / v
        on &= g > .05
        s += np.where(on, g, 0)
        if not on.any():
            break
    return np.sqrt(v / W), 2 * chains * n / (r + 2 * s)
