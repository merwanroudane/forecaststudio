"""Systems whose coefficients depend on a regime: threshold VAR, threshold error correction, smooth transition VAR.

One form for the three: Y(t) = sum_j w_j(t) B_j' W(t) + C' V(t) + e(t), with weights w that are 0 or 1 (threshold) or move between them (smooth transition)."""
import math
import numpy as np
from numba import prange
from scipy import optimize, stats
from .base import ModelError
from .nbx import ca, chol, jit
from .cbreak import pjit
from .tar import LRCV

KIND = {0: "Threshold", 1: "Logistic", 2: "Exponential", 3: "Logistic, two locations"}


# ================================================================ design
@jit
def _design(Z, D, p, be, vec, s0):
    """Dependent variables and regressors from period s0: fixed terms, deviation (vec), lags of the levels or of the changes."""
    T, k = Z.shape
    d = D.shape[1]
    n = T - s0
    W = np.empty((n, d + vec + k * p))
    Y = np.empty((n, k))
    for i in range(n):
        t = i + s0
        for a in range(d):
            W[i, a] = D[t, a]
        if vec:
            w = 0.
            for a in range(k):
                w += be[a] * Z[t - 1, a]
                Y[i, a] = Z[t, a] - Z[t - 1, a]
            W[i, d] = w
            for h in range(p):
                for a in range(k):
                    W[i, d + 1 + h * k + a] = Z[t - 1 - h, a] - Z[t - 2 - h, a]
        else:
            for a in range(k):
                Y[i, a] = Z[t, a]
            for h in range(p):
                for a in range(k):
                    W[i, d + h * k + a] = Z[t - 1 - h, a]
    return Y, W


@jit
def _switch(Z, sel, s0):
    """Threshold variable as a combination of past levels: sel[h, i] weighs series i, h + 1 periods before."""
    n = len(Z) - s0
    q = np.zeros(n)
    for i in range(n):
        for h in range(sel.shape[0]):
            for a in range(sel.shape[1]):
                if sel[h, a] != 0:
                    q[i] += sel[h, a] * Z[s0 + i - 1 - h, a]
    return q


# ================================================================ search by cumulated cross products
@jit
def _cums(A, q, cuts):
    """Cross products of the rows of A sorted by q, cumulated up to each cut (number of rows)."""
    n, m = A.shape
    o = np.argsort(q, kind="mergesort")
    C = np.zeros((len(cuts), m, m))
    S = np.zeros((m, m))
    c = 0
    for i in range(n + 1):
        while c < len(cuts) and cuts[c] == i:
            C[c] = S
            c += 1
        if i < n:
            for a in range(m):
                v = A[o[i], a]
                for b in range(a + 1):
                    S[a, b] += v * A[o[i], b]
    for c in range(len(cuts)):
        for a in range(m):
            for b in range(a):
                C[c, b, a] = C[c, a, b]
    return C


@jit
def _schur(M, ix, r0):
    """What is left of the block r0: after the columns ix are partialled out. NaN when they are collinear."""
    m = M.shape[0]
    q, r = len(ix), m - r0
    L = np.zeros((q, q))
    for i in range(q):
        for j in range(i + 1):
            s = M[ix[i], ix[j]]
            for k in range(j):
                s -= L[i, k] * L[j, k]
            if i == j:
                if not s > 1e-11 * M[ix[i], ix[i]]:
                    return np.full((r, r), np.nan)
                L[i, i] = np.sqrt(s)
            else:
                L[i, j] = s / L[j, j]
    X = np.empty((q, r))
    for c in range(r):
        for i in range(q):
            s = M[ix[i], r0 + c]
            for k in range(i):
                s -= L[i, k] * X[k, c]
            X[i, c] = s / L[i, i]
    R = np.empty((r, r))
    for a in range(r):
        for b in range(a + 1):
            s = M[r0 + a, r0 + b]
            for i in range(q):
                s -= X[i, a] * X[i, b]
            R[a, b] = R[b, a] = s
    return R


@jit
def _ldet(S):
    L = chol(S)
    s = 0.
    for i in range(len(L)):
        s += 2 * np.log(L[i, i])
    return s


@jit
def _value(C, cuts, th, use, q, qc, n, equal, het):
    """ln det of the covariance with the regimes cut at th (positions in cuts). use[j]: regressors allowed in regime j."""
    M = len(th) + 1
    m = C.shape[1]
    k = m - q - qc
    R = np.zeros((m - q, m - q))
    ld = 0.
    E = np.zeros((m, m))
    for j in range(M):
        a = C[th[j - 1]] if j else np.zeros((m, m))
        b = C[th[j]] if j < M - 1 else C[-1]
        B = b - a
        if equal and M == 3 and j != 1:
            E += B
            if j == 0:
                continue
            B = E
        r = _schur(B, np.flatnonzero(use[j]), q)
        R += r
        if het:
            nj = (cuts[th[j]] if j < M - 1 else n) - (cuts[th[j - 1]] if j else 0)
            ld += nj * _ldet(r / nj)
    if het:
        return ld / n
    if qc:
        R = _schur(R, np.arange(qc), qc)
    return _ldet(R / n)


@jit
def _search(C, cuts, m, use, q, qc, n, need, equal, het):
    """Best m thresholds. The last entry of cuts is n. Pairs are searched jointly, three thresholds one after another with refinement."""
    G = len(cuts) - 1
    best = np.inf
    th = np.zeros(m, np.int64)
    if m == 0:
        return th, _value(C, cuts, th, use, q, qc, n, equal, het)
    if m == 1:
        for i in range(G):
            v = _value(C, cuts, np.array([i]), use, q, qc, n, equal, het)
            if v < best:
                best = v
                th[0] = i
        return th, best
    if m == 2:
        for i in range(G):
            for j in range(i + 1, G):
                if cuts[j] - cuts[i] < need:
                    continue
                v = _value(C, cuts, np.array([i, j]), use, q, qc, n, equal, het)
                if v < best:
                    best = v
                    th[0], th[1] = i, j
        return th, best
    t2, _ = _search2(C, cuts, use, q, qc, n, need, het)
    cur = np.zeros(m, np.int64)
    for j in range(G):
        c = np.sort(np.append(t2, j))
        if min(cuts[c[1]] - cuts[c[0]], cuts[c[2]] - cuts[c[1]]) < need:
            continue
        v = _value(C, cuts, c, use, q, qc, n, equal, het)
        if v < best:
            best = v
            cur = c
    for _ in range(3):
        for a in range(m):
            for j in range(G):
                c = cur.copy()
                c[a] = j
                c = np.sort(c)
                if min(cuts[c[1]] - cuts[c[0]], cuts[c[2]] - cuts[c[1]]) < need:
                    continue
                v = _value(C, cuts, c, use, q, qc, n, equal, het)
                if v < best - 1e-12:
                    best = v
                    cur = c
    return cur, best


@jit
def _search2(C, cuts, use, q, qc, n, need, het):
    G = len(cuts) - 1
    best, th = np.inf, np.zeros(2, np.int64)
    for i in range(G):
        for j in range(i + 1, G):
            if cuts[j] - cuts[i] < need:
                continue
            v = _value(C, cuts, np.array([i, j]), use, q, qc, n, False, het)
            if v < best:
                best = v
                th[0], th[1] = i, j
    return th, best


@jit
def _cutgrid(q, lo, most):
    """Numbers of rows below each candidate threshold: distinct values only, at least lo rows on each side; n is added at the end."""
    s = np.sort(q)
    n = len(s)
    c = [i for i in range(max(lo, 1), n - lo + 1) if i < n and s[i] > s[i - 1]]
    if len(c) > most:
        st = (len(c) - 1) / (most - 1)
        c = [c[int(round(i * st))] for i in range(most)]
    return np.array(c + [n])


# ================================================================ paths
@jit
def _weight(q, th, kind, gam, sc):
    """Weights of the regimes for one value of the switching variable."""
    if kind == 0:
        w = np.zeros(len(th) + 1)
        j = 0
        for i in range(len(th)):
            if q > th[i]:
                j = i + 1
        w[j] = 1.
        return w
    w = np.empty(2)
    if kind == 1:
        a = -gam * (q - th[0]) / sc
    elif kind == 2:
        a = 0.
    else:
        a = -gam * (q - th[0]) * (q - th[1]) / sc ** 2
    g = 1 - np.exp(-gam * (q - th[0]) ** 2 / sc ** 2) if kind == 2 else 1 / (1 + np.exp(min(a, 700.)))
    w[0], w[1] = 1 - g, g
    return w


@jit
def _path(H0, F, A, sel, exq, th, kind, gam, sc, P, U, W):
    """Levels simulated forward. H0: last periods of the levels (oldest first). F (H, M, k): fixed part of each regime. A (M, L, k, k). U: independent shocks, P (M, k, k): their impact in each regime. exq: outside switching variable (NaN: made by the system). W receives the weights."""
    L, k = H0.shape
    H, M = F.shape[0], F.shape[1]
    Y = np.empty((L + H, k))
    Y[:L] = H0
    for h in range(H):
        t = L + h
        q = exq[h]
        if np.isnan(q):
            q = 0.
            for a in range(sel.shape[0]):
                for i in range(k):
                    if sel[a, i] != 0:
                        q += sel[a, i] * Y[t - 1 - a, i]
        w = _weight(q, th, kind, gam, sc)
        W[h] = w
        for i in range(k):
            v = 0.
            for j in range(M):
                if w[j] == 0:
                    continue
                s = F[h, j, i]
                for a in range(A.shape[1]):
                    for b in range(k):
                        s += A[j, a, i, b] * Y[t - 1 - a, b]
                for b in range(k):
                    s += P[j, i, b] * U[h, b]
                v += w[j] * s
            if not abs(v) < 1e12:
                v = np.nan
            Y[t, i] = v
    return Y[L:]


@pjit
def _girf(HS, FS, A, sel, EX, th, kind, gam, sc, P, pool, js, size, H, R, seed):
    """Generalised responses (Koop, Pesaran and Potter 1996) at each history: shocked path less the path with the same other shocks. Adds the change of the weights."""
    nh, k, M = len(HS), HS.shape[2], A.shape[0]
    out = np.zeros((nh, H + 1, k))
    WW = np.zeros((nh, 2, H + 1, M))
    for r in prange(nh):
        np.random.seed(seed + r)
        W0, W1 = np.empty((H + 1, M)), np.empty((H + 1, M))
        c = 0
        for b in range(R):
            U = np.empty((H + 1, k))
            for h in range(H + 1):
                U[h] = pool[np.random.randint(0, len(pool))]
            y0 = _path(HS[r], FS[r], A, sel, EX[r], th, kind, gam, sc, P, U, W0)
            U[0, js] += size
            y1 = _path(HS[r], FS[r], A, sel, EX[r], th, kind, gam, sc, P, U, W1)
            d = y1 - y0
            if np.isnan(d.sum()):
                continue
            c += 1
            out[r] += d
            WW[r, 0] += W0
            WW[r, 1] += W1
        out[r] /= max(c, 1)
        WW[r] /= max(c, 1)
    return out, WW


@pjit
def _fan(H0, F, A, sel, exq, th, kind, gam, sc, P, pool, H, R, seed):
    k, M = H0.shape[1], A.shape[0]
    out = np.empty((R, H, k))
    WW = np.empty((R, H, M))
    for r in prange(R):
        np.random.seed(seed + r)
        U = np.empty((H, k))
        for h in range(H):
            U[h] = pool[np.random.randint(0, len(pool))]
        out[r] = _path(H0, F, A, sel, exq, th, kind, gam, sc, P, U, WW[r])
    return out, WW


# ================================================================ the estimated system
class Switch:
    """Z levels, D fixed terms (all periods), p lags, beta (error correction) or None. q: sel (made by the system) or an outside series over all periods, already lagged.
    ch: columns of the regressors whose coefficients change (names of blocks: det, ec, lag)."""

    def __init__(self, Z, D, p, beta=None, sel=None, exq=None, ch=("det", "ec", "lag"), trim=.1, start=0):
        self.Z, self.D, self.p = ca(Z), ca(D), p
        self.vec = 0 if beta is None else 1
        T, k = Z.shape
        self.k, self.T, self.d = k, T, D.shape[1]
        self.beta = np.zeros(k) if beta is None else np.asarray(beta, float)
        self.sel = ca(np.zeros((1, k)) if sel is None else np.asarray(sel, float))
        self.exq = None if exq is None else np.asarray(exq, float)
        s0 = max(p + self.vec, len(self.sel) if sel is not None else 0, start)
        if exq is not None:
            f = np.flatnonzero(np.isfinite(self.exq))
            s0 = max(s0, int(f[0]) if len(f) else T)
        self.s0 = s0
        self.Y, self.W = _design(self.Z, self.D, p, ca(self.beta), self.vec, s0)
        self.q = self.exq[s0:].copy() if exq is not None else _switch(self.Z, self.sel, s0)
        self.n, self.K = self.W.shape
        g = ["det"] * self.d + ["ec"] * self.vec + ["lag"] * (k * p)
        self.block = g
        self.a = np.array([i for i, b in enumerate(g) if b in ch], int)
        self.b = np.array([i for i, b in enumerate(g) if b not in ch], int)
        self.trim = trim
        self.need = max(int(math.ceil(trim * self.n)), len(self.a) + k + 1)
        if self.n < 2 * self.need or self.n < 2 * len(self.a) + len(self.b) + k + 5:
            raise ModelError(f"Only {self.n} usable periods for two regimes with {self.K} coefficients in each equation. Use fewer lags or fewer series.")
        if np.ptp(self.q) == 0:
            raise ModelError("The threshold variable is constant.")
        s = np.sqrt((self.W ** 2).mean(0))
        self.sW = np.where(s > 0, s, 1.)
        self.sY = np.maximum(self.Y.std(0), 1e-300)
        self.cums = {}

    # ---------------------------------------------------------------- search
    def grid(self, most=300):
        if most not in self.cums:
            c = _cutgrid(self.q, self.need, most)
            if len(c) < 2:
                raise ModelError("The threshold variable takes too few values for two regimes.")
            A = ca(np.column_stack([(self.W / self.sW)[:, self.a], (self.W / self.sW)[:, self.b], self.Y / self.sY]))
            self.cums[most] = c, _cums(A, self.q, c), A
        return self.cums[most]

    def masks(self, m, restrict=None):
        use = np.ones((m + 1, len(self.a)), bool)
        if restrict in ("band", "both") and m == 2 and self.vec:
            use[1] = [self.block[i] != "ec" for i in self.a]
        return use

    def search(self, m, most=None, restrict=None, het=False):
        """Thresholds and ln det of the covariance."""
        most = most or {0: 300, 1: 400, 2: 110}.get(m, 90)
        c, C, _ = self.grid(most)
        het = het and not len(self.b)
        t, v = _search(C, c, m, self.masks(m, restrict), len(self.a), len(self.b), self.n, self.need, restrict in ("equal", "both"), het)
        if not np.isfinite(v):
            raise ModelError(f"{m + 1} regimes leave too few periods in one of them. Use fewer lags, fewer regimes or a smaller share.")
        s = np.sort(self.q)
        if m == 2 and most < len(_cutgrid(self.q, self.need, 10 ** 6)):          # each threshold again on every value, the other held
            c, C, _ = self.grid(400)
            t = np.array([int(np.argmin(abs(c[:-1] - x))) for x in self.grid(most)[0][t]])
            u = self.masks(m, restrict)
            for _ in range(3):
                old = t.copy()
                for a in range(2):
                    for j in range(len(c) - 1):
                        w = t.copy()
                        w[a] = j
                        if w[1] <= w[0] or c[w[1]] - c[w[0]] < self.need:
                            continue
                        z = _value(C, c, w, u, len(self.a), len(self.b), self.n, restrict in ("equal", "both"), het)
                        if z < v:
                            v, t = z, w
                if (old == t).all():
                    break
        cut = c[t] if m else np.array([], int)
        return np.array([s[i - 1] for i in cut]), float(v) + 2 * np.log(self.sY).sum(), cut

    def profile(self, het=False):
        """ln det at every threshold of the two-regime model."""
        c, C, _ = self.grid(400)
        v = np.array([_value(C, c, np.array([i]), self.masks(1), len(self.a), len(self.b), self.n, False, het and not len(self.b)) for i in range(len(c) - 1)])
        return np.sort(self.q)[c[:-1] - 1], v + 2 * np.log(self.sY).sum()

    # ---------------------------------------------------------------- fit
    def fit(self, th, restrict=None, G=None, info=None):
        """Coefficients for given thresholds, or for given weights G (n, 2) of a smooth transition."""
        th = np.atleast_1d(np.asarray(th, float))
        r = np.array([(x > th).sum() for x in self.q]) if len(th) else np.zeros(self.n, int)
        M = 2 if G is not None else len(th) + 1
        g = G if G is not None else (r[:, None] == np.arange(M)).astype(float)
        use = self.masks(M - 1, restrict)
        cols, tags = [], []
        eq = restrict in ("equal", "both") and M == 3
        for j in range(M):
            if eq and j == 2:
                continue
            w = g[:, 0] + g[:, 2] if eq and j == 0 else g[:, j]
            for i, v in enumerate(self.a):
                if use[j, i]:
                    cols.append(w * self.W[:, v])
                    tags.append((j, v))
        for v in self.b:
            cols.append(self.W[:, v])
            tags.append((-1, v))
        X = np.column_stack(cols)
        return Fit(self, X, tags, th, r, g, eq, info or {})


class Fit:
    """Estimated coefficients and everything the pages read."""

    def __init__(self, S, X, tags, th, r, g, eq, info):
        self.sys, self.X, self.tags, self.th, self.r, self.g, self.eq = S, X, tags, th, r, g, eq
        self.Y, self.k, self.p, self.n, self.Z = S.Y, S.k, S.p, S.n, S.Z
        self.kind, self.gam, self.sc = info.get("kind", 0), info.get("gam", 1.), info.get("sc", 1.)
        self.M = g.shape[1]
        s = np.sqrt((X ** 2).mean(0))
        s[s == 0] = 1
        Q = (X / s).T @ (X / s)
        if np.linalg.cond(Q) > 1e14:
            raise ModelError("In one regime the terms of the system repeat each other. Use fewer lags or larger regimes.")
        self.P = np.linalg.inv(Q) / np.outer(s, s)
        self.C = np.linalg.lstsq(X / s, S.Y, rcond=None)[0] / s[:, None]
        self.sols()

    def sols(self):
        S = self.sys
        self.E = self.Y - self.X @ self.C
        self.q = self.X.shape[1]
        self.df = max(self.n - self.q, 1)
        self.Sml = self.E.T @ self.E / self.n
        self.S = self.E.T @ self.E / self.df
        self.ld = float(np.linalg.slogdet(self.Sml)[1])
        self.B = np.zeros((self.M, S.K, self.k))
        for i, (j, v) in enumerate(self.tags):
            for m in (range(self.M) if j < 0 else [0, 2] if self.eq and j == 0 else [j]):
                self.B[m, v] = self.C[i]
        self.Sj = []
        for m in range(self.M):
            w = self.g[:, m]
            nj = w.sum()
            E = self.E
            self.Sj.append((E * w[:, None]).T @ E / max(nj, 1e-9))
        self.Sj = np.array(self.Sj)
        self.npar = self.q * self.k + len(self.th) + (self.kind > 0)
        self.crit()

    def crit(self, het=False):
        n, k = self.n, self.k
        if het and self.kind == 0:
            nj = self.g.sum(0)
            l = sum(a * np.linalg.slogdet(s)[1] for a, s in zip(nj, self.Sj))
            c = self.M * k * (k + 1) / 2
        else:
            l, c = n * self.ld, k * (k + 1) / 2
        self.ll = -.5 * (n * k * (1 + math.log(2 * math.pi)) + l)
        K = self.npar + c
        self.ic = dict(k=K, ll=self.ll, aic=-2 * self.ll + 2 * K, bic=-2 * self.ll + math.log(n) * K, hq=-2 * self.ll + 2 * math.log(math.log(n)) * K)
        return self.ic

    def cov(self, robust=True):
        """Covariance of vec(C), equation after equation."""
        if not robust:
            return np.kron(self.S, self.P)
        U = np.einsum("ti,tj->tij", self.E, self.X @ self.P).reshape(self.n, -1)
        return U.T @ U * self.n / self.df

    def se(self, robust=True):
        V = np.diag(self.cov(robust)).reshape(self.k, self.q).T
        return np.sqrt(np.maximum(V, 0))

    def at(self, m, v):
        """Row of the coefficient of regressor v in regime m, or None when it is held at zero."""
        for i, (j, w) in enumerate(self.tags):
            if w == v and (j < 0 or j == m or self.eq and j == 0 and m == 2):
                return i
        return None

    def wald(self, R, robust=True):
        """R: list of {(row, equation): weight}; each combination is zero."""
        V = self.cov(robust)
        A = np.zeros((len(R), self.q * self.k))
        for i, r in enumerate(R):
            for (a, e), w in r.items():
                A[i, e * self.q + a] += w
        A = A[np.abs(A).sum(1) > 0]
        if not len(A):
            return np.nan, 0, np.nan
        b = A @ self.C.T.ravel()
        W = A @ V @ A.T
        w = float(b @ np.linalg.pinv(W) @ b)
        f = int(np.linalg.matrix_rank(A))
        return w / f, f, float(stats.f.sf(w / f, f, self.df))

    def level(self, m):
        """Fixed terms (d, k) and lags (L, k, k) of regime m in the levels of the series."""
        S, k = self.sys, self.k
        B = self.B[m]
        F = B[:S.d]
        if not S.vec:
            return F, np.array([B[S.d + h * k:S.d + (h + 1) * k].T for h in range(S.p)]).reshape(S.p, k, k)
        A = np.zeros((S.p + 1, k, k))
        A[0] = np.eye(k) + np.outer(B[S.d], S.beta)
        for h in range(S.p):
            G = B[S.d + 1 + h * k:S.d + 1 + (h + 1) * k].T
            A[h] += G
            A[h + 1] -= G
        return F, A

    def levels(self):
        a = [self.level(m) for m in range(self.M)]
        return np.array([x[0] for x in a]), ca(np.array([x[1] for x in a]))

    def roots(self, m):
        A = self.level(m)[1]
        L, k = len(A), self.k
        C = np.zeros((k * L, k * L))
        C[:k] = np.concatenate(list(A), 1)
        C[k:, :-k] = np.eye(k * (L - 1))
        return np.linalg.eigvals(C)

    def impact(self, own=False, how="chol"):
        """Impact of independent shocks of one standard deviation in each regime."""
        out = []
        for m in range(self.M):
            s = self.Sj[m] if own else self.S
            out.append(np.linalg.cholesky((s + s.T) / 2 + 1e-14 * np.trace(s) * np.eye(self.k)))
        return ca(np.array(out))

    def shocks(self, own=False):
        """Independent shocks behind the residuals."""
        P = self.impact(own)
        if own:
            U = np.linalg.solve(np.einsum("tm,mij->tij", self.g, P), self.E[..., None])[..., 0]
        else:
            U = np.linalg.solve(P[0], self.E.T).T
        return P, ca(U - U.mean(0))

    # ---------------------------------------------------------------- histories
    def start(self, idx, H, F, ahead=None):
        """Histories that end before the periods idx (positions in the sample), the fixed terms that follow them, and the outside switching variable, held when the sample ends."""
        S = self.sys
        L = max(self.levels()[1].shape[1], len(S.sel) if S.exq is None else 1)
        HS = np.array([S.Z[S.s0 + i - L:S.s0 + i] for i in idx])
        T = len(S.D)
        w = np.minimum(np.add.outer(S.s0 + np.asarray(idx), np.arange(H)), T - 1)
        D = S.D[w]
        FS = np.einsum("rhd,mdk->rhmk", D, F)
        EX = np.full((len(idx), H), np.nan) if S.exq is None else S.exq[w]
        return ca(HS), ca(FS), ca(EX)

    def girf(self, idx, j, size, H, R=100, own=False, seed=1):
        F, A = self.levels()
        P, U = self.shocks(own)
        HS, FS, EX = self.start(idx, H + 1, F)
        return _girf(HS, FS, A, self.sys.sel, EX, ca(self.th), self.kind, self.gam, self.sc, P, U, j, float(size), H, R, seed)

    def forecast(self, H, R=2000, own=False, D=None, exq=None, seed=1, quiet=False):
        """Simulated paths after the last period."""
        S = self.sys
        F, A = self.levels()
        P, U = self.shocks(own)
        L = max(A.shape[1], len(S.sel) if S.exq is None else 1)
        D = np.repeat(S.D[-1:], H, 0) if D is None else D
        f = ca(np.einsum("hd,mdk->hmk", D, F))
        ex = np.full(H, np.nan) if S.exq is None else np.asarray(exq if exq is not None else np.full(H, S.exq[-1]), float)
        if quiet:
            U = np.zeros((1, self.k))
        return _fan(ca(S.Z[-L:]), f, A, S.sel, ex, ca(self.th), self.kind, self.gam, self.sc, P, ca(U), H, 1 if quiet else R, seed)

    def settle(self, Y0, H=300):
        """Path without shocks from given starting levels, fixed terms held at their last values."""
        S = self.sys
        F, A = self.levels()
        L = max(A.shape[1], len(S.sel) if S.exq is None else 1)
        f = ca(np.repeat(np.einsum("d,mdk->mk", S.D[-1], F)[None], H, 0))
        ex = np.full(H, np.nan) if S.exq is None else np.full(H, S.exq[-1])
        W = np.empty((H, self.M))
        return _path(ca(np.tile(np.asarray(Y0, float), (L, 1))), f, A, S.sel, ex, ca(self.th), self.kind, self.gam, self.sc, self.impact(), np.zeros((H, self.k)), W), W

    def history(self, own=False):
        """Contribution of each shock to the levels, given the regimes that took place: (n, k, shocks) and the rest."""
        F, A = self.levels()
        P, U = self.shocks(own)
        k, L = self.k, A.shape[1]
        g = self.g
        n = self.n
        AA = np.einsum("tm,mlij->tlij", g, A)
        PP = np.einsum("tm,mij->tij", g, P)
        C = np.zeros((n + L, k, k))
        for t in range(n):
            C[t + L] = PP[t] * U[t]
            for h in range(L):
                C[t + L] += AA[t, h] @ C[t + L - 1 - h]
        C = C[L:]
        return C, self.Z[self.sys.s0:] - C.sum(2), U


# ================================================================ tests
def lrci(x, v, n, level=.95):
    """Values whose likelihood ratio is below the critical value of Hansen (2000)."""
    lr = n * (v - np.nanmin(v))
    cv = LRCV(level)
    w = x[lr <= cv]
    return dict(x=x, lr=lr, cv=cv, lo=float(w.min()), hi=float(w.max()), joined=bool(np.all(np.diff(np.flatnonzero(lr <= cv)) == 1)))


@jit
def _bootdata(kind, Y, W, fit, E, Z0, F, A, sel, th, s0, p, be, vec, D, T, exq, sd, wild):
    """One sample under the null. kind 0: regressors held. 1: levels rebuilt from the estimated system."""
    np.random.seed(sd)
    n, k = E.shape
    U = np.empty((n, k))
    for t in range(n):
        if wild:
            U[t] = E[t] * np.random.randn()
        else:
            U[t] = E[np.random.randint(0, n)]
    if kind == 0:
        return fit + U, W, _switch(Z0, sel, s0) if np.isnan(exq[0]) else exq
    WW = np.empty((n, A.shape[0]))
    ey = np.zeros((A.shape[0], k, k))
    for m in range(A.shape[0]):
        ey[m] = np.eye(k)
    Z = Z0.copy()
    L = max(A.shape[1], len(sel))
    H0 = np.zeros((L, k))
    a = min(L, s0)
    H0[L - a:] = Z0[s0 - a:s0]
    if L > s0:
        for i in range(L - s0):
            H0[i] = Z0[0]
    Z[s0:] = _path(H0, F, A, sel, exq, th, 0, 1., 1., ey, U, WW)
    if np.isnan(Z.sum()):
        return fit + U, W, _switch(Z0, sel, s0) if np.isnan(exq[0]) else exq
    y, w = _design(Z, D, p, be, vec, s0)
    return y, w, _switch(Z, sel, s0) if np.isnan(exq[0]) else exq


@pjit
def _bootlr(kind, Y, W, fit, E, Z0, F, A, sel, th, s0, p, be, vec, D, exq, wild, ia, ib, use0, use1, m0, m1, need, most, het, sW, sY, B, seed):
    """LR of m0 against m1 thresholds in B samples; with m0 = 0 also the mean and the exponential mean over the grid."""
    n, k = Y.shape
    q, qc = len(ia), len(ib)
    R = np.full((B, 3), np.nan)
    for b in prange(B):
        y, w, s = _bootdata(kind, Y, W, fit, E, Z0, F, A, sel, th, s0, p, be, vec, D, len(Z0), exq, seed + b, wild)
        X = np.empty((n, q + qc + k))
        for t in range(n):
            for a in range(q):
                X[t, a] = w[t, ia[a]] / sW[ia[a]]
            for a in range(qc):
                X[t, q + a] = w[t, ib[a]] / sW[ib[a]]
            for a in range(k):
                X[t, q + qc + a] = y[t, a] / sY[a]
        c = _cutgrid(s, need, most)
        if len(c) < 3:
            continue
        C = _cums(X, s, c)
        v0 = _search(C, c, m0, use0, q, qc, n, need, False, het)[1]
        if m0 == 0 and m1 == 1:
            best, tot, ex, z = -np.inf, 0., 0., 0
            L = np.empty(len(c) - 1)
            for i in range(len(c) - 1):
                L[i] = n * (v0 - _value(C, c, np.array([i]), use1, q, qc, n, False, het))
            best = np.nanmax(L)
            for x in L:
                if not np.isnan(x):
                    z += 1
                    tot += x
                    ex += np.exp((x - best) / 2)
            R[b] = np.array([best, tot / max(z, 1), np.log(ex / max(z, 1)) + best / 2])
        else:
            R[b, 0] = n * (v0 - _search(C, c, m1, use1, q, qc, n, need, False, het)[1])
    return R


def regimes(S, M=2, B=199, rebuild=True, wild=True, het=False, seed=1, cb=lambda a: None, most=None):
    """Likelihood ratio tests between numbers of regimes (Hansen 1999; Lo and Zivot 2001), and the sup, mean and exponential statistics of one threshold."""
    out = []
    het = het and not len(S.b)
    vals = {}
    P = [(0, 1)] + ([(0, 2), (1, 2)] if M > 1 else [])
    ex = np.full(S.n, np.nan) if S.exq is None else S.q
    st3 = None
    for h, (a, b) in enumerate(P):
        g = most or (60 if b == 1 else 26)
        c, C, _ = S.grid(g)
        n = S.n
        u = lambda m: S.masks(m)
        v0, v1 = (_search(C, c, m, u(m), len(S.a), len(S.b), n, S.need, False, het)[1] for m in (a, b))
        s = n * (v0 - v1)
        th = S.search(a)[0]
        f = S.fit(th)
        F, A = f.levels()
        Fh = ca(np.einsum("td,mdk->tmk", S.D[S.s0:], F))
        E = ca((f.E - f.E.mean(0)) * math.sqrt(n / max(f.df, n / 4)))
        R = _bootlr(int(rebuild), S.Y, S.W, ca(f.Y - f.E), E, S.Z, Fh, A, S.sel, ca(th), S.s0, S.p, ca(S.beta), S.vec, S.D, ex, wild, S.a, S.b, u(a), u(b), a, b, S.need, g, het, S.sW, S.sY, B, seed + 7919 * h)
        full = n * (S.search(a, het=het)[1] - S.search(b, het=het)[1])
        r = R[np.isfinite(R[:, 0])]
        out.append(dict(a=a, b=b, LR=full, p=((r[:, 0] >= s).sum() + 1) / (len(r) + 1), cv=np.quantile(r[:, 0], [.9, .95, .99]) if len(r) else [np.nan] * 3, draws=r[:, 0], grid=s))
        if (a, b) == (0, 1):
            L = n * (v0 - np.array([_value(C, c, np.array([i]), u(1), len(S.a), len(S.b), n, False, het) for i in range(len(c) - 1)]))
            L = L[np.isfinite(L)]
            t = [L.max(), L.mean(), math.log(np.exp((L - L.max()) / 2).mean()) + L.max() / 2]
            st3 = [(nm, t[i], ((r[:, i] >= t[i]).sum() + 1) / (len(r) + 1), np.quantile(r[:, i], [.9, .95, .99]) if len(r) else [np.nan] * 3) for i, nm in enumerate(("Largest value", "Mean", "Exponential mean"))]
        cb((h + 1) / len(P))
    return out, st3


@jit
def _arranged(Y, X, o, m0):
    """Standardised one-step errors of recursive least squares through the observations in the order o."""
    n, q = X.shape
    k = Y.shape[1]
    A = np.zeros((q, q))
    b = np.zeros((q, k))
    for t in range(m0):
        i = o[t]
        A += np.outer(X[i], X[i])
        b += np.outer(X[i], Y[i])
    P = np.linalg.inv(A)
    B = P @ b
    E = np.empty((n - m0, k))
    for t in range(m0, n):
        x = X[o[t]].copy()
        Px = P @ x
        d = 1 + x @ Px
        e = Y[o[t]] - B.T @ x
        E[t - m0] = e / np.sqrt(d)
        P = P - np.outer(Px, Px) / d
        B = B + np.outer(Px, e) / d
    return E


def tsay(S, q=None, m0=None, X=None):
    """C(d) of Tsay (1998): the errors of the arranged regression are explained by the regressors only when there is a threshold."""
    X = S.W if X is None else X
    s = np.sqrt((X ** 2).mean(0))
    X = ca(X / np.where(s > 0, s, 1))
    n, K = X.shape
    o = np.argsort(S.q if q is None else q, kind="mergesort")
    m0 = m0 or min(max(int(3 * math.sqrt(n)), K + 5), n - K - S.k - 5)
    if m0 < K + 2:
        return None
    try:
        E = _arranged(S.Y, X, o, m0)
    except Exception:
        return None
    x = X[o[m0:]]
    u = E - x @ np.linalg.lstsq(x, E, rcond=None)[0]
    m = len(E)
    c = (m - K) * (np.linalg.slogdet(E.T @ E / m)[1] - np.linalg.slogdet(u.T @ u / m)[1])
    df = S.k * K
    return float(c), df, float(stats.chi2.sf(c, df))


def rao(S0, S1, k, r, ve):
    """F form of Wilks' ratio."""
    c = k * k + r * r - 5
    s = math.sqrt((k * k * r * r - 4) / c) if c > 0 and k * k * r * r > 4 else 1.
    a = ve - (k - r + 1) / 2
    d1, d2 = k * r, a * s - k * r / 2 + 1
    if d2 <= 0:
        return np.nan, d1, np.nan, np.nan
    l = math.exp((np.linalg.slogdet(S1)[1] - np.linalg.slogdet(S0)[1]) / s)
    F = (1 - l) / l * d2 / d1
    return float(F), d1, float(d2), float(stats.f.sf(max(F, 0), d1, d2))


def added(Y, X0, X1, own=None):
    """System test that the columns X1 add nothing: LM, LR, F of Rao, and the F of each equation. own(j): regressors of the null that belong to equation j alone."""
    n, k = Y.shape
    sc = lambda A: A / np.where(np.sqrt((A ** 2).mean(0)) > 0, np.sqrt((A ** 2).mean(0)), 1)
    X0, X1 = sc(X0), sc(X1)
    E0, E1, eq = np.empty((n, k)), np.empty((n, k)), []
    rm, ve = 0, n
    for j in range(k):
        A = X0 if own is None else np.column_stack([X0, sc(own(j))])
        U, s, _ = np.linalg.svd(A, full_matrices=False)
        U = U[:, s > 1e-9 * s[0]]
        V = X1 - U @ (U.T @ X1)
        u, s, _ = np.linalg.svd(V, full_matrices=False)
        u = u[:, s > 1e-7 * max(np.sqrt((X1 ** 2).sum()), 1)]
        e0 = Y[:, j] - U @ (U.T @ Y[:, j])
        e1 = e0 - u @ (u.T @ e0)
        E0[:, j], E1[:, j] = e0, e1
        r, f = u.shape[1], n - U.shape[1] - u.shape[1]
        if r and f > 0:
            F = (e0 @ e0 - e1 @ e1) / r / (e1 @ e1 / f)
            eq.append((float(F), r, f, float(stats.f.sf(max(F, 0), r, f))))
        else:
            eq.append((np.nan, r, f, np.nan))
        rm, ve = max(rm, r), min(ve, f)
    if not rm or ve <= k:
        return dict(LM=np.nan, df=k * rm, pLM=np.nan, LR=np.nan, pLR=np.nan, F=np.nan, d1=k * rm, d2=np.nan, p=np.nan, eq=eq, E0=E0)
    S0, S1 = E0.T @ E0, E1.T @ E1
    lm = n * (k - np.trace(np.linalg.solve(S0, S1)))
    lr = n * (np.linalg.slogdet(S0)[1] - np.linalg.slogdet(S1)[1])
    F, d1, d2, p = rao(S0, S1, k, rm, ve)
    d = k * rm
    return dict(LM=float(lm), df=d, pLM=float(stats.chi2.sf(lm, d)), LR=float(lr), pLR=float(stats.chi2.sf(lr, d)), F=F, d1=d1, d2=d2, p=p, eq=eq, E0=E0)


def linearity(Y, W, z, order=3):
    """Terasvirta and Yang (2014): linearity against a smooth transition in z, and the sequence that chooses its shape."""
    z = (z - z.mean()) / z.std()
    T = [W * z[:, None] ** j for j in range(1, 4)]
    h = np.column_stack
    if order == 1:
        return [("Linear against one transition, first order", added(Y, W, T[0]))]
    if order == 2:
        return [("Linear against one transition, second order", added(Y, W, h(T[:2]))), ("H03: second power", added(Y, h([W, T[0]]), T[1])), ("H02: first power", added(Y, W, T[0]))]
    return [("Linear against one transition", added(Y, W, h(T))), ("H04: third power", added(Y, h([W, T[0], T[1]]), T[2])), ("H03: second power, no third", added(Y, h([W, T[0]]), T[1])), ("H02: first power, no second and third", added(Y, W, T[0]))]


def shape(L):
    """Logistic or exponential from the sequence of Terasvirta (1994)."""
    p = {a[:3]: b["p"] for a, b in L[1:]}
    if len(p) < 3:
        return "lstr1", p
    return ("estr" if p["H03"] < min(p["H04"], p["H02"]) else "lstr1"), p


def wildlin(Y, W, z, B=299, order=3, seed=1):
    """Wild bootstrap of the F of linearity."""
    z = (z - z.mean()) / z.std()
    X1 = np.column_stack([W * z[:, None] ** j for j in range(1, order + 1)])
    s = np.sqrt((W ** 2).mean(0))
    U, a, _ = np.linalg.svd(W / np.where(s > 0, s, 1), full_matrices=False)
    U = U[:, a > 1e-9 * a[0]]
    V = X1 / np.sqrt((X1 ** 2).mean(0)).clip(1e-300)
    V = V - U @ (U.T @ V)
    u, a, _ = np.linalg.svd(V, full_matrices=False)
    u = u[:, a > 1e-7 * math.sqrt(V.size)]
    E = Y - U @ (U.T @ Y)
    n, k = Y.shape
    rg = np.random.default_rng(seed)

    def st(e):
        e = e - U @ (U.T @ e)
        f = e - u @ (u.T @ e)
        return np.linalg.slogdet(e.T @ e)[1] - np.linalg.slogdet(f.T @ f)[1]
    s0 = st(E)
    d = np.array([st(E * rg.standard_normal((n, 1))) for _ in range(B)])
    return n * s0, n * d, float(((d >= s0).sum() + 1) / (B + 1))


# ================================================================ smooth transition
def trans(z, kind, gam, c, sc):
    if kind == 1:
        return 1 / (1 + np.exp(np.clip(-gam * (z - c[0]) / sc, -700, 700)))
    if kind == 2:
        return 1 - np.exp(-gam * (z - c[0]) ** 2 / sc ** 2)
    return 1 / (1 + np.exp(np.clip(-gam * (z - c[0]) * (z - c[1]) / sc ** 2, -700, 700)))


@jit
def _ldg(A, g, q, qc):
    """ln det of the covariance of the smooth model: regressors w, g w, then the ones that do not change."""
    n, m = A.shape
    k = m - q - qc
    X = np.empty((n, 2 * q + qc + k))
    X[:, :q] = A[:, :q]
    for a in range(q):
        X[:, q + a] = A[:, a] * g
    X[:, 2 * q:] = A[:, q:]
    return _ldet(_schur(X.T @ X, np.arange(2 * q + qc), 2 * q + qc) / n)


def smooth(S, kind=1, fix=None, trim=.1, gmax=100., most=40):
    """Threshold and speed of the transition by least squares of the system: grid, then a local search."""
    _, _, A = S.grid(400)
    z, q, qc = S.q, len(S.a), len(S.b)
    sc = float(z.std(ddof=1))
    G = [fix] if fix else np.exp(np.linspace(math.log(.5), math.log(gmax), 14))
    cs = np.unique(np.quantile(z, np.linspace(trim, 1 - trim, most if kind < 3 else 16)))
    P = [(c,) for c in cs] if kind < 3 else [(a, b) for i, a in enumerate(cs) for b in cs[i + 1:]]
    f = lambda g, c: _ldg(A, trans(z, kind, g, c, sc), q, qc)
    L = np.array([[f(g, c) for c in P] for g in G])
    L = np.where(np.isfinite(L), L, np.inf)
    if not np.isfinite(L).any():
        raise ModelError("The smooth transition cannot be estimated: too few periods on one side of it.")
    lo, hi = np.quantile(z, [trim, 1 - trim])
    best = None
    for w in np.argsort(L.ravel())[:3]:
        i, j = np.unravel_index(w, L.shape)

        def h(x):
            g = fix or math.exp(x[0])
            c = x if fix else x[1:]
            if min(c) < lo or max(c) > hi or g > gmax * 1.0001 or g < .05:
                return 1e6
            v = f(g, c)
            return v if np.isfinite(v) else 1e6
        x0 = np.r_[[] if fix else [math.log(G[i])], P[j]]
        st = np.array([x0] + [x0 + np.eye(len(x0))[a] * (.4 if a == 0 and not fix else .15 * sc) for a in range(len(x0))])
        o = optimize.minimize(h, x0, method="Nelder-Mead", options=dict(maxiter=600, xatol=1e-7, fatol=1e-11, initial_simplex=st))
        x, v = (o.x, o.fun) if o.fun <= L[i, j] else (x0, L[i, j])
        if best is None or v < best[1]:
            best = x, v
    x, v = best
    g = fix or math.exp(x[0])
    c = np.sort(x if fix else x[1:])
    w = trans(z, kind, g, c, sc)
    F = S.fit(c, G=np.column_stack([1 - w, w]), info=dict(kind=kind, gam=float(g), sc=sc))
    F.th = np.asarray(c, float)
    F.fixed = bool(fix)
    F.surface = (np.array(G, float), [p[0] for p in P] if kind < 3 else None, L + 2 * np.log(S.sY).sum())
    F.gmax = gmax
    if fix:
        F.npar -= 1
        F.crit()
    return F


def dtrans(F):
    """Derivatives of the weight of the second regime with respect to the speed and the locations."""
    z, g, c, s = F.sys.q, F.gam, F.th, F.sc
    w = F.g[:, 1]
    if F.kind == 1:
        d = w * (1 - w)
        D = [d * (z - c[0]) / s, -d * g / s]
    elif F.kind == 2:
        e = 1 - w
        D = [e * (z - c[0]) ** 2 / s ** 2, -e * 2 * g * (z - c[0]) / s ** 2]
    else:
        d = w * (1 - w)
        D = [d * (z - c[0]) * (z - c[1]) / s ** 2, -d * g * (z - c[1]) / s ** 2, -d * g * (z - c[0]) / s ** 2]
    return D[1:] if F.fixed else D


def gradient(F):
    """Regressors common to all equations and those of equation j: the gradient of the smooth model."""
    De = F.sys.W @ (F.B[1] - F.B[0])
    D = dtrans(F)
    return F.X, lambda j: np.column_stack([De[:, j] * d for d in D])


def transse(F, robust=True):
    """Covariance of all the parameters of the smooth model: vec(C), then speed and locations."""
    D = dtrans(F)
    m, n, k, q = len(D), F.n, F.k, F.q
    De = F.sys.W @ (F.B[1] - F.B[0])
    Si = np.linalg.inv(F.S)
    s = np.sqrt((F.X ** 2).mean(0))
    s[s == 0] = 1
    X = F.X / s
    J = np.zeros((n, k, k * q + m))
    for j in range(k):
        J[:, j, j * q:(j + 1) * q] = X
        for a in range(m):
            J[:, j, k * q + a] = De[:, j] * D[a]
    sd = np.sqrt((J[:, :, k * q:] ** 2).mean((0, 1)))
    J[:, :, k * q:] /= sd
    H = np.einsum("tja,ji,tib->ab", J, Si, J, optimize=True)
    V = np.linalg.pinv(H, hermitian=True)
    if robust:
        U = np.einsum("tja,ji,ti->ta", J, Si, F.E, optimize=True)
        V = V @ (U.T @ U) @ V * n / F.df
    d = np.r_[np.tile(s, k), sd]
    return V / np.outer(d, d)


def evaluate(F, q=4, z=None):
    """The three tests of Terasvirta and Yang (2014): no serial correlation, no transition left, constant coefficients."""
    X, own = gradient(F) if F.kind else (F.X, None)
    n, k = F.n, F.k
    W = F.sys.W
    out = []
    L = [np.vstack([np.zeros((a, k)), F.E[:-a]]) for a in range(1, q + 1)]
    for a in sorted({1, 2, q}):
        out.append((f"No serial correlation up to lag {a}" if a > 1 else "No serial correlation, lag 1", added(F.E, X, np.column_stack(L[:a]), own)))
    for nm, v in (("No other transition, same variable", F.sys.q if z is None else z), ("Constant coefficients, change with time", np.arange(1., n + 1) / n)):
        v = (v - v.mean()) / v.std()
        for m, t in ((1, "first power"), (3, "three powers")):
            if n > X.shape[1] + m * W.shape[1] + 2 * k + 5:
                out.append((f"{nm}, {t}", added(F.E, X, np.column_stack([W * v[:, None] ** j for j in range(1, m + 1)]), own)))
    return out


def movingcov(F, maxit=60):
    """Covariance that also moves with the transition, S(t) = (1 - G) S1 + G S2 (Auerbach and Gorodnichenko 2012), by maximum likelihood, one block at a time."""
    n, k = F.n, F.k
    g = F.g[:, 1]
    il = np.tril_indices(k)
    X, Y = F.X, F.Y
    sx = np.sqrt((X ** 2).mean(0)).clip(1e-300)
    sy = Y.std(0)
    X, Y = X / sx, Y / sy
    q = X.shape[1]

    def un(x):
        m = len(il[0])
        L1, L2 = np.zeros((k, k)), np.zeros((k, k))
        L1[il], L2[il] = x[:m], x[m:]
        return L1, L2

    def nll(x, E):
        L1, L2 = un(x)
        S = (1 - g)[:, None, None] * (L1 @ L1.T) + g[:, None, None] * (L2 @ L2.T)
        sg, ld = np.linalg.slogdet(S)
        if (sg <= 0).any():
            return 1e10, np.zeros_like(x)
        Si = np.linalg.inv(S)
        u = np.einsum("tij,tj->ti", Si, E)
        A = Si - np.einsum("ti,tj->tij", u, u)
        G1, G2 = np.einsum("t,tij->ij", 1 - g, A), np.einsum("t,tij->ij", g, A)
        return .5 * (ld.sum() + (u * E).sum()), np.r_[(G1 @ L1)[il], (G2 @ L2)[il]]
    C = np.linalg.lstsq(X, Y, rcond=None)[0]
    E = Y - X @ C
    c0 = np.linalg.cholesky(E.T @ E / n)
    x = np.r_[c0[il], c0[il]]
    l0 = nll(x, E)[0]
    lh = l0
    for it in range(maxit):
        o = optimize.minimize(nll, x, args=(E,), jac=True, method="BFGS", options=dict(maxiter=200, gtol=1e-6))
        x = o.x
        L1, L2 = un(x)
        Si = np.linalg.inv((1 - g)[:, None, None] * (L1 @ L1.T) + g[:, None, None] * (L2 @ L2.T))
        H = np.einsum("tij,ta,tb->iajb", Si, X, X, optimize=True).reshape(k * q, k * q)
        b = np.einsum("tij,ta,tj->ia", Si, X, Y, optimize=True).ravel()
        C = np.linalg.solve(H, b).reshape(k, q).T
        E = Y - X @ C
        l1 = nll(x, E)[0]
        if lh - l1 < 1e-7 * abs(lh):
            break
        lh = l1
    d = np.diag(sy)
    lr = 2 * (l0 - l1)
    f = k * (k + 1) // 2
    return dict(C=C * sy / sx[:, None], S1=d @ L1 @ L1.T @ d, S2=d @ L2 @ L2.T @ d, lr=float(lr), df=f, p=float(stats.chi2.sf(lr, f)), ll=float(-l1 - n * np.log(sy).sum() - n * k / 2 * math.log(2 * math.pi)), it=it + 1)


def usecov(F, m):
    """Replaces the coefficients and the covariances by those with a moving covariance."""
    F.C = m["C"]
    F.sols()
    F.Sj = np.array([m["S1"], m["S2"]])
    F.ll = m["ll"]
    F.npar += F.k * (F.k + 1) / 2
    K = F.npar + F.k * (F.k + 1) / 2
    F.ic = dict(k=K, ll=F.ll, aic=-2 * F.ll + 2 * K, bic=-2 * F.ll + math.log(F.n) * K, hq=-2 * F.ll + 2 * math.log(math.log(F.n)) * K)
    return F


# ================================================================ bands of the regime responses
@pjit
def _bootirf(X, fit, E, ia, G_, adj, k, M, H, B, wild, own, seed, vec, be, d, p, sW):
    """Fixed-design bootstrap of the responses inside each regime. ia (M, K): row of each regressor in X or -1."""
    n = len(E)
    out = np.full((B, M, H + 1, k, k), np.nan)
    XtX = np.linalg.inv(X.T @ X)
    PX = XtX @ X.T
    K = ia.shape[1]
    L = p + vec
    for b in prange(B):
        np.random.seed(seed + b)
        Y = np.empty((n, k))
        for t in range(n):
            if wild:
                Y[t] = fit[t] + E[t] * np.random.randn()
            else:
                Y[t] = fit[t] + E[np.random.randint(0, n)]
        C = PX @ Y
        e = Y - X @ C
        for m in range(M):
            S = np.zeros((k, k))
            c = 0.
            for t in range(n):
                w = G_[t, m] if own else 1.
                if w > 0:
                    S += w * np.outer(e[t], e[t])
                    c += w
            P = adj[m] @ chol(S / max(c, 1.))
            Bm = np.zeros((K, k))
            for v in range(K):
                if ia[m, v] >= 0:
                    Bm[v] = C[ia[m, v]] / sW[ia[m, v]]
            A = np.zeros((L, k, k))
            if vec:
                A[0] = np.eye(k) + np.outer(Bm[d], be)
                for h in range(p):
                    G = Bm[d + 1 + h * k:d + 1 + (h + 1) * k].T
                    A[h] += G
                    A[h + 1] -= G
            else:
                for h in range(p):
                    A[h] = Bm[d + h * k:d + (h + 1) * k].T
            Q = np.zeros((H + 1, k, k))
            Q[0] = np.eye(k)
            for h in range(1, H + 1):
                for j in range(min(L, h)):
                    Q[h] += Q[h - 1 - j] @ A[j]
            for h in range(H + 1):
                out[b, m, h] = Q[h] @ P
    return out


def irf(F, H, B=300, wild=True, own=True, seed=1):
    """Responses of the linear system of each regime, as if it never left it, with bootstrap draws: (M, H + 1, k, k) and (B, M, ...)."""
    from .vsys import ma
    P = F.impact(own)
    A = F.levels()[1]
    est = np.array([np.einsum("hij,jl->hil", ma(A[m], H), P[m]) for m in range(F.M)])
    if not B:
        return est, None
    S = F.sys
    s = np.sqrt((F.X ** 2).mean(0))
    s[s == 0] = 1
    ia = np.array([[-1 if (a := F.at(m, v)) is None else a for v in range(S.K)] for m in range(F.M)])
    X = ca(F.X / s)
    Sw = np.einsum("tm,ti,tj->mij", F.g, F.E, F.E) / F.g.sum(0)[:, None, None]
    adj = ca(np.array([P[m] @ np.linalg.inv(np.linalg.cholesky(Sw[m])) if own else np.eye(F.k) for m in range(F.M)]))
    D = _bootirf(X, ca(F.Y - F.E), ca(F.E * math.sqrt(F.n / F.df)), ia, ca(F.g), adj, F.k, F.M, H, B, wild, own, seed, S.vec, ca(S.beta), S.d, S.p, s)
    return est, D[np.isfinite(D).all((1, 2, 3, 4))]


def refits(F, B=60, wild=True, restrict=None, het=False, seed=1, most=60, cb=lambda a: None):
    """The estimated threshold system rebuilt from its own errors and estimated again, thresholds included. Returns the fits that worked."""
    S = F.sys
    rg = np.random.default_rng(seed)
    f, A = F.levels()
    Fh = ca(np.einsum("td,mdk->tmk", S.D[S.s0:], f))
    ey = ca(np.repeat(np.eye(F.k)[None], F.M, 0))
    L = max(A.shape[1], len(S.sel) if S.exq is None else 1)
    E = F.E - F.E.mean(0)
    ex = np.full(S.n, np.nan) if S.exq is None else S.q
    out = []
    for b in range(B):
        if wild:
            U = E * rg.standard_normal((S.n, 1))
        else:
            U = E[rg.integers(0, S.n, S.n)]
        W = np.empty((S.n, F.M))
        z = _path(ca(S.Z[S.s0 - L:S.s0]), Fh, A, S.sel, ex, ca(F.th), F.kind, F.gam, F.sc, ey, ca(U), W)
        if not np.isfinite(z).all():
            continue
        Z = S.Z.copy()
        Z[S.s0:] = z
        try:
            s = Switch(Z, S.D, S.p, S.beta if S.vec else None, S.sel if S.exq is None else None, S.exq, tuple({S.block[i] for i in S.a}), S.trim, S.s0)
            if F.kind:
                g = smooth(s, F.kind, F.gam if F.fixed else None, most=12)
            else:
                g = s.fit(s.search(len(F.th), most if len(F.th) == 1 else 24, restrict, het)[0], restrict)
            out.append(g)
        except (ModelError, np.linalg.LinAlgError, ValueError):
            continue
        cb((b + 1) / B)
    return out


# ================================================================ choosing the system
def order(Z, D, ps, cands, trim=.1, het=False, beta=None, ch=("det", "ec", "lag")):
    """Criteria of the linear and the two-regime system for each number of lags and each threshold variable, on the same periods. cands: list of (name, delay, sel or None, exq or None)."""
    s0 = max([max(ps) + (beta is not None)] + [len(c[2]) for c in cands if c[2] is not None] + [int(np.flatnonzero(np.isfinite(c[3]))[0]) for c in cands if c[3] is not None])
    lin, thr = [], []
    for p in ps:
        done = False
        for nm, d, sel, ex in cands:
            try:
                S = Switch(Z, D, p, beta, sel, ex, ch, trim, s0)
                if not done:
                    f = S.fit([])
                    lin.append(dict(p=p, **f.ic))
                    done = True
                t, v, c = S.search(1, 60, None, het)
                f = S.fit(t)
                thr.append(dict(p=p, name=nm, d=d, th=float(t[0]), n1=int((f.r == 0).sum()), n2=int((f.r == 1).sum()), **f.crit(het)))
            except (ModelError, np.linalg.LinAlgError):
                continue
    return lin, thr


def covariances(F):
    """Equal covariance matrices in all the regimes: likelihood ratio with Box's correction."""
    k = F.k
    nj = np.array([(F.r == m).sum() for m in range(F.M)], float) - F.q / F.M
    if (nj <= k + 1).any():
        return None
    Sj = [(F.E[F.r == m]).T @ F.E[F.r == m] / a for m, a in enumerate(nj)]
    Sp = sum(a * s for a, s in zip(nj, Sj)) / nj.sum()
    L = nj.sum() * np.linalg.slogdet(Sp)[1] - sum(a * np.linalg.slogdet(s)[1] for a, s in zip(nj, Sj))
    G = F.M
    c = 1 - (2 * k * k + 3 * k - 1) / (6 * (k + 1) * (G - 1)) * ((1 / nj).sum() - 1 / nj.sum())
    df = k * (k + 1) * (G - 1) // 2
    return float(L * c), df, float(stats.chi2.sf(L * c, df))


# ================================================================ threshold cointegration tests
def seotest(Z, D, p, beta, trim=.1, B=299, wild=False, seed=1, most=40):
    """Sup-Wald of Seo (2006): no error correction at all against error correction outside a band, with a bootstrap that keeps the system in changes."""
    Y, W = _design(ca(Z), ca(D), p, ca(np.asarray(beta, float)), 1, p + 1)
    d = D.shape[1]
    X = np.delete(W, d, 1)
    w = W[:, d]
    R = _seo(Y, ca(X), ca(w), trim, most)
    C = np.linalg.lstsq(X, Y, rcond=None)[0]
    E = Y - X @ C
    n, k = Y.shape
    A = np.array([C[d + h * k:d + (h + 1) * k].T for h in range(p)]).reshape(p, k, k)
    F = D[p + 1:] @ C[:d]
    dr = _seoboot(ca(Z[:p + 1]), ca(F), ca(A), ca((E - E.mean(0)) * math.sqrt(n / (n - X.shape[1]))), ca(D), p, ca(np.asarray(beta, float)), trim, most, wild, B, seed)
    dr = dr[np.isfinite(dr[:, 0])]
    s = [float(a) for a in R[:3]]
    nm = ("Two thresholds, no adjustment inside the band", "One threshold, adjustment on both sides", "One threshold, score form")
    return dict(rows=[(nm[i], s[i], ((dr[:, i] >= s[i]).sum() + 1) / (len(dr) + 1), np.quantile(dr[:, i], [.9, .95, .99])) for i in range(3)], draws=dr, tau=(float(R[3]), float(R[4])), tau1=float(R[5]))


@jit
def _seo(Y, X, w, trim, most):
    """Largest Wald statistic of the two adjustment columns: over pairs of thresholds and over one threshold."""
    n, k = Y.shape
    XX = np.linalg.inv(X.T @ X)
    E = Y - X @ (XX @ (X.T @ Y))
    c = _cutgrid(w, max(int(trim * n), 3), most)
    s = np.sort(w)
    o = np.argsort(w)
    G = len(c) - 1
    K = X.shape[1]
    # cross products of w with X and E cumulated in the order of w
    XW, EW, WW = np.zeros((G + 1, K)), np.zeros((G + 1, k)), np.zeros(G + 1)
    a, b, v = np.zeros(K), np.zeros(k), 0.
    j = 0
    for i in range(n + 1):
        while j <= G and c[j] == i:
            XW[j], EW[j], WW[j] = a, b, v
            j += 1
        if i < n:
            t = o[i]
            a = a + X[t] * w[t]
            b = b + E[t] * w[t]
            v += w[t] ** 2
    S0 = E.T @ E
    best, b1, b2 = -1., -1., -1.
    r1 = r2 = r3 = 0.
    S0i = np.linalg.inv(S0 / n)
    for i in range(G):
        for j in range(i, G):
            x1, x2 = XW[i], XW[G] - XW[j]
            M = np.empty((2, 2))
            p1, p2 = XX @ x1, XX @ x2
            M[0, 0] = WW[i] - x1 @ p1
            M[1, 1] = WW[G] - WW[j] - x2 @ p2
            M[0, 1] = M[1, 0] = -(x1 @ p2)
            de = M[0, 0] * M[1, 1] - M[0, 1] ** 2
            if not de > 1e-10 * M[0, 0] * M[1, 1]:
                continue
            U = np.empty((2, k))
            U[0], U[1] = EW[i], EW[G] - EW[j]
            Mi = np.empty((2, 2))
            Mi[0, 0], Mi[1, 1] = M[1, 1] / de, M[0, 0] / de
            Mi[0, 1] = Mi[1, 0] = -M[0, 1] / de
            Q = U.T @ Mi @ U
            S = (S0 - Q) / n
            W = np.trace(np.linalg.solve(S, Q))
            if W > best:
                best, r1, r2 = W, s[c[i] - 1], s[c[j] - 1]
            if i == j and W > b1:
                b1, r3 = W, s[c[i] - 1]
            if i == j:
                b2 = max(b2, np.trace(S0i @ Q))
    return best, b1, b2, r1, r2, r3


@pjit
def _seoboot(Z0, F, A, E, D, p, be, trim, most, wild, B, seed):
    n, k = E.shape
    out = np.full((B, 3), np.nan)
    d = D.shape[1]
    for b in prange(B):
        np.random.seed(seed + b)
        Z = np.empty((n + p + 1, k))
        Z[:p + 1] = Z0
        for t in range(n):
            i = t if wild else np.random.randint(0, n)
            m = np.random.randn() if wild else 1.
            for a in range(k):
                v = F[t, a] + E[i, a] * m
                for h in range(p):
                    for c in range(k):
                        v += A[h, a, c] * (Z[t + p - h, c] - Z[t + p - 1 - h, c])
                Z[t + p + 1, a] = Z[t + p, a] + v
        Y, W = _design(Z, D, p, be, 1, p + 1)
        X = np.empty((n, W.shape[1] - 1))
        X[:, :d] = W[:, :d]
        X[:, d:] = W[:, d + 1:]
        r = _seo(Y, X, W[:, d].copy(), trim, most)
        out[b, 0], out[b, 1], out[b, 2] = r[0], r[1], r[2]
    return out


def sls(S, scale=1.):
    """Smoothed least squares of Seo (2011): the step is replaced by a normal kernel whose width falls with the sample, which gives valid standard errors of the slopes."""
    w = S.q
    h = scale * w.std(ddof=1) * S.n ** -.2
    _, _, A = S.grid(400)
    c = np.sort(w)[S.grid(400)[0][:-1] - 1]
    f = lambda g: _ldg(A, stats.norm.cdf((w - g) / h), len(S.a), len(S.b))
    v = np.array([f(g) for g in c])
    i = int(np.nanargmin(v))
    a, b = c[max(i - 1, 0)], c[min(i + 1, len(c) - 1)]
    g = optimize.minimize_scalar(f, bounds=(a, b), method="bounded", options=dict(xatol=1e-10 * (1 + abs(a)))).x if b > a else c[i]
    g = g if f(g) <= v[i] else c[i]
    G = stats.norm.cdf((w - g) / h)
    F = S.fit([g], G=np.column_stack([1 - G, G]), info=dict(kind=0))
    return F, float(g), float(h), (c, v + 2 * np.log(S.sY).sum())


@jit
def _pairs(C, cuts, use, q, qc, n, need, equal, het):
    G = len(cuts) - 1
    V = np.full((G, G), np.nan)
    for i in range(G):
        for j in range(i + 1, G):
            if cuts[j] - cuts[i] >= need:
                V[i, j] = _value(C, cuts, np.array([i, j]), use, q, qc, n, equal, het)
    return V


def pairs(S, restrict=None, most=60):
    """ln det of the covariance for every pair of thresholds."""
    c, C, _ = S.grid(most)
    V = _pairs(C, c, S.masks(2, restrict), len(S.a), len(S.b), S.n, S.need, restrict in ("equal", "both"), False)
    return np.sort(S.q)[c[:-1] - 1], V + 2 * np.log(S.sY).sum()


def joint(make, b0, se, m, restrict=None, G=61, width=4.):
    """Cointegrating vector and thresholds together (Hansen and Seo 2002). make(beta) gives the system; beta = (1, b)."""
    b0, se = np.asarray(b0, float), np.maximum(np.asarray(se, float), 1e-6 * (1 + np.abs(b0)))
    f = lambda b: make(np.r_[1., b]).search(m, 100 if m == 1 else 26, restrict)[1]
    path = None
    b, v = b0.copy(), f(b0)
    for turn in range(1 if len(b0) == 1 else 3):
        old = b.copy()
        for i in range(len(b0)):
            g = np.linspace(b0[i] - width * se[i], b0[i] + width * se[i], G if len(b0) == 1 else 25)
            L = np.full(len(g), np.nan)
            for a, x in enumerate(g):
                c = b.copy()
                c[i] = x
                try:
                    L[a] = f(c)
                except ModelError:
                    continue
            if len(b0) == 1:
                path = g, L
            if np.nanmin(L) < v:
                v, b[i] = float(np.nanmin(L)), g[int(np.nanargmin(L))]
        if np.allclose(b, old):
            break
    return b, v, path


def outsample(S, F, H, make):
    """One-step forecasts of the last H periods with the coefficients of the earlier part: regimes, one regime, no change. make(n): the same system on the first n periods and its fit."""
    s, f = make(S.T - H)
    k0 = S.n - H
    g = trans(S.q, f.kind, f.gam, f.th, f.sc) if f.kind else None
    w = np.column_stack([1 - g, g]) if f.kind else (np.array([(x > f.th).sum() for x in S.q])[:, None] == np.arange(f.M)).astype(float)
    P1 = np.einsum("tm,tv,mvk->tk", w, S.W, f.B)[k0:]
    X = S.W / S.sW
    P0 = X[k0:] @ np.linalg.lstsq(X[:k0], S.Y[:k0], rcond=None)[0]
    return S.Y[k0:], P1, P0


def bootsys(F, B=199, q=4, seed=1):
    """Tests of the errors with samples that hold the regimes and the regressors: wild for serial correlation, resampled for ARCH, normal for normality."""
    from . import vsys as V
    X = F.X
    s = np.sqrt((X ** 2).mean(0))
    U = np.linalg.qr(X / np.where(s > 0, s, 1))[0]
    n, k = F.E.shape

    class M:
        pass
    m = M()
    m.X = X

    def st(E, w):
        m.E = E
        return V.serial(m, q)["lm"] if w == 0 else (V.march(E, q) or [np.nan])[0] if w == 1 else V.normal(E)[2][1]
    rg = np.random.default_rng(seed)
    C = np.linalg.cholesky(F.S)
    out = []
    for w, nm in enumerate((f"Serial correlation, lags 1 to {q}: LM", f"Multivariate ARCH, lags 1 to {q}", "Normality: Jarque-Bera, both")):
        o = st(F.E, w)
        d = np.empty(B)
        for b in range(B):
            e = F.E * rg.choice([-1., 1.], (n, 1)) if w == 0 else F.E[rg.integers(0, n, n)] if w == 1 else rg.standard_normal((n, k)) @ C.T
            d[b] = st(e - U @ (U.T @ e), w)
        out.append((nm, o, float(((d >= o).sum() + 1) / (B + 1)), d))
    return out
