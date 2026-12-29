"""Vector autoregressions and error-correction systems: estimation, tests, seven ways to identify shocks, bootstrap bands, variance shares, historical decomposition, forecasts, scenarios."""
import copy
import math
import numpy as np
from scipy import optimize, stats
from .base import ModelError
from .nbx import jit, ca

IDS = {"chol": "Recursive (Cholesky)", "gen": "Generalised (order does not matter)", "raw": "Ordinary (the error of one equation alone)", "long": "Long-run restrictions (Blanchard-Quah)", "short": "Zero restrictions on the first period", "sign": "Sign restrictions", "vol": "Change of volatility", "iv": "External instrument"}
BOOT = {"iid": "Resampled residuals", "wild": "Wild", "wnorm": "Wild, normal weights", "wmam": "Wild, Mammen weights", "block": "Moving blocks"}


@jit
def _sim(Y0, F, A, E):
    """y(t) = F(t) + sum A_j y(t-j) + e(t)."""
    p, n = len(Y0), len(E)
    k = Y0.shape[1]
    Y = np.empty((n + p, k))
    Y[:p] = Y0
    for t in range(n):
        for i in range(k):
            v = F[t, i] + E[t, i]
            for j in range(len(A)):
                for m in range(k):
                    v += A[j, i, m] * Y[t + p - 1 - j, m]
            Y[t + p, i] = v
    return Y


@jit
def ma(A, H):
    """Moving-average matrices 0..H."""
    p, k = A.shape[0], A.shape[1]
    P = np.zeros((H + 1, k, k))
    P[0] = np.eye(k)
    for h in range(1, H + 1):
        for j in range(min(p, h)):
            P[h] += P[h - 1 - j] @ A[j]
    return P


class Sys:
    """Common to both systems: A (p, k, k), deterministic part Dt (values of the fixed terms times their coefficients), E, S."""

    def irf(self, P, H, cum=False):
        R = np.einsum("hij,jl->hil", ma(ca(self.A), H), P)
        return np.cumsum(R, 0) if cum else R

    def impact(self, how, **o):
        return impact(self.A, self.S, self.E, how, **o)


class Var(Sys):
    def __init__(self, Z, p, D):
        T, k = Z.shape
        self.Z, self.p, self.k, self.D, self.T = Z, p, k, D, T
        self.nd = D.shape[1]
        L = [Z[p - j:T - j] for j in range(1, p + 1)]
        self.X = np.column_stack([D[p:]] + L)
        self.Y = Z[p:]
        self.n, self.q = self.X.shape
        if self.n < self.q + k + 3:
            raise ModelError(f"Only {self.n} usable periods for {self.q} coefficients in each equation. Use fewer lags or fewer series.")
        s = np.sqrt((self.X ** 2).mean(0))
        s[s == 0] = 1
        G = (self.X / s).T @ (self.X / s)
        if np.linalg.cond(G) > 1e13:
            raise ModelError("The terms of the system repeat each other. Remove a series, a dummy or a deterministic term.")
        self.P = np.linalg.inv(G) / np.outer(s, s)
        self.B = np.linalg.lstsq(self.X / s, self.Y, rcond=None)[0] / s[:, None]
        self.E = self.Y - self.X @ self.B
        self.df = self.n - self.q
        self.Sml = self.E.T @ self.E / self.n
        self.S = self.E.T @ self.E / self.df
        self.A = np.array([self.B[self.nd + j * k:self.nd + (j + 1) * k].T for j in range(p)])
        self.F = D[p:] @ self.B[:self.nd]
        self.ll = -self.n * k / 2 * (1 + math.log(2 * math.pi)) - self.n / 2 * np.linalg.slogdet(self.Sml)[1]

    def se(self, how="ols"):
        if how == "ols":
            return np.sqrt(np.outer(np.diag(self.P), np.diag(self.S)))
        out = np.empty_like(self.B)
        for i in range(self.k):
            U = self.X * self.E[:, [i]]
            out[:, i] = np.sqrt(np.diag(self.P @ (U.T @ U) @ self.P) * self.n / self.df)
        return out

    def cov(self, robust=False):
        """Covariance of vec(B) by equation (equation 1 first)."""
        if not robust:
            return np.kron(self.S, self.P)
        U = np.einsum("ti,tj->tij", self.E, self.X @ self.P).reshape(self.n, -1)
        return U.T @ U * self.n / self.df

    def roots(self):
        k, p = self.k, self.p
        C = np.zeros((k * p, k * p))
        C[:k] = np.concatenate(list(self.A), 1)
        C[k:, :-k] = np.eye(k * (p - 1))
        return np.linalg.eigvals(C)

    def wald(self, eqs, regs, robust=False, F=True):
        """Coefficients of the regressors regs (columns of X) in the equations eqs are zero."""
        ix = [e * self.q + r for e in eqs for r in regs]
        V = self.cov(robust)[np.ix_(ix, ix)]
        b = self.B.T.ravel()[ix]
        w = float(b @ np.linalg.pinv(V) @ b)
        q = len(ix)
        if F:
            return w / q, q, float(stats.f.sf(w / q, q, self.k * self.n - self.q * self.k))
        return w, q, float(stats.chi2.sf(w, q))

    def lagcols(self, v, lags=None):
        return [self.nd + (j - 1) * self.k + i for j in (lags or range(1, self.p + 1)) for i in v]

    def simulate(self, E):
        return _sim(self.Z[:self.p], self.F, ca(self.A), E)

    def refit(self, Z):
        X = np.column_stack([self.D[self.p:]] + [Z[self.p - j:self.T - j] for j in range(1, self.p + 1)])
        s = np.sqrt((X ** 2).mean(0))
        s[s == 0] = 1
        G = (X / s).T
        B = np.linalg.solve(G @ G.T, G @ Z[self.p:]) / s[:, None]
        E = Z[self.p:] - X @ B
        A = np.array([B[self.nd + j * self.k:self.nd + (j + 1) * self.k].T for j in range(self.p)])
        return A, E.T @ E / self.df, E, B[:self.nd]


class Vecm(Sys):
    """VAR in levels implied by an error-correction model with rank r. beta is kept in the bootstrap (it converges faster than the other estimates)."""

    def __init__(self, Y, f, v, U, Rt):
        self.Z, self.f, self.v, self.k, self.p, self.T = Y, f, v, f["m"], f["k"], len(Y)
        self.E, self.n = v["e"], f["n"]
        self.df = v["dof"]
        self.S = self.E.T @ self.E / self.df
        self.Sml = v["Om"]
        self.r = v["r"]
        self.nz = f["Z"].shape[1] - self.k * (self.p - 1)
        self.U = f["Z"][:, :self.nz]
        self.Lr = f["L"][:, self.k:]
        self.b = v["b"]
        self.A, self.F = self._lev(v["G"])

    def _lev(self, G):
        k, p, r = self.k, self.p, self.r
        Gm = [G[r + self.nz + k * j:r + self.nz + k * (j + 1)].T for j in range(p - 1)]
        a = G[:r].T
        Pi = a @ self.b[:k].T if r else np.zeros((k, k))
        A = [np.eye(k) + Pi + (Gm[0] if p > 1 else 0)] + [Gm[j] - Gm[j - 1] for j in range(1, p - 1)] + ([-Gm[-1]] if p > 1 else [])
        F = self.U @ G[r:r + self.nz]
        if r and self.Lr.shape[1]:
            F = F + self.Lr @ self.b[k:] @ a.T
        return np.array(A), F

    def simulate(self, E):
        return _sim(self.Z[:self.p], self.F, ca(self.A), E)

    def refit(self, Y):
        k, p = self.k, self.p
        d = np.diff(Y, axis=0)
        X = np.column_stack([np.column_stack([Y[p - 1:-1], self.Lr]) @ self.b, self.U] + [d[p - 1 - j:len(d) - j] for j in range(1, p)])
        s = np.sqrt((X ** 2).mean(0))
        s[s == 0] = 1
        G = (X / s).T
        B = np.linalg.lstsq(X / s, d[p - 1:], rcond=None)[0] / s[:, None]
        E = d[p - 1:] - X @ B
        A, _ = self._lev(B)
        return A, E.T @ E / self.df, E, B

    def roots(self):
        k, p = self.k, self.p
        C = np.zeros((k * p, k * p))
        C[:k] = np.concatenate(list(self.A), 1)
        C[k:, :-k] = np.eye(k * (p - 1))
        return np.linalg.eigvals(C)

    def longrun(self):
        """Matrix C of the moving-average form (Johansen 1995): permanent effect of the errors on the levels."""
        k, p, r = self.k, self.p, self.r
        a, b = self.v["a"], self.b[:k]
        ao = np.linalg.svd(a.T)[2][r:].T if r else np.eye(k)
        bo = np.linalg.svd(b.T)[2][r:].T if r else np.eye(k)
        Gm = np.eye(k) - sum((self.v["G"][r + self.nz + k * j:r + self.nz + k * (j + 1)].T for j in range(p - 1)), np.zeros((k, k)))
        return bo @ np.linalg.solve(ao.T @ Gm @ bo, ao.T), ao, bo


# ================================================================ identification
def _short(S, zero, B0=None):
    """B with B B' = S (or nearest in likelihood) and the listed zeros."""
    k = len(S)
    free = ~zero
    L = np.linalg.cholesky(S)
    s = np.sqrt(np.diag(S))
    Sn = S / np.outer(s, s)

    def f(x):
        B = np.zeros((k, k))
        B[free] = x
        sg, ld = np.linalg.slogdet(B)
        if not np.isfinite(ld) or ld < -25:
            return 1e6, np.zeros(len(x))
        Bi = np.linalg.inv(B)
        M = Bi @ Sn
        W = Bi.T - Bi.T @ M @ Bi.T
        return 2 * ld + np.sum(M * Bi), 2 * W[free]
    best = None
    st = [B0 / s[:, None]] if B0 is not None else [L / s[:, None], np.eye(k), np.linalg.cholesky(Sn + 0) * .5 + np.eye(k) * .5] + [np.eye(k) + .4 * np.random.default_rng(j).standard_normal((k, k)) for j in range(4)]
    for b in st:
        r = optimize.minimize(f, np.where(free, b, 0)[free], jac=True, method="BFGS", options=dict(gtol=1e-9, maxiter=400))
        if best is None or r.fun < best.fun - 1e-9:
            best = r
    B = np.zeros((k, k))
    B[free] = best.x
    B = B * s[:, None]
    g = np.sign(np.diag(B))
    B = B * np.where(g == 0, 1, g)
    return B, float(best.fun)


def impact(A, S, E, how, order=None, zero=None, signs=None, hs=0, date=None, z=None, ref=None, rng=None, B0=None, tries=2000, pol=0):
    """Matrix whose columns are the effects of the shocks in the first period."""
    k = len(S)
    if how == "chol":
        o = np.arange(k) if order is None else np.asarray(order)
        L = np.zeros((k, k))
        L[np.ix_(o, o)] = np.linalg.cholesky(S[np.ix_(o, o)])
        return L
    if how == "gen":
        return S / np.sqrt(np.diag(S))
    if how == "raw":
        return np.diag(np.sqrt(np.diag(S)))
    if how in ("perm", "mix", "fn"):
        return ref
    if how == "long":
        M = np.eye(k) - A.sum(0)
        C = np.linalg.inv(M)
        return M @ np.linalg.cholesky(C @ S @ C.T)
    if how == "short":
        return _short(S, zero, ref)[0]
    if how == "vol":
        S1, S2 = E[:date].T @ E[:date] / date, E[date:].T @ E[date:] / (len(E) - date)
        C = np.linalg.cholesky(S1)
        Ci = np.linalg.inv(C)
        w, V = np.linalg.eigh(Ci @ S2 @ Ci.T)
        B = C @ V
        B = B * np.sqrt((date + (len(E) - date) * w) / len(E))    # one average standard deviation
        T = np.linalg.cholesky(S) if ref is None else ref
        return _match(B, T)[0]
    if how == "iv":
        ok = np.isfinite(z)
        c = E[ok].T @ (z[ok] - z[ok].mean()) / ok.sum()
        b = c / math.sqrt(c @ np.linalg.solve(S, c))
        b = b * np.sign(b[pol] if ref is None else b @ ref[:, 0])
        R = np.full((k, k), np.nan)
        R[:, 0] = b
        return R
    raise ModelError("Unknown identification.")


def _match(B, T):
    """Order and signs of the columns closest to those of T."""
    k = len(B)
    s = np.sqrt((T ** 2).sum(1))[:, None]
    C = (B / s).T @ (T / s) / np.outer(np.linalg.norm(B / s, axis=0), np.linalg.norm(T / s, axis=0))
    i, j = optimize.linear_sum_assignment(-np.abs(C))
    o = np.empty(k, int)
    o[j] = i
    return B[:, o] * np.sign(C[o, np.arange(k)]), o


def volinfo(E, date):
    """Ratios of the variances of the shocks after and before the date, and the test that they are equal pairwise."""
    n1, n2 = date, len(E) - date
    S1, S2 = E[:date].T @ E[:date] / n1, E[date:].T @ E[date:] / n2
    w = np.sort(np.linalg.eigvals(np.linalg.solve(S1, S2)).real)
    S = E.T @ E / len(E)
    k = len(S)
    lr = len(E) * np.linalg.slogdet(S)[1] - n1 * np.linalg.slogdet(S1)[1] - n2 * np.linalg.slogdet(S2)[1]
    df = k * (k + 1) // 2
    return w, (float(lr), df, float(stats.chi2.sf(lr, df)))


@jit
def _signdraw(M, L, R, hs, tries, seed):
    """Random rotations until the responses have the signs R (response x shock, 0 = free) for hs + 1 periods. R lists only the named shocks."""
    np.random.seed(seed)
    k, m = R.shape
    for t in range(tries):
        Q = np.linalg.qr(np.random.standard_normal((k, k)))[0]
        B = L @ Q
        used = np.zeros(k, np.bool_)
        out = np.zeros((k, k))
        done = 0
        for s in range(m):
            hit = False
            for c in range(k):
                if used[c]:
                    continue
                for g in (1., -1.):
                    ok = True
                    for h in range(hs + 1):
                        v = M[h] @ B[:, c] * g
                        for i in range(k):
                            if R[i, s] != 0 and v[i] * R[i, s] < 0:
                                ok = False
                                break
                        if not ok:
                            break
                    if ok:
                        used[c] = True
                        out[:, s] = g * B[:, c]
                        hit = True
                        break
                if hit:
                    break
            if not hit:
                break
            done += 1
        if done == m:
            j = m
            for c in range(k):
                if not used[c]:
                    out[:, j] = B[:, c]
                    j += 1
            return t + 1, out
    return 0, np.zeros((k, k))


def draws(M, how, B, kind="iid", block=0, bias=False, seed=1, cb=None, opt=None):
    """Bootstrap copies of (A, S, E) and of the impact matrix. bias: Kilian (1998)."""
    rng = np.random.default_rng(seed)
    n, k = M.E.shape
    E = (M.E - M.E.mean(0)) * math.sqrt(n / M.df)
    l = block or int(math.ceil(5.03 * n ** .25))
    cen = None
    if kind == "block":
        cen = np.array([E[s:n - l + 1 + s].mean(0) for s in range(l)])
    opt = dict(opt or {})
    zz = opt.pop("z", None)
    A0 = M.A
    fix = opt.pop("fixed", False)

    def resample():
        if kind == "iid":
            i = rng.integers(0, n, n)
            return E[i], None if zz is None else zz[i]
        if kind[0] == "w":
            w = rng.choice([-1., 1.], n) if kind == "wild" else rng.standard_normal(n) if kind == "wnorm" else np.where(rng.random(n) < (5 ** .5 + 1) / (2 * 5 ** .5), (1 - 5 ** .5) / 2, (1 + 5 ** .5) / 2)
            return E * w[:, None], None if zz is None else zz * w
        i = rng.integers(0, n - l + 1, n // l + 1)
        ix = (i[:, None] + np.arange(l)).ravel()[:n]
        return E[ix] - np.tile(cen, (n // l + 1, 1))[:n], None if zz is None else zz[ix]
    if bias:
        m = np.mean([M.refit(M.simulate(ca(resample()[0])))[0] for _ in range(min(B, 300))], 0) - A0
        d = 1.
        rt = lambda A: np.abs(np.linalg.eigvals(_comp(A))).max()
        lim = max(1., rt(A0)) if isinstance(M, Vecm) else 1.
        if rt(A0) < 1:
            while d > 0 and rt(A0 - d * m) >= lim:
                d -= .01
            M.A = A0 - max(d, 0) * m
        shift = max(d, 0) * m
    out, bad = [], 0
    for b in range(B):
        e, z = resample()
        A, S, U, G = refix(M, e) if fix else M.refit(M.simulate(ca(e)))
        if bias:
            A = A - shift
        try:
            if how == "sign":
                P = None
            elif how == "fn":
                Q = copy.copy(M)
                Q.S, Q.A, Q.E, Q.G = S, A, U, G
                if hasattr(M, "v"):
                    Q.v = dict(M.v, a=G[:M.r].T, G=G)
                P = opt["fn"](Q)
            elif how in ("perm", "mix"):
                Q = copy.copy(M)
                Q.S, Q.A, Q.v = S, A, dict(M.v, a=G[:M.r].T, G=G)
                P = permanent(Q)[0] if how == "perm" else M.ident(Q)
                P = P * np.where((P * opt["ref"]).sum(0) < 0, -1, 1)
            else:
                P = impact(A, S, U, how, z=z, **opt)
            if not np.isfinite(A).all():
                raise np.linalg.LinAlgError
            out.append((A, S, P))
        except (np.linalg.LinAlgError, ModelError):
            bad += 1
        if cb and b % 20 == 0:
            cb(b / B)
    A1 = M.A
    M.A = A0
    if not out:
        raise ModelError("The bootstrap failed. The system is probably not stable.")
    return out, A1


def refix(M, e):
    """Estimates from a sample that keeps the regressors: observed fitted values plus new errors."""
    X = M.X if hasattr(M, "X") else M.v["X"]
    k = M.k
    if hasattr(M, "keep"):
        B = np.column_stack([M.Q[i] @ (M.X @ M.B[:, i] + e[:, i]) for i in range(k)])
        U = X @ (M.B - B) + e
    else:
        s = np.sqrt((X ** 2).mean(0))
        s[s == 0] = 1
        d = np.linalg.lstsq(X / s, e, rcond=None)[0] / s[:, None]
        U = e - X @ d
        B = (M.B if hasattr(M, "B") else M.v["G"]) + d
    if hasattr(M, "B"):
        return np.array([B[M.nd + j * k:M.nd + (j + 1) * k].T for j in range(M.p)]), U.T @ U / M.df, U, B[:M.nd]
    return M._lev(B)[0], U.T @ U / M.df, U, B


def _comp(A):
    p, k = A.shape[:2]
    C = np.zeros((k * p, k * p))
    C[:k] = np.concatenate(list(A), 1)
    C[k:, :-k] = np.eye(k * (p - 1))
    return C


def signset(M, D, R, H, hs, tries, want, seed=1, cb=None):
    """Accepted structural models: rotations of the estimate (first list) and of bootstrap copies (second)."""
    k = M.k
    out = []
    for src, n in (([(M.A, M.S)], want), ([d[:2] for d in D], len(D))):
        q, tot = [], 0
        for i in range(n):
            A, S = src[i % len(src)]
            m = ma(ca(A), H)
            t, B = _signdraw(m, np.linalg.cholesky(S), R, hs, tries, seed + i)
            tot += t or tries
            if t:
                q.append(np.einsum("hij,jl->hil", m, B))
            if cb and i % 20 == 0:
                cb(i / n)
            if i > 30 and not q:
                raise ModelError("No rotation satisfies these signs. Relax some of them or shorten the periods.")
        out.append((np.array(q), len(q) / tot))
    return out


def bands(P, X, level=.95, kind="pct"):
    """Pointwise and simultaneous (sup-t) bands. X: draws first."""
    a = (1 - level) / 2
    lo, hi = np.nanquantile(X, [a, 1 - a], axis=0)
    if kind == "hall":
        lo, hi = 2 * P - hi, 2 * P - lo
    s = np.nanstd(X, 0)
    sc = np.where(s > 1e-10 * np.nanmax(np.abs(P)), s, np.nan)
    t = np.nanquantile(np.nanmax(np.abs(X - np.nanmean(X, 0)) / sc, axis=1), level, axis=0)      # over the horizons, for each response and shock
    return lo, hi, P - t * s, P + t * s


def fevd(R, S0=None, M=None, gen=False):
    """Shares of the forecast error variance after 1..H+1 periods. gen: Pesaran and Shin (1998), rows rescaled to one."""
    num = np.cumsum(R ** 2, 0)
    if gen or S0 is not None:
        den = np.cumsum(np.einsum("hij,jk,hik->hi", M, S0, M), 0)[:, :, None]
        s = num / den
        return s / s.sum(2, keepdims=True) if gen else s
    return num / num.sum(2, keepdims=True)


def histdec(M, P):
    """Contribution of each shock to each series, and what is left (start and fixed terms)."""
    n, k = M.E.shape
    U = np.linalg.solve(P, M.E.T).T
    m = ma(ca(M.A), n - 1)
    R = np.einsum("hij,jl->hil", m, P)
    C = np.empty((n, k, k))
    for i in range(k):
        for j in range(k):
            C[:, i, j] = np.convolve(R[:, i, j], U[:, j])[:n]
    return C, M.Z[M.p:] - C.sum(2), U


# ================================================================ tests
def equations(M):
    """Fit of each equation."""
    Y = M.Y
    return dict(r2=1 - M.E.var(0) / Y.var(0), s=np.sqrt(np.diag(M.S)))


def order_table(Z, pmax, D):
    """All criteria and the sequential test on one sample."""
    T, k = Z.shape
    n = T - pmax
    if n < k * pmax + D.shape[1] + k + 2:
        raise ModelError(f"Too few periods for {pmax} lags. Lower the largest lag.")
    L = np.column_stack([Z[pmax - j:T - j] for j in range(1, pmax + 1)])
    out = []
    for p in range(0, pmax + 1):
        X = np.column_stack([D[pmax:], L[:, :k * p]])
        E = Z[pmax:] - (X @ np.linalg.lstsq(X, Z[pmax:], rcond=None)[0] if X.shape[1] else 0)
        ld = np.linalg.slogdet(E.T @ E / n)[1]
        q = X.shape[1]
        N = q * k
        r = dict(p=p, ll=-n * k / 2 * (1 + math.log(2 * math.pi)) - n / 2 * ld, ld=ld, fpe=math.exp(ld) * ((n + q) / (n - q)) ** k, aic=ld + 2 * N / n, bic=ld + math.log(n) * N / n, hq=ld + 2 * math.log(math.log(n)) * N / n, aicc=ld + 2 * N / max(n - q - k - 1, 1e-6) if n - q - k - 1 > 0 else np.nan)
        if out:
            r["lr"] = (n - q) * (out[-1]["ld"] - ld)
            r["plr"] = float(stats.chi2.sf(r["lr"], k * k))
        out.append(r)
    return out


def serial(M, h, X=None):
    """LM test of errors correlated up to lag h: chi-squared and the F form of Rao (Edgerton and Shukur 1999)."""
    X = M.X if X is None else X
    E = M.E
    n, k = E.shape
    L = np.column_stack([np.vstack([np.zeros((j, k)), E[:-j]]) for j in range(1, h + 1)])
    W = np.column_stack([X, L])
    s = np.sqrt((W ** 2).mean(0))
    s[s == 0] = 1
    W = W / s
    e0 = E - X / s[:X.shape[1]] @ np.linalg.lstsq(X / s[:X.shape[1]], E, rcond=None)[0]
    U = E - W @ np.linalg.lstsq(W, E, rcond=None)[0]
    S0, S1 = e0.T @ e0, U.T @ U
    lm = n * (k - np.trace(np.linalg.solve(S0, S1)))
    m = k * h
    df = k * m
    r = math.sqrt((k * k * m * m - 4) / (k * k + m * m - 5)) if k * k + m * m - 5 > 0 else 1.
    N = n - X.shape[1] - m - (k - m + 1) / 2
    q = k * m / 2 - 1
    d2 = N * r - q
    if d2 <= 0:
        return dict(lm=float(lm), df=df, p=float(stats.chi2.sf(lm, df)), F=np.nan, d2=np.nan, pF=np.nan)
    U_ = math.exp(np.linalg.slogdet(S1)[1] - np.linalg.slogdet(S0)[1])
    F = (U_ ** (-1 / r) - 1) * d2 / df
    return dict(lm=float(lm), df=df, p=float(stats.chi2.sf(lm, df)), F=float(F), d2=float(d2), pF=float(stats.f.sf(F, df, d2)))


def portmanteau(M, hs, less):
    """Multivariate portmanteau, plain and adjusted. less: autoregressive coefficients per equation times k (degrees of freedom lost)."""
    E = M.E - M.E.mean(0)
    n, k = E.shape
    C0 = np.linalg.pinv(E.T @ E / n)
    Q = A = 0.
    out = []
    for h in range(1, max(hs) + 1):
        C = E[h:].T @ E[:-h] / n
        v = float(np.trace(C.T @ C0 @ C @ C0))
        Q += n * v
        A += n * n * v / (n - h)
        if h in hs:
            df = k * k * h - less
            out.append((h, Q, A, df, float(stats.chi2.sf(Q, df)) if df > 0 else np.nan, float(stats.chi2.sf(A, df)) if df > 0 else np.nan))
    return out


def march(E, q):
    """Multivariate ARCH-LM (Doornik and Hendry 1997)."""
    n, k = E.shape
    i, j = np.tril_indices(k)
    V = (E[:, i] * E[:, j])
    m = V.shape[1]
    Y = V[q:]
    X = np.column_stack([np.ones(n - q)] + [V[q - l:n - l] for l in range(1, q + 1)])
    if len(Y) <= X.shape[1] + 2:
        return None
    s = np.sqrt((X ** 2).mean(0))
    U = Y - X / s @ np.linalg.lstsq(X / s, Y, rcond=None)[0]
    O, O0 = U.T @ U, (Y - Y.mean(0)).T @ (Y - Y.mean(0))
    r2 = 1 - np.trace(O @ np.linalg.pinv(O0)) / m
    st = len(Y) * m * r2
    df = q * m * m
    return float(st), df, float(stats.chi2.sf(st, df))


def normal(E, order=None):
    """Skewness, kurtosis and both, on residuals made uncorrelated by Cholesky (Lutkepohl) ."""
    n, k = E.shape
    e = E - E.mean(0)
    w = np.linalg.solve(np.linalg.cholesky(e.T @ e / n), e.T)
    b1, b2 = (w ** 3).mean(1), (w ** 4).mean(1)
    s, q = n * b1 @ b1 / 6, n * (b2 - 3) @ (b2 - 3) / 24
    return [("Skewness", float(s), k, float(stats.chi2.sf(s, k))), ("Kurtosis", float(q), k, float(stats.chi2.sf(q, k))), ("Jarque-Bera, both", float(s + q), 2 * k, float(stats.chi2.sf(s + q, 2 * k)))]


def white(M, X=None):
    """Changing variance (White): cross products of the residuals on the regressors and their squares."""
    X = M.X if X is None else X
    E = M.E
    n, k = E.shape
    i, j = np.tril_indices(k)
    Y = E[:, i] * E[:, j]
    v = X[:, np.ptp(X, 0) > 0]
    v = (v - v.mean(0)) / v.std(0)
    W = np.column_stack([np.ones(n), v, v ** 2])
    rk = np.linalg.matrix_rank(W)
    if n < rk + 5:
        return None
    U = Y - W @ np.linalg.lstsq(W, Y, rcond=None)[0]
    Y0 = Y - Y.mean(0)
    st = n * (Y.shape[1] - np.trace(np.linalg.pinv(Y0.T @ Y0) @ (U.T @ U)))
    df = Y.shape[1] * (rk - 1)
    return float(st), df, float(stats.chi2.sf(st, df))


def stability(M, trim=.2, X=None):
    """Likelihood ratio of a change of all coefficients at each date (one covariance), largest value and dates."""
    X = M.X if X is None else X
    E = M.E
    n, k = E.shape
    q = X.shape[1]
    s = np.sqrt((X ** 2).mean(0))
    s[s == 0] = 1
    X = X / s
    lo = max(int(trim * n), q + k + 1)
    g = np.arange(lo, n - lo + 1)
    if len(g) < 3:
        return None
    Y = E = E - X @ np.linalg.lstsq(X, E, rcond=None)[0]
    l0 = np.linalg.slogdet(E.T @ E)[1]
    out = []
    for t in g:
        S = 0
        for a in (slice(0, t), slice(t, n)):
            S = S + (lambda u: u.T @ u)(Y[a] - X[a] @ np.linalg.lstsq(X[a], Y[a], rcond=None)[0])
        out.append((n - 2 * q) * (l0 - np.linalg.slogdet(S)[1]))
    return g, np.array(out), q * k


def instant(M, a, b):
    """No link between the errors of the groups a and b in the same period."""
    n, k = M.E.shape
    S = M.Sml
    i, j = np.array([(u, v) for u in a for v in b]).T
    s = S[i, j]
    V = S[np.ix_(i, i)] * S[np.ix_(j, j)] + S[np.ix_(i, j)] * S[np.ix_(j, i)].T
    V = np.array([[S[i[x], i[y]] * S[j[x], j[y]] + S[i[x], j[y]] * S[j[x], i[y]] for y in range(len(i))] for x in range(len(i))])
    w = float(n * s @ np.linalg.solve(V, s))
    return w, len(i), float(stats.chi2.sf(w, len(i)))


# ================================================================ forecasts
def forecast(M, H, F, level=(.95, .8, .5)):
    """Mean, covariance matrices (parameters taken as known). F: future deterministic part, H x k."""
    Y = list(M.Z[-max(M.p, len(M.A)):])
    for h in range(H):
        Y.append(F[h] + sum(M.A[j] @ Y[-1 - j] for j in range(len(M.A))))
    m = np.array(Y[-H:])
    P = ma(ca(M.A), H - 1)
    V = np.cumsum(np.einsum("hij,jk,hlk->hil", P, M.S, P), 0)
    return m, V


def scenario(M, H, F, fixed):
    """Waggoner and Zha (1999): forecasts that respect the values fixed[(h, i)], with the most likely shocks. Returns the mean and the covariance (H k)."""
    m, _ = forecast(M, H, F)
    k = M.k
    L = np.linalg.cholesky(M.S)
    P = np.einsum("hij,jl->hil", ma(ca(M.A), H - 1), L)
    R = np.zeros((H * k, H * k))
    for h in range(H):
        for j in range(h + 1):
            R[h * k:(h + 1) * k, j * k:(j + 1) * k] = P[h - j]
    ix = [h * k + i for h, i in fixed]
    r = np.array([v for v in fixed.values()]) - m.ravel()[ix]
    C = R[ix]
    G = C.T @ np.linalg.inv(C @ C.T)
    e = G @ r
    f = m.ravel() + R @ e
    Q = R @ (np.eye(H * k) - G @ C)
    return f.reshape(H, k), np.sqrt(np.maximum((Q ** 2).sum(1), 0)).reshape(H, k), e.reshape(H, k)


def holdout(Z, p, D, H, hs=(1, 4, 8), first=None, r=None):
    """Recursive out-of-sample forecasts of the VAR in the last H periods against a random walk."""
    T, k = Z.shape
    st = T - H
    out = {h: ([], []) for h in hs}
    for t in range(st, T):
        try:
            M = Var(Z[:t], p, D[:t])
        except ModelError:
            return None
        mx = min(max(hs), T - t)
        m, _ = forecast(M, mx, D[t:t + mx] @ M.B[:M.nd])
        for h in hs:
            if h <= mx:
                out[h][0].append(Z[t + h - 1] - m[h - 1])
                out[h][1].append(Z[t + h - 1] - Z[t - 1])
    return {h: (np.array(a), np.array(b)) for h, (a, b) in out.items() if len(a)}


def persistence(M, H):
    """Persistence profiles of the relations (Pesaran and Shin 1996): 1 at the start, towards 0 when the relation is stable."""
    b = M.b[:M.k]
    R = np.einsum("ir,hij->hrj", b, ma(ca(M.A), H))
    v = np.einsum("hrj,jk,hrk->hr", R, M.S, R)
    return v / v[0]


def permanent(M):
    """Permanent shocks first (King, Plosser, Stock and Watson 1991; Gonzalo and Ng 2001): impact matrix, number of permanent shocks, Gonzalo-Granger common factors."""
    k, r = M.k, M.r
    C, ao, bo = M.longrun()
    a = M.v["a"]
    G = np.vstack([ao.T, np.linalg.solve(M.S, a).T]) if r else ao.T
    Pi = np.linalg.inv(G)
    S = G @ M.S @ G.T
    B = np.zeros((k, k))
    m = k - r
    B[:, :m] = Pi[:, :m] @ np.linalg.cholesky(S[:m, :m]) if m else 0
    if r:
        B[:, m:] = Pi[:, m:] @ np.linalg.cholesky(S[m:, m:])
    g = np.sign((C @ B)[np.abs(C @ B).argmax(0), np.arange(k)])
    h = np.sign(B[np.abs(B).argmax(0), np.arange(k)])
    s = np.where(np.arange(k) < m, g, h)
    return B * np.where(s == 0, 1, s), m
