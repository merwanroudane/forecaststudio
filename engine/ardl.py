"""One engine for the ARDL family: linear, augmented, Fourier, asymmetric and threshold models all have the form

    Δy(t) = c + dt + φ y(t-1) + Σ θj wj(t-1) + Σ ψi Δy(t-i) + Σ ωjl Δwj(t-l) + fixed terms + u(t),

where each w is a regressor or the running sum of its changes that fall in a band. Selection of the lags, the three
bounds tests with published, simulated and bootstrap critical values, long-run coefficients, multipliers."""
import itertools
import os
import numpy as np
from numba import njit, prange
from scipy import stats
from .base import ModelError
from .lsq import LS, RLS, auxr2, bg, rss

TAB = None
IC = {"bic": "Schwarz (BIC)", "aic": "Akaike (AIC)", "hq": "Hannan-Quinn", "aicc": "Corrected AIC", "r2": "Adjusted R²", "gets": "General to specific"}
LEV = (10, 5, 1)
CASES = {1: "I: no constant, no trend", 2: "II: restricted constant, no trend", 3: "III: unrestricted constant, no trend",
         4: "IV: unrestricted constant, restricted trend", 5: "V: unrestricted constant and trend"}


def tab():
    global TAB
    if TAB is None:
        z = np.load(os.path.join(os.path.dirname(__file__), "tables", "ardl.npz"))
        TAB = {k: z[k] for k in z.files}
    return TAB


# ================================================================ critical values
def _pick(C, have, lev):
    """Rows of a published table at the levels asked for; missing levels are left empty."""
    return np.array([C[have.index(a)] if a in have else [np.nan] * 2 for a in lev], float)


def ks(kind, case, k, n, sr, stat=None, lev=LEV):
    """Kripfganz and Schneider (2020): critical values for I(0) and I(1) at any level (in %), and p-values. n=None: asymptotic."""
    c = case if kind == "F" else {2: 3, 4: 5}.get(case, case)
    out, pv = [], []
    df1, df2 = 1 + k + (case in (2, 4)), None if n is None else n - (1 + k + sr + (case >= 2) + (case >= 4))
    for I in (0, 1):
        A = tab()[f"ks_{kind}{c}{I}"]
        P, th = A[:, 0], A[:, 1:]
        h = 1 / (k + 1) ** np.arange(5.)
        cv = th[:, :5] @ h
        if n is not None:
            cv = cv + th[:, 5:10] @ h / n + (th[:, 10] + th[:, 17] * sr) / n ** 2 + (th[:, 11] + th[:, 18] * sr) / n ** 3 + th[:, 12:17] @ h * sr / n
        out.append([cv[np.argmin(np.abs(P - q))] for q in 100 * np.asarray(lev, float)])
        if stat is None:
            continue
        if stat > cv.max() or stat < cv.min():
            pv.append(float((stat < cv.min()) if kind == "F" else (stat > cv.max())))
            continue
        i = int(np.argmin(np.abs(cv - stat)))
        s = slice(max(i - 4, 0), i + 5)
        q = P[s] / 10000
        z = (stats.chi2.isf(q, df1) if n is None else stats.f.isf(q, df1, df2)) if kind == "F" else (stats.norm.ppf(q) if n is None else stats.t.ppf(q, df2))
        b = np.polyfit(cv[s], z, 2)
        z = np.polyval(b, stat)
        pv.append(float((stats.chi2.sf(z, df1) if n is None else stats.f.sf(z, df1, df2)) if kind == "F" else (stats.norm.cdf(z) if n is None else stats.t.cdf(z, df2))))
    return np.array(out).T, pv or None                      # rows: levels; columns I(0), I(1)


def pss(kind, case, k, lev=LEV):
    A = tab().get(f"pss{kind}{case if kind == 'F' else {2: 3, 4: 5}.get(case, case)}")
    return _pick(A[k].reshape(4, 2), [10, 5, 2.5, 1], lev) if k <= 10 else None


def narayan(case, k, n, lev=LEV):
    if case == 1 or k > 7 or n > 82:
        return None, None
    g = int(np.clip(round(n / 5) * 5, 30, 80))
    return _pick(tab()[f"nar{case}_{g}"][k].reshape(3, 2), [10, 5, 1], lev), g


def sam(case, k, n, lev=LEV):
    """Sam, McNown and Goh (2019) for the F test on the lagged regressors."""
    if case in (2, 4) or not 1 <= k <= 7:
        return None, None
    A = tab()[f"sam{case}"]
    g = np.arange(30, 81, 5)
    r = 11 if n > 80 else int(np.argmin(np.abs(g - n)))
    return _pick(np.array([A[36 + r, 2 * k - 2:2 * k], A[24 + r, 2 * k - 2:2 * k], A[r, 2 * k - 2:2 * k]]), [10, 5, 1], lev), "asymptotic" if n > 80 else int(g[r])


@njit(cache=True)
def _inv(S):
    """Inverse of a positive definite matrix after scaling; flag 0 when it is singular."""
    k = S.shape[0]
    d = np.sqrt(np.diag(S))
    A = np.empty((k, k))
    for i in range(k):
        if not (1e-140 < d[i] < 1e140):                     # a column of zeros, or a sample that explodes
            return A, 0
    for i in range(k):
        for j in range(k):
            A[i, j] = S[i, j] / (d[i] * d[j])
    L = np.zeros((k, k))
    for i in range(k):
        for j in range(i + 1):
            s = A[i, j]
            for m in range(j):
                s -= L[i, m] * L[j, m]
            if i == j:
                if s < 1e-11:
                    return A, 0
                L[i, i] = np.sqrt(s)
            else:
                L[i, j] = s / L[j, j]
    M = np.zeros((k, k))
    for c in range(k):
        for i in range(c, k):
            s = 1. if i == c else 0.
            for m in range(c, i):
                s -= L[i, m] * M[m, c]
            M[i, c] = s / L[i, i]
    A = M.T @ M
    for i in range(k):
        for j in range(k):
            A[i, j] /= d[i] * d[j]
    return A, 1


@njit(cache=True)
def _fstat(P, b, s2, ix):
    q = len(ix)
    if not s2 > 0:
        return np.nan
    A, r = np.empty((q, q)), np.empty(q)
    for i in range(q):
        r[i] = b[ix[i]]
        for j in range(q):
            A[i, j] = P[ix[i], ix[j]]
    return r @ np.linalg.solve(A, r) / q / s2


@njit(parallel=True, cache=True)
def _simb(T, k, case, F, I, reps, seed):
    """Draws of F, t, the F test on the regressors and the largest |t| of one long-run coefficient. I: 0 white noise, 1 random walk."""
    out = np.empty((reps, 4))
    nd = (case >= 2) + (case >= 4)
    f = F.shape[1]
    K = 1 + k + nd + f
    ov = np.arange(1 + k + (1 if case in (2, 4) else 0))    # y, x, then the restricted deterministic term
    fx = ov[1:]
    for r in prange(reps):
        np.random.seed(seed + r)
        Z, dy = np.empty((T, K)), np.empty(T)
        yl = 0.
        x = np.zeros(k)
        for t in range(T + 1):
            if t:
                Z[t - 1, 0] = yl
                for j in range(k):
                    Z[t - 1, 1 + j] = x[j]
                m = 1 + k
                if case in (4, 5):
                    Z[t - 1, m] = t / T
                    m += 1
                if case >= 2:
                    Z[t - 1, m] = 1.
                    m += 1
                for j in range(f):
                    Z[t - 1, m + j] = F[t - 1, j]
            e = np.random.standard_normal()
            if t:
                dy[t - 1] = e
            yl += e
            for j in range(k):
                x[j] = x[j] * I + np.random.standard_normal()
        P, ok = _inv(Z.T @ Z)
        if not ok:
            out[r] = np.nan
            continue
        b = P @ (Z.T @ dy)
        u = dy - Z @ b
        s2 = u @ u / (T - K)
        out[r, 0] = _fstat(P, b, s2, ov)
        out[r, 1] = b[0] / np.sqrt(s2 * P[0, 0])
        out[r, 2] = _fstat(P, b, s2, fx) if len(fx) else np.nan
        if k:
            g0, g1 = b[1] / b[0] ** 2, -1 / b[0]
            v = g0 * g0 * P[0, 0] + g1 * g1 * P[1, 1] + 2 * g0 * g1 * P[0, 1]
            out[r, 3] = abs(b[1] / b[0]) / np.sqrt(s2 * v)
        else:
            out[r, 3] = np.nan
    return out


def simbounds(T, k, case, F=None, reps=20000, seed=1):
    """Critical values made for this sample size, these deterministic terms and these fixed regressors."""
    F = np.zeros((T, 0)) if F is None else np.ascontiguousarray(F, float)
    return [_simb(T, k, case, F, i, reps, seed * 100003) for i in (0, 1)]


def simcv(D, col, lev=LEV):
    q = np.asarray(lev) / 100 if col == 1 else 1 - np.asarray(lev) / 100
    return np.array([np.nanquantile(d[:, col], q) for d in D]).T


def simp(D, col, s):
    return [float(np.nanmean(d[:, col] <= s if col == 1 else d[:, col] >= s)) for d in D]


# ================================================================ regressors
BIG = 1e300


def bands(dx, how, cuts=None):
    """Limits of the bands of the changes: 'lin' none, 'asym' above and below zero, 'cuts' any number of thresholds."""
    if how == "lin":
        return [(-BIG, BIG)]
    c = [0.] if how == "asym" else sorted(cuts)
    e = [-BIG] + list(c) + [BIG]
    return [(e[i], e[i + 1]) for i in range(len(e) - 1)][::-1]


@njit(cache=True)
def psum(X, src, lo, hi):
    """Level regressors from the base variables: the variable itself, or the running sum of its changes in (lo, hi]."""
    T, m = X.shape[0], len(src)
    W = np.empty((T, m))
    for j in range(m):
        s = src[j]
        if lo[j] < -1e299 and hi[j] > 1e299:
            W[:, j] = X[:, s]
        else:
            W[0, j] = 0.
            for t in range(1, T):
                d = X[t, s] - X[t - 1, s]
                W[t, j] = W[t - 1, j] + (d if lo[j] < d <= hi[j] else 0.)
    return W


@njit(cache=True)
def design(y, W, F, case, p, q, start, l0=0):
    """Order: y(-1), levels of w, restricted-type deterministic terms (trend, constant), lagged Δy, Δw, fixed terms.
    l0 = 1 leaves out the current change of the regressors (unconditional equation)."""
    T, m = W.shape
    K = 1 + m + (case >= 4) + (case >= 2) + p - 1 + (q.sum() - l0 * m) + F.shape[1]
    n = T - start
    Z, d = np.empty((n, K)), np.empty(n)
    for i in range(n):
        t = start + i
        d[i] = y[t] - y[t - 1]
        Z[i, 0] = y[t - 1]
        for j in range(m):
            Z[i, 1 + j] = W[t - 1, j] if q[j] else W[t, j]
        c = 1 + m
        if case >= 4:
            Z[i, c] = t + 1
            c += 1
        if case >= 2:
            Z[i, c] = 1.
            c += 1
        for l in range(1, p):
            Z[i, c] = y[t - l] - y[t - l - 1]
            c += 1
        for j in range(m):
            for l in range(l0, q[j]):
                Z[i, c] = W[t - l, j] - W[t - l - 1, j]
                c += 1
        for j in range(F.shape[1]):
            Z[i, c] = F[t, j]
            c += 1
    return Z, d


@njit(cache=True)
def _ssr(S, idx, m, L):
    """Residual sum of squares of the last column of S on the columns idx[:m]."""
    r = S.shape[0] - 1
    s0 = S[r, r]
    for i in range(m):
        a = idx[i]
        for j in range(i + 1):
            s = S[a, idx[j]]
            for k in range(j):
                s -= L[i, k] * L[j, k]
            if i == j:
                if s < 1e-11 * S[a, a]:
                    return -1.
                L[i, i] = np.sqrt(s)
            else:
                L[i, j] = s / L[j, j]
        s = S[r, a]
        for k in range(i):
            s -= L[i, k] * L[m, k]
        L[m, i] = s / L[i, i]
        s0 -= L[m, i] ** 2
    return s0


@njit(parallel=True, cache=True)
def _grid(S, C, nf, off, pm, grp, l0=0):
    """SSR of every row of C = (p, q of each group). Columns of S: fixed, y lags, then w(t), w(t-1).. for each regressor, y."""
    R = np.empty(len(C))
    m = len(grp)
    for r in prange(len(C)):
        idx, k = np.empty(S.shape[0], np.int64), 0
        for i in range(nf):
            idx[k] = i
            k += 1
        for i in range(C[r, 0]):
            idx[k] = nf + i
            k += 1
        for j in range(m):
            for i in range(l0, C[r, 1 + grp[j]] + 1):
                idx[k] = off[j] + i
                k += 1
        R[r] = _ssr(S, idx, k, np.zeros((k + 1, k + 1)))
    return R


def _moments(y, W, F, case, pmax, qM):
    """Cross products of every candidate column over the common sample."""
    T, m = W.shape
    s0 = max(pmax, int(np.max(qM, initial=0)), 1)
    n, t = T - s0, np.arange(s0, T)
    cols = [np.ones(n)] * (case >= 2) + [(t + 1.) / T] * (case >= 4) + [F[s0:, j] for j in range(F.shape[1])]
    nf = len(cols)
    cols += [y[t - i] for i in range(1, pmax + 1)]
    off = []
    for j in range(m):
        off.append(len(cols))
        cols += [W[t - i, j] for i in range(qM[j] + 1)]
    M = np.column_stack(cols + [y[t]])
    if case >= 2:                                           # accuracy of the normal equations
        M[:, 1:] -= M[:, 1:].mean(0)
    M = M / np.maximum(np.sqrt((M ** 2).sum(0)), 1e-300)
    return M.T @ M, nf, np.asarray(off, np.int64), n, float(((y[t] - (y[t].mean() if case >= 2 else 0)) ** 2).sum())


def _limits(qmax, qmin, G):
    q1, q0 = np.broadcast_to(np.asarray(qmax, int), (G,)).copy(), np.broadcast_to(np.asarray(qmin, int), (G,)).copy()
    if (q0 > q1).any():
        raise ModelError("The smallest number of lags is above the largest one.")
    return q1, q0


def select(y, W, F, case, pmax, qmax, grp, ic="bic", full=60000, pmin=1, qmin=0, keep=25, alpha=.05, l0=0):
    """Lag orders over one common sample. grp: regressors that share the same order. qmax, qmin: one number, or one for each group.

    ic 'gets' starts from the largest model and drops the longest lags one at a time while they are not significant."""
    T, m = W.shape
    grp = np.asarray(grp, np.int64)
    G = grp.max() + 1 if m else 0
    q1, q0 = _limits(qmax, qmin, G)
    if not 1 <= pmin <= pmax:
        raise ModelError("The smallest number of lags is above the largest one.")
    S, nf, off, n, sy = _moments(y, W, F, case, pmax, q1[grp] if m else np.zeros(0, int))
    gs = np.bincount(grp, minlength=G) if m else np.zeros(0, int)

    def score(C, raw=False):
        R = _grid(S, C, nf, off, pmax, grp, l0)
        k = nf + C[:, 0] + ((C[:, 1:] + 1 - l0) * gs).sum(1)
        if raw:
            return R, k
        with np.errstate(all="ignore"):
            if ic == "r2":
                v = -(1 - R * (n - (case >= 2)) / (n - k))
            else:
                pen = {"aic": 2 * k, "bic": np.log(n) * k, "hq": 2 * np.log(np.log(n)) * k, "aicc": 2 * k + 2 * k * (k + 1) / (n - k - 1)}[ic]
                v = n * np.log(R * sy / n) + pen + n * (1 + np.log(2 * np.pi))
            v[(R <= 0) | (k >= n - 2)] = np.inf
        return v
    if ic == "gets":
        c, path = np.r_[pmax, q1].astype(np.int64), []
        while True:
            R, k = score(c[None], True)
            if R[0] <= 0 or k[0] >= n - 2:
                raise ModelError("The largest model leaves too few periods, or two regressors are the same. Reduce the maximum lags.")
            Q = []
            for g in range(G + 1):
                if c[g] > (pmin if g == 0 else q0[g - 1]):
                    d = c.copy()
                    d[g] -= 1
                    r1, k1 = score(d[None], True)
                    f = (r1[0] - R[0]) / (k[0] - k1[0]) / (R[0] / (n - k[0]))
                    Q.append((float(stats.f.sf(f, k[0] - k1[0], n - k[0])), g))
            w = max(Q, default=(0., 0))
            path.append((tuple(int(a) for a in c), w[0]))
            if w[0] <= alpha:
                break
            c[w[1]] -= 1
        return c, path[::-1], len(path), "general to specific"
    rg = [range(pmin, pmax + 1)] + [range(a, b + 1) for a, b in zip(q0, q1)]
    tot = int(np.prod([float(len(a)) for a in rg]))
    if tot <= full:
        C = np.array(list(itertools.product(*rg)), np.int64).reshape(-1, 1 + G)
        v = score(C)
        o = np.argsort(v, kind="stable")[:keep]
        if not np.isfinite(v[o[0]]):
            raise ModelError("No lag order leaves enough periods, or two regressors are the same. Reduce the maximum lags or the number of variables.")
        return C[o[0]], [(tuple(int(a) for a in C[i]), float(v[i])) for i in o if np.isfinite(v[i])], tot, "all combinations"
    best, seen = None, {}
    lo, hi = np.array([a[0] for a in rg]), np.array([a[-1] for a in rg])
    for st0 in (lo, hi, np.clip([2] + [1] * G, lo, hi)):   # one order at a time, from three starts
        c = np.array(st0, np.int64)
        for _ in range(50):
            old = c.copy()
            for g, r in enumerate(rg):
                C = np.tile(c, (len(r), 1))
                C[:, g] = list(r)
                v = score(C)
                seen.update({tuple(int(a) for a in C[i]): float(v[i]) for i in range(len(r))})
                c = C[int(np.argmin(v))]
            if (c == old).all():
                break
        v = seen[tuple(int(a) for a in c)]
        if best is None or v < best[1]:
            best = c, v
    return best[0], sorted(((k, v) for k, v in seen.items() if np.isfinite(v)), key=lambda a: a[1])[:keep], len(seen), "one order at a time"


SCREEN = ("Serial correlation", "Functional form", "Normality", "Changing variance", "ARCH", "Stability")


def misspec(m, L=4):
    """p-values of six tests: Breusch-Godfrey, RESET, Jarque-Bera, Koenker, ARCH, CUSUM of least-squares residuals."""
    n, e, e2 = m.n, m.e, m.e ** 2
    L = min(L, n // 8)
    f = m.fit / np.abs(m.fit).max()
    r1, _ = rss(m.y, np.column_stack([m.Z, f ** 2, f ** 3]))
    F = (m.ssr - r1) / 2 / (r1 / (n - m.k - 2))
    X = m.Z[:, np.ptp(m.Z, 0) > 0]
    H, q = auxr2(e2, X / np.abs(X).max(0))
    A, qa = auxr2(e2[L:], np.column_stack([e2[L - j:n - j] for j in range(1, L + 1)]))
    return [float(a) for a in (bg(m, L)[1], stats.f.sf(F, 2, n - m.k - 2), stats.jarque_bera(e).pvalue, stats.chi2.sf(n * H, q), stats.chi2.sf((n - L) * A, qa), stats.kstwobign.sf(np.abs(np.cumsum(e)).max() / np.sqrt(m.ssr / m.df * n)))]


# ================================================================ the model
class Model:
    """regs: list of dict(name, src, lo, hi, group). X: base variables, T x r. F: fixed terms with names Fn."""

    def __init__(self, y, X, regs, case=3, F=None, Fn=(), p=1, q=None, start=None, vce="ols", bw=None, yname="y", weights=None, uncond=False, rest=None):
        self.y, self.X = np.ascontiguousarray(y, float), np.ascontiguousarray(X, float)
        self.T, self.regs, self.case, self.yname = len(y), regs, case, yname
        self.src = np.array([r["src"] for r in regs], np.int64)
        self.lo, self.hi = np.array([r["lo"] for r in regs], float), np.array([r["hi"] for r in regs], float)
        self.F = np.zeros((self.T, 0)) if F is None else np.ascontiguousarray(F, float)
        self.Fn, self.names = list(Fn), [r["name"] for r in regs]
        self.W = psum(self.X, self.src, self.lo, self.hi)
        self.m = len(regs)
        self.p, self.q = int(p), np.asarray(q, np.int64)
        self.uncond, self.l0 = bool(uncond), int(bool(uncond))
        if uncond and (self.q < 1).any():
            raise ModelError("Without the current changes every regressor needs at least one lag.")
        need = max(self.p, int(self.q.max(initial=0)), 1)
        self.start = max(need, start or need)
        Z, d = design(self.y, self.W, self.F, case, self.p, self.q, self.start, self.l0)
        yn, D = yname, "Δ"
        N = [f"{yn}(-1)"] + [f"{a}(-1)" if k else a for a, k in zip(self.names, self.q)]
        self.nd = (case >= 4) + (case >= 2)
        N += ["Trend"] * (case >= 4) + ["Constant"] * (case >= 2)
        self.ldy = [len(N) + i for i in range(self.p - 1)]
        N += [f"{D}{yn}(-{i})" for i in range(1, self.p)]
        self.ldw = []
        for a, k in zip(self.names, self.q):
            L = range(self.l0, k)
            self.ldw.append([len(N) + i for i in range(len(L))])
            N += [f"{D}{a}" + (f"(-{i})" if i else "") for i in L]
        self.lf = [len(N) + i for i in range(self.F.shape[1])]
        N += self.Fn
        self.Z, self.d = Z, d
        self.rest = dict(rest) if rest else {}
        Q = self._restrict(N) if self.rest else np.zeros((0, len(N)))
        self.ls = RLS(d, Z, N, Q, vce, bw) if len(Q) else LS(d, Z, N, vce, bw)
        self.n = self.ls.n
        self.iy, self.ix = 0, list(range(1, 1 + self.m))
        self.ir = [1 + self.m] if case in (2, 4) else []

    def pairs(self):
        """Positions of the parts of each split variable: list of (variable, [parts])."""
        return [(self.regs[J[0]].get("var", self.names[J[0]]), J) for s in dict.fromkeys(self.src.tolist()) if len(J := [j for j in range(self.m) if self.src[j] == s]) > 1]

    def _restrict(self, N):
        """rest: lr (True or names of variables), sr ('add' or 'pair'), drop (positions of coefficients set to zero)."""
        k, Q = len(N), []

        def row(p, m=()):
            v = np.zeros(k)
            v[list(p)] += 1
            v[list(m)] -= 1
            return v
        lr, sr = self.rest.get("lr"), self.rest.get("sr")
        for v, J in self.pairs():
            for a, b in zip(J[:-1], J[1:]):
                if lr is True or (lr and v in lr):
                    Q.append(row([1 + a], [1 + b]))
                if sr == "add":
                    Q.append(row(self.ldw[a], self.ldw[b]))
                elif sr == "pair":
                    if len(self.ldw[a]) != len(self.ldw[b]):
                        raise ModelError("Equal short-run coefficients at every lag need the same lags for all parts of a variable.")
                    Q += [row([i], [j]) for i, j in zip(self.ldw[a], self.ldw[b])]
        Q += [row([i]) for i in self.rest.get("drop", ())]
        return np.array([q for q in Q if q.any()]).reshape(-1, k)

    @property
    def res(self):
        """The regression whose residuals are tested: only the free coefficients when some are restricted."""
        return getattr(self.ls, "red", self.ls)

    def like(self, **a):
        """The same model with some settings changed."""
        d = dict(y=self.y, X=self.X, regs=self.regs, case=self.case, F=self.F, Fn=self.Fn, p=self.p, q=self.q, start=self.start, vce=self.ls.vce, bw=self.ls.bw, yname=self.yname, uncond=self.uncond, rest=self.rest)
        return Model(**{**d, **a})

    @property
    def sr(self):
        return self.res.k - 1 - self.m - self.nd

    def order(self):
        return f"({', '.join(str(int(a)) for a in [self.p] + list(self.q))})"

    def tests(self):
        """Joint F test on all levels, t test on y(-1), F test on the levels of the regressors."""
        g = self.ls
        a, b = g.wald(g.pick([0] + self.ix + self.ir)), g.wald(g.pick(self.ix + self.ir)) if self.m else None
        return dict(F=a["F"], t=float(g.t[0]), Fx=b["F"] if b else np.nan, q=a["df"])

    def longrun(self, level=.95):
        """Long-run coefficients -θ/φ with delta-method standard errors, and Fieller intervals."""
        g = self.ls
        ph, V = g.b[0], g.V
        ix = self.ix + ([1 + self.m] if self.case == 4 else []) + ([1 + self.m + (self.case >= 4)] if self.case == 2 else [])
        c, R = stats.t.ppf(.5 + level / 2, g.df), []
        for i in ix:
            th = -g.b[i] / ph
            v = (V[i, i] + th * th * V[0, 0] + 2 * th * V[0, i]) / ph ** 2
            se = np.sqrt(max(v, 0))
            # values r with |b_i + r φ| <= c se
            A, B, C = ph ** 2 - c * c * V[0, 0], g.b[i] * ph - c * c * V[0, i], g.b[i] ** 2 - c * c * V[i, i]
            D = B * B - A * C
            f = (sorted([(-B - np.sqrt(D)) / A, (-B + np.sqrt(D)) / A]) if A > 0 and D >= 0 else [np.nan, np.nan])
            R.append(dict(name=self.ls.names[i].replace("(-1)", ""), b=float(th), se=float(se), t=float(th / se), p=float(2 * stats.t.sf(abs(th / se), g.df)), lo=float(th - c * se), hi=float(th + c * se), flo=f[0], fhi=f[1]))
        return R

    def shift(self):
        """Movement of the long-run level made by the fixed terms that last: Fourier terms, steps, and the free trend of case V."""
        z, f = np.zeros(self.T), -self.ls.b[0]
        if f <= 0:
            return z
        for j, i in enumerate(self.lf):
            c = self.F[:, j]
            k = np.flatnonzero(np.diff(c))
            if self.Fn[j][:4] in ("sin(", "cos(") or (len(k) and len(k) <= 2 and np.diff(np.r_[0, k + 1, self.T]).min() > max(3, self.T / 20)):
                z += c * self.ls.b[i] / f
        if self.case == 5:
            z += self.ls.b[1 + self.m] * np.arange(1, self.T + 1) / f
        return z

    def ect(self):
        """Deviation from the long-run relation, on the whole sample. Lasting shifts of the level are part of the relation."""
        L = {r["name"]: r["b"] for r in self.longrun()}
        z = self.y - self.W @ np.array([L[a] for a in self.names]) if self.m else self.y.copy()
        z = z - self.shift()
        if self.case == 4:
            z = z - L["Trend"] * np.arange(1, self.T + 1)
        if self.case == 2:
            z = z - L["Constant"]
        return z

    def levels(self):
        """The same model written in levels: coefficients of y(-i) and w(-l), with standard errors."""
        K, cols, N = self.ls.k, [], []
        e = np.eye(K)
        a = [e[i] for i in self.ldy]
        for i in range(1, self.p + 1):                      # y(-1): 1 + φ + ψ1; y(-i): ψi - ψ(i-1); y(-p): -ψ(p-1)
            v = np.zeros(K)
            if i == 1:
                v += e[0]
            if i <= self.p - 1:
                v += a[i - 1]
            if i > 1:
                v -= a[i - 2]
            cols.append(v)
            N.append(f"{self.yname}(-{i})")
        for j, nm in enumerate(self.names):
            w = [np.zeros(K)] * self.l0 + [e[i] for i in self.ldw[j]]
            for l in range(self.l0, self.q[j] + 1):
                v = np.zeros(K)
                if self.q[j] == 0 or l == 1:
                    v += e[1 + j]
                if l < len(w):
                    v += w[l]
                if l > 0:
                    v -= w[l - 1]
                cols.append(v)
                N.append(nm + (f"(-{l})" if l else ""))
        oth = list(range(1 + self.m, 1 + self.m + self.nd)) + self.lf
        cols += [e[i] for i in oth]
        N += [self.ls.names[i] for i in oth]
        A = np.array(cols)
        b = A @ self.ls.b
        b[0] += 1
        return N, b, np.sqrt(np.maximum(np.diag(A @ self.ls.V @ A.T), 0)), A

    def roots(self):
        N, b, *_ = self.levels()
        p = self.p
        C = np.zeros((p, p))
        C[0] = b[:p]
        C[range(1, p), range(p - 1)] = 1
        return np.linalg.eigvals(C)

    def multipliers(self, H=24, draws=1000, seed=1, level=.95, b=None):
        """Cumulative response of y to a lasting unit change of each regressor: estimate and draws, (regressor, horizon[, draw])."""
        rng = np.random.default_rng(seed)
        if b is None:
            w, U = np.linalg.eigh(self.ls.V)
            b = np.column_stack([self.ls.b, self.ls.b[:, None] + U * np.sqrt(np.maximum(w, 0)) @ rng.standard_normal((self.ls.k, draws))])
        D = b.shape[1]
        M = np.zeros((self.m, H + 1, D))
        for j in range(self.m):
            dy, y = np.zeros((H + 1, D)), np.zeros((H + 1, D))
            for h in range(H + 1):
                v = np.zeros(D)
                if h:
                    v += b[0] * y[h - 1]
                if h or not self.q[j]:
                    v += b[1 + j]
                for l, i in enumerate(self.ldw[j]):
                    if l + self.l0 == h:
                        v += b[i]
                for l, i in enumerate(self.ldy, 1):
                    if h - l >= 0:
                        v += b[i] * dy[h - l]
                dy[h] = v
                y[h] = v + (y[h - 1] if h else 0)
            M[j] = y
        return M

    def adjust(self, H=24, b=None):
        """Share of a deviation from equilibrium that remains after h periods."""
        b = self.ls.b if b is None else b
        y, dy = np.zeros(H + 1), np.zeros(H + 1)
        y[0] = dy[0] = 1
        for h in range(1, H + 1):
            dy[h] = b[0] * y[h - 1] + sum(b[i] * dy[h - l] for l, i in enumerate(self.ldy, 1) if h - l >= 0)
            y[h] = y[h - 1] + dy[h]
        return y

    def symmetry(self):
        """Wald tests that the parts of a variable have the same effect: long run, sum of the short run, first period, all short-run terms."""
        g, R = self.ls, []
        for s in dict.fromkeys(self.src.tolist()):
            J = [j for j in range(self.m) if self.src[j] == s]
            if len(J) < 2:
                continue
            nm = self.regs[J[0]].get("var", self.names[J[0]])
            dif = lambda f: np.array([f(a) - f(b) for a, b in zip(J[:-1], J[1:])])

            def ev(ii):
                v = np.zeros(g.k)
                v[ii] = 1
                return v
            Q = [("Long run: same coefficients", dif(lambda j: ev([1 + j])))]
            if all(self.ldw[j] for j in J):
                Q.append(("Short run: same sum of the coefficients", dif(lambda j: ev(self.ldw[j]))))
                if not self.uncond:
                    Q.append(("Short run: same effect in the first period", dif(lambda j: ev(self.ldw[j][:1]))))
                if len({int(self.q[j]) for j in J}) == 1 and len(self.ldw[J[0]]) > 1:
                    Q.append(("Short run: every coefficient equal", np.vstack([dif(lambda j, l=l: ev([self.ldw[j][l]])) for l in range(len(self.ldw[J[0]]))])))
                Q.append(("Long run and short run together", np.vstack([Q[0][1], Q[-1][1]])))
            for n, A in Q:
                w = g.wald(A)
                R.append(dict(Variable=nm, Null=n, F=w["F"], chi2=w["chi2"], df=w["df"], p=w["p"]))
        return R


# ================================================================ bootstrap
@njit(cache=True)
def _meat(Z, u, P, vce, bw):
    """Covariance matrix of the coefficients: 1 HC1, 2 HC3, 3 Newey-West with bw lags."""
    n, k = Z.shape
    Q = Z * u.reshape(-1, 1)
    if vce == 2:
        A = Z @ P
        for i in range(n):
            h = 0.
            for j in range(k):
                h += A[i, j] * Z[i, j]
            Q[i] /= max(1 - h, 1e-8)
        return P @ (Q.T @ Q) @ P
    S = Q.T @ Q
    if vce == 3:
        for l in range(1, bw + 1):
            G = Q[l:].T @ Q[:-l]
            S += (1 - l / (bw + 1)) * (G + G.T)
    return P @ S @ P * n / (n - k)


@njit(cache=True)
def _stats(y, W, F, case, p, q, start, m, l0, vce, bw, H, ia):
    """F, t, F of the regressors, and SSR. H, ia: restrictions b = H f and the positions of the levels among f; empty without restrictions."""
    Z, d = design(y, W, F, case, p, q, start, l0)
    if len(H):
        Z = Z @ H
    P, ok = _inv(Z.T @ Z)
    o = np.full(4, np.nan)
    if not ok:
        return o
    b = P @ (Z.T @ d)
    u = d - Z @ b
    s2 = u @ u / (len(d) - len(b))
    e = 1 if case in (2, 4) else 0
    a = ia if len(H) else np.arange(1 + m + e)
    o[3] = u @ u
    if vce:
        P, s2 = _meat(Z, u, P, vce, bw), 1.
    if not s2 * P[0, 0] > 0:
        return o
    o[0], o[1] = _fstat(P, b, s2, a), b[0] / np.sqrt(s2 * P[0, 0])
    if len(a) > 1:
        o[2] = _fstat(P, b, s2, a[1:])
    return o


@njit(parallel=True, cache=True)
def _boot(y, X, src, lo, hi, case, p, q, start, FC, kn, B0, U, IX, S, mode, A, Ax, Af, E, L, OF, l0, vce, bw, H, ia):
    """FC: fixed terms, one block per candidate frequency (nk, T, f); kn: the block used to make the data.
    B0: coefficients under each null (3, K). U: its residuals (3, n). IX: draws (reps, n). S: signs or ones.
    mode 0 keeps the regressors; 1 makes them from their own equation with coefficients A (const, lags of Δx and Δy) and levels Ax (the last column: y) and the fixed terms and trend Af. OF: first row of the block that starts each sample, -1 for the observed start."""
    T, r = X.shape
    m, n, R = len(src), T - start, IX.shape[0]
    out = np.full((R, 3), np.nan)
    W0 = psum(X, src, lo, hi)
    for g in prange(R):
        Xs = X.copy()
        for h in range(3):
            ys = y.copy()
            W = W0.copy()
            if mode:
                Xs = X.copy()
                if OF[g] >= 0:
                    for t in range(start):
                        ys[t] = y[OF[g] + t]
                        for a in range(r):
                            Xs[t, a] = X[OF[g] + t, a]
                    W[:start] = psum(Xs[:start], src, lo, hi)
            for t in range(start, T):
                i = IX[g, t - start]
                sg = S[g, t - start]
                if mode:
                    for a in range(r):
                        v = A[a, 0] + sg * E[i, a]
                        for l in range(1, L + 1):
                            for c in range(r):
                                v += A[a, 1 + (l - 1) * (r + 1) + c] * (Xs[t - l, c] - Xs[t - l - 1, c])
                            v += A[a, 1 + (l - 1) * (r + 1) + r] * (ys[t - l] - ys[t - l - 1])
                        for c in range(r):
                            v += Ax[a, c] * Xs[t - 1, c]
                        v += Ax[a, r] * ys[t - 1] + Af[a, 0] * (t + 1)
                        for c in range(FC.shape[2]):
                            v += Af[a, 1 + c] * FC[kn, t, c]
                        Xs[t, a] = Xs[t - 1, a] + v
                    for j in range(m):
                        if lo[j] < -1e299 and hi[j] > 1e299:
                            W[t, j] = Xs[t, src[j]]
                        else:
                            d = Xs[t, src[j]] - Xs[t - 1, src[j]]
                            W[t, j] = W[t - 1, j] + (d if lo[j] < d <= hi[j] else 0.)
                b = B0[h]
                v = b[0] * ys[t - 1] + sg * U[h, i]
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
                    for l in range(l0, q[j]):
                        v += b[c] * (W[t - l, j] - W[t - l - 1, j])
                        c += 1
                for j in range(FC.shape[2]):
                    v += b[c] * FC[kn, t, j]
                    c += 1
                ys[t] = ys[t - 1] + v
            best = np.inf
            for k in range(FC.shape[0]):
                o = _stats(ys, W, FC[k], case, p, q, start, m, l0, vce, bw, H, ia)
                if o[3] < best:
                    best = o[3]
                    out[g, h] = o[h]
    return out


NOH = np.zeros((0, 0))
DRAWS = {"iid": "Resampled in pairs", "wild": "Wild, signs", "mammen": "Wild, Mammen two-point", "normal": "Wild, normal", "block": "Moving blocks", "stationary": "Blocks of random length"}


def draws(n, reps, how, L, rng):
    """Row numbers and multipliers of the residuals. One row number serves the equation and the regressors, so their correlation stays."""
    if how in ("wild", "mammen", "normal"):
        IX, r5 = np.tile(np.arange(n), (reps, 1)), np.sqrt(5)
        S = rng.choice([-1., 1.], (reps, n)) if how == "wild" else rng.standard_normal((reps, n)) if how == "normal" else np.where(rng.random((reps, n)) < (r5 + 1) / (2 * r5), (1 - r5) / 2, (1 + r5) / 2)
        return IX, S
    if how in ("block", "stationary"):
        from .ardlx import blockix
        L = min(n, L or max(2, int(round(1.75 * n ** (1 / 3)))))
        return blockix(n, reps, L, how, rng), np.ones((reps, n))
    return rng.integers(0, n, (reps, n)), np.ones((reps, n))


def bootstrap(M, reps=999, seed=1, how="own", wild=False, cand=None, L=None, cb=None, null="each", start="obs", blk=0):
    """Null distribution of the three tests.
    how: 'fixed' keeps the regressors; 'own' makes them from a VAR in differences; 'vecm' adds their levels; 'full' adds their levels and that of y.
    null: 'each' estimates the equation under the null of each test, 'joint' only without all the levels, for the three tests; False: the model itself.
    wild: how the residuals are drawn (True: signs). start: 'obs' the observed first periods, 'block' a stretch of the data drawn at random.
    cand: blocks of fixed terms when the Fourier frequency was chosen by the data; the bootstrap then chooses it again.
    The tests use the covariance matrix of the model in every sample."""
    g, m = M.ls, M.m
    y, Z = M.d, M.Z
    al = [0] + M.ix + M.ir
    nul = {"each": [al, [0], M.ix + M.ir], "joint": [al] * 3}[null] if null else [[]] * 3
    H, fr = getattr(g, "H", NOH), getattr(g, "free", list(range(g.k)))
    Zf = Z @ H if len(H) else Z
    ia = np.array([fr.index(i) for i in al if i in fr], np.int64)
    B0, U = np.zeros((3, g.k)), np.zeros((3, M.n))
    for h, ix in enumerate(nul):
        ke = [a for a, i in enumerate(fr) if i not in ix]
        s = np.abs(Zf[:, ke]).max(0)
        b, f = np.linalg.lstsq(Zf[:, ke] / s, y, rcond=None)[0] if ke else np.zeros(0), np.zeros(len(fr))
        f[ke] = b / s if ke else b
        B0[h] = H @ f if len(H) else f
        u = y - Z @ B0[h]
        U[h] = (u - u.mean()) * np.sqrt(M.n / max(M.n - len(ke), 1))
    X, r, nf = M.X, M.X.shape[1], M.F.shape[1]
    L = L or max(M.p - 1, 1)
    L = min(L, M.start - 1) if M.start > 1 else 0
    A, Ax, Af, E = np.zeros((r, 1 + L * (r + 1))), np.zeros((r, r + 1)), np.zeros((r, 1 + nf)), np.zeros((M.n, r))
    if how != "fixed" and r:
        t = np.arange(M.start, M.T)
        dX, dy = np.vstack([np.zeros(r), np.diff(X, axis=0)]), np.r_[0, np.diff(M.y)]
        Q = [np.ones(len(t))]
        for l in range(1, L + 1):
            Q += [dX[t - l, c] for c in range(r)] + [dy[t - l]]
        n1 = len(Q)
        if how in ("vecm", "full"):
            Q += [X[t - 1, c] for c in range(r)] + ([M.y[t - 1]] if how == "full" else [])
        n2 = len(Q)
        Q += [t + 1.] * (M.case >= 4) + [M.F[t, c] for c in range(nf)]
        Q = np.column_stack(Q)
        s = np.maximum(np.abs(Q).max(0), 1e-300)
        C = np.linalg.lstsq(Q / s, dX[t], rcond=None)[0]
        E = dX[t] - Q / s @ C
        C = (C / s[:, None]).T
        A = np.ascontiguousarray(C[:, :n1])
        Ax[:, :n2 - n1] = C[:, n1:n2]
        if M.case >= 4:
            Af[:, 0] = C[:, n2]
        Af[:, 1:] = C[:, C.shape[1] - nf:]
        E = np.ascontiguousarray((E - E.mean(0)) * np.sqrt(M.n / max(M.n - Q.shape[1], 1)))
    FC = M.F[None] if cand is None else np.stack(cand)
    kn = 0 if cand is None else int(np.argmin([np.abs(c - M.F).max(initial=0) for c in cand]))
    rng, out = np.random.default_rng(seed), []
    kind = wild if isinstance(wild, str) else "wild" if wild else "iid"
    IX, S = draws(M.n, reps, kind, blk, rng)
    OF = rng.integers(0, M.T - M.start + 1, reps) if start == "block" and how != "fixed" else np.full(reps, -1)
    vc = {"ols": 0, "hc1": 1, "hc3": 2, "hac": 3}[g.vce]
    bw = int(np.floor(4 * (M.n / 100) ** (2 / 9))) if g.bw is None else int(g.bw)
    step = max(50, min(250, reps))
    for a in range(0, reps, step):
        out.append(_boot(M.y, X, M.src, M.lo, M.hi, M.case, M.p, M.q, M.start, np.ascontiguousarray(FC), kn, B0, U, IX[a:a + step], S[a:a + step], int(how != "fixed" and r > 0), A, Ax, Af, E, L, OF[a:a + step], M.l0, vc, bw, H, ia))
        if cb:
            cb(min(1., (a + step) / reps))
    D = np.vstack(out)
    s = M.tests()
    o = [s["F"], s["t"], s["Fx"]]
    cv = np.array([np.nanquantile(D[:, i], (.1, .05, .01) if i == 1 else (.9, .95, .99)) for i in range(3)])
    p = [float((1 + np.nansum(D[:, i] <= o[i] if i == 1 else D[:, i] >= o[i])) / (1 + np.isfinite(D[:, i]).sum())) for i in range(3)]
    return dict(draws=D, cv=cv, p=p)


# ================================================================ Fourier frequency and thresholds
def fourier(T, k):
    t = np.arange(1, T + 1)
    return np.column_stack([np.sin(2 * np.pi * k * t / T), np.cos(2 * np.pi * k * t / T)])


def build(y, X, regs, case, F, Fn, pmax, qmax, ic, share=True, lags=None, common=True, vce="ols", bw=None, yname="y", qmin=0, pmin=1, rule="ic", alpha=.05, sl=4, uncond=False, rest=None):
    """Choose the lags and estimate.

    rule: 'ic' the best criterion; 'sc' the best criterion among models whose residuals show no serial correlation; 'mis' among
    those that fail the fewest of six residual tests (Stewart 2025). alpha: level of these tests; sl: their number of lags."""
    X = np.ascontiguousarray(X, float)
    y = np.asarray(y, float)
    W = psum(X, np.array([r["src"] for r in regs], np.int64), np.array([r["lo"] for r in regs], float), np.array([r["hi"] for r in regs], float))
    grp = [r["group"] for r in regs] if share else list(range(len(regs)))
    F = np.zeros((len(y), 0)) if F is None else F
    scr = None
    s0 = max(pmax, int(np.max(qmax, initial=0))) if common and lags is None else None
    mk = lambda c, v="ols": Model(y, X, regs, case, F, Fn, c[0], [c[1 + g] for g in grp], s0, v, bw if v == vce else None, yname, None, uncond, rest)
    if uncond:                                              # no current change: one lag of each regressor at least
        qmin, qmax = np.maximum(qmin, 1), np.maximum(qmax, 1)
    if lags is None:
        for a, b in ((qmax, "largest"), (qmin, "smallest")):
            if np.ndim(a) and len(a) != max(grp, default=-1) + 1:
                raise ModelError(f"Type {max(grp, default=-1) + 2} numbers for the {b} lags: one for the dependent variable, then one for each regressor.")
        c, top, n, how = select(y, W, F, case, pmax, qmax, grp, ic, pmin=pmin, qmin=qmin, keep=60 if rule != "ic" else 25, alpha=alpha, l0=int(uncond))
        if rule != "ic" and ic != "gets":
            P = []
            for k, _ in top:
                try:
                    P.append(misspec(mk(k).ls, sl))
                except (ModelError, np.linalg.LinAlgError):
                    P.append([np.nan] * 6)
            P = np.array(P)
            bad = (P[:, 0] <= alpha).astype(int) if rule == "sc" else (P <= alpha).sum(1)
            bad = np.where(np.isnan(P).any(1), 99, bad)
            o = np.lexsort((np.arange(len(top)), bad))
            top, P, bad = [top[i] for i in o], P[o], bad[o]
            c, scr = np.array(top[0][0]), dict(p=P, bad=bad, rule=rule)
    else:
        c, top, n, how = np.asarray(lags, int), [], 0, "typed"
        if len(c) != 1 + max(grp, default=-1) + 1:
            raise ModelError(f"Type {2 + max(grp, default=-1)} lag orders: one for the dependent variable, then one for each regressor.")
        if c[0] < 1 or (c[1:] < 0).any():
            raise ModelError("The dependent variable needs at least one lag, and the others zero or more.")
    M = mk(c, vce)
    M.top, M.ntry, M.how, M.ic, M.scr = top, n, how, ic, scr
    return M


def regressors(names, X, how, cuts=None):
    """how: name -> 'lin', 'asym' or 'cuts'. cuts: name -> thresholds. Returns the list the model needs."""
    R = []
    for g, n in enumerate(names):
        h = how.get(n, "lin")
        B = bands(None, h, (cuts or {}).get(n))
        for i, (a, b) in enumerate(B):
            lab = n if h == "lin" else n + ("⁺" if i == 0 else "⁻") if h == "asym" else f"{n}[{len(B) - i}]"
            R.append(dict(name=lab, var=n, src=g, lo=a, hi=b, group=g))
    return R


def decide(s, cv5):
    """Table 1 of McNown, Sam and Goh (2018) from the three tests at one level. cv5: name -> (lower, upper). Returns text and code."""
    st_ = {}
    for k in ("F", "t", "Fx"):
        lo, hi = cv5[k]
        x, lo, hi = (-s[k], -lo, -hi) if k == "t" else (s[k], lo, hi)
        st_[k] = 1 if x > hi else 0 if x < lo else -1
    if st_["F"] == 0:
        return "No cointegration", "none", st_
    if -1 in st_.values():
        return "Undecided: a statistic lies between the two bounds", "open", st_
    if all(v == 1 for v in st_.values()):
        return "Cointegration", "coint", st_
    if st_["t"] == 1 and st_["Fx"] == 0:
        return "Degenerate case: the regressors do not enter the long run (the dependent variable may be stationary)", "deg1", st_
    if st_["t"] == 0 and st_["Fx"] == 1:
        return "Degenerate case: the lagged dependent variable does not enter", "deg2", st_
    return "No cointegration: the joint test rejects, but neither single test does", "none", st_


# ================================================================ are the Fourier terms needed
@njit(parallel=True, cache=True)
def _fboot(y, W, FC, F0, case, p, q, start, b, u, IX, S, l0, H, ia):
    """SSR without and with each block of Fourier terms, in samples made by the model without them; the regressors are kept."""
    R, nk = IX.shape[0], FC.shape[0]
    T, m = W.shape
    out = np.full(R, np.nan)
    for g in prange(R):
        ys = y.copy()
        for t in range(start, T):
            v = b[0] * ys[t - 1] + S[g, t - start] * u[IX[g, t - start]]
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
                for l in range(l0, q[j]):
                    v += b[c] * (W[t - l, j] - W[t - l - 1, j])
                    c += 1
            for j in range(F0.shape[1]):
                v += b[c] * F0[t, j]
                c += 1
            ys[t] = ys[t - 1] + v
        s0 = _stats(ys, W, F0, case, p, q, start, m, l0, 0, 0, H, ia)[3]
        s1 = np.inf
        for k in range(nk):
            a = _stats(ys, W, FC[k], case, p, q, start, m, l0, 0, 0, H, ia)[3]
            if a < s1:
                s1 = a
        out[g] = (s0 - s1) / s1
    return out


def fouriertest(M, nf, cand=None, reps=499, seed=1, wild="iid", blk=0):
    """F test of the last nf fixed terms (sine and cosine). The bootstrap repeats the search of the frequency when it was chosen by the data."""
    F0, FC = np.ascontiguousarray(M.F[:, :M.F.shape[1] - nf]), M.F[None] if cand is None else np.stack(cand)
    m0 = Model(M.y, M.X, M.regs, M.case, F0, M.Fn[:len(M.Fn) - nf], M.p, M.q, M.start, "ols", None, M.yname, None, M.uncond)
    f = (m0.ls.ssr - M.ls.ssr) / nf / (M.ls.ssr / M.ls.df)
    s1 = min(_stats(M.y, M.W, np.ascontiguousarray(c), M.case, M.p, M.q, M.start, M.m, M.l0, 0, 0, NOH, np.zeros(0, np.int64))[3] for c in FC)
    IX, S = draws(M.n, reps, wild, blk, np.random.default_rng(seed + 7))
    e = (m0.ls.e - m0.ls.e.mean()) * np.sqrt(M.n / m0.ls.df)
    D = _fboot(M.y, M.W, np.ascontiguousarray(FC), F0, M.case, M.p, M.q, M.start, m0.ls.b, e, IX, S, M.l0, NOH, np.zeros(0, np.int64))
    c = M.ls.df / nf
    obs = c * (m0.ls.ssr - s1) / s1
    D = D[np.isfinite(D)] * c
    return dict(F=float(f), df=(nf, M.ls.df), p=float(stats.f.sf(f, nf, M.ls.df)), sup=float(obs), pb=float((1 + (D >= obs).sum()) / (1 + len(D))), draws=D, cv=np.quantile(D, [.9, .95, .99]), M0=m0, search=cand is not None)
