"""Johansen's cointegration analysis: rank tests with small-sample and bootstrap corrections, Fourier terms or a break in the
deterministic part, estimates and restrictions of the vector error-correction model.

Developed by Dr Merwan Roudane (merwanroudane920@gmail.com, https://github.com/merwanroudane).
Cases: 1 no deterministic term, 2 constant inside the relations, 3 constant outside, 4 trend inside the relations, 5 trend outside.
"""
import numpy as np
from .base import ModelError, CHI2, syminv
from .nbx import jit
from .cbreak import prange, pjit

CASES = {1: "None", 2: "Constant inside the relations", 3: "Constant outside the relations", 4: "Constant outside, trend inside the relations", 5: "Constant and trend outside the relations"}
# 5% values of the trace, one to six common trends (MacKinnon, Haug and Michelis 1999)
MHM = {1: [4.130, 12.321, 24.276, 40.175, 60.061, 83.937], 2: [9.165, 20.262, 35.193, 54.079, 76.973, 103.847], 3: [3.841, 15.495, 29.797, 47.856, 69.819, 95.754],
       4: [12.518, 25.872, 42.915, 63.876, 88.804, 117.708], 5: [3.841, 18.398, 35.011, 55.246, 79.341, 107.347]}


def dterms(T, case, F=None, tb=None, unres=None):
    """Unrestricted terms and terms inside the relations, one row per period (t = 1..T)."""
    t = np.arange(1., T + 1)
    U = [np.ones(T)] * (case >= 3) + [t] * (case == 5)
    R = [np.ones(T)] * (case == 2) + [t] * (case == 4)
    if tb is not None:
        U.append((t > tb).astype(float))
    U, R = [np.column_stack(a) if a else np.zeros((T, 0)) for a in (U, R)]
    for E in (F, unres):
        if E is not None:
            U = np.column_stack([U, E])
    return U, R


def parts(Y, k, case, F=None, tb=None, unres=None):
    """Changes, lagged levels (with the restricted terms) and the variables that are partialled out. k: lags of the VAR in levels."""
    T, m = Y.shape
    U, R = dterms(T, case, F, tb, unres)
    dY = np.vstack([np.full(m, np.nan), np.diff(Y, axis=0)])
    L = np.column_stack([np.vstack([np.full(m, np.nan), Y[:-1]]), np.vstack([np.zeros((1, R.shape[1])), R[:-1]]) if case == 2 else R])
    Z = np.column_stack([U] + [np.vstack([np.full((j, m), np.nan), dY[:-j]]) for j in range(1, k)])
    return dY[k:], L[k:], Z[k:]


def purge(A, Z):
    return A - Z @ np.linalg.lstsq(Z, A, rcond=None)[0] if Z.shape[1] else A


def rrr(R0, R1, m=None):
    """Eigenvalues and vectors (normalised v'S11v = 1), largest first."""
    n = len(R0)
    S00, S11, S10 = R0.T @ R0 / n, R1.T @ R1 / n, R1.T @ R0 / n
    try:
        C = np.linalg.inv(np.linalg.cholesky(S11))
    except np.linalg.LinAlgError:
        raise ModelError("The levels of the series are collinear. Remove one of them.")
    M = C @ S10 @ np.linalg.solve(S00, S10.T) @ C.T
    w, V = np.linalg.eigh((M + M.T) / 2)
    i = np.argsort(-w)
    return np.clip(w[i], 0, 1 - 1e-12), (C.T @ V)[:, i], S00, S11, S10


def fit(Y, k, case, F=None, tb=None, unres=None):
    T, m = Y.shape
    dY, L, Z = parts(Y, k, case, F, tb, unres)
    n = len(dY)
    if n < Z.shape[1] + L.shape[1] + 8:
        raise ModelError(f"Only {n} usable periods for {Z.shape[1] + L.shape[1]} coefficients in each equation. Reduce the lags or the number of series.")
    R0, R1 = purge(dY, Z), purge(L, Z)
    lam, V, S00, S11, S10 = rrr(R0, R1)
    lam = lam[:m]
    l = np.log(1 - lam)
    tr, mx = -n * np.cumsum(l[::-1])[::-1], -n * l
    s, ld = np.linalg.slogdet(S00)
    ll = -n / 2 * (m * (1 + np.log(2 * np.pi)) + ld + np.r_[0, np.cumsum(l)])
    return dict(lam=lam, V=V, S00=S00, S11=S11, S10=S10, trace=tr, max=mx, ll=ll, n=n, m=m, k=k, case=case, dY=dY, L=L, Z=Z, R0=R0, R1=R1)


def plnl(kind, case, a, q, T=None):
    """5% critical value of the trace with q common trends: Fourier terms (a: frequency) or a level shift (a: date)."""
    import json, os
    D = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "tables", "plnl.json")))
    if q > 8:
        return np.nan
    if kind == "shift":
        return D["shift"][int(np.clip(round((a / T - .2) / .05), 0, 12))][q - 1] if case == 4 else np.nan
    return D[kind][str(case)][int(a) - 1][q - 1] if str(case) in D[kind] and 1 <= a <= 5 and a == int(a) else np.nan


# ================================================================ null distributions
@jit
def _eigs(R0, R1):
    C = np.linalg.cholesky(R1.T @ R1)
    P = np.linalg.solve(C, R1.T @ R0)
    M = P @ np.linalg.solve(R0.T @ R0, P.T)
    return np.linalg.eigvalsh((M + M.T) / 2)[::-1]


@jit
def _pur(A, Q):
    if Q.shape[1] == 0:
        return np.ascontiguousarray(A)
    return np.ascontiguousarray(A - Q @ (Q.T @ A))


@pjit
def simj(T, q, Q, R, drift, B, seed):
    """Trace and largest eigenvalue for q common trends. Q: orthonormal basis of the unrestricted terms, R: restricted terms (T rows). drift: 0 none, 1 linear, 2 quadratic."""
    out = np.empty((B, 2))
    for b in prange(B):
        np.random.seed(seed + b)
        D, L = np.empty((T, q)), np.empty((T, q + R.shape[1]))
        for j in range(q):
            a = 0.
            for t in range(T):
                e = np.random.randn()
                if j == 0 and drift == 1:
                    e += 2.
                if j == 0 and drift == 2:
                    e += .2 * (t + 1)
                L[t, j] = a
                a += e
                D[t, j] = e
        for j in range(R.shape[1]):
            L[:, q + j] = R[:, j]
        w = _eigs(_pur(D, Q), _pur(L, Q))[:q]
        s = 0.
        for j in range(q):
            s -= np.log(1 - w[j])
        out[b, 0], out[b, 1] = T * s, -T * np.log(1 - w[0])
    return out


def null(T, m, case, F=None, tb=None, unres=None, B=4999, seed=1):
    """Simulated trace and maximum-eigenvalue statistics for m, m-1, .., 1 common trends."""
    U, R = dterms(T, case, F, tb, unres)
    Q = np.ascontiguousarray(np.linalg.qr(U)[0]) if U.shape[1] else np.zeros((T, 0))
    dr = {3: 1, 5: 2}.get(case, 0) if F is None and tb is None else 0
    return [simj(T, q, Q, np.ascontiguousarray(R), dr, B, seed + 7919 * q) for q in range(m, 0, -1)]


def ranktab(f, S, corr=False):
    """Rank tests with simulated critical values. corr: Reinsel-Ahn small-sample factor."""
    m, n = f["m"], f["n"]
    c = (n - m * f["k"]) / n if corr else 1.
    if c <= 0:
        raise ModelError("Too few periods for the small-sample correction with these lags.")
    r = []
    for i in range(m):
        q = dict(r=i, lam=f["lam"][i], trace=c * f["trace"][i], max=c * f["max"][i])
        for j, a in enumerate(("trace", "max")):
            d = S[i][:, j]
            q["p" + a] = ((d >= q[a]).sum() + 1) / (len(d) + 1)
            q["cv" + a] = np.quantile(d, [.99, .95, .9])
        r.append(q)
    return r


def rank(tab, a="trace", lev=.05):
    for q in tab:
        if q["p" + a] > lev:
            return q["r"]
    return len(tab)


# ================================================================ estimates for a given rank
def vecm(f, r, norm=None):
    """Reduced-rank estimates. norm: positions of the r series whose block of beta is the identity."""
    m, n = f["m"], f["n"]
    b = f["V"][:, :r]
    norm = list(range(r)) if norm is None else norm
    if r:
        A = b[norm]
        if np.linalg.cond(A) > 1e10:
            raise ModelError("The relations cannot be normalised on these series. Put other series first.")
        b = b @ np.linalg.inv(A)
    X = np.column_stack([f["L"] @ b, f["Z"]])
    P = syminv(X.T @ X)
    G = P @ X.T @ f["dY"]
    e = f["dY"] - X @ G
    dof = n - X.shape[1]
    Om = e.T @ e / n
    se = np.sqrt(np.outer(np.diag(P), np.diag(Om)) * n / dof)
    al = G[:r].T
    seb = np.zeros_like(b)
    if r:
        free = [i for i in range(len(b)) if i not in norm]
        S = syminv(f["R1"][:, free].T @ f["R1"][:, free])
        O = np.linalg.inv(al.T @ np.linalg.solve(Om * n / dof, al))
        seb[free] = np.sqrt(np.outer(np.diag(S), np.diag(O)))
    return dict(b=b, seb=seb, a=al, sea=se[:r].T, G=G, se=se, e=e, Om=Om, X=X, dof=dof, r=r, ect=f["L"] @ b, r2=1 - e.var(0) / f["dY"].var(0), norm=norm)


def companion(f, v):
    """Companion matrix of the VAR in levels implied by the model with rank r."""
    m, k, r = f["m"], f["k"], v["r"]
    nz = f["Z"].shape[1] - m * (k - 1)
    G = [v["G"][r + nz + m * j:r + nz + m * (j + 1)].T for j in range(k - 1)]
    Pi = v["a"] @ v["b"][:m].T if r else np.zeros((m, m))
    A = [np.eye(m) + Pi + (G[0] if k > 1 else 0)] + [G[j] - G[j - 1] for j in range(1, k - 1)] + ([-G[-1]] if k > 1 else [])
    C = np.zeros((m * k, m * k))
    C[:m] = np.column_stack(A[:k])
    C[m:, :-m] = np.eye(m * (k - 1))
    return C


# ================================================================ restrictions
def _llr(f, l1, r):
    return f["n"] * (np.log(1 - l1[:r]).sum() - np.log(1 - f["lam"][:r]).sum())


def exclusion(f, r, j):
    """Series (or restricted term) j has a zero coefficient in every relation."""
    i = [a for a in range(f["L"].shape[1]) if a != j]
    s = _llr(f, rrr(f["R0"], f["R1"][:, i])[0], r)
    return s, r, float(CHI2.sf(s, r))


def exogeneity(f, r, j):
    """Series j does not react to any relation (weakly exogenous)."""
    m = f["m"]
    if r >= m:
        return np.nan, r, np.nan
    i = [a for a in range(m) if a != j]
    c = f["R0"][:, [j]]
    s = _llr(f, rrr(purge(f["R0"][:, i], c), purge(f["R1"], c))[0], r)
    return s, r, float(CHI2.sf(s, r))


def known(f, r, b):
    """The known vector b (over the lagged levels) is one of the r relations."""
    b = np.asarray(b, float).reshape(-1, 1)
    h = f["R1"] @ b
    p1 = f["L"].shape[1]
    l0 = 1 - np.linalg.det(np.atleast_2d(purge(f["R0"], h).T @ purge(f["R0"], h))) / np.linalg.det(f["R0"].T @ f["R0"])
    N = np.linalg.svd(b.T)[2][1:].T
    ls = np.log(1 - l0)
    if r > 1:
        ls += np.log(1 - rrr(purge(f["R0"], h), purge(f["R1"] @ N, h))[0][:r - 1]).sum()
    s = f["n"] * (ls - np.log(1 - f["lam"][:r]).sum())
    df = p1 - r
    return s, df, float(CHI2.sf(s, df)) if df else np.nan


def stationary(f, r, j):
    """Series j alone (with the restricted terms free) is stationary."""
    q = f["L"].shape[1] - f["m"]
    b = np.zeros((f["L"].shape[1], 1 + q))
    b[j, 0] = 1
    for i in range(q):
        b[f["m"] + i, 1 + i] = 1
    R0, R1 = f["R0"], f["R1"]
    if q == 0:
        return known(f, r, b)
    if r != 1:                                            # one relation inside span(b), the others free: switching algorithm
        be = f["V"][:, 1:r]
        last = -np.inf
        for _ in range(500):
            Z = R1 @ be
            l1, V1 = rrr(purge(R0, Z), purge(R1 @ b, Z))[:2]
            b1 = b @ V1[:, :1]
            Z = R1 @ b1
            l2, V2 = rrr(purge(R0, Z), purge(R1, Z) @ (N := np.linalg.svd(b1.T)[2][1:].T))[:2]
            be = N @ V2[:, :r - 1]
            E = purge(R0, np.column_stack([Z, R1 @ be]))
            ll = -len(E) * np.linalg.slogdet(E.T @ E / len(E))[1]
            if ll - last < 1e-10:
                break
            last = ll
        s = -len(E) * np.linalg.slogdet(f["S00"])[1] - f["n"] * np.log(1 - f["lam"][:r]).sum() - ll
    else:
        s = _llr(f, rrr(R0, R1 @ b)[0], 1)
    df = f["m"] - r
    return max(s, 0.), df, float(CHI2.sf(s, df)) if df else np.nan


# ================================================================ bootstrap of the rank tests
@pjit
def _boot(E, Y0, C0, Zd, Ld, G, Q, T, m, k, wild, B, seed):
    """Restricted recursion under rank r: dY_t = C0 (Y_{t-1}, Ld_t) + deterministic + lags + resampled residuals."""
    out = np.empty((B, 2))
    n = T - k
    nl = Ld.shape[1]
    for b in prange(B):
        np.random.seed(seed + b)
        Y = np.zeros((T, m))
        Y[:k] = Y0
        for t in range(k, T):
            if wild:
                s = np.random.randn()
                i = t - k
            else:
                s, i = 1., np.random.randint(0, n)
            for j in range(m):
                v = E[i, j] * s
                for a in range(m):
                    v += C0[j, a] * Y[t - 1, a]
                for a in range(nl):
                    v += C0[j, m + a] * Ld[t - k, a]
                for a in range(Zd.shape[1]):
                    v += Zd[t - k, a] * G[a, j]
                for h in range(1, k):
                    for a in range(m):
                        v += (Y[t - h, a] - Y[t - h - 1, a]) * G[Zd.shape[1] + (h - 1) * m + a, j]
                Y[t, j] = Y[t - 1, j] + v
        D = Y[k:] - Y[k - 1:-1]
        L = np.empty((n, m + nl))
        L[:, :m] = Y[k - 1:-1]
        L[:, m:] = Ld
        X = np.empty((n, Zd.shape[1] + m * (k - 1)))
        X[:, :Zd.shape[1]] = Zd
        for h in range(1, k):
            for a in range(m):
                for t in range(n):
                    X[t, Zd.shape[1] + (h - 1) * m + a] = Y[k + t - h, a] - Y[k + t - h - 1, a]
        if X.shape[1]:
            Qx = np.ascontiguousarray(np.linalg.qr(X)[0])
            D, L = D - Qx @ (Qx.T @ D), L - Qx @ (Qx.T @ L)
        try:
            w = _eigs(np.ascontiguousarray(D), np.ascontiguousarray(L))[:m]
        except Exception:
            out[b] = np.nan
            continue
        s = 0.
        for j in range(Q, m):
            s -= np.log(1 - min(max(w[j], 0.), 1 - 1e-12))
        out[b, 0], out[b, 1] = n * s, -n * np.log(1 - min(max(w[Q], 0.), 1 - 1e-12))
    return out


def bootrank(Y, f, wild=False, B=399, seed=1, cb=None):
    """Cavaliere, Rahbek and Taylor (2012, 2014): bootstrap under each rank, residuals and parameters restricted."""
    m, k, T = f["m"], f["k"], len(Y)
    nz = f["Z"].shape[1] - m * (k - 1)
    r = []
    for q in range(m):
        v = vecm2(f, q)
        e = v["e"] - v["e"].mean(0)
        D = _boot(np.ascontiguousarray(e), np.ascontiguousarray(Y[:k]), np.ascontiguousarray(v["Pi"]), np.ascontiguousarray(f["Z"][:, :nz]), np.ascontiguousarray(f["L"][:, m:]), np.ascontiguousarray(v["G"]), q, T, m, k, wild, B, seed + 104729 * q)
        D = D[np.isfinite(D).all(1)]
        r.append(dict(ptrace=((D[:, 0] >= f["trace"][q]).sum() + 1) / (len(D) + 1), pmax=((D[:, 1] >= f["max"][q]).sum() + 1) / (len(D) + 1), cv=np.quantile(D[:, 0], [.99, .95, .9]), draws=D[:, 0]))
        if cb:
            cb((q + 1) / m)
    return r


def vecm2(f, r):
    """Estimates that do not need a normalisation: Pi and the other coefficients."""
    b = f["V"][:, :r]
    X = np.column_stack([f["L"] @ b, f["Z"]])
    G = np.linalg.lstsq(X, f["dY"], rcond=None)[0]
    return dict(Pi=G[:r].T @ b.T if r else np.zeros((f["m"], f["L"].shape[1])), G=G[r:], e=f["dY"] - X @ G)


# ================================================================ lags, recursion, diagnostics, choice of the deterministic part
def lagtab(Y, kmax, case, F=None, unres=None):
    """Information criteria of the VAR in levels on one sample, and the sequential test."""
    T, m = Y.shape
    U, R = dterms(T, case, F, None, unres)
    D = np.column_stack([U, R])
    kmax = min(kmax, int((T - D.shape[1] - 6) / (m + 1)))
    if kmax < 1:
        raise ModelError("Too few periods for a VAR with these series.")
    r = []
    for k in range(1, kmax + 1):
        X = np.column_stack([D] + [np.vstack([np.full((j, m), np.nan), Y[:-j]]) for j in range(1, k + 1)])[kmax:]
        if X.shape[1] + m > len(X):
            break
        e = purge(Y[kmax:], X)
        n, p = len(e), X.shape[1] * m
        ld = np.linalg.slogdet(e.T @ e / n)[1]
        q = dict(k=k, aic=ld + 2 * p / n, bic=ld + np.log(n) * p / n, hq=ld + 2 * np.log(np.log(n)) * p / n, fpe=np.exp(ld) * ((n + X.shape[1]) / (n - X.shape[1])) ** m, ld=ld, lr=np.nan, p=np.nan)
        if r:
            q["lr"] = (n - X.shape[1]) * (r[-1]["ld"] - ld)
            q["p"] = float(CHI2.sf(q["lr"], m * m))
        r.append(q)
    return r


def fterms(T, k, cum=False):
    t = np.arange(1, T + 1) / T
    return np.column_stack([g(2 * np.pi * j * t) for j in (range(1, k + 1) if cum else [k]) for g in (np.sin, np.cos)])


def shapes(Y, kmax, case, fmax=3, cum=False, trim=.2):
    """Compares three deterministic parts for each rank by the Schwarz criterion (Pascalau, Lee, Nazlioglu and Lu 2022):
    none added, a level shift at an unknown date, Fourier terms. Lags are chosen with each one."""
    T, m = Y.shape
    kmax = min(kmax, max(1, int((T - 10) / (m + 3)) - 1))
    lo, hi = int(trim * T) + 1, T - int(trim * T)
    step = max(1, (hi - lo) // 60)
    M = {("none", 0, k): fit(Y, k, case) for k in range(1, kmax + 1)}
    pen = lambda r, k, x: ((m + (case in (2, 4))) * r + m * r - r * r + m * x + m * m * (k - 1)) * np.log(T)
    for k in range(1, kmax + 1):
        for f in range(1, fmax + 1):
            M["fourier", f, k] = fit(Y, k, case, fterms(T, f, cum))
        best = max(((tb, fit(Y, k, case, tb=tb)) for tb in range(lo, hi + 1, step)), key=lambda z: z[1]["ll"][-1])
        for tb in range(max(lo, best[0] - step + 1), min(hi, best[0] + step - 1) + 1):
            g = fit(Y, k, case, tb=tb)
            if g["ll"][-1] > best[1]["ll"][-1]:
                best = tb, g
        M["shift", best[0], k] = best[1]
    out = []
    for r in range(m):
        d = {}
        for (s, a, k), g in M.items():
            x = {"none": 0, "shift": 2, "fourier": 2 * (a if cum else 1) + 1}[s]
            v = -2 * g["ll"][r] * T / g["n"] + pen(r, k, x)
            if s not in d or v < d[s][0]:
                d[s] = v, a, k, g["trace"][r]
        out.append(d)
    return out


def recursive(Y, k, case, start=.5, F=None, window=None):
    """Trace statistics on growing samples (or windows of fixed length), short-run part re-estimated each time."""
    T = len(Y)
    lo = max(int(start * T), k * (Y.shape[1] + 1) + 14) if window is None else window
    E = np.arange(lo, T + 1)
    out = np.full((len(E), Y.shape[1]), np.nan)
    for i, e in enumerate(E):
        s = 0 if window is None else e - window
        try:
            out[i] = fit(Y[s:e], k, case, None if F is None else F[s:e])["trace"]
        except (ModelError, np.linalg.LinAlgError):
            pass
    return E, out


def diag(e, X, h=4):
    """Autocorrelation (Breusch-Godfrey with the F form of Rao), normality (Doornik-Hansen), ARCH of each equation."""
    from scipy import stats
    n, m = e.shape
    r = []
    for q in range(1, h + 1):
        Z = np.column_stack([np.vstack([np.zeros((j, m)), e[:-j]]) for j in ([q] if h > 0 else [])])
        W = np.column_stack([X, Z])
        S0, u = e.T @ e / n, purge(e, W)
        S1 = u.T @ u / n
        p1 = Z.shape[1]
        lr = (n - W.shape[1] + p1 - p1 - .5 * (m - p1 + 1)) * (np.linalg.slogdet(S0)[1] - np.linalg.slogdet(S1)[1])
        r.append(dict(name=f"Autocorrelation at lag {q}", stat=lr, df=m * p1, p=float(CHI2.sf(lr, m * p1))))
    C = np.corrcoef(e.T)
    w, V = np.linalg.eigh(np.atleast_2d(C))
    s = (e - e.mean(0)) / e.std(0)
    y = s @ V @ np.diag(w ** -.5) @ V.T
    b1, b2 = (y ** 3).mean(0), (y ** 4).mean(0)
    be = 3 * (n * n + 27 * n - 70) * (n + 1) * (n + 3) / ((n - 2) * (n + 5) * (n + 7) * (n + 9))
    w2 = -1 + np.sqrt(2 * (be - 1))
    z1 = np.arcsinh(b1 * np.sqrt((w2 - 1) / 2 * (n + 1) * (n + 3) / (6 * (n - 2)))) / np.sqrt(np.log(np.sqrt(w2)))
    d = (n - 3) * (n + 1) * (n * n + 15 * n - 4)
    a, c, kk = (n - 2) * (n + 5) * (n + 7) * (n * n + 27 * n - 70) / (6 * d), (n - 7) * (n + 5) * (n + 7) * (n * n + 2 * n - 5) / (6 * d), (n + 5) * (n + 7) * (n ** 3 + 37 * n * n + 11 * n - 313) / (12 * d)
    al = a + b1 ** 2 * c
    z2 = ((np.maximum((b2 - 1 - b1 ** 2) * 2 * kk, 1e-12) / (2 * al)) ** (1 / 3) - 1 + 1 / (9 * al)) * np.sqrt(9 * al)
    dh = float((z1 ** 2 + z2 ** 2).sum())
    r.append(dict(name="Normality (Doornik-Hansen)", stat=dh, df=2 * m, p=float(CHI2.sf(dh, 2 * m))))
    one = []
    for j in range(m):
        u = e[:, j] ** 2
        A = np.column_stack([np.ones(n - h)] + [u[h - i:n - i] for i in range(1, h + 1)])
        v = purge(u[h:], A)
        lm = (n - h) * (1 - v.var() / u[h:].var())
        jb = stats.jarque_bera(e[:, j])
        one.append(dict(arch=lm, parch=float(CHI2.sf(lm, h)), jb=float(jb[0]), pjb=float(jb[1])))
    return r, one
