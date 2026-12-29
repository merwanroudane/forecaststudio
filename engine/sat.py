"""Indicator saturation and general-to-specific selection (Hendry 1999; Hendry, Johansen and Santos 2008; Castle, Doornik, Hendry and Pretis 2015; Jiao and Pretis 2022)."""
import math
import numpy as np
from scipy import stats
from .base import ModelError
from .nbx import jit

KIND = {"iis": "Impulses (outliers)", "sis": "Steps (level shifts)", "tis": "Broken trends", "dis": "Differenced impulses", "tc": "Transitory changes", "qis": "Broken quadratic trends", "cis": "Broken cubic trends", "pis": "Seasonal steps", "mis": "Steps in coefficients"}


def indicators(kind, n, code, per=1, X=None, Xn=(), delta=.7):
    """Candidate columns, their names and (kind, position, detail)."""
    I, nm, info = [], [], []
    t = np.arange(n)
    for j in range(n):
        d = t - j
        on = d >= 0
        if kind == "iis":
            c = (d == 0) * 1.
        elif j == 0:
            continue
        elif kind == "sis":
            c = on * 1.
        elif kind in ("tis", "qis", "cis"):
            c = np.where(on, d + 1., 0) ** {"tis": 1, "qis": 2, "cis": 3}[kind]
        elif kind == "dis":
            c = (d == 0) * 1. - (d == -1)
        elif kind == "tc":
            c = np.where(on, delta ** np.where(on, d, 0), 0)
        elif kind == "pis":
            c = (on & (d % per == 0)) * 1.
        elif kind == "mis":
            for i, v in enumerate(Xn):
                I.append(on * X[:, i])
                nm.append(f"{v} from {code(j)}")
                info.append((kind, j, i))
            continue
        I.append(c)
        nm.append({"iis": "Impulse", "sis": "Step", "tis": "Trend", "qis": "Quadratic trend", "cis": "Cubic trend", "dis": "Pair of impulses", "tc": "Transitory change", "pis": "Seasonal step"}[kind] + " " + code(j))
        info.append((kind, j, -1))
    return np.column_stack(I), nm, info


@jit
def _elim(G, g, s0, df0, act, cr, keep):
    """Backward elimination from the set act: the smallest t ratio leaves until all are above the critical value of their degrees of freedom."""
    k = len(g)
    ix = np.flatnonzero(act)
    m = len(ix)
    P = np.zeros((k, k))
    if m:
        S = np.zeros((m, m))
        for a in range(m):
            for c in range(m):
                S[a, c] = G[ix[a], ix[c]]
        Q = np.linalg.inv(S)
        for a in range(m):
            for c in range(m):
                P[ix[a], ix[c]] = Q[a, c]
    b = P @ g
    s = s0 - b @ g
    on = act.copy()
    while m:
        w, j = np.inf, -1
        for i in range(k):
            if on[i] and not keep[i]:
                v = b[i] * b[i] / P[i, i]
                if v < w:
                    w, j = v, i
        if j < 0 or w / (s / (df0 - m)) >= cr[df0 - m]:
            break
        p = P[:, j].copy()
        s += b[j] * b[j] / p[j]
        b = b - p * (b[j] / p[j])
        P -= np.outer(p, p) / p[j]
        on[j] = False
        b[j] = 0
        m -= 1
    return on, s, m


@jit
def _paths(G, g, s0, df0, act, cr, keep, n, k0, most, ic):
    """One search path for each term that is not significant at the start; the terminal model with the smallest criterion."""
    k = len(g)
    ix = np.flatnonzero(act)
    m = len(ix)
    if m == 0:
        return act, s0, 1
    S = np.zeros((m, m))
    for a in range(m):
        for c in range(m):
            S[a, c] = G[ix[a], ix[c]]
    Q = np.linalg.inv(S)
    b = Q @ g[ix]
    s = s0 - b @ g[ix]
    F = np.array([b[i] * b[i] / Q[i, i] for i in range(m)]) / (s / (df0 - m))
    best, bs, bv, seen = act.copy(), s, np.inf, 0
    o = np.argsort(F)
    for q in range(m + 1):
        i = o[q - 1] if q else 0
        a = act.copy()
        if q:
            if F[i] >= cr[df0 - m] or keep[ix[i]] or q > most:
                continue
            a[ix[i]] = False
        on, s1, m1 = _elim(G, g, s0, df0, a, cr, keep)
        v = s1 / (df0 - m1)
        c = n * np.log(v) + (df0 - m1) + (np.log(n) if ic == 0 else 2. if ic == 1 else 2 * np.log(np.log(n))) * (k0 + m1)
        seen += 1
        if c < bv - 1e-9:
            best, bs, bv = on, s1, c
    return best, bs, seen


def _indep(A, tol=1e-9):
    """First linearly independent columns (columns scaled to one, fixed part already taken out)."""
    from scipy.linalg import qr
    d = np.sqrt((A ** 2).sum(0))
    ok = d > 1e-7
    if not ok.any():
        return ok
    out = np.zeros(A.shape[1], bool)
    Q = np.zeros((A.shape[0], 0))
    for j in np.flatnonzero(ok):
        v = A[:, j] / d[j]
        v = v - Q @ (Q.T @ v)
        v = v - Q @ (Q.T @ v)
        r = np.linalg.norm(v)
        if r > 1e-6:
            Q = np.column_stack([Q, v / r])
            out[j] = True
        if Q.shape[1] >= A.shape[0] - 1:
            break
    return out


class Search:
    """Selection over candidate columns A with fixed regressors Z (always kept)."""

    def __init__(self, y, Z, p=.01, ic="bic", paths=100):
        self.y, self.n, self.k0 = y, len(y), Z.shape[1]
        self.Q = np.linalg.qr(Z)[0] if Z.shape[1] else np.zeros((len(y), 0))
        self.r = y - self.Q @ (self.Q.T @ y)
        self.p, self.ic, self.paths = p, {"bic": 0, "aic": 1, "hq": 2}[ic], paths
        self.df0 = self.n - self.k0
        self.cr = np.r_[np.inf, stats.t.isf(p / 2, np.arange(1, self.n + 1)) ** 2]
        self.s0 = float(self.r @ self.r)
        self.count = 0

    def out(self, A):
        A = A - self.Q @ (self.Q.T @ A)
        d = np.sqrt((A ** 2).sum(0))
        return A / np.where(d > 1e-7, d, np.inf)

    def __call__(self, A, ix, keep=None):
        """A: columns after self.out. Returns the retained positions."""
        ix = np.asarray(ix, int)
        if not len(ix):
            return ix
        B = A[:, ix]
        g = _indep(B)
        ix, B = ix[g], np.ascontiguousarray(B[:, g])
        if not len(ix):
            return ix
        kp = np.zeros(len(ix), bool) if keep is None else np.isin(ix, keep)
        on, s, c = _paths(B.T @ B, B.T @ self.r, self.s0, self.df0, np.ones(len(ix), bool), self.cr, kp, self.n, self.k0, self.paths, self.ic)
        self.count += c
        return ix[on]


def saturate(y, Z, sets, p=.01, block=30, ratio=.8, ic="bic", paths=100, merge=2, cb=None):
    """sets: list of (kind, columns). Blocks within each kind, their union, then the union over kinds. merge: extra passes in which rejected blocks meet the retained terms."""
    S = Search(y, Z, p, ic, paths)
    n, k0 = len(y), Z.shape[1]
    A = S.out(np.column_stack([c for _, c in sets]))
    off = np.r_[0, np.cumsum([c.shape[1] for _, c in sets])]
    mx = max(5, min(block, int(n * ratio) - k0))
    if n * ratio - k0 < 5:
        raise ModelError("Too few periods for the regressors that are always kept.")
    log, fin = [], []
    tot = sum(-(-(b - a) // mx) for a, b in zip(off[:-1], off[1:]))
    done = 0
    for (kd, _), a, b in zip(sets, off[:-1], off[1:]):
        nb = -(-(b - a) // mx)
        bl = np.array_split(np.arange(a, b), nb)
        u = np.zeros(0, int)
        for q in bl:
            u = np.union1d(u, S(A, q)).astype(int)
            done += 1
            if cb:
                cb(.8 * done / tot)
        n0 = len(u)
        u = _union(S, A, u, n, k0)
        for _ in range(merge - 1):                           # second pass: each block next to what was retained
            w = u
            for q in bl:
                q = np.setdiff1d(q, u)
                if len(q) and len(u) + k0 + 5 < n * ratio:
                    c = q[:max(0, int(n * ratio) - k0 - len(u))]
                    w = np.union1d(w, S(A, np.r_[u, c])).astype(int)
            w = _union(S, A, w, n, k0)
            if len(w) == len(u) and (np.sort(w) == np.sort(u)).all():
                break
            u = w
        log.append((kd, b - a, nb, n0, len(u)))
        fin.append(u)
    u = np.concatenate(fin).astype(int)
    if len(sets) > 1:
        u = _union(S, A, u, n, k0)
    return np.sort(u), log, S.count


def _union(S, A, u, n, k0):
    """Selection over a union; when it is larger than the sample allows, in halves first."""
    while len(u) > .8 * (n - k0):
        v = np.concatenate([S(A, q) for q in np.array_split(u, 2 + int(len(u) / n))])
        if len(v) >= len(u):
            v = v[:int(.8 * (n - k0))]
        u = v
    return S(A, u)


# ================================================================ theory and tests
def gauge(p, n, m=1, inf=False):
    """Standard error of the share of outliers found when there is none (Jiao and Pretis 2022)."""
    c = stats.norm.isf(p / 2)
    f, psi = stats.norm.pdf(c), 1 - p
    tau = psi - 2 * c * f
    chi = 3 * psi - 2 * c * (c * c + 3) * f
    r = (c * c - tau / psi) * c * f / tau
    if inf:
        v = psi * (1 - psi) + (chi - tau ** 2 / psi) * (c * f) ** 2 / ((1 - r) * tau) ** 2
    else:
        a = (1 - r ** (m - 1)) / ((1 - r) * tau)
        eta = (a * a + 2 * a * r ** (m - 1)) * (chi - tau ** 2 / psi) / 2 + r ** (2 * (m - 1))
        v = psi * (1 - psi) + 2 * (c * f) ** 2 * eta + 2 * c * f * r ** (m - 1) * (tau - psi)
    return math.sqrt(v / n)


def corrections(p, m=1):
    """Factors for the error variance and for the standard errors of the regressors after impulse saturation (Johansen and Nielsen 2016)."""
    c = stats.norm.isf(p / 2)
    psi = 1 - p
    f = stats.norm.pdf(c)
    tau = psi - 2 * c * f
    r = 2 * c * f / psi
    a = (1 - r ** m) / ((1 - r) * psi)
    return math.sqrt(psi / tau), math.sqrt((a * a + 2 * a * r ** m) * tau + r ** (2 * m))


def outliers(k, n, p):
    """Share and number of retained impulses against the false ones expected."""
    s = (k / n - p) / gauge(p, n)
    q = stats.poisson.pmf(np.arange(0, max(200, 4 * k + 50)), p * n)
    pp = float(min(1, q[q <= stats.poisson.pmf(k, p * n) * (1 + 1e-7)].sum()))
    return (s, float(2 * stats.norm.sf(abs(s)))), (k, pp)


def scaling(ps, share, n, B=20000, seed=1):
    """Tests over several target sizes: sum and largest deviation (Jiao and Pretis 2022)."""
    ps, share = np.asarray(ps, float), np.asarray(share, float)
    o = np.argsort(ps)[::-1]
    ps, share = ps[o], share[o]
    c = stats.norm.isf(ps / 2)
    f = c * stats.norm.pdf(c)
    tau = 1 - ps - 2 * f
    K = len(ps)
    S = np.empty((K, K))
    for i in range(K):
        for j in range(K):
            a, b = min(ps[i], ps[j]), max(ps[i], ps[j])
            S[i, j] = a * (1 - b) + f[i] * (tau[j] + ps[j] - 1) + f[j] * (tau[i] + ps[i] - 1) + 2 * f[i] * f[j]
    d = math.sqrt(n) * (share - ps)
    s = d.sum() / math.sqrt(S.sum())
    w, U = np.linalg.eigh(S)
    G = np.random.default_rng(seed).standard_normal((B, K)) @ (U * np.sqrt(np.maximum(w, 0))).T
    m = np.abs(d).max()
    return (float(s), float(2 * stats.norm.sf(abs(s)))), (float(m), float(np.mean(np.abs(G).max(1) > m)))


def distortion(y, Z, m, k, p):
    """Estimates with impulses against least squares without them (Jiao, Pretis and Schwarz 2024). m: final regression, first Z.shape[1] coefficients are those of Z; k: impulses."""
    n, q = Z.shape
    c = stats.norm.isf(p / 2)
    f, psi = stats.norm.pdf(c), 1 - p
    tau = psi - 2 * c * f
    rho = psi ** 2 / (4 * c * c * f * f + 4 * tau * c * f + tau)
    a = 2 * c * f - psi
    av = (a * a + 2 * tau * a + tau) / psi ** 2
    d = m.b[:q] - np.linalg.lstsq(Z, y, rcond=None)[0]
    if np.abs(d).max() < 1e-12:
        return 0., q, 1., d
    V = av * n * ((n - k) / n) / (tau / psi) * m.V[:q, :q]
    s = float(n * d @ np.linalg.solve(V, d))
    return s, q, float(stats.chi2.sf(s, q)), d


def debias(b, se, p, n):
    """One- and two-step correction of a retained coefficient for its selection (Hendry and Krolzig 2005)."""
    c = stats.t.isf(p / 2, n)
    f, F = stats.norm.pdf, stats.norm.cdf
    r = lambda t: (f(c - t) - f(-c - t)) / (1 - F(c - t) + F(-c - t))
    t = np.asarray(b) / se
    d = r(t)
    e = r(t - d)
    on = np.abs(t) > c
    return np.where(on, b * (1 - d / t), b), np.where(on, b * (1 - e / t), b)


def path(m, k0, info, C, kinds=("sis", "tis", "qis", "cis"), base=0):
    """Intercept over time with its standard error: constant (column base) plus the retained indicators of these kinds."""
    n = m.n
    R = np.zeros((n, m.k))
    R[:, base] = 1
    for i, (kd, j, _) in enumerate(info):
        if kd in kinds:
            R[:, k0 + i] = C[:, i]
    return R @ m.b, np.sqrt(np.maximum(np.einsum("ij,jk,ik->i", R, m.V, R), 0))
