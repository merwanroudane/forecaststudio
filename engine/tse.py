"""Dynamic effects of one equation: impulse, step and general responses of autoregressive distributed lag and error correction models,
with interactions (Warner, Vande Kamp and Jordan 2026; Vande Kamp, Jordan and Rajan 2025). Derivatives are exact, by recursion."""
import itertools
import numpy as np
from scipy import stats
from scipy.special import comb
from .base import ModelError
from .lsq import LS


def lagm(x, L, a=1):
    """Columns x(t-a) ... x(t-L), missing at the start."""
    n = len(x)
    return np.column_stack([np.r_[np.full(j, np.nan), x[:n - j]] for j in range(a, L + 1)]) if L >= a else np.empty((n, 0))


def lab(v, j):
    return v if j == 0 else f"{v}(-{j})"


def design(y, X, yn, xn, p, q, F, Fn, z=None, zn="", full=True, zq=0):
    """Autoregressive distributed lag columns: fixed terms, y lags, lags of each regressor, moderator, products of the first regressor and the moderator."""
    C, N, G = [F], list(Fn), {"fix": list(range(F.shape[1]))}
    k = F.shape[1]

    def put(key, A, n):
        nonlocal k
        C.append(A)
        N.extend(n)
        G[key] = list(range(k, k + A.shape[1]))
        k += A.shape[1]
    put("y", lagm(y, p), [lab(yn, j) for j in range(1, p + 1)])
    for i, v in enumerate(xn):
        put(v, lagm(X[:, i], q[i], 0), [lab(v, j) for j in range(q[i] + 1)])
    if z is not None:
        put("z", lagm(z, zq, 0), [lab(zn, j) for j in range(zq + 1)])
        A, n, ix = [], [], []
        for a in range(q[0] + 1):
            for b in range(zq + 1) if full else ([a] if a <= zq else []):
                A.append(lagm(X[:, 0], a, a)[:, 0] * lagm(z, b, b)[:, 0])
                n.append(f"{lab(xn[0], a)}·{lab(zn, b)}")
                ix.append(a)
        put("xz", np.column_stack(A), n)
        G["xzlag"] = ix
    return np.column_stack(C), N, G


def select(y, X, pm, qm, F, ic="aic", pmin=0, share=False, zcols=None):
    """Lag orders by an information criterion over one common sample. Returns the best orders and the table of the best ten."""
    n, k = X.shape
    s = max([pm] + list(qm))
    P, Q = lagm(y, pm)[s:], [lagm(X[:, i], qm[i], 0)[s:] for i in range(k)]
    B = F[s:] if zcols is None else np.column_stack([F, zcols])[s:]
    Y = y[s:]
    ok = np.isfinite(B).all(1)
    B, Y, P, Q = B[ok], Y[ok], P[ok], [a[ok] for a in Q]
    n = len(Y)
    W = np.column_stack([B, P] + Q + [Y])
    W = W / np.maximum(np.sqrt((W ** 2).sum(0)), 1e-300)
    S = W.T @ W
    ty = float(((Y / np.sqrt(Y @ Y)) ** 2).sum()) if Y @ Y > 0 else 1.
    off = np.cumsum([B.shape[1], pm] + [a.shape[1] for a in Q])
    L = W.shape[1] - 1

    def crit(c):
        ix = list(range(B.shape[1])) + list(range(off[0], off[0] + c[0])) + [j for i in range(k) for j in range(off[i + 1], off[i + 1] + c[i + 1] + 1)]
        m = len(ix)
        if n - m < 3:
            return np.inf, m
        A = S[np.ix_(ix, ix)]
        b = np.linalg.lstsq(A, S[ix, L], rcond=1e-12)[0]
        r = max(ty - b @ S[ix, L], 1e-300)
        v = {"aic": 2 * m, "bic": m * np.log(n), "hq": 2 * m * np.log(np.log(n)), "aicc": 2 * m + 2 * m * (m + 1) / max(n - m - 1, 1)}[ic]
        return n * np.log(r / n) + v, m
    R = [range(pmin, pm + 1)] + [range(0, a + 1) for a in qm]
    T = {}
    if share:
        for a, b in itertools.product(R[0], range(max(qm) + 1)):
            c = (a,) + tuple(min(b, u) for u in qm)
            T[c] = crit(c)
    elif np.prod([len(r) for r in R]) <= 4000:
        for c in itertools.product(*R):
            T[c] = crit(c)
    else:                                                    # one order at a time, until nothing improves
        c = tuple(r[-1] for r in R)
        while True:
            c0 = c
            for i, r in enumerate(R):
                for v in r:
                    d = c[:i] + (v,) + c[i + 1:]
                    if d not in T:
                        T[d] = crit(d)
                c = min((c[:i] + (v,) + c[i + 1:] for v in r), key=lambda d: T[d][0])
            if c == c0:
                break
    o = sorted(T, key=lambda c: T[c][0])
    if not np.isfinite(T[o[0]][0]):
        raise ModelError("Too few periods for these lags. Lower the largest lag orders.")
    return o[0], [(c, T[c][0], T[c][1]) for c in o[:10]], n


class Model:
    """The estimated equation with what the effects need."""

    def __init__(self, y, X, yn, xn, p, q, F, Fn, vce="ols", bw=None, z=None, zn="", full=True, zq=0, start=0):
        Z, N, self.G = design(y, X, yn, xn, p, q, F, Fn, z, zn, full, zq)
        ok = np.isfinite(Z).all(1) & np.isfinite(y)
        ok[:start] = False
        self.at = np.flatnonzero(ok)
        if len(self.at) < Z.shape[1] + 4:
            raise ModelError(f"The equation has {Z.shape[1]} coefficients for {len(self.at)} periods. Use fewer lags or fewer variables.")
        self.m = LS(y[ok], Z[ok], N, vce, bw)
        self.p, self.q, self.yn, self.xn, self.zn, self.y, self.zs = p, list(q), yn, list(xn), zn, y, z
        self.a = self.m.b[self.G["y"]]
        self.inter = z is not None
        if p:
            C = np.zeros((p, p))
            C[0] = self.a
            C[np.arange(1, p), np.arange(p - 1)] = 1
            self.roots = np.linalg.eigvals(C)
        else:
            self.roots = np.zeros(0)
        self.modulus = float(np.abs(self.roots).max()) if p else 0.

    def betas(self, v, zval=None):
        """Lag coefficients of v and their derivatives. zval: value of the moderator."""
        K = self.m.k
        ix = self.G[v]
        J = np.zeros((len(ix), K))
        J[np.arange(len(ix)), ix] = 1
        if zval is not None and v == self.xn[0] and self.inter:
            for c, a in zip(self.G["xz"], self.G["xzlag"]):
                J[a, c] += zval
        return J @ self.m.b, J

    def pulse(self, v, S, zval=None, b=None, a=None):
        """Impulse responses 0..S and their Jacobian."""
        be, Jb = self.betas(v, zval)
        K, al, iy = self.m.k, self.a, self.G["y"]
        xi, J = np.zeros(S + 1), np.zeros((S + 1, K))
        for s in range(S + 1):
            if s < len(be):
                xi[s] += be[s]
                J[s] += Jb[s]
            for i in range(1, min(s, self.p) + 1):
                xi[s] += al[i - 1] * xi[s - i]
                J[s] += al[i - 1] * J[s - i]
                J[s, iy[i - 1]] += xi[s - i]
        return xi, J

    def lrm(self, v, zval=None):
        """Long-run multiplier and its gradient."""
        be, Jb = self.betas(v, zval)
        d = 1 - self.a.sum()
        g = Jb.sum(0) / d
        g[self.G["y"]] += be.sum() / d ** 2
        return be.sum() / d, g

    def steady(self, val, zval=None):
        """Level of y when every regressor stays at its value, with the gradient. val: value of each column that is not a lag of y."""
        x = val.copy()
        if zval is not None and self.inter:
            x[self.G["z"]] = zval
            for c, a in zip(self.G["xz"], self.G["xzlag"]):
                x[c] = val[self.G[self.xn[0]][a]] * zval
        x[self.G["y"]] = 0
        d = 1 - self.a.sum()
        s = x @ self.m.b / d
        g = x / d
        g[self.G["y"]] = s / d
        return s, g

    def ecm(self):
        """The same model written as an error correction equation: names, coefficients and covariance matrix."""
        K, L, N = self.m.k, [], []

        def row(ix, w=1.):
            r = np.zeros(K)
            r[list(ix)] = w
            return r
        G, c = self.G, 0.
        for j in G["fix"]:
            L.append(row([j]))
            N.append(self.m.names[j])
        iy = G["y"]
        L.append(row(iy))
        N.append(lab(self.yn, 1))
        for j in range(1, self.p):
            L.append(row(iy[j:], -1.))
            N.append("Δ" + lab(self.yn, j))
        for v in self.xn:
            ix = G[v]
            L.append(row(ix))
            N.append(lab(v, 1))
            for j in range(max(len(ix) - 1, 1)):
                L.append(row(ix[j + 1:], -1.) if j else row([ix[0]]))
                N.append("Δ" + lab(v, j))
        L = np.array(L)
        b = L @ self.m.b
        b[N.index(lab(self.yn, 1))] -= 1
        return N, b, L @ self.m.V @ L.T


# ================================================================ weights of the shock history
def weights(h, dx, dy, S):
    """Lower triangular matrix that turns impulse responses into the response to a history of order h."""
    m = h - dx + dy
    W = np.zeros((S + 1, S + 1))
    w = np.array([comb(m + j, j) if m >= 0 else (-1) ** j * comb(abs(m) - 1, j) for j in range(S + 1)], float)
    for s in range(S + 1):
        W[s, :s + 1] = w[s::-1]
    return W


def custom(hist, dx, dy, S):
    """The same for any path of the regressor, given in its levels."""
    h = np.r_[np.asarray(hist, float), np.full(max(0, S + 1 - len(hist)), hist[-1])][:S + 1]
    for _ in range(dx):
        h = np.r_[h[0], np.diff(h)]
    W = np.zeros((S + 1, S + 1))
    for s in range(S + 1):
        W[s, :s + 1] = h[s::-1]
    for _ in range(dy):
        W = np.cumsum(W, 0)
    return W


def history(shock, S, size=1., hist=None):
    """Path of the regressor itself, for the figure."""
    if hist is not None:
        h = np.asarray(hist, float)
        return size * np.r_[h, np.full(max(0, S + 1 - len(h)), h[-1])][:S + 1]
    return size * np.array([(1. if j == 0 else 0.) if shock == -1 else comb(shock + j, j) if shock >= 0 else (-1) ** j * comb(abs(shock) - 1, j) for j in range(S + 1)], float)


def effect(M, v, S, shock=-1, hist=None, dx=0, dy=0, cum=False, size=1., zval=None, base=None):
    """Estimate and Jacobian of the general dynamic response. dx, dy: differences to undo. base: (level, gradient), for fitted values."""
    W = custom(hist, dx, dy, S) if hist is not None else weights(shock, dx, dy, S)
    if cum:
        W = np.cumsum(W, 0)
    xi, J = M.pulse(v, S, zval)
    e, J = size * W @ xi, size * W @ J
    if base is not None:
        e, J = e + base[0], J + base[1]
    return e, J


def has_lrm(shock, dx, dy, cum, hist=None):
    """The long run is finite and different from zero only when the orders cancel."""
    if hist is not None:
        return False
    return shock - dx + dy + cum == 0


def bands(M, e, J, level=.95, how="delta", draws=20000, seed=1):
    """Standard errors and limits: pointwise, or simultaneous over all horizons."""
    V = J @ M.m.V @ J.T
    se = np.sqrt(np.maximum(np.diag(V), 0))
    c = stats.norm.ppf(.5 + level / 2)
    if how == "sup":
        k = se > 1e-12 * max(se.max(), 1e-300)
        C = V[np.ix_(k, k)] / np.outer(se[k], se[k])
        w, U = np.linalg.eigh((C + C.T) / 2)
        g = np.random.default_rng(seed).standard_normal((draws, k.sum())) @ (U * np.sqrt(np.maximum(w, 0))).T
        c = float(np.quantile(np.abs(g).max(1), level))
    return se, e - c * se, e + c * se, c


def boot(M, fn, B=999, wild=True, seed=1, cb=None):
    """Recursive bootstrap of any function of the model: the regressors stay as observed, y is rebuilt from its own lags. fn(model) -> vector."""
    m, G = M.m, M.G
    iy, n, p = G["y"], m.n, M.p
    rest = np.setdiff1d(np.arange(m.k), iy)
    base = m.Z[:, rest] @ m.b[rest]
    e = m.e / np.sqrt(np.maximum(1 - m.h, 1e-3))
    e = e - (0 if wild else e.mean())
    rng = np.random.default_rng(seed)
    U = e * rng.choice([-1., 1.], (B, n)) if wild else e[rng.integers(0, n, (B, n))]
    if (np.diff(M.at) != 1).any():
        raise ModelError("The bootstrap needs a sample without gaps.")
    H = np.tile(M.y[M.at[0] - p:M.at[0]], (B, 1)) if p else np.zeros((B, 0))
    Y = np.empty((B, n + p))
    Y[:, :p] = H
    for t in range(n):
        Y[:, p + t] = base[t] + U[:, t] + (Y[:, t:t + p][:, ::-1] @ M.a if p else 0)
    if not np.isfinite(Y).all():
        raise ModelError("The estimated model is explosive, so bootstrap samples cannot be made. Use the delta method.")
    s = np.abs(m.Z).max(0)
    b0, V0, a0, out = m.b, m.V, M.a, []
    try:
        for r in range(B):
            Z = m.Z / s
            for j in range(p):
                Z[:, iy[j]] = Y[r, p - 1 - j:p - 1 - j + n] / s[iy[j]]
            m.b = np.linalg.lstsq(Z, Y[r, p:], rcond=None)[0] / s
            M.a = m.b[iy]
            out.append(fn(M))
            if cb and r % 50 == 0:
                cb(r / B)
    finally:
        m.b, M.a = b0, a0
    return np.array(out)


def basic(est, D, level, how="percentile"):
    """Bootstrap limits; bias: percentile limits after removing twice the bias (Hall's version)."""
    a = (1 - level) / 2
    lo, hi = np.nanquantile(D, [a, 1 - a], axis=0)
    return (lo, hi) if how == "percentile" else (2 * est - hi, 2 * est - lo)


def speed(M, v):
    """Share of the long-run effect of a lasting change that is complete at each horizon, with the usual summaries."""
    S = 400
    xi, _ = M.pulse(v, S)
    L, g = M.lrm(v)
    c = np.cumsum(xi)
    r = c / L if abs(L) > 1e-12 else np.full(S + 1, np.nan)
    f = lambda a: next((int(s) for s in range(S + 1) if np.all(np.abs(r[s:] - 1) <= 1 - a)), None) if M.modulus < 1 and np.isfinite(r).all() else None
    ml = float((np.arange(S + 1) @ xi) / xi.sum()) if M.modulus < .995 and (np.sign(xi[np.abs(xi) > 1e-12]) == np.sign(L)).all() and abs(xi.sum()) > 1e-12 else np.nan
    return dict(short=xi[0], long=L, se=float(np.sqrt(max(g @ M.m.V @ g, 0))), half=f(.5), most=f(.9), mean=ml)


def regions(e, lo, hi, x):
    """Stretches of x over which the limits exclude zero."""
    s = np.where(lo > 0, 1, np.where(hi < 0, -1, 0))
    out, i = [], 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        if s[i]:
            out.append((x[i], x[j], "positive" if s[i] > 0 else "negative"))
        i = j + 1
    return out
