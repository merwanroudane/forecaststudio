"""Parameter paths in unstable environments: the path estimator of Muller and Petalas (2010) for regressions, local projections (Inoue, Rossi and Wang 2024),
equations with instruments, weak instruments, and vector autoregressions with responses that change at every date."""
import math
import numpy as np
from scipy import stats
from .base import ModelError
from .nbx import jit, ca
from .tvp import QLL, _nw, _qnull


# ================================================================ scores of a Gaussian system
def pairs(k):
    return [(i, j) for i in range(k) for j in range(i)]


def split(E, tri=True):
    """Covariance of the errors: triangular form A S A' = D with log standard deviations, or the covariances themselves."""
    k = E.shape[1]
    S = E.T @ E / len(E)
    try:
        L = np.linalg.cholesky(S)
    except np.linalg.LinAlgError:
        raise ModelError("The errors of the equations are combinations of each other. Leave one series out.") from None
    A = np.linalg.inv(L / np.diag(L))
    if tri:
        return np.r_[[A[i, j] for i, j in pairs(k)], np.log(np.diag(L))]
    return np.array([S[i, j] for j in range(k) for i in range(j, k)])


def scores(E, J, tri=True, curv=None):
    """Scores (n, q) and average negative Hessian. J (n, k, p): derivative of the mean. curv(W): average of W'd2m, W = inverse covariance times errors."""
    n, k = E.shape
    p = J.shape[2]
    S = E.T @ E / n
    P = np.linalg.inv(S)
    W = E @ P
    sm = np.einsum("tip,ti->tp", J, W, optimize=True)
    JP = np.einsum("tip,ij->tjp", J, P, optimize=True)
    Hm = np.einsum("tip,tiq->pq", JP, J, optimize=True) / n
    if curv is not None:
        Hm = Hm - curv(W)
    if tri:
        L = np.linalg.cholesky(S)
        d = np.diag(L) ** 2
        A = np.linalg.inv(L / np.diag(L))
        U = E @ A.T
        pr = pairs(k)
        na = len(pr)
        q = p + na + k
        s = np.empty((n, q))
        H = np.zeros((q, q))
        s[:, :p], H[:p, :p] = sm, Hm
        JA = np.einsum("tip,ji->tjp", J, A, optimize=True)                  # A J
        for a, (i, j) in enumerate(pr):
            s[:, p + a] = -U[:, i] * E[:, j] / d[i]
            H[:p, p + a] = -(J[:, j] * (U[:, i] / d[i])[:, None] + JA[:, i] * (E[:, j] / d[i])[:, None]).mean(0)
            for b, (l, m) in enumerate(pr):
                if l == i:
                    H[p + a, p + b] = (E[:, j] * E[:, m]).mean() / d[i]
            H[p + a, p + na + i] = -2 * (U[:, i] * E[:, j]).mean() / d[i]
        for i in range(k):
            s[:, p + na + i] = U[:, i] ** 2 / d[i] - 1
            H[:p, p + na + i] = 2 * (JA[:, i] * (U[:, i] / d[i])[:, None]).mean(0)
            H[p + na + i, p + na + i] = 2 * (U[:, i] ** 2).mean() / d[i]
        H[p:, :p] = H[:p, p:].T
        H[p + na:, p:p + na] = H[p:p + na, p + na:].T
        return s, H
    ix = [(i, j) for j in range(k) for i in range(j, k)]
    m = len(ix)
    D = np.zeros((k * k, m))
    for a, (i, j) in enumerate(ix):
        D[i + j * k, a] = D[j + i * k, a] = 1
    q = p + m
    s, H = np.empty((n, q)), np.zeros((q, q))
    s[:, :p], H[:p, :p] = sm, Hm
    G = np.einsum("ti,tj->tij", W, W) - P
    s[:, p:] = .5 * G.reshape(n, -1) @ D
    M = W.T @ W / n
    H[p:, p:] = .5 * D.T @ (np.kron(P, M) + np.kron(M, P) - np.kron(P, P)) @ D
    for a, (i, j) in enumerate(ix):
        v = JP[:, i] * W[:, [j]] + (JP[:, j] * W[:, [i]] if i != j else 0)
        H[:p, p + a] = v.mean(0)
        H[p + a, :p] = H[:p, p + a]
    return s, H


# ================================================================ the path
@jit
def _one(x, c):
    """Path of one parameter for one value of c: r z(t), starting from x (n)."""
    n = len(x)
    r = 1 - c / n
    z, w = np.empty(n), np.empty(n)
    z[0] = x[0]
    g, a, b, q = 1., 0., 0., np.empty(n)
    for t in range(n):
        if t:
            z[t] = r * z[t - 1] + x[t] - x[t - 1]
            g *= r
        q[t] = g
        a += z[t] * g
        b += g * g
    b = a / b
    for t in range(n):
        z[t] -= b * q[t]
    w[n - 1] = z[n - 1]
    for t in range(n - 2, -1, -1):
        w[t] = r * w[t + 1] + z[t] - z[t + 1]
    return r * w


def kappa(c, n):
    t = np.arange(1, n + 1) / n
    return np.ones(n) if c == 0 else c * (1 + math.exp(-2 * c) + np.exp(2 * c * (t - 1)) + np.exp(-2 * c * t)) / (2 - 2 * math.exp(-2 * c))


def _lw(c, n):
    if not c:
        return 0.
    r = 1 - c / n
    return .5 * (math.log(n * (1 - r * r)) + (n - 1) * math.log(r) - math.log(1 - r ** (2 * n)))


class Path:
    """th: constant estimates, s: scores, H: average negative Hessian, L: lags of the long-run variance of the scores, move: positions that may change.
    grid: values of c, the size of the movement; block: number of each parameter's group when every group has its own c.
    each: the determinant in the weight of c counts once for every parameter, the marginal likelihood of as many random walks. Otherwise once for all, as the formula is printed.
    With parameters that stay constant the algorithm follows the correction published by the authors."""

    def __init__(self, th, s, H, L=0, move=None, grid=np.arange(0, 51, 5.), level=.95, block=None, each=True):
        n, q0 = s.shape
        ix = np.arange(q0) if move is None else np.asarray(move, int)
        if n < len(ix) + 10:
            raise ModelError(f"{len(ix)} parameters that change need more than {n} periods. Use fewer lags or let fewer parameters change.")
        V = _nw(s, L, False)
        d = np.sqrt(np.maximum(np.diag(V), 1e-300))
        Vi = np.linalg.pinv(V / np.outer(d, d), rcond=1e-12, hermitian=True) / np.outer(d, d)
        g = np.sqrt(np.maximum(np.abs(np.diag(H)), 1e-300))
        Hi = np.linalg.pinv(H / np.outer(g, g), rcond=1e-12, hermitian=True) / np.outer(g, g)
        C = Hi @ V @ Hi
        yt = s @ Vi @ H
        if len(ix) == q0:
            x = s @ Hi
            Sb = C
        else:                                                          # the parameters that stay constant are taken out
            Q = (H @ Vi @ H)[np.ix_(ix, ix)]
            f = np.sqrt(np.diag(Q))
            Sb = np.linalg.pinv(Q / np.outer(f, f), hermitian=True) / np.outer(f, f)
            x = yt[:, ix] @ Sb
        self.Sb = Sb
        self.x, self.yt, self.S, self.ix, self.n, self.q = x, yt[:, ix], C[np.ix_(ix, ix)], ix, n, len(ix)
        self.th, self.const, self.sd0 = np.asarray(th, float), np.asarray(th, float)[ix], np.sqrt(np.maximum(np.diag(C)[ix], 0) / n)
        self.level = level
        gr = np.array(sorted({float(c) for c in grid if c <= .8 * n} | {0.}))
        self.block = np.zeros(self.q, int) if block is None else np.asarray(block, int)[ix]
        ub = np.unique(self.block)
        if len(ub) > 1:
            if len(gr) ** len(ub) > 2000:
                raise ModelError("Too many combinations of c: use fewer values or fewer groups.")
            self.C = np.array(np.meshgrid(*[gr] * len(ub), indexing="ij")).reshape(len(ub), -1).T
        else:
            self.C = gr[:, None]
        pos = np.searchsorted(ub, self.block)
        # every parameter and every c once
        self.R = {c: np.column_stack([_one(ca(x[:, j]), c) for j in range(self.q)]) for c in gr}
        nq = np.array([(pos == b).sum() if each else 1 for b in range(len(ub))])
        lw = []
        for c in self.C:
            r = np.column_stack([self.R[c[pos[j]]][:, j] for j in range(self.q)]) if len(ub) > 1 else self.R[c[0]]
            lw.append(sum(m * _lw(a, n) for a, m in zip(c, nq)) - .5 * float(((r - x) * self.yt).sum()))
        lw = np.array(lw)
        w = np.exp(lw - lw.max())
        self.w, self.pos = w / w.sum(), pos
        self.gr = gr
        # weight of each c for each parameter
        self.W = np.array([[self.w[self.C[:, pos[j]] == c].sum() for c in gr] for j in range(self.q)])
        self.b = np.zeros((n, self.q))
        for a, c in enumerate(gr):
            self.b += self.W[:, a] * (self.const + x - self.R[c])
        v = np.zeros((n, self.q))
        dS, dB = np.diag(self.S), np.diag(Sb)
        for a, c in enumerate(gr):
            v += self.W[:, a] * ((dS + np.outer(kappa(c, n) - 1, dB)) / n + (self.const + x - self.R[c] - self.b) ** 2)
        self.se = np.sqrt(np.maximum(v, 0))
        k = stats.norm.ppf(.5 + level / 2)
        self.lo, self.hi = self.b - k * self.se, self.b + k * self.se
        self.qll = self.qll_of(range(self.q)) if n > 10 else np.nan

    def qll_of(self, js):
        """Elliott and Muller (2006) for a group of parameters; the others are constant."""
        js = list(js)
        n = self.n
        if len(js) == self.q:
            x, y = self.x, self.yt
        else:
            # information of the group once the other moving parameters are held constant
            Q = np.linalg.pinv(self.S)
            y = self.yt[:, js]
            x = np.linalg.solve(Q[np.ix_(js, js)], y.T).T
        x = x - x.mean(0)
        c = 10.
        r = np.column_stack([_one(ca(x[:, j]), c) for j in range(len(js))])
        return float(((r - x) * y).sum())

    def fulltheta(self):
        """Every parameter at every date, the constant ones repeated."""
        F = np.repeat(self.th[None], self.n, 0)
        F[:, self.ix] = self.b
        return F

    def draws(self, B, seed=1, at=None):
        """Draws of the moving parameters from the posterior of the whole path: a value of c, then the random walk given the data. (B, dates, q)"""
        g = np.random.default_rng(seed)
        n, q = self.n, self.q
        at = np.arange(n) if at is None else np.asarray(at, int)

        def half(S):
            e, U = np.linalg.eigh((S + S.T) / 2)
            return U * np.sqrt(np.maximum(e, 0))
        F, K = half(self.S) / math.sqrt(n), half(self.Sb)
        P = {c: self.const + self.x[at] - self.R[c][at] for c in self.gr}
        G = {c: _band(n, c) for c in self.gr if c}
        out = np.empty((B, len(at), q))
        ch = g.choice(len(self.w), B, p=self.w)
        for b in range(B):
            c = self.C[ch[b]]
            z = g.standard_normal(q) @ F.T
            if any(c):
                E = g.standard_normal((n, q)) @ K.T
                for u, a in enumerate(c):
                    j = np.flatnonzero(self.pos == u)
                    if a:
                        D = _back(*G[a], ca(E[:, j]))
                        out[b][:, j] = P[a][:, j] + z[j] + (D - D.mean(0))[at]
                    else:
                        out[b][:, j] = P[a][:, j] + z[j]
            else:
                out[b] = P[c[0]] + z
        return out


@jit
def _band(n, c):
    """Cholesky factor, diagonal and one below, of I + (n/c)^2 D'D: the precision of the path given the data."""
    g = (n / c) ** 2
    d, e = np.empty(n), np.zeros(n)
    for t in range(n):
        a = 1 + g * (1 if t in (0, n - 1) else 2)
        if t:
            e[t] = -g / d[t - 1]
            a -= e[t] ** 2
        d[t] = math.sqrt(a)
    return d, e


@jit
def _back(d, e, E):
    n, q = E.shape
    for t in range(n - 1, -1, -1):
        for j in range(q):
            v = E[t, j]
            if t < n - 1:
                v -= e[t + 1] * E[t + 1, j]
            E[t, j] = v / d[t]
    return E


NULL = {}


def qllp(v, n, k, B=4000):
    """Critical values at 10, 5, 1% (published up to ten parameters, simulated beyond) and simulated p-value."""
    m = min(n, 400)
    if (m, k) not in NULL:
        NULL[m, k] = np.sort(_qnull(m, k, B, 1))
    d = NULL[m, k]
    cv = QLL[:, k - 1] if k <= 10 else np.quantile(d, [.1, .05, .01])
    return cv, float((np.searchsorted(d, v, side="right") + 1) / (len(d) + 1))


# ================================================================ models
def linear(Y, X, tri=True):
    """Every equation of Y on the same X: coefficients equation by equation, then the covariance."""
    Y = Y[:, None] if Y.ndim == 1 else Y
    n, k = Y.shape
    m = X.shape[1]
    B = np.linalg.lstsq(X, Y, rcond=None)[0]
    E = Y - X @ B
    J = np.zeros((n, k, k * m))
    for i in range(k):
        J[:, i, i * m:(i + 1) * m] = X
    s, H = scores(E, J, tri)
    return dict(th=np.r_[B.T.ravel(), split(E, tri)], s=s, H=H, E=E, B=B, nb=k * m)


def twostage(y, X, Z1, Z2, gmm=False, L=0):
    """Constant structural coefficients of the endogenous X and the exogenous Z1; instruments Z2."""
    Z, R = np.column_stack([Z2, Z1]), np.column_stack([X, Z1])
    n = len(y)
    if Z.shape[1] < R.shape[1]:
        raise ModelError("There must be at least as many instruments as endogenous regressors.")
    W = np.linalg.pinv(Z.T @ Z)
    A = R.T @ Z
    b = np.linalg.solve(A @ W @ A.T, A @ W @ (Z.T @ y))
    if gmm:
        W = np.linalg.pinv(_nw(Z * (y - R @ b)[:, None], L)) / n
        b = np.linalg.solve(A @ W @ A.T, A @ W @ (Z.T @ y))
    e = y - R @ b
    g = Z.T @ e
    S = _nw(Z * e[:, None], L) * n
    J = float(g @ np.linalg.pinv(S) @ g)
    M = np.linalg.pinv(A @ W @ A.T) @ A @ W
    V = M @ S @ M.T
    return b, e, np.sqrt(np.diag(V)), (J, Z.shape[1] - R.shape[1])


def instrument(y, X, Z1, Z2, gmm=False, L=0, tri=True, bj=None):
    """System of the endogenous regressors and y in structural parameters: first stage, effect of X, effect of Z1.
    The scores are taken at the least-squares reduced form, where they add to zero, so the path moves around the chosen estimate. bj: effect used in the derivative."""
    n, a = X.shape
    Z = np.column_stack([Z2, Z1])
    m, m1, m2 = Z.shape[1], Z1.shape[1], Z2.shape[1]
    b, u, se, J_ = twostage(y, X, Z1, Z2, gmm, L)
    Pi = np.linalg.lstsq(Z, X, rcond=None)[0].T                          # a x m
    F = Z @ Pi.T
    bx, bz = b[:a], b[a:]
    E = np.column_stack([X - F, y - F @ bx - Z1 @ bz])
    Eo = np.column_stack([X - F, y - Z @ np.linalg.lstsq(Z, y, rcond=None)[0]])
    bx = bx if bj is None else np.atleast_1d(bj)
    p = a * m + a + m1
    J = np.zeros((n, a + 1, p))
    for i in range(a):
        J[:, i, i * m:(i + 1) * m] = Z
        J[:, a, i * m:(i + 1) * m] = Z * bx[i]
    J[:, a, a * m:a * m + a] = F
    J[:, a, a * m + a:] = Z1

    def curv(W):
        C = np.zeros((p, p))
        v = (Z * W[:, [a]]).mean(0)
        for i in range(a):
            C[i * m:(i + 1) * m, a * m + i] = v
            C[a * m + i, i * m:(i + 1) * m] = v
        return C
    s, H = scores(Eo, J, tri, curv)
    return dict(th=np.r_[Pi.ravel(), b[:a], bz, split(E, tri)], s=s, H=H, E=E, nb=p, b=b, se=se, J=J_, Pi=Pi, m=m, a=a, u=u)


def structural(T, a, m, m1, M=None):
    """Structural coefficients from reduced-form ones. T (..., (a + 1) m): first stage of each endogenous variable, then the equation of y; instruments first.
    M: weights of the instruments when there are more of them than endogenous variables."""
    sh = T.shape[:-1]
    G = T.reshape(-1, a + 1, m)
    m2 = m - m1
    P2, g2 = G[:, :a, :m2], G[:, a, :m2]
    if a == m2:
        A, c = np.swapaxes(P2, 1, 2), g2
    else:
        M = np.eye(m2) if M is None else M
        A = np.einsum("bik,kl,bjl->bij", P2, M, P2)
        c = np.einsum("bik,kl,bl->bi", P2, M, g2)
    if a == 1:
        with np.errstate(all="ignore"):
            bx = c / A[:, 0]
    else:
        bx = np.linalg.solve(A, c[..., None])[..., 0]
    bz = G[:, a, m2:] - np.einsum("bi,bij->bj", bx, G[:, :a, m2:])
    return np.column_stack([bx, bz]).reshape(*sh, a + m1)


def firstF(X, Z1, Z2, L=0):
    """Strength of the instruments for each endogenous variable: usual and robust F."""
    n = len(X)
    Z = np.column_stack([Z2, Z1])
    out = []
    Pz = np.linalg.pinv(Z.T @ Z)
    m2 = Z2.shape[1]
    for j in range(X.shape[1]):
        b = Pz @ Z.T @ X[:, j]
        e = X[:, j] - Z @ b
        r = X[:, j] - (Z1 @ np.linalg.lstsq(Z1, X[:, j], rcond=None)[0] if Z1.shape[1] else 0)
        F = ((r @ r - e @ e) / m2) / (e @ e / (n - Z.shape[1]))
        V = Pz @ (_nw(Z * e[:, None], L) * n) @ Pz * n / (n - Z.shape[1])
        Fr = float(b[:m2] @ np.linalg.pinv(V[:m2, :m2]) @ b[:m2]) / m2
        out.append((float(F), Fr, 1 - float(e @ e) / float(r @ r)))
    return out


# ================================================================ the horizon of a local projection
def ahead(v, h, cum=False):
    """v(t+h), or the sum v(t) + ... + v(t+h); the last h periods are lost."""
    v = np.asarray(v, float)
    if not cum:
        return v[h:] if h else v
    c = np.cumsum(np.vstack([np.zeros((1, v.shape[1])), v]), 0) if v.ndim > 1 else np.cumsum(np.r_[0., v])
    return c[h + 1:] - c[:len(c) - h - 1]


# ================================================================ vector autoregression
def var(Y, p, F, tri=True):
    """Lags first, then the fixed terms F."""
    T, k = Y.shape
    X = np.column_stack([Y[p - j:T - j] for j in range(1, p + 1)] + [F[p:]])
    return linear(Y[p:], X, tri) | dict(X=X, Y=Y[p:], k=k, p=p, m=X.shape[1])


@jit
def _irf(T, k, p, m, H, unit, ahead):
    """Responses (dates, horizons, series, shock) for parameters in triangular form. ahead: the shock travels through the coefficients of the dates that follow; dates without them are missing."""
    N = len(T)
    nb = k * m
    R = np.empty((N, H + 1, k, k))
    for t in range(N):
        A = np.eye(k)
        a = nb
        for i in range(k):
            for j in range(i):
                A[i, j] = T[t, a]
                a += 1
        Q = np.linalg.inv(A)
        if unit == 0:
            for j in range(k):
                Q[:, j] *= np.exp(T[t, a + j])
        R[t, 0] = Q
        for h in range(1, H + 1):
            Z = np.zeros((k, k))
            s = t + h if ahead else t
            if s >= N:
                R[t, h] = np.nan
                continue
            for l in range(1, min(h, p) + 1):
                for i in range(k):
                    for j in range(k):
                        c = T[s, i * m + (l - 1) * k + j]
                        for u in range(k):
                            Z[i, u] += c * R[t, h - l, j, u]
            R[t, h] = Z
    return R


def irf(T, k, p, m, H, unit=False, ahead=False):
    return _irf(ca(np.atleast_2d(T)), k, p, m, H, int(unit), int(ahead))


def toroot(T, k, p, m):
    """Largest root of the autoregression at each date."""
    o = []
    for t in np.atleast_2d(T):
        A = np.zeros((k * p, k * p))
        A[:k] = t[:k * m].reshape(k, m)[:, :k * p]
        A[k:, :-k] = np.eye(k * (p - 1))
        o.append(np.abs(np.linalg.eigvals(A)).max())
    return np.array(o)


def fevd(R):
    """Shares of the forecast error variance (dates, horizons, series, shock) from responses to one standard deviation."""
    C = np.cumsum(R ** 2, 1)
    return C / C.sum(3, keepdims=True)


def varfit(Y, X, tri=True, L=0, move="all", grid=np.arange(0, 51, 5.), level=.95, block=None, each=True):
    """Path of a VAR given its regressors X. move: all, coef or var. Returns the Path and the model."""
    M = linear(Y, X, tri)
    q = len(M["th"])
    nb = M["nb"]
    mv = np.arange(q) if move == "all" else np.arange(nb) if move == "coef" else np.arange(nb, q)
    return Path(M["th"], M["s"], M["H"], L, mv, grid, level, block, each), M


def tosystem(T, k, m, tri=True):
    """Parameters (..., q) as coefficients (..., m, k) and covariances (..., k, k)."""
    sh = T.shape[:-1]
    B = np.swapaxes(T[..., :k * m].reshape(*sh, k, m), -1, -2)
    V = T[..., k * m:]
    if tri:
        A = np.zeros((*sh, k, k))
        A[..., np.arange(k), np.arange(k)] = 1
        for a, (i, j) in enumerate(pairs(k)):
            A[..., i, j] = V[..., a]
        Q = np.linalg.inv(A) * np.exp(V[..., None, -k:])
        return B, Q @ np.swapaxes(Q, -1, -2)
    S = np.empty((*sh, k, k))
    q = 0
    for j in range(k):
        for i in range(j, k):
            S[..., i, j] = S[..., j, i] = V[..., q]
            q += 1
    e, U = np.linalg.eigh(S)
    e = np.maximum(e, 1e-6 * np.abs(e).max(-1, keepdims=True))
    return B, (U * e[..., None, :]) @ np.swapaxes(U, -1, -2)


def varhold(Z, X, p, nd, N, hs=(1, 4, 8), **kw):
    """Forecasts from the last N origins with the end of the path and with constant coefficients: errors by horizon."""
    n, k = Z.shape[0], Z.shape[1]
    Y = Z[p:]
    R = {h: ([], []) for h in hs}
    for o in range(len(Y) - N, len(Y)):
        T, M = varfit(Y[:o], X[:o], **kw)
        F = T.fulltheta()[-1]
        m = X.shape[1]
        for w, b in enumerate((F[:k * m].reshape(k, m), M["B"].T)):
            H = [Z[p + o - j] for j in range(1, p + 1)]
            for h in range(1, max(hs) + 1):
                if o + h - 1 >= len(Y):
                    break
                y = b @ np.concatenate([X[o + h - 1, :nd]] + H)
                H = [y] + H[:-1]
                if h in R:
                    R[h][w].append(Y[o + h - 1] - y)
    return {h: (np.array(a), np.array(b)) for h, (a, b) in R.items() if len(a) > 5}


def _links_theta(B, S, nd):
    """Coefficients (dates, m, k) with the fixed terms first, and covariances, as triangular parameters with the lags first."""
    n, m, k = B.shape
    B = np.concatenate([B[:, nd:], B[:, :nd]], 1)
    L = np.linalg.cholesky(S)
    d = np.diagonal(L, axis1=1, axis2=2)
    A = np.linalg.inv(L / d[:, None])
    return np.column_stack([np.swapaxes(B, 1, 2).reshape(n, -1)] + [A[:, i, j] for i, j in pairs(k)] + [np.log(d)])
