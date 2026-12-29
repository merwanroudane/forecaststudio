"""Foresight: structure of a system, actors, cross-impacts, morphological boxes, experts, long-run intervals, events, substitution, learning, growth, population.

Godet (1994), Gabus and Fontela (1972), Warfield (1974), Kane (1972), Gordon and Hayward (1968), Weimer-Jehle (2006), Cooke (1991), O'Hagan et al. (2006), Müller and Watson (2016), Fisher and Pry (1971), Marchetti and Nakicenovic (1979), Wright (1936), Farmer and Lafond (2016), Scheffer et al. (2009).

Developed by Dr Merwan Roudane (merwanroudane920@gmail.com, https://github.com/merwanroudane).
"""
import itertools
import numpy as np
from scipy import optimize, stats
from .base import ModelError


# ==================================================================== structure of a system
def rank(v):
    return stats.rankdata(-np.round(v, 10), method="min").astype(int)


def micmac(M, kmax=12):
    """Direct and indirect influence and dependence. The power stops when both rankings no longer change."""
    A = np.asarray(M, float).copy()
    np.fill_diagonal(A, 0)
    P, H = A.copy(), [(1, rank(A.sum(1)), rank(A.sum(0)))]
    k = 1
    while k < kmax:
        Q = P @ A
        if Q.sum() == 0:
            break
        Q = Q / Q.sum() * A.sum()
        H.append((k + 1, rank(Q.sum(1)), rank(Q.sum(0))))
        P, k = Q, k + 1
        if (H[-1][1] == H[-2][1]).all() and (H[-1][2] == H[-2][2]).all():
            break
    return dict(A=A, I=A.sum(1), D=A.sum(0), II=P.sum(1), DD=P.sum(0), k=k, H=H, P=P)


QUAD = {"driver": "Driver: strong influence, little dependence", "relay": "Relay: strong influence, strong dependence", "result": "Result: little influence, strong dependence", "autonomous": "Autonomous: little of both"}


def quad(I, D):
    a, b = I.mean(), D.mean()
    return ["driver" if i >= a and d < b else "relay" if i >= a else "result" if d >= b else "autonomous" for i, d in zip(I, D)]


def dematel(M):
    A = np.asarray(M, float).copy()
    np.fill_diagonal(A, 0)
    s = max(A.sum(1).max(), A.sum(0).max())
    if s <= 0:
        raise ModelError("The matrix is empty.")
    N = A / s
    if np.abs(np.linalg.eigvals(N)).max() > 1 - 1e-9:
        N = N * .999
    return N @ np.linalg.inv(np.eye(len(A)) - N)


def ism(B):
    """Reachability matrix and levels of interpretive structural modelling. B: 0 and 1."""
    n = len(B)
    R = (np.asarray(B) > 0) | np.eye(n, dtype=bool)
    for k in range(n):
        R = R | (R[:, [k]] & R[[k], :])
    left, lev, l = set(range(n)), np.zeros(n, int), 1
    while left:
        t = [i for i in left if all(j in left and R[j, i] or j not in left for j in np.flatnonzero(R[i]))]
        for i in t:
            lev[i] = l
        left -= set(t)
        l += 1
    return R, lev


def ksim(A, x0, T=60, dt=.1, lam=1., kind="ksim", push=None):
    """Simulation of an influence matrix. A[i, j]: effect of i on j. push: outside force on each variable, one value or T x n."""
    n = len(x0)
    X = np.empty((T + 1, n))
    X[0] = np.clip(x0, .001, .999)
    g = np.zeros((T, n)) if push is None else np.broadcast_to(np.asarray(push, float), (T, n))
    f = lambda v: 1 / (1 + np.exp(-lam * v))
    for t in range(T):
        x = X[t]
        if kind == "ksim":                                                     # Kane (1972): exponent of the logistic form
            s = A.T @ x + g[t]
            q = A.T
            p = (1 + dt * (np.maximum(-q, 0) @ x + np.maximum(-g[t], 0))) / (1 + dt * (np.maximum(q, 0) @ x + np.maximum(g[t], 0)))
            X[t + 1] = x ** p
        else:                                                                  # fuzzy cognitive map (Kosko), rescaled inputs
            X[t + 1] = f(A.T @ (2 * x - 1) + (2 * x - 1) + g[t])
    return X


# ==================================================================== actors
def mactor(M, P, S):
    """M: direct influence of actors (0 to 4), P: actors x objectives, sign and strength (-4 to 4), S not used when None (salience by objective)."""
    M = np.asarray(M, float).copy()
    np.fill_diagonal(M, 0)
    n = len(M)
    T = M + np.array([[sum(min(M[a, c], M[c, b]) for c in range(n)) for b in range(n)] for a in range(n)])
    d = np.diag(T)
    I, D = T.sum(1) - d, T.sum(0) - d
    r = (I - d) / max(T.sum(), 1e-12) * I / np.maximum(I + D, 1e-12)
    r = np.maximum(r, 0)
    r = r * n / r.sum() if r.sum() > 0 else np.ones(n)
    P = np.asarray(P, float) * (1 if S is None else np.asarray(S, float))
    W = P * r[:, None]

    def pair(V):
        C, E = np.zeros((n, n)), np.zeros((n, n))
        for i in range(n):
            for j in range(n):
                if i != j:
                    s = V[i] * V[j]
                    q = (np.abs(V[i]) + np.abs(V[j])) / 2
                    C[i, j], E[i, j] = q[s > 0].sum(), q[s < 0].sum()
        return C, E
    C, E = pair(W)
    amb = 1 - np.abs(C - E).sum(1) / np.maximum((C + E).sum(1), 1e-12)
    return dict(T=T, I=I, D=D, r=r, W=W, C=C, E=E, amb=amb, mob=np.abs(W).sum(0), pro=np.maximum(W, 0).sum(0), con=np.maximum(-W, 0).sum(0))


# ==================================================================== events that influence each other
def bounds(p, i, j):
    """Limits of P(j | i) for given single probabilities."""
    return max(0., (p[i] + p[j] - 1) / p[i]), min(1., p[j] / p[i])


def gordon(p, C, B=20000, seed=1, fix=None):
    """Gordon and Hayward (1968) with odds ratios: events are drawn in random order and each one changes the odds of the others. fix: {event: 0 or 1}."""
    g = np.random.default_rng(seed)
    n = len(p)
    od = lambda q: q / (1 - q)
    q = np.clip(p, 1e-4, 1 - 1e-4)
    Y, N = np.ones((n, n)), np.ones((n, n))
    for i in range(n):
        for j in range(n):
            if i != j:
                c = np.clip(C[i, j], 1e-3, 1 - 1e-3)
                Y[i, j] = od(c) / od(q[j])
                N[i, j] = od(np.clip((q[j] - q[i] * c) / (1 - q[i]), 1e-3, 1 - 1e-3)) / od(q[j])
    O = np.tile(od(q), (B, 1))
    Z = np.zeros((B, n), bool)
    ords = np.argsort(g.random((B, n)), 1)
    if fix:                                                                    # decided events come first
        for e in list(fix)[::-1]:
            ords = np.array([np.r_[e, r[r != e]] for r in ords])
    r = np.arange(B)
    for k in range(n):
        e = ords[:, k]
        pr = O[r, e] / (1 + O[r, e])
        hit = g.random(B) < pr
        if fix:
            for f, v in fix.items():
                hit = np.where(e == f, bool(v), hit)
        Z[r, e] = hit
        O = O * np.where(hit[:, None], Y[e], N[e])
    return Z


def joint(p, C, lam=1e-3):
    """Probabilities of all 2^n scenarios that come closest to the single and conditional probabilities (nonnegative least squares, pulled a little towards independence)."""
    n = len(p)
    S = np.array(list(itertools.product((1, 0), repeat=n)), float)
    ind = np.prod(np.where(S == 1, p, 1 - np.asarray(p)), 1)
    A, b = [1e3 * np.ones(len(S))], [1e3]
    for i in range(n):
        A.append(3 * S[:, i])
        b.append(3 * p[i])
        for j in range(n):
            if i != j:
                A.append(S[:, i] * S[:, j])
                b.append(p[i] * C[i, j])
    A = np.vstack([np.array(A), np.sqrt(lam) * np.eye(len(S))])
    b = np.r_[b, np.sqrt(lam) * ind]
    w, _ = optimize.nnls(A, b, maxiter=50 * len(S))
    return S.astype(int), w / w.sum()


# ==================================================================== morphological box and cross-impact balances
def cib(J, size, tol=0., most=400000):
    """All combinations of variants. J[a, b]: judgement (-3 to 3) of the effect of variant a on variant b, or consistency. Returns combinations, inconsistency of each (cross-impact balance) and total impact."""
    n = len(size)
    N = int(np.prod(size))
    if N > most:
        raise ModelError(f"{N:,} combinations are too many. Use fewer factors or variants.")
    st = np.r_[0, np.cumsum(size)]
    Z = np.array(np.unravel_index(np.arange(N), size)).T
    inc, tot = np.zeros(N), np.zeros(N)
    for j in range(n):
        T = np.zeros((N, size[j]))
        for i in range(n):
            if i != j:
                T += J[st[i] + Z[:, i]][:, st[j]:st[j + 1]]
        own = T[np.arange(N), Z[:, j]]
        inc = np.maximum(inc, T.max(1) - own)
        tot += own
    return Z, inc, tot


def cca(K, size, most=400000):
    """Cross-consistency: a combination is possible when no pair excludes the other (value 0). Returns combinations, number of excluded pairs and sum of the values."""
    n = len(size)
    N = int(np.prod(size))
    if N > most:
        raise ModelError(f"{N:,} combinations are too many. Use fewer factors or variants.")
    st = np.r_[0, np.cumsum(size)]
    Z = np.array(np.unravel_index(np.arange(N), size)).T
    bad, tot = np.zeros(N, int), np.zeros(N)
    for i in range(n):
        for j in range(i + 1, n):
            v = K[st[i] + Z[:, i], st[j] + Z[:, j]]
            bad += v <= 0
            tot += v
    return Z, bad, tot


# ==================================================================== experts
def kendallw(R):
    """R: experts x items (ratings). Coefficient of concordance with ties, chi-square test."""
    m, n = R.shape
    K = np.array([stats.rankdata(r) for r in R])
    s = ((K.sum(0) - m * (n + 1) / 2) ** 2).sum()
    t = sum((c ** 3 - c).sum() for c in (np.unique(r, return_counts=True)[1] for r in K))
    W = 12 * s / max(m ** 2 * (n ** 3 - n) - m * t, 1e-12)
    q = m * (n - 1) * W
    return float(W), float(q), n - 1, float(stats.chi2.sf(q, n - 1))


FIT = {"norm": "Normal", "t": "Student t, 5 degrees", "logn": "Lognormal", "gamma": "Gamma", "beta": "Beta between limits", "sn": "Skew normal", "pw": "Piecewise uniform"}


def fitq(p, x, kind, lo=None, hi=None):
    """Distribution whose quantiles come closest to the ones given. Returns ppf, cdf, pdf, sum of squares in probability, and its parameters."""
    p, x = np.asarray(p, float), np.asarray(x, float)
    if (np.diff(x) <= 0).any():
        raise ModelError("The quantiles of an expert must rise.")
    w = (x[-1] - x[0]) or 1.
    if kind == "pw":
        a = lo if lo is not None else x[0] - .1 * w
        b = hi if hi is not None else x[-1] + .1 * w
        X, P = np.r_[min(a, x[0] - 1e-9), x, max(b, x[-1] + 1e-9)], np.r_[0, p, 1]
        den = np.diff(P) / np.diff(X)
        return (lambda q: np.interp(q, P, X)), (lambda v: np.interp(v, X, P)), (lambda v: np.where((v < X[0]) | (v > X[-1]), 0, den[np.clip(np.searchsorted(X, v, "right") - 1, 0, len(den) - 1)])), 0., {}
    z = stats.norm.ppf(p)
    s = w / (z[-1] - z[0])
    m = np.interp(.5, p, x)
    if kind in ("logn", "gamma") and x[0] <= 0:
        raise ModelError("This distribution needs values above zero.")
    if kind == "beta":
        a, b = (lo if lo is not None else x[0] - .25 * w), (hi if hi is not None else x[-1] + .25 * w)
        if x[0] <= a or x[-1] >= b:
            raise ModelError("The quantiles must lie inside the limits.")
    mk = {"norm": (lambda v: stats.norm(v[0], np.exp(v[1])), [m, np.log(s)]), "t": (lambda v: stats.t(5, v[0], np.exp(v[1])), [m, np.log(s)]),
          "logn": (lambda v: stats.lognorm(np.exp(v[1]), 0, np.exp(v[0])), [np.log(max(m, 1e-9)), np.log(max((np.log(x[-1]) - np.log(x[0])) / (z[-1] - z[0]), 1e-4)) if x[0] > 0 else 0]),
          "gamma": (lambda v: stats.gamma(np.exp(v[0]), 0, np.exp(v[1])), [np.log((m / s) ** 2) if m > 0 else 0, np.log(s ** 2 / m) if m > 0 else 0]),
          "beta": (lambda v: stats.beta(np.exp(v[0]), np.exp(v[1]), a, b - a), [np.log(2.), np.log(2.)]) if kind == "beta" else None,
          "sn": (lambda v: stats.skewnorm(v[2], v[0], np.exp(v[1])), [m, np.log(s), 0.])}[kind]
    f = lambda v: np.nan_to_num(mk[0](v).cdf(x) - p, nan=1.)
    r = optimize.least_squares(f, mk[1], max_nfev=600)
    D = mk[0](r.x)
    return D.ppf, D.cdf, D.pdf, float((r.fun ** 2).sum()), dict(mean=float(D.mean()), sd=float(D.std()))


def cooke(Q, y, lv=(.05, .5, .95), over=.1):
    """Classical model of Cooke (1991). Q: experts x questions x quantiles, y: true values. Calibration, information, and for every cut-off the score of the pool."""
    E, n, k = Q.shape
    pr = np.diff(np.r_[0, lv, 1])
    lo = np.minimum(Q[:, :, 0].min(0), y)
    hi = np.maximum(Q[:, :, -1].max(0), y)
    a, b = lo - over * (hi - lo), hi + over * (hi - lo)

    def cal(q):
        c = np.array([(y > q[:, j]).astype(int) for j in range(k)]).sum(0)
        s = np.bincount(c, minlength=k + 1) / n
        kl = np.where(s > 0, s * np.log(np.where(s > 0, s, 1) / pr), 0).sum()
        return float(stats.chi2.sf(2 * n * kl, k)), s

    def info(q):
        w = np.column_stack([q[:, 0] - a] + [q[:, j + 1] - q[:, j] for j in range(k - 1)] + [b - q[:, -1]])
        return float((np.log(b - a) + (pr * np.log(pr / np.maximum(w, 1e-12))).sum(1)).mean())
    C, S = zip(*[cal(q) for q in Q])
    C, I = np.array(C), np.array([info(q) for q in Q])

    def pool(w):
        o = np.empty((n, k))
        for i in range(n):
            g = np.unique(np.r_[a[i], Q[w > 0][:, i].ravel(), b[i]])
            F = sum(v * np.interp(g, np.r_[a[i], q[i], b[i]], np.r_[0, lv, 1]) for v, q in zip(w[w > 0], Q[w > 0]))
            o[i] = np.interp(lv, F, g)
        return o
    best = []
    for c in np.unique(C):
        w = np.where(C >= c, C * I, 0)
        if w.sum() <= 0:
            continue
        w = w / w.sum()
        q = pool(w)
        cc, ii = cal(q)[0], info(q)
        best.append((c, w, cc, ii, cc * ii))
    eq = np.ones(E) / E
    q = pool(eq)
    e = (cal(q)[0], info(q))
    if not best:
        best = [(0., eq, *e, e[0] * e[1])]
    j = int(np.argmax([r[4] for r in best]))
    return dict(cal=C, info=I, share=np.array(S), curve=best, weights=best[j][1], cut=best[j][0], score=best[j][2:], equal=(*e, e[0] * e[1]))


# ==================================================================== long-run means (Müller and Watson 2016)
def lowfreq(x, h, q=12, kind="i0", b=None):
    """Prediction of the mean of the next h values from q cosine transforms. kind: i0, i1, or ll (local level with weight b). Returns centre, scale, degrees of freedom and the likelihood of the shape."""
    x = np.asarray(x, float)
    T = len(x)
    q = min(q, T // 3)
    s = (np.arange(1, T + 1) - .5) / T
    W = np.sqrt(2) * np.cos(np.pi * np.arange(1, q + 1)[:, None] * s) / T
    N = T + h
    A = np.zeros((q + 1, N))
    A[:q, :T] = W
    A[q, :T], A[q, T:] = -1 / T, 1 / h
    i = np.arange(1, N + 1)
    if kind == "i0":
        V = A @ A.T
    else:
        m = np.minimum(i[:, None], i[None])
        V1 = A @ m @ A.T
        V = V1 if kind == "i1" else A @ A.T + (b / T) ** 2 * V1
    X = W @ x
    Sx = V[:q, :q]
    c = np.linalg.solve(Sx, V[:q, q])
    k = np.linalg.solve(Sx, X)
    v = X @ k / q
    ll = -.5 * np.linalg.slogdet(Sx)[1] - q / 2 * np.log(X @ k)
    return float(x.mean() + c @ X), float(np.sqrt(v * max(V[q, q] - c @ V[:q, q], 1e-300))), q, float(ll)


def longrun(x, h, q=12, tau=None, seed=1, B=20000):
    """Draws of the mean of the next h values, averaged over I(0), local level and I(1) with weights by their likelihood."""
    K = [("i0", None)] + [("ll", b) for b in (5., 10., 20., 40.)] + [("i1", None)]
    R = [(k, b, *lowfreq(x, h, q, k, b)) for k, b in K]
    w = np.array([r[5] for r in R]) + np.log(np.array([1 / 3] + [1 / 12] * 4 + [1 / 3]))
    w = np.exp(w - w.max())
    w /= w.sum()
    g = np.random.default_rng(seed)
    j = g.choice(len(R), B, p=w)
    m, s, d = (np.array([r[i] for r in R]) for i in (2, 3, 4))
    return R, w, m[j] + s[j] * g.standard_t(d[j])


# ==================================================================== substitution and competition
def fisherpry(t, f):
    """Logit of the share on time."""
    g = (f > .005) & (f < .995)
    z = np.log(f[g] / (1 - f[g]))
    X = np.column_stack([np.ones(g.sum()), t[g]])
    b = np.linalg.lstsq(X, z, rcond=None)[0]
    e = z - X @ b
    n = len(e)
    s = np.sqrt(e @ e / max(n - 2, 1))
    V = s ** 2 * np.linalg.inv(X.T @ X)
    r = np.corrcoef(e[1:], e[:-1])[0, 1] if n > 4 else 0.
    return b, V, s, r, g, e, 1 - e @ e / ((z - z.mean()) ** 2).sum()


def lotka(Y, comp=True):
    """Growth of each series: a + b own level + c level of the others (Lotka-Volterra), least squares on log changes. Returns coefficients and errors."""
    L = np.diff(np.log(Y), axis=0)
    Z = Y[:-1]
    n, k = L.shape
    B, S, E = np.zeros((k, k + 1)), np.zeros((k, k + 1)), np.empty_like(L)
    for j in range(k):
        X = np.column_stack([np.ones(n), Z]) if comp else np.column_stack([np.ones(n), Z[:, j]])
        G = np.linalg.pinv(X.T @ X)
        b = G @ X.T @ L[:, j]
        e = L[:, j] - X @ b
        se = np.sqrt(np.maximum(np.diag(G) * (e @ e) / max(n - X.shape[1], 1), 0))
        ix = np.arange(k + 1) if comp else np.array([0, j + 1])
        B[j, ix], S[j, ix], E[:, j] = b, se, e
    return B, S, E


# ==================================================================== population
def cohort(P, S, F, M, T, imp=0., tfr=None, sr=1.05, step=5):
    """Cohort-component projection. P: age groups x 2 (women, men), S: survival to the next group (groups x 2, the last stays in the open group), F: births per woman in each group over one step, M: net migration per step (groups x 2). imp: yearly fall of mortality; tfr: total fertility of each step."""
    n = len(P)
    X = [np.asarray(P, float)]
    B = []
    T0 = F.sum()
    for t in range(T):
        x = X[-1]
        s = 1 - (1 - S) * (1 - imp) ** (step * (t + 1))
        f = F * (tfr[t] / T0 if tfr is not None else 1.)
        y = np.zeros_like(x)
        y[1:] = x[:-1] * s[:-1]
        y[-1] += x[-1] * s[-1]
        b = (f * (x[:, 0] + y[:, 0]) / 2).sum()
        s0 = 1 - (1 - S[0]) * (1 - imp) ** (step * (t + 1)) * .8
        y[0] = b * np.array([1, sr]) / (1 + sr) * s0
        X.append(np.maximum(y + M, 0))
        B.append(b)
    return np.array(X), np.array(B)


# ==================================================================== early warning
def early(x, w, bw=None):
    """Slower return after shocks before a turn: autocorrelation, variance and skewness in a moving window, after the trend is taken out by a kernel. Kendall trend of each."""
    n = len(x)
    t = np.arange(n)
    bw = bw or n * .1
    K = np.exp(-.5 * ((t[:, None] - t) / bw) ** 2)
    tr = K @ x / K.sum(1)
    e = x - tr
    o = {k: [] for k in ("Autocorrelation", "Std. deviation", "Skewness", "Low-frequency share")}
    for i in range(w, n + 1):
        z = e[i - w:i]
        z = z - z.mean()
        v = z @ z or 1e-300
        o["Autocorrelation"].append(z[1:] @ z[:-1] / v)
        o["Std. deviation"].append(np.sqrt(v / w))
        o["Skewness"].append((z ** 3).mean() / (v / w) ** 1.5)
        f = np.abs(np.fft.rfft(z))[1:] ** 2
        o["Low-frequency share"].append(f[:max(1, len(f) // 5)].sum() / f.sum())
    o = {k: np.array(v) for k, v in o.items()}
    return tr, e, o, {k: float(stats.kendalltau(np.arange(len(v)), v)[0]) for k, v in o.items()}


def earlytest(x, w, bw=None, B=300, seed=1):
    """p-values of the trends: the same measures on series from an AR(1) without any change."""
    tr, e, o, k = early(x, w, bw)
    g = np.random.default_rng(seed)
    n = len(e)
    r = np.clip(e[1:] @ e[:-1] / (e @ e), -.98, .98)
    s = e.std() * np.sqrt(1 - r ** 2)
    c = {q: 0 for q in k}
    for _ in range(B):
        u = g.normal(0, s, n + 50)
        z = np.zeros(n + 50)
        for t in range(1, n + 50):
            z[t] = r * z[t - 1] + u[t]
        kk = early(tr + z[50:], w, bw)[3]
        for q in k:
            c[q] += (abs(kk[q]) if q == "Skewness" else kk[q]) >= (abs(k[q]) if q == "Skewness" else k[q])
    return tr, e, o, k, {q: (v + 1) / (B + 1) for q, v in c.items()}
